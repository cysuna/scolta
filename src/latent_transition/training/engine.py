"""Training data, update loop and restart checkpoints."""

import hashlib
import json
import torch
from .objectives import backward
from ..hosts.native.monet.vllm.routing import STEPS


def dataset(path):
    rows = []
    seen = set()
    required = {"id", "prompt", "choice_count", "answer", "route", "secondary"}
    for number, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
        r = json.loads(line)
        if not isinstance(r, dict) or not required.issubset(r):
            raise ValueError(f"Line {number}: incomplete training record")
        if ("image" in r) == ("images" in r):
            raise ValueError(f"Line {number}: specify either image or images")
        key = str(r["id"])
        if type(r["id"]) not in (str, int) or not key.strip() or key in seen:
            raise ValueError("Missing or duplicate id")
        seen.add(key)
        names = r["images"] if "images" in r else [r["image"]]
        if (
            not isinstance(names, list)
            or not names
            or not all(
                isinstance(n, str) and (path.parent / n).is_file() for n in names
            )
        ):
            raise ValueError(f"Invalid images for {key}")
        r["images"] = [str((path.parent / n).resolve()) for n in names]
        if not isinstance(r["prompt"], str) or not r["prompt"].strip():
            raise ValueError("Empty prompt")
        if (
            type(r["choice_count"]) is not int
            or not isinstance(r["answer"], str)
            or not 2 <= r["choice_count"] <= 26
            or len(r["answer"]) != 1
            or not 0 <= ord(r["answer"]) - 65 < r["choice_count"]
        ):
            raise ValueError(f"Invalid answer for {key}")
        for name in ["route", "secondary"]:
            if (
                not isinstance(r[name], list)
                or len(r[name]) != STEPS
                or any(type(v) is not int or v not in (-1, 0, 1) for v in r[name])
            ):
                raise ValueError(f"Invalid {name} for {key}")
        if not isinstance(r.get("steps", []), list) or any(
            not isinstance(t, str) for t in r.get("steps", [])
        ):
            raise ValueError(f"Invalid steps for {key}")
        if (
            not isinstance(r.get("anchor", ""), str)
            or type(r.get("selected", False)) is not bool
        ):
            raise ValueError(f"Invalid short path annotation for {key}")
        rows.append(r)
    if not rows:
        raise ValueError("Empty training set")
    return rows


def batches(plan, rows, orders):
    by_id = {str(r["id"]): r for r in rows}
    permutation = torch.randperm(
        len(rows), generator=torch.Generator().manual_seed(plan.seed)
    ).tolist()
    if not isinstance(orders, dict) or orders.keys() - {p.name for p in plan.intervals}:
        raise ValueError("Unknown sample order")
    for interval in plan.intervals:
        total = interval.steps * interval.batch_size
        if interval.name in orders:
            ids = orders[interval.name]
            if (
                not isinstance(ids, list)
                or len(ids) != total
                or any(type(k) not in (str, int) or str(k) not in by_id for k in ids)
            ):
                raise ValueError(f"Invalid order for {interval.name}")
            pool = [by_id[str(k)] for k in ids]
        else:
            pool = [
                rows[i]
                for i in permutation[
                    interval.sample_offset : interval.sample_offset + total
                ]
            ]
            if len(pool) != total:
                raise ValueError(f"Insufficient training rows for {interval.name}")
        for u in range(interval.steps):
            group = pool[u * interval.batch_size : (u + 1) * interval.batch_size]
            settings = interval.update(u + 1)
            if settings.get("anchor") and any(
                "anchor" not in r for r in group[: settings["rows"]]
            ):
                raise ValueError("Missing anchor annotation")
            if "depth" in settings and not settings["anchor"]:
                for row in group[: settings["rows"]]:
                    if "steps" not in row or (
                        settings["selected_only"] and "selected" not in row
                    ):
                        raise ValueError(
                            f"Missing steps or selected flag for {row['id']}"
                        )
            yield interval, u + 1, settings, group


def save(obj, path):
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(
    host, plan, stream, out, identity, resume=False, save_every=0, stop_after=None
):
    model = host.experts
    path = out / "resume.pt"
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    saved = None
    start = 0
    if resume:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("Resume inputs do not match")
        model.load_state_dict(saved["model"], strict=True)
        start = saved["step"]
        if not 0 < start <= plan.total_steps or (
            stop_after is not None and stop_after <= start
        ):
            raise ValueError("Invalid resume step or stop target")
    previous = None
    for step, (phase, u, settings, rows) in enumerate(stream, 1):
        if step <= start:
            continue
        if previous is not phase:
            torch.manual_seed(plan.seed)
            opt, sched = plan.build_optimizer(phase, model.groups())
            model.train("probe_position" not in settings)
            if saved and u != 1:
                opt.load_state_dict(saved["optimizer"])
                sched.load_state_dict(saved["scheduler"])
                torch.set_rng_state(saved["cpu_rng"])
                if cuda:
                    torch.cuda.set_rng_state(saved["cuda_rng"], device)
            saved = None
            previous = phase
        opt.zero_grad(set_to_none=True)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, cache_enabled=False, enabled=cuda
        ):
            stats = backward(host, rows, settings, plan)
        grad = torch.nn.utils.clip_grad_norm_(
            model.parameters(), plan.max_grad_norm, error_if_nonfinite=True
        )
        lr = sched.get_last_lr()
        opt.step()
        sched.step()
        print(
            json.dumps(
                dict(step=step, interval=phase.name, lr=lr, grad=float(grad), **stats)
            ),
            flush=True,
        )
        if (
            u == phase.steps
            or (save_every and step % save_every == 0)
            or step == stop_after
        ):
            save(
                dict(
                    identity=identity,
                    step=step,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    scheduler=sched.state_dict(),
                    cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(device) if cuda else None,
                ),
                path,
            )
        if step == stop_after and step < plan.total_steps:
            return
    final = out / "adapter.pt"
    save(model.export(), final)
    digest = hashlib.sha256(final.read_bytes()).hexdigest()
    (out / "adapter.sha256").write_text(digest + "\n")
    print(f"Adapter SHA-256 {digest}")
