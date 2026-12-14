"""One update of SCoLTA training. The caller owns optimizer and scheduling."""

import torch
from torch.nn import functional as F
from ..hosts.native.monet.vllm.routing import STEPS


def guide_loss(logits, rows, balanced):
    labels = torch.tensor([r["route"] for r in rows], device=logits.device)
    other = torch.tensor([r["secondary"] for r in rows], device=logits.device)
    valid = labels >= 0
    weights = valid * (0.5 + 0.5 * (labels == other).float())
    denom = weights.sum()
    if balanced:
        counts = torch.stack([(labels == k).sum() for k in range(2)])
        denom = counts.sum()
        weights = weights * (denom / (2 * counts.clamp_min(1)))[labels.clamp_min(0)]
    loss = F.cross_entropy(
        logits.transpose(1, 2), labels, ignore_index=-1, reduction="none"
    )
    return (weights * loss).sum() / denom.clamp_min(1)


def calibration(host, rows, targets, pos, cap):
    with torch.no_grad():
        options = [
            host.target(chr(65 + i))
            for i in range(max(r["choice_count"] for r in rows))
        ]
        varying = [
            i for i, col in enumerate(zip(*options, strict=True)) if len(set(col)) > 1
        ]
        if len(varying) != 1:
            raise ValueError("Answer options must differ at one token")
        (k,) = varying
        margins = []
        for action in [None, {pos: "flip"}]:
            z, y, records = host.forward(rows, targets, STEPS, action)
            if action is None:
                first = records[pos][1]
                state = records[pos][3]
            elif not torch.equal(state, records[pos][3]) or not torch.equal(
                1 - first, records[pos][1]
            ):
                raise RuntimeError(
                    "Counterfactual changed the input state or missed its flip"
                )
            scores = z[:, k + (2 if host.name == "lvr" else 0), [a[k] for a in options]]
            gold = torch.tensor([ord(r["answer"]) - 65 for r in rows], device=z.device)
            mask = (
                torch.arange(len(options), device=z.device)[None, :]
                < gold.new_tensor([r["choice_count"] for r in rows])[:, None]
            )
            mask.scatter_(1, gold[:, None], False)
            margins.append(
                scores.gather(1, gold[:, None]).flatten()
                - scores.masked_fill(~mask, -torch.inf).amax(1)
            )
        gap = (margins[1] - margins[0]) * (1 - 2 * first)
    with torch.autocast(state.device.type, enabled=False):
        z = host.experts.router(state.float())
        return (
            F.binary_cross_entropy_with_logits(
                z[:, 1] - z[:, 0], gap.sigmoid(), reduction="none"
            )
            * gap.abs().clamp(max=cap)
        ).mean()


def backward(host, rows, settings, plan):
    weights = settings["loss"]
    targets = [host.target(r["answer"]) for r in rows]
    stats = {}
    if "probe_position" in settings:
        loss = (
            calibration(
                host, rows, targets, settings["probe_position"], plan.margin_cap
            )
            * weights["calibration"]
        )
        loss.backward()
        return {"calibration": loss.detach().item()}
    if "depth" in settings:
        depth = settings["depth"]
        device = host.experts.router.weight.device
        with torch.random.fork_rng(
            devices=[device.index] if device.type == "cuda" else []
        ):
            for j, row in enumerate(rows[: settings["rows"]]):
                if settings["anchor"]:
                    text = row["anchor"]
                else:
                    units = row["steps"]
                    if not units or (settings["selected_only"] and not row["selected"]):
                        continue
                    text = units[min(len(units) - 1, depth * len(units) // STEPS)]
                if not text:
                    continue
                ids = host.tok.encode(text + "\n", add_special_tokens=False)
                if (
                    not ids
                    or len(ids) > plan.max_trace_tokens
                    or not set(ids).isdisjoint(host.tok.all_special_ids)
                ):
                    continue
                seq = ids + targets[j] if weights["conditioned_answer"] else ids
                z, y, _ = host.forward(
                    [row],
                    [seq],
                    depth,
                    {depth - 1: j} if settings["anchor"] else None,
                    short=True,
                )
                terms = F.cross_entropy(z[0], y[0], reduction="none")
                aux = terms[: len(ids)].mean() * weights["text"]
                if weights["conditioned_answer"]:
                    aux = aux + terms[len(ids) :].mean() * weights["conditioned_answer"]
                (aux / len(rows)).backward()
                stats["short_rows"] = stats.get("short_rows", 0) + 1
    z, y, records = host.forward(rows, targets, STEPS)
    answer = F.cross_entropy(z.flatten(0, 1), y.flatten())
    logits = torch.stack([r[0] for r in records], 1)
    choices = torch.stack([r[1] for r in records], 1)
    balance = (
        2
        * (
            F.one_hot(choices, 2).float().mean((0, 1)) * logits.softmax(-1).mean((0, 1))
        ).sum()
    )
    strength = records[-1][2].mean()
    loss = (
        weights["answer"] * answer
        + weights["balance"] * balance
        + weights["strength"] * strength
    )
    if weights["guide"]:
        guide = guide_loss(logits, rows, settings["balanced_guide"])
        loss = loss + weights["guide"] * guide
        stats["guide"] = guide.detach().item()
    loss.backward()
    return dict(stats, answer=answer.detach().item(), main_loss=loss.detach().item())
