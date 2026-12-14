"""Small deterministic decoder fixtures for testing the actual training loop on CPU."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from torch import nn

from latent_transition.training.adapters import Experts
from latent_transition.training.engine import batches, train
from latent_transition.training.objectives import guide_loss
from latent_transition.training.schedule import load_schedule


def layer():
    result = nn.Module()
    result.self_attn = nn.Module()
    result.mlp = nn.Module()
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        setattr(result.self_attn, name, nn.Linear(4, 4, bias=False))
    result.mlp.down_proj = nn.Linear(4, 4, bias=False)
    return result.requires_grad_(False)


class Tiny:
    name = "monet"
    tok = SimpleNamespace(encode=lambda *a, **kw: [2], all_special_ids=[])

    def __init__(self):
        torch.manual_seed(19)
        self.base = nn.ModuleList(layer() for _ in range(8))
        self.experts = Experts(self.base, "monet", 0.2)
        self.initial = {k: v.clone() for k, v in self.base.state_dict().items()}

    def target(self, answer):
        return [ord(answer) - 65, 3]

    def forward(self, rows, targets, depth, override=None, short=False):
        x = torch.tensor([[[1.0, 2.0, -1.0, 1.0]]] * len(rows))
        records = []
        for i in range(depth):
            with self.experts.slot((override or {}).get(i)):
                x = x + 0.2 * self.base[0].self_attn.q_proj(x)
                records.append(self.experts.record)
        return x.expand(-1, len(targets[0]), -1), torch.tensor(targets), records


def tiny_stream():
    plan = load_schedule(
        Path(__file__).resolve().parents[1] / "configs/training.json", "monet"
    )
    phases = []
    for p in plan.intervals:
        short = dict(p.short_path, steps=2) if p.short_path else None
        if short and "anchor_steps" in short:
            short["anchor_steps"] = 1
        phases.append(
            replace(
                p,
                steps=2,
                batch_size=2,
                warmup_steps=0,
                sample_offset=0,
                guide=[[1, 0.1], [2, 0]] if p.guide else (),
                short_path=short,
            )
        )
    plan = replace(plan, intervals=tuple(phases))
    rows = [
        dict(
            id=i,
            answer="A",
            choice_count=2,
            route=[0] * 8,
            secondary=[1] * 8,
            steps=["one"],
            selected=True,
            anchor="one",
        )
        for i in range(4)
    ]
    return plan, list(batches(plan, rows, {}))


@pytest.mark.parametrize("stop", range(1, 8))
def test_resume_identical_and_frozen(tmp_path, stop):
    plan, stream = tiny_stream()
    uninterrupted = Tiny()
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    train(uninterrupted, plan, stream, a, {"seed": 43})
    train(Tiny(), plan, stream, b, {"seed": 43}, stop_after=stop)
    assert not (b / "adapter.pt").exists()
    assert torch.load(b / "resume.pt", weights_only=True)["step"] == stop
    with pytest.raises(ValueError, match="Resume"):
        train(Tiny(), plan, stream, b, {"seed": 44}, resume=True)
    resumed = Tiny()
    train(resumed, plan, stream, b, {"seed": 43}, resume=True)
    for k, v in resumed.base.state_dict().items():
        assert torch.equal(v, resumed.initial[k])
    for k, v in resumed.experts.state_dict().items():
        assert torch.equal(v, uninterrupted.experts.state_dict()[k])
    exported = torch.load(b / "adapter.pt", weights_only=True)
    assert len(exported["state_dict"]) == 165
    assert any(
        v.count_nonzero() for k, v in exported["state_dict"].items() if "lora_B" in k
    )
    assert all("er_v5" in k for k in exported["state_dict"])


def test_masks_and_calibration_scope():
    rows = [dict(route=[-1] * 8, secondary=[0] * 8)]
    assert guide_loss(torch.zeros(1, 8, 2), rows, True) == 0
    model = Tiny()
    plan, _ = tiny_stream()
    plan.build_optimizer(plan.intervals[2], model.experts.groups())
    assert [n for n, p in model.experts.named_parameters() if p.requires_grad] == [
        "router.weight"
    ]
    x = torch.ones(1, 1, 4)
    q = model.base[0].self_attn.q_proj
    before = q(x)
    with torch.no_grad():
        for branch in model.experts.banks["0_q_proj"]:
            branch.b.weight.fill_(1.0)
    model.experts.eval()
    with model.experts.slot(1):
        assert not torch.equal(q(x), before)
    assert torch.equal(q(x), before)


@pytest.mark.parametrize(
    "field,value",
    [
        ("answer", "E"),
        ("choice_count", 2.5),
        ("route", [True] * 8),
        ("secondary", [-1] * 7),
        ("selected", "yes"),
        ("steps", "abc"),
        ("image", "missing"),
    ],
)
def test_data_validation(tmp_path, field, value):
    import json
    from latent_transition.training.engine import dataset

    (tmp_path / "photo.jpg").touch()
    data = tmp_path / "rows.jsonl"
    row = dict(
        id="a",
        image="photo.jpg",
        prompt="Question",
        answer="A",
        choice_count=4,
        route=[-1] * 8,
        secondary=[0] * 8,
        steps=[],
        selected=True,
    )
    data.write_text(json.dumps(row))
    assert dataset(data)[0]["images"] == [str(tmp_path / "photo.jpg")]
    data.write_text(json.dumps(dict(row, **{field: value})))
    with pytest.raises(ValueError):
        dataset(data)


def test_batch_preflight():
    plan, stream = tiny_stream()
    rows = stream[0][-1] + stream[1][-1]
    with pytest.raises(ValueError, match="Invalid order"):
        list(batches(plan, rows, {"joint": ["unknown"] * 4}))
    for row in rows:
        row.pop("anchor")
    with pytest.raises(ValueError, match="Missing anchor"):
        list(batches(plan, rows, {}))
    for row in rows:
        row.pop("selected")
    with pytest.raises(ValueError, match="selected"):
        list(batches(plan, rows, {}))


def test_annotation_reconstruction():
    from latent_transition.training.prepare import joint_order, split_steps

    assert split_steps("1. The sun casts a shadow. Thus the answer is A. Final.") == [
        "The sun casts a shadow."
    ]
    plan, _ = tiny_stream()
    rows = {i: dict(rationale="one two three") for i in range(4)}
    spec = [
        dict(k=3, rows=[dict(id=0, spans=[[0, 4], [8, 13]]), dict(id=1, spans=[])]),
        dict(k=1, rows=[dict(id=2), dict(id=3)]),
    ]
    assert joint_order(spec, rows, plan.intervals[-1]) == [0, 1, 2, 3]
    assert rows[0]["anchor"] == "one three" and rows[1]["anchor"] == ""
    spec[0]["k"] = 2
    with pytest.raises(ValueError, match="disagrees"):
        joint_order(spec, rows, plan.intervals[-1])


@pytest.mark.parametrize("host", ["monet", "lvr", "ilvr", "ivtlr"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.no_grad()
def test_export_matches_packed_inference(host, dtype, tmp_path, monkeypatch):
    import hashlib
    from latent_transition.training.adapters import projection
    from latent_transition.hosts.native.monet.vllm.routing import RoutedWeights, SITES

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "environments" / (host + "-vllm"))
    )
    torch.manual_seed(5)
    layers = nn.ModuleList(layer() for _ in range(36 if host == "ivtlr" else 28))
    for block in layers:
        block.self_attn.q_size = block.self_attn.kv_size = 4
    experts = Experts(layers, host, 0).eval()
    for param in experts.parameters():
        param.normal_(0, 0.2)
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(layers=layers)),
        config=SimpleNamespace(
            text_config=SimpleNamespace(hidden_size=4, intermediate_size=4)
        ),
    )
    path = tmp_path / "adapter.pt"
    torch.save(experts.export(), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if host == "ivtlr":
        from ivtlr_weights import Experts as Packed, load_checked

        packed = Packed(load_checked(path, digest)["state"], layers, 4, 4, "cpu", dtype)
    else:
        loader = RoutedWeights
        if host == "lvr":
            from lvr_weights import LVRWeights

            loader = LVRWeights
        elif host == "ilvr":
            from ilvr_weights import ILVRWeights

            loader = ILVRWeights
        packed = loader(path, model, "cpu", dtype, digest)
    x = torch.tensor([[1.0, -1.0, 2.0, 3.0], [-1.0, 1.0, -2.0, -3.0]])
    x = x.to(dtype)
    # The trainer uses a two-output gate, the worker two one-output gates.
    # Their FP32 matrix products can round differently.
    tolerance = 4 * torch.finfo(dtype).eps if dtype == torch.float32 else 0
    routes, scale = packed.decide(x)
    assert set(routes.tolist()) == {0, 1}
    with (
        torch.autocast("cpu", dtype=dtype, enabled=dtype != torch.float32),
        experts.slot(),
    ):
        for i in range(experts.start, len(layers)):
            for site in SITES:
                module = projection(layers[i], site)
                actual = module(x[:, None])[:, 0]
                expected = nn.functional.linear(x, module.weight) + packed.delta(
                    i, site, x, routes, scale
                )
                torch.testing.assert_close(actual, expected, rtol=0, atol=tolerance)
        assert torch.equal(experts.record[1], routes)
        torch.testing.assert_close(
            experts.record[2], scale.float(), atol=tolerance, rtol=0
        )


def test_attention_replay_matches_sdpa(monkeypatch):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from latent_transition.training.host import checkpoint_attention

    config = SimpleNamespace(_attn_implementation="sdpa")
    attention = SimpleNamespace(config=config, num_key_value_groups=2, is_causal=True)
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "scolta_checkpointed_sdpa", None)
    checkpoint_attention([SimpleNamespace(self_attn=attention)])
    assert config._attn_implementation == "sdpa"
    plain = ALL_ATTENTION_FUNCTIONS["sdpa"]
    replay = ALL_ATTENTION_FUNCTIONS[attention.config._attn_implementation]
    tensors = [
        torch.randn(2, h, n, 8, requires_grad=True)
        for h, n in [(4, 1), (2, 11), (2, 11)]
    ]
    mask = torch.ones(2, 1, 1, 11, dtype=torch.bool)
    mask[0, :, :, :3] = False

    def run(fn):
        out, _ = fn(attention, *tensors, mask, dropout=0.0, scaling=8**-0.5)
        return (out, *torch.autograd.grad(out.square().sum(), tensors))

    for expected, actual in zip(run(plain), run(replay), strict=True):
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)
    with torch.no_grad():
        torch.testing.assert_close(
            plain(attention, *tensors, mask)[0], replay(attention, *tensors, mask)[0]
        )
