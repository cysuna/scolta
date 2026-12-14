import json
from pathlib import Path

import pytest

from latent_transition.training.schedule import load_schedule

CONFIG = Path(__file__).resolve().parents[1] / "configs/training.json"


@pytest.mark.parametrize("host", ["monet", "lvr", "ilvr", "ivtlr"])
def test_reference_schedule(host):
    schedule = load_schedule(CONFIG, host)
    assert schedule.total_steps == sum(1 for _ in schedule.updates()) == 2128
    init, refine, calibrate, joint = schedule.intervals
    assert [p.warmup_steps for p in schedule.intervals] == [80, 10, 10, 8]
    assert init.update(1)["loss"]["guide"] == 0.1
    assert init.update(199)["loss"]["guide"] == pytest.approx(0.1 / 199)
    assert init.update(200)["loss"]["guide"] == 0
    assert init.update(400)["depth"] == 7
    assert "depth" not in init.update(401)
    assert refine.update(1)["loss"]["strength"] == 0.01
    assert calibrate.update(9)["probe_position"] == 0
    assert joint.update(24)["anchor"] and not joint.update(25)["anchor"]
    assert joint.update(25)["loss"]["guide"] == pytest.approx(0.039)
    assert joint.update(64)["loss"]["guide"] == 0
    assert joint.update(128)["loss"]["conditioned_answer"] == (
        0.1 if host == "lvr" else 0
    )


def test_schedule_changes_without_code(tmp_path):
    raw = json.loads(CONFIG.read_text())
    raw["intervals"] = [
        dict(raw["intervals"][1], name="custom", steps=9, warmup_steps=3)
    ]
    path = tmp_path / "custom.json"
    path.write_text(json.dumps(raw))
    schedule = load_schedule(path, "ilvr")
    assert len(list(schedule.updates())) == 9
    (phase,) = schedule.intervals
    assert [phase.lr_factor(i) for i in (0, 3, 6, 9)] == [0, 1, 0.5, 0]
    raw["intervals"][0]["warmup_steps"] = 9
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        load_schedule(path, "ilvr")


def test_trainable_groups_and_lr():
    import torch

    schedule = load_schedule(CONFIG, "monet")
    adapter, router = (
        torch.nn.Parameter(torch.ones(1)),
        torch.nn.Parameter(torch.ones(1)),
    )
    groups = {
        "adapter": [("expert.weight", adapter)],
        "router": [("router.weight", router)],
    }
    calibrate, joint = schedule.intervals[-2:]
    schedule.build_optimizer(calibrate, groups)
    assert not adapter.requires_grad and router.requires_grad
    opt, lr = schedule.build_optimizer(joint, groups)
    assert adapter.requires_grad and router.requires_grad
    for _ in range(joint.warmup_steps):
        opt.step()
        lr.step()
    assert lr.get_last_lr() == [8e-6, 4e-6]


@pytest.mark.parametrize(
    "index,change",
    [
        (2, {"probe_positions": [8]}),
        (2, {"learning_rates": {"adapter": 1e-5}}),
        (1, {"loss": {"answer": 1}}),
        (0, {"short_path": {"steps": 1, "depths": [9], "text": 0.1}}),
        (
            3,
            {
                "short_path": {
                    "steps": 2,
                    "depths": [1],
                    "anchor_steps": 1,
                    "anchor_depths": [1],
                    "rows": 3,
                    "text": 0.1,
                }
            },
        ),
    ],
)
def test_invalid_intervals(index, change):
    from dataclasses import replace

    phase = load_schedule(CONFIG, "monet").intervals[index]
    with pytest.raises(ValueError):
        replace(phase, **change)
