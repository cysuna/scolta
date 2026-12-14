"""Round-trip synthetic training data through the public preparation and check commands."""

import json
from pathlib import Path
import sys

import pytest

import train
from latent_transition.training import prepare
from latent_transition.training.engine import dataset


def test_prepare_and_preflight(tmp_path, monkeypatch, capsys):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    cfg = json.loads((Path(train.ROOT) / "configs/training.json").read_text())
    for phase in cfg["intervals"]:
        phase.update(steps=2, batch_size=2, warmup_steps=0, sample_offset=0)
        if "short_path" in phase:
            phase["guide"] = [[1, 0.1], [2, 0]]
            short = phase["short_path"]
            short["steps"] = 2
            if "anchor_steps" in short:
                short["anchor_steps"] = 1
    path = tmp_path / "schedule.json"
    path.write_text(json.dumps(cfg))
    ids = list("abcd")
    rationale = "These objects have different colors. The answer is A."
    rows = [
        dict(
            id=i,
            question="Which?",
            context="",
            choices=[" Red ", "Blue"],
            answer="A",
            rationale=rationale,
        )
        for i in ids
    ]
    for i in ids:
        (tmp_path / (i + ".jpg")).touch()
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "train-0.parquet")
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "test-0.parquet")
    labels = [dict(id=i, route=[0] * 8, secondary=[-1] * 8) for i in ids]
    (tmp_path / "train.json").write_text(json.dumps(labels))
    spec = [
        dict(k=3, rows=[dict(id="a", spans=[[0, 13]]), dict(id="b", spans=[])]),
        dict(k=1, rows=[dict(id="d"), dict(id="c")]),
    ]
    (tmp_path / "final_batches.json").write_text(json.dumps(spec))
    host_order = tmp_path / "lvr-orders.json"
    host_order.write_text(json.dumps({"initialize": ids[::-1]}))
    out = tmp_path / "out"
    common = ["--config", str(path), "--host", "lvr"]
    argv = [
        "prepare",
        *common,
        "--metadata",
        str(tmp_path),
        "--parquet",
        str(tmp_path),
        "--image-dir",
        str(tmp_path),
        "--output",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    prepare.main()
    orders = out / "orders.json"
    data = out / "train.jsonl"
    assert json.loads(orders.read_text()) == {
        "initialize": ids[::-1],
        "joint": list("abdc"),
    }
    records = dataset(data)
    assert records[0]["steps"] == ["These objects have different colors."]
    assert records[0]["anchor"] == "These objects"
    assert "A. Red\nB. Blue" in records[0]["prompt"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            *common,
            "--data",
            str(data),
            "--orders",
            str(orders),
            "--check-data",
        ],
    )
    train.main()
    assert "4 examples, 8 updates" in capsys.readouterr().out
    host_order.write_text(json.dumps({"joint": ids}))
    monkeypatch.setattr(sys, "argv", argv[:-1] + [str(tmp_path / "conflict")])
    with pytest.raises(ValueError, match="Conflicting"):
        prepare.main()
    assert not (tmp_path / "conflict").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"images": []},
        {"images": ["x.jpg"]},
        {"id": None},
        {"prompt": " "},
        {"route": None},
    ],
)
def test_reject_invalid_records(tmp_path, change):
    (tmp_path / "x.jpg").touch()
    row = dict(
        id="a",
        image="x.jpg",
        prompt="Q",
        answer="A",
        choice_count=2,
        route=[0] * 8,
        secondary=[0] * 8,
    )
    data = tmp_path / "rows.jsonl"
    data.write_text(json.dumps(dict(row, **change)))
    with pytest.raises(ValueError):
        dataset(data)
