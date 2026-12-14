import pytest
from inference import request


def test_free_question(tmp_path):
    image = tmp_path / "photo.jpg"
    image.touch()
    row = request("1", [image], "Describe this image.")
    assert row["question"] == "Describe this image."
    with pytest.raises(ValueError):
        request("1", [], "Describe.")


@pytest.mark.parametrize("host", ["monet", "lvr", "ilvr", "ivtlr"])
@pytest.mark.parametrize(
    "frozen,custom", [(False, False), (True, False), (False, True)]
)
def test_batch_dispatch(tmp_path, monkeypatch, host, frozen, custom):
    import json
    import sys
    from pathlib import Path
    import inference

    source = tmp_path / "input.jsonl"
    output = tmp_path / "out.jsonl"
    (tmp_path / "a.jpg").touch()
    (tmp_path / "b.jpg").touch()
    source.write_text(
        '{"image":"a.jpg","question":"Color?"}\n'
        '{"id":"pair","images":["a.jpg","b.jpg"],"question":"Difference?"}\n'
    )

    def run(cmd, **kwargs):
        assert ("--frozen-host" in cmd) == frozen
        assert ("--sha256" in cmd) == custom
        if custom:
            assert cmd[cmd.index("--sha256") + 1] == "a" * 64
        assert ("--checkpoint" in cmd) != frozen
        assert Path(cmd[1]).parent.name == host + "-vllm"
        assert cmd[cmd.index("--batch") + 1] == "2"
        assert ("--parent" in cmd) == (host == "ivtlr")
        manifest = cmd[cmd.index("--manifest") + 1]
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        assert rows[1]["images"] == [
            str(tmp_path / name) for name in ["a.jpg", "b.jpg"]
        ]
        cmd[cmd.index("--output") + 1].write_text(
            "".join(
                json.dumps(dict(id=r["id"], raw_output="ok", tokens=[])) + "\n"
                for r in rows
            )
        )

    monkeypatch.setattr(inference.subprocess, "run", run)
    argv = [
        "inference.py",
        "--host",
        host,
        "--input",
        str(source),
        "--output",
        str(output),
        "--model-path",
        "model",
        *(["--frozen-host"] if frozen else ["--adapter-path", "adapter"]),
        "--batch",
        "2",
    ]
    if custom:
        argv.extend(["--adapter-sha256", "a" * 64])
    if host == "ivtlr":
        argv.extend(["--parent", "parent"])
    monkeypatch.setattr(sys, "argv", argv)
    inference.main()
    assert [json.loads(line) for line in output.read_text().splitlines()] == [
        dict(id=k, raw_output="ok") for k in [1, "pair"]
    ]


def test_duplicate_id(tmp_path):
    from inference import read_requests

    (tmp_path / "a.jpg").touch()
    source = tmp_path / "input.jsonl"
    source.write_text('{"id":1,"image":"a.jpg","question":"Color?"}\n' * 2)
    with pytest.raises(ValueError, match="duplicate"):
        read_requests(source)


@pytest.mark.parametrize("host", ["monet", "lvr", "ilvr", "ivtlr"])
def test_worker_output(tmp_path, monkeypatch, host):
    import json
    import os
    import sys
    from latent_transition.hosts.generation import worker_main

    manifest = tmp_path / "requests.jsonl"
    output = tmp_path / "answers.jsonl"
    rows = [{"id": 1, "question": "  Color?\n"}, {"id": "two", "question": "形状？"}]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate.py",
            "--model",
            "model",
            "--manifest",
            str(manifest),
            "--output",
            str(output),
            "--batch",
            "2",
            "--dtype",
            "float16",
            "--frozen-host",
            *(["--parent", "parent"] if host == "ivtlr" else []),
        ],
    )

    def serve(args, requests):
        assert requests == rows
        return ["Blue", "三角形"]

    worker_main(host, serve)
    assert [json.loads(line) for line in output.read_text().splitlines()] == [
        {"id": 1, "raw_output": "Blue"},
        {"id": "two", "raw_output": "三角形"},
    ]
