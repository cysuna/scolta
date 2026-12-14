"""User-facing validation and output contracts without loading a model."""

import json
import sys

import pytest

import inference
import weights


@pytest.mark.parametrize("host", inference.HOSTS)
@pytest.mark.parametrize("frozen", [True, False])
def test_single_question(tmp_path, host, frozen, monkeypatch, capsys):
    photos = [tmp_path / "one.jpg", tmp_path / "two.jpg"]
    for p in photos:
        p.touch()
    argv = [
        "inference.py",
        "--host",
        host,
        "--model-path",
        "model",
        "--image",
        *map(str, photos),
        "--question",
        "Which image?",
        "--dtype",
        "bfloat16",
    ]
    argv += ["--frozen-host"] if frozen else ["--adapter-path", "adapter"]
    if host == "ivtlr":
        argv += ["--parent", "parent"]
    monkeypatch.setattr(sys, "argv", argv)

    def run(cmd, **kwargs):
        assert cmd[cmd.index("--dtype") + 1] == "bfloat16"
        out = cmd[cmd.index("--output") + 1]
        row = json.loads((out.parent / "requests.jsonl").read_text())
        assert row == dict(
            id="demo", images=list(map(str, photos)), question="Which image?"
        )
        out.write_text(json.dumps(dict(id="demo", raw_output="第二张")))

    monkeypatch.setattr(inference.subprocess, "run", run)
    inference.main()
    assert capsys.readouterr().out == "第二张\n"


@pytest.mark.parametrize(
    "extra",
    [
        ["--batch", "0"],
        ["--adapter-path", "x"],
        ["--adapter-sha256", "a" * 64],
        ["--parent", "x"],
        ["--host", "ivtlr"],
        ["--output", "used"],
        ["--question", " "],
        ["--dtype", "fp8"],
        ["--input", "in"],
    ],
)
def test_invalid_invocation(tmp_path, monkeypatch, extra):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "image").touch()
    (tmp_path / "used").write_text("keep")
    argv = [
        "inference.py",
        "--host",
        "monet",
        "--model-path",
        "model",
        "--frozen-host",
        "--image",
        "image",
        "--question",
        "Q",
        *extra,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        inference.subprocess,
        "run",
        lambda *a, **kw: pytest.fail("Unexpected model launch"),
    )
    with pytest.raises(SystemExit) as exc:
        inference.main()
    assert exc.value.code == 2
    assert (tmp_path / "used").read_text() == "keep"


@pytest.mark.parametrize(
    "payload",
    [
        "",
        '{"id":"other","raw_output":"A"}',
        '{"id":"demo","raw_output":null}',
        '{"id":"demo","raw_output":"A"}\n{"id":"extra","raw_output":"B"}',
    ],
)
def test_no_partial_results(tmp_path, monkeypatch, payload):
    image = tmp_path / "photo"
    image.touch()
    output = tmp_path / "predictions.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "inference.py",
            "--host",
            "monet",
            "--model-path",
            "model",
            "--adapter-path",
            "x",
            "--image",
            str(image),
            "--question",
            "q",
            "--output",
            str(output),
        ],
    )

    def run(cmd, **kw):
        cmd[cmd.index("--output") + 1].write_text(payload)

    monkeypatch.setattr(inference.subprocess, "run", run)
    with pytest.raises(SystemExit):
        inference.main()
    assert not output.exists()


@pytest.mark.parametrize("url", ["http://example.org/a", "file:///a", ""])
def test_https_only(url, tmp_path, monkeypatch):
    monkeypatch.setattr(
        weights, "urlopen", lambda *a, **kw: pytest.fail("Unexpected connection")
    )
    with pytest.raises(ValueError, match="HTTPS"):
        weights.download(url, tmp_path / "a", "0" * 64)
    assert not list(tmp_path.iterdir())
