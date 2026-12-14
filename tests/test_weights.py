import hashlib
from io import BytesIO

import pytest
import weights


def test_verified_download(tmp_path, monkeypatch):
    path = tmp_path / "weights.pt"
    data = b"test checkpoint"
    url = "https://example.org/model.pt"

    def response(*args, **kwargs):
        stream = BytesIO(data)
        stream.geturl = lambda: url
        return stream

    monkeypatch.setattr(weights, "urlopen", response)
    with pytest.raises(ValueError):
        weights.download(url, path, "0" * 64)
    assert not list(tmp_path.iterdir())
    digest = hashlib.sha256(data).hexdigest()
    weights.download(url, path, digest)
    assert path.read_bytes() == data
    with pytest.raises(FileExistsError):
        weights.download(url, path, digest)


def test_identities():
    assert set(weights.SHA256) == {"monet", "lvr", "ilvr", "ivtlr", "ivtlr-parent"}
    assert all(len(bytes.fromhex(h)) == 32 for h in weights.SHA256.values())


def test_non_https_response_rejected(tmp_path, monkeypatch):
    stream = BytesIO(b"data")
    stream.geturl = lambda: "http://example.org/file"
    monkeypatch.setattr(weights, "urlopen", lambda *a, **kw: stream)
    with pytest.raises(ValueError, match="HTTPS"):
        weights.download("https://example.org/file", tmp_path / "file", "0" * 64)
    assert not list(tmp_path.iterdir())
