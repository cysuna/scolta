"""Verify local weights or download a matching checkpoint over HTTPS."""
import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import urlopen

from src.latent_transition.weights import SHA256


def verify(stream, expected, destination=None):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
        if destination is not None:
            destination.write(block)
    if digest.hexdigest() != expected:
        raise ValueError("Checkpoint SHA-256 mismatch")


def download(url, path, expected):
    if urlsplit(url).scheme != "https":
        raise ValueError("Use an HTTPS download URL")
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=60) as response:
        if urlsplit(response.geturl()).scheme != "https":
            raise ValueError("Expected an HTTPS response")
        with NamedTemporaryFile(dir=path.parent) as temp:
            verify(response, expected, temp)
            temp.flush()
            path.hardlink_to(temp.name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=SHA256)
    p.add_argument("path", type=Path)
    p.add_argument("--url", help="Direct HTTPS URL to download into a new file")
    args = p.parse_args()
    expected = SHA256[args.name]
    try:
        if args.url:
            download(args.url, args.path, expected)
        else:
            with args.path.open("rb") as stream:
                verify(stream, expected)
    except (OSError, ValueError) as error:
        p.error(str(error))
    print(f"{args.name} verified ({expected})")


if __name__ == "__main__":
    main()
