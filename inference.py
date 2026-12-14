"""Run a local SCoLTA host in its own vLLM process."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
HOSTS = ("monet", "lvr", "ilvr", "ivtlr")


def request(key, images, question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("A nonempty question is required")
    if not images or not all(p.is_file() for p in images):
        raise ValueError("Expected one or more local image files")
    return dict(id=key, images=[str(p.resolve()) for p in images], question=question)


def read_requests(path):
    rows = []
    seen = set()
    with path.open(encoding="utf8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or ("image" in row) == ("images" in row):
                raise ValueError(f"Line {number}: specify either image or images")
            key = row.get("id", number)
            if type(key) not in (str, int) or not str(key).strip() or str(key) in seen:
                raise ValueError(f"Line {number}: invalid or duplicate id")
            seen.add(str(key))
            names = row["images"] if "images" in row else [row["image"]]
            if not isinstance(names, list) or not all(
                isinstance(n, str) for n in names
            ):
                raise ValueError(f"Line {number}: invalid image paths")
            rows.append(
                request(key, [path.parent / n for n in names], row.get("question"))
            )
    if not rows:
        raise ValueError("Empty input file")
    return rows


def generate(args, rows, directory):
    worker = ROOT / "environments" / f"{args.host}-vllm"
    manifest = directory / "requests.jsonl"
    output = directory / "predictions.jsonl"
    with manifest.open("w", encoding="utf8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    cmd = [
        sys.executable,
        worker / "generate.py",
        "--model",
        args.model_path,
        "--manifest",
        manifest,
        "--batch",
        str(args.batch),
        "--dtype",
        args.dtype,
        "--output",
        output,
    ]
    if args.frozen_host:
        cmd.append("--frozen-host")
    else:
        cmd.extend(["--checkpoint", args.adapter_path])
        if args.adapter_sha256:
            cmd.extend(["--sha256", args.adapter_sha256])
    if args.host == "ivtlr":
        cmd.extend(["--parent", args.parent])
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), str(worker), *filter(None, [env.get("PYTHONPATH")])]
    )
    subprocess.run(cmd, check=True, env=env, stdout=sys.stderr)
    results = []
    with output.open(encoding="utf8") as stream:
        for row, line in zip(rows, stream, strict=True):
            result = json.loads(line)
            if result.get("id") != row["id"] or not isinstance(
                result.get("raw_output"), str
            ):
                raise ValueError("Missing or misaligned prediction")
            results.append(dict(id=row["id"], raw_output=result["raw_output"]))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", choices=HOSTS, required=True)
    p.add_argument("--model-path", type=Path, required=True)
    model = p.add_mutually_exclusive_group(required=True)
    model.add_argument("--adapter-path", type=Path)
    model.add_argument(
        "--frozen-host", action="store_true", help="Run the host without SCoLTA"
    )
    p.add_argument(
        "--adapter-sha256", help="Expected digest for a locally trained adapter"
    )
    p.add_argument("--parent", type=Path, help="Frozen IVT-LR parent")
    p.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", type=Path, nargs="+")
    mode.add_argument("--input", type=Path, help="JSONL requests")
    p.add_argument("--question")
    p.add_argument("--output", type=Path, help="New JSONL predictions file")
    p.add_argument("--batch", type=int, default=1)
    args = p.parse_args()
    if (args.host == "ivtlr") != bool(args.parent):
        p.error("--parent applies to IVT-LR only and is required for that host")
    if args.adapter_sha256 is not None:
        import re

        if args.frozen_host or not re.fullmatch(r"[0-9a-f]{64}", args.adapter_sha256):
            p.error("Expected lowercase SHA-256 with --adapter-path")
    if args.batch < 1:
        p.error("--batch must be positive")
    if args.input and (args.question is not None or not args.output):
        p.error("Use --input with --output and put questions in the input file")
    if args.output and args.output.exists():
        p.error("Choose a new output path")
    try:
        rows = (
            read_requests(args.input)
            if args.input
            else [request("demo", args.image, args.question)]
        )
        with TemporaryDirectory() as tmp:
            results = generate(args, rows, Path(tmp))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf8") as stream:
                for result in results:
                    print(json.dumps(result, ensure_ascii=False), file=stream)
        else:
            print(results[0]["raw_output"])
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
