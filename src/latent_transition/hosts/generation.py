"""Shared entry point for isolated vLLM workers."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path

from PIL import Image
from latent_transition.weights import SHA256


def worker_main(host, serve):
    parser = argparse.ArgumentParser()
    for name in ("model", "manifest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--frozen-host", action="store_true")
    parser.add_argument("--sha256", default=SHA256[host])
    if host == "ivtlr":
        parser.add_argument("--parent", type=Path, required=True)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Expected positive batch size")
    checkpoint = ""
    if args.checkpoint:
        checkpoint = str(args.checkpoint.resolve())
        digest = hashlib.sha256()
        with open(checkpoint, "rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != args.sha256:
            parser.error("Adapter SHA-256 mismatch")

    os.environ["VLLM_USE_V1"] = "1"
    if host == "ivtlr":
        os.environ.update(
            IVTLR_PARENT=str(args.parent),
            IVTLR_ADAPTER_SHA=args.sha256,
            IVTLR_ADAPTER=checkpoint,
        )
    else:
        prefix = {"monet": "SCOLTA_MONET", "lvr": "SCOLTA_LVR", "ilvr": "ILVR"}[host]
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ[prefix + "_CHECKPOINT"] = checkpoint
        os.environ[prefix + "_SHA256"] = args.sha256

    with args.manifest.open(encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    with args.output.open("x", encoding="utf8") as output:
        for row, answer in zip(rows, serve(args, rows), strict=True):
            print(
                json.dumps(dict(id=row["id"], raw_output=answer), ensure_ascii=False),
                file=output,
            )


def engine_for(args, rows, worker, **options):
    from vllm import LLM

    engine = LLM(
        model=str(args.model),
        dtype=args.dtype,
        tensor_parallel_size=1,
        enforce_eager=True,
        enable_prefix_caching=False,
        compilation_config=0,
        max_num_seqs=args.batch,
        max_model_len=8192,
        limit_mm_per_prompt={
            "image": max(len(row["images"]) for row in rows),
            "video": 0,
        },
        worker_cls=worker,
        generation_config="vllm",
        seed=43,
        **options,
    )
    if not hasattr(args, "parent"):
        from .native.monet.vllm.processor import reuse_image_processor

        reuse_image_processor(engine)
    return engine


def generate_tokens(engine, rows, window, sampling, prepare, size=None):
    for start in range(0, len(rows), window):
        group = rows[start : start + window]
        with ExitStack() as stack:
            prompts = []
            for row in group:
                images = []
                for path in row["images"]:
                    with Image.open(path) as source:
                        image = source.convert("RGB")
                    stack.callback(image.close)
                    if size:
                        image = image.resize((size, size), Image.Resampling.BICUBIC)
                        stack.callback(image.close)
                    images.append(image)
                text, processed = prepare(row["question"], images)
                if processed is not images:
                    for image in processed:
                        stack.callback(image.close)
                prompts.append(dict(prompt=text, multi_modal_data={"image": processed}))
            outputs = engine.generate(prompts, sampling, use_tqdm=False)
        for _, out in zip(group, outputs, strict=True):
            yield list(out.outputs[0].token_ids)
