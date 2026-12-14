"""Reconstruct local training JSONL from M3CoT train shards and route annotations."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re


from .schedule import load_schedule

CONCLUSION = re.compile(
    r"\b(?:option|choice|answer|correct|incorrect|conclude|conclusion|consequently|therefore|thus|hence|in summary|in conclusion)\b|\b(?:figure|statement)\s+[A-E]\b",
    re.I,
)
PREFIX = re.compile(r"^\s*(?:[-*•]|(?:step\s+)?\d+[.):\-])\s*", re.I)


def training_prompt(row):
    context = (row.get("context") or row.get("hint") or "").strip()
    parts = [f"Context:\n{context}"] if context else []
    choices = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(row["choices"]))
    parts.extend(
        [
            row["question"].strip(),
            "Options:\n" + choices,
            "Answer with the option's letter from the given choices directly.",
        ]
    )
    return "\n\n".join(parts)


def split_steps(text):
    parts = [line.strip() for line in text.splitlines() if line.strip()]
    if len(parts) < 2:
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
    steps = []
    for part in parts[:-1]:
        step = PREFIX.sub("", part.strip()).strip()
        if 4 <= len(step.split()) <= 64 and not CONCLUSION.search(step):
            steps.append(step)
    return steps


def joint_order(batches, rows, phase):
    ids = []
    if len(batches) != phase.steps:
        raise ValueError("Unexpected joint batch count")
    for index, batch in enumerate(batches, 1):
        settings = phase.update(index)
        if (
            batch["k"] != settings.get("depth")
            or len(batch["rows"]) != phase.batch_size
        ):
            raise ValueError(f"Joint batch {index} disagrees with schedule")
        for j, item in enumerate(batch["rows"]):
            key = item["id"]
            ids.append(key)
            row = rows[key]
            if settings["anchor"] and j < settings["rows"]:
                text = row["rationale"] or ""
                spans = item["spans"]
                if any(not 0 <= a < b <= len(text) for a, b in spans):
                    raise ValueError(f"Invalid anchor spans for {key}")
                row["anchor"] = "".join(text[a:b] for a, b in spans)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate joint example")
    return ids


def main():
    import pyarrow.parquet as pq

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parquet", "metadata", "image-dir", "output", "config"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--host", required=True)
    args = p.parse_args()
    plan = load_schedule(args.config, args.host)
    phase = next(i for i in plan.intervals if i.name == "joint")
    columns = ["id", "question", "context", "choices", "answer", "rationale"]
    rows = {}
    for shard in sorted(args.parquet.glob("train*.parquet")):
        for row in pq.read_table(shard, columns=columns).to_pylist():
            key = row["id"]
            if key in rows:
                raise ValueError(f"Duplicate source id {key}")
            rows[key] = row
    labels = json.loads((args.metadata / "train.json").read_text())
    batches = json.loads((args.metadata / "final_batches.json").read_text())
    order = joint_order(batches, rows, phase)
    seen = set()
    records = []
    for annotation in labels:
        key = annotation["id"]
        if not re.fullmatch(r"[\w.-]+", key) or key in seen:
            raise ValueError(f"Invalid annotation id {key}")
        seen.add(key)
        row = rows[key]
        row["choices"] = [c.strip() for c in row["choices"]]
        image = args.image_dir / (key + ".jpg")
        if not image.is_file():
            raise FileNotFoundError(image)
        selected = (
            hashlib.sha256(("four-host-step-v1/" + key).encode()).digest()[0] < 64
        )
        record = dict(
            id=key,
            route=annotation["route"],
            secondary=annotation["secondary"],
            image=os.path.relpath(image, args.output),
            prompt=training_prompt(row),
            choice_count=len(row["choices"]),
            answer=row["answer"],
            steps=split_steps(row["rationale"] or ""),
            selected=selected,
        )
        if "anchor" in row:
            record["anchor"] = row["anchor"]
        records.append(json.dumps(record, ensure_ascii=False))
    if not set(order) <= seen:
        raise ValueError("Missing joint annotations")
    orders = {"joint": order}
    extra = args.metadata / f"{args.host}-orders.json"
    if extra.is_file():
        host_orders = json.loads(extra.read_text())
        if not isinstance(host_orders, dict):
            raise ValueError("Expected an object of interval orders")
        if "joint" in host_orders and host_orders["joint"] != order:
            raise ValueError("Conflicting joint order")
        orders.update(host_orders)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "train.jsonl").write_text("\n".join(records) + "\n", encoding="utf8")
    (args.output / "orders.json").write_text(json.dumps(orders) + "\n")
    print(f"Prepared {len(records)} examples in {args.output}")


if __name__ == "__main__":
    main()
