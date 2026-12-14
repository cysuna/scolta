"""Train SCoLTA adapters on one CUDA GPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", required=True, choices=["monet", "lvr", "ilvr", "ivtlr"])
    p.add_argument("--config", type=Path, default=ROOT / "configs/training.json")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model-path", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--check-data",
        action="store_true",
        help="Validate records and all scheduled batches on CPU",
    )
    p.add_argument("--parent", type=Path)
    p.add_argument("--orders", type=Path)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="Use deterministic CUDA kernels for reproducibility checks",
    )
    args = p.parse_args()
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if not args.check_data and not (args.output and args.model_path):
        p.error("Training requires --model-path and --output")
    if not args.check_data and (args.host == "ivtlr") != bool(args.parent):
        p.error("Only IVT-LR requires --parent")
    sys.path[:0] = [
        str(ROOT / "src"),
        str(ROOT / "environments" / (args.host + "-vllm")),
    ]
    import torch
    from latent_transition.training.engine import batches, dataset, train
    from latent_transition.training.host import Host
    from latent_transition.training.schedule import load_schedule

    if args.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
    plan = load_schedule(args.config, args.host)
    if (
        args.save_every < 0
        or args.stop_after is not None
        and not 1 <= args.stop_after <= plan.total_steps
    ):
        p.error("Invalid checkpoint interval")
    rows = dataset(args.data)
    orders = json.loads(args.orders.read_text()) if args.orders else {}
    stream = list(batches(plan, rows, orders))

    if args.check_data:
        print(f"{args.host}: {len(rows)} examples, {len(stream)} updates")
        return

    def digest(f):
        return hashlib.sha256(f.read_bytes()).hexdigest() if f else None

    identity = dict(
        host=args.host,
        deterministic=args.deterministic,
        base=digest(args.model_path / "config.json"),
        data=digest(args.data),
        orders=digest(args.orders),
        config=digest(args.config),
        parent=digest(args.parent),
    )
    if not torch.cuda.is_available():
        p.error("CUDA required")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        p.error("This training configuration requires a BF16-capable CUDA GPU")
    if not args.resume:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "training.json").write_bytes(args.config.read_bytes())
    torch.manual_seed(plan.seed)
    host = Host(args.host, args.model_path, args.parent, plan.dropout)
    train(
        host,
        plan,
        stream,
        args.output,
        identity,
        args.resume,
        args.save_every,
        args.stop_after,
    )


if __name__ == "__main__":
    main()
