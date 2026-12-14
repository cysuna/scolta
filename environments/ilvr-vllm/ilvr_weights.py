"""Load the ILVR-native SCoLTA state into the shared packed projection kernels."""

import hashlib
from pathlib import Path
from latent_transition.weights import SHA256

import torch
from latent_transition.hosts.native.monet.vllm.routing import RoutedWeights, SITES

REVISION = "2df810d874a02000e940394d1356c44f48e55563"
FORWARD = "7961e7841bb5aae550e42ccb13e2de8e4802057a0e8878baf5fe224f97e37002"
COMMON_SHA = SHA256["ilvr"]


class ILVRWeights(RoutedWeights):
    def __init__(self, checkpoint, model, device, dtype, expected_sha):
        path = Path(checkpoint)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
            raise ValueError("ILVR adapter SHA-256 mismatch")
        data = torch.load(path, weights_only=True, map_location="cpu")
        layers = model.language_model.model.layers
        cfg = model.config.text_config
        if data.get("format") == "scolta_v1":
            if (
                data["host"],
                data["rank"],
                data["layers"],
                tuple(data["sites"]),
                len(layers),
            ) != ("ilvr", 8, 8, SITES, 28):
                raise ValueError("Invalid trained adapter")
        elif (
            data["host"],
            data["base_revision"],
            data["forward_sha"],
            data["rank"],
            data["layers"],
            tuple(data["sites"]),
            len(layers),
        ) != ("ilvr", REVISION, FORWARD, 8, 8, SITES, 28):
            raise ValueError("Unexpected ILVR architecture or checkpoint metadata")
        state = data["state"].copy()

        def take(key, shape):
            value = state.pop("model." + key)
            if (
                tuple(value.shape) != shape
                or not value.is_floating_point()
                or not value.isfinite().all()
            ):
                raise ValueError(f"Invalid ILVR weight {key}")
            return value.to(device=device, dtype=dtype)

        h = cfg.hidden_size
        self.router = take("er_v5_router.weight", (2, h))
        self.gates = [
            (
                take(f"er_v5_{r}_gate.proj.weight", (1, h)),
                take(f"er_v5_{r}_gate.proj.bias", (1,)),
            )
            for r in ("e", "r")
        ]
        self.banks = {}
        for i in range(len(layers) - 8, len(layers)):
            attn = layers[i].self_attn
            shapes = [
                (h, attn.q_size),
                (h, attn.kv_size),
                (h, attn.kv_size),
                (attn.q_size, h),
                (cfg.intermediate_size, h),
            ]
            for site, (width, out) in zip(SITES, shapes, strict=True):
                parent = "mlp" if site == "down_proj" else "self_attn"
                prefix = f"layers.{i}.{parent}.{site}.er_v5_"
                self.banks[i, site] = [
                    (
                        take(f"{prefix}{r}_residual.lora_A.weight", (8, width)),
                        take(f"{prefix}{r}_residual.lora_B.weight", (out, 8)),
                    )
                    for r in ("e", "r")
                ]
        if state:
            raise ValueError(f"Unconsumed ILVR parameters {list(state)[:5]}")
