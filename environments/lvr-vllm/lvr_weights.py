"""Load LVR's original dual-rank8 checkpoint into the shared packed projection kernels."""

import hashlib
from pathlib import Path

import torch
from latent_transition.hosts.native.monet.vllm.routing import RoutedWeights, SITES


class LVRWeights(RoutedWeights):
    def __init__(self, path, model, device, dtype, expected_sha):
        path = Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
            raise ValueError("LVR checkpoint digest mismatch")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        cfg = payload["config"]
        layers = model.language_model.model.layers
        text = model.config.text_config
        if (
            payload["format"] != "lvr_er_v5_5_routed_lora_v2"
            or not cfg["adaptive_residual_gate"]
            or cfg["adaptive_residual_gate_max"] != 2
            or (cfg["rank"], cfg["alpha"], cfg["target_last_n_layers"]) != (8, 16, 8)
            or tuple(cfg["target_modules"]) != SITES
            or len(layers) != 28
            or cfg["hidden_size"] != text.hidden_size
        ):
            raise ValueError(
                "LVR checkpoint topology differs from the eight-layer SCoLTA recipe"
            )
        state = payload["state_dict"].copy()
        hidden = text.hidden_size

        def take(key, shape):
            value = state.pop("model.language_model." + key)
            if (
                tuple(value.shape) != tuple(shape)
                or not value.is_floating_point()
                or not value.isfinite().all()
            ):
                raise ValueError(f"Invalid LVR parameter {key}")
            return value.to(device=device, dtype=dtype)

        self.router = take("er_v5_router.weight", (2, hidden))
        self.gates = [
            (
                take(f"er_v5_{r}_gate.proj.weight", (1, hidden)),
                take(f"er_v5_{r}_gate.proj.bias", (1,)),
            )
            for r in ("e", "r")
        ]
        self.banks = {}
        for i, layer in enumerate(layers[-8:], len(layers) - 8):
            attn = layer.self_attn
            dims = [
                (hidden, attn.q_size),
                (hidden, attn.kv_size),
                (hidden, attn.kv_size),
                (attn.q_size, hidden),
                (text.intermediate_size, hidden),
            ]
            for site, (n_in, n_out) in zip(SITES, dims, strict=True):
                parent = "mlp" if site == "down_proj" else "self_attn"
                prefix = f"layers.{i}.{parent}.{site}.er_v5_"
                self.banks[i, site] = [
                    (
                        take(prefix + r + "_residual.lora_A.weight", (8, n_in)),
                        take(prefix + r + "_residual.lora_B.weight", (n_out, 8)),
                    )
                    for r in ("e", "r")
                ]
        if state:
            raise ValueError(f"Unexpected LVR checkpoint parameters: {list(state)[:3]}")
