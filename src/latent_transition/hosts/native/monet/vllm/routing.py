"""Monet's latent-only, per-row dual rank-eight projections on a packed vLLM batch."""

import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

SITES = ("q_proj", "k_proj", "v_proj", "o_proj", "down_proj")
STEPS = 8


class RoutedWeights:
    # Fixed-depth LVR, ILVR and IVT-LR subclasses share the packed hooks.
    depth = 8

    def __init__(self, checkpoint, model, device, dtype, expected_sha):
        path = Path(checkpoint)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
            raise ValueError("Monet adapter SHA-256 mismatch")
        data = torch.load(path, weights_only=True, map_location="cpu")
        cfg = data["config"]
        self.depth = cfg["target_last_n_layers"]
        layers = model.language_model.model.layers
        hidden = model.config.text_config.hidden_size
        if (
            data["format"] != "monet_er_v5_5_routed_lora_v2"
            or cfg["hidden_size"] != hidden
            or not cfg["adaptive_residual_gate"]
            or cfg.get("router_step_bias_max_steps", 0)
            or (cfg["rank"], cfg["alpha"]) != (8, 16)
            or self.depth not in (8, 16, 22, 28)
            or tuple(cfg["target_modules"]) != SITES
            or len(layers) != 28
        ):
            raise ValueError(
                "Expected the five-site, supported-depth Monet SCoLTA checkpoint"
            )
        tensors = data["state_dict"].copy()

        def take(name, shape):
            weight = tensors.pop("model.language_model." + name)
            if (
                tuple(weight.shape) != tuple(shape)
                or not weight.is_floating_point()
                or not weight.isfinite().all()
            ):
                raise ValueError(f"Invalid Monet parameter {name}")
            return weight.to(device=device, dtype=dtype)

        self.router = take("er_v5_router.weight", (2, hidden))
        self.gates = [
            (
                take(f"er_v5_{role}_gate.proj.weight", (1, hidden)),
                take(f"er_v5_{role}_gate.proj.bias", (1,)),
            )
            for role in ("e", "r")
        ]
        self.banks = {}
        for i, layer in enumerate(layers[-self.depth :], len(layers) - self.depth):
            attn = layer.self_attn
            for site, n_in, n_out in [
                ("q_proj", hidden, attn.q_size),
                ("k_proj", hidden, attn.kv_size),
                ("v_proj", hidden, attn.kv_size),
                ("o_proj", attn.q_size, hidden),
                ("down_proj", model.config.text_config.intermediate_size, hidden),
            ]:
                parent = "mlp" if site == "down_proj" else "self_attn"
                prefix = f"layers.{i}.{parent}.{site}.er_v5_"
                self.banks[i, site] = [
                    (
                        take(prefix + role + "_residual.lora_A.weight", (8, n_in)),
                        take(prefix + role + "_residual.lora_B.weight", (n_out, 8)),
                    )
                    for role in ("e", "r")
                ]
        if tensors:
            raise ValueError(f"Unconsumed adapter parameters: {list(tensors)[:4]}")

    def decide(self, normalized):
        logits = F.linear(normalized, self.router)
        route = logits.float().softmax(-1).argmax(-1)
        scales = torch.cat(
            [2 * torch.sigmoid(F.linear(normalized, w, b)) for w, b in self.gates],
            dim=-1,
        )
        return route, scales.gather(1, route[:, None])

    def delta(self, layer, site, inputs, route, scale):
        e, r = self.banks[layer, site]
        evidence = F.linear(F.linear(inputs, e[0]), e[1]) * 2
        reason = F.linear(F.linear(inputs, r[0]), r[1]) * 2
        return torch.where(route[:, None].bool(), reason, evidence) * scale

    def residual(self, layer, sites, inputs, route, scale):
        return torch.cat(
            [self.delta(layer, site, inputs, route, scale) for site in sites], dim=-1
        )


class FrozenRows:
    """Keep the host's feedback indices without installing any adapter hooks."""

    rows = None

    def reset(self):
        self.rows = None


class PackedRouting:
    """Indices address this forward's packed tokens, never persistent batch rows."""

    def __init__(self, layers, weights):
        self.depth = weights.depth
        expected = {
            (i, site)
            for i in range(len(layers) - self.depth, len(layers))
            for site in SITES
        }
        if set(weights.banks) != expected:
            raise ValueError("Adapter banks do not cover the declared layer range")
        self.weights = weights
        self.rows = self.route = self.strength = None
        for i, layer in enumerate(layers[-self.depth :], len(layers) - self.depth):
            # qkv's input is vLLM's materialized normalized state after the
            # residual addition. Reading the layer input misses that addition.
            if i == len(layers) - self.depth:
                layer.self_attn.qkv_proj.register_forward_pre_hook(self.choose)
            layer.self_attn.qkv_proj.register_forward_hook(self.project(i, SITES[:3]))
            layer.self_attn.o_proj.register_forward_hook(self.project(i, ("o_proj",)))
            layer.mlp.down_proj.register_forward_hook(self.project(i, ("down_proj",)))

    def choose(self, module, args):
        if self.rows is not None:
            self.route, self.strength = self.weights.decide(
                args[0].index_select(0, self.rows)
            )

    def project(self, layer, sites):
        def hook(module, args, outputs):
            if self.rows is None:
                return
            result, bias = outputs
            inputs = args[0].index_select(0, self.rows)
            delta = self.weights.residual(
                layer, sites, inputs, self.route, self.strength
            )
            result.index_add_(0, self.rows, delta)
            return result, bias

        return hook

    def reset(self):
        self.rows = self.route = self.strength = None
