"""Frozen IVT-LR parent and latent-only SCoLTA weights for a TP=1 Qwen3-VL."""

import hashlib
from pathlib import Path
from latent_transition.weights import SHA256

import torch
from torch.nn import functional as F

from latent_transition.hosts.native.monet.vllm.routing import RoutedWeights, SITES

PARENT_SHA = SHA256["ivtlr-parent"]
SCOLTA_SHA = SHA256["ivtlr"]
BASE_CONFIG_SHA = "0d40927d1989d5d624591e4fb7786df2ccae440e41a2c488dd949226e45f9fed"
PREFIX = "base_causallm.base_model.model.model.language_model.layers."


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {path}")
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu")


def take(state, key, shape, device, dtype):
    weight = state.pop(key)
    if weight.shape != shape or not weight.is_floating_point():
        raise ValueError(f"Invalid {key}: {weight.shape}, {weight.dtype}")
    return weight.to(device=device, dtype=dtype)


def site_shapes(layer, hidden, intermediate):
    q, kv = layer.self_attn.q_size, layer.self_attn.kv_size
    return dict(q_proj=(hidden, q), k_proj=(hidden, kv), v_proj=(hidden, kv),
                o_proj=(q, hidden), down_proj=(intermediate, hidden),
                gate_proj=(hidden, intermediate), up_proj=(hidden, intermediate))


def key(i, site):
    block = "self_attn" if site in SITES[:4] else "mlp"
    return f"{PREFIX}{i}.{block}.{site}"


class Experts(RoutedWeights):
    def __init__(self, state, layers, hidden, intermediate, device, dtype):
        state = state.copy()
        def grab(name, shape):
            return take(state, name, shape, device, dtype)
        self.router = grab("routed8_router.weight", (2, hidden))
        self.gates = []
        self.banks = {}
        first = len(layers) - 8
        for role in ("e", "r"):
            gate = key(first, "q_proj") + f".er_v5_{role}_residual.adaptive_gate."
            self.gates.append((grab(gate + "weight", (1, hidden)), grab(gate + "bias", (1,))))
        for i, layer in enumerate(layers[first:], first):
            shapes = site_shapes(layer, hidden, intermediate)
            for site in SITES:
                in_dim, out_dim = shapes[site]
                bank = []
                for role in ("e", "r"):
                    prefix = key(i, site) + f".er_v5_{role}_residual.lora_"
                    bank.append((grab(prefix + "A.weight", (8, in_dim)),
                                 grab(prefix + "B.weight", (out_dim, 8))))
                self.banks[i, site] = bank
        if state:
            raise ValueError(f"Unused IVT-LR expert weights: {list(state)[:3]}")

    def decide(self, normalized):
        route = F.linear(normalized, self.router).float().softmax(-1).argmax(-1)
        state = normalized.float()
        normalized_gate = state * torch.rsqrt(state.square().mean(-1, keepdim=True) + 1e-6)
        # Native evaluation runs F.linear under BF16 autocast, even with explicit float inputs.
        scores = torch.cat([F.linear(normalized_gate.to(w.dtype), w, b)
                            for w, b in self.gates], -1)
        return route, (2 * scores.sigmoid()).gather(1, route[:, None])


def parent_hook(pairs):
    def hook(module, args, outputs):
        result, bias = outputs
        deltas = [F.linear(F.linear(args[0], a), b) * 2 for a, b in pairs]
        return result + torch.cat(deltas, dim=-1), bias
    return hook


class Projector:
    def __init__(self, state, hidden, device, dtype):
        shapes = {f"latent_{kind}_norm.{parameter}": (hidden,)
                  for kind in ("write", "output") for parameter in ("bias", "weight")}
        shapes.update({"latent_projector.weight": (hidden, hidden), "latent_projector.bias": (hidden,),
                       "latent_step_embeddings": (8, hidden), "latent_type_embedding": (hidden,),
                       "latent_gate_logits": (8,)})
        self.w = {name: take(state, name, shape, device, dtype) for name, shape in shapes.items()}

    def __call__(self, hidden, marker, steps):
        w = self.w
        def norm(x, name):
            return F.layer_norm(x, (x.size(-1),), w[name+".weight"], w[name+".bias"], 1e-5)
        projected = F.linear(norm(hidden, "latent_write_norm"), w["latent_projector.weight"],
                             w["latent_projector.bias"])
        projected = norm(projected, "latent_output_norm")
        step = w["latent_step_embeddings"].index_select(0, steps)
        kind = w["latent_type_embedding"]
        gate = w["latent_gate_logits"].index_select(0, steps).sigmoid()[:, None]
        return gate * (projected + step + kind) + (1 - gate) * (marker + step + kind)


def install_parent(model, state, device, dtype):
    state = state.copy()
    layers = model.language_model.model.layers
    cfg = model.config.text_config
    if len(layers) != 36 or cfg.hidden_size != 4096:
        raise ValueError("Expected Qwen3-VL-8B text decoder")
    projector = Projector(state, cfg.hidden_size, device, dtype)
    for i, layer in enumerate(layers):
        shapes = site_shapes(layer, cfg.hidden_size, cfg.intermediate_size)
        for module, sites in [(layer.self_attn.qkv_proj, SITES[:3]),
                              (layer.self_attn.o_proj, ("o_proj",)),
                              (layer.mlp.gate_up_proj, ("gate_proj", "up_proj")),
                              (layer.mlp.down_proj, ("down_proj",))]:
            bank = []
            for site in sites:
                n_in, n_out = shapes[site]
                prefix = key(i, site) + ".lora_"
                bank.append((take(state, prefix+"A.default.weight", (64,n_in), device,dtype),
                             take(state, prefix+"B.default.weight", (n_out,64), device,dtype)))
            module.register_forward_hook(parent_hook(bank))
    if state:
        raise ValueError(f"Unused frozen parent weights: {list(state)[:3]}")
    return projector
