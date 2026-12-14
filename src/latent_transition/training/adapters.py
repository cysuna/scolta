"""Trainable low-rank experts. Hooks are active only during latent forwards."""

from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F
from ..hosts.native.monet.vllm.routing import SITES


class Branch(nn.Module):
    def __init__(self, layer, rank, dropout):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.a = nn.Linear(layer.in_features, rank, bias=False)
        self.b = nn.Linear(rank, layer.out_features, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.b(self.a(self.drop(x))) * 2


def projection(layer, site):
    return getattr(layer.self_attn if site in SITES[:4] else layer.mlp, site)


class Experts(nn.Module):
    def __init__(self, layers, host, dropout, rank=8, depth=8):
        super().__init__()
        self.host, self.depth, self.rank = host, depth, rank
        self.start = len(layers) - depth
        if self.start < 0:
            raise ValueError("Insufficient decoder layers")
        self.hidden = layers[-1].self_attn.q_proj.in_features
        self.router = nn.Linear(self.hidden, 2, bias=False)
        self.gates = nn.Linear(self.hidden, 2)
        nn.init.zeros_(self.gates.weight)
        nn.init.zeros_(self.gates.bias)
        self.banks = nn.ModuleDict()
        self.active = False
        self.hooks = []
        for i in range(self.start, len(layers)):
            for site in SITES:
                proj = projection(layers[i], site)
                key = f"{i}_{site}"
                self.banks[key] = nn.ModuleList(
                    Branch(proj, rank, dropout) for _ in range(2)
                )
                if i == self.start and site == "q_proj":
                    self.hooks.append(proj.register_forward_pre_hook(self.choose))
                self.hooks.append(proj.register_forward_hook(self.apply_delta(key)))

    def groups(self):
        return {
            key: [
                (n, p)
                for n, p in self.named_parameters()
                if n.startswith("router.") == router
            ]
            for key, router in [("router", True), ("adapter", False)]
        }

    def choose(self, module, inputs):
        if not self.active:
            return
        x = inputs[0][:, 0]
        self.state = x.detach()
        # IVT-LR treats the routing state as a fixed observation.
        logits = self.router(self.state if self.host == "ivtlr" else x).float()
        prob = logits.softmax(-1)
        choice = prob.argmax(-1)
        if self.override == "flip":
            choice = 1 - choice
        elif self.override is not None:
            choice = torch.full_like(choice, self.override)
        hard = F.one_hot(choice, 2).to(x)
        soft = prob.to(x)
        mix = hard + (soft - soft.detach()) if self.override is None else hard

        gate_input = self.state
        if self.host == "ivtlr":
            gate_input = F.rms_norm(gate_input.float(), (self.hidden,), eps=1e-6)
        scales = 2 * self.gates(gate_input).sigmoid()
        selected = scales.gather(1, choice[:, None])
        # The same hard decision has different surrogate derivatives across hosts.
        if self.host == "ivtlr":
            self.mix = mix * scales
            self.scale = None
        else:
            self.mix = mix
            self.scale = (mix * scales).sum(-1, keepdim=True)
        penalty = self.scale if self.host == "lvr" else selected
        self.record = (logits, choice, penalty.float(), self.state)

    def apply_delta(self, key):
        def hook(module, inputs, out):
            if not self.active:
                return
            x = inputs[0]
            pair = self.banks[key]
            weights = self.mix.to(out.dtype)
            delta = sum(b(x) * weights[:, j, None, None] for j, b in enumerate(pair))
            if self.scale is not None:
                delta = delta * self.scale.to(out.dtype)[:, :, None]
            return out + delta

        return hook

    @contextmanager
    def slot(self, override=None):
        self.active = True
        self.override = override
        self.record = None
        try:
            yield
            if self.record is None:
                raise RuntimeError("Router did not execute")
        finally:
            self.active = False
            self.mix = self.scale = None

    def export(self):
        """Map trainable tensors to the host's packed vLLM loader names."""
        if self.rank != 8 or self.depth != 8:
            raise ValueError("The release workers expect rank 8 and depth 8")
        h = self.host
        prefix = "model." if h == "ilvr" else "model.language_model."
        if h == "ivtlr":
            prefix = "base_causallm.base_model.model.model.language_model."
        state = {}
        state[
            "routed8_router.weight" if h == "ivtlr" else prefix + "er_v5_router.weight"
        ] = self.router.weight
        for j, role in enumerate("er"):
            gate = (
                prefix
                + f"layers.{self.start}.self_attn.q_proj.er_v5_{role}_residual.adaptive_gate."
                if h == "ivtlr"
                else prefix + f"er_v5_{role}_gate.proj."
            )
            state[gate + "weight"] = self.gates.weight[j : j + 1]
            state[gate + "bias"] = self.gates.bias[j : j + 1]
            for k, bank in self.banks.items():
                i, site = k.split("_", 1)
                block = "self_attn" if site in SITES[:4] else "mlp"
                a = prefix + f"layers.{i}.{block}.{site}.er_v5_{role}_residual.lora_"
                state[a + "A.weight"] = bank[j].a.weight
                state[a + "B.weight"] = bank[j].b.weight
        state = {k: v.detach().cpu().contiguous() for k, v in state.items()}
        if not all(torch.isfinite(t).all() for t in state.values()):
            raise ValueError("Non-finite adapter")
        if h in ("monet", "lvr"):
            return dict(
                format=h + "_er_v5_5_routed_lora_v2",
                state_dict=state,
                config=dict(
                    rank=self.rank,
                    alpha=2 * self.rank,
                    target_last_n_layers=self.depth,
                    target_modules=list(SITES),
                    adaptive_residual_gate=True,
                    adaptive_residual_gate_max=2,
                    hidden_size=self.hidden,
                ),
            )
        return dict(
            format="scolta_v1",
            host=h,
            rank=self.rank,
            layers=self.depth,
            sites=list(SITES),
            state=state,
        )
