"""vLLM 0.10 V1 worker for the fixed eight-slot, single-GPU Monet recipe."""

import os
from unittest.mock import patch

import torch
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from .routing import FrozenRows, PackedRouting, RoutedWeights
from .schedule import layout


class MonetRunner(GPUModelRunner):
    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        model = self.get_model()
        self.tokens = tuple(
            getattr(model.config, name)
            for name in ("latent_start_id", "latent_token_id", "latent_end_id")
        )
        if len(set(self.tokens)) != 3 or None in self.tokens:
            raise ValueError("Missing Monet control tokens")
        if os.environ["SCOLTA_MONET_CHECKPOINT"]:
            weights = RoutedWeights(
                os.environ["SCOLTA_MONET_CHECKPOINT"],
                model,
                self.device,
                self.dtype,
                os.environ["SCOLTA_MONET_SHA256"],
            )
            self.routing = PackedRouting(model.language_model.model.layers, weights)
        else:
            self.routing = FrozenRows()
        self.work = None
        self.pending = {}
        model.register_forward_pre_hook(self.feedback, with_kwargs=True)
        model.register_forward_hook(self.remember)
        original = model.compute_logits

        def compute_logits(*a, **kw):
            logits = original(*a, **kw)
            if self.work is not None:
                if (
                    self.dtype == torch.float16
                    and not torch.isfinite(logits).all().item()
                ):
                    raise FloatingPointError(
                        "Non-finite FP16 model logits before Monet's control-token mask"
                    )
                for indices, token in (
                    (self.work.force_pad, self.tokens[1]),
                    (self.work.force_end, self.tokens[2]),
                ):
                    if indices:
                        logits[indices] = -torch.inf
                        logits[indices, token] = 0
            return logits

        model.compute_logits = compute_logits

    def _prepare_inputs(self, scheduler_output):
        result = super()._prepare_inputs(scheduler_output)
        batch = self.input_batch
        ids = batch.req_ids
        for rid in ids:
            if self.requests[rid].prompt_token_ids[-1] != self.tokens[0]:
                raise ValueError(
                    "Prompt must end with exactly the Monet latent start marker"
                )
        self.work = layout(
            ids,
            batch.num_computed_tokens_cpu[: len(ids)],
            [scheduler_output.num_scheduled_tokens[r] for r in ids],
            batch.num_prompt_tokens[: len(ids)],
        )
        return result

    def feedback(self, model, args, kw):
        if self.work is None or not self.work.latent:
            return
        embeds = kw["inputs_embeds"]
        prev = []
        for rid, row, step in self.work.latent:
            saved = self.pending.pop(rid, None)
            if saved is None or saved[0] != step:
                raise RuntimeError(
                    f"Missing continuous Monet state for request {rid}, slot {step}"
                )
            prev.append(saved[1])
        self.routing.rows = torch.tensor(
            [row for _, row, _ in self.work.latent], device=embeds.device
        )
        embeds.index_copy_(0, self.routing.rows, torch.stack(prev))

    def remember(self, model, args, hidden):
        if self.work is None:
            return
        active = {rid: step for rid, _, step in self.work.latent}
        if self.work.capture:
            indices = torch.tensor(
                [row for _, row in self.work.capture], device=hidden.device
            )
            # Own these small rows even if vLLM reuses the model output buffer.
            captured = hidden.index_select(0, indices)
            for (rid, _), vec in zip(self.work.capture, captured.unbind(), strict=True):
                self.pending[rid] = (active.get(rid, -1) + 1, vec)

    def execute_model(self, scheduler_output, *args, **kwargs):
        for rid in scheduler_output.finished_req_ids:
            self.pending.pop(rid, None)
        try:
            return super().execute_model(scheduler_output, *args, **kwargs)
        finally:
            self.routing.reset()
            self.work = None


class MonetWorker(gpu_worker.Worker):
    def init_device(self):
        import vllm

        cfg = self.vllm_config
        if (
            vllm.__version__.split("+")[0] != "0.10.0"
            or not cfg.model_config.enforce_eager
            or cfg.parallel_config.world_size != 1
            or cfg.speculative_config is not None
            or cfg.cache_config.enable_prefix_caching
            or cfg.model_config.dtype not in (torch.bfloat16, torch.float16)
        ):
            raise ValueError(
                "Monet SCoLTA requires vLLM 0.10.0 V1, single GPU, BF16/FP16 eager, prefix caching off"
            )
        with patch.object(gpu_worker, "GPUModelRunner", MonetRunner):
            super().init_device()
