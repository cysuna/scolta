"""vLLM v1 runner for continuous, request-local ILVR feedback and top-one SCoLTA."""

import json
import os
from unittest.mock import patch

import torch
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from ilvr_control import END, LIMIT, PAD, START, greedy_logits, layout
from ilvr_weights import ILVRWeights
from latent_transition.hosts.native.monet.vllm.routing import FrozenRows, PackedRouting


class ILVRRunner(GPUModelRunner):
    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        model = self.get_model()
        cfg = model.config
        if (
            cfg.latent_start_id,
            cfg.latent_token_id,
            cfg.latent_end_id,
            cfg.latent_size,
        ) != (START, PAD, END, LIMIT):
            raise ValueError("Unexpected ILVR model control vocabulary")
        if os.environ["ILVR_CHECKPOINT"]:
            weights = ILVRWeights(
                os.environ["ILVR_CHECKPOINT"],
                model,
                self.device,
                self.dtype,
                os.environ["ILVR_SHA256"],
            )
            self.routing = PackedRouting(model.language_model.model.layers, weights)
        else:
            self.routing = FrozenRows()
        self.prefix = json.loads(os.environ["ILVR_PREFIX_IDS"])
        self.pending = {}
        self.work = None
        model.register_forward_pre_hook(self.feedback, with_kwargs=True)
        model.register_forward_hook(self.remember)
        original = model.compute_logits

        def compute_logits(*a, **kw):
            logits = original(*a, **kw)
            if (
                self.dtype == torch.float16
                and self.work is not None
                and not torch.isfinite(logits).all().item()
            ):
                raise FloatingPointError("Non-finite FP16 logits before token masks")
            return (
                logits
                if self.work is None
                else greedy_logits(logits, self.work.choices)
            )

        model.compute_logits = compute_logits

    def _prepare_inputs(self, scheduler_output):
        result = super()._prepare_inputs(scheduler_output)
        batch = self.input_batch
        ids = batch.req_ids
        requests = [
            (r, self.requests[r].prompt_token_ids, self.requests[r].output_token_ids)
            for r in ids
        ]
        self.work = layout(
            requests,
            batch.num_computed_tokens_cpu[: len(ids)],
            [scheduler_output.num_scheduled_tokens[r] for r in ids],
            self.prefix,
        )
        for rid in self.work.discard:
            self.pending.pop(rid, None)
        return result

    def feedback(self, model, args, kw):
        if self.work is None or not self.work.latent:
            return
        embeds = kw["inputs_embeds"]
        previous = []
        for rid, row, position, step in self.work.latent:
            saved = self.pending.pop(rid, None)
            if saved is None or saved[0] != position:
                raise RuntimeError(
                    f"Missing ILVR feedback for request {rid} at {position}"
                )
            previous.append(saved[1])
        self.routing.rows = torch.tensor(
            [r for _, r, _, _ in self.work.latent], device=embeds.device
        )
        embeds.index_copy_(0, self.routing.rows, torch.stack(previous))

    def remember(self, model, args, hidden):
        if self.work is None:
            return
        if self.work.capture:
            rows = torch.tensor(
                [r for _, r, _ in self.work.capture], device=hidden.device
            )
            for (rid, _, position), vec in zip(
                self.work.capture, hidden.index_select(0, rows).unbind(), strict=True
            ):
                self.pending[rid] = (position, vec)

    def execute_model(self, scheduler_output, *args, **kwargs):
        for rid in scheduler_output.finished_req_ids:
            self.pending.pop(rid, None)
        try:
            return super().execute_model(scheduler_output, *args, **kwargs)
        finally:
            self.routing.reset()
            self.work = None


class ILVRWorker(gpu_worker.Worker):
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
                "Expected single-GPU vLLM 0.10.0 V1 BF16/FP16 eager with prefix caching disabled"
            )
        with patch.object(gpu_worker, "GPUModelRunner", ILVRRunner):
            super().init_device()
