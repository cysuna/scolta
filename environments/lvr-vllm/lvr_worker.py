"""vLLM V1 eager LVR feedback and SCoLTA hooks for the original headless LVR-7B."""

import os
from unittest.mock import patch

import torch
import vllm
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from latent_transition.hosts.native.monet.vllm.routing import FrozenRows, PackedRouting
from latent_transition.hosts.native.monet.vllm.worker import MonetRunner, MonetWorker
from lvr_weights import LVRWeights
from lvr_schedule import request_layout


class LVRRunner(MonetRunner):
    def load_model(self, *args, **kwargs):
        GPUModelRunner.load_model(self, *args, **kwargs)
        model = self.get_model()
        cfg = model.config
        if (
            getattr(cfg, "lvr_head", None) is not False
            or getattr(cfg, "latent_end_token", None) is not False
        ):
            raise ValueError("Expected the original headless LVR-7B decoder")
        self.start_id = cfg.lvr_start_id
        if os.environ["SCOLTA_LVR_CHECKPOINT"]:
            weights = LVRWeights(
                os.environ["SCOLTA_LVR_CHECKPOINT"],
                model,
                self.device,
                self.dtype,
                os.environ["SCOLTA_LVR_SHA256"],
            )
            self.routing = PackedRouting(model.language_model.model.layers, weights)
        else:
            self.routing = FrozenRows()
        self.work = None
        self.pending = {}
        model.register_forward_pre_hook(self.feedback, with_kwargs=True)
        model.register_forward_hook(self.remember)
        if self.dtype == torch.float16:
            original = model.compute_logits

            def checked_logits(*args, **kwargs):
                logits = original(*args, **kwargs)
                if not torch.isfinite(logits).all().item():
                    raise FloatingPointError("Non-finite FP16 model logits in LVR")
                return logits

            model.compute_logits = checked_logits

    def _prepare_inputs(self, scheduler_output):
        result = GPUModelRunner._prepare_inputs(self, scheduler_output)
        batch = self.input_batch
        reqs = [self.requests[rid] for rid in batch.req_ids]
        spans = [
            (
                int(batch.num_computed_tokens_cpu[i]),
                scheduler_output.num_scheduled_tokens[r.req_id],
            )
            for i, r in enumerate(reqs)
        ]
        self.work = request_layout(reqs, spans, self.start_id)
        return result


class LVRWorker(MonetWorker):
    def init_device(self):
        cfg = self.vllm_config
        if (
            vllm.__version__.split("+")[0] != "0.10.0"
            or cfg.parallel_config.world_size != 1
            or not cfg.model_config.enforce_eager
            or cfg.speculative_config is not None
            or cfg.cache_config.enable_prefix_caching
            or cfg.scheduler_config.async_scheduling
            or cfg.model_config.dtype not in (torch.bfloat16, torch.float16)
        ):
            raise ValueError(
                "LVR needs vLLM 0.10.0 V1, synchronous single-GPU eager BF16/FP16"
            )
        with patch.object(gpu_worker, "GPUModelRunner", LVRRunner):
            gpu_worker.Worker.init_device(self)
