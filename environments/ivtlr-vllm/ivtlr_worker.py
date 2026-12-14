"""Qwen3-VL IVT-LR offline greedy worker. vLLM V1 0.11.0, one GPU."""

import os
from unittest.mock import patch

import torch
from transformers import AutoTokenizer
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from ivtlr_weights import Experts, install_parent, load_checked, PARENT_SHA, SCOLTA_SHA
from latent_transition.hosts.native.monet.vllm.routing import FrozenRows, PackedRouting
from latent_transition.hosts.native.monet.vllm.schedule import layout


class IVTLRRunner(GPUModelRunner):
    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        model = self.get_model()
        cfg = model.config.text_config
        tok = AutoTokenizer.from_pretrained(self.model_config.model, use_fast=False)
        self.marker = tok.convert_tokens_to_ids("<<")
        if tok.convert_ids_to_tokens(self.marker) != "<<":
            raise ValueError("Invalid transport marker")
        self.base_vocab = len(tok)
        tok.pad_token = tok.eos_token
        # The three native appended tokens duplicate the lower-ID marker in the
        # output head. Greedy decoding always breaks that tie towards the marker.
        tok.add_special_tokens(
            {
                "additional_special_tokens": [
                    "<|start-latent|>",
                    "<|end-latent|>",
                    "<|latent|>",
                ]
            }
        )
        block = set(tok.all_special_ids)
        block.update(
            tok.convert_tokens_to_ids(s)
            for s in ("<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>")
        )
        self.initial_block = tuple(sorted(t for t in block if 0 <= t < self.base_vocab))
        self.projector = install_parent(
            model,
            load_checked(os.environ["IVTLR_PARENT"], PARENT_SHA),
            self.device,
            self.dtype,
        )
        if os.environ["IVTLR_ADAPTER"]:
            data = load_checked(
                os.environ["IVTLR_ADAPTER"],
                os.environ.get("IVTLR_ADAPTER_SHA", SCOLTA_SHA),
            )
            layers = model.language_model.model.layers
            self.weights = Experts(
                data["state"],
                layers,
                cfg.hidden_size,
                cfg.intermediate_size,
                self.device,
                self.dtype,
            )
            self.routing = PackedRouting(layers, self.weights)
        else:
            self.routing = FrozenRows()
        self.pending = {}
        self.work = None
        model.register_forward_pre_hook(self.feedback, with_kwargs=True)
        model.register_forward_hook(self.remember)
        original = model.compute_logits

        def compute_logits(hidden, *args, **kwargs):
            logits = original(hidden, *args, **kwargs)
            if (
                self.dtype == torch.float16
                and self.work is not None
                and not torch.isfinite(logits).all().item()
            ):
                raise FloatingPointError("Non-finite FP16 logits before token masks")
            if self.work is not None:
                logits[:, self.base_vocab :] = -torch.inf
                if self.work.force_end:
                    rows = torch.tensor(self.work.force_end, device=logits.device)
                    cols = torch.tensor(self.initial_block, device=logits.device)
                    logits[rows[:, None], cols] = -torch.inf
                if self.work.force_pad:
                    logits[self.work.force_pad] = -torch.inf
                    logits[self.work.force_pad, self.marker] = 0
            return logits

        model.compute_logits = compute_logits

    def _prepare_inputs(self, scheduler_output):
        result = super()._prepare_inputs(scheduler_output)
        batch = self.input_batch
        ids = batch.req_ids
        self.work = layout(
            ids,
            batch.num_computed_tokens_cpu[: len(ids)],
            [scheduler_output.num_scheduled_tokens[r] for r in ids],
            batch.num_prompt_tokens[: len(ids)],
        )
        return result

    def feedback(self, model, args, kwargs):
        if self.work is None or not self.work.latent:
            return
        embeds = kwargs["inputs_embeds"]
        self.routing.rows = torch.tensor(
            [r for _, r, _ in self.work.latent], device=embeds.device
        )
        # Slot 0 already contains the frozen marker input embedding. Later slots
        # use the same pristine marker when mixing it with the preceding hidden.
        later = [(rid, r, t) for rid, r, t in self.work.latent if t > 0]
        if later:
            states = []
            for rid, _, step in later:
                saved = self.pending.pop(rid, None)
                if saved is None or saved[0] != step:
                    raise RuntimeError(
                        f"Missing IVT-LR request {rid} state for slot {step}"
                    )
                states.append(saved[1])
            rows = torch.tensor([r for _, r, _ in later], device=embeds.device)
            prev_steps = torch.tensor(
                [t - 1 for _, _, t in later], device=embeds.device
            )
            values = self.projector(
                torch.stack(states), embeds.index_select(0, rows), prev_steps
            )
            embeds.index_copy_(0, rows, values)

    def remember(self, model, args, hidden):
        if self.work is None or not self.work.latent:
            return
        capture = [(rid, row, t) for rid, row, t in self.work.latent if t < 7]
        if capture:
            rows = torch.tensor([r for _, r, _ in capture], device=hidden.device)
            vectors = hidden.index_select(0, rows).unbind()
            for (rid, _, t), vec in zip(capture, vectors, strict=True):
                self.pending[rid] = t + 1, vec

    def execute_model(self, scheduler_output, *args, **kwargs):
        for rid in scheduler_output.finished_req_ids:
            self.pending.pop(rid, None)
        try:
            return super().execute_model(scheduler_output, *args, **kwargs)
        finally:
            self.routing.reset()
            self.work = None


class IVTLRWorker(gpu_worker.Worker):
    def init_device(self):
        import vllm

        cfg = self.vllm_config
        if (
            vllm.__version__.split("+")[0] != "0.11.0"
            or not cfg.model_config.enforce_eager
            or cfg.parallel_config.world_size != 1
            or cfg.speculative_config is not None
            or cfg.cache_config.enable_prefix_caching
            or cfg.model_config.dtype not in (torch.bfloat16, torch.float16)
        ):
            raise ValueError(
                "IVT-LR requires vLLM V1 0.11.0, eager BF16/FP16, TP=1, no prefix cache or speculation"
            )
        with patch.object(gpu_worker, "GPUModelRunner", IVTLRRunner):
            super().init_device()
