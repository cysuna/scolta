"""Defer stopping while the *next* native forward consumes latent feedback."""

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.utils import check_stop
from lvr_schedule import remaining_before_decode


class LVRScheduler(Scheduler):
    def _update_request_with_output(self, request, new_token_ids):
        if not new_token_ids:
            return new_token_ids, False
        if len(new_token_ids) != 1:
            raise ValueError("LVR scheduler requires one greedy token at each update")
        cfg = self.vllm_config.model_config.hf_config
        next_remaining = remaining_before_decode(
            request.prompt_token_ids[-1], request.output_token_ids, cfg.lvr_start_id
        )
        request.append_output_token_ids(new_token_ids[0])
        if next_remaining:
            if request.num_tokens >= self.max_model_len:
                raise RuntimeError(
                    "LVR latent span exhausted the configured context length"
                )
            return new_token_ids, False
        return new_token_ids, check_stop(request, self.max_model_len)
