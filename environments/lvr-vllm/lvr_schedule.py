"""The fixed-quota state machine used by QwenWithLVR.generate(decoding_strategy='steps')."""

from latent_transition.hosts.native.monet.vllm.schedule import Layout

STEPS = 8


def remaining_after(remaining, consumed_token, start_id):
    if remaining:
        return remaining - 1
    return STEPS if consumed_token == start_id else 0


def remaining_before_decode(prompt_last, previous_tokens, start_id):
    remaining = remaining_after(0, prompt_last, start_id)
    for token in previous_tokens:
        remaining = remaining_after(remaining, token, start_id)
    return remaining


def request_layout(requests, spans, start_id):
    work = Layout()
    offset = 0
    for req, (done, count) in zip(requests, spans, strict=True):
        prompt = req.num_prompt_tokens
        last = done + count - 1
        row = offset + count - 1
        offset += count
        if count < 1 or prompt < 1:
            raise ValueError("Invalid LVR scheduler span")
        if last < prompt - 1:
            continue
        if last == prompt - 1:
            remaining = 0
            token = req.prompt_token_ids[-1]
        else:
            if count != 1 or done < prompt:
                raise RuntimeError(
                    "Recomputation crossing LVR decode requires sequential feedback"
                )
            before = last - prompt
            if before >= len(req.output_token_ids):
                raise RuntimeError("Scheduled an LVR input without its sampled token")
            remaining = remaining_before_decode(
                req.prompt_token_ids[-1], req.output_token_ids[:before], start_id
            )
            token = req.output_token_ids[before]
        if remaining:
            work.latent.append((req.req_id, row, STEPS - remaining))
        if remaining_after(remaining, token, start_id):
            work.capture.append((req.req_id, row))
    return work
