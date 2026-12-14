"""Map logical requests to flattened forward rows, even after scheduler reordering."""

from dataclasses import dataclass, field
from .routing import STEPS


@dataclass
class Layout:
    # Captures identify the last token of a prefill or an intermediate slot.
    capture: list = field(default_factory=list)
    latent: list = field(default_factory=list)
    force_pad: list = field(default_factory=list)
    force_end: list = field(default_factory=list)


def layout(requests, computed, scheduled, prompt_lengths):
    work = Layout()
    offset = 0
    for i, (rid, done, count, prompt) in enumerate(
        zip(requests, computed, scheduled, prompt_lengths, strict=True)
    ):
        done, count, prompt = int(done), int(count), int(prompt)
        last = done + count - 1
        row = offset + count - 1
        offset += count
        if count < 1 or prompt < 1:
            raise ValueError("Invalid Monet scheduler span")
        if last < prompt - 1 or done >= prompt + STEPS:
            continue
        if last == prompt - 1:
            work.capture.append((rid, row))
            work.force_pad.append(i)
            continue
        if count != 1 or done < prompt:
            raise RuntimeError(
                "vLLM attempted to recompute dependent latent slots in one forward; reduce max_num_seqs"
            )
        step = done - prompt
        work.latent.append((rid, row, step))
        if step == STEPS - 1:
            work.force_end.append(i)
        else:
            work.capture.append((rid, row))
            work.force_pad.append(i)
    return work
