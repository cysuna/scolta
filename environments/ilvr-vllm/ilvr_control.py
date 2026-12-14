"""Singleton ILVR control semantics, independently applied to each scheduled request."""

from dataclasses import dataclass, field

import torch

START, PAD, END = 151666, 151665, 151667
LIMIT = 8
PREFIX = "The final answer is:"


def span_steps(output):
    for i in range(len(output) - 1, -1, -1):
        if output[i] == END:
            break
        if output[i] == START:
            return len(output) - 1 - i
    return None


def forced(output, prefix_ids):
    if not output:
        return START
    for n, token in enumerate(reversed(output)):
        if n >= len(prefix_ids):
            break
        if token == END:
            return prefix_ids[n]
    return None


@dataclass
class Work:
    capture: list = field(default_factory=list)
    latent: list = field(default_factory=list)
    discard: list = field(default_factory=list)
    # (logits row, forced token or None, span length, unpadded seen token ids)
    choices: list = field(default_factory=list)


def layout(requests, computed, scheduled, prefix_ids):
    work = Work()
    offset = 0
    for idx, ((rid, prompt, output), done, count) in enumerate(
        zip(requests, computed, scheduled, strict=True)
    ):
        end = int(done + count)
        row = offset + count - 1
        offset += count
        if count < 1:
            raise ValueError("Invalid schedule")
        if end < len(prompt) and not output:
            continue
        if end != len(prompt) + len(output) or (output and count != 1):
            raise RuntimeError(f"Unsupported ILVR cache replay for {rid}")
        n = span_steps(output)
        if n is not None:
            if n > LIMIT or (n and output[-1] != PAD):
                raise RuntimeError(f"Malformed ILVR latent span for {rid}")
            if n:
                work.latent.append((rid, row, end - 1, n - 1))
            work.capture.append((rid, row, end))
        if not n:
            work.discard.append(rid)
        force = forced(output, prefix_ids)
        seen = [] if force is not None else [*prompt, *output]
        work.choices.append((idx, force, n, seen))
    return work


def greedy_logits(logits, choices):
    """Apply the native repetition penalty before its control rewrite, all on device."""
    if not choices:
        return logits
    logits = logits.float()
    row_ids, token_ids = [], []
    for idx, _, _, seen in choices:
        unique = dict.fromkeys(seen)
        row_ids.extend([idx] * len(unique))
        token_ids.extend(unique)
    if token_ids:
        rows = torch.tensor(row_ids, device=logits.device)
        cols = torch.tensor(token_ids, device=logits.device)
        values = logits[rows, cols]
        logits[rows, cols] = torch.where(values < 0, values * 1.05, values / 1.05)
    rules = [
        (idx, token, n)
        for idx, token, n, _ in choices
        if token is not None or n is not None
    ]
    if rules:
        indices = torch.tensor([idx for idx, _, _ in rules], device=logits.device)
        greedy = logits.index_select(0, indices).argmax(-1)
        # A spontaneous START or END takes precedence over the eight-feedback limit.
        fallback = torch.tensor(
            [END if n == LIMIT else PAD for _, _, n in rules], device=logits.device
        )
        greedy = torch.where((greedy == START) | (greedy == END), greedy, fallback)
        force = torch.tensor(
            [-1 if token is None else token for _, token, _ in rules],
            device=logits.device,
        )
        chosen = torch.where(force >= 0, force, greedy)
        logits[indices] = -torch.inf
        logits[indices, chosen] = 0
    return logits
