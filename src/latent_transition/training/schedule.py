"""Configuration-driven optimizer intervals. Public update numbers start at one."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


def number(x, *, positive=False):
    if (
        type(x) not in (float, int)
        or not math.isfinite(x)
        or x < 0
        or (positive and not x)
    ):
        raise ValueError(f"Invalid schedule value {x!r}")
    return x


def count(x, minimum=1):
    if type(x) is not int or x < minimum:
        raise ValueError(f"Expected integer >= {minimum}, got {x!r}")
    return x


def interpolate(points, step):
    for (start, a), (end, b) in zip(points, points[1:]):
        if step <= end:
            return (a * (end - step) + b * (step - start)) / (end - start)
    return points[-1][1] if points else 0.0


@dataclass(frozen=True)
class Interval:
    name: str
    steps: int
    batch_size: int
    warmup_steps: int
    learning_rates: dict
    decay_bias: bool
    loss: dict
    sample_offset: int = 0
    balanced_guide: bool = False
    selected_only: bool = False
    guide: tuple = ()
    probe_positions: tuple = ()
    short_path: dict | None = None

    def __post_init__(self):
        count(self.batch_size)
        count(self.sample_offset, 0)
        if not self.name or count(self.warmup_steps, 0) >= count(self.steps):
            raise ValueError(f"Invalid name or warmup for {self.name}")
        if not self.learning_rates or self.learning_rates.keys() - {
            "adapter",
            "router",
        }:
            raise ValueError("Invalid parameter groups")
        for rate in self.learning_rates.values():
            number(rate, positive=True)
        if (
            type(self.decay_bias) is not bool
            or not self.loss
            or self.loss.keys() - {"answer", "balance", "strength", "calibration"}
        ):
            raise ValueError("Invalid optimizer or loss configuration")
        for value in self.loss.values():
            number(value)
        last = 0
        for step, weight in self.guide:
            if count(step) > self.steps or step <= last or (not last and step != 1):
                raise ValueError(
                    "Guide knots must start at one and increase within the interval"
                )
            number(weight)
            last = step
        if bool(self.probe_positions) != ("calibration" in self.loss):
            raise ValueError("Calibration requires probe positions")
        for pos in self.probe_positions:
            if count(pos, 0) >= 8:
                raise ValueError("Probe position outside latent span")
        if self.probe_positions:
            if (
                set(self.loss) != {"calibration"}
                or set(self.learning_rates) != {"router"}
                or self.guide
                or self.short_path
            ):
                raise ValueError("Calibration updates only the router")
        elif set(self.loss) != {"answer", "balance", "strength"}:
            raise ValueError("Expected answer, balance and strength weights")
        if any(type(v) is not bool for v in (self.balanced_guide, self.selected_only)):
            raise ValueError("Invalid guide or selection flag")
        if self.short_path is not None:
            short = self.short_path
            if short.keys() - {
                "steps",
                "depths",
                "text",
                "anchor_steps",
                "anchor_depths",
                "rows",
                "conditioned_answer",
            }:
                raise ValueError("Unknown short path option")
            anchors = count(short.get("anchor_steps", 0), 0)
            if not anchors < count(short["steps"]) <= self.steps or not short["depths"]:
                raise ValueError("Invalid short path length or depths")
            if count(short.get("rows", self.batch_size)) > self.batch_size:
                raise ValueError("Short path rows exceed batch size")
            if bool(anchors) != bool(short.get("anchor_depths")):
                raise ValueError("Anchor schedule requires depths")
            for depth in [*short["depths"], *short.get("anchor_depths", [])]:
                if count(depth) > 8:
                    raise ValueError("Short path exceeds latent span")
            if anchors and short.get("rows", self.batch_size) > 2:
                raise ValueError("At most two anchor rows are supported")
            number(short["text"])
            number(short.get("conditioned_answer", 0))

    def lr_factor(self, completed):
        """Multiplier before the next update, compatible with torch LambdaLR."""
        count(completed, 0)
        if completed < self.warmup_steps:
            return completed / self.warmup_steps
        return max(0, self.steps - completed) / (self.steps - self.warmup_steps)

    def update(self, step):
        if count(step) > self.steps:
            raise ValueError(f"Update outside {self.name}")
        t = step - 1
        result = {"loss": dict(self.loss, guide=interpolate(self.guide, step))}
        result.update(
            balanced_guide=self.balanced_guide, selected_only=self.selected_only
        )
        if self.probe_positions:
            result["probe_position"] = self.probe_positions[
                t % len(self.probe_positions)
            ]
        s = self.short_path
        if s and step <= s["steps"]:
            anchors = s.get("anchor_steps", 0)
            if t < anchors:
                cycle = s["anchor_depths"]
                depth = cycle[t % len(cycle)]
            else:
                depths = s["depths"]
                depth = depths[(t - anchors) * len(depths) // (s["steps"] - anchors)]
            result.update(
                depth=depth, anchor=t < anchors, rows=s.get("rows", self.batch_size)
            )
            result["loss"].update(
                text=s["text"], conditioned_answer=s.get("conditioned_answer", 0)
            )
        return result


@dataclass(frozen=True)
class Schedule:
    intervals: tuple[Interval, ...]
    seed: int
    dropout: float
    margin_cap: float
    max_trace_tokens: int
    optimizer: str
    precision: str
    max_grad_norm: float
    weight_decay: float
    lr_schedule: str

    def __post_init__(self):
        if not self.intervals or len({p.name for p in self.intervals}) != len(
            self.intervals
        ):
            raise ValueError("Expected distinct optimizer intervals")
        if (
            self.optimizer != "AdamW"
            or self.lr_schedule != "linear"
            or self.precision != "bfloat16"
        ):
            raise ValueError("Unsupported training configuration")
        count(self.seed, 0)
        count(self.max_trace_tokens)
        number(self.margin_cap, positive=True)
        if number(self.dropout) >= 1:
            raise ValueError("Invalid dropout")
        number(self.max_grad_norm, positive=True)
        number(self.weight_decay)

    @property
    def total_steps(self):
        return sum(p.steps for p in self.intervals)

    def build_optimizer(self, interval, groups):
        """Pass named adapter and router parameters only, never the frozen host."""
        import torch

        if interval not in self.intervals or set(groups) != {"adapter", "router"}:
            raise ValueError("Expected a configured interval and both parameter groups")
        buckets = []
        for group, named in groups.items():
            active = group in interval.learning_rates
            by_decay = {}
            for name, param in named:
                param.requires_grad_(active)
                param.grad = None
                if active:
                    decay = (
                        self.weight_decay
                        if interval.decay_bias or not name.endswith(".bias")
                        else 0.0
                    )
                    by_decay.setdefault(decay, []).append(param)
            if active and not by_decay:
                raise ValueError(f"Empty parameter group {group}")
            for decay, params in by_decay.items():
                buckets.append(
                    dict(
                        params=params,
                        lr=interval.learning_rates[group],
                        weight_decay=decay,
                    )
                )
        optimizer = torch.optim.AdamW(buckets)
        return optimizer, torch.optim.lr_scheduler.LambdaLR(
            optimizer, interval.lr_factor
        )

    def updates(self):
        for interval in self.intervals:
            for step in range(1, interval.steps + 1):
                yield interval, step, interval.update(step)


def load_schedule(path, host):
    config = json.loads(Path(path).read_text(encoding="utf8"))
    hosts = config.pop("hosts")
    if host not in hosts:
        raise ValueError(f"Unknown host {host}")
    intervals = []
    for raw in config.pop("intervals"):
        short = raw.get("short_path") or {}
        if "conditioned_answer" in short:
            weights = short["conditioned_answer"]
            if set(weights) != set(hosts):
                raise ValueError("Missing or unknown host in conditioned_answer")
            short["conditioned_answer"] = weights[host]
        intervals.append(Interval(**raw))
    return Schedule(intervals=tuple(intervals), **config)
