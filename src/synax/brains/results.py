"""What one hand of the mind produced, and when."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch


@dataclass
class WorkerTiming:
    lobe: str
    # All of the *_at fields below are time.perf_counter() -- monotonic,
    # process-relative, only comparable to another perf_counter() value
    # from this same run. They stay (cheap, high-resolution, correct for
    # the duration math this file already does) but they are not real
    # "exact time it happened" timestamps.
    task_started_at: float = 0.0
    compute_started_at: float = 0.0
    first_token_at: float | None = None
    finished_at: float | None = None
    forward_count: int = 0
    decode_steps: int = 0
    step_durations: list[float] = field(default_factory=list)
    inject_count: int = 0
    miss_count: int = 0
    # Injection profiling — must stay off L's critical-path budget
    inject_s: list[float] = field(default_factory=list)
    inject_ops: int = 0
    peer_wait_count: int = 0  # must remain 0: never block on peers
    skipped_transfer: int = 0  # activation not already on L's device
    extra_forward_count: int = 0  # must remain 0

    # --- real wall-clock anchor -----------------------------------------
    # Recorded together, once, at the exact instant this WorkerTiming is
    # constructed (i.e. the instant the worker's task actually starts).
    # Because perf_counter and time.time both tick at the same rate (just
    # with different epochs), any later perf_counter() reading can be
    # converted to a real, calendar-comparable time.time() value by simply
    # carrying forward the offset between the two clocks at this anchor
    # instant -- without editing every place in this file that stamps a
    # *_at field. This is what makes every one of those fields (and every
    # per-step duration) a genuine, exact, real-world timestamp on demand.
    wall_anchor: float = field(default_factory=time.time)
    perf_anchor: float = field(default_factory=time.perf_counter)

    def to_wall(self, perf_value: float | None) -> float | None:
        """Convert a perf_counter() reading taken by THIS worker into a
        real time.time() epoch-seconds timestamp."""
        # task_started_at/compute_started_at default to 0.0 (not None) when
        # never set -- treat that sentinel the same as None, or it would
        # silently convert to a bogus "wall time" far from this run.
        if perf_value is None or perf_value == 0.0:
            return None
        return self.wall_anchor + (perf_value - self.perf_anchor)

    @property
    def task_started_wall(self) -> float | None:
        return self.to_wall(self.task_started_at)

    @property
    def compute_started_wall(self) -> float | None:
        return self.to_wall(self.compute_started_at)

    @property
    def first_token_wall(self) -> float | None:
        return self.to_wall(self.first_token_at)

    @property
    def finished_wall(self) -> float | None:
        return self.to_wall(self.finished_at)


@dataclass
class WorkerResult:
    lobe: str
    text: str
    token_ids: list[int]
    timing: WorkerTiming
    embedding: torch.Tensor | None = None
    decisions: list[str] = field(default_factory=list)
