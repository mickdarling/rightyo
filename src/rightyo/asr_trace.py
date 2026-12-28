"""Public capture coverage and optional local ASR diagnostics. No audio storage."""

from __future__ import annotations

import contextlib
import math
import os
import queue
import select
import threading
from dataclasses import dataclass
from typing import Callable

MAX_SOURCES = 32
MAX_ERRORS = 4


def _stderr(line: str) -> None:
    # A slow pipe must never take the Python stderr lock from the host's other
    # diagnostics. A single small write, only on the disposable worker.
    if select.select([], [2], [], 0)[1]:
        os.write(2, f"rightyo: {line}\n".encode("ascii"))


@dataclass(frozen=True)
class Source:
    number: int
    start_byte: int
    end_byte: int
    segments: int
    rms: float
    probability: float
    tokens: int


def join_sources(first: tuple[Source, ...], second: tuple[Source, ...]) -> tuple[Source, ...]:
    """An untraceable fragment makes the entire joined turn untraceable."""
    if not first or not second:
        return ()
    sources = first + (second[1:] if first[-1].number == second[0].number else second)
    return sources if len(sources) <= MAX_SOURCES else ()


class CaptureCoverage:
    """One session. Only a contiguous run of positively stamped audio qualifies.

    The input owner updates coverage before each push. Checking the oldest source
    again at release covers holds, intervening gaps and delayed retries, even when
    privacy started and ended without advancing the processor's stream clock.
    """

    def __init__(self, current_epoch: Callable[[], object | None]):
        self._current = current_epoch
        self._epoch = None
        self._start = self._end = 0
        self.queue_depth = 0

    def capture(self, start: int, end: int, epoch: object | None, depth: int) -> None:
        if epoch is None or epoch is not self._epoch or start != self._end:
            self._start = start
        self._epoch = epoch
        self._end = end
        self.queue_depth = depth if type(depth) is int and 0 <= depth <= 256 else -1

    def exclude_through(self, end: int) -> None:
        """Reuse the frame's privacy verdict, including uncertainty and partial EOF."""
        self._start = max(self._start, end)

    def public(self, start: int, end: int) -> bool:
        return (
            self._epoch is not None
            and self._epoch is self._current()
            and self._start <= start < end <= self._end
        )


class AsrTrace(CaptureCoverage):
    """Only opt-in diagnostics need a queue and writer."""

    def __init__(self, current_epoch: Callable[[], object | None], write=None):
        super().__init__(current_epoch)
        self._write = _stderr if write is None else write
        self._pending = queue.Queue(maxsize=64)
        self._thread = threading.Thread(target=self._drain, name="rightyo-asr-trace", daemon=True)
        self._thread.start()

    def record(self, start: int, end: int, line: str) -> None:
        if self.public(start, end):
            with contextlib.suppress(queue.Full):
                self._pending.put_nowait((self._epoch, line))

    def turn(self, sources, number, start_ms, end_ms, has_speaker, release):
        if not sources or not self.public(sources[0].start_byte, sources[-1].end_byte):
            return
        size = sum(s.end_byte - s.start_byte for s in sources)
        energy = sum(s.rms**2 * (s.end_byte - s.start_byte) for s in sources) / size
        tokens = sum(s.tokens for s in sources)
        mean = sum(s.probability for s in sources) / tokens if tokens else -1
        self.record(
            sources[0].start_byte,
            sources[-1].end_byte,
            f"asr_turn turn_id={number} window_ids={','.join(str(s.number) for s in sources)}"
            f" start_ms={start_ms} end_ms={end_ms} duration_ms={end_ms - start_ms}"
            f" energy_db={10 * math.log10(max(energy, 1e-12)):.2f} mean_p={mean:.4f}"
            f" segments={sum(s.segments for s in sources)} dropped=0"
            f" has_speaker={int(has_speaker)} release={release}",
        )

    def _drain(self) -> None:
        while (item := self._pending.get()) is not None:
            epoch, line = item
            with contextlib.suppress(Exception):
                if epoch is self._current():
                    self._write(line)

    def close(self) -> None:
        # Never join a blocked writer. Make space for the sentinel if necessary.
        try:
            self._pending.put_nowait(None)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                self._pending.get_nowait()
            self._pending.put_nowait(None)
