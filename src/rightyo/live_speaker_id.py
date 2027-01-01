"""Live speaker identification with optional enrolled roles and self exclusion.

When the `speaker_id` section sets `"live": true`, a live session runs this alongside the
processor. For each finalized turn with a session speaker label from the diarization
timeline, it takes only the pieces of the turn's span that the timeline gave that label
and no other speaker (#148) from a bounded in-memory ring of the session's PCM, joins
them, embeds them the way `rightyo enroll verify` does (silence trimmed, 3 s windows,
renormalised mean), and accumulates a duration-weighted mean per session label. A turn
with a label but without such pieces is counted, never scored. Inferred-label words,
overlap, and another voice inside the span supply no binding evidence. A turn can contribute
its own labelled audio. The accumulated vector is scored against the enrolled voiceprints
made with the same model, and each label gets a shadow binding state: `bound` to an
enrolled identifier, `tentative` or `unknown`.

Unlabelled public decisions may take an idle-only cosine against the configured owners.
Their whole turn is measured in isolation and discarded without touching label evidence.

In scores-only mode the
result is a content-free stderr note per scored turn (labels, enrolled identifiers,
durations and scores only; never audio, embeddings, transcript text or paths), which is
calibration data for the accumulated-score thresholds (#141). With `"roles": true` (#137
step 4b, #113), `EnrolledRoles` reads the current bindings when each turn is emitted and
gives a bound label its enrolled identifier's configured role.

Embedding runs on a dedicated worker thread behind a small bounded queue, never on the
audio thread: when the worker is busy, a turn is dropped and counted. A worker that fails
is reported once and switches shadow identification off for the rest of the session; the
normal live scoring stays asynchronous. After a renewal, unbound roles wait for their
own score before publication, as do warmup joins on an unbound label. A possible
mid-sentence owner label switch can also wait for an isolated check of both pieces.
Neither check holds the controller lock. Audio is never
written: the ring holds at most `RING_MS` of PCM in memory by default
(`audio_retention.speaker_ring_seconds` sets it, #226) and is cleared when the session ends.

A separate loader reads fixed host references and opens its own enrollment embedder
only on a cache miss. Public scoring and privacy checks proceed while it loads.
Only scored public turns wholly inside a reply window, free of mixed overlap and
clear of the discarded-mixed watermark, add self evidence. Its duration-weighted mean
of per-turn best reference scores must clear the bind threshold and duration minimum
and lead the best person score by 0.10.
Person bindings take precedence. A self binding survives down to the tentative
threshold while ahead of every person. Forget clears all label evidence. Self
references are excluded from person identification and isolated privacy checks.

Private turns never enter that queue, ring or accumulated evidence. An enrolled-owner
exit candidate may borrow one mutable sentence for an isolated check (#946 step 1),
including from startup in privacy. It uses the entry threshold/minimum and always
wipes the borrowed PCM before returning. Only the score number may be reported.
"""

from __future__ import annotations

import contextlib
import math
import os
import queue
import sys
import threading
from array import array
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Literal

from rightyo.contracts import SpeakerPriority
from rightyo.enroll import (
    MAX_VERIFY_SECONDS,
    Store,
    cosine,
    frame_energies,
    normalize,
    speech,
    voiceprint,
    windows,
)
from rightyo.providers import ConfiguredPriorityProvider
from rightyo.self_profile import load_profile
from rightyo.speaker_id import SAMPLE_RATE, SpeakerEmbedder, SpeakerIdConfig

BYTES_PER_MS = 32  # mono PCM16 at 16 kHz
# A finalized turn spans at most two utterance windows (2 x 15 s) and may be emitted a few
# seconds after its end (merge gap, reply wait), so a minute of audio covers any turn. This
# is the default; the configuration may set 10 to 600 s (#226), memory only: PCM16 at
# 16 kHz is 32 KB/s, about 19 MB at 600 s. A shorter ring clips long turns (counted).
RING_MS = 60000
MIN_RING_MS = 10000
MAX_RING_MS = 600000
QUEUE_SIZE = 4
MAX_BINDING_RECEIPTS = 64
MAX_PRESENCE_SCORES = 64
PresenceScore = bool | Literal["pending"] | None
SELF_BIND_MARGIN = 0.10
RECEIPT_MARGIN = SELF_BIND_MARGIN
# Synchronous voice checks wait at most this long for the worker. An unfinished check refuses.
ENTRY_CHECK_TIMEOUT_S = 2.0
ENTRY_CHECKS = 4
PRIVATE_TURN_MAX_BYTES = 10 * SAMPLE_RATE * 2


def wipe(buffer) -> None:
    """Overwrite a mutable buffer before releasing it; no copy of its contents."""
    view = memoryview(buffer).cast("B")
    view[:] = b"\0" * len(view)


class PrivateTurnAudio:
    """Exactly one finalized private turn, RAM only, never speaker evidence.

    Oversized or incomplete turns retain nothing: authenticating a clipped sentence
    could discard another voice's words. The ASR's existing current-utterance assembly
    is the only source; this is not another streaming ring.
    """

    def __init__(self):
        self.pcm = bytearray()
        self.key = None
        self._part_ends = ()
        self._lock = threading.RLock()

    @staticmethod
    def _key(turn):
        return (turn.session_id, turn.utterance_id, turn.start_ms, turn.end_ms)

    def replace(self, turn, pcm) -> None:
        with self._lock:
            self.clear()
            self.key = self._key(turn)
            expected = (turn.end_ms - turn.start_ms) * BYTES_PER_MS
            if (
                turn.recognition_complete
                and len(pcm) == expected
                and 0 < expected <= PRIVATE_TURN_MAX_BYTES
            ):
                self.pcm.extend(memoryview(pcm))

    def for_turn(self, turn):
        with self._lock:
            return self.pcm if self.key == self._key(turn) else None

    def selected_parts(self, turn):
        with self._lock:
            pcm = self.for_turn(turn)
            if not pcm or not self._part_ends:
                return ()
            if len(self._part_ends) == 1:
                return (pcm,)
            view = memoryview(pcm)
            return tuple(view[a:b] for a, b in zip((0, *self._part_ends), self._part_ends))

    def select(self, turn, spans) -> bool:
        """Isolate each matched part. A shared timestamp cannot identify a speaker handoff."""
        with self._lock:
            pcm = self.for_turn(turn)
            if not pcm or not spans or self._part_ends:
                return False
            if not turn.exit_timings and len(spans) == 1 and turn.acoustic_span_ms is None:
                left, right = spans[0]
                if not any(ch.isalnum() for ch in turn.text[:left] + turn.text[right:]):
                    # A whole authored split fragment already has its own isolated audio.
                    self._part_ends = (len(pcm),)
                    return True
            pieces, ends = [], []
            size = 0
            previous_end = turn.start_ms
            for left, right in spans:
                cursor = left
                for first, last, start, end in turn.exit_timings:
                    if first < right and left < last:
                        if (
                            not cursor <= first < last <= right
                            or not previous_end <= start < end <= turn.end_ms
                            or any(ch.isalnum() for ch in turn.text[cursor:first])
                        ):
                            return False
                        first_byte = (start - turn.start_ms) * BYTES_PER_MS
                        past_byte = (end - turn.start_ms) * BYTES_PER_MS
                        pieces.append(memoryview(pcm)[first_byte:past_byte])
                        size += past_byte - first_byte
                        cursor, previous_end = last, end
                if cursor == left or any(ch.isalnum() for ch in turn.text[cursor:right]):
                    return False
                ends.append(size)
            if size != len(pcm):
                self.pcm = bytearray().join(pieces)
                wipe(pcm)
            self._part_ends = tuple(ends)
            return True

    def clear(self, turn=None) -> None:
        with self._lock:
            if turn is None or self.key == self._key(turn):
                wipe(self.pcm)
                self.pcm = bytearray()
                self.key = None
                self._part_ends = ()


class _ExitCheck:
    """Borrowed mutable PCM. Cancellation and worker use are mutually exclusive.

    A timed-out queued check cannot read audio later. If already running, teardown
    waits for its synchronous local embed (which has its own timeout) and its wipes.
    No private PCM is copied into the ordinary speaker queue.
    """

    def __init__(self, pcm, owners):
        self.pcm = pcm
        self.owners = tuple(owners)
        self.lock = threading.Lock()
        self.cancelled = False
        self.done = threading.Event()
        self.result = EntryScore(None, None, 0, "unavailable")


@dataclass
class _SplitCheck:
    """Public ring offsets only. A match never binds either label."""

    owner: str
    spans: tuple[tuple[int, int], tuple[int, int]]
    done: threading.Event = field(default_factory=threading.Event)
    matched: bool = False


class _EntryCheck:
    """One privacy-entry voice check: a turn's own-label audio (`labelled`) and each gap of
    the rest of its span (`gaps`, the inferred words), each scored on its own by the worker
    against the owners' voiceprints. `result` is an `EntryScore`, set once before `done`."""

    def __init__(self, labelled: bytes, gaps: tuple[bytes, ...], owners: tuple[str, ...]):
        self.labelled = labelled
        self.gaps = gaps
        self.owners = owners
        self.done = threading.Event()
        self.result = EntryScore(None, None, 0, "unavailable")


@dataclass(frozen=True)
class EntryScore:
    """A privacy-entry voice check's numbers (hailing-station #735): the own-label audio's
    best owner score, the remainder's (the lowest of its voiced gaps' scores, each scored on
    its own; None when no gap held speech, or a voiced gap could not be scored), the
    remainder's speech in ms over all gaps, the outcome: `scored`, or why not (`short`,
    `clipped`, `timeout`, `busy`, `unavailable`), and the longest voiced gap's speech in ms
    (logged only, for tuning)."""

    labelled: float | None
    remainder: float | None
    remainder_ms: int
    outcome: str
    longest_gap_ms: int = 0


class TurnVoiceprint:
    """A single pending decision owns this scalar result. Never holds audio or a vector."""

    def __init__(self):
        self.cancelled = False
        self.result = (None, None, "busy")
        self._lock = threading.Lock()
        self._cancel_writer = None

    def _stop(self):
        self.cancelled = True
        if self._cancel_writer is not None:
            os.close(self._cancel_writer)
            self._cancel_writer = None

    @contextlib.contextmanager
    def cancellation_fd(self):
        with self._lock:
            reader, self._cancel_writer = os.pipe()
            if self.cancelled:
                self._stop()
        try:
            yield reader
        finally:
            with self._lock:
                if self._cancel_writer is not None:
                    os.close(self._cancel_writer)
                    self._cancel_writer = None
            os.close(reader)

    def cancel(self, reason):
        with self._lock:
            if reason == "busy" and self.result[2] != "busy":
                return  # The score finished before foreground work arrived.
            self._stop()
            if self.result[2] != "private":
                self.result = (None, None, reason)

    def take(self):
        # Publication never waits on scoring. Stop any remaining windows.
        with self._lock:
            self._stop()
            return self.result

    def finish(self, score, speech_ms, reason):
        with self._lock:
            if not self.cancelled:
                self.result = (score, speech_ms, reason)


def _isolated_owner_score(pcm, embed, references, min_seconds, cancelled):
    """Silence-trimmed, windowed owner cosine. Borrowed PCM and all windows are wiped."""
    raw, samples, parts, vectors = array("h"), array("h"), [], []
    try:
        raw.frombytes(memoryview(pcm))
        if sys.byteorder != "little":
            raw.byteswap()
        samples = speech(raw)
        wipe(raw)
        if not samples or len(samples) / SAMPLE_RATE < min_seconds:
            return None, None, "short"
        speech_ms = round(len(samples) * 1000 / SAMPLE_RATE)
        parts = windows(samples)
        for part in parts:
            if cancelled():
                return None, None, "busy"
            if sys.byteorder != "little":
                part.byteswap()
            vector = embed(memoryview(part).cast("B"))
            try:
                vectors.append(normalize(vector))
            finally:
                vector[:] = [0.0] * len(vector)
                wipe(part)
        if len({len(vector) for vector in vectors}) == 1:
            mean = normalize([sum(column) / len(vectors) for column in zip(*vectors)])
            try:
                score = max(
                    (cosine(mean, ref) for ref in references if len(ref) == len(mean)),
                    default=None,
                )
                if score is not None:
                    return score, speech_ms, None
            finally:
                mean[:] = [0.0] * len(mean)
        return None, None, "no_turn_embedding"
    finally:
        for part in (raw, samples, *parts):
            wipe(part)
        for vector in vectors:
            vector[:] = [0.0] * len(vector)
        wipe(pcm)


CLOSE_DRAIN_SECONDS = 3.0
# The input route kinds a host may name for diagnostics (rightyo#164): exactly
# HailProtocol's diagnostic `route` tokens, never a port or device name.
INPUT_ROUTES = frozenset(
    {
        "none",
        "built_in_mic",
        "built_in_speaker",
        "built_in_receiver",
        "headphones",
        "headset_mic",
        "line_in",
        "line_out",
        "bluetooth_a2dp",
        "bluetooth_hfp",
        "bluetooth_le",
        "airplay",
        "hdmi",
        "car_audio",
        "usb_audio",
        "other",
    }
)


def input_route(value: Any) -> str | None:
    """`value` when it is exactly one of `INPUT_ROUTES`, else None (never raises)."""
    return value if isinstance(value, str) and value in INPUT_ROUTES else None


def speaker_ring_ms(value: Any) -> int:
    """`value` when it is a valid configured ring length in milliseconds (#226).

    A whole number of seconds from `MIN_RING_MS` to `MAX_RING_MS` inclusive; anything else
    raises ValueError, and nothing is clamped.
    """
    if type(value) is not int or not MIN_RING_MS <= value <= MAX_RING_MS or value % 1000:
        raise ValueError("Invalid speaker ring length")
    return value


def _ring_bytes(max_ms: Any) -> int:
    if type(max_ms) is not int or max_ms < 1:
        raise ValueError("Invalid ring length")
    return max_ms * BYTES_PER_MS


class PcmRing:
    """The last `max_ms` of session PCM, addressed by stream milliseconds; memory only.

    `max_bytes` is the one place its size is held; `resize` changes it (#226).
    """

    def __init__(self, max_ms: int = RING_MS):
        self.max_bytes = _ring_bytes(max_ms)
        self._buffer = bytearray()
        self._start = 0  # stream byte offset of `_buffer[0]`
        self._lock = threading.Lock()

    def append(self, pcm: bytes) -> None:
        with self._lock:
            self._buffer.extend(pcm)
            self._trim()

    def resize(self, max_ms: int) -> None:
        """Hold the last `max_ms` from now on; a shrink drops the oldest audio at once."""
        max_bytes = _ring_bytes(max_ms)
        with self._lock:
            self.max_bytes = max_bytes
            self._trim()

    def _trim(self) -> None:
        # Called with the lock held.
        excess = len(self._buffer) - self.max_bytes
        if excess > 0:
            excess += excess % 2  # keep sample alignment
            del self._buffer[:excess]
            self._start += excess

    def span(self, start_ms: int, end_ms: int) -> tuple[bytes, bool]:
        """The PCM for `[start_ms, end_ms)` that is still held, and whether it was clipped."""
        with self._lock:
            want_start, want_end = start_ms * BYTES_PER_MS, end_ms * BYTES_PER_MS
            start = max(want_start, self._start)
            end = min(want_end, self._start + len(self._buffer))
            if end <= start:
                return b"", want_end > want_start
            pcm = bytes(self._buffer[start - self._start : end - self._start])
            return pcm, start > want_start or end < want_end

    def diagnostic_span(self, start_ms: int, end_ms: int) -> bytearray | None:
        """One complete public turn in wipeable storage, bounded like enrollment verify."""
        with self._lock:
            start, end = (ms * BYTES_PER_MS - self._start for ms in (start_ms, end_ms))
            if not 0 <= start < end <= len(self._buffer) or end - start > (
                MAX_VERIFY_SECONDS * SAMPLE_RATE * 2
            ):
                return None
            return self._buffer[start:end]

    def clear(self) -> None:
        """Drop all held audio; the ring is then exactly a fresh ring of its size (#226)."""
        with self._lock:
            self._buffer.clear()
            self._start = 0


@dataclass(frozen=True)
class PresenceBinding:
    epoch: int
    revision: int
    state: str
    identity: str | None
    self_bound: bool
    self_generation: object

    def matches_entry(self, entry: PresenceBinding, identity: str) -> bool:
        if (
            self.state != "bound"
            or self.identity != identity
            or self.self_bound
            or entry.self_bound
            or self.self_generation is not entry.self_generation
            or self.epoch != entry.epoch
        ):
            return False
        if entry.state == "bound":
            return entry.identity == identity and self.revision == entry.revision
        eligible = entry.state in {"unbound", "unknown", "insufficient"} or (
            entry.state == "tentative" and entry.identity == identity
        )
        return eligible and self.revision == entry.revision + 1


@dataclass(frozen=True)
class BindingReceipt:
    utterance_id: str
    epoch: int
    revision: int
    identity: str
    kind: str


@dataclass
class LabelState:
    """One session label's accumulated evidence and shadow binding."""

    total: list[float] | None = None  # sum of speech-seconds x unit turn embedding
    seconds: float = 0.0
    turns: int = 0
    state: str = "unknown"
    identity: str | None = None  # bound identifier, else the closest enrolled one
    score: float | None = None  # accumulated score against `identity`
    scores: dict[str, float] = field(default_factory=dict)
    ever_bound: bool = False

    self_total: float = 0.0
    self_seconds: float = 0.0
    self_bound: bool = False

    def update_self(self, best, seconds, settings):
        if best is not None:
            self.self_total += seconds * best
            self.self_seconds += seconds
        if not self.self_seconds:
            return
        score = self.self_total / self.self_seconds
        person = max(self.scores.values(), default=-1.0)
        if self.state == "bound":
            self.self_bound = False
        elif self.self_bound:
            self.self_bound = score >= settings.tentative_threshold and score > person
        else:
            self.self_bound = (
                self.self_seconds >= settings.bind_min_seconds
                and score >= settings.bind_threshold
                and score >= person + SELF_BIND_MARGIN
            )

    def add(self, vector: list[float], seconds: float) -> list[float]:
        """Accumulate one unit turn embedding weighted by its speech seconds; the new mean."""
        weighted = [value * seconds for value in vector]
        self.total = (
            weighted if self.total is None else [a + b for a, b in zip(self.total, weighted)]
        )
        self.seconds += seconds
        self.turns += 1
        return normalize(self.total)


def bind(state: LabelState, scores: dict[str, float], settings: SpeakerIdConfig) -> None:
    """Update a label's shadow binding from its accumulated scores, with hysteresis.

    A bound label stays bound to its identifier while that score stays at or above the
    tentative threshold. Otherwise the label binds to the best-scoring identifier at or
    above the bind threshold once `bind_min_seconds` of speech has accumulated; is
    `tentative` at or above the tentative threshold (or above the bind threshold with too
    little speech); and is `unknown` below it.
    """
    state.scores = dict(scores)
    if state.state == "bound" and scores.get(state.identity, -1.0) >= settings.tentative_threshold:
        state.score = scores[state.identity]
        return
    best = min(scores, key=lambda identity: (-scores[identity], identity))
    score = scores[best]
    if score >= settings.bind_threshold and state.seconds >= settings.bind_min_seconds:
        state.state = "bound"
    elif score >= settings.tentative_threshold:
        state.state = "tentative"
    else:
        state.state = "unknown"
    state.identity, state.score = best, score


def _clear_match(scores: dict[str, float], identity: str, threshold: float) -> bool:
    """One independently scored voice must win against every competing enrollment."""
    best = scores.get(identity)
    return (
        best is not None
        and math.isfinite(best)
        and best >= threshold
        and all(
            math.isfinite(score) and best >= score + RECEIPT_MARGIN
            for other, score in scores.items()
            if other != identity
        )
    )


def _quoted(label: str) -> str:
    """A session label in double quotes: labels may hold spaces but never quotes.

    Session labels are contract identifiers (`[A-Za-z0-9_. -]`), so every note stays
    `key=value` parseable with `shlex.split`; all other values never hold spaces.
    """
    return '"' + label.replace('"', "") + '"'


def _number(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def _samples(pcm: bytes) -> array:
    values = array("h")
    values.frombytes(pcm[: len(pcm) // 2 * 2])
    if sys.byteorder != "little":
        values.byteswap()
    return values


def _pieces(spans: Any, start_ms: int, end_ms: int) -> list[tuple[int, int]]:
    """Valid `(start_ms, end_ms)` pieces clipped to `[start_ms, end_ms)`, sorted and merged.

    Anything malformed is dropped, so a bad value can only make a turn unsegmented.
    """
    if not isinstance(spans, (list, tuple)):
        return []
    clipped = []
    for piece in spans:
        if (
            isinstance(piece, (list, tuple))
            and len(piece) == 2
            and all(type(value) is int for value in piece)
        ):
            start, end = max(piece[0], start_ms), min(piece[1], end_ms)
            if end > start:
                clipped.append((start, end))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(clipped):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _default_embedder(settings: SpeakerIdConfig):
    return SpeakerEmbedder(
        settings.python, settings.model, threads=settings.threads, diagnostics=True
    )


def _default_entries(settings: SpeakerIdConfig) -> list[dict[str, Any]]:
    return Store(settings.store).entries()[0]


class ShadowSpeakerId:
    """Per-session identification; ordinary `audio` and `turn` calls never block or raise."""

    def __init__(
        self,
        settings: SpeakerIdConfig,
        *,
        report: Callable[[str], None] | None = None,
        embedder_factory: Callable[[SpeakerIdConfig], Any] = _default_embedder,
        entries: Callable[[SpeakerIdConfig], list[dict[str, Any]]] = _default_entries,
        queue_size: int = QUEUE_SIZE,
        ring_ms: int = RING_MS,
        route: str | None = None,
        self_voice_manifest=None,
    ):
        self.settings = settings
        self._manifest = self_voice_manifest
        self._self_prints = ()
        self._profile_thread = None
        self._profile_embedder = None
        # The host's input route kind (rightyo#164), only from the allowlist, appended to
        # the `key=value` notes so a mismatch can be attributed to an input chain.
        route = input_route(route)
        self._route = "" if route is None else f" route={route}"
        self._report_to = report
        self._embedder_factory = embedder_factory
        self._entries = entries
        self._queue: queue.Queue[
            tuple[int, str, int, int, bytes, bool, str | None, bool, threading.Event | None]
        ] = queue.Queue(maxsize=queue_size)
        # Synchronous voice checks, taken before queued turns.
        self._checks: queue.Queue[_EntryCheck | _ExitCheck | _SplitCheck] = queue.Queue(
            maxsize=ENTRY_CHECKS
        )
        self._ring = PcmRing(ring_ms)
        self._labels: dict[str, LabelState] = {}
        # Enrolled display names by identifier (hailing-station #434), for the voiceprints
        # compared this session; replaced whole, never changed, and never reported.
        self._names: dict[str, str] = {}
        # Owner-voice evidence (rightyo#164), never reported: the identifiers compared this
        # session (replaced whole), every identifier a label has bound to (only added to),
        # and the seconds of speech scored; the last two restart at `forget`, and are written
        # and read together under `_epoch_lock`.
        self._compared: frozenset[str] | None = None
        self._bound_ids: set[str] = set()
        # Bumped by `forget` (hailing-station #735 S-1): a queued or in-flight turn scored for
        # an earlier epoch never commits, so nothing from before a reset survives it.
        self._epoch = 0
        # Binding changes invalidate cached authority without resetting label evidence or
        # discarding other queued public turns (the separate forget epoch's job).
        self._binding_revisions: dict[str, int] = {}
        # A later turn may use a label that was not engaged when an entry was recorded.
        # Rotate on any self-binding change so all three labels are covered across time.
        self._self_generation = object()
        self._first_binds: dict[str, BindingReceipt] = {}
        self._presence_scores: dict[tuple[str, str], dict[str, float]] = {}
        # Live jobs only, from queue admission through scoring or discard.
        self._pending_presence_scores: set[tuple[int, str, str]] = set()
        self._epoch_lock = threading.Lock()
        self._presence_settled = threading.Condition(self._epoch_lock)
        self.scored_seconds = 0.0
        self._stop = threading.Event()  # discard pending work and exit
        self._closing = threading.Event()  # finish pending work, then exit
        self._off = threading.Event()  # failed or nothing to compare against
        self._embedder = None
        self._embedder_lock = threading.Lock()
        self._admission = threading.Condition()
        self._foreground_jobs = 0  # Includes work already taken from either queue.
        self._diagnostic = None
        self._diagnostic_thread = None
        self._diagnostic_idle = False
        self._thread = threading.Thread(target=self._run, name="rightyo-speaker-id", daemon=True)
        self.offered = self.scored = self.short = self.overlap = 0
        self.dropped = self.clipped = self.inferred = 0
        self.unsegmented = 0  # turns without own-label timeline pieces (#148)
        self.labelled_ms = 0  # own-label timeline audio taken from the ring (#148)

    @property
    def active(self) -> bool:
        return not (self._off.is_set() or self._stop.is_set() or self._closing.is_set())

    def start(self) -> None:
        self._thread.start()

    def binding(self, label: str) -> tuple[str, str | None] | None:
        """A label's current state and identifier, or None before it was first scored.

        Never blocks: committed `LabelState` objects are replaced, never changed, so this
        reads one consistent snapshot without waiting for the worker. Once identification
        has switched itself off mid-session (a failed model, no voiceprint), no label is
        reported bound any more.
        """
        if self._off.is_set() and not (self._closing.is_set() or self._stop.is_set()):
            return None
        state = self._labels.get(label)
        if state is None or (state.identity is None and self._self_prints):
            return None
        if state.state == "unknown" and (
            self._epoch > 0 or state.seconds < self.settings.bind_min_seconds
        ):
            # Too little speech to say this is *not* an enrolled voice: one short, noisy turn
            # of the owner scores low. Only a label with as much evidence as binding needs
            # may be judged a non-enrolled participant; until then it stays undetermined.
            # After a renewal, below-bar labels stay unknown until a public turn binds.
            return "insufficient", state.identity
        return state.state, state.identity

    def self_bound(self, label: str) -> bool:
        """Read the committed label state without waiting for inference."""
        with self._epoch_lock:
            state = self._labels.get(label)
            if self._off.is_set() and not (self._closing.is_set() or self._stop.is_set()):
                return False
            return state is not None and state.self_bound

    def display_name(self, identity: str) -> str | None:
        """The enrolled display name of a compared identifier, or None; never blocks."""
        name = self._names.get(identity)
        return name if isinstance(name, str) else None

    def binding_snapshot(self, label: str):
        """An atomic binding/revision snapshot; detects changes away and back too.

        Only this label's person or self binding changes advance its revision, not another
        label's binding or new evidence for the same binding. The forget epoch also
        invalidates snapshots across renewal. Never waits for inference; shares the
        brief bookkeeping lock.
        """
        with self._epoch_lock:
            return (self._epoch, self._binding_revisions.get(label, 0)), self.binding(label)

    def presence_snapshot(self, label: str) -> PresenceBinding | None:
        with self._epoch_lock:
            if not self.active:
                return None
            state, identity = self.binding(label) or ("unbound", None)
            evidence = self._labels.get(label)
            return PresenceBinding(
                self._epoch,
                self._binding_revisions.get(label, 0),
                state,
                identity,
                evidence is not None and evidence.self_bound,
                self._self_generation,
            )

    def take_presence_score(self, label, utterance_id, owners) -> PresenceScore:
        """Read a turn's below-owner verdict, pending work, or None for no score."""
        with self._epoch_lock:
            if self._stop.is_set():
                return None
            scores = self._presence_scores.pop((label, utterance_id), None)
            compared_owners = (self._compared or frozenset()).intersection(owners)
            if scores is not None:
                # A worker failure leaves completed evidence valid until a speaker forget.
                if not compared_owners or not all(
                    owner in scores and math.isfinite(scores[owner]) for owner in compared_owners
                ):
                    return None
                return all(
                    scores[owner] < self.settings.bind_threshold for owner in compared_owners
                )
            if (
                not self._off.is_set()
                and (compared_owners or self._compared is None)
                and (self._epoch, label, utterance_id) in self._pending_presence_scores
            ):
                return "pending"
            return None

    def matches_owner_turn(self, label, utterance_id, owner) -> bool:
        """Check the bound owner against this turn's scores, waiting only for its live job."""
        with self._presence_settled:
            epoch = self._epoch
            pending = (epoch, label, utterance_id)
            if not self._presence_settled.wait_for(
                lambda: pending not in self._pending_presence_scores or not self.active,
                timeout=ENTRY_CHECK_TIMEOUT_S,
            ):
                return False
            scores = self._presence_scores.get((label, utterance_id))
            return (
                self.active
                and self._epoch == epoch
                and self.binding(label) == ("bound", owner)
                and scores is not None
                and scores.keys() == self._compared
                and _clear_match(scores, owner, self.settings.bind_threshold)
            )

    def first_bind_identity(self, label: str, utterance_id: str) -> str | None:
        """Take this turn's first-bind receipt if the original binding still holds."""
        with self._epoch_lock:
            receipt = self._first_binds.get(label)
            if receipt is None or receipt.utterance_id != utterance_id:
                return None
            del self._first_binds[label]
            if (receipt.epoch, receipt.revision) != (self._epoch, self._binding_revisions[label]):
                return None
            if not self.active or self.binding(label) != ("bound", receipt.identity):
                return None
            return receipt.identity

    def owner_evidence(self, owners) -> tuple[bool, bool, float]:
        """Owner-voice evidence for `owners` (rightyo#164); never waits on the worker.

        Whether an owner identifier's voiceprint is compared this session, whether any
        label has bound to one, and the seconds of speech scored so far. Scored speech is
        always a single label's own, unoverlapped timeline audio (#148). The seconds and the
        bindings are read together under the epoch lock (held briefly by `_score` and
        `forget`), so a `forget` between them never pairs old seconds with no bindings.
        """
        owners = tuple(owners)
        compared = self._compared or ()
        with self._epoch_lock:
            seconds = self.scored_seconds
            bound = any(owner in self._bound_ids for owner in owners)
        return any(owner in compared for owner in owners), bound, seconds

    def _report(self, message: str) -> None:
        if self._report_to is not None:
            with contextlib.suppress(Exception):
                self._report_to(message)

    # ------------------------------------------------------------------ audio thread

    def audio(self, pcm: bytes) -> None:
        """Keep session PCM for later turn spans; called before the processor sees it."""
        if self.active:
            with contextlib.suppress(Exception):
                self._ring.append(pcm)

    @property
    def epoch(self) -> int:
        """The current speaker epoch, bumped by each `forget` (#735 S-1). A caller that decides
        a turn is public reads it in the same step (#242 round 23) and passes it to `turn`, so
        a `forget` in between discards the turn instead of scoring it for the new labels."""
        with self._epoch_lock:
            return self._epoch

    def turn(
        self,
        turn,
        *,
        inferred: bool = False,
        spans=None,
        epoch: int | None = None,
        wait=False,
        in_window=False,
    ) -> None:
        """Queue one finalized turn for scoring; never raises.

        `wait` is used for unbound public roles after a renewal or warmup join: finish this turn's
        scoring before its role is first published. The embedder owns its request timeout;
        worker failure/discard also releases the waiter.
        Normal shadow scoring remains asynchronous.

        `spans` are the `(start_ms, end_ms)` stream-time pieces of the turn's span that the
        diarizer timeline gave the turn's own label and no other speaker (#148). Only that
        audio is embedded. A turn without them (None, or none inside its span) is counted
        as unsegmented and never scored: its whole span may hold another voice.

        A turn with inferred-label words (edge attribution or a tail join, #137) is
        counted as inferred and scored on its labelled pieces only. The inferred words lie
        outside the label's timeline segments, so their audio, which may be another
        speaker's, is never accumulated into the label.

        `epoch` is the speaker epoch read when the turn was accepted (see `epoch`): a turn
        from an earlier epoch is never queued, and one queued just before a `forget` is
        dropped by the worker. None takes the epoch now.
        """
        try:
            if epoch is None:
                epoch = self.epoch
            elif epoch != self.epoch:
                # #242 round 23: accepted before a `forget`; its label may now be someone else.
                return
            score_self = in_window and bool(self._self_prints)
            if (
                not self.active
                or (self._compared == frozenset() and not score_self)
                or turn.speaker_id is None
                or turn.speaker_provenance != "diarization-timeline"
            ):
                return
            self.offered += 1
            if inferred:
                self.inferred += 1
            if turn.overlap:
                # Two voices at once would blur the label's evidence.
                self.overlap += 1
                return
            pieces = _pieces(spans, turn.start_ms, turn.end_ms)
            if not pieces:
                self.unsegmented += 1
                return
            labelled_ms = sum(end - start for start, end in pieces)
            self.labelled_ms += labelled_ms
            parts, clipped = [], False
            for start, end in pieces:
                part, cut = self._ring.span(start, end)
                parts.append(part)
                clipped |= cut
            self.clipped += clipped
            pcm = b"".join(parts)
            if not pcm:
                return
            try:
                done = threading.Event() if wait else None
                utterance_id = turn.utterance_id if self.settings.roles else None
                item = (
                    epoch,
                    turn.speaker_id,
                    turn.end_ms - turn.start_ms,
                    labelled_ms,
                    pcm,
                    score_self,
                    utterance_id,
                    inferred,
                    done,
                )
                with self._epoch_lock:
                    if epoch != self._epoch or not self.active:
                        return
                    if utterance_id is not None:
                        self._pending_presence_scores.add((epoch, turn.speaker_id, utterance_id))
                try:
                    self._offer(self._queue, item)
                except Exception:
                    self._settle_presence_score(epoch, turn.speaker_id, utterance_id)
                    raise
                if self._off.is_set() or self._stop.is_set():
                    # A late enqueue can miss the worker's final drain.
                    self._discard_queue()
                    return
                if done is not None:
                    while not done.wait(0.05):
                        # Admission can race the worker's final drain. Never leave a
                        # late enqueue waiting on a worker that has already exited.
                        if self._off.is_set() or self._stop.is_set():
                            self._discard_queue()
                            return
            except queue.Full:
                self.dropped += 1
                if self.dropped == 1:
                    self._report("speaker_id worker busy; dropping turns (counted)")
        except Exception:  # noqa: BLE001 - shadow work never affects the session
            pass

    def _offer(self, target, item):
        with self._admission:
            self._foreground_jobs += 1
            if self._diagnostic is not None:
                self._diagnostic[0].cancel("busy")
        try:
            target.put_nowait(item)
        except Exception:
            self._foreground_done()
            raise

    def _foreground_done(self):
        with self._admission:
            self._foreground_jobs -= 1

    def try_unlabelled_score(self, start_ms, end_ms, owners):
        """Try once, without using either foreground queue or waiting for a result."""
        ticket = TurnVoiceprint()
        if not self._admission.acquire(blocking=False):
            return ticket
        try:
            if not self.active:
                ticket.cancel("no_turn_embedding")
                return ticket
            if self._compared is None or self._foreground_jobs:
                return ticket
            if self._diagnostic_thread is None or self._owners_unavailable(owners):
                ticket.cancel("no_turn_embedding")
                return ticket
            if self._diagnostic_idle:
                self._diagnostic_idle = False
                self._diagnostic = (ticket, start_ms, end_ms, owners)
                self._admission.notify()
        finally:
            self._admission.release()
        return ticket

    def _diagnostics(self, embed, prints):
        while True:
            with self._admission:
                self._diagnostic = None
                if self._off.is_set():
                    return
                self._diagnostic_idle = True
                self._admission.wait_for(lambda: self._diagnostic is not None or self._off.is_set())
                if self._diagnostic is None:
                    return
                ticket, start_ms, end_ms, owners = self._diagnostic
            refs = [prints[o] for o in owners if o in prints]
            self._measure_unlabelled(ticket, start_ms, end_ms, refs, embed)

    def _measure_unlabelled(self, ticket, start_ms, end_ms, refs, embed):
        try:
            if ticket.cancelled:
                return
            with ticket.cancellation_fd() as fd:
                pcm = self._ring.diagnostic_span(start_ms, end_ms)
                if pcm is None:
                    ticket.finish(None, None, "no_turn_embedding")
                    return
                result = _isolated_owner_score(
                    pcm, lambda window: embed(window, fd), refs, 0, lambda: ticket.cancelled
                )
            ticket.finish(*result)
        except Exception:  # Diagnostics cannot switch off identification.
            ticket.finish(None, None, "no_turn_embedding")

    # ------------------------------------------------------------------ worker thread

    @contextlib.contextmanager
    def _open_profile_embedder(self):
        try:
            token = SpeakerEmbedder.on_spawn.set(self._register_profile_embedder)
            try:
                embedder = self._embedder_factory(self.settings)
            finally:
                SpeakerEmbedder.on_spawn.reset(token)
            if embedder is self._embedder:
                raise ValueError("reference embedder is shared")
            self._register_profile_embedder(embedder)
            yield embedder
        finally:
            self._close_profile_embedder()

    def _register_profile_embedder(self, embedder):
        with self._embedder_lock:
            self._profile_embedder = embedder
            if self._stop.is_set():
                raise ValueError("reference loading stopped")

    def _close_profile_embedder(self, *, interrupt=False):
        with self._embedder_lock:
            embedder = self._profile_embedder
            if embedder is None:
                return
            if interrupt and isinstance(embedder, SpeakerEmbedder):
                close = embedder.terminate
            else:
                self._profile_embedder = None
                close = embedder.close
        close()

    def _load_profile(self, model_sha):
        vectors = load_profile(
            self._manifest,
            self.settings,
            model_sha,
            self._open_profile_embedder,
            self._report,
            self._stop,
        )
        with self._epoch_lock:
            if not self._stop.is_set():
                self._self_prints = vectors
                if not vectors and not self._compared:
                    self._off.set()

    def _run(self) -> None:
        embedder = None
        profile_pending = self._manifest is not None
        try:
            embedder = self._embedder_factory(self.settings)
            with self._embedder_lock:
                self._embedder = embedder
            if self._stop.is_set():
                return
            model = dict(embedder.model)
            matched = [
                entry
                for entry in self._entries(self.settings)
                if all(entry["model"].get(key) == model.get(key) for key in ("id", "revision"))
                and entry["model"].get("sha256") == model.get("sha256")
            ]
            prints = {entry["id"]: normalize(entry["embedding"]) for entry in matched}
            self._names = {
                entry["id"]: entry["display_name"]
                for entry in matched
                if isinstance(entry.get("display_name"), str)
            }
            embed = getattr(embedder, "embed_diagnostic", None)
            if prints and callable(embed):
                try:
                    self._diagnostic_thread = threading.Thread(
                        target=self._diagnostics,
                        args=(embed, prints),
                        name="rightyo-turn-voiceprint",
                        daemon=True,
                    )
                    self._diagnostic_thread.start()
                except RuntimeError:
                    self._diagnostic_thread = None
            self._compared = frozenset(prints)
            if profile_pending:
                try:
                    self._profile_thread = threading.Thread(
                        target=self._load_profile,
                        args=(model.get("sha256"),),
                        name="rightyo-self-profile",
                        daemon=True,
                    )
                    with self._embedder_lock:
                        if self._stop.is_set():
                            return
                        self._profile_thread.start()
                except Exception:
                    self._report("self_profile voices=0 unavailable reason=worker")
                    self._profile_thread = None
                profile_pending = False
            if not prints and self._profile_thread is None:
                self._off.set()
                self._report("speaker_id live: no voiceprint enrolled with this model; shadow off")
                return
            self._report(f"speaker_id start enrolled={len(prints)}{self._route}")
            while not self._stop.is_set() and not self._off.is_set():
                try:
                    check = self._checks.get_nowait()
                except queue.Empty:
                    pass
                else:
                    try:
                        if isinstance(check, _SplitCheck):
                            self._check_split(embedder, prints, check)
                        elif self._owners_unavailable(check.owners):
                            # A check queued during startup had no enrollment snapshot yet.
                            check.done.set()
                        elif isinstance(check, _ExitCheck):
                            self._exit_check(embedder, prints, check)
                        else:
                            self._check(embedder, prints, check)
                    finally:
                        self._foreground_done()
                    continue
                try:
                    item = self._queue.get(timeout=0.05)
                except queue.Empty:
                    if self._closing.is_set():
                        break
                    continue
                try:
                    if self._stop.is_set():
                        break
                    self._score(embedder, prints, *item[:-1])
                finally:
                    self._finish_turn_job(item)
        except Exception:  # noqa: BLE001 - any failure switches shadow ID off, once
            self._off.set()
            if not self._stop.is_set():
                self._report("speaker_id unavailable; shadow identification off for this session")
        finally:
            if profile_pending:
                self._report("self_profile voices=0 unavailable reason=worker")
            with self._epoch_lock:
                self._off.set()
                self._presence_settled.notify_all()
            self._discard_queue()
            self._release_checks()
            with self._admission:
                if self._diagnostic is not None and not self._closing.is_set():
                    self._diagnostic[0].cancel("no_turn_embedding")
                self._admission.notify_all()
            if self._diagnostic_thread is not None:
                # Let normal drain finish a final score and its wipes before closing the model.
                self._diagnostic_thread.join(CLOSE_DRAIN_SECONDS)
            if embedder is not None:
                with contextlib.suppress(Exception):
                    embedder.close()

    def forget(self) -> None:
        """Drop every label's evidence and binding (hailing-station #735 S-1): called when
        a contaminated diarizer is reset, so no stale label evidence survives.
        Enrolled voices bind again on their first above-bar public turn. Never blocks on the worker.

        The owner-voice evidence restarts with them (round 18): seconds scored before, kept
        without the bindings they produced, would soon report a recognised owner as not."""
        with self._epoch_lock:
            self._epoch += 1
            self._binding_revisions = {}
            self._first_binds.clear()
            self._presence_scores.clear()
            self._pending_presence_scores.clear()
            self._presence_settled.notify_all()
            self._labels = {}
            self._bound_ids = set()
            self.scored_seconds = 0.0
        with self._admission:
            if self._diagnostic is not None:
                self._diagnostic[0].cancel("no_turn_embedding")
        self._discard_queue()

    def _score(
        self,
        embedder,
        prints: dict[str, list[float]],
        epoch: int,
        label: str,
        turn_ms: int,
        labelled_ms: int,
        pcm: bytes,
        in_window: bool = False,
        utterance_id: str | None = None,
        inferred: bool = False,
    ):
        if not prints and not in_window:
            return
        samples = speech(_samples(pcm))
        seconds = len(samples) / SAMPLE_RATE
        if seconds < self.settings.min_turn_seconds:
            self.short += 1
            return
        samples = samples[: int(MAX_VERIFY_SECONDS * SAMPLE_RATE)]
        seconds = len(samples) / SAMPLE_RATE
        vector, _ = voiceprint(embedder.embed, samples)
        comparable = {key: value for key, value in prints.items() if len(value) == len(vector)}
        if prints and not comparable:
            raise ValueError("no comparable voiceprint")
        turn_scores = {key: cosine(vector, value) for key, value in comparable.items()}
        self_score = None
        if in_window:
            self_score = max(
                (cosine(vector, ref) for ref in self._self_prints if len(ref) == len(vector)),
                default=None,
            )
        # Update a copy and commit it only once complete, so a failure part-way never
        # leaves a label half-updated (or created without a score).
        with self._epoch_lock:
            if epoch != self._epoch:
                return  # Queued before a `forget`: its label may now be someone else.
            previous = self._labels.get(label)
            state = LabelState() if previous is None else replace(previous)
            if comparable:
                mean = state.add(vector, seconds)
                bind(
                    state,
                    {key: cosine(mean, value) for key, value in comparable.items()},
                    self.settings,
                )
            else:
                state.turns += 1
                state.seconds += seconds
            rule = "accumulated" if state.state == "bound" else "-"
            if (
                previous is not None
                and previous.state == "bound"
                and state.state == "bound"
                and previous.identity == state.identity
            ):
                rule = "-"
            if turn_scores and epoch > 0 and state.state != "bound":
                # Renewal changes labels, not enrollment. The first independently scored
                # public turn can bind with accumulated evidence, without the duration minimum.
                best = min(turn_scores, key=lambda key: (-turn_scores[key], key))
                if (
                    turn_scores[best] >= self.settings.bind_threshold
                    and state.scores.get(best, -1.0) >= self.settings.bind_threshold
                ):
                    state.state, state.identity, state.score = "bound", best, state.scores[best]
                    rule = "rebind"
            single = self.settings.single_turn_bind_threshold
            if (
                state.state != "bound"
                and turn_scores
                and single is not None
                and (previous is None or previous.state != "bound")
                and seconds >= self.settings.single_turn_bind_min_seconds
            ):
                best = min(turn_scores, key=lambda key: (-turn_scores[key], key))
                accumulated_best = min(state.scores, key=lambda key: (-state.scores[key], key))
                if (
                    turn_scores[best] >= single
                    and state.scores.get(best, -1.0) >= self.settings.bind_threshold
                    and best == accumulated_best
                ):
                    state.state, state.identity, state.score = "bound", best, state.scores[best]
                    rule = "single"
            if self._self_prints:
                state.update_self(self_score, seconds, self.settings)
            self_changed = state.self_bound != (previous is not None and previous.self_bound)
            if self_changed:
                self._self_generation = object()
                # Pending decisions and presence entries share this self-binding boundary.
                self._first_binds.clear()
            if self_changed or (
                comparable
                and (
                    previous is None
                    or (previous.state, previous.identity) != (state.state, state.identity)
                )
            ):
                self._binding_revisions[label] = self._binding_revisions.get(label, 0) + 1
            turn_score = turn_scores.get(state.identity)
            if state.state == "bound" and state.identity is not None:
                # Accumulated evidence can bind the label on a different speaker's turn.
                if (
                    epoch == 0
                    and not state.ever_bound
                    and not inferred
                    and utterance_id is not None
                    and len(turn_scores) == len(prints)
                    and _clear_match(turn_scores, state.identity, self.settings.bind_threshold)
                ):
                    if len(self._first_binds) >= MAX_BINDING_RECEIPTS:
                        del self._first_binds[next(iter(self._first_binds))]
                    self._first_binds[label] = BindingReceipt(
                        utterance_id, epoch, self._binding_revisions[label], state.identity, rule
                    )
                state.ever_bound = True
                self._bound_ids.add(state.identity)
            self._labels[label] = state
            if utterance_id is not None and turn_scores:
                self._pending_presence_scores.discard((epoch, label, utterance_id))
                if len(self._presence_scores) >= MAX_PRESENCE_SCORES:
                    del self._presence_scores[next(iter(self._presence_scores))]
                self._presence_scores[label, utterance_id] = turn_scores
                self._presence_settled.notify_all()
            self.scored += 1
            # In the same epoch as its binding: never counted after a `forget`.
            if comparable:
                self.scored_seconds += seconds
        # Report after the bookkeeping, best-effort: a failing channel changes nothing.
        if state.self_bound:
            turn_score = self_score
        self._report(
            f"speaker_id label={_quoted(label)} turn_ms={turn_ms}"
            f" labelled_ms={labelled_ms} speech_ms={round(seconds * 1000)}"
            f" turn_score={_number(turn_score, '.3f')} {self._state_note(state)}{self._route}"
            f" bind={rule}"
        )

    @staticmethod
    def _state_note(state):
        if state.self_bound:
            return (
                f"acc_score={state.self_total / state.self_seconds:.3f}"
                f" acc_s={state.self_seconds:.1f} state=self"
            )
        return (
            f"acc_score={_number(state.score, '.3f')} acc_s={state.seconds:.1f}"
            f" state={state.state} id={state.identity or '-'}"
        )

    def _owners_unavailable(self, owners):
        compared = self._compared
        return compared is not None and compared.isdisjoint(owners)

    def matches_owner_pieces(self, owner, spans) -> bool:
        """Verify both sides of a public label switch without changing speaker evidence."""
        if not self.active or not self.settings.roles or self._owners_unavailable((owner,)):
            return False
        check = _SplitCheck(owner, spans)
        try:
            self._offer(self._checks, check)
        except queue.Full:
            return False
        if not check.done.wait(ENTRY_CHECK_TIMEOUT_S):
            check.done.set()  # Cancel remaining work, even if the worker has started.
            return False
        return self.active and check.matched

    def _check_split(self, embedder, prints, check: _SplitCheck) -> None:
        # A strong prefix must never carry a guest's continuation over the threshold.
        # Require the same margin over every other enrollment on every window (#391).
        try:
            if check.owner not in prints or len(check.spans) != 2:
                return
            threshold = self.settings.single_turn_bind_threshold
            if threshold is None:
                threshold, minimum = self.settings.bind_threshold, self.settings.min_turn_seconds
            else:
                minimum = self.settings.single_turn_bind_min_seconds
            for start, end in check.spans:
                if check.done.is_set() or not self.active:
                    return
                pcm, clipped = self._ring.span(start, end)
                if clipped or not pcm:
                    return
                samples = speech(_samples(pcm))
                if len(samples) < minimum * SAMPLE_RATE:
                    return
                for window in windows(samples):
                    if check.done.is_set() or not self.active:
                        return
                    vector, _ = voiceprint(embedder.embed, window)
                    if any(len(ref) != len(vector) for ref in prints.values()):
                        return
                    scores = {key: cosine(vector, ref) for key, ref in prints.items()}
                    if not _clear_match(scores, check.owner, threshold):
                        return
            check.matched = True
        except Exception:  # A failed probe leaves the original speaker boundary intact.
            return
        finally:
            check.done.set()

    def entry_score(self, start_ms: int, end_ms: int, spans, owners) -> EntryScore:
        """A privacy-entry voice check (hailing-station #735, rightyo#250): the turn's own
        label timeline pieces (`spans`, #148) and the rest of `[start_ms, end_ms)`, the
        inferred words, each taken from the ring and scored on its own against `owners`'
        voiceprints by the worker, so a guest's words joined under the owner's label are
        judged as themselves, never averaged into his. Any part outside the ring is
        `clipped`. Blocks the caller at most `ENTRY_CHECK_TIMEOUT_S`; never raises. Nothing
        is kept or reported here."""
        try:
            owners = tuple(owners)
            if not self.active or self._owners_unavailable(owners):
                return EntryScore(None, None, 0, "unavailable")
            pieces = _pieces(spans, start_ms, end_ms)
            gaps, at = [], start_ms
            for start, end in pieces:
                if start > at:
                    gaps.append((at, start))
                at = end
            if end_ms > at:
                gaps.append((at, end_ms))
            parts: list[list[bytes]] = [[], []]
            for index, ranges in enumerate((pieces, gaps)):
                for start, end in ranges:
                    pcm, clipped = self._ring.span(start, end)
                    if clipped or not pcm:
                        return EntryScore(None, None, 0, "clipped")
                    parts[index].append(pcm)
            check = _EntryCheck(b"".join(parts[0]), tuple(parts[1]), owners)
            try:
                self._offer(self._checks, check)
            except queue.Full:
                return EntryScore(None, None, 0, "busy")
            if not check.done.wait(ENTRY_CHECK_TIMEOUT_S):
                return EntryScore(None, None, 0, "timeout")
            return check.result
        except Exception:  # noqa: BLE001 - a check that fails refuses, never raises
            return EntryScore(None, None, 0, "unavailable")

    def exit_score(self, pcm: bytearray | memoryview, owners) -> EntryScore:
        """Score only an exit candidate, without binding, accumulation or immutable PCM.

        Always wipes the borrowed buffer, including unavailable/busy/timeout/error.
        Queued checks wait at most ENTRY_CHECK_TIMEOUT_S; an in-flight embed must finish
        (or hit the local embedder's timeout) before releasing its borrowed audio.
        """
        check = _ExitCheck(pcm, owners)
        try:
            if (
                not self.active
                or self._owners_unavailable(check.owners)
                or not pcm
                or len(pcm) > PRIVATE_TURN_MAX_BYTES
            ):
                return check.result
            try:
                self._offer(self._checks, check)
            except queue.Full:
                return check.result
            if not check.done.wait(ENTRY_CHECK_TIMEOUT_S):
                return EntryScore(None, None, 0, "timeout")
            return check.result
        except Exception:  # noqa: BLE001 - no exception content crosses the privacy boundary
            return EntryScore(None, None, 0, "unavailable")
        finally:
            # Let an in-flight check stop before its next window; wait for its current
            # local embed and wipes before releasing the borrowed PCM.
            check.cancelled = True
            with check.lock:
                wipe(pcm)

    def _exit_check(self, embedder, prints, check: _ExitCheck) -> None:
        with check.lock:
            if check.cancelled:
                check.done.set()
                return
            try:
                score, _, reason = _isolated_owner_score(
                    check.pcm,
                    getattr(embedder, "embed_private", embedder.embed),
                    [prints[o] for o in check.owners if o in prints],
                    self.settings.entry_min_seconds,
                    lambda: check.cancelled,
                )
                outcome = "scored" if score is not None else "unavailable"
                if reason == "short":
                    outcome = "short"
                check.result = EntryScore(score, None, 0, outcome)
            except Exception:  # noqa: BLE001 - failures reveal no content and never bind
                check.result = EntryScore(None, None, 0, "unavailable")
            finally:
                wipe(check.pcm)
                check.done.set()

    def _check(self, embedder, prints: dict[str, list[float]], check: _EntryCheck) -> None:
        """Scores one entry check on the worker; any failure is its outcome, never the
        worker's (the turn scoring and the session carry on)."""

        def best(samples) -> float | None:
            samples = samples[: int(MAX_VERIFY_SECONDS * SAMPLE_RATE)]
            vector, _ = voiceprint(embedder.embed, samples)
            scores = [
                cosine(vector, prints[owner])
                for owner in check.owners
                if owner in prints and len(prints[owner]) == len(vector)
            ]
            return max(scores) if scores else None

        result = EntryScore(None, None, 0, "unavailable")
        try:
            own = speech(_samples(check.labelled)) if check.labelled else array("h")
            # Codex P1 on #250 (0f40847): each gap is its own inferred piece, possibly another
            # voice, so each is scored alone, never averaged with the others. Its speech is
            # measured from the owner's own loudest frame (#250 round 6): room noise 35 dB
            # under his voice is not a word, while a word at speaking level still is.
            peak = max(frame_energies(_samples(check.labelled)), default=0.0)
            voiced = [
                rest
                for rest in (speech(_samples(gap), peak=peak) for gap in check.gaps)
                if len(rest)
            ]
            rest_ms = round(sum(len(rest) for rest in voiced) * 1000 / SAMPLE_RATE)
            longest = round(max((len(rest) for rest in voiced), default=0) * 1000 / SAMPLE_RATE)
            if len(own) / SAMPLE_RATE < self.settings.entry_min_seconds:
                result = EntryScore(None, None, rest_ms, "short", longest)
            else:
                labelled = best(own)
                # Codex P1 on #250 (2b90c8c): any voiced gap is scored, however short, since a
                # short word ("go") can complete an entry; one that cannot be scored refuses
                # (`entry_voice`: no score with speech), never passes unjudged.
                # #250 round 7 (Codex P1 at caff9c4): one gap may still hold his short word and
                # a guest's; every half-overlapping window of it must score as him, so the
                # guest's part is judged nearly on its own, never averaged across the gap.
                size = self.settings.entry_window_seconds
                scores = [
                    min(scored, default=None) if None not in scored else None
                    for scored in (
                        [best(window) for window in windows(rest, size, size / 2)]
                        for rest in voiced
                    )
                ]
                remainder = (
                    min(scores) if scores and all(score is not None for score in scores) else None
                )
                if labelled is not None:
                    result = EntryScore(labelled, remainder, rest_ms, "scored", longest)
        except Exception:  # noqa: BLE001 - one check's failure refuses that entry only
            result = EntryScore(None, None, 0, "unavailable")
        finally:
            check.result = result
            check.done.set()

    def _release_checks(self) -> None:
        while True:
            try:
                check = self._checks.get_nowait()
            except queue.Empty:
                return
            self._foreground_done()
            check.done.set()

    def _discard_queue(self) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return
            self._finish_turn_job(item)

    def _finish_turn_job(self, item) -> None:
        epoch, label, _, _, _, _, utterance_id, _, done = item
        self._settle_presence_score(epoch, label, utterance_id)
        self._foreground_done()
        if done is not None:
            done.set()

    def _settle_presence_score(self, epoch, label, utterance_id) -> None:
        if utterance_id is not None:
            with self._epoch_lock:
                self._pending_presence_scores.discard((epoch, label, utterance_id))
                self._presence_settled.notify_all()

    # ------------------------------------------------------------------ teardown

    def close(
        self, *, drain: bool = False, self_count: int | None = None, tag_summary: str = ""
    ) -> None:
        """End the worker; with `drain`, score already queued turns first (bounded wait)."""
        if drain:
            self._closing.set()
            if self._thread.is_alive():
                self._thread.join(CLOSE_DRAIN_SECONDS)
        self._stop.set()
        with self._epoch_lock:
            self._presence_settled.notify_all()
        with self._admission:
            if self._diagnostic is not None:
                self._diagnostic[0].cancel("no_turn_embedding")
        if self._thread.is_alive():
            self._thread.join(0.5)
        if self._thread.is_alive():
            # A pending embed is unblocked by ending its worker process.
            with self._embedder_lock:
                embedder = self._embedder
            if embedder is not None:
                with contextlib.suppress(Exception):
                    embedder.close()
            self._thread.join(2)
        with self._embedder_lock:
            loader = self._profile_thread
        if loader is not None and loader.is_alive():
            with contextlib.suppress(Exception):
                self._close_profile_embedder(interrupt=True)
            loader.join(3)
            if loader.is_alive():
                self._report("self_profile shutdown incomplete reason=timeout")
        if self._diagnostic_thread is not None:
            self._diagnostic_thread.join(2)
        self._ring.clear()
        if not self.offered and not self_count and not tag_summary and self._manifest is None:
            return
        # Each line is formatted on its own and best-effort, so one bad value never costs
        # the others (and the summary always follows).
        with self._epoch_lock:
            self._presence_scores.clear()
            labels = dict(self._labels)
        for label in sorted(labels):
            with contextlib.suppress(Exception):
                state = labels[label]
                self._report(
                    f"speaker_id final label={_quoted(label)} turns={state.turns}"
                    f" {self._state_note(state)}{self._route}"
                )
        self._report(
            f"speaker_id summary offered={self.offered} scored={self.scored}"
            f" short={self.short} overlap={self.overlap} dropped={self.dropped}"
            f" clipped={self.clipped} inferred={self.inferred}"
            f" unsegmented={self.unsegmented} labelled_ms={self.labelled_ms}{self._route}"
            + ("" if self_count is None else f" self={self_count}")
            + (f" {tag_summary}" if tag_summary else "")
            + (
                f" self_bound={sum(s.self_bound for s in labels.values())}"
                if self._manifest is not None
                else ""
            )
        )


class EnrolledRoles(ConfiguredPriorityProvider):
    """Per-turn speaker roles from live identification (#137 step 4b); never blocks.

    `role_for` is asked once per turn when the turn is first emitted, and reads whatever
    the identifier has bound by then:

    - no speaker label: `unknown`;
    - a label configured by session label in `speakers`: that role, as before;
    - a label bound to an enrolled identifier: the role `speakers` gives that identifier
      (`owner` or `trusted`), else `participant`;
    - a label with at least `bind_min_seconds` of speech matching no enrolled voice: `participant`;
    - a label not yet scored, with too little speech to judge, `tentative`, or with
      identification off: `unknown`.

    Only session-stable, unoverlapped `diarization-timeline` labels are ever looked up,
    since those are the only ones the identifier scores.

    With `emit_names` (hailing-station #434), `name_for` gives the enrolled display name
    of a turn's bound, non-owner identity; the event producer validates it before use.
    """

    # Read by `SpeechEvents`: roles are resolved per turn, and enrolled precedence applies.
    per_turn = True

    def __init__(
        self, priority: SpeakerPriority, follow_up_min_probability=None, *, emit_names=False
    ) -> None:
        super().__init__(priority)
        self.follow_up_min_probability = follow_up_min_probability
        self.emit_names = emit_names is True
        self.source = None  # the session's `ShadowSpeakerId`, once started
        # The binding the latest `role_for` resolved, as (utterance id, label, binding), so
        # `name_for` names the identity that role came from, never a later rebinding.
        self._resolved = None
        # The latest turn's own-label pieces, as (utterance id, spans), for `entry_voice`.
        self._spans = None
        self.exit_audio: PrivateTurnAudio | None = None

    def clear_exit_audio(self, turn=None) -> None:
        if self.exit_audio is not None:
            self.exit_audio.clear(turn)

    def select_exit_audio(self, turn, match):
        return self.exit_audio is not None and self.exit_audio.select(turn, match)

    def exit_voice(self, turn, match) -> str | None:
        """Fixed outcome for this turn's isolated exit check; None for legacy callers.

        Uses entry_threshold and entry_min_seconds, never a label or accumulated voice.
        The caller also clears on binding passes and prechecks that refuse before here.
        """
        if self.exit_audio is None:
            return None
        try:
            if match is not None and not self.select_exit_audio(turn, match):
                return "voice_unavailable"
            parts = self.exit_audio.selected_parts(turn)
            source = self.source
            check = getattr(source, "exit_score", None)
            if not callable(check) or not parts or turn.overlap:
                return "voice_unavailable"
            for index, pcm in enumerate(parts):
                if index and turn.exit_available is not None and not turn.exit_available():
                    return "voice_unavailable"
                result = check(pcm, self.priority.owners)
                score = result.labelled
                if (
                    result.outcome != "scored"
                    or type(score) is not float
                    or not math.isfinite(score)
                ):
                    return "voice_unavailable"
                source._report(f"speaker_id exit_check score={score:.3f}")
                passed = score >= source.settings.entry_threshold
                if not passed:
                    return "voice_below_threshold"
            return "pass"
        except Exception:  # noqa: BLE001 - private failures never reach logs
            return "voice_unavailable"
        finally:
            self.clear_exit_audio(turn)

    def role_for(self, turn) -> str:
        self._resolved = None
        role, binding = self._lookup(turn)
        if binding is not None:
            self._resolved = (turn.utterance_id, turn.speaker_id, binding)
        return role

    def role_of(self, turn) -> str:
        """The role `role_for` would give `turn` now, without recording the binding.

        For a look-ahead from another thread, such as the turn merger's owner check
        (#230): it leaves the binding `name_for` reads untouched. Never blocks or raises.
        """
        return self._lookup(turn)[0]

    @staticmethod
    def _presence_snapshot(source, label) -> PresenceBinding | None:
        """Only complete, versioned evidence can support a presence comparison."""
        try:
            value = source.presence_snapshot(label)
            if (
                isinstance(value, PresenceBinding)
                and type(value.epoch) is int
                and value.epoch >= 0
                and type(value.revision) is int
                and value.revision >= 0
                and type(value.self_bound) is bool
                and type(value.self_generation) is object
                and (
                    value.identity is None
                    and value.state in {"unbound", "unknown", "insufficient"}
                    or isinstance(value.identity, str)
                    and value.identity
                    and value.state in {"bound", "tentative", "unknown", "insufficient"}
                )
            ):
                return value
        except Exception:  # noqa: BLE001 - unavailable evidence preserves the presence bar
            pass
        return None

    def presence_entry(self, turn) -> PresenceBinding | None:
        entry = self._presence_snapshot(self.source, turn.speaker_id)
        if entry is None:
            return None
        # The worker can rebind between role resolution and insertion into history.
        binding = None if entry.state == "unbound" else (entry.state, entry.identity)
        expected = None if binding is None else (turn.utterance_id, turn.speaker_id, binding)
        return entry if self._resolved == expected else None

    def verify_owner_split(self, first, second, spans) -> bool:
        """A label switch needs a stable enrolled owner and independent voice evidence."""
        source = self.source
        if any(self.priority.configured_role(label) for label in (first, second)):
            return False  # Explicit session labels are not enrollment evidence.
        anchor = self._presence_snapshot(source, first)
        tail = self._presence_snapshot(source, second)
        if (
            anchor is None
            or anchor.state != "bound"
            or self.priority.configured_role(anchor.identity) != "owner"
            or anchor.self_bound
            or tail is None
            or tail.self_bound
            or tail.epoch != anchor.epoch
            or (tail.state in {"bound", "tentative"} and tail.identity != anchor.identity)
        ):
            return False
        return (
            source.matches_owner_pieces(anchor.identity, spans) is True
            and self.source is source
            and self._presence_snapshot(source, first) == anchor
            and self._presence_snapshot(source, second) == tail
        )

    def take_presence_score(self, label, utterance_id) -> PresenceScore:
        """Read only the scored turn's evidence, independent of the label's running mean."""
        return self.source.take_presence_score(label, utterance_id, self.priority.owners)

    def matches_owner_turn(self, turn) -> bool:
        owner = self.resolved_owner_identity(turn)
        return owner is not None and self.source.matches_owner_turn(
            turn.speaker_id, turn.utterance_id, owner
        )

    def same_identity_count(self, entries, *, current, engaged) -> int:
        """Count entries tied to both the bound turn and its engaged comparison partner."""
        if current is None or engaged is None:
            return 0
        keys = {label for label, entry in entries if entry is not None} | {current, engaged}
        source = self.source
        before = {key: self._presence_snapshot(source, key) for key in keys}
        anchor = before[current]
        partner = before[engaged]
        if (
            anchor is None
            or anchor.self_bound
            or anchor.state != "bound"
            or self.priority.configured_role(anchor.identity) not in {"owner", "trusted"}
            or partner is None
            or partner.self_bound
            or partner.state not in {"bound", "tentative"}
            or partner.identity != anchor.identity
        ):
            return 0
        count = sum(
            entry is not None
            and before[label] is not None
            and before[label].matches_entry(entry, partner.identity)
            for label, entry in entries
        )
        # Require a common read across the labels even if a binding changed away and back.
        if (
            count
            and all(self._presence_snapshot(source, key) == value for key, value in before.items())
            and self.source is source
        ):
            return count
        return 0

    def first_bind_role(self, turn) -> str | None:
        """The enrolled role from this turn's score, solely for a public decision."""
        lookup = getattr(self.source, "first_bind_identity", None)
        if (
            not callable(lookup)
            or turn.speaker_id is None
            or turn.overlap
            or turn.speaker_provenance != "diarization-timeline"
            or self.priority.configured_role(turn.speaker_id) is not None
        ):
            return None
        try:
            return self.priority.configured_role(lookup(turn.speaker_id, turn.utterance_id))
        except Exception:  # noqa: BLE001 - missing evidence leaves the acceptance role in effect
            return None

    def resolved_by_voiceprint(self, utterance_id: str) -> bool:
        """Whether the latest `role_for`, for this utterance, came from a live
        identification binding rather than a label configured in `speakers`."""
        resolved = self._resolved
        return resolved is not None and resolved[0] == utterance_id

    def resolved_binding_evidence(self, turn) -> tuple[str, bool] | None:
        """State and owner match from one role snapshot, without exposing the identity."""
        resolved = self._resolved
        if resolved is not None and resolved[:2] == (turn.utterance_id, turn.speaker_id):
            state, identity = resolved[2]
            return state, state == "bound" and self.priority.configured_role(identity) == "owner"
        return None

    def resolved_owner_identity(self, turn) -> str | None:
        """The enrolled owner from this turn's last role resolution, without a second lookup."""
        resolved = self._resolved
        if resolved is None or resolved[:2] != (turn.utterance_id, turn.speaker_id):
            return None
        state, identity = resolved[2]
        if state == "bound" and self.priority.configured_role(identity) == "owner":
            return identity
        return None

    def note_spans(self, utterance_id: str, spans) -> None:
        """The label's own timeline pieces of the turn about to be published (#148), for its
        entry voice check; only the latest is kept, as `role_for` keeps its binding."""
        self._spans = (utterance_id, spans)

    def entry_voice(self, turn) -> bool:
        """Whether `turn` is the owner's voice for privacy entry (hailing-station #735,
        rightyo#250): its label's own pieces hold at least `entry_min_seconds` of speech
        scoring at least `entry_threshold` against an owner's voiceprint, and the rest of
        its span (the inferred words), gap by gap, each that holds any speech holding no
        more than `entry_gap_max_seconds` of it and scoring at least
        `entry_remainder_threshold` on its own however short, so a guest's words joined
        under the owner's label are judged as themselves and never pass unjudged. Reports
        one line of numbers per check, pass or refuse; blocks at most
        `ENTRY_CHECK_TIMEOUT_S`; never raises (a failure refuses)."""
        source = self.source
        check = getattr(source, "entry_score", None)
        if not callable(check):
            return False
        try:
            noted = self._spans
            spans = noted[1] if noted is not None and noted[0] == turn.utterance_id else None
            if spans is None:
                return False
            result = check(turn.start_ms, turn.end_ms, spans, self.priority.owners)
            settings = source.settings
            # Codex P1 on #250 (c9b3907): one gap is one embedding and cannot be split
            # without word boundaries, so a voiced gap longer than about a word, which could
            # hold his word and a guest's together, refuses.
            passed = (
                result.outcome == "scored"
                and result.longest_gap_ms <= settings.entry_gap_max_seconds * 1000
                and type(result.labelled) is float
                and result.labelled >= settings.entry_threshold
                and (
                    result.remainder >= settings.entry_remainder_threshold
                    if result.remainder is not None
                    else result.remainder_ms == 0
                )
            )
            report = getattr(source, "_report", None)
            if callable(report):
                report(
                    f"speaker_id entry_check outcome={'pass' if passed else 'refuse'}"
                    f" reason={result.outcome} score={_number(result.labelled, '.3f')}"
                    f" threshold={_number(settings.entry_threshold, '.2f')}"
                    f" remainder_ms={result.remainder_ms}"
                    f" remainder_gap_ms={result.longest_gap_ms}"
                    f" remainder_score={_number(result.remainder, '.3f')}"
                    f" remainder_threshold={_number(settings.entry_remainder_threshold, '.2f')}"
                    f" gap_max_ms={round(settings.entry_gap_max_seconds * 1000)}"
                )
            return passed
        except Exception:  # noqa: BLE001 - a failed check refuses entry, never the turn
            return False

    def enrolled_owner(self, turn) -> bool:
        """Whether `turn` is the owner's by live voiceprint identification now (hailing-station
        #735 S-1): its label is bound to an enrolled owner identity. A label configured as the
        owner by session label is not, so a TV diarized into that slot never qualifies.
        Looked up without side effects; never blocks or raises."""
        try:
            role, binding = self._lookup(turn)
        except Exception:  # noqa: BLE001 - identification never fails the session
            return False
        return role == "owner" and binding is not None and binding[0] == "bound"

    def enrolled_owner_refusal_reason(self, turn) -> str:
        """Explain a refused owner check with a fixed token, without changing its result.

        Read-only diagnostics for privacy exit counts (hailing-station #946 step 0).
        No label, overlapping speech or no diarizer provenance means unlabelled; a label
        without a bound identity means unbound. This method grants no authority.
        """
        try:
            if (
                turn.speaker_id is None
                or turn.overlap
                or turn.speaker_provenance != "diarization-timeline"
            ):
                return "unlabelled"
            _role, binding = self._lookup(turn)
            if binding is None or binding[0] != "bound" or binding[1] is None:
                return "unbound"
            return "not_owner"
        except Exception:  # noqa: BLE001 - diagnostics never fail the session
            return "error"

    def _lookup(self, turn) -> tuple[str, tuple | None]:
        """A turn's role and the binding it came from (None when no binding was used)."""
        label = turn.speaker_id
        if label is None:
            return "unknown", None
        source = self.source
        configured = self.priority.configured_role(label)
        epoch = getattr(source, "epoch", 0)
        if configured is not None and not (type(epoch) is int and epoch > 0):
            return configured, None
        if source is None or turn.overlap or turn.speaker_provenance != "diarization-timeline":
            return "unknown", None
        try:
            binding = source.binding(label)
        except Exception:  # noqa: BLE001 - identification never fails the session
            binding = None
        if binding is None:
            return "unknown", None
        state, identity = binding
        if state == "bound" and identity is not None:
            return self.priority.configured_role(identity) or "participant", binding
        return ("participant" if state == "unknown" else "unknown"), binding

    def owner_voice(self, threshold_s: float) -> str | None:
        """This session's owner-voice status (rightyo#164), or None; never blocks or raises.

        `recognized` once a label has bound to an owner identifier; `unrecognized` while
        none has, once an owner's voiceprint is compared and at least `threshold_s` seconds
        of speech have been scored; otherwise None (no owner enrolled for this model, too
        little speech, or identification not started).
        """
        try:
            evidence = getattr(self.source, "owner_evidence", None)
            if not callable(evidence):
                return None
            enrolled, bound, seconds = evidence(self.priority.owners)
            if not enrolled:
                return None
            if bound:
                return "recognized"
            return "unrecognized" if seconds >= threshold_s else None
        except Exception:  # noqa: BLE001 - identification never fails the session
            return None

    def name_for(self, turn, role: str | None) -> str | None:
        """The bound guest's enrolled display name for a turn emitted with `role`, or None.

        Only with `emit_names`, for an unoverlapped `diarization-timeline` turn whose label
        is not configured by session label and is `bound` to an enrolled identifier whose
        role is exactly `role` and is not `owner`. It uses the binding the immediately
        preceding `role_for` call resolved for this same turn (one snapshot), so a label
        rebound in between never names another voice; without that call, no name. Never
        blocks or raises.
        """
        try:
            label = turn.speaker_id
            source = self.source
            resolved = self._resolved
            if (
                not self.emit_names
                or resolved is None
                or resolved[:2] != (turn.utterance_id, label)
                or role in (None, "owner")
                or label is None
                or source is None
                or turn.overlap
                or turn.speaker_provenance != "diarization-timeline"
                or self.priority.configured_role(label) is not None
            ):
                return None
            state, identity = resolved[2]
            if state != "bound" or identity is None:
                return None
            bound_role = self.priority.configured_role(identity) or "participant"
            if bound_role == "owner" or bound_role != role:
                return None
            name = getattr(source, "display_name", None)
            return name(identity) if callable(name) else None
        except Exception:  # noqa: BLE001 - identification never fails the session
            return None
