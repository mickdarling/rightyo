"""Opt-in causal mono 16 kHz PCM16 processing with bounded utterance audio.

Nemotron's C ABI is pinned to NeMo-Speech.cpp 0f706e43. A private subprocess
owns one model/stream for the entire session, preserving speaker channel IDs.
Whisper CLI token offsets are from whisper.cpp v1.9.4. No models, microphone,
hosted processing, recording archive, or subprocess logs are provisioned here.
Energy endpointing and token timestamps are experimental, not calibrated VAD
or forced alignment. Ambiguous speaker coverage remains unknown.
"""

from __future__ import annotations

import array
import base64
import contextlib
import ctypes
import errno
import inspect
import io
import json
import math
import os
import re
import secrets
import selectors
import stat
import subprocess
import sys
import threading
import time
import unicodedata
import wave
import weakref
from collections import deque
from dataclasses import dataclass, field, replace
from itertools import groupby
from pathlib import Path
from typing import Any, Callable, Iterator, NamedTuple

from .addressedness import reply_wait
from .asr_trace import MAX_ERRORS, AsrTrace, CaptureCoverage, Source
from .contracts import (
    MAX_TEXT_CHARS,
    PROVENANCE,
    Turn,
    WordAttribution,
    identifier,
    utterance_scoped_speaker,
)
from .providers import Diarizer, Transcriber
from .silero_vad import SpeechVad
from .turn_merge import TurnMerger, complete_hold, merge_gap, owner_pause, tail_join
from .whisper_worker import WhisperWorker, WorkerUnavailable

SAMPLE_RATE = 16000
FRAME_BYTES = 640  # 20 ms of mono signed little-endian PCM16
BYTES_PER_MS = 32  # mono PCM16 at 16 kHz
MAX_CHUNK_BYTES = 32000  # one second of audio per push
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
# Preserve the pinned CLI's existing allowance for its one second of end padding.
# Clamp only the end, never extend the received audio or accept an onset beyond it.
ASR_END_PADDING_MS = 1000
# Two 10 ms whisper timestamp ticks (one PCM frame): tolerate rounding jitter only.
ASR_TIMING_JITTER_MS = 20
# Move the decoder edge by 50 whole 10 ms ticks. Only the retry WAV changes:
# pre-roll, held PCM, diarization and the timestamp validator keep the original clock.
ASR_RETRY_SILENCE_MS = 500
ASR_SPLIT_MIN_MS = 6000  # half the default 12 s cap
# No shorter than the smallest permitted 30% half of a six-second split.
ASR_SHORT_MIN_MS = 1800
ASR_SHORT_SILENCE_MS = 2 * ASR_RETRY_SILENCE_MS
PRIVATE_ONSET_QUIET_MS = 200
PRIVATE_EXIT_TAIL_MS = 1728  # Fixed at 54 native blocks by the #350 round-19 ruling.
# Recovery alone is asynchronous and bounded. The first decode retains its configured
# timeout, including the base's pre-existing synchronous input-path blocking.
ASR_REDECODE_SECONDS = 5.0
ASR_CLEANUP_SECONDS = 6.0  # terminate 2 s + kill/reap 2 s + feeder join 2 s
ASR_RECOVERY_WINDOWS = 4  # includes the active/cancelling worker's window
# Four serial jobs can take 4 * (5 + 6) = 44 s. The fastest endpoint is a 20 ms
# voice frame plus 20 ms silence, so 44,000 / 40 = 1,100 completed windows.
ASR_HELD_WINDOWS = 1100
# Independent payload guard: PCM plus conservative charges for text/timeline entries.
ASR_HELD_BYTES = 16 * 1024 * 1024
ASR_PRIVACY_SPANS = 64  # bounded boundary history for late result admission
MAX_SPEAKER = 702  # "Speaker A" .. "Speaker ZZ"; native streams use 1..8
# A diarizer renewal deferred past an open utterance or held turn is forced this long after the
# privacy end is reached (#242 round 21), so steady speech cannot keep the old one in use.
SPEAKER_RENEWAL_LIMIT_MS = 10_000
# The native stream returns only segments ending within this trailing window of pushed
# audio. An utterance spans at most `max_utterance_ms` (<= 15 s, pre-roll included), so
# every segment that can overlap one is inside it with a wide margin, and per-utterance
# transfer and attribution stay constant however long the session runs (#54). This is the
# default; `LiveConfig.timeline_window_ms` sets a session's window (#226).
TIMELINE_WINDOW_MS = 60000
# The window's bounds, in whole seconds (#226). The lower bound is twice the longest
# utterance: a shorter window could drop a segment that still overlaps the open utterance,
# leaving its words unlabelled or, with edge attribution, labelled as a neighbour. The upper
# bound keeps the worst-case native response under `MAX_RESPONSE_BYTES`, since the worker
# returns the whole window as one JSON line: each segment `{"start_ms":S,"end_ms":E,
# "speaker":N},` is 36 bytes plus its two timestamps, so even 16-digit timestamps (a stream
# of over 30,000 years) give 68 bytes, and 100 s allows 30,000 segments: 30,000 x 68 + 25 =
# 2,040,025 bytes, under 2,097,152. A 10-hour session's 8-digit timestamps give 52 bytes and
# 1,560,025 bytes (74%).
MIN_TIMELINE_WINDOW_MS = 30000
MAX_TIMELINE_WINDOW_MS = 100000
# Per-response bound for any backend, derived from the window: an enforced cap of 300
# segments per second (three for each native 10 ms frame; a 60 s window holds 6,000 frames,
# so 18,000 segments). It is RightyO's limit, not a native guarantee: a response over it
# fails closed with a sanitized error rather than being truncated.
TIMELINE_SEGMENTS_PER_SECOND = 300
# The bound for the default window, kept for callers that name it.
MAX_TIMELINE_SEGMENTS = TIMELINE_WINDOW_MS // 1000 * TIMELINE_SEGMENTS_PER_SECOND


class LiveAudioError(ValueError):
    """Sanitized failure: never embeds paths, PCM, transcripts, or native logs."""


class WhisperConfigError(LiveAudioError):
    """A local decoder setting error safe to surface without the prompt."""


def validate_whisper_options(
    max_context: int, prompt: str | None, persistent_worker: bool = False
) -> None:
    """Validate both the JSON backend spec and direct LiveConfig construction."""
    if type(persistent_worker) is not bool:
        raise WhisperConfigError("Whisper persistent_worker must be a boolean")
    if type(max_context) is not int or not 0 <= max_context <= 256:
        raise WhisperConfigError("Whisper max_context must be an integer from 0 to 256")
    if prompt is None:
        return
    if (
        not isinstance(prompt, str)
        or len(prompt) > 512
        or not prompt.isprintable()
        or not prompt.strip()
    ):
        raise WhisperConfigError(
            "Whisper prompt must be nonblank printable text up to 512 characters"
        )
    # whisper.cpp v1.9.4 reserves one context token for the previous-text marker.
    if max_context < 2:
        raise WhisperConfigError("Whisper prompt requires max_context of at least 2")


def timeline_window(value: Any) -> int:
    """`value` when it is a valid timeline window in milliseconds (#226), else an error.

    A whole number of seconds from `MIN_TIMELINE_WINDOW_MS` to `MAX_TIMELINE_WINDOW_MS`
    inclusive; nothing is clamped.
    """
    if (
        type(value) is not int
        or not MIN_TIMELINE_WINDOW_MS <= value <= MAX_TIMELINE_WINDOW_MS
        or value % 1000
    ):
        raise LiveAudioError("Invalid timeline window")
    return value


def timeline_segment_limit(window_ms: int) -> int:
    """The most segments one diarizer response may hold for a window (#226)."""
    return timeline_window(window_ms) // 1000 * TIMELINE_SEGMENTS_PER_SECOND


def _is_backend_instance(value: Any, method: str) -> bool:
    # A class exposes the method too, but as an unbound function: treat it as a factory.
    return hasattr(value, method) and not inspect.isclass(value)


def _check_backend(value: Any, method: str, label: str) -> None:
    """Accept None, an instance exposing `method`, or a factory (class or callable)."""
    if not (value is None or _is_backend_instance(value, method) or callable(value)):
        raise LiveAudioError(f"Invalid {label} backend")


@dataclass(frozen=True)
class LiveConfig:
    session_id: str
    # Local runtime assets; required only by the default local backends below.
    whisper_executable: str | Path | None = None
    whisper_model: str | Path | None = None
    diarization_library: str | Path | None = None
    diarization_model: str | Path | None = None
    provenance: str = "live-microphone"
    energy_threshold: float = 0.008
    hangover_ms: int = 1440
    pre_roll_ms: int = 240
    max_utterance_ms: int = 12000
    timeout_seconds: float = 30
    cancelled: Callable[[], bool] | None = None
    # Optional content-free stderr diagnostics (counts only): skipped segments and
    # suppressed utterances.
    report: Callable[[str], None] | None = None
    # Whether audio received between two stream times was heard in privacy mode
    # (hailing-station #735 S-1). Per-utterance diagnostics (end-of-turn scores and
    # timing, skipped or suppressed recognizer output) are withheld for it, so logs keep
    # nothing about private speech. None means never private; a failure counts as private.
    private: Callable[[int, int], bool] | None = None
    # Total audio accepted per session, in stream milliseconds. None means no ceiling:
    # memory stays bounded by the utterance window and downstream retention limits.
    session_budget_ms: int | None = None
    # A `Transcriber`/`Diarizer` instance, or a factory called with this config. None
    # selects the local whisper.cpp recognizer and Nemotron native stream.
    transcriber: Transcriber | Callable[[LiveConfig], Transcriber] | None = None
    diarizer: Diarizer | Callable[[LiveConfig], Diarizer] | None = None
    # Join a speaker's next finalized turn into the previous one when it starts within
    # this many stream milliseconds (#73). 0, the library default, emits every turn at
    # once as before; `listen` and the lab pass their configured gap.
    turn_merge_gap_ms: int = 0
    # Text predicate for a fragment that must stay a turn of its own and is never joined
    # or held, such as an owner stop phrase matched against a whole turn downstream.
    turn_break: Callable[[str], bool] | None = None
    # Text predicate for a turn that looks cut off mid-request (#199): when the end-of-turn
    # model calls it complete, it is held for the merge gap anyway. None trusts the model.
    turn_unfinished: Callable[[str], bool] | None = None
    # Hold a request-shaped turn at least this long after its last word to observe the
    # post-turn gap (#96); 0, the library default, observes nothing. Joining still uses
    # only `turn_merge_gap_ms`.
    reply_wait_ms: int = 0
    # Called with (utterance_id, post_turn_gap) just before `on_turn` for each turn whose
    # gap was observed, so a decision can use it without changing the `Turn` contract.
    on_post_turn_gap: Callable[[str, dict[str, Any]], None] | None = None
    # Called with the utterance id just before `on_turn` for each turn whose speaker label
    # was partly inferred (edge attribution or tail join), so roles can withhold owner
    # authority from it (#137) without changing the `Turn` contract.
    on_inferred: Callable[[str], None] | None = None
    # Internal #292 fact: leading diarized characters in published text, or None when
    # its first word is inferred/unknown. Called before on_turn; never a wire key.
    on_diarized_head: Callable[[str, int | None], None] | None = None
    # Called with (utterance_id, spans) just before `on_turn` for each `diarization-timeline`
    # turn, where `spans` are the `(start_ms, end_ms)` stream-time pieces of the turn's span
    # that the diarizer timeline gave the turn's own label and no other speaker (#148), so
    # live speaker identification embeds only that audio; empty when there are none. None,
    # the default, computes nothing. Internal plumbing: the `Turn` contract is unchanged.
    on_labelled_spans: Callable[[str, tuple[tuple[int, int], ...]], None] | None = None
    # Optional end-of-turn model (#117), such as `SmartTurn.score`: called with the open
    # utterance's PCM once `end_of_turn_silence_ms` of silence follows speech, returning
    # P(turn complete). At or above `end_of_turn_threshold` the utterance is finalized as
    # soon as a streaming diarizer's timeline covers its last voiced audio (at once for an
    # utterance-level diarizer), and its turn is not held for a continuation (its
    # post-turn gap is unobserved); below it, the hangover and merge hold apply as without
    # a model. It is asked again at each later pause. None, the default, never asks.
    end_of_turn: Callable[[bytes], float] | None = None
    # Edge attribution (opt-in, 0 = off). An inference, not an observation: a word the
    # streaming diarizer's timeline left unlabelled (the recognizer's word timestamps run
    # slightly past the segment, or the word has zero length) takes the utterance's only
    # labelled speaker when the word overlaps no one and either touches only that
    # speaker's segments or, touching none, lies within this many milliseconds of one.
    # For a single zero-length word at a public run's edge, the adjacent labelled unit
    # can also supply that distance. Nearby competing evidence blocks a conflicting
    # label. Private points and points before a renewal cutoff remain unlabelled.
    # Backchannels can still bridge separately. Grouping preserves standalone breaks.
    # A second speaker's first word in that slack would be mislabelled, so session-label
    # roles refuse it (see `PrototypeController.start`); live identification roles allow
    # it but withhold owner authority from such a turn (`on_inferred`, #137). Only for
    # `diarization-timeline`.
    edge_attribution_ms: int = 0
    # Coverage labelling (0 = off; #220). When no word of an utterance has a speaker under
    # the strict rule (each word covered throughout by exactly one speaker), as with a
    # one-word turn whose timestamps run past the timeline segment, a word that only one
    # speaker's segments starting inside the utterance touch takes that speaker when they
    # cover at least this fraction of it. A segment carried over from before the utterance
    # never counts, since a late speaker switch can stretch it over the next person's word.
    # Two speakers in a word still leave it unlabelled. Only for `diarization-timeline`;
    # utterances with any strictly labelled word are unchanged. The labels are not marked
    # inferred; edge attribution from them is, as usual.
    word_label_coverage: float = 0.0
    # Tail join (opt-in, 0 = off; #129). Also an inference: an unlabelled, non-overlapping
    # turn starting within this many milliseconds of a held labelled turn's end joins it
    # and takes its speaker (see `TurnMerger`). This can catch a trailing piece beyond the
    # reach of edge attribution. Refused with session-label roles, and reported through
    # `on_inferred`, like edge attribution.
    tail_join_ms: int = 0
    # One thought split into several turns (#216; see `TurnMerger`). Hold a turn the
    # end-of-turn model called complete this long after its last word for the same
    # labelled speaker's continuation (0, the default, emits it at once); keep a restart's
    # repeated words once when a continuation joins such a turn; and keep a held turn held
    # across another or an unattributed speaker's short backchannel. All off by default.
    turn_complete_hold_ms: int = 0
    turn_collapse_restarts: bool = False
    turn_bridge_backchannels: bool = False
    # A lone wake word split from the owner's sentence (#230; see `TurnMerger`). With both
    # set and merging on, an unattributed turn whose text is only a configured name is held
    # for at most the merge gap, and joined by the owner's labelled continuation, which
    # keeps its label; the joined turn is reported through `on_inferred`. `turn_wake_word`
    # takes a turn's text; `turn_owner` a fragment (`speaker`, `speaker_provenance`,
    # `overlap`) and says whether its label is the owner's now. None, the default, is off.
    turn_wake_word: Callable[[str], bool] | None = None
    turn_owner: Callable[[dict[str, Any]], bool] | None = None
    # The owner-only pause (hailing-station #735; see `TurnMerger`): with `turn_owner`
    # set, a turn whose label is the owner's is held at least this long, as the complete
    # hold and as the merge gap for the same speaker's continuation. 0, the default, is off.
    turn_owner_pause_ms: int = 0
    end_of_turn_threshold: float = 0.5
    end_of_turn_silence_ms: int = 200
    # The trailing window of the diarizer timeline returned for attribution (#226), and
    # with it the per-response segment bound (`timeline_segment_limit`). Memory only; set at
    # session start and never changed during it. The native worker receives it at launch.
    timeline_window_ms: int = TIMELINE_WINDOW_MS
    # Local privacy-exit plumbing only. Borrowed view of a finalized turn's exact PCM
    # from the existing ASR assembly; never a ring or speaker-evidence input. Private
    # turns bypass continuation holds so only the current sentence needs retaining.
    on_private_turn_audio: Callable[[Turn, memoryview], None] | None = None

    silero_vad: SpeechVad | None = None
    asr_trace: AsrTrace | None = None
    whisper_max_context: int = 0
    whisper_prompt: str | None = field(default=None, repr=False)
    whisper_persistent_worker: bool = False
    # A controller must publish the processor to Privacy/Stop before starting a child.
    defer_whisper_prewarm: bool = False
    # Live capture epochs still gate short-window recovery with tracing disabled.
    asr_coverage: CaptureCoverage | None = None
    # Check the two timeline labels and their exclusive public spans before the
    # merger would release a wake prefix on a mid-sentence label change (#391).
    verify_owner_split: (
        Callable[[str, str, tuple[tuple[int, int], tuple[int, int]]], bool] | None
    ) = None
    # Snapshot the live enrollment role before adjacent public fragments are joined.
    # The publisher still resolves the actual role from the current binding.
    turn_role: Callable[[str], str] | None = None

    def __post_init__(self) -> None:
        identifier(self.session_id, "session_id")
        timeline_window(self.timeline_window_ms)
        validate_whisper_options(
            self.whisper_max_context, self.whisper_prompt, self.whisper_persistent_worker
        )
        if self.whisper_persistent_worker and self.transcriber is not None:
            raise WhisperConfigError("A persistent worker requires the local Whisper transcriber")
        try:
            merge_gap(self.turn_merge_gap_ms)
        except ValueError:
            raise LiveAudioError("Invalid turn merge gap") from None
        try:
            reply_wait(self.reply_wait_ms)
        except ValueError:
            raise LiveAudioError("Invalid reply wait") from None
        try:
            tail_join(self.tail_join_ms)
        except ValueError:
            raise LiveAudioError("Invalid tail join window") from None
        try:
            complete_hold(self.turn_complete_hold_ms)
        except ValueError:
            raise LiveAudioError("Invalid complete hold") from None
        try:
            owner_pause(self.turn_owner_pause_ms)
        except ValueError:
            raise LiveAudioError("Invalid owner pause") from None
        if type(self.turn_collapse_restarts) is not bool or (
            type(self.turn_bridge_backchannels) is not bool
        ):
            raise LiveAudioError("Invalid turn merge option")
        if self.on_post_turn_gap is not None and not callable(self.on_post_turn_gap):
            raise LiveAudioError("Invalid post-turn gap observer")
        if self.on_inferred is not None and not callable(self.on_inferred):
            raise LiveAudioError("Invalid inferred-label observer")
        if self.on_diarized_head is not None and not callable(self.on_diarized_head):
            raise LiveAudioError("Invalid diarized-head observer")
        if self.on_labelled_spans is not None and not callable(self.on_labelled_spans):
            raise LiveAudioError("Invalid labelled-span observer")
        if self.turn_break is not None and not callable(self.turn_break):
            raise LiveAudioError("Invalid turn break predicate")
        if self.turn_unfinished is not None and not callable(self.turn_unfinished):
            raise LiveAudioError("Invalid unfinished-turn predicate")
        if self.turn_wake_word is not None and not callable(self.turn_wake_word):
            raise LiveAudioError("Invalid wake word predicate")
        if self.turn_owner is not None and not callable(self.turn_owner):
            raise LiveAudioError("Invalid owner predicate")
        if self.verify_owner_split is not None and not callable(self.verify_owner_split):
            raise LiveAudioError("Invalid owner split predicate")
        if self.turn_role is not None and not callable(self.turn_role):
            raise LiveAudioError("Invalid turn role lookup")
        if (
            type(self.word_label_coverage) not in (int, float)
            or not math.isfinite(self.word_label_coverage)
            or not 0 <= self.word_label_coverage <= 1
        ):
            raise LiveAudioError("Invalid word label coverage")
        if self.silero_vad is not None and (
            type(self.silero_vad.chunk_ms) is not int or not 1 <= self.silero_vad.chunk_ms <= 32
        ):
            raise LiveAudioError("Invalid VAD block size")
        if self.end_of_turn is not None and not callable(self.end_of_turn):
            raise LiveAudioError("Invalid end-of-turn model")
        if (
            type(self.end_of_turn_threshold) not in (int, float)
            or not math.isfinite(self.end_of_turn_threshold)
            or not 0 < self.end_of_turn_threshold <= 1
        ):
            raise LiveAudioError("Invalid end-of-turn threshold")
        _check_backend(self.transcriber, "transcribe", "transcriber")
        _check_backend(self.diarizer, "push", "diarizer")
        if self.session_budget_ms is not None and (
            type(self.session_budget_ms) is not int or self.session_budget_ms < 1
        ):
            raise LiveAudioError("Invalid session budget")
        if self.cancelled is not None and not callable(self.cancelled):
            raise LiveAudioError("Invalid cancellation guard")
        if self.report is not None and not callable(self.report):
            raise LiveAudioError("Invalid diagnostic reporter")
        if self.provenance not in PROVENANCE:
            raise LiveAudioError("Invalid audio provenance")
        if (
            type(self.energy_threshold) not in (int, float)
            or not math.isfinite(self.energy_threshold)
            or not 0 < self.energy_threshold < 1
        ):
            raise LiveAudioError("Invalid energy threshold")
        for value, minimum, maximum in (
            (self.hangover_ms, 1440, 3000),
            (self.pre_roll_ms, 20, 1000),
            (self.max_utterance_ms, 4000, 15000),
            (self.end_of_turn_silence_ms, 20, 1000),
            (self.edge_attribution_ms, 0, 2000),
        ):
            if type(value) is not int or not minimum <= value <= maximum or value % 20:
                raise LiveAudioError("Invalid utterance window")
        if (
            type(self.timeout_seconds) not in (int, float)
            or not math.isfinite(self.timeout_seconds)
            or not 0 < self.timeout_seconds <= 120
        ):
            raise LiveAudioError("Invalid local processing timeout")
        assets = (
            self.whisper_executable,
            self.whisper_model,
            self.diarization_library,
            self.diarization_model,
        )
        required = assets[:2] if self.transcriber is None else ()
        required += assets[2:] if self.diarizer is None else ()
        if any(value is None for value in required) or any(
            value is not None and not Path(value).is_file() for value in assets
        ):
            raise LiveAudioError("Explicit existing runtimes and models are required")


def _pcm_samples(pcm: bytes | bytearray | memoryview) -> array.array:
    values = array.array("h")
    values.frombytes(pcm)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def _frame_rms(frame: bytes | bytearray | memoryview) -> float:
    values = _pcm_samples(frame)
    return math.sqrt(sum(value * value for value in values) / len(values)) / 32768


def _quiet_split_ms(pcm: memoryview) -> int:
    """Cut at the quietest 20 ms frame in the middle 40%, preferring a balanced tie."""
    frames = len(pcm) // FRAME_BYTES
    edge = math.ceil(frames * 0.3)

    def rank(index: int) -> tuple[float, int]:
        start = index * FRAME_BYTES
        return _frame_rms(pcm[start : start + FRAME_BYTES]), abs(2 * index - frames)

    cut = min(range(edge, frames - edge + 1), key=rank)
    return cut * FRAME_BYTES // BYTES_PER_MS


class _ModelConfig(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_size_t),
        ("model_path", ctypes.c_char_p),
        ("gpu", ctypes.c_int32),
        ("preset", ctypes.c_char_p),
        ("chunk_frames", ctypes.c_int32),
        ("right_context_frames", ctypes.c_int32),
        ("left_context_frames", ctypes.c_int32),
        ("fifo_frames", ctypes.c_int32),
        ("spkcache_frames", ctypes.c_int32),
        ("update_period_frames", ctypes.c_int32),
    ]


class _Segment(ctypes.Structure):
    _fields_ = [
        ("start_time", ctypes.c_double),
        ("end_time", ctypes.c_double),
        ("speaker", ctypes.c_int32),
    ]


class _NativeStream:
    """Used in the isolated child only; never call it concurrently."""

    # The stream's window and its segment bound (#226): set per instance from the window
    # the worker was launched with; these class values are the defaults.
    window_ms = TIMELINE_WINDOW_MS
    max_segments = MAX_TIMELINE_SEGMENTS

    def __init__(self, library: str, model_path: str, window_ms: int = TIMELINE_WINDOW_MS):
        # Validated before anything is loaded: the worker never trusts its argument.
        self.window_ms = timeline_window(window_ms)
        self.max_segments = timeline_segment_limit(self.window_ms)
        self.lib = ctypes.CDLL(library)
        self.model = ctypes.c_void_p()
        self.stream = ctypes.c_void_p()
        self.pushed_bytes = 0
        signatures = {
            "create": (
                [ctypes.POINTER(_ModelConfig), ctypes.POINTER(ctypes.c_void_p)],
                ctypes.c_int32,
            ),
            "destroy": ([ctypes.c_void_p], None),
            "stream_open": ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int32),
            "stream_close": ([ctypes.c_void_p], None),
            "stream_push_f32": (
                [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_int32],
                ctypes.c_int32,
            ),
            "stream_finish": ([ctypes.c_void_p], ctypes.c_int32),
            "segments": (
                [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.POINTER(_Segment),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_size_t),
                ],
                ctypes.c_int32,
            ),
            "frame_count": ([ctypes.c_void_p], ctypes.c_int64),
            "seconds_per_frame": ([ctypes.c_void_p], ctypes.c_double),
            "num_speakers": ([ctypes.c_void_p], ctypes.c_int32),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.lib, "nemo_speech_diar_" + name)
            function.argtypes, function.restype = arguments, result
        config = _ModelConfig(
            ctypes.sizeof(_ModelConfig),
            os.fsencode(model_path),
            0,
            b"v3-streaming",
            0,
            0,
            -1,
            0,
            0,
            0,
        )
        try:
            self.check(
                self.lib.nemo_speech_diar_create(ctypes.byref(config), ctypes.byref(self.model))
            )
            self.check(self.lib.nemo_speech_diar_stream_open(self.model, ctypes.byref(self.stream)))
            if self.lib.nemo_speech_diar_num_speakers(self.model) != 8:
                raise LiveAudioError("Unexpected local diarizer capacity")
            cadence = self.lib.nemo_speech_diar_seconds_per_frame(self.model)
            if not math.isfinite(cadence) or not 0.009 <= cadence <= 0.011:
                raise LiveAudioError("Unexpected local diarizer cadence")
        except BaseException:
            self.close()
            raise

    @staticmethod
    def check(status: int) -> None:
        if status != 0:
            raise LiveAudioError("Local diarizer failed")

    def push(self, pcm: bytes) -> None:
        values = _pcm_samples(pcm)
        floats = (ctypes.c_float * len(values))(*(value / 32768 for value in values))
        self.check(
            self.lib.nemo_speech_diar_stream_push_f32(self.stream, floats, len(values), SAMPLE_RATE)
        )
        self.pushed_bytes += len(pcm)

    def finish(self) -> None:
        self.check(self.lib.nemo_speech_diar_stream_finish(self.stream))

    def segments(self) -> list[dict[str, Any]]:
        count = ctypes.c_size_t()
        fn = self.lib.nemo_speech_diar_segments
        self.check(fn(self.stream, None, None, 0, ctypes.byref(count)))
        output = (_Segment * count.value)()
        self.check(fn(self.stream, None, output, count.value, ctypes.byref(count)))
        # Segment times must lie within audio actually pushed (plus one second of
        # native lookahead/rounding); the bound follows the stream, not a fixed ceiling.
        horizon = self.pushed_bytes / (BYTES_PER_MS * 1000) + 1
        cutoff_ms = self.pushed_bytes // BYTES_PER_MS - self.window_ms
        result, latest = [], None
        for segment in output[: count.value]:
            start, end = segment.start_time, segment.end_time
            if (
                not math.isfinite(start)
                or not math.isfinite(end)
                or not 0 <= start < end <= horizon
                or not 1 <= segment.speaker <= 8
            ):
                raise LiveAudioError("Invalid local diarizer result")
            item = {
                "start_ms": round(start * 1000),
                "end_ms": round(end * 1000),
                "speaker": segment.speaker,
            }
            if item["end_ms"] > cutoff_ms:
                result.append(item)
            elif latest is None or item["end_ms"] > latest["end_ms"]:
                latest = item
        # Older segments cannot overlap any pending utterance and are not returned. When
        # none is recent, the latest one is kept so that a non-empty session timeline
        # stays non-empty (it decides `speaker_provenance`); it overlaps no utterance.
        if not result and latest is not None:
            result.append(latest)
        if len(result) > self.max_segments:
            raise LiveAudioError("Invalid local diarizer result")
        return result

    def close(self) -> None:
        if self.stream:
            self.lib.nemo_speech_diar_stream_close(self.stream)
            self.stream = ctypes.c_void_p()
        if self.model:
            self.lib.nemo_speech_diar_destroy(self.model)
            self.model = ctypes.c_void_p()


def _response_line(response: dict[str, Any]) -> str:
    """One worker response exactly as it crosses the pipe: compact JSON and a newline."""
    return json.dumps(response, separators=(",", ":")) + "\n"


def _worker_window(text: Any) -> int | None:
    """The `--native-worker` window argument as milliseconds, or None when invalid (#226).

    Only the canonical decimal form of a valid window (`timeline_window`) is accepted: no
    sign, spaces, leading zeros or fraction, and nothing outside the bounds.
    """
    if not isinstance(text, str) or not (text.isascii() and text.isdigit()) or len(text) > 7:
        return None
    value = int(text)
    if str(value) != text:
        return None
    try:
        return timeline_window(value)
    except LiveAudioError:
        return None


def _native_worker(library: str, model: str, window_ms: int = TIMELINE_WINDOW_MS) -> int:
    # Preserve a protocol-only descriptor before redirecting every native log.
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    with open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    native = None
    try:
        native = _NativeStream(library, model, window_ms)
        protocol.write('{"ok":true}\n')
        while True:
            line = sys.stdin.buffer.readline(64000)
            if not line or not line.endswith(b"\n"):
                break
            request = json.loads(line)
            command = request.get("command")
            if command == "push":
                pcm = base64.b64decode(request["pcm"], validate=True)
                if len(pcm) > MAX_CHUNK_BYTES or len(pcm) % 2:
                    raise LiveAudioError("Invalid audio frame")
                native.push(pcm)
                response = {"ok": True}
            elif command == "segments":
                response = {"ok": True, "segments": native.segments()}
            elif command == "finish":
                native.finish()
                response = {"ok": True, "segments": native.segments()}
            elif command == "close":
                break
            else:
                raise LiveAudioError("Invalid native command")
            protocol.write(_response_line(response))
        return 0
    except Exception:
        protocol.write('{"ok":false}\n')
        return 1
    finally:
        if native is not None:
            native.close()
        protocol.close()


class NemotronCppDiarizer:
    """The default `Diarizer`: one persistent native stream in a private subprocess.

    Speaker channels are arrival-ordered and stable for the whole session. Each
    `segments`/`finish` call returns only the trailing `LiveConfig.timeline_window_ms`
    of the timeline (`TIMELINE_WINDOW_MS` by default), so there is no session-length
    segment limit. The worker receives the window as its last argument and validates it
    again.
    """

    diarizer_id = "nemotron.cpp v3-streaming"

    def __init__(self, config: LiveConfig):
        if config.diarization_library is None or config.diarization_model is None:
            raise LiveAudioError("Explicit existing runtimes and models are required")
        self.timeout = config.timeout_seconds
        self.cancelled = config.cancelled if config.cancelled is not None else (lambda: False)
        self.window_ms = timeline_window(config.timeline_window_ms)
        self._check_cancelled()
        source = str(Path(__file__).resolve().parent.parent)
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "rightyo.live_audio",
                "--native-worker",
                str(Path(config.diarization_library).resolve()),
                str(Path(config.diarization_model).resolve()),
                str(self.window_ms),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            env={"PATH": os.defpath, "PYTHONPATH": source},
        )
        self.buffer = bytearray()
        try:
            self._receive()
        except BaseException:
            self.close()
            raise

    def _check_cancelled(self) -> None:
        if self.cancelled():
            raise LiveAudioError("Audio session was stopped")

    def _receive(self) -> dict[str, Any]:
        deadline = time.monotonic() + self.timeout
        assert self.process.stdout is not None
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            while b"\n" not in self.buffer:
                self._check_cancelled()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise LiveAudioError("Local diarizer timed out")
                if not selector.select(min(0.05, remaining)):
                    continue
                self._check_cancelled()
                chunk = os.read(self.process.stdout.fileno(), 65536)
                if not chunk:
                    raise LiveAudioError("Local diarizer stopped unexpectedly")
                self.buffer.extend(chunk)
                if len(self.buffer) > MAX_RESPONSE_BYTES:
                    raise LiveAudioError("Local diarizer exceeded output limit")
        self._check_cancelled()
        line, _, rest = self.buffer.partition(b"\n")
        self.buffer = bytearray(rest)
        try:
            result = json.loads(line)
            if not isinstance(result, dict):
                raise ValueError
            if result.get("ok") is not True:
                raise ValueError
        except (ValueError, RecursionError):
            raise LiveAudioError("Local diarizer failed") from None
        return result

    def request(self, command: str, **fields: Any) -> dict[str, Any]:
        try:
            self._check_cancelled()
            assert self.process.stdin is not None
            self.process.stdin.write((json.dumps({"command": command, **fields}) + "\n").encode())
            return self._receive()
        except LiveAudioError:
            self.close()
            raise
        except (BrokenPipeError, OSError, ValueError):
            self.close()
            raise LiveAudioError("Local diarizer stopped unexpectedly") from None

    def push(self, pcm: bytes) -> None:
        self.request("push", pcm=base64.b64encode(pcm).decode("ascii"))

    def segments(self) -> list[dict[str, Any]]:
        return self.request("segments")["segments"]

    def finish(self) -> list[dict[str, Any]]:
        return self.request("finish")["segments"]

    def close(self) -> None:
        # No potentially blocking graceful RPC on cancellation; no transcript is finalized.
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
        for stream in (self.process.stdin, self.process.stdout):
            if stream is not None:
                stream.close()
        self.buffer.clear()


# Compatibility name; the default selection below resolves it at call time.
_Diarizer = NemotronCppDiarizer


def _attribute(
    start: int, end: int, timeline: list[dict[str, Any]], min_coverage: float = 0.0
) -> tuple[str | None, bool]:
    """The speaker of the word spanning `start`..`end`, and whether speakers overlap in it.

    By default the word must be covered throughout by exactly one speaker. With
    `min_coverage` above 0 (#220), uncovered slack at its edges is allowed: a word that
    only one speaker's segments touch is theirs when they cover at least that fraction of
    it. Two speakers in the word still leave it unlabelled.
    """
    relevant = [s for s in timeline if s["start_ms"] < end and s["end_ms"] > start]
    edges = sorted(
        {start, end}
        | {max(start, min(end, s[k])) for s in relevant for k in ("start_ms", "end_ms")}
    )
    speakers = set()
    ambiguous = overlap = False
    covered = 0
    for left, right in zip(edges, edges[1:]):
        active = {s["speaker"] for s in relevant if s["start_ms"] < right and s["end_ms"] > left}
        overlap |= len(active) > 1
        ambiguous |= len(active) != 1
        covered += right - left if len(active) == 1 else 0
        speakers.update(active)
    if ambiguous and min_coverage > 0 and not overlap and len(speakers) == 1 and end > start:
        ambiguous = covered < min_coverage * (end - start)
    if ambiguous or len(speakers) != 1:
        return None, overlap
    # Native channels are arrival-ordered and persist for the whole session.
    return "Speaker " + _speaker_label(next(iter(speakers))), overlap


def _attribution_groups(attributed: list[list[Any]]) -> Iterator[list[int]]:
    """Group consecutive units by speaker and overlap, as for publication."""

    def key(index: int) -> tuple[str | None, bool]:
        speaker, overlap = attributed[index][3:]
        return speaker, overlap

    for _, indices in groupby(range(len(attributed)), key=key):
        yield list(indices)


def _attribute_edges(
    attributed: list[list[Any]],
    timeline: list[dict[str, Any]],
    gap_ms: int,
    *,
    blockers: list[dict[str, Any]],
    outside_blockers: tuple[tuple[int, int], ...],
    no_infer: set[int],
    public: bool = True,
    breaks_turn: Callable[[str], bool] | None = None,
) -> tuple[set[int], dict[int, set[str]]]:
    """Give unlabelled edge words the utterance's only labelled speaker, in place.

    Returns indices of inferred labels (#137) and the speakers near the remaining
    points so the merger can compare them with the label it would give the point.

    Each entry is `[unit, start, end, speaker, overlap]`. Only when the utterance has
    exactly one labelled speaker; only for a word that overlaps no one and either touches
    segments of that speaker alone, or touches no segment and lies within `gap_ms` of one
    of that speaker's segments (timestamps running just past the segment's edge).
    A public run's single zero-length edge word can also borrow the only label from its
    adjacent, already labelled unit within `gap_ms`. For these edge words, also refuse
    inference when another speaker is within the slack or when grouping would hide a
    turn break. `blockers` includes evidence outside the run solely to refuse a label.
    """
    inferred: set[int] = set()
    point_speakers: dict[int, set[str]] = {}
    labels = {entry[3] for entry in attributed if entry[3] is not None}
    label = next(iter(labels)) if len(labels) == 1 else None
    own = [
        (segment["start_ms"], segment["end_ms"])
        for segment in timeline
        if "Speaker " + _speaker_label(segment["speaker"]) == label
    ]
    blocking = [
        (segment["start_ms"], segment["end_ms"], "Speaker " + _speaker_label(segment["speaker"]))
        for segment in blockers
    ]
    blocking.extend(
        (time, time, "Speaker " + _speaker_label(speaker)) for time, speaker in outside_blockers
    )
    # Only the strict or coverage pass can supply the adjacent word's label.
    original_labels = [entry[3] for entry in attributed]
    candidates = []
    for index, entry in enumerate(attributed):
        unit, start, end, speaker, overlap = entry
        if speaker is not None or overlap or index in no_infer:
            continue
        words = _word_count(unit["text"]) if start == end else 0
        if words:
            nearby = {
                other
                for left, right, other in blocking
                if left <= end + gap_ms and right >= start - gap_ms
            }
            if nearby:
                point_speakers[index] = nearby
                if nearby != {label}:
                    continue
        if label is None:
            continue
        edge = words > 0 and index in (0, len(attributed) - 1)
        near_word = False
        if edge and public and words == 1 and len(attributed) > 1:
            neighbor = 1 if index == 0 else index - 1
            _, left, right, _, _ = attributed[neighbor]
            near_word = (
                original_labels[neighbor] == label and max(start - right, left - end, 0) <= gap_ms
            )
        touching = {other for left, right, other in blocking if left <= end and right >= start}
        supported = any(seg_start <= end and seg_end >= start for seg_start, seg_end in own)
        near = any(max(start - seg_end, seg_start - end, 0) <= gap_ms for seg_start, seg_end in own)
        if near_word or (touching == {label} and supported) or (not touching and near):
            if edge and breaks_turn is not None:
                candidates.append(index)
            else:
                entry[3] = label
                inferred.add(index)

    def turn_break_groups() -> set[tuple[int, int]]:
        breaks = set()
        for indices in _attribution_groups(attributed):
            text = "".join(attributed[i][0]["text"] for i in indices).strip()
            if text and breaks_turn(text):
                breaks.add((indices[0], indices[-1]))
        return breaks

    # The legacy assignments (including spaces and punctuation) are already in place.
    # Preserve any standalone break the real grouping would lose with the edge labelled.
    if candidates:
        before = turn_break_groups()
        for index in candidates:
            attributed[index][3] = label
            after = turn_break_groups()
            if before - after:
                attributed[index][3] = None
            else:
                inferred.add(index)
                before = after
    return inferred, point_speakers


def _window_timeline(
    timeline: list[dict[str, Any]],
    start: int,
    end: int,
    slack: int,
) -> tuple[list[dict[str, Any]], tuple[tuple[int, int], ...]]:
    """Keep the ASR window's timeline and the nearest outside endpoints for vetoes."""
    segments = []
    before: dict[int, int] = {}
    after: dict[int, int] = {}
    for segment in timeline:
        left, right, speaker = segment["start_ms"], segment["end_ms"], segment["speaker"]
        if left <= end and right >= start:
            segments.append(dict(segment))
        elif start - slack <= right < start:
            before[speaker] = max(before.get(speaker, right), right)
        elif end < left <= end + slack:
            after[speaker] = min(after.get(speaker, left), left)
    # Distance from a word inside the window is monotone on each side. One nearby
    # speaker can agree or disagree with a label. Two distinct speakers always veto.
    nearest_before = sorted(((time, speaker) for speaker, time in before.items()), reverse=True)[:2]
    nearest_after = sorted((time, speaker) for speaker, time in after.items())[:2]
    return segments, tuple(nearest_before + nearest_after)


def _labelled_spans(
    label: str | None, start: int, end: int, timeline: list[dict[str, Any]]
) -> list[tuple[int, int]]:
    """The pieces of `[start, end)` the timeline gives `label` and no other speaker (#148).

    Clipped to the span, merged where they touch, in time order. Audio the timeline leaves
    unlabelled (such as an edge-attributed or tail-joined word) or gives to another speaker,
    including any overlap with this label, is never included.
    """
    if label is None or end <= start:
        return []
    own: list[tuple[int, int]] = []
    others: list[tuple[int, int]] = []
    for segment in timeline:
        left, right = max(start, segment["start_ms"]), min(end, segment["end_ms"])
        if right > left:
            mine = "Speaker " + _speaker_label(segment["speaker"]) == label
            (own if mine else others).append((left, right))
    if not own:
        return []
    edges = sorted({edge for piece in own + others for edge in piece})
    spans: list[tuple[int, int]] = []
    for left, right in zip(edges, edges[1:]):
        if not any(a <= left and right <= b for a, b in own):
            continue
        if any(a < right and b > left for a, b in others):
            continue
        if spans and spans[-1][1] == left:
            spans[-1] = (spans[-1][0], right)
        else:
            spans.append((left, right))
    return spans


def _speaker_label(number: int) -> str:
    """Spreadsheet-column letters: 1..26 -> A..Z (unchanged), 27 -> AA, 52 -> AZ, 53 -> BA."""
    letters = ""
    while number > 0:
        number, remainder = divmod(number - 1, 26)
        letters = chr(65 + remainder) + letters
    return letters


def _check_timeline(
    timeline: Any, received_ms: int, max_segments: int = MAX_TIMELINE_SEGMENTS
) -> None:
    """Enforce the `Diarizer` contract at the common boundary, whatever the backend.

    A list of at most `max_segments` dicts (one call's window, not the session; the
    processor passes the bound derived from its configured window), each with integer
    `0 <= start_ms <= end_ms` within the audio received so far plus one second of
    lookahead (the native stream's own bound) and a positive integer `speaker` no greater
    than `MAX_SPEAKER`. Order is not required: attribution intersects intervals and the
    native ABI promises none.
    """
    if not isinstance(timeline, list) or len(timeline) > max_segments:
        raise LiveAudioError("Invalid diarizer timeline")
    horizon = received_ms + 1000
    for segment in timeline:
        if not isinstance(segment, dict):
            raise LiveAudioError("Invalid diarizer timeline")
        start, end, speaker = (segment.get(k) for k in ("start_ms", "end_ms", "speaker"))
        if (
            type(start) is not int
            or type(end) is not int
            or type(speaker) is not int
            or not 0 <= start <= end <= horizon
            or not 1 <= speaker <= MAX_SPEAKER
        ):
            raise LiveAudioError("Invalid diarizer timeline")


def _terminate(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        process.terminate()
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=2)
    except ProcessLookupError:
        pass


# Where the local recognizer runs (hailing-station #735 S-1): its working directory, HOME
# and TMPDIR. The audio goes in on stdin and the JSON comes back on stdout, so nothing is
# ever written to disk, even briefly or after a kill; the directory must be one this
# process cannot write, so a stray write by the binary fails rather than lands anywhere.
# There is no fallback: without one, transcription is refused (fail closed). macOS has
# /var/empty; on Linux, /proc is a real directory in which no file can be created.
NO_FILES_CANDIDATES = ("/var/empty", "/proc")
# How much of the recognizer's stdout is read at a time.
READ_CHUNK_BYTES = 65536


class RecognizerSandboxError(LiveAudioError):
    """No directory this process cannot write is available for the local recognizer."""


# What a refused exclusive create in an unwritable directory fails with.
UNWRITABLE_ERRNOS = frozenset({errno.EACCES, errno.EPERM, errno.EROFS, errno.ENOENT})
# The directory chosen by the first successful probe in this process (see `recognizer_dir`).
_recognizer_dir_cache: str | None = None


def _real_directory(path: str) -> bool:
    """Whether `path` itself is a directory, by `lstat`: a symlink never is."""
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def _refuses_creation(directory: str) -> bool:
    """Whether creating a file in `directory` really fails, by trying it.

    `os.access` is not enough: root's override reports procfs (which refuses new files)
    as writable. So this exclusively creates an unpredictably named file, never following
    a link, and writes nothing. A refusal with EACCES, EPERM, EROFS or ENOENT means
    unwritable. Any success means writable: the file is closed and unlinked at once. Any
    other error counts as writable (fail closed).
    """
    probe = os.path.join(directory, secrets.token_hex(16))
    try:
        descriptor = os.open(
            probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600
        )
    except OSError as error:
        return error.errno in UNWRITABLE_ERRNOS
    os.close(descriptor)
    with contextlib.suppress(OSError):
        os.unlink(probe)
    return False


def recognizer_dir() -> str:
    """The first candidate (`NO_FILES_CANDIDATES`) that is a real directory (by `lstat`,
    so never a symlink, which is never probed) in which this process cannot create a file
    (`_refuses_creation`).

    Probed once per process and cached; probed again only if the cached directory stops
    being a real directory. Decided by behaviour rather than permission bits, so it is right
    for root too. With no candidate left this raises `RecognizerSandboxError`.
    """
    global _recognizer_dir_cache
    cached = _recognizer_dir_cache
    if cached is not None and _real_directory(cached):
        return cached
    _recognizer_dir_cache = None
    for candidate in NO_FILES_CANDIDATES:
        if _real_directory(candidate) and _refuses_creation(candidate):
            _recognizer_dir_cache = candidate
            return candidate
    raise RecognizerSandboxError(
        "The local recognizer needs a directory this process cannot write, such as /var/empty"
    )


@dataclass(frozen=True)
class _RetryDecode:
    """Only the local CLI options needed for one recovery attempt."""

    whisper_executable: str | Path
    whisper_model: str | Path
    timeout_seconds: float
    silence_ms: int
    whisper_max_context: int
    whisper_prompt: str | None = field(repr=False)

    @property
    def padded(self) -> bool:
        return self.silence_ms > 0


def _wav_bytes(pcm: bytes | bytearray | memoryview, *, silence_ms: int = 0) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(SAMPLE_RATE)
        target.writeframes(pcm)
        if silence_ms:
            target.writeframes(bytes(silence_ms * BYTES_PER_MS))
    return buffer.getvalue()


def _feed(stream, data: bytes) -> None:
    """Write `data` to the recognizer's stdin and close it; a closed pipe ends quietly."""
    try:
        stream.write(data)
    except (OSError, ValueError):
        pass
    finally:
        with contextlib.suppress(OSError, ValueError):
            stream.close()


def _bounded_stdout(process: subprocess.Popen, deadline: float) -> bytes:
    """The recognizer's whole stdout, read in chunks; never more than `MAX_RESPONSE_BYTES`.

    Raises `LiveAudioError` as soon as the output passes the cap, before any more is read,
    and `subprocess.TimeoutExpired` at the deadline.
    """
    chunks, total = [], 0
    descriptor = process.stdout.fileno()
    with selectors.DefaultSelector() as selector:
        selector.register(descriptor, selectors.EVENT_READ)
        while True:
            left = deadline - time.monotonic()
            if left <= 0 or not selector.select(left):
                raise subprocess.TimeoutExpired(process.args, 0)
            chunk = os.read(descriptor, READ_CHUNK_BYTES)
            if not chunk:
                return b"".join(chunks)
            total += len(chunk)
            if total > MAX_RESPONSE_BYTES:
                raise LiveAudioError("Local recognizer failed")
            chunks.append(chunk)


def _transcribe(
    config: LiveConfig | _RetryDecode,
    pcm: bytes | bytearray | memoryview,
    register: Callable[[subprocess.Popen], None] | None = None,
) -> dict[str, Any]:
    """One whisper.cpp run over `pcm`, in memory only: WAV on stdin, JSON on stdout.

    The WAV is fed from a thread while stdout is read in bounded chunks, so neither pipe
    can deadlock the other and a runaway recognizer is stopped at `MAX_RESPONSE_BYTES`.
    stderr goes to the null device, so it is never buffered and never blocks.
    """
    # A privacy exit can wipe the only voice in an already-open window. Never
    # give a prompted decoder empty or digitally silent input to complete.
    if config.whisper_prompt is not None and not any(pcm):
        return {"transcription": []}
    sandbox = recognizer_dir()
    deadline = time.monotonic() + config.timeout_seconds
    try:
        process = subprocess.Popen(
            [
                str(Path(config.whisper_executable).resolve()),
                "--model",
                str(Path(config.whisper_model).resolve()),
                "--file",
                "-",
                "--output-json-full",
                "--output-file",
                "-",
                "--no-prints",
                "--max-context",
                str(config.whisper_max_context),
                *(["--prompt", config.whisper_prompt] if config.whisper_prompt is not None else []),
                "--suppress-nst",
            ],
            cwd=sandbox,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={"PATH": os.defpath, "HOME": sandbox, "TMPDIR": sandbox},
        )
        silence_ms = config.silence_ms if isinstance(config, _RetryDecode) else 0
        feeder = threading.Thread(
            target=_feed,
            args=(process.stdin, _wav_bytes(pcm, silence_ms=silence_ms)),
            name="rightyo-asr-feed",
            daemon=True,
        )
        try:
            if register is not None:
                register(process)
            feeder.start()
            raw = _bounded_stdout(process, deadline)
            if process.wait(timeout=max(0.0, deadline - time.monotonic())) != 0:
                raise LiveAudioError("Local recognizer failed")
        finally:
            _terminate(process)
            # Every path closes both pipes; the feeder ends once its pipe is closed.
            for stream in (process.stdin, process.stdout):
                with contextlib.suppress(OSError, ValueError):
                    stream.close()
            if feeder.ident is not None:
                feeder.join(timeout=2)
        document = json.loads(raw)
        if not isinstance(document, dict):
            raise ValueError
        return document
    except subprocess.TimeoutExpired:
        message = "Local recognizer timed out"
    except (OSError, subprocess.CalledProcessError, ValueError, RecursionError):
        message = "Local recognizer failed"
    # TimeoutExpired and CalledProcessError can carry the entire argv, including
    # the prompt. Keep them out of the exception chain as well as the message.
    raise LiveAudioError(message) from None


def _units(document: dict[str, Any], duration_ms: int) -> list[dict[str, Any]]:
    """The salvaged units of one whisper.cpp document; see `_recognizer_window`."""
    return _counted_units(document, duration_ms)[0]


class _SpokenInterval(NamedTuple):
    start: int
    end: int
    first_word: int
    last_word: int
    first_char: int
    past_char: int


def _spoken_chars(text: str, offset: int) -> tuple[int, int]:
    # Callers have already established that the piece contains spoken text.
    first = next(i for i, ch in enumerate(text) if ch.isalnum())
    trailing = next(i for i, ch in enumerate(reversed(text)) if ch.isalnum())
    return offset + first, offset + len(text) - trailing


def _continues_word(previous: str, value: str) -> bool:
    return (previous.isalnum() or previous in ("'", "’")) and (
        value[:1].isalnum() or value.startswith(("'", "’"))
    )


def _word_count(value: str) -> int:
    return len(re.findall(r"[^\W_]+(?:['’]+[^\W_]+)*", value))


@dataclass
class _RecognizerWindow:
    """Internal validation evidence only; never serialized into host events."""

    units: list[dict[str, Any]]
    gaps: set[int]  # unit indices before/after unresolved text, including 0 and len(units)
    segments: int = 0
    repaired: int = 0
    # 1=type, 2=bounds, 3=reversal, 4=order, 5=retry failure/deadline, 6=queue/hold full.
    reasons: tuple[int, ...] = (0, 0, 0, 0, 0, 0)
    retry_segments: int = 0
    retried: bool = False
    elapsed_ms: int = 0
    unreliable_token_timing: bool = False
    # (start_ms, end_ms, first_word, last_word) before Whisper subwords are
    # coalesced. Multiple words can also share a single supplied timestamp.
    spoken_intervals: list[_SpokenInterval] | None = None

    # A single segment with an in-window start and end beyond the padding allowance.
    late_end: bool = False
    # Bounded numeric evidence only. Offset pairs are opt-in, independent of token count.
    errors: tuple[tuple[int, int], ...] = ()
    retry_errors: tuple[tuple[int, int], ...] = ()
    token_bounds: int = 0
    short_segments: int | None = None
    short_errors: tuple[tuple[int, int], ...] = ()
    split_ms: int = 0
    split_segments: tuple[int, ...] = ()
    split_errors: tuple[tuple[tuple[int, int], ...], ...] = ()
    probability: float = 0.0
    tokens: int = 0
    worker_failed: bool = False

    @property
    def all_bounds(self) -> bool:
        return 0 < self.segments == self.reasons[1]

    @property
    def rejected(self) -> int:
        return sum(self.reasons[:4])

    @property
    def recovery_summary(self) -> str:
        if self.short_segments is not None:
            return f" short_segments={self.short_segments}"
        if not self.split_ms:
            return ""
        return f" split_ms={self.split_ms} split_segments={','.join(map(str, self.split_segments))}"

    @property
    def contributing_segments(self) -> int:
        if self.split_ms:
            return sum(self.split_segments)
        if self.short_segments is not None:
            return self.short_segments
        return self.retry_segments if self.retried else self.segments

    @property
    def timing_incomplete(self) -> bool:
        return bool(self.gaps or self.retried or self.repaired or self.unreliable_token_timing)


def _counted_units(document: dict[str, Any], duration_ms: int) -> tuple[list[dict[str, Any]], int]:
    """Compatibility view of the validated units and rejected segment count."""
    window = _recognizer_window(document, duration_ms)
    return window.units, window.rejected


def _punctuation(text: str) -> bool:
    value = text.strip()
    return bool(value) and all(unicodedata.category(c).startswith("P") for c in value)


def _padding_token(tokens: Any, duration_ms: int, *, strict: bool) -> bool:
    # Even a segment starting inside real audio can put a word wholly in silence.
    # Reject the segment before the ordinary token fallback can restore that word.
    if not isinstance(tokens, list):
        return False
    for token in tokens:
        if not isinstance(token, dict) or not isinstance(token.get("offsets"), dict):
            continue
        value = token.get("text")
        if not isinstance(value, str) or not value.strip():
            continue
        if (value.startswith("[_") and value.endswith("]")) or (
            value.startswith("<|") and value.endswith("|>")
        ):
            continue
        left = token["offsets"].get("from")
        if type(left) is int and left >= duration_ms:
            return True
        if strict:
            right = token["offsets"].get("to")
            if not (type(left) is int and type(right) is int and 0 <= left <= right <= duration_ms):
                return True
    return False


def _recognizer_window(
    document: dict[str, Any],
    duration_ms: int,
    *,
    padded: bool = False,
    strict_bounds: bool = False,
    trace: bool = False,
) -> _RecognizerWindow:
    """Keep every usable segment in source order, without moving its valid times.

    Clamp CLI end padding, retain zero-duration text (no direct speaker evidence), and
    collapse <=20 ms reversed intervals to a point. Small inter-segment jitter is
    clamped to the preceding retained interval; larger reversals are rejected, never
    sorted. Dropped segments leave barriers, including at the window's two edges.
    Token timing still falls back to the complete segment on any inconsistency.
    Malformed document structures fail closed as before.
    """
    segments = document.get("transcription")
    if not isinstance(segments, list) or len(segments) > 1000:
        raise LiveAudioError("Invalid local recognizer result")
    result: list[dict[str, Any]] = []
    fallbacks: list[dict[str, Any]] = []
    segment_gaps: set[int] = set()
    window = _RecognizerWindow(result, set(), segments=len(segments))
    if any(isinstance(s, dict) and s.get("tokens") is not None for s in segments):
        window.spoken_intervals = []

    def record_spoken(
        left: int,
        right: int,
        value: str,
        char_offset: int,
        word_count: int,
        continues_word: bool,
    ) -> None:
        intervals = window.spoken_intervals
        if intervals is None or left >= right or window.unreliable_token_timing:
            return
        if intervals and left < intervals[-1][1]:
            window.unreliable_token_timing = True
        else:
            first_word = intervals[-1][3] + int(not continues_word) if intervals else 0
            intervals.append(
                _SpokenInterval(
                    left,
                    right,
                    first_word,
                    first_word + word_count - 1,
                    *_spoken_chars(value, char_offset),
                )
            )

    reasons = [0] * 6
    source_length = 0
    previous_char = ""
    for segment in segments:
        if not isinstance(segment, dict):
            raise LiveAudioError("Invalid local recognizer result")
        text, offsets = segment.get("text"), segment.get("offsets")
        if not isinstance(text, str) or len(text) > 4000 or not isinstance(offsets, dict):
            raise LiveAudioError("Invalid local recognizer result")
        start, end = offsets.get("from"), offsets.get("to")
        segment_offset = source_length
        source_length += len(text)
        segment_prefix = previous_char
        if text:
            previous_char = text[-1]
        if not text.strip():
            # Even a zero-time space can be the only boundary between words.
            if not (type(start) is int and type(end) is int and 0 <= start == end <= duration_ms):
                window.unreliable_token_timing = True
            if not text:
                if segment.get("tokens") not in (None, []):
                    window.unreliable_token_timing = True
                continue
        previous_start = fallbacks[-1]["start_ms"] if fallbacks else 0
        previous_end = fallbacks[-1]["end_ms"] if fallbacks else 0
        reason = 0
        original = (start, end)
        if type(start) is not int or type(end) is not int:
            reason = 1
        elif not 0 <= start <= duration_ms or end < 0:
            reason = 2
        elif end > duration_ms + ASR_END_PADDING_MS:
            window.late_end = len(segments) == 1 and start < duration_ms
            reason = 2
        elif strict_bounds and end > duration_ms:
            # No clamping across a split or from the final short-window silence tail.
            reason = 2
        elif (padded or strict_bounds) and start >= duration_ms:
            reason = 2
        elif (padded or strict_bounds) and _padding_token(
            segment.get("tokens"), duration_ms, strict=strict_bounds
        ):
            window.token_bounds += 1
            reason = 2
        elif start - end > ASR_TIMING_JITTER_MS:
            reason = 3
        else:
            end = min(max(start, end), duration_ms)
            if max(previous_start - start, previous_end - end) > ASR_TIMING_JITTER_MS:
                reason = 4
            else:
                start, end = max(start, previous_start), max(end, previous_end)
        if reason:
            if trace and reason != 1 and len(window.errors) < MAX_ERRORS:
                # Signed offsets from the original left and right edges. Bound
                # arbitrary-size decoder integers before retaining or printing.
                window.errors += (
                    tuple(
                        max(-999999, min(999999, x))
                        for x in (original[0], original[1] - duration_ms)
                    ),
                )
            reasons[reason - 1] += 1
            window.gaps.add(len(result))
            segment_gaps.add(len(fallbacks))
            continue
        repaired = (start, end) != original or (
            start == end and not (_punctuation(text) or text.isspace())
        )
        window.repaired += int(repaired)
        fallback = {"text": text, "start_ms": start, "end_ms": end}
        fallbacks.append(fallback)
        tokens = segment.get("tokens")
        if (
            start != original[0]
            or end > original[1]
            or (repaired and start == end)
            or tokens is None
            or (tokens == [] and (_punctuation(text) or text.isspace()))
        ):
            result.append(fallback)
            if any(c.isalnum() for c in text):
                record_spoken(
                    start,
                    end,
                    text,
                    segment_offset,
                    _word_count(text),
                    _continues_word(segment_prefix, text),
                )
            continue
        if not isinstance(tokens, list) or len(tokens) > 4000:
            window.unreliable_token_timing = True
            result.append(fallback)
            continue
        words: list[dict[str, Any]] = []
        reconstructed = ""
        usable = True
        for token in tokens:
            if not isinstance(token, dict) or not isinstance(token.get("text"), str):
                usable = False
                break
            value = token["text"]
            if (value.startswith("[_") and value.endswith("]")) or (
                value.startswith("<|") and value.endswith("|>")
            ):
                continue
            if trace and value.strip():
                probability = token.get("p")
                if type(probability) in (int, float) and 0 <= probability <= 1:
                    window.probability += probability
                    window.tokens += 1
            # Tokens can split a word, or start another immediately after a
            # comma. Preserve this distinction independently of published units.
            preceding = reconstructed[-1:] or segment_prefix
            continues_word = _continues_word(preceding, value)
            token_offset = segment_offset + len(reconstructed)
            reconstructed += value
            interval = token.get("offsets", {})
            if not isinstance(interval, dict):
                usable = False
                break
            left, right = interval.get("from"), interval.get("to")
            if (
                type(left) is not int
                or type(right) is not int
                or not start <= left <= right <= end + 1000
            ):
                usable = False
                break
            spoken = any(c.isalnum() for c in value)
            if (
                right > end
                or (left == right and spoken)
                or (left < right and not spoken and not _punctuation(value))
                or (words and left < words[-1]["end_ms"])
            ):
                # Check each token before coalescing subwords can hide a reversal.
                window.unreliable_token_timing = True
            left, right = min(left, end), min(right, end)
            if spoken:
                record_spoken(left, right, value, token_offset, _word_count(value), continues_word)
            if not words or (value[:1].isspace() and value.strip()):
                words.append({"text": value, "start_ms": left, "end_ms": right})
            else:
                words[-1]["text"] += value
                words[-1]["start_ms"] = min(words[-1]["start_ms"], left)
                words[-1]["end_ms"] = max(words[-1]["end_ms"], right)
        # A segment edge may be mid-word. Dropping (or inventing) even a
        # leading space here changes the words in the assembled transcript.
        usable &= reconstructed == text
        usable &= bool(words) and all(w["start_ms"] <= w["end_ms"] for w in words)
        # Word intervals must also be in order; otherwise the common unit check would
        # suppress the whole utterance, so keep the segment's text as one unit (#78).
        usable &= all(
            a["start_ms"] <= b["start_ms"] and a["end_ms"] <= b["end_ms"]
            for a, b in zip(words, words[1:])
        )
        usable &= bool(words) and (
            words[0]["start_ms"] >= previous_start and words[0]["end_ms"] >= previous_end
        )
        if not usable:
            window.unreliable_token_timing = True
        result.extend(words if usable else [fallback])
    if any(
        a["start_ms"] > b["start_ms"] or a["end_ms"] > b["end_ms"]
        for a, b in zip(result, result[1:])
    ):
        # Ordered overlapping segments can have token detail that backtracks across
        # their boundary. Keep all segment text/times; sacrifice detail, never words.
        result[:] = fallbacks
        window.gaps = segment_gaps
        window.unreliable_token_timing = True
    window.reasons = tuple(reasons)
    return window


class WhisperCppTranscriber:
    """Local whisper.cpp, per-window CLI unless explicitly configured to keep weights hot."""

    recognizer_id = "whisper.cpp-live-window"

    def __init__(self, config: LiveConfig):
        if config.whisper_executable is None or config.whisper_model is None:
            raise LiveAudioError("Explicit existing runtimes and models are required")
        # Refused before any audio when no unwritable directory is available (fail closed).
        sandbox = recognizer_dir()
        self.config = config
        self.worker = None
        if config.whisper_persistent_worker:
            try:
                self.worker = WhisperWorker(config, sandbox, MAX_RESPONSE_BYTES)
            except (OSError, ValueError):
                raise WhisperConfigError("Local Whisper worker executable unavailable") from None
        # First-pass evidence is transferred to the input owner for ordered accounting.
        self._window: _RecognizerWindow | None = None

    def close(self) -> None:
        if self.worker is not None:
            self.worker.reset(closing=True)
        self._window = None

    def transcribe(
        self,
        pcm: bytes,
        register: Callable[[subprocess.Popen], None] | None = None,
        *,
        generation: int | None = None,
    ) -> list[dict[str, Any]]:
        started = time.monotonic()
        duration = len(pcm) // BYTES_PER_MS
        self._window = None
        trace = self.config.asr_trace is not None
        if self.worker is None:
            window = _recognizer_window(
                _transcribe(self.config, pcm, register), duration, trace=trace
            )
        else:
            if generation is None:
                generation = self.worker.generation
            try:
                window = _recognizer_window(
                    self.worker.decode(pcm, register, generation=generation), duration, trace=trace
                )
            except WorkerUnavailable:
                # One ordered, independent CLI retry. Never wait for a second model
                # load on the input thread. The next primary starts a new worker.
                window = _RecognizerWindow([], {0}, worker_failed=True)
            except (OSError, ValueError, RecursionError, subprocess.TimeoutExpired):
                self.worker.reset(generation=generation)
                window = None
            if window is None:
                raise LiveAudioError("Local recognizer failed") from None
        window.elapsed_ms = max(0, round((time.monotonic() - started) * 1000))
        self._window = window
        # The processor owns ordered accounting and optional background recovery.
        return window.units


@dataclass(frozen=True)
class _InputStall:
    stalled_ms: int
    received_ms: int
    open_since_ms: int | None


@dataclass
class _FinalizedWindow:
    pcm: bytearray
    offset: int
    through_ms: int
    voice_start: int
    number: int
    timeline: list[dict[str, Any]]
    provenance: str
    complete: bool
    units: Any
    window: _RecognizerWindow | None
    before: tuple[int, int]
    duration_ms: int
    timeline_present: bool
    retry_pending: bool = False
    overflow: bool = False
    loss_count: int = 1
    last_number: int = 0
    private_loss: bool = False
    # Ordered after this result, even if recovery has not resolved it yet. Adjacent
    # barriers have no intervening text. Privacy settlement subsumes an explicit flush,
    # which subsumes a stall. One token per bounded window.
    barrier_after: str | _InputStall | None = None
    discarded: bool = False
    private_cleared_through: int = 0
    # Exit evidence only. A natural end and an unclipped onset are both required.
    exit_voice_span: tuple[int, int] | None = None  # window-relative milliseconds
    vad_mask: bytes | None = None  # one label per ms, at the worker's native resolution
    vad_block_ms: int = 0
    # At most four integer pairs, covered by the fixed base-entry charge in held_bytes.
    outside_blockers: tuple[tuple[int, int], ...] = ()
    close_reason: str = "eof"
    last_active_ms: int = 0
    input_bytes: int = 0
    queue_depth: int = 0
    recovery_depth: int = 0
    padded: bool = False
    public_recovery: bool = False
    sources: tuple[Source, ...] = ()

    def release(self) -> None:
        """Discard owned PCM/text evidence; safe to repeat during shutdown."""
        if isinstance(self.pcm, bytearray):
            self.pcm[:] = bytes(len(self.pcm))
        self.pcm = bytearray()
        if isinstance(self.units, list):
            self.units.clear()
        if self.window is not None:
            self.window.units.clear()
            if self.window.spoken_intervals is not None:
                self.window.spoken_intervals.clear()
        self.units = []
        self.window = None
        self.timeline = []
        self.outside_blockers = ()
        self.sources = ()
        self.exit_voice_span = None
        self.vad_mask = None
        # A released barrier has no recognizer metadata left to coalesce into.
        self.overflow = False

    def held_bytes(self, *, compacted: bool = False) -> int:
        # A logical admission budget, not a claim about a native model's RSS.
        if compacted:
            # _lose_window(compact=True) keeps only the base entry and one gap.
            return 1024 + 512
        return (
            1024
            + len(self.pcm)
            + (len(self.vad_mask) if self.vad_mask is not None else 0)
            + 512 * len(self.timeline)
            + sum(512 + 4 * len(unit["text"]) for unit in self.units)
            + (512 * len(self.window.gaps) if self.window is not None else 0)
            + (
                256 * len(self.window.spoken_intervals)
                if self.window and self.window.spoken_intervals
                else 0
            )
        )


class _WindowRecovery:
    """One recovery job, constructed without starting; the owner publishes before start.

    Lifecycle state uses the processor's one lock. Process cleanup and shutdown joins
    run outside it. Normal ingestion never waits for the worker or invokes its callbacks.
    """

    def __init__(
        self,
        config: LiveConfig,
        packet: _FinalizedWindow,
        lock,
        shutdown: threading.Event,
        begin_public_recovery: Callable[[_FinalizedWindow], bool],
    ):
        self.packet = packet
        self._lock = lock
        self._shutdown = shutdown
        self._begin_public_recovery = begin_public_recovery
        self.cancelled = threading.Event()
        self.done = threading.Event()
        self.process: subprocess.Popen | None = None
        self.result: _RecognizerWindow | None = None
        assert packet.window is not None
        self.config = _RetryDecode(
            config.whisper_executable,
            config.whisper_model,
            min(config.timeout_seconds, ASR_REDECODE_SECONDS),
            ASR_RETRY_SILENCE_MS if packet.window.all_bounds else 0,
            config.whisper_max_context,
            config.whisper_prompt,
        )
        self.started = self.expires = 0.0
        self.pcm = packet.pcm
        self._initial = replace(packet.window)
        self._trace = config.asr_trace is not None
        packet.padded = self.config.padded
        # No PCM/text in Thread.args: ownership stays explicit and accountable.
        self.thread = threading.Thread(target=self._run, name="rightyo-asr-recovery", daemon=True)

    def start(self) -> None:
        """Called under the lifecycle lock, after publication, while still open."""
        if self._shutdown.is_set():
            self.pcm = b""
            self._initial = None
            self.result = None
            self.packet.release()
            self.done.set()
            return
        self.started = time.monotonic()
        self.expires = self.started + self.config.timeout_seconds + ASR_CLEANUP_SECONDS
        self.thread.start()

    def _register(self, process: subprocess.Popen) -> None:
        with self._lock:
            self.process = process
            stopped = self.cancelled.is_set() or self._shutdown.is_set()
            if stopped:
                self.cancelled.set()
        if stopped:
            with contextlib.suppress(OSError):
                process.kill()
            raise LiveAudioError("Audio recovery was cancelled")

    def _decode(
        self, config: _RetryDecode, pcm: bytearray | memoryview, *, strict_bounds: bool = False
    ) -> _RecognizerWindow:
        try:
            return _recognizer_window(
                _transcribe(config, pcm, self._register),
                len(pcm) // BYTES_PER_MS,
                padded=config.padded,
                strict_bounds=strict_bounds,
                trace=self._trace,
            )
        except Exception:  # noqa: BLE001 - no private exception escapes the worker
            return _RecognizerWindow([], {0}, reasons=(0, 0, 0, 0, 1, 0))

    def _final_decode(self, pcm: memoryview, silence_ms: int) -> _RecognizerWindow:
        """All public fallback decodes share the first retry's deadline."""
        remaining = self.started + self.config.timeout_seconds - time.monotonic()
        if remaining <= 0:
            return _RecognizerWindow([], {0}, reasons=(0, 0, 0, 0, 1, 0))
        config = replace(self.config, silence_ms=silence_ms, timeout_seconds=remaining)
        return self._decode(config, pcm, strict_bounds=True)

    def _recover_short(self, retry: _RecognizerWindow, pcm: memoryview) -> None:
        """Move the decoder edge again without cutting a short utterance in two."""
        last = self._final_decode(pcm, ASR_SHORT_SILENCE_MS)
        retry.short_segments = last.segments
        retry.short_errors = last.errors
        retry.token_bounds += last.token_bounds
        retry.reasons = tuple(a + b for a, b in zip(retry.reasons, last.reasons))
        if not last.units:
            return
        # Never use a segment fallback, a repaired timestamp or partial text here.
        # Every spoken token must overlap the original span of active frames.
        packet = self.packet
        first_active = packet.voice_start - packet.offset
        past_active = packet.last_active_ms - packet.offset + FRAME_BYTES // BYTES_PER_MS
        if (
            last.segments != 1
            or last.timing_incomplete
            or not last.spoken_intervals
            or any(i.end <= first_active or i.start >= past_active for i in last.spoken_intervals)
        ):
            reasons = list(retry.reasons)
            reasons[4] += 1
            retry.reasons = tuple(reasons)
            return
        retry.units = last.units
        retry.gaps.clear()
        retry.probability, retry.tokens = last.probability, last.tokens

    def _split(self, retry: _RecognizerWindow, pcm: memoryview) -> bool:
        """Replace the failed retry's gap with two independently validated runs."""
        retry.split_ms = _quiet_split_ms(pcm)
        retry.gaps.clear()
        retry.spoken_intervals = None  # a retry cannot authenticate a private exit
        cut = retry.split_ms * BYTES_PER_MS
        for offset, part in ((0, pcm[:cut]), (retry.split_ms, pcm[cut:])):
            if self.cancelled.is_set() or self._shutdown.is_set():
                return False
            if offset and not self._begin_public_recovery(self.packet):
                return False
            half = self._final_decode(part, 0)
            retry.split_segments += (half.segments,)
            retry.split_errors += (half.errors,)
            retry.reasons = tuple(a + b for a, b in zip(retry.reasons, half.reasons))
            retry.repaired += half.repaired
            retry.token_bounds += half.token_bounds
            retry.probability += half.probability
            retry.tokens += half.tokens
            # An empty half is also a loss barrier, even if the decoder reported silence.
            base = len(retry.units)
            retry.gaps.update(base + gap for gap in (half.gaps if half.units else {0}))
            for unit in half.units:
                unit["start_ms"] += offset
                unit["end_ms"] += offset
            if (
                base
                and half.units
                and _continues_word(retry.units[-1]["text"][-1:], half.units[0]["text"])
            ):
                # Two independent decoder outputs can both omit leading whitespace.
                half.units[0]["text"] = " " + half.units[0]["text"]
            retry.units.extend(half.units)
        # Two individually legal replies must not overflow the shared unit or turn
        # contract. Fail closed as a single recovery loss instead of ending the session.
        if len(retry.units) > 4000 or sum(len(u["text"]) for u in retry.units) > MAX_TEXT_CHARS:
            retry.units.clear()
            retry.gaps = {0}
            reasons = list(retry.reasons)
            reasons[4] += 1
            retry.reasons = tuple(reasons)
        return True

    def _run(self) -> None:
        # Shared mutable PCM lets a privacy boundary wipe even a running input.
        pcm, initial = self.pcm, self._initial
        retry = None
        try:
            if self.cancelled.is_set() or self._shutdown.is_set():
                return
            retry = self._decode(self.config, pcm)
            duration = self.packet.duration_ms
            short = (
                ASR_SHORT_MIN_MS <= duration < ASR_SPLIT_MIN_MS
                and initial.late_end
                and retry.segments == 1
                and (retry.late_end or retry.token_bounds > 0)
            )
            if (
                self.config.padded
                and retry.all_bounds
                and (short or duration >= ASR_SPLIT_MIN_MS)
                and not self.cancelled.is_set()
                and not self._shutdown.is_set()
                and self._begin_public_recovery(self.packet)
            ):
                if short:
                    self._recover_short(retry, memoryview(pcm))
                elif not self._split(retry, memoryview(pcm)):
                    return
            retry.errors, retry.retry_errors = initial.errors, retry.errors
            retry.retry_segments = retry.segments
            retry.segments = initial.segments
            retry.reasons = tuple(a + b for a, b in zip(initial.reasons, retry.reasons))
            retry.retried = True
            retry.worker_failed = initial.worker_failed
            retry.elapsed_ms = initial.elapsed_ms + max(
                0, round((time.monotonic() - self.started) * 1000)
            )
            with self._lock:
                if not self.cancelled.is_set() and not self._shutdown.is_set():
                    self.result = retry
        finally:
            # _transcribe normally reaps its child. Also cover cancellation during
            # registration/startup, before a decoder can enter its usual cleanup.
            with self._lock:
                process = self.process
            if process is not None:
                with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                    _terminate(process)
            pcm, initial, retry = b"", None, None
            with self._lock:
                self.process = None
                self.pcm = b""
                self._initial = None
                if self.cancelled.is_set() or self._shutdown.is_set():
                    self.result = None
                if self._shutdown.is_set():
                    self.packet.release()
                self.done.set()

    def cancel(self) -> None:
        with self._lock:
            already_cancelled = self.cancelled.is_set()
            self.cancelled.set()
            self.result = None
            process = None if already_cancelled else self.process
            if self.thread.ident is None:
                self.pcm = b""
                self._initial = None
                if self._shutdown.is_set():
                    self.packet.release()
                self.done.set()
        if process is not None:
            with contextlib.suppress(OSError):
                process.kill()

    def join(self) -> None:
        if self.thread.ident is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=self.config.timeout_seconds + ASR_CLEANUP_SECONDS)


def _checked_units(units: Any, duration_ms: int) -> list[dict[str, Any]] | None:
    """Enforce the `Transcriber` contract at the common boundary, whatever the backend.

    Units are dicts with `text` (str) and integer `start_ms`/`end_ms` with
    `0 <= start_ms <= end_ms <= duration_ms` (zero-length units are valid), and
    non-decreasing in order. A malformed result structure (not a list, too many units,
    a unit that is not a dict with string text) fails closed and ends the session.
    If any unit breaks the timestamp contract (not an integer, NaN, negative, reversed,
    past the utterance, or earlier than the unit before it), returns None: the caller
    suppresses the whole utterance and keeps listening (#78). Dropping only that unit
    could invert meaning ("do not stop" becoming "do stop"), and merging or sorting
    would attribute text to the wrong time span and so possibly the wrong speaker.
    Nothing is clamped, merged, reordered or partially kept.
    """
    if not isinstance(units, list) or len(units) > 4000:
        raise LiveAudioError("Invalid recognizer result")
    for unit in units:
        if not isinstance(unit, dict) or not isinstance(unit.get("text"), str):
            raise LiveAudioError("Invalid recognizer result")
    previous_start = previous_end = 0
    for unit in units:
        start, end = unit.get("start_ms"), unit.get("end_ms")
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start <= end <= duration_ms
            or start < previous_start
            or end < previous_end
        ):
            return None
        previous_start, previous_end = start, end
    return units


def _covered_exit_intervals(
    units: list[dict[str, Any]] | None, packet: _FinalizedWindow
) -> list[_SpokenInterval] | None:
    """The original spoken intervals, only if all observed voice has timing coverage."""
    if not units or packet.exit_voice_span is None:
        return None
    intervals = []
    previous_end = 0
    source_length = 0
    previous_char = ""
    for unit in units:
        prefix = previous_char
        if unit["text"]:
            previous_char = unit["text"][-1]
        unit_offset = source_length
        source_length += len(unit["text"])
        start, end = unit["start_ms"], unit["end_ms"]
        value = unit["text"].strip()
        if start < end:
            if start < previous_end:
                return None
            previous_end = end
        if start == end and unit["text"].isspace():
            continue
        if _punctuation(value) and (
            start == end
            or packet.window is not None
            # The spoken intervals below check gaps and both rounded outer
            # edges. Punctuation neither covers speech nor changes those edges.
            or packet.vad_mask is not None
        ):
            continue
        if not any(c.isalnum() for c in value) or start >= end:
            return None
        left, right = _spoken_chars(unit["text"], unit_offset)
        word = 0
        if intervals:
            word = intervals[-1].last_word + int(not _continues_word(prefix, unit["text"]))
        last_word = word + _word_count(value) - 1
        intervals.append(_SpokenInterval(start, end, word, last_word, left, right))
    if packet.window and packet.window.spoken_intervals is not None:
        intervals = packet.window.spoken_intervals
    if not intervals:
        return None
    first, last = packet.exit_voice_span
    span = (intervals[0][0], intervals[-1][1])
    if packet.vad_mask is None:
        return intervals if span[0] <= first and span[-1] >= last else None

    def has_voice(start: int, end: int, *, whole_block: bool = False) -> bool:
        if whole_block:
            # A speech block straddling a word edge cannot establish speech on
            # that word's side.
            start += -(packet.offset + start) % packet.vad_block_ms
            end -= (packet.offset + end) % packet.vad_block_ms
        return start < end and packet.vad_mask.find(b"\x01", start, end) >= 0

    previous = first
    covered_word = -1
    word_start = 0
    for index, interval in enumerate(intervals):
        start, end, first_word, last_word = interval[:4]
        # The first speech block can straddle the recognized onset. A complete
        # uncovered block before it, and any speech in later gaps, still veto.
        gap_end = start if index else start - (packet.offset + start) % packet.vad_block_ms
        if first_word > covered_word + 1 or has_voice(previous, min(gap_end, last)):
            return None
        # A native block can cross a subword boundary within the same word.
        # A timing gap breaks that run even if the spelling continues.
        if not index or start != previous or first_word != intervals[index - 1].last_word:
            word_start = start
        if first_word > covered_word and has_voice(
            max(first, word_start), min(last, end), whole_block=True
        ):
            covered_word = first_word
        if last_word != first_word:
            word_start = start
            if has_voice(max(first, start), min(last, end), whole_block=True):
                covered_word = last_word
        previous = max(previous, end)
    # As at onset, a native block straddling the final word edge cannot
    # establish omitted speech. Every subsequent positive block still vetoes.
    tail_start = previous + (-(packet.offset + previous) % packet.vad_block_ms)
    if covered_word != intervals[-1].last_word or has_voice(tail_start, last):
        return None
    return intervals


def _select(value: Any, default: Callable[[LiveConfig], Any], config: LiveConfig, method: str):
    if value is None:
        return default(config)
    return value if _is_backend_instance(value, method) else value(config)


class _OffsetDiarizer:
    """A diarizer started mid-stream (#735 S-1): its own clock starts at zero, so its timeline
    is shifted onto the stream clock the processor's utterances use."""

    def __init__(self, inner: Diarizer, offset_ms: int):
        self._inner, self._offset = inner, offset_ms

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _shifted(self, timeline: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                **segment,
                **{
                    key: segment[key] + self._offset
                    for key in ("start_ms", "end_ms")
                    if type(segment.get(key)) is int
                },
            }
            if isinstance(segment, dict)
            else segment
            for segment in timeline
        ]

    def push(self, pcm: bytes) -> None:
        self._inner.push(pcm)

    def segments(self) -> list[dict[str, Any]]:
        return self._shifted(self._inner.segments())

    def finish(self) -> list[dict[str, Any]]:
        return self._shifted(self._inner.finish())

    def close(self) -> None:
        self._inner.close()


@dataclass
class _PendingExit:
    window_number: int
    word_end_ms: int
    acoustic_end_ms: int
    resolve: Callable[[int | None], None] | None


class LiveProcessor:
    """Single-owner processor with one bounded recovery worker.

    Feed only explicitly consented audio.

    `close` cancels and discards an unfinished utterance. `finish` flushes the
    finite causal input and emits its tail. Failures leave `failed=True` and
    cancel resources. The caller must stop capture immediately on failure.
    """

    def __init__(self, config: LiveConfig, on_turn: Callable[[Turn], None]):
        self.config = config
        self.on_turn = on_turn
        self.failed = False
        self._recovery_lock = threading.Lock()
        self._recovery_shutdown = threading.Event()
        self.closed = False
        self._transcriber: Transcriber = _select(
            config.transcriber, WhisperCppTranscriber, config, "transcribe"
        )
        # An injected local transcriber owns the same privacy and shutdown
        # obligations, even when the outer config did not construct it.
        worker = getattr(self._transcriber, "worker", None)
        self._whisper_worker = worker if isinstance(worker, WhisperWorker) else None
        # Resolved through the module at call time so the default stays patchable.
        self._diarizer: Diarizer = _select(
            config.diarizer, lambda value: _Diarizer(value), config, "push"
        )
        # A diarizer the processor made (the default, or a factory) can be made again when
        # privacy ends (`reset_speakers`, hailing-station #735 S-1); a supplied instance cannot.
        self._diarizer_renewable = config.diarizer is None or not _is_backend_instance(
            config.diarizer, "push"
        )
        self._speaker_reset = False
        # The stream byte offset privacy last ended at, until the frame holding it is processed;
        # then what is still buffered from before it is silenced (`_private_cutoff`). Written on
        # the host thread and taken on the audio thread, both under `_private_lock`.
        self._private_until: int | None = None
        self._privacy_start_bytes = 0
        self._private_ranges: list[tuple[int, int]] = []
        self._private_cleared_through = 0  # audio-owner watermark, snapshotted per window
        self._private_lock = threading.Lock()
        self._vad = config.silero_vad
        self._vad_pending = bytearray()  # scored milliseconds at the head of _partial
        self._vad_quiet_ms = 0
        self._vad_observed_absence = False
        self._vad_scored_ms = 0
        self._vad_last_positive_start = -1
        self._pending_exit: _PendingExit | None = None
        self._utterance_vad: bytearray | None = None
        self._startup_status = False
        self._frame_private = False
        self._diarizer_private_frames = 0
        self._privacy_uncertain = False
        self._diarizer_pending = 0
        self._diarizer_audited_bytes = 0
        self._buffered_input_bytes = 0
        # Where the last privacy end was reached (audio thread only), bounding a deferred renewal;
        # and, after a forced one, the renewal's offset: a turn starting before it is unlabelled.
        self._end_reached_ms: int | None = None
        self._unlabelled_before_ms = 0
        # Told when the fresh diarizer takes over, before its first frame: labels restart there,
        # so whatever was bound to the old ones in the meantime must be forgotten again.
        self.on_speakers_renewed: Callable[[], None] | None = None
        # The per-response segment bound for this session's timeline window (#226).
        self._timeline_limit = timeline_segment_limit(config.timeline_window_ms)
        self._partial = bytearray()
        self._pre_roll: deque[bytes] = deque(maxlen=config.pre_roll_ms // 20)
        self._utterance = bytearray()
        self._utterance_start = 0
        self._last_voice_ms = 0
        # Speech resuming before this point after a forced cut has a clipped onset.
        self._continuation_until_ms = 0
        self._received_ms = 0
        self._counter = 0
        self._utterances = 0
        self._skipped_utterances = 0
        self._skipped_segments = 0
        self._recognition_loss_end_ms = 0
        self._waiting: deque[_FinalizedWindow] = deque()
        self._recoveries: deque[_FinalizedWindow] = deque()
        self._recovery: _WindowRecovery | None = None
        self._finalizing: _FinalizedWindow | None = None
        self._publishing: _FinalizedWindow | None = None
        self._ready: list[_FinalizedWindow] = []
        self._recovery_privacy_spans: list[list[int | None]] = []
        self.asr_coverage = config.asr_trace or config.asr_coverage
        self._public_since_bytes = 0
        self._voice_start = 0
        # Of those, the ones from utterances heard in privacy (hailing-station #735 S-1): kept
        # apart so the session's reported totals never count private speech.
        self._private_skipped_segments = 0
        self._private_skipped_utterances = 0
        self._end_of_turn = config.end_of_turn
        # Whether the end-of-turn model was already asked during the current pause, and
        # whether it judged the turn complete while the diarizer timeline lagged behind.
        self._end_of_turn_asked = False
        self._complete = False
        self._asr_process: subprocess.Popen | None = None
        # A joined turn spans at most two full utterance windows, so a long monologue
        # with short pauses is still decided in bounded time.
        self._merger = TurnMerger(
            config.turn_merge_gap_ms,
            2 * config.max_utterance_ms,
            self._emit,
            config.turn_break,
            reply_wait_ms=config.reply_wait_ms,
            tail_join_ms=config.tail_join_ms,
            unfinished=config.turn_unfinished,
            complete_hold_ms=config.turn_complete_hold_ms,
            collapse_restarts=config.turn_collapse_restarts,
            bridge_backchannels=config.turn_bridge_backchannels,
            wake_word=config.turn_wake_word,
            owner=config.turn_owner,
            owner_pause_ms=config.turn_owner_pause_ms,
        )
        # A dead source can leave an utterance open indefinitely. Bound that wait by
        # the longest configured hold, measured from the last input.
        self._input_stall_cap_ms = max(
            config.turn_merge_gap_ms,
            config.reply_wait_ms,
            config.tail_join_ms,
            config.turn_complete_hold_ms,
            config.turn_owner_pause_ms,
        )
        if not config.defer_whisper_prewarm:
            self.prewarm_whisper()

    def prewarm_whisper(self, start_bytes: int = 0) -> None:
        """Require an explicitly public interval, including after a positioned off."""
        worker = self._whisper_worker
        if worker is None or self.config.private is None:
            return
        with self._recovery_lock:
            if self.closed or any(end is None for _, end in self._recovery_privacy_spans):
                return
            generation = worker.generation
        # The host predicate can take a controller lock. An empty point at
        # privacy-off still counts as private, so probe the next full millisecond.
        start = (start_bytes + BYTES_PER_MS - 1) // BYTES_PER_MS
        if not self._heard_private(start, start + 1):
            worker.prewarm(generation=generation)

    @property
    def received_ms(self) -> int:
        return self._received_ms

    @property
    def skipped_segments(self) -> int:
        """whisper.cpp segments skipped this session for unusable offsets (see `_units`), not
        counting those in utterances heard in privacy."""
        inner = getattr(self._transcriber, "skipped_segments", 0)
        inner = inner if type(inner) is int and inner > 0 else 0
        return max(0, self._skipped_segments + inner - self._private_skipped_segments)

    @property
    def skipped_utterances(self) -> int:
        """Utterances suppressed whole this session for invalid or out-of-order timing.

        Counts the common unit check's suppressions plus windows with no salvageable
        whisper.cpp text after bounded recovery.
        """
        inner = getattr(self._transcriber, "suppressed_utterances", 0)
        inner = inner if type(inner) is int and inner > 0 else 0
        return max(0, self._skipped_utterances + inner - self._private_skipped_utterances)

    @property
    def buffered_audio_bytes(self) -> int:
        with self._recovery_lock:
            packets = (
                *self._waiting,
                *self._recoveries,
                *self._ready,
                self._finalizing,
                self._publishing,
            )
            owned = {id(packet.pcm): packet.pcm for packet in packets if packet is not None}
            recovery = self._recovery
            if recovery is not None:
                owned[id(recovery.packet.pcm)] = recovery.packet.pcm
                owned[id(recovery.pcm)] = recovery.pcm
            held = sum(len(pcm) for pcm in owned.values())
            return len(self._partial) + len(self._utterance) + sum(map(len, self._pre_roll)) + held

    def push_pcm16(self, pcm: bytes) -> None:
        if self.closed or self.failed:
            raise LiveAudioError("Audio session is closed")
        try:
            self._drain_results()
            if not isinstance(pcm, bytes) or len(pcm) > MAX_CHUNK_BYTES or len(pcm) % 2:
                raise LiveAudioError("Invalid mono PCM16 frame")
            budget = self.config.session_budget_ms
            if (
                budget is not None
                and self._received_ms + (len(self._partial) + len(pcm)) // BYTES_PER_MS > budget
            ):
                raise LiveAudioError("Audio session exceeded duration limit")
            self._partial.extend(pcm)
            self._drain_frames()
            with self._private_lock:
                # Input still owned after the push, including any tail waiting for
                # VAD alignment. The privacy cutoff covers it before its native push.
                self._buffered_input_bytes = len(self._partial)
        except Exception:
            self.failed = True
            self.close()
            raise

    def _disable_vad(self) -> None:
        self._vad = None
        self._cancel_private_exit()
        self._vad_pending.clear()
        self._utterance_vad = None
        print(
            "rightyo: Silero VAD worker failed; voice privacy exit disabled",
            file=sys.stderr,
            flush=True,
        )

    def _private_exit_available(self, window_number: int) -> bool:
        """Recheck the current window and its judge before committing a private exit."""
        vad = self._vad
        if vad is None:
            return False
        available = False
        with contextlib.suppress(Exception):
            available = vad.available is True
        if not available:
            self._disable_vad()
            return False
        if self.config.cancelled and self.config.cancelled():
            return False
        with self._recovery_lock:
            if self.closed or self.failed or self._vad is not vad:
                return False
            packet = self._publishing
            if packet is not None and packet.number == window_number:
                return not packet.discarded and packet.vad_mask is not None
            pending = self._pending_exit
            return (
                pending is not None
                and pending.window_number == window_number
                and self._vad_last_positive_start < pending.word_end_ms
                and self._vad_scored_ms >= pending.acoustic_end_ms + PRIVATE_EXIT_TAIL_MS
            )

    def _defer_private_exit(
        self,
        number: int,
        word_end_ms: int,
        acoustic_end_ms: int,
        resolve: Callable[[int | None], None],
    ) -> None:
        cancel = resolve
        with self._recovery_lock:
            packet = self._publishing
            if (
                not self.closed
                and packet is not None
                and packet.number == number
                and not packet.discarded
            ):
                previous = self._pending_exit
                cancel = previous.resolve if previous is not None else None
                self._pending_exit = _PendingExit(number, word_end_ms, acoustic_end_ms, resolve)
        if cancel is not None:
            cancel(None)

    def _cancel_private_exit(self) -> None:
        with self._recovery_lock:
            pending, self._pending_exit = self._pending_exit, None
        if pending is not None and pending.resolve is not None:
            pending.resolve(None)

    def _advance_private_exit(self) -> None:
        with self._recovery_lock:
            pending = self._pending_exit
            if pending is None or pending.resolve is None:
                return
            # The last command block was already checked by _covered_exit_intervals.
            if self._vad_last_positive_start >= pending.word_end_ms:
                at_ms = None
            elif self._vad_scored_ms >= pending.acoustic_end_ms + PRIVATE_EXIT_TAIL_MS:
                at_ms = self._vad_scored_ms
            else:
                return
            # Consume once. Keep the window number revocable while the owner
            # verifier runs outside both the processor and publisher locks.
            resolve, pending.resolve = pending.resolve, None
        try:
            resolve(at_ms)
        finally:
            with self._recovery_lock:
                if self._pending_exit is pending:
                    self._pending_exit = None

    def _drain_frames(self, *, final: bool = False) -> None:
        # Attribute each native VAD block to its own audio. A 20 ms ASR frame can
        # straddle two 32 ms blocks. Wait for both before interpreting silence.
        with self._private_lock:
            self._buffered_input_bytes = 0
        while self._partial:
            mask = None
            while self._vad is not None and len(self._vad_pending) < 20:
                block = self._vad.chunk_ms
                start = len(self._vad_pending) * BYTES_PER_MS
                stop = start + block * BYTES_PER_MS
                if stop > len(self._partial):
                    if not final:
                        return
                    break  # an incomplete model block is never zero-padded
                try:
                    voice = self._vad.is_speech(bytes(self._partial[start:stop]))
                    if type(voice) is not bool:
                        raise ValueError
                except Exception:  # never expose worker output or private content
                    self._disable_vad()
                    break
                if self.closed:  # Stop may have released the input while the worker scored it.
                    return
                self._vad_pending.extend(bytes([voice]) * block)
                if voice:
                    self._vad_last_positive_start = self._vad_scored_ms
                self._vad_scored_ms += block
                if self._pending_exit is not None:
                    self._advance_private_exit()
            if self.closed or len(self._partial) < FRAME_BYTES:
                return
            if len(self._vad_pending) >= 20:
                mask = bytes(self._vad_pending[:20])
            del self._vad_pending[:20]
            frame = bytes(self._partial[:FRAME_BYTES])
            del self._partial[:FRAME_BYTES]
            self._frame(frame, mask)

    def reset_speakers(self, private_until_bytes: int | None = None, *, renew: bool = True) -> None:
        """Start a fresh diarizer once nothing is open (hailing-station #735 S-1): called when
        privacy ends, so no speaker channel or state a private voice made outlives it. Deferred
        to the first frame with no open utterance or held turn, so a turn under way keeps its
        labels; its timeline continues on the stream clock. The deferral is bounded (round 21):
        `SPEAKER_RENEWAL_LIMIT_MS` (10 s of stream audio) after the first end reached since the
        last renewal (round 22: a later end never restarts it), the renewal is forced, once any
        later end is reached too, and a turn then under way is published with no speaker label.

        `private_until_bytes` is the stream byte offset privacy ended at (by default, the end
        of the audio pushed so far), exact to the sample (round 19). Only samples
        since the on edge are silenced; public audio before that edge survives."""
        if private_until_bytes is None:
            private_until_bytes = self._received_ms * BYTES_PER_MS + len(self._partial)
        private_until_bytes += private_until_bytes % 2  # a whole sample
        with self._private_lock:
            self._private_until = max(private_until_bytes, self._private_until or 0)
            span = (self._privacy_start_bytes, private_until_bytes)
            if span[0] < span[1] and span not in self._private_ranges:
                self._private_ranges.append(span)
            # Under the same lock as the end (round 21): a renewal taken meanwhile never clears
            # the request this end makes.
            if renew and self._diarizer_renewable:
                self._speaker_reset = True

    def begin_privacy(self, private_from_bytes: int) -> None:
        """Stamp the exact on edge; discard recovery windows spanning it."""
        with self._private_lock:
            self._privacy_start_bytes = private_from_bytes
        uncertain = self._discard_private_recovery(private_from_bytes, None)
        with self._private_lock:
            self._privacy_uncertain |= uncertain

    def _discard_private_recovery(self, start: int, end: int | None) -> bool:
        """Leave ordered empty barriers, never a private retry or held result.

        No host callbacks or waits under the lifecycle lock. A running decoder may
        own native copies we cannot wipe, so its cancellation also requires full forget.
        """
        active = None
        uncertain = False
        with self._recovery_lock:
            # Detach under the same lock as registration and packet admission.
            # A later window must never be killed by an earlier privacy edge.
            cleanup = self._whisper_worker.interrupt() if self._whisper_worker else None
            self._public_since_bytes = max(self._public_since_bytes, start if end is None else end)
            pending, self._pending_exit = self._pending_exit, None
            spans = self._recovery_privacy_spans
            if end is not None and spans and spans[-1] == [start, None]:
                if start < end:
                    spans[-1][1] = end
                else:
                    spans.pop()  # empty privacy covers no samples
            elif end is None or start < end:
                spans.append([start, end])
            if len(spans) > ASR_PRIVACY_SPANS:
                # Like the publisher's bounded history, conservatively cover the gap.
                spans[0][1] = spans.pop(1)[1]
            packets = (
                *self._waiting,
                *self._recoveries,
                *self._ready,
                self._finalizing,
                self._publishing,
            )
            for packet in {id(p): p for p in packets if p is not None}.values():
                # Warm decoding and public-only recovery also stop at the on
                # edge, even when the last public window ends exactly there.
                abort = (end is None and packet.public_recovery) or (
                    self._whisper_worker is not None
                    and (packet is self._finalizing or (end is None and packet.retry_pending))
                )
                if abort or (
                    (end is None or packet.offset * BYTES_PER_MS < end)
                    and (packet.offset + packet.duration_ms) * BYTES_PER_MS > start
                ):
                    packet.discarded = True
                    packet.retry_pending = False
                    packet.barrier_after = "privacy"
                    packet.release()
                    uncertain |= packet is self._finalizing or packet is self._publishing
                    if self._recovery is not None and self._recovery.packet is packet:
                        active = self._recovery
                        uncertain |= not active.done.is_set()
                        active.cancelled.set()
                        if active.result is not None:
                            active.result.units.clear()
                        active.result = None
                        if active._initial is not None:
                            active._initial.units.clear()
            # Queued retries need no worker; keep the active slot until it is reaped.
            self._recoveries = deque(
                p
                for p in self._recoveries
                if not p.discarded or (self._recovery and p is self._recovery.packet)
            )
        if active is not None:
            # cancel() sees the flag set above; explicitly take this owned child.
            with self._recovery_lock:
                process = active.process
            if process is not None:
                with contextlib.suppress(OSError):
                    process.kill()
        if cleanup is not None:
            cleanup()
        if pending is not None and pending.resolve is not None:
            pending.resolve(None)
        return uncertain

    def _discard_late_private_window_locked(self, packet: _FinalizedWindow) -> None:
        """Cover a result created/admitted after the boundary's queue snapshot.

        Active privacy still permits local exit recognition. Only a crossing on edge
        or an already closed private interval invalidates a newly admitted window.
        """
        left = packet.offset * BYTES_PER_MS
        right = (packet.offset + packet.duration_ms) * BYTES_PER_MS
        if any(
            right > start
            and (
                left < start if end is None else left < end and end > packet.private_cleared_through
            )
            for start, end in self._recovery_privacy_spans
        ):
            packet.discarded = True
            packet.barrier_after = "privacy"
            packet.release()

    def end_privacy(self, private_until_bytes: int) -> tuple[int, str | None]:
        """Silence buffered private audio; audit what actually entered the diarizer.

        Pending pushes are audited without waiting for native code. Unknown predicates
        and unaccountable in-flight decoder copies also require renewal.
        """
        self.reset_speakers(private_until_bytes, renew=False)
        recovery_uncertain = self._discard_private_recovery(
            self._privacy_start_bytes, private_until_bytes
        )
        with self._private_lock:
            count = self._diarizer_private_frames
            # The controller accepts a chunk before the audio thread processes it.
            # Count only finished diarizer pushes and the processor's accounted
            # alignment tail. An accepted chunk still in flight remains uncertified.
            audited_bytes = self._diarizer_audited_bytes + self._buffered_input_bytes
            reason = (
                "private_frames"
                if count
                else "privacy_unknown"
                if (
                    self._privacy_uncertain
                    or recovery_uncertain
                    or self._diarizer_pending
                    or private_until_bytes > audited_bytes
                    or self.config.private is None
                )
                else None
            )
            self._diarizer_private_frames = 0
            self._privacy_uncertain = False
        self.prewarm_whisper(private_until_bytes)
        return count, reason

    def _diarizer_frame(self, frame: bytes, private: bool) -> bytes:
        # Same PCM16 format and byte length: native time never skips a private frame.
        return bytes(len(frame)) if private else frame

    def _private_cutoff(self, pcm: bytes, final: bool = False) -> bytes:
        """Silence only the private intervals in the next audio and buffered prefixes
        (#735 S-1, rounds 18-19). Once the end falls within or before it (or at
        `finish`, `final`), silence those intervals in the
        pre-roll kept between turns and the start of an utterance open across the end, all
        before `pcm` reaches the diarizer, the end-of-turn model or ASR, so no audio heard
        while private is processed with public speech. Silence, not removal, keeps the stream
        offsets. The end is taken under the lock, so a later one set meanwhile is kept."""
        start = self._received_ms * BYTES_PER_MS
        with self._private_lock:
            until = self._private_until
            if until is None:
                return pcm
            if until >= start + len(pcm) and not final:
                # Alignment may leave a whole private frame buffered at the off
                # edge. Silence it now and retain the cutoff for subsequent frames.
                return self._silence_ranges(pcm, start, self._private_ranges)
            self._private_until = None
            ranges, self._private_ranges = self._private_ranges, []
        if self._speaker_reset and self._end_reached_ms is None:
            # The first end not yet renewed for (round 22): a later one never restarts the bound.
            self._end_reached_ms = self._received_ms
        self._settle_held_at_privacy_end()
        first = start - FRAME_BYTES * len(self._pre_roll)
        frames = list(self._pre_roll)
        self._pre_roll.clear()
        for index, frame in enumerate(frames):
            self._pre_roll.append(self._silence_ranges(frame, first + FRAME_BYTES * index, ranges))
        self._utterance[:] = self._silence_ranges(
            self._utterance, self._utterance_start * BYTES_PER_MS, ranges
        )
        self._private_cleared_through = max(
            self._private_cleared_through, max((end for _, end in ranges), default=0)
        )
        return self._silence_ranges(pcm, start, ranges)

    @staticmethod
    def _silence_ranges(pcm, offset: int, ranges: list[tuple[int, int]]) -> bytes:
        result = bytearray(pcm)
        for start, end in ranges:
            left, right = max(0, start - offset), min(len(result), end - offset)
            if left < right:
                result[left:right] = bytes(right - left)
        return bytes(result)

    def _settle_held_at_privacy_end(self) -> None:
        """#242 round 27 (Codex P1): what the merger holds when the privacy end is reached was
        all heard before it. If any of it, the held turn or a bridged backchannel, was heard in
        privacy (`LiveConfig.private`; unknown counts), all of it is discarded, words and
        all, so no speech after the end can be joined to it: a joined turn would overlap the
        privacy span and be dropped whole, losing the first public request. Otherwise it is
        released now, on its own, for the same reason. The end-of-turn judgement of an
        utterance open across the end was made on private audio, so it is made again."""
        self._end_of_turn_asked = self._complete = False
        self._queue_merger_barrier("privacy")

    def _queue_merger_barrier(self, kind: str | _InputStall) -> None:
        """Audio-owner event, ordered after all finalized results heard before it.

        Carry the boundary with delayed recognition so that it also settles any turn
        those results leave held.
        Host callbacks stay outside the lifecycle lock.
        """
        with self._recovery_lock:
            if self.closed:
                return
            if self._waiting:
                tail = self._waiting[-1]
                previous = tail.barrier_after
                if (
                    kind == "privacy"
                    or previous is None
                    or (kind == "flush" and previous != "privacy")
                    or (isinstance(kind, _InputStall) and isinstance(previous, _InputStall))
                ):
                    tail.barrier_after = kind
                return
        self._apply_merger_barrier(kind)

    def _apply_merger_barrier(self, kind: str | _InputStall | None) -> None:
        if kind is None or self.closed:
            return
        if isinstance(kind, _InputStall):
            self._release_stalled_turn(kind)
            return
        if kind == "flush":
            self._merger.flush(reason="flush")
            return
        spans = self._merger.held_spans()
        if not spans:
            return
        if self.config.private is None or any(self._heard_private(*span) for span in spans):
            self._merger.discard()
        else:
            self._merger.flush(reason="privacy")

    def _take_renewal(self) -> bool:
        """Claims a requested renewal once its privacy end is reached (round 21): the request
        and the end are read and the request cleared under one lock, so an end stamped while a
        frame is taken is never lost."""
        with self._private_lock:
            if not self._speaker_reset or self._private_until is not None:
                return False
            self._speaker_reset = False
            return True

    def _renew_diarizer(self) -> None:
        offset = self._received_ms
        self._end_reached_ms = None
        with self._private_lock:
            # Audit from frames handled after the off edge belongs to the old stream too.
            self._diarizer_private_frames = 0
            self._privacy_uncertain = False
        if self._utterance or self._merger.holding or self._waiting:
            # Forced mid-turn (round 21): the old diarizer's labels for it must not cross over.
            self._unlabelled_before_ms = offset
        old, self._diarizer = (
            self._diarizer,
            _OffsetDiarizer(
                _select(self.config.diarizer, lambda value: _Diarizer(value), self.config, "push"),
                offset,
            ),
        )
        with contextlib.suppress(Exception):
            old.close()
        if self.on_speakers_renewed is not None:
            self.on_speakers_renewed()

    def _diarizer_privacy(self, duration_ms: int) -> tuple[bool, bool]:
        # Register before asking a predicate that may wait for the controller lock.
        # An exit racing an unfinished verdict/substitution cannot certify preservation.
        with self._private_lock:
            self._diarizer_pending += 1
        if self.config.private is None:
            return False, False
        try:
            state = self.config.private(self._received_ms, self._received_ms + duration_ms)
            return state is not False, type(state) is not bool
        except Exception:  # noqa: BLE001 - no predicate content escapes
            return True, True

    def _push_diarizer(self, pcm: bytes, private: bool, uncertain: bool) -> None:
        if private:
            end = self._received_ms * BYTES_PER_MS + len(pcm)
            with self._recovery_lock:
                self._public_since_bytes = max(self._public_since_bytes, end)
            if self.asr_coverage is not None:
                self.asr_coverage.exclude_through(end)
        diarizer_pcm = self._diarizer_frame(pcm, private)
        with self._private_lock:
            self._privacy_uncertain |= uncertain
            if private:
                self._diarizer_private_frames += any(diarizer_pcm)
        # Native push can stall. Exit must see it as pending without waiting on it
        # under the controller lock, which Stop needs to set its cancellation flag.
        self._diarizer.push(diarizer_pcm)
        with self._private_lock:
            self._diarizer_pending -= 1
            self._diarizer_audited_bytes += len(pcm)

    def _frame(self, frame: bytes, mask: bytes | None) -> None:
        private, uncertain = self._diarizer_privacy(20)
        if self.config.private is not None:
            if private != self._frame_private:
                # Observe privacy starts as well as ends on the received-audio clock.
                # No frame between toggles means no private audio and no new text.
                self._queue_merger_barrier("privacy")
                self._frame_private = private
        # The mask always describes original samples, before any privacy cutoff.
        prior_quiet = self._vad_quiet_ms
        if mask is None:
            self._vad_quiet_ms = 0
        elif b"\x01" in mask:
            self._vad_quiet_ms = len(mask) - mask.rindex(1) - 1
        else:
            self._vad_quiet_ms += 20
        if self._private_until is not None:
            frame = self._private_cutoff(frame)
        # Renewed only once the privacy end is reached (#242 round 20): the controller counts a
        # chunk before pushing it, so the end can lie ahead, and the fresh diarizer must never
        # be fed a frame heard while private.
        # Forced once the end was reached SPEAKER_RENEWAL_LIMIT_MS ago (round 21).
        if (
            self._speaker_reset
            and (
                (not self._utterance and not self._merger.holding and not self._waiting)
                or (
                    self._end_reached_ms is not None
                    and self._received_ms - self._end_reached_ms >= SPEAKER_RENEWAL_LIMIT_MS
                )
            )
            and self._take_renewal()
        ):
            self._renew_diarizer()
        frame_start = self._received_ms
        startup = False
        if mask is not None and not self._vad_observed_absence:
            first_absent = mask.find(0)
            self._vad_observed_absence = first_absent >= 0
            onset_mask = mask[first_absent + 1 :] if self._vad_observed_absence else b""
            startup = bool(mask[0]) and not any(onset_mask)
        else:
            onset_mask = mask
        if private and self._vad is not None:
            voiced = onset_mask is not None and any(onset_mask)
            if voiced and self._startup_status:
                # A new onset starts the same window it would have without startup ASR.
                self._finalize(self._diarizer.segments(), natural_end=True)
                if self.closed:
                    return
            voiced |= startup
        else:
            # Public ASR, or private status recognition without an active VAD.
            voiced = _frame_rms(frame) >= self.config.energy_threshold
        self._push_diarizer(frame, private, uncertain)
        self._received_ms += 20
        if voiced and not self._utterance:
            self._startup_status = private and self._vad is not None and startup
            pre_roll_ms = 20 * len(self._pre_roll)
            self._voice_start = frame_start
            self._utterance_start = frame_start - pre_roll_ms
            self._utterance.extend(b"".join(self._pre_roll))
            self._pre_roll.clear()
            if (
                private
                and mask is not None
                and not uncertain
                and not self._startup_status
                and prior_quiet + mask.index(1) >= PRIVATE_ONSET_QUIET_MS
            ):
                # Keep the ASR clock aligned, but do not replay an earlier voice
                # from before the verified absence as part of this command.
                self._utterance_vad = bytearray(pre_roll_ms)
                stale_bytes = max(0, pre_roll_ms - prior_quiet) * BYTES_PER_MS
                self._utterance[:stale_bytes] = bytes(stale_bytes)
            if self._merger.holding and not self._waiting:
                # Followed by detected speech, whether or not it yields text (#96).
                self._merger.heard(frame_start)
        if self._utterance or voiced:
            if mask is None or not private or uncertain:
                self._utterance_vad = None
            elif self._utterance_vad is not None:
                self._utterance_vad.extend(mask)
            self._utterance.extend(frame)
            if voiced:
                self._last_voice_ms = self._received_ms
                self._end_of_turn_asked = self._complete = False
            at_cap = self._received_ms - self._utterance_start >= self.config.max_utterance_ms
            ending_pause = self._received_ms - self._last_voice_ms >= self.config.hangover_ms
            if at_cap or ending_pause:
                if at_cap and not ending_pause and not self._complete:
                    self._complete = self._ask_end_of_turn()
                self._finalize(
                    self._diarizer.segments(),
                    complete=self._complete,
                    natural_end=ending_pause or self._complete,
                    close_reason="cap" if at_cap else "hangover",
                )
            elif self._complete or self._ask_end_of_turn():
                self._finalize_when_attributed()
        else:
            self._pre_roll.append(frame)
        if self._merger.holding and not self._waiting:
            self._merger.due(self._received_ms, self._utterance_start if self._utterance else None)

    def release_pending(self) -> None:
        """Flush a held turn at an explicit input boundary such as overrun or budget."""
        if self.closed or self.failed:
            return
        try:
            self._drain_results()
            self._queue_merger_barrier("flush")
        except Exception:
            self.failed = True
            self.close()
            raise

    def input_stalled(self, stalled_ms: int) -> None:
        """Check the held turn after waiting `stalled_ms` for audio, without advancing PCM."""
        if self.closed or self.failed:
            return
        try:
            self._drain_results()
            self._queue_merger_barrier(
                _InputStall(
                    stalled_ms,
                    self._received_ms,
                    self._utterance_start if self._utterance else None,
                )
            )
        except Exception:
            self.failed = True
            self.close()
            raise

    def _release_stalled_turn(self, stall: _InputStall) -> None:
        spans = self._merger.held_spans()
        if not spans:
            return
        hold_ms = self._merger.hold_ms
        emitted = self._counter
        # Recovery may have delayed this barrier while new PCM opened a continuation.
        open_since_ms = stall.open_since_ms
        if self._utterance and (open_since_ms is None or self._utterance_start < open_since_ms):
            open_since_ms = self._utterance_start
        self._merger.due(stall.received_ms, open_since_ms, stalled_ms=stall.stalled_ms)
        if (
            self._merger.holding
            and self._received_ms == stall.received_ms
            and stall.stalled_ms >= self._input_stall_cap_ms
        ):
            # The input can die mid-utterance. Flush the held turn and leave the
            # unfinished audio for the normal input, EOF or cancellation path.
            self._merger.flush(reason="input_stall")
        if self._counter != emitted:
            self._diagnostic(
                "turn_hold released reason=input_stall"
                f" stalled_ms={stall.stalled_ms} hold_ms={hold_ms}",
                span=spans[0],
            )

    def _ask_end_of_turn(self) -> bool:
        """Whether the end-of-turn model judges the current pause the end of the turn."""
        silence = self._received_ms - self._last_voice_ms
        if (
            self._end_of_turn is None
            or self._end_of_turn_asked
            or silence < self.config.end_of_turn_silence_ms
        ):
            return False
        self._end_of_turn_asked = True
        try:
            probability = self._end_of_turn(bytes(self._utterance))
            if type(probability) not in (int, float) or not 0 <= probability <= 1:
                raise ValueError
        except Exception:
            if self.closed:
                raise LiveAudioError("Audio session was stopped") from None
            # A failing model never ends the session: the silence rules take over.
            self._end_of_turn = None
            # Withheld for an utterance heard in privacy too: even its failure is about that speech.
            self._diagnostic(
                "end-of-turn model unavailable; using silence end-of-turn",
                span=(self._utterance_start, self._received_ms),
            )
            return False
        complete = probability >= self.config.end_of_turn_threshold
        # Content-free: a probability and stream timing only, never audio or text.
        self._diagnostic(
            f"end_of_turn p={probability:.3f} silence_ms={silence}"
            f" outcome={'complete' if complete else 'wait'}",
            span=(self._utterance_start, self._received_ms),
        )
        return complete

    def _finalize_when_attributed(self) -> None:
        """Finalize a turn judged complete once its last words can be attributed.

        A streaming diarizer's timeline trails the audio (measured 0.4-1.2 s after speech
        stops), and words past its end would lose their speaker and split the turn. So the
        utterance stays open, unchanged, until the timeline reaches its last voiced audio;
        the hangover still bounds the wait. An utterance-level diarizer labels the whole
        utterance when it is finalized, so it is finalized at once.
        """
        self._complete = True
        timeline = self._diarizer.segments()
        if getattr(self._diarizer, "speaker_provenance", "diarization-timeline") == (
            "diarization-timeline"
        ) and not any(
            # A segment spanning the last voiced audio, not merely one ending after it: a
            # later, disjoint segment says nothing about the words before it.
            isinstance(segment, dict)
            and type(segment.get("start_ms")) is int
            and type(segment.get("end_ms")) is int
            and segment["start_ms"] < self._last_voice_ms <= segment["end_ms"]
            for segment in timeline
        ):
            return
        self._diagnostic(
            f"end_of_turn finalized silence_ms={self._received_ms - self._last_voice_ms}",
            span=(self._utterance_start, self._received_ms),
        )
        self._finalize(timeline, complete=True, natural_end=True, close_reason="smart_turn")

    def _diagnostic(self, message: str, *, span: tuple[int, int] | None = None) -> None:
        """Report `message`; one about the utterance heard over `span` is withheld if that
        audio was heard in privacy mode (`LiveConfig.private`)."""
        if self.config.report is None or (span is not None and self._heard_private(*span)):
            return
        with contextlib.suppress(Exception):
            self.config.report(message)

    def _heard_private(self, start_ms: int, end_ms: int) -> bool:
        private = self.config.private
        if private is None:
            return False
        try:
            return private(start_ms, end_ms) is not False
        except Exception:  # noqa: BLE001 - fail closed: withhold the diagnostic
            return True

    def _exit_voice_span(self, natural_end: bool) -> tuple[int, int] | None:
        """Record the next continuation barrier and qualify this window's acoustic edges."""
        if self._startup_status:
            return None
        offset = self._utterance_start
        continuation = self._continuation_until_ms
        if not natural_end:
            # At a voiced private cut the next frame may already be silent.
            # A continuation starts clipped, but a new VAD-qualified onset
            # after the cut can stand on its own without a continuation window.
            if self._frame_private and self._vad is not None:
                self._continuation_until_ms = (
                    self._received_ms - self._vad_quiet_ms + PRIVATE_ONSET_QUIET_MS
                )
            else:
                self._continuation_until_ms = self._last_voice_ms + self.config.hangover_ms
            return None
        self._continuation_until_ms = 0
        if self._frame_private:
            mask = self._utterance_vad
            if mask is None:
                return None
            span = (mask.index(1), mask.rindex(1) + 1)
        else:
            span = (self._voice_start - offset, self._last_voice_ms - offset)
        if offset + span[0] == 0 or offset + span[0] < continuation:
            return None
        return span

    def _finalize(
        self,
        timeline: list[dict[str, Any]],
        complete: bool = False,
        *,
        natural_end: bool = False,
        close_reason: str = "eof",
    ) -> None:
        self._complete = False
        if not self._utterance:
            return
        _check_timeline(timeline, self._received_ms, self._timeline_limit)
        offset = self._utterance_start
        before = (self.skipped_segments, self.skipped_utterances)
        self._utterances += 1
        with self._recovery_lock:
            if self.closed:
                return
            pcm = bytearray(self._utterance)
            exit_span = self._exit_voice_span(natural_end)
            duration = len(pcm) // BYTES_PER_MS
            provenance = getattr(self._diarizer, "speaker_provenance", "diarization-timeline")
            slack = self.config.edge_attribution_ms if provenance == "diarization-timeline" else 0
            segments, outside_blockers = _window_timeline(
                timeline, offset, offset + duration, slack
            )
            packet = _FinalizedWindow(
                pcm,
                offset,
                self._received_ms,
                self._voice_start,
                self._utterances,
                segments,
                provenance,
                complete,
                [],
                None,
                before,
                duration,
                bool(timeline),
                exit_voice_span=exit_span,
                vad_mask=bytes(self._utterance_vad) if exit_span and self._utterance_vad else None,
                vad_block_ms=self._vad.chunk_ms if self._vad is not None else 0,
                private_cleared_through=self._private_cleared_through,
                outside_blockers=outside_blockers,
                close_reason=close_reason,
                input_bytes=len(pcm),
                last_active_ms=self._last_voice_ms - FRAME_BYTES // BYTES_PER_MS,
                queue_depth=self.config.asr_trace.queue_depth if self.config.asr_trace else 0,
            )
            self._finalizing = packet
            self._discard_late_private_window_locked(packet)
            generation = self._whisper_worker.generation if self._whisper_worker else None
            private = self._whisper_worker is not None and any(
                end is None for _, end in self._recovery_privacy_spans
            )
        if self._whisper_worker is not None:
            # Covers sessions started in Privacy Mode and unknown host predicates.
            private |= self._heard_private(offset, offset + duration)
        try:
            # Preserve the replaceable transcriber's bytes contract. If a boundary
            # races this synchronous/native copy, the audit requires full forget.
            try:
                if packet.discarded:
                    units = []
                elif generation is not None and isinstance(
                    self._transcriber, WhisperCppTranscriber
                ):
                    units = self._transcriber.transcribe(
                        bytes(pcm), self._register_asr, generation=generation
                    )
                else:
                    units = self._transcriber.transcribe(bytes(pcm), self._register_asr)
            except LiveAudioError:
                if self._whisper_worker is None or not packet.discarded:
                    raise
                units = []
            window = getattr(self._transcriber, "_window", None)
            if isinstance(window, _RecognizerWindow):
                self._transcriber._window = None
            else:
                window = None
            with self._recovery_lock:
                if packet.discarded or self.closed:
                    if isinstance(units, list):
                        units.clear()
                    if window is not None:
                        window.units.clear()
                else:
                    packet.units, packet.window = units, window
            if self.closed:
                raise LiveAudioError("Audio session was stopped")
        finally:
            self._asr_process = None
            if private:
                self._whisper_worker.reset(generation=generation)
        if self._startup_status:
            # Preserve the ordinary onset pre-roll for the next run.
            start = max(0, len(self._utterance) - self._pre_roll.maxlen * FRAME_BYTES)
            self._pre_roll.extend(
                bytes(self._utterance[i : i + FRAME_BYTES])
                for i in range(start, len(self._utterance), FRAME_BYTES)
            )
        else:
            self._pre_roll.clear()
        self._startup_status = False
        self._utterance.clear()
        self._utterance_vad = None
        self._drain_results()
        try:
            self._queue_window(packet)
        finally:
            with self._recovery_lock:
                self._finalizing = None

    def _queue_window(self, packet: _FinalizedWindow) -> None:
        private_loss = None
        while True:
            queued = False
            with self._recovery_lock:
                if self.closed:
                    packet.release()
                    return
                self._discard_late_private_window_locked(packet)
                self._recovery_privacy_spans = [
                    span
                    for span in self._recovery_privacy_spans
                    if span[1] is None or span[1] > packet.offset * BYTES_PER_MS
                ]
                # Recompute admission after every host callback. Privacy may have
                # discarded either this packet or the former overflow tail meanwhile.
                overflow = not packet.discarded and bool(
                    self._waiting and self._waiting[-1].overflow
                )
                invalid = (
                    packet.window is not None
                    and not packet.window.units
                    and (packet.window.rejected or packet.window.worker_failed)
                )
                packet.recovery_depth = len(self._recoveries)
                retry = not overflow and invalid and len(self._recoveries) < ASR_RECOVERY_WINDOWS
                if not overflow and not retry and not packet.discarded:
                    held = [entry for entry in self._waiting if not entry.retry_pending]
                    overflow = bool(self._waiting) and (
                        len(held) >= ASR_HELD_WINDOWS
                        or sum(entry.held_bytes() for entry in held)
                        + packet.held_bytes(compacted=invalid)
                        > ASR_HELD_BYTES
                    )
                if overflow and private_loss is not None:
                    packet.private_loss = private_loss
                    self._append_overflow(packet)
                    return
                if not overflow:
                    if invalid and not retry:
                        self._lose_window(packet, reason=5, compact=True)
                    if retry:
                        packet.retry_pending = True
                        self._recoveries.append(packet)
                    if self._waiting or packet.retry_pending:
                        self._waiting.append(packet)
                        queued = True
                    break
            # The privacy callback may take a host lock: never invoke it while holding
            # the lifecycle lock that Stop needs. No queue/window decision survives it.
            private_loss = self._heard_private(packet.offset, packet.offset + packet.duration_ms)
        if queued:
            self._drain_results()
        else:
            self._commit_window(packet)

    def _lose_window(self, packet: _FinalizedWindow, *, reason: int, compact: bool) -> None:
        window = packet.window
        if window is None:
            window = _RecognizerWindow([], {0})
        reasons = list(window.reasons)
        if reason != 5 or not reasons[5]:
            reasons[reason] += 1
        packet.window = replace(window, units=[], gaps={0}, reasons=tuple(reasons))
        packet.units = []
        packet.retry_pending = False
        if compact:
            if isinstance(packet.pcm, bytearray):
                packet.pcm[:] = bytes(len(packet.pcm))
            packet.pcm = bytearray()
            packet.timeline = []
            packet.outside_blockers = ()
            packet.window.spoken_intervals = None
            packet.vad_mask = None
            packet.exit_voice_span = None

    def _append_overflow(self, packet: _FinalizedWindow) -> None:
        self._lose_window(packet, reason=5, compact=True)
        if (
            self._waiting
            and self._waiting[-1].overflow
            and not self._waiting[-1].discarded
            and self._waiting[-1].window is not None
        ):
            gap = self._waiting[-1]
            gap.duration_ms = packet.offset + packet.duration_ms - gap.offset
            gap.through_ms = packet.through_ms
            gap.last_number = packet.number
            gap.loss_count += 1
            gap.private_loss |= packet.private_loss
            gap.window.reasons = tuple(
                a + b for a, b in zip(gap.window.reasons, packet.window.reasons)
            )
            gap.window.segments += packet.window.segments
            gap.window.elapsed_ms += packet.window.elapsed_ms
        else:
            packet.overflow = True
            self._waiting.append(packet)

    def _expire_recovery_locked(self, recovery: _WindowRecovery) -> None:
        packet = recovery.packet
        if packet.retry_pending:
            self._lose_window(packet, reason=4, compact=False)
            packet.window.retried = True
            packet.window.elapsed_ms += max(0, round((time.monotonic() - recovery.started) * 1000))

    def _short_public(self, packet: _FinalizedWindow) -> bool:
        start = packet.offset * BYTES_PER_MS
        return start >= max(self._public_since_bytes, packet.private_cleared_through) and (
            self.asr_coverage is None or self.asr_coverage.public(start, start + packet.input_bytes)
        )

    def _begin_public_recovery(self, packet: _FinalizedWindow) -> bool:
        # The local privacy-exit path may retry, but gets no further decode. Ask the host
        # outside the lifecycle lock, then latch cancellation at any later on edge.
        short = packet.duration_ms < ASR_SPLIT_MIN_MS
        private = self._heard_private(packet.offset, packet.offset + packet.duration_ms)
        if short and not private:
            private = not self._short_public(packet)
        with self._recovery_lock:
            if self.closed or packet.discarded or not packet.retry_pending:
                return False
            # An entire on/off cycle can fit between the host check and this lock.
            private |= any(end is None for _, end in self._recovery_privacy_spans)
            if private or (short and packet.offset * BYTES_PER_MS < self._public_since_bytes):
                if short:
                    packet.private_loss = True
                return False
            packet.public_recovery = True
            return True

    def _start_recovery_locked(self) -> None:
        if self.closed or self._recovery is not None or not self._recoveries:
            return
        recovery = _WindowRecovery(
            self._transcriber.config if self._whisper_worker is not None else self.config,
            self._recoveries[0],
            self._recovery_lock,
            self._recovery_shutdown,
            self._begin_public_recovery,
        )
        self._recovery = recovery
        recovery.start()

    def _drain_results(self, *, wait: bool = False) -> None:
        while True:
            with self._recovery_lock:
                if self.closed:
                    return
                recovery = self._recovery
            if wait and recovery is not None:
                # Only EOF waits. No joins, waits or host callbacks under the lock.
                recovery.done.wait(max(0.0, recovery.expires - time.monotonic()))
            expired = None
            with self._recovery_lock:
                if self.closed:
                    return
                if recovery is not None:
                    if recovery.done.is_set():
                        packet = recovery.packet
                        if packet.retry_pending:
                            if recovery.result is not None:
                                packet.window = recovery.result
                                packet.units = recovery.result.units
                                packet.retry_pending = False
                            else:
                                self._lose_window(packet, reason=4, compact=False)
                        assert self._recoveries[0] is packet
                        self._recoveries.popleft()
                        self._recovery = None
                    elif time.monotonic() >= recovery.expires:
                        self._expire_recovery_locked(recovery)
                        expired = recovery
                self._start_recovery_locked()
                ready = []
                while self._waiting and not self._waiting[0].retry_pending:
                    ready.append(self._waiting.popleft())
                self._ready = ready
                pending = any(packet.retry_pending for packet in self._recoveries)
                active = self._recovery
            if expired is not None:
                expired.cancel()
            for packet in ready:
                self._commit_window(packet)
            with self._recovery_lock:
                self._ready = []
            if not wait or not pending:
                return
            if active.cancelled.is_set() and not active.done.is_set():
                if not active.done.wait(ASR_CLEANUP_SECONDS):
                    raise LiveAudioError("Local recovery worker could not stop")

    def _commit_window(self, packet: _FinalizedWindow) -> None:
        with self._recovery_lock:
            self._publishing = packet
            self._discard_late_private_window_locked(packet)
        try:
            self._publish_window(packet)
            self._apply_merger_barrier(packet.barrier_after)
        finally:
            with self._recovery_lock:
                self._publishing = None
        # Delayed ASR may already have enough audio. Resolve only after the
        # publication callback has released the controller and publisher locks.
        self._advance_private_exit()

    def _exit_anchor_ms(
        self,
        packet: _FinalizedWindow,
        pcm: bytearray,
        word_end: int,
        acoustic_span: tuple[int, int],
    ) -> int:
        """Use the latest supported end, including the final word's audible tail."""
        first, last = acoustic_span
        block_end = last + (-(packet.offset + last) % packet.vad_block_ms)
        anchor = max(word_end, block_end)
        frame_ms = FRAME_BYTES // BYTES_PER_MS
        if first < frame_ms or word_end < frame_ms:
            return anchor
        # Silero can label a sustained part of a word absent. Follow its level
        # across the time stamp until it changes by the ordinary ASR energy gate.
        # The lead-in distinguishes a word's level from unchanged room sound.
        quiet_end = first * BYTES_PER_MS
        end = word_end * BYTES_PER_MS
        background = _frame_rms(pcm[quiet_end - FRAME_BYTES : quiet_end])
        level = _frame_rms(pcm[end - FRAME_BYTES : end])
        tolerance = self.config.energy_threshold
        if level < background + tolerance:
            return anchor
        while end + FRAME_BYTES <= len(pcm):
            following = _frame_rms(pcm[end : end + FRAME_BYTES])
            if abs(following - level) >= tolerance:
                break
            end += FRAME_BYTES
        return max(anchor, end // BYTES_PER_MS)

    def _trace_window(self, packet, window, pcm, units, suppressed):
        trace = self.config.asr_trace
        start = packet.offset * BYTES_PER_MS
        end = start + packet.input_bytes
        if (
            trace is None
            or window is None
            or packet.discarded
            or packet.private_loss
            or packet.loss_count != 1
            or not trace.public(start, end)
        ):
            return
        if not suppressed and units:
            packet.sources = (
                Source(
                    packet.number,
                    start,
                    end,
                    window.contributing_segments,
                    _frame_rms(pcm),
                    window.probability,
                    window.tokens,
                ),
            )
        outcome = (
            "lost"
            if suppressed
            else "empty"
            if not units
            else "salvaged"
            if window.rejected or window.repaired or window.retried
            else "ok"
        )
        mode = "silence" if packet.padded else "same" if window.retried else "none"
        retry = (
            "none"
            if not window.retried
            else "lost"
            if window.split_ms or window.short_segments is not None
            else "failed"
            if window.reasons[4]
            else "empty"
            if not window.retry_segments
            else "lost"
            if suppressed
            else "ok"
        )

        def errors(pairs):
            return ",".join(f"{left:+d}/{right:+d}" for left, right in pairs) or "none"

        detail = window.recovery_summary
        if window.short_segments is not None:
            detail += f" short_offsets_ms={errors(window.short_errors)}"
        for side, pairs in zip(("left", "right"), window.split_errors):
            detail += f" {side}_offsets_ms={errors(pairs)}"
        if window.token_bounds:
            detail += f" token_bounds={window.token_bounds}"

        trace.record(
            start,
            end,
            f"asr_window_trace window_id={packet.number} start_ms={packet.offset}"
            f" end_ms={packet.offset + packet.duration_ms} close={packet.close_reason}"
            f" first_active_ms={packet.voice_start} last_active_ms={packet.last_active_ms}"
            f" complete={int(packet.complete)} outcome={outcome} segments={window.segments}"
            f" rejected={window.rejected} offsets_ms={errors(window.errors)}"
            f" retry_mode={mode} retry_outcome={retry} retry_segments={window.retry_segments}"
            f" retry_offsets_ms={errors(window.retry_errors)}{detail}"
            f" asr_elapsed_ms={window.elapsed_ms}"
            f" queue_depth={packet.queue_depth} recovery_depth={packet.recovery_depth}",
        )

    def _publish_window(self, packet: _FinalizedWindow) -> None:
        # Privacy-off/Stop release the packet under this same lock. Never iterate or
        # slice its shared units outside it; cuts remain valid only while not discarded.
        with self._recovery_lock:
            if self.closed or packet.discarded:
                packet.release()
                return
            pcm, offset, timeline = packet.pcm, packet.offset, packet.timeline
            window, complete, provenance = packet.window, packet.complete, packet.provenance
            checked = _checked_units(packet.units, packet.duration_ms)
            unit_count = len(checked) if checked is not None else 0
            intervals = _covered_exit_intervals(checked, packet)
            spoken_span = (intervals[0].start, intervals[-1].end) if intervals else None
        if window is not None:
            skipped = window.rejected
            self._skipped_segments += skipped
            suppressed = checked is None or (
                not unit_count and bool(window.rejected or window.retried or window.reasons[5])
            )
            self._skipped_utterances += packet.loss_count if suppressed else 0
        else:
            if checked is None:
                self._skipped_utterances += 1
            skipped = self.skipped_segments - packet.before[0]
            suppressed = self.skipped_utterances > packet.before[1]
        if (
            skipped
            or suppressed
            or not spoken_span
            or (window is not None and window.timing_incomplete)
        ):
            # The valid pieces can still be published. No part of this window, or
            # split exit spanning it, can prove what the owner said at the end.
            self._recognition_loss_end_ms = offset + packet.duration_ms
            spoken_span = None
        private = (skipped or suppressed) and (
            packet.private_loss
            or self._heard_private(offset, offset + packet.duration_ms)
            or (
                window is not None
                and window.short_segments is not None
                and not self._short_public(packet)
            )
        )
        if private:
            self._private_skipped_segments += skipped
            self._private_skipped_utterances += packet.loss_count if suppressed else 0
            if packet.public_recovery:
                self._merger.discard()
                with self._recovery_lock:
                    packet.release()
                return
        if self.config.asr_trace is not None and not private:
            self._trace_window(packet, window, pcm, unit_count, suppressed)
        if self._merger.holding:
            self._merger.heard(packet.voice_start)
        if (
            window is not None
            and (window.repaired or window.rejected or window.retried or window.reasons[5])
            and not private
        ):
            outcome = "lost" if suppressed else "redecoded" if window.retried else "salvaged"
            # Fixed tokens and numbers only. The tool's report sink adds `rightyo:` on stderr.
            extent = (
                f" last_window_id={packet.last_number} windows_lost={packet.loss_count}"
                if packet.loss_count > 1
                else ""
            )
            self._diagnostic(
                f"asr_window outcome={outcome} window_id={packet.number}{extent}"
                f" start_ms={offset} end_ms={offset + packet.duration_ms}"
                f" segments={window.segments} retry_segments={window.retry_segments}"
                f" units={unit_count} repaired={window.repaired} rejected={window.rejected}"
                f" reasons={','.join(map(str, window.reasons))}{window.recovery_summary}"
                + (" worker_failed=1" if window.worker_failed else "")
                + f" asr_elapsed_ms={window.elapsed_ms}",
                span=(offset, offset + packet.duration_ms),
            )
        elif (skipped or suppressed) and self.config.report is not None and not private:
            # Content-free: counts only, never recognizer text or timestamps. A failing
            # diagnostic channel never ends the session.
            segments = f"{skipped} recognizer segment(s) with unusable timestamps"
            if suppressed:
                message = (
                    "suppressed 1 utterance with invalid or out-of-order recognizer timestamps"
                )
                message += f" ({segments})" if skipped else ""
            else:
                message = f"skipped {segments}"
            with contextlib.suppress(Exception):
                self.config.report(message + "; the session continues")
        if suppressed:
            # A held turn must not be joined across the suppressed utterance to a later
            # one ("Do not stop." published as "Do stop."): release it on its own now.
            self._merger.flush(reason="loss")
            return
        gaps = window.gaps if window is not None else set()
        cuts = sorted({0, unit_count} | gaps)
        for left, right in zip(cuts, cuts[1:]):
            with self._recovery_lock:
                if self.closed or packet.discarded:
                    return
                units = checked[left:right]
            if left in gaps:
                self._merger.flush(reason="loss")
            self._publish_units(
                units,
                timeline,
                offset,
                pcm,
                provenance,
                number=packet.number,
                timeline_present=packet.timeline_present,
                complete=complete and right == unit_count and right not in gaps,
                packet=packet,
                loss_before=left in gaps,
                loss_after=right in gaps,
                spoken_span=spoken_span,
                intervals=intervals,
            )
        if self.closed or packet.discarded:
            return
        if unit_count in gaps:
            self._merger.flush(reason="loss")
        self._merger.due(packet.through_ms, None)

    def _join_owner_split(self, first, second, timeline, units) -> bool:
        """Repair one verified label change inside an uninterrupted public ASR run."""
        verify = self.config.verify_owner_split
        gap = second["start_ms"] - first["end_ms"]
        if (
            verify is None
            or not self.config.turn_merge_gap_ms
            or not 0 <= gap <= min(ASR_TIMING_JITTER_MS, self.config.turn_merge_gap_ms)
            or first["speaker"] == second["speaker"]
            or first["start_ms"] < self._unlabelled_before_ms
            or self._heard_private(first["start_ms"], second["end_ms"])
            or (
                self.asr_coverage is not None
                and not self.asr_coverage.public(
                    first["start_ms"] * BYTES_PER_MS, second["end_ms"] * BYTES_PER_MS
                )
            )
        ):
            return False
        for piece in (first, second):
            # Require coverage of the entire piece, including between recognizer
            # units. An untranscribed guest or overlap must veto the repair too.
            if (
                piece["speaker"] is None
                or piece["overlap"]
                or piece.get("inferred")
                or piece.get("speaker_conflict")
                or piece["diarized_head"] != len(piece["text"])
                or _attribute(piece["start_ms"], piece["end_ms"], timeline)
                != (piece["speaker"], False)
                or (self.config.turn_break and self.config.turn_break(piece["text"].strip()))
            ):
                return False
        if gap and any(
            s["start_ms"] < second["start_ms"] and s["end_ms"] > first["end_ms"] for s in timeline
        ):
            return False
        # A whitespace-only unit can be absent from both groups. Preserve the
        # recognizer's entire run, trimming only the outer publication padding.
        text = "".join(unit["text"] for unit in units).strip()
        if len(text) > MAX_TEXT_CHARS:
            return False
        spans = ((first["start_ms"], first["end_ms"]), (second["start_ms"], second["end_ms"]))
        try:
            if verify(first["speaker"], second["speaker"], spans) is not True:
                return False
        except Exception:  # Unavailable speaker evidence preserves the original boundary.
            return False
        # A word straddling different strict labels counts once, as inferred.
        head = len(first["text"].strip())
        labels = first["strict_word_labels"]
        tail = second["strict_word_labels"]
        if not text[head].isspace():
            labels[-1] = None
            tail = tail[1:]
        labels.extend(tail)
        # Keep only the first label's diarized head.
        # _labelled_spans below still excludes the other label's audio (#148).
        first["text"] = text
        first["diarized_head"] = head
        first["end_ms"] = second["end_ms"]
        first["inferred"] = True
        return True

    def _publish_units(
        self,
        units: list[dict[str, Any]],
        timeline: list[dict[str, Any]],
        offset: int,
        pcm: bytes,
        provenance: str,
        *,
        number: int,
        timeline_present: bool,
        complete: bool,
        packet: _FinalizedWindow,
        loss_before: bool = False,
        loss_after: bool = False,
        spoken_span: tuple[int, int] | None = None,
        intervals: list[_SpokenInterval] | None = None,
    ) -> None:
        """Attribute one uninterrupted run; neither edge inference nor merging crosses loss."""
        if self.closed or packet.discarded or not units:
            return
        # Segments outside the ASR window are retained only to block edge inference.
        relevant = [
            segment
            for segment in timeline
            if segment["start_ms"] < offset + packet.duration_ms and segment["end_ms"] > offset
        ]
        attributed = []
        for unit in units:
            start, end = unit["start_ms"] + offset, unit["end_ms"] + offset
            attributed.append([unit, start, end, *_attribute(start, end, relevant)])
        run_start, run_end = attributed[0][1], attributed[-1][2]
        # At privacy-off the point itself can be private even when the run is public.
        # Keep private and pre-renewal points out of attribution without splitting a group.
        no_infer = {
            index
            for index, (_, start, end, _, _) in enumerate(attributed)
            if start == end
            and (start < self._unlabelled_before_ms or self._heard_private(start, end))
        }
        # Save full coverage before the coverage and edge passes can assign labels.
        strict = {index for index, entry in enumerate(attributed) if entry[3] is not None}
        coverage = self.config.word_label_coverage
        if coverage and provenance == "diarization-timeline" and not strict:
            # No word has a strict label (#220): let one speaker's coverage label them.
            # Only segments that start inside this utterance (pre-roll included) count: a
            # streaming diarizer switches speaker late, so an earlier speaker's segment can
            # run on over the next person's first word before their own segment arrives.
            # A carried-over segment may still block a label: any other speaker touching
            # the word, carried over or not, leaves it unlabelled.
            own = [segment for segment in relevant if segment["start_ms"] >= offset]
            for index, entry in enumerate(attributed):
                if index in no_infer:
                    continue
                # The overlap flag stays the strict pass's, over every segment.
                start, end = entry[1], entry[2]
                label = _attribute(start, end, own, coverage)[0]
                touching = {
                    "Speaker " + _speaker_label(segment["speaker"])
                    for segment in relevant
                    if segment["start_ms"] < end and segment["end_ms"] > start
                }
                if label is not None and touching == {label}:
                    entry[3] = label
        inferred: set[int] = set()
        point_speakers: dict[int, set[str]] = {}
        if self.config.edge_attribution_ms and provenance == "diarization-timeline":
            # Edge inference may use evidence only inside this uninterrupted run.
            # Outside segments can block a label, but cannot supply one. At a loss,
            # evidence entirely on the other side cannot supply that label itself.
            # Keep strict attribution/overlap checks on the original timeline.
            edges = [
                dict(
                    segment,
                    start_ms=max(run_start, segment["start_ms"]),
                    end_ms=min(run_end, segment["end_ms"]),
                )
                for segment in relevant
                if segment["start_ms"] <= run_end and segment["end_ms"] >= run_start
            ]
            evidence = [
                segment
                for segment in edges
                if (not loss_before or segment["end_ms"] > run_start)
                and (not loss_after or segment["start_ms"] < run_end)
            ]
            slack = self.config.edge_attribution_ms
            blockers = [
                segment
                for segment in timeline
                if segment["start_ms"] <= run_end + slack and segment["end_ms"] >= run_start - slack
            ]
            inferred, point_speakers = _attribute_edges(
                attributed,
                evidence,
                slack,
                blockers=blockers,
                outside_blockers=packet.outside_blockers,
                no_infer=no_infer,
                public=(
                    run_start >= self._unlabelled_before_ms
                    and not self._heard_private(run_start, run_end)
                ),
                breaks_turn=self.config.turn_break,
            )
        if spoken_span is not None and packet.vad_mask is not None:
            # A punctuation or line-separator point can lack a timeline label. Keep its text and
            # original privacy bounds with the private speech it punctuates.
            # An actual speaker division still disqualifies the entire window.
            marks = [
                entry
                for entry in attributed
                if _punctuation(entry[0]["text"]) or entry[0]["text"].isspace()
            ]
            if marks and self._heard_private(offset + spoken_span[0], offset + spoken_span[1]):
                voices = {
                    (speaker, overlap)
                    for unit, _, _, speaker, overlap in attributed
                    if not (_punctuation(unit["text"]) or unit["text"].isspace())
                }
                if len(voices) == 1:
                    voice = voices.pop()
                    for entry in marks:
                        entry[3:] = voice
        groups: list[dict[str, Any]] = []
        for indices in _attribution_groups(attributed):
            _, start, _, speaker, overlap = attributed[indices[0]]
            if speaker is not None and provenance == "diarization-utterance":
                # Per-request labels are namespaced by utterance so that equal labels
                # from independent requests can never be merged into one participant.
                speaker = utterance_scoped_speaker(number, speaker)
            group = {
                "text": "",
                "diarized_head": None,
                "strict_word_labels": [],
                "start_ms": start,
                "end_ms": start,
                "speaker": speaker,
                "overlap": overlap,
            }
            for index in indices:
                unit, _, end, _, _ = attributed[index]
                diarized = index in strict and not overlap and provenance == "diarization-timeline"
                previous, piece = group["text"], unit["text"]
                # Leading whitespace disappears before publication.
                if diarized and (group["diarized_head"] == len(previous) or not previous.strip()):
                    group["diarized_head"] = len(previous) + len(piece)
                # Units can contain several words, or continue a word without whitespace.
                # A split word is strict only if every piece has the same strict label.
                label = speaker if diarized else None
                labels = group["strict_word_labels"]
                count = len(piece.split())
                if count and previous and not previous[-1].isspace() and not piece[0].isspace():
                    if labels[-1] != label:
                        labels[-1] = None
                    count -= 1
                labels.extend([label] * count)
                group["text"] += piece
                group["end_ms"] = max(group["end_ms"], end)
                if index in inferred:
                    # Edge-attributed words make the group's label partly inferred (#137).
                    group["inferred"] = True
                if speaker is None and index in point_speakers:
                    group.setdefault("speaker_conflict", set()).update(point_speakers[index])
            if group["text"].strip():
                if not no_infer.isdisjoint(indices):
                    # Keep the whole group unjoinable as a tail or inferred wake word.
                    group["speaker_conflict"] = True
                groups.append(group)
        if len(groups) > 1:
            # Speaker boundaries divided this recognition window. None of the
            # groups can authenticate the statement without the other words.
            self._recognition_loss_end_ms = offset + packet.duration_ms
            if (
                len(groups) == 2
                and provenance == "diarization-timeline"
                and not loss_before
                and not loss_after
                and self._join_owner_split(*groups, relevant, units)
            ):
                groups.pop()
                spoken_span = None  # Never make a split window eligible for a private exit.
        for index, group in enumerate(groups):
            if self.closed or packet.discarded:
                return
            head = group["diarized_head"]
            # Preserve sentence breaks at the join between private fragments.
            padding = " \t" if spoken_span is not None and packet.vad_mask is not None else None
            leading = len(group["text"]) - len(group["text"].lstrip(padding))
            group["text"] = group["text"].strip(padding)
            group["diarized_head"] = (
                min(len(group["text"]), head - leading)
                if head is not None and head > leading
                else None
            )
            group["speaker_provenance"] = provenance if timeline_present else "unknown"
            if self.config.on_labelled_spans is not None and provenance == "diarization-timeline":
                # Only the label's own, unoverlapped timeline audio (#148); joined turns
                # carry the union of their fragments' pieces (see `TurnMerger`).
                group["labelled_spans"] = (
                    []
                    if group["overlap"]
                    else _labelled_spans(
                        group["speaker"], group["start_ms"], group["end_ms"], relevant
                    )
                )
            # Only the speaker who just paused was judged finished; earlier groups in the
            # utterance were followed by other speech already.
            private_turn = self.config.on_private_turn_audio is not None and self._heard_private(
                group["start_ms"], group["end_ms"]
            )
            # The host predicate can yield to privacy-off, releasing this packet's
            # PCM/units. Drop our attributed snapshot before either publication path.
            with self._recovery_lock:
                if self.closed or packet.discarded:
                    return
                acoustic_span = packet.exit_voice_span
            if private_turn:
                # Privacy wins a continuation tie: discard the held public prefix without
                # publishing it, while keeping only this private sentence's PCM for exit.
                self._merger.discard()
                # ASR can outlive the worker that scored this window.
                if not self._private_exit_available(number):
                    self._recognition_loss_end_ms = offset + packet.duration_ms
                    spoken_span = None
                if len(groups) == 1 and spoken_span is not None:
                    group["start_ms"], group["end_ms"] = (offset + ms for ms in spoken_span)
                    group["acoustic_span_ms"] = tuple(offset + ms for ms in acoustic_span)
                    group["exit_timings"] = tuple(
                        (
                            i.first_char - leading,
                            i.past_char - leading,
                            offset + i.start,
                            offset + i.end,
                        )
                        for i in intervals
                    )
                    # A consumer retaining the turn cannot retain PCM through this
                    # guard or redeem the approval against a different window.
                    processor = weakref.proxy(self)
                    word_end_ms = group["end_ms"]
                    acoustic_end_ms = offset + self._exit_anchor_ms(
                        packet, pcm, spoken_span[1], acoustic_span
                    )
                    group["exit_available"] = lambda: processor._private_exit_available(number)
                    group["defer_exit"] = lambda commit: processor._defer_private_exit(
                        number, word_end_ms, acoustic_end_ms, commit
                    )
                start = (group["start_ms"] - offset) * BYTES_PER_MS
                end = (group["end_ms"] - offset) * BYTES_PER_MS
                self._emit(group, memoryview(pcm)[start:end])
            else:
                if (
                    group["speaker"] is None
                    and not group["overlap"]
                    and group.get("speaker_conflict") is not True
                    and self._merger.wake_prefix(group["text"])
                ):
                    # Partial coverage can leave the prefix unlabelled despite a
                    # different speaker in it or in the pause before the next group.
                    end = group["end_ms"]
                    if index + 1 < len(groups):
                        end = max(end, groups[index + 1]["start_ms"])
                    group.setdefault("speaker_conflict", set()).update(
                        "Speaker " + _speaker_label(segment["speaker"])
                        for segment in relevant
                        if segment["start_ms"] < end and segment["end_ms"] > group["start_ms"]
                    )
                if (
                    self.config.turn_role is not None
                    and self.config.turn_merge_gap_ms
                    and group["speaker_provenance"] == "diarization-timeline"
                    and group["speaker"]
                    and not group["overlap"]
                    and group["start_ms"] >= self._unlabelled_before_ms
                    and not self._heard_private(group["start_ms"], group["end_ms"])
                ):
                    group["role"] = self.config.turn_role(group["speaker"])
                if self.config.asr_trace is not None:
                    group["asr_sources"] = packet.sources
                self._merger.offer(group, complete=complete and index == len(groups) - 1)

    def _emit(self, group: dict[str, Any], private_pcm: memoryview | None = None) -> None:
        """Number and emit one finalized (possibly joined) turn; ids follow emission order."""
        if self.closed:
            return
        self._counter += 1
        gap = group.pop("post_turn_gap", None)
        inferred = group.pop("inferred", False) is True
        spans = group.pop("labelled_spans", None)
        head = group.pop("diarized_head", None)
        sources = group.pop("asr_sources", ())
        attribution = WordAttribution()
        if group["start_ms"] < self._unlabelled_before_ms or self._heard_private(
            group["start_ms"], group["end_ms"]
        ):
            # Under way at a forced renewal (round 21): labelled, wholly or partly, by the old
            # diarizer, or joined to its label, so published unlabelled with no label evidence.
            # Private PCM was replaced by silence: even a stale timeline's owner label
            # cannot authenticate that voice. Full exits use the isolated sentence check.
            sources = ()
            group["speaker"], inferred, spans, head = None, False, None, None
        elif group["speaker"] is not None and group["speaker_provenance"] == "diarization-timeline":
            # Count spoken words only. A punctuation-only token cannot establish standing.
            labels = [
                label
                for label, word in zip(
                    group["strict_word_labels"], group["text"].split(), strict=True
                )
                if any(ch.isalnum() for ch in word)
            ]
            inferred_count = labels.count(None)
            attribution = WordAttribution(
                len(labels) - inferred_count,
                inferred_count,
                frozenset(label for label in labels if label is not None),
            )
        turn = Turn(
            session_id=self.config.session_id,
            utterance_id=f"live-{self._counter}",
            revision=1,
            start_ms=group["start_ms"],
            end_ms=group["end_ms"],
            text=group["text"],
            speaker_id=group["speaker"],
            finalized=True,
            overlap=group["overlap"],
            recognizer_id=self._transcriber.recognizer_id,
            provenance=self.config.provenance,
            speaker_provenance=group["speaker_provenance"],
            word_attribution=attribution,
            enrollment_join=group.get("enrollment_join", False) and group["speaker"] is not None,
            recognition_loss_end_ms=self._recognition_loss_end_ms,
            acoustic_span_ms=group.get("acoustic_span_ms"),
            exit_available=group.get("exit_available"),
            defer_exit=group.get("defer_exit"),
            exit_timings=group.get("exit_timings", ()),
        )
        if gap is not None and self.config.on_post_turn_gap is not None:
            self.config.on_post_turn_gap(turn.utterance_id, gap)
        if inferred and self.config.on_inferred is not None:
            self.config.on_inferred(turn.utterance_id)
        if self.config.on_diarized_head is not None:
            self.config.on_diarized_head(turn.utterance_id, head)
        if spans is not None and self.config.on_labelled_spans is not None:
            self.config.on_labelled_spans(turn.utterance_id, tuple(spans))
        if private_pcm is not None:
            self.config.on_private_turn_audio(turn, private_pcm)
        self.on_turn(turn)
        if sources and not self.closed:
            self.config.asr_trace.turn(
                sources,
                self._counter,
                turn.start_ms,
                turn.end_ms,
                turn.speaker_id is not None,
                group["release"],
            )

    def finish(self) -> None:
        if self.closed:
            return
        try:
            self._drain_frames(final=True)
            # Any privacy end not reached yet is applied here, to the tail and what is buffered.
            pcm = self._private_cutoff(bytes(self._partial), final=True)
            self._partial.clear()
            if pcm:
                # Process actual tail only. Synthetic zero-padding must not enter native history.
                private, uncertain = self._diarizer_privacy(math.ceil(len(pcm) / BYTES_PER_MS))
                self._push_diarizer(pcm, private, uncertain)
                if self._utterance:
                    self._utterance.extend(pcm)
            # Flush only for a pending utterance: nothing else is emitted, and a hosted
            # diarizer must not send audio that no turn will use.
            if self._utterance:
                self._finalize(self._diarizer.finish())
            self._drain_results(wait=True)
            self._cancel_private_exit()  # EOF supplies no further absence evidence.
            self._merger.flush(reason="eof")
        except Exception:
            self.failed = True
            raise
        finally:
            self.close()

    def _register_asr(self, process: subprocess.Popen) -> None:
        with self._recovery_lock:
            stopped = self.closed or (
                self._whisper_worker is not None
                and self._finalizing is not None
                and self._finalizing.discarded
            )
            if not stopped:
                self._asr_process = process
        if stopped:
            _terminate(process)
            raise LiveAudioError("Audio session was stopped")

    def close(self) -> None:
        with self._recovery_lock:
            first = not self.closed
            self.closed = True
            pending, self._pending_exit = self._pending_exit, None
            self._recovery_shutdown.set()
            recovery = self._recovery
            process = self._asr_process if first else None
            self._asr_process = None
            for packet in (
                *self._waiting,
                *self._recoveries,
                *self._ready,
                self._finalizing,
                self._publishing,
            ):
                if packet is None:
                    continue
                packet.release()
            self._waiting.clear()
            self._recoveries.clear()
        # Startup/publication cannot race this snapshot. Native cleanup and worker
        # joins must stay outside the lock needed by registration and the finalizer.
        try:
            try:
                if self._whisper_worker is not None:
                    self._whisper_worker.reset(closing=True)
                if pending is not None and pending.resolve is not None:
                    pending.resolve(None)
            finally:
                if recovery is not None:
                    recovery.cancel()
                    recovery.join()
                if process is not None:
                    _terminate(process)
        finally:
            with self._recovery_lock:
                if recovery is not None and recovery.done.is_set() and self._recovery is recovery:
                    self._recovery = None
            if first:
                self._merger.discard()
                self._partial.clear()
                self._vad_pending.clear()
                self._utterance_vad = None
                self._pre_roll.clear()
                self._utterance.clear()
                self._diarizer.close()


if __name__ == "__main__":
    # `--native-worker LIBRARY MODEL [WINDOW_MS]`: without the window the default applies.
    if len(sys.argv) in (4, 5) and sys.argv[1] == "--native-worker":
        window = _worker_window(sys.argv[4]) if len(sys.argv) == 5 else TIMELINE_WINDOW_MS
        if window is None:
            raise SystemExit(2)
        raise SystemExit(_native_worker(sys.argv[2], sys.argv[3], window))
    raise SystemExit(2)
