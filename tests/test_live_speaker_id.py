"""Shadow live speaker identification (#137 step 4a).

Synthetic data only: audio is an authored tone generated in the test, embeddings come from
stand-in embedders that return controlled vectors, and voiceprints are injected in memory.
No model, microphone, recorded voice or enrollment store is used.
"""

from __future__ import annotations

import io
import json
import math
import shlex
import tempfile
import threading
import time
import unittest
import wave
from argparse import Namespace
from array import array
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from test_edge_attribution import SPEECH, Timeline, Units
from test_turn_merge import fragment

from rightyo.asr_trace import CaptureCoverage
from rightyo.contracts import SpeakerPriority, Turn, WordAttribution
from rightyo.live_audio import (
    FRAME_BYTES,
    LiveAudioError,
    LiveConfig,
    LiveProcessor,
    _labelled_spans,
)
from rightyo.live_speaker_id import EnrolledRoles, LabelState, PcmRing, ShadowSpeakerId, bind
from rightyo.prototype import PrototypeConfig, PrototypeController
from rightyo.speaker_id import SpeakerIdConfig
from rightyo.tool import listen
from rightyo.tool_events import SpeechEvents
from rightyo.turn_merge import TurnMerger

RATE = 16000
MODEL = {"id": "synthetic/stand-in", "revision": "0" * 40, "sha256": "a" * 64}
OTHER_MODEL = {"id": "synthetic/other", "revision": "1" * 40, "sha256": "b" * 64}
PRIVATE_TEXT = "private words that must never reach a log"


def tone(seconds: float, f0: float = 140.0) -> bytes:
    samples = array("h")
    for n in range(int(seconds * RATE)):
        t = n / RATE
        samples.append(int(9000 * math.sin(2 * math.pi * f0 * t)))
    return samples.tobytes()


def unit(*values: float) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]


def turn(
    start_ms, end_ms, speaker="Speaker A", *, provenance="diarization-timeline", overlap=False
):
    return Turn(
        "shadow-test",
        f"live-{start_ms}",
        1,
        start_ms,
        end_ms,
        PRIVATE_TEXT,
        speaker,
        True,
        overlap,
        "fake-local-recognizer",
        "causal-replay",
        provenance,
    )


class ScriptedEmbedder:
    """Returns the next scripted vector per call; can block or fail on demand."""

    def __init__(self, vectors=(), *, fail_on=None, gate=None):
        self.model = dict(MODEL)
        self.vectors = list(vectors)
        self.calls = 0
        self.fail_on = fail_on
        self.gate = gate
        self.closed = False

    def embed(self, pcm: bytes) -> list[float]:
        self.calls += 1
        if self.gate is not None:
            self.gate.wait(5)
        if self.fail_on is not None and self.calls >= self.fail_on:
            raise RuntimeError("synthetic embedder failure /private/path")
        return self.vectors.pop(0) if self.vectors else unit(1, 0, 0)

    def close(self):
        self.closed = True


def settings(**overrides) -> SpeakerIdConfig:
    base = SpeakerIdConfig(Path("/synthetic/python"), Path("/synthetic/model.onnx"), live=True)
    return replace(base, **overrides)


ENTRIES = [
    {"id": "owner", "model": dict(MODEL), "embedding": unit(1, 0, 0)},
    {"id": "guest", "model": dict(MODEL), "embedding": unit(0, 1, 0)},
    # Another model's voiceprint is never compared, even if it would match.
    {"id": "stale", "model": dict(OTHER_MODEL), "embedding": unit(0, 0, 1)},
]


WHOLE = object()  # `Harness.speak`: the turn's whole span is labelled


class Harness:
    def __init__(self, embedder, *, config=None, entries=ENTRIES, queue_size=4, ring_ms=60000):
        self.lines: list[str] = []
        self.embedder = embedder
        self.shadow = ShadowSpeakerId(
            config or settings(),
            report=self.lines.append,
            embedder_factory=lambda _settings: self._make(),
            entries=lambda _settings: [dict(entry) for entry in entries],
            queue_size=queue_size,
            ring_ms=ring_ms,
        )
        self.received_ms = 0

    def _make(self):
        if isinstance(self.embedder, Exception):
            raise self.embedder
        return self.embedder

    def speak(self, seconds, speaker="Speaker A", *, spans=WHOLE, inferred=False, **options):
        """Feed `seconds` of tone and offer it as one finalized turn.

        By default the whole span is the label's own timeline audio (#148).
        """
        start = self.received_ms
        pcm = tone(seconds)
        self.shadow.audio(pcm)
        self.received_ms += len(pcm) // 32
        if spans is WHOLE:
            spans = ((start, self.received_ms),)
        self.shadow.turn(
            turn(start, self.received_ms, speaker, **options), inferred=inferred, spans=spans
        )

    def notes(self):
        return [line for line in self.lines if line.startswith("speaker_id label=")]

    @staticmethod
    def fields(line):
        """Every note is `key=value` pairs after its prefix, parseable with shlex."""
        words = shlex.split(line)
        if words[0] != "speaker_id":
            raise AssertionError("not a speaker_id note")
        return dict(word.split("=", 1) for word in words[1:] if "=" in word)


def wait_for(condition, timeout=3.0):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.005)
    if not condition():
        raise AssertionError("condition not reached")


class RingTests(unittest.TestCase):
    def test_spans_are_addressed_by_stream_time_and_clipped_when_evicted(self):
        ring = PcmRing(max_ms=1000)
        for second in range(3):
            ring.append(bytes([second + 1]) * 32000)
        self.assertEqual(len(ring._buffer), 32000)  # bounded to one second
        pcm, clipped = ring.span(2000, 2500)
        self.assertEqual((len(pcm), clipped), (16000, False))
        self.assertEqual(set(pcm), {3})
        pcm, clipped = ring.span(1500, 2500)  # the first half was evicted
        self.assertEqual((len(pcm), clipped), (16000, True))
        self.assertEqual(ring.span(0, 1000), (b"", True))
        ring.clear()
        self.assertEqual(len(ring._buffer), 0)


class AccumulationTests(unittest.TestCase):
    def test_duration_weighted_mean_of_unit_vectors_is_renormalised(self):
        state = LabelState()
        state.add(unit(1, 0), 1.0)
        mean = state.add(unit(0, 1), 3.0)
        self.assertEqual(state.seconds, 4.0)
        self.assertEqual(state.turns, 2)
        for got, want in zip(mean, unit(1, 3)):
            self.assertAlmostEqual(got, want)

    def test_binding_needs_the_threshold_and_minimum_seconds(self):
        config = settings(bind_threshold=0.6, tentative_threshold=0.45, bind_min_seconds=3.0)
        state = LabelState(seconds=2.0)
        bind(state, {"owner": 0.9, "guest": 0.1}, config)
        self.assertEqual((state.state, state.identity), ("tentative", "owner"))
        state.seconds = 3.0
        bind(state, {"owner": 0.9, "guest": 0.1}, config)
        self.assertEqual((state.state, state.identity, state.score), ("bound", "owner", 0.9))
        fresh = LabelState(seconds=10.0)
        bind(fresh, {"owner": 0.5, "guest": 0.2}, config)
        self.assertEqual(fresh.state, "tentative")
        bind(fresh, {"owner": 0.3, "guest": 0.44}, config)
        self.assertEqual((fresh.state, fresh.identity), ("unknown", "guest"))

    def test_a_bound_label_stays_bound_until_below_the_tentative_threshold(self):
        config = settings(bind_threshold=0.6, tentative_threshold=0.45)
        state = LabelState(seconds=5.0)
        bind(state, {"owner": 0.7, "guest": 0.1}, config)
        self.assertEqual(state.state, "bound")
        # Between the thresholds, and even when another voice now scores higher.
        bind(state, {"owner": 0.5, "guest": 0.55}, config)
        self.assertEqual((state.state, state.identity, state.score), ("bound", "owner", 0.5))
        bind(state, {"owner": 0.44, "guest": 0.3}, config)
        self.assertEqual((state.state, state.identity), ("unknown", "owner"))
        bind(state, {"owner": 0.5, "guest": 0.3}, config)
        self.assertEqual(state.state, "tentative")  # rebinding needs the bind threshold


class ShadowTests(unittest.TestCase):
    def run_shadow(self, harness, *turns):
        harness.shadow.start()
        for seconds, speaker in turns:
            harness.speak(seconds, speaker)
        harness.shadow.close(drain=True)
        return harness.notes()

    def test_turns_accumulate_per_label_and_bind_after_enough_speech(self):
        embedder = ScriptedEmbedder([unit(1, 0.2, 0), unit(0, 1, 0), unit(1, 0.1, 0)])
        harness = Harness(embedder)
        notes = self.run_shadow(harness, (2.0, "Speaker A"), (2.0, "Speaker B"), (2.0, "Speaker A"))
        fields = [Harness.fields(line) for line in notes]
        self.assertEqual([f["label"] for f in fields], ["Speaker A", "Speaker B", "Speaker A"])
        # Two seconds is below the 3 s minimum: tentative, then bound at 4 s.
        self.assertEqual([f["state"] for f in fields], ["tentative", "tentative", "bound"])
        self.assertEqual([f["id"] for f in fields], ["owner", "guest", "owner"])
        self.assertEqual(fields[0]["turn_ms"], "2000")
        self.assertEqual(fields[2]["acc_s"], "4.0")
        expected = unit(*[a + b for a, b in zip(unit(1, 0.2, 0), unit(1, 0.1, 0))])[0]
        self.assertEqual(fields[2]["acc_score"], f"{expected:.3f}")
        self.assertEqual(fields[2]["turn_score"], f"{unit(1, 0.1, 0)[0]:.3f}")
        self.assertIn("speaker_id start enrolled=2", harness.lines)
        self.assertIn(
            'speaker_id final label="Speaker A" turns=2 acc_score='
            f"{expected:.3f} acc_s=4.0 state=bound id=owner",
            harness.lines,
        )
        self.assertTrue(embedder.closed)

    def test_forget_drops_every_binding_and_the_owner_binds_again(self):
        # #291: a fallback renewal forgets labels, then enrollment can bind on the
        # first above-bar public turn without accumulating `bind_min_seconds`.
        embedder = ScriptedEmbedder(
            [unit(1, 0.2, 0), unit(1, 0.1, 0), unit(1, 0.2, 0), unit(1, 0.1, 0)]
        )
        harness = Harness(embedder)
        harness.shadow.start()
        harness.speak(2.0)
        harness.speak(2.0)
        wait_for(lambda: harness.shadow.binding("Speaker A") == ("bound", "owner"))
        harness.shadow.forget()
        self.assertIsNone(harness.shadow.binding("Speaker A"))
        self.assertEqual(harness.shadow._bound_ids, set())
        harness.speak(2.0)
        wait_for(lambda: harness.shadow.scored == 3)
        self.assertEqual(harness.shadow.binding("Speaker A"), ("bound", "owner"))
        harness.speak(2.0)
        wait_for(lambda: harness.shadow.binding("Speaker A") == ("bound", "owner"))
        harness.shadow.close(drain=True)

    def accumulated_sequence(self, scores, *, renewed, seconds=2.0):
        vectors = [unit(score, 0, math.sqrt(1 - score * score)) for score in scores]
        harness = Harness(ScriptedEmbedder(vectors), entries=ENTRIES[:1])
        harness.shadow.start()
        try:
            if renewed:
                harness.shadow.forget()
            for count in range(1, len(scores) + 1):
                harness.speak(seconds)
                wait_for(lambda: harness.shadow.scored == count)
        finally:
            harness.shadow.close(drain=True)
        return harness, [Harness.fields(line) for line in harness.notes()]

    def test_fresh_post_renewal_label_rebinds_at_the_bind_threshold(self):
        for score in (0.60, 0.75):
            with self.subTest(score=score):
                harness, notes = self.accumulated_sequence([score], renewed=True)
                self.assertEqual(harness.shadow.binding("Speaker A"), ("bound", "owner"))
                self.assertEqual(notes[0]["acc_score"], f"{score:.3f}")
                self.assertLess(harness.shadow._labels["Speaker A"].seconds, 3.0)

    def test_post_renewal_rebind_needs_accumulated_evidence(self):
        scores = [0.30, 0.30, 0.30, 0.75]
        baseline, before = self.accumulated_sequence(scores, renewed=False)
        harness, after = self.accumulated_sequence(scores, renewed=True)
        state = harness.shadow._labels["Speaker A"]
        self.assertLess(state.scores["owner"], 0.45)
        self.assertEqual(state.state, "unknown")
        self.assertEqual(state.state, baseline.shadow._labels["Speaker A"].state)
        self.assertEqual([n["state"] for n in after], [n["state"] for n in before])
        self.assertEqual(harness.shadow._bound_ids, set())

    def test_mixed_post_renewal_label_keeps_epoch_zero_accumulated_evidence(self):
        scores = [0.30, 0.75] * 4
        _, before = self.accumulated_sequence(scores, renewed=False)
        harness, after = self.accumulated_sequence(scores, renewed=True)
        self.assertEqual([n["state"] for n in after], [n["state"] for n in before])
        self.assertEqual(after[-1]["state"], "tentative")
        self.assertEqual(harness.shadow._bound_ids, set())

    def test_post_renewal_rebind_diagnostic_reports_accumulated_evidence(self):
        harness, notes = self.accumulated_sequence([0.50, 0.75], renewed=True, seconds=1.2)
        state = harness.shadow._labels["Speaker A"]
        self.assertEqual(state.state, "bound")
        self.assertLess(state.seconds, harness.shadow.settings.bind_min_seconds)
        self.assertAlmostEqual(state.score, state.scores["owner"])
        self.assertEqual(notes[-1]["acc_score"], f"{state.scores['owner']:.3f}")
        self.assertNotEqual(notes[-1]["acc_score"], notes[-1]["turn_score"])

    def test_forget_restarts_the_owner_voice_evidence(self):
        # #242 round 18: seconds scored before the forget, kept without the owner binding
        # they produced, would soon report the recognised owner as unrecognised.
        embedder = ScriptedEmbedder([unit(1, 0.2, 0), unit(1, 0.1, 0)])
        harness = Harness(embedder)
        harness.shadow.start()
        harness.speak(2.0)
        harness.speak(2.0)
        wait_for(lambda: harness.shadow.binding("Speaker A") == ("bound", "owner"))
        self.assertEqual(harness.shadow.owner_evidence(("owner",)), (True, True, 4.0))
        harness.shadow.forget()
        self.assertEqual(harness.shadow.owner_evidence(("owner",)), (True, False, 0.0))
        harness.shadow.close(drain=True)

    def test_owner_evidence_reads_seconds_and_bindings_together(self):
        # #242 round 19: read under the epoch lock, so a `forget` landing between the two reads
        # never pairs the old seconds with the emptied bindings.
        embedder = ScriptedEmbedder([unit(1, 0.2, 0), unit(1, 0.1, 0)])
        harness = Harness(embedder)
        harness.shadow.start()
        harness.speak(2.0)
        harness.speak(2.0)
        wait_for(lambda: harness.shadow.binding("Speaker A") == ("bound", "owner"))
        results = []
        with harness.shadow._epoch_lock:
            reader = threading.Thread(
                target=lambda: results.append(harness.shadow.owner_evidence(("owner",)))
            )
            reader.start()
            reader.join(0.2)
            self.assertTrue(reader.is_alive())
            # What `forget` writes under the same lock.
            harness.shadow._bound_ids = set()
            harness.shadow.scored_seconds = 0.0
        reader.join(5)
        self.assertEqual(results, [(True, False, 0.0)])
        harness.shadow.close(drain=True)

    def test_a_binding_made_while_the_renewal_waited_is_gone_after_it(self):
        # #242 round 14 keys: the off edge forgets; a public turn finalized before the diarizer
        # renews binds the old "Speaker A"; the renewal forgets again, so a new voice given that
        # label never inherits the owner.
        embedder = ScriptedEmbedder([unit(1, 0.2, 0), unit(1, 0.1, 0)])
        harness = Harness(embedder)
        harness.shadow.start()
        harness.shadow.forget()  # the off edge
        harness.speak(2.0)
        harness.speak(2.0)
        wait_for(lambda: harness.shadow.binding("Speaker A") == ("bound", "owner"))
        harness.shadow.forget()  # the fresh diarizer takes over
        self.assertIsNone(harness.shadow.binding("Speaker A"))
        harness.shadow.close(drain=True)

    def test_a_turn_queued_before_forget_never_commits(self):
        embedder = ScriptedEmbedder([unit(1, 0.2, 0)])
        harness = Harness(embedder)
        harness.speak(2.0)  # queued (epoch 0); the worker is not started yet
        harness.shadow.forget()
        harness.shadow.start()
        harness.shadow.close(drain=True)
        self.assertIsNone(harness.shadow.binding("Speaker A"))
        self.assertEqual(harness.shadow.scored, 0)

    def test_short_overlapping_and_unlabelled_turns_are_not_scored(self):
        embedder = ScriptedEmbedder()
        harness = Harness(embedder)
        harness.shadow.start()
        harness.speak(0.6)  # below min_turn_seconds
        harness.speak(2.0, overlap=True)
        harness.speak(2.0, "u1 Speaker A", provenance="diarization-utterance")
        harness.speak(2.0, speaker=None, provenance="unknown")
        harness.shadow.close(drain=True)
        self.assertEqual(harness.notes(), [])
        self.assertEqual(embedder.calls, 0)
        self.assertIn(
            "speaker_id summary offered=2 scored=0 short=1 overlap=1 dropped=0 clipped=0"
            " inferred=0 unsegmented=0 labelled_ms=600",
            harness.lines,
        )

    def test_no_matching_voiceprint_switches_shadow_off(self):
        harness = Harness(ScriptedEmbedder(), entries=ENTRIES[2:])
        harness.shadow.start()
        wait_for(lambda: not harness.shadow.active)
        harness.speak(2.0)
        harness.shadow.close()
        self.assertIn(
            "speaker_id live: no voiceprint enrolled with this model; shadow off", harness.lines
        )
        self.assertEqual(harness.notes(), [])

    def test_worker_failure_is_reported_once_and_disables_cleanly(self):
        embedder = ScriptedEmbedder(fail_on=2)
        harness = Harness(embedder)
        harness.shadow.start()
        harness.speak(2.0)
        harness.speak(2.0)
        wait_for(lambda: not harness.shadow.active)
        harness.speak(2.0)  # ignored without error
        harness.shadow.close(drain=True)
        failures = [line for line in harness.lines if "unavailable" in line]
        self.assertEqual(
            failures, ["speaker_id unavailable; shadow identification off for this session"]
        )
        self.assertEqual(len(harness.notes()), 1)
        self.assertEqual(embedder.calls, 2)
        self.assertTrue(embedder.closed)
        self.assertNotIn("/private/path", "\n".join(harness.lines))

    def test_worker_failure_preserves_completed_presence_scores(self):
        harness = Harness(
            ScriptedEmbedder([unit(0, 1, 0)] * 2, fail_on=3), config=settings(roles=True)
        )
        harness.shadow.start()
        self.addCleanup(harness.shadow.close)
        harness.speak(1.5)
        harness.speak(1.5, "Speaker B")
        harness.speak(1.5, "Speaker C")
        wait_for(lambda: not harness.shadow.active)
        self.assertEqual(harness.shadow.scored, 2)
        self.assertIs(harness.shadow.take_presence_score("Speaker A", "live-0", ("owner",)), True)
        self.assertIsNone(harness.shadow.take_presence_score("Speaker C", "live-3000", ("owner",)))
        harness.shadow.forget()
        self.assertIsNone(harness.shadow.take_presence_score("Speaker B", "live-1500", ("owner",)))

    def test_a_model_that_cannot_start_disables_cleanly(self):
        harness = Harness(RuntimeError("synthetic start failure"))
        harness.shadow.start()
        wait_for(lambda: not harness.shadow.active)
        harness.speak(2.0)
        harness.shadow.close()
        self.assertIn(
            "speaker_id unavailable; shadow identification off for this session", harness.lines
        )

    def test_backpressure_drops_and_counts_turns_without_blocking(self):
        gate = threading.Event()
        embedder = ScriptedEmbedder(gate=gate)
        harness = Harness(embedder, queue_size=1)
        harness.shadow.start()
        wait_for(lambda: any("speaker_id start" in line for line in harness.lines))
        started = time.monotonic()
        harness.speak(2.0)
        wait_for(lambda: embedder.calls == 1)  # the worker is now blocked in embed
        for _ in range(4):
            harness.speak(2.0)
        self.assertLess(time.monotonic() - started, 2.0)  # the audio side never waited
        self.assertEqual(harness.shadow.dropped, 3)
        gate.set()
        harness.shadow.close(drain=True)
        self.assertEqual(
            [line for line in harness.lines if "busy" in line],
            ["speaker_id worker busy; dropping turns (counted)"],
        )
        self.assertEqual(len(harness.notes()), 2)
        self.assertIn("dropped=3", harness.lines[-1])

    def test_turns_older_than_the_ring_are_counted_as_clipped(self):
        harness = Harness(ScriptedEmbedder(), ring_ms=800)
        harness.shadow.start()
        harness.speak(2.0)
        harness.shadow.close(drain=True)
        self.assertIn("clipped=1", harness.lines[-1])
        self.assertIn("short=1", harness.lines[-1])  # 0.8 s left: below the minimum

    def test_notes_carry_labels_identifiers_and_numbers_only(self):
        harness = Harness(ScriptedEmbedder([unit(1, 0.3, 0)] * 3))
        self.run_shadow(harness, (2.0, "Speaker A"), (2.0, "Speaker A"))
        log = "\n".join(harness.lines)
        self.assertNotIn(PRIVATE_TEXT, log)
        self.assertNotIn("/", log)
        self.assertNotIn("synthetic", log)  # neither model ids nor paths
        allowed = {
            "turn_ms",
            "labelled_ms",
            "speech_ms",
            "turn_score",
            "acc_score",
            "acc_s",
            "state",
            "id",
            "bind",
        }
        for line in harness.notes():
            self.assertIn(' label="Speaker A" ', line)
            fields = Harness.fields(line)
            self.assertEqual(set(fields) - {"label"}, allowed)
            for name in ("turn_ms", "labelled_ms", "speech_ms", "turn_score", "acc_score", "acc_s"):
                float(fields[name])

    def test_a_failure_mid_update_keeps_the_label_and_the_closing_lines(self):
        # Opposite unit vectors with equal weight leave a zero mean: normalising fails.
        embedder = ScriptedEmbedder([unit(1, 0, 0), unit(-1, 0, 0)])
        harness = Harness(embedder)
        harness.shadow.start()
        harness.speak(2.0)
        harness.speak(2.0)
        wait_for(lambda: not harness.shadow.active)
        harness.shadow.close(drain=True)
        state = harness.shadow._labels["Speaker A"]
        self.assertEqual((state.turns, state.seconds), (1, 2.0))  # the failed turn left no trace
        self.assertTrue(harness.lines[-2].startswith('speaker_id final label="Speaker A" turns=1'))
        self.assertTrue(harness.lines[-1].startswith("speaker_id summary offered=2 scored=1"))

    def test_closing_lines_print_even_for_a_label_without_a_score(self):
        harness = Harness(ScriptedEmbedder())
        harness.shadow.offered = 1
        harness.shadow._labels["Speaker B"] = LabelState()
        harness.shadow.close()
        self.assertEqual(
            harness.lines[-2:],
            [
                'speaker_id final label="Speaker B" turns=0 acc_score=- acc_s=0.0'
                " state=unknown id=-",
                "speaker_id summary offered=1 scored=0 short=0 overlap=0 dropped=0 clipped=0"
                " inferred=0 unsegmented=0 labelled_ms=0",
            ],
        )
        self.assertEqual(Harness.fields(harness.lines[-2])["label"], "Speaker B")

    def test_a_failing_report_channel_changes_nothing(self):
        def broken(_message):
            raise OSError("closed stderr")

        embedder = ScriptedEmbedder()
        shadow = ShadowSpeakerId(
            settings(),
            report=broken,
            embedder_factory=lambda _settings: embedder,
            entries=lambda _settings: ENTRIES,
        )
        shadow.start()
        shadow.audio(tone(2.0))
        shadow.turn(turn(0, 2000), spans=((0, 2000),))
        shadow.close(drain=True)
        self.assertEqual(shadow.scored, 1)
        self.assertEqual(shadow._labels["Speaker A"].turns, 1)


OWNER_F0, GUEST_F0 = 400.0, 140.0


class ToneEmbedder:
    """Keyed on audio content: each 20 ms frame is the owner's tone or the guest's.

    The embedding is the frame-weighted mix of the owner's and guest's voiceprints, so any
    owner audio in a guest label's evidence moves it toward `owner`. Counts every frame it
    was shown, by voice.
    """

    def __init__(self):
        self.model = dict(MODEL)
        self.calls = 0
        self.frames = {"owner": 0, "guest": 0}
        self.closed = False

    def embed(self, pcm: bytes) -> list[float]:
        self.calls += 1
        samples = array("h")
        samples.frombytes(pcm)
        mix = {"owner": 0, "guest": 0}
        for index in range(0, len(samples) - 319, 320):
            frame = samples[index : index + 320]
            crossings = sum((a < 0) != (b < 0) for a, b in zip(frame, frame[1:]))
            # 140 Hz crosses zero about 6 times in 20 ms; 400 Hz about 16 times.
            mix["owner" if crossings > 10 else "guest"] += 1
        for voice, count in mix.items():
            self.frames[voice] += count
        return unit(mix["owner"], mix["guest"], 0)

    def close(self):
        self.closed = True


class OwnerSplitTests(unittest.TestCase):
    spans = ((0, 1800), (1800, 3400))

    def identifier(self, embedder, **options):
        shadow = Harness(embedder, config=settings(roles=True, **options)).shadow
        self.addCleanup(shadow.close)
        shadow.start()
        shadow.audio(tone(3.4))
        return shadow

    def test_both_pieces_need_clear_independent_matches(self):
        owner, guest, ambiguous = unit(1, 0, 0), unit(0, 1, 0), unit(1, 1, 0)
        embedder = ScriptedEmbedder([guest, owner, ambiguous, owner, guest, owner, owner])
        shadow = self.identifier(embedder)
        for expected in (False, False, False, True):
            self.assertIs(shadow.matches_owner_pieces("owner", self.spans), expected)
        self.assertEqual(embedder.calls, 7)
        self.assertEqual((shadow.offered, shadow.scored, shadow._labels), (0, 0, {}))

    def test_missing_short_or_failed_audio_preserves_boundary(self):
        shadow = self.identifier(ScriptedEmbedder())
        for end in (2200, 3600):
            self.assertFalse(shadow.matches_owner_pieces("owner", ((0, 1800), (1800, end))))
        failed = self.identifier(ScriptedEmbedder(fail_on=2))
        self.assertFalse(failed.matches_owner_pieces("owner", self.spans))
        self.assertTrue(failed.active)

    def test_guest_window_in_a_long_continuation_vetoes_the_join(self):
        owner, guest = unit(1, 0, 0), unit(0, 1, 0)
        shadow = self.identifier(ScriptedEmbedder([owner, owner, owner, guest]))
        shadow.audio(tone(4.4))
        self.assertFalse(shadow.matches_owner_pieces("owner", ((0, 1800), (1800, 7800))))

    def test_privacy_capture_exclusion_and_playback_veto_the_switch(self):
        events = SpeechEvents()
        events.start("shadow-test", duck=True)
        current = turn(0, 3400)
        epoch = events.owner_split_epoch(current)
        self.assertIsNotNone(epoch)
        events._playbacks.append((1700, 1800))
        self.assertIsNone(events.owner_split_epoch(current))
        events._playbacks.clear()
        events.duck(True, now_ms=0)
        self.assertIsNone(events.owner_split_epoch(current))
        events.duck(False, now_ms=0)
        self.assertIsNot(events.owner_split_epoch(current), epoch)
        events.exclude_voiceprint_audio(1800 * 32, 1900 * 32)
        self.assertIsNone(events.owner_split_epoch(current))

    def test_stricter_single_turn_settings_apply_to_the_probe(self):
        shadow = self.identifier(
            ScriptedEmbedder([unit(0.8, 0, 0.6)]), single_turn_bind_threshold=0.9
        )
        self.assertFalse(shadow.matches_owner_pieces("owner", self.spans))
        short = self.identifier(
            ScriptedEmbedder(), single_turn_bind_threshold=0.9, single_turn_bind_min_seconds=1.7
        )
        self.assertFalse(short.matches_owner_pieces("owner", self.spans))

    def test_forget_during_a_match_invalidates_the_split(self):
        embedder = ScriptedEmbedder()
        shadow = self.identifier(embedder)
        shadow._labels["Speaker E"] = LabelState(state="bound", identity="owner")
        roles = EnrolledRoles(SpeakerPriority(owners=("owner",)))
        roles.source = shadow

        def reset(_pcm):
            shadow.forget()
            return unit(1, 0, 0)

        with patch.object(embedder, "embed", side_effect=reset):
            self.assertFalse(roles.verify_owner_split("Speaker E", "Speaker A", self.spans))
        self.assertGreater(shadow.epoch, 0)


class OwnerRefusalReasonTests(unittest.TestCase):
    def test_reasons_are_read_only_and_enrolled_owner_stays_boolean(self):
        roles = EnrolledRoles(SpeakerPriority(owners=("owner-0",)))
        for binding, current, allowed, reason in (
            (("bound", "owner-0"), turn(0, 1), True, "not_owner"),
            (("bound", "guest-0"), turn(0, 1), False, "not_owner"),
            (None, turn(0, 1), False, "unbound"),
            (("tentative", "owner-0"), turn(0, 1), False, "unbound"),
            (("unknown", None), turn(0, 1), False, "unbound"),
            (("bound", "owner-0"), turn(0, 1, None), False, "unlabelled"),
            (("bound", "owner-0"), turn(0, 1, overlap=True), False, "unlabelled"),
            (("bound", "owner-0"), turn(0, 1, provenance="unknown"), False, "unlabelled"),
        ):
            with self.subTest(binding=binding, speaker=current.speaker_id, reason=reason):
                source = MagicMock()
                source.binding.return_value = binding
                roles.source = source
                before = roles._resolved, roles._spans
                self.assertIs(roles.enrolled_owner(current), allowed)
                self.assertEqual(roles.enrolled_owner_refusal_reason(current), reason)
                self.assertIs(roles.enrolled_owner(current), allowed)
                self.assertEqual((roles._resolved, roles._spans), before)
                self.assertEqual(source.binding.return_value, binding)
        # A configured session label is never a bound owner identity.
        roles = EnrolledRoles(SpeakerPriority(owners=("Speaker A",)))
        self.assertIs(roles.enrolled_owner(turn(0, 1)), False)
        self.assertEqual(roles.enrolled_owner_refusal_reason(turn(0, 1)), "unbound")
        # A diagnostic failure remains content free and cannot change the boolean.
        with patch.object(roles, "_lookup", side_effect=RuntimeError(PRIVATE_TEXT)):
            self.assertIs(roles.enrolled_owner(turn(0, 1)), False)
            self.assertEqual(roles.enrolled_owner_refusal_reason(turn(0, 1)), "error")


class EntryCheckTests(unittest.TestCase):
    """The privacy-entry voice check (hailing-station #735, rightyo#250): a turn's own-label
    pieces and its inferred remainder, each scored on its own against the owner's voiceprint;
    any failure refuses."""

    def shadow(self, **overrides):
        lines: list[str] = []
        ring_ms = overrides.pop("ring_ms", 60000)
        shadow = ShadowSpeakerId(
            settings(**overrides),
            report=lines.append,
            embedder_factory=lambda _settings: ToneEmbedder(),
            entries=lambda _settings: [dict(entry) for entry in ENTRIES],
            ring_ms=ring_ms,
        )
        shadow.start()
        self.addCleanup(shadow.close)
        return shadow, lines

    def roles(self, shadow):
        roles = EnrolledRoles(SpeakerPriority.from_dict({"owner": ["owner"]}))
        roles.source = shadow
        return roles

    def entry(self, roles, start, end, spans):
        current = turn(start, end)
        roles.note_spans(current.utterance_id, spans)
        return roles.entry_voice(current)

    def test_the_owners_own_pieces_pass_and_a_guests_do_not(self):
        shadow, _lines = self.shadow()
        shadow.audio(tone(1.0, OWNER_F0) + tone(1.0, GUEST_F0))
        owner = shadow.entry_score(0, 1000, ((0, 1000),), ["owner"])
        self.assertEqual((owner.outcome, owner.remainder, owner.remainder_ms), ("scored", None, 0))
        self.assertGreater(owner.labelled, 0.99)
        self.assertLess(shadow.entry_score(1000, 2000, ((1000, 2000),), ["owner"]).labelled, 0.1)

    def test_an_even_owner_and_guest_mix_refuses(self):
        # Codex P1 on #250: the owner says "stop", a guest's "recording" is inferred under his
        # label. Scored whole, the mix would pass; scored apart, the guest's part refuses.
        shadow, lines = self.shadow()
        shadow.audio(tone(0.6, OWNER_F0) + tone(0.6, GUEST_F0))
        roles = self.roles(shadow)
        self.assertFalse(self.entry(roles, 0, 1200, ((0, 600),)))
        (line,) = [line for line in lines if "entry_check" in line]
        self.assertRegex(
            line,
            r"^speaker_id entry_check outcome=refuse reason=scored score=1\.000 threshold=0\.35"
            r" remainder_ms=600 remainder_gap_ms=600 remainder_score=0\.\d{3}"
            r" remainder_threshold=0\.35 gap_max_ms=600$",
        )
        self.assertNotIn(PRIVATE_TEXT, " ".join(lines))

    def test_a_short_guest_word_refuses_and_the_owners_own_words_pass(self):
        # Codex P1 on #250 (2b90c8c): a guest's 0.2 s "go" before the owner's "private" is
        # judged, however short, and refuses; the owner's own short edge and his own 0.5 s
        # inferred word pass.
        shadow, lines = self.shadow()
        shadow.audio(tone(0.2, GUEST_F0) + tone(0.6, OWNER_F0))
        shadow.audio(tone(0.6, OWNER_F0) + tone(0.2, OWNER_F0))
        shadow.audio(tone(0.6, OWNER_F0) + tone(0.5, OWNER_F0))
        roles = self.roles(shadow)
        self.assertFalse(self.entry(roles, 0, 800, ((200, 800),)))
        self.assertTrue(self.entry(roles, 800, 1600, ((800, 1400),)))
        self.assertTrue(self.entry(roles, 1600, 2700, ((1600, 2200),)))
        checks = [line for line in lines if "entry_check" in line]
        self.assertRegex(
            checks[0],
            r"outcome=refuse .* remainder_ms=200 remainder_gap_ms=200 remainder_score=0\.\d{3} ",
        )
        self.assertIn("remainder_ms=200 remainder_gap_ms=200 remainder_score=1.000", checks[1])
        self.assertIn("remainder_ms=500 remainder_gap_ms=500 remainder_score=1.000", checks[2])

    def test_each_inferred_gap_is_judged_alone(self):
        # Codex P1 on #250 (0f40847): the owner's inferred "please", his own labelled "stop",
        # then a guest's inferred "recording". Joined, the two gaps would average past the
        # threshold; scored apart, the guest's gap refuses. Two gaps of his own pass.
        shadow, lines = self.shadow()
        shadow.audio(tone(0.4, OWNER_F0) + tone(0.6, OWNER_F0) + tone(0.4, GUEST_F0))
        shadow.audio(tone(0.4, OWNER_F0) + tone(0.6, OWNER_F0) + tone(0.4, OWNER_F0))
        roles = self.roles(shadow)
        self.assertFalse(self.entry(roles, 0, 1400, ((400, 1000),)))
        self.assertTrue(self.entry(roles, 1400, 2800, ((1800, 2400),)))
        checks = [line for line in lines if "entry_check" in line]
        self.assertRegex(
            checks[0],
            r"outcome=refuse .* remainder_ms=800 remainder_gap_ms=400 remainder_score=0\.\d{3} ",
        )
        self.assertIn("outcome=pass", checks[1])

    def test_a_gap_long_enough_to_hold_two_words_refuses(self):
        # Codex P1 on #250 (c9b3907): one gap holding the owner's "stop" and a guest's
        # "recording" is one embedding; a voiced gap over `entry_gap_max_seconds` refuses,
        # and the bound comes from the config.
        shadow, lines = self.shadow()
        shadow.audio(tone(0.6, OWNER_F0) + tone(0.6, OWNER_F0) + tone(0.6, GUEST_F0))
        roles = self.roles(shadow)
        self.assertFalse(self.entry(roles, 0, 1800, ((0, 600),)))
        self.assertIn("outcome=refuse reason=scored", lines[-1])
        self.assertIn("remainder_gap_ms=1200", lines[-1])
        self.assertIn("gap_max_ms=600", lines[-1])
        loose, loose_lines = self.shadow(entry_gap_max_seconds=1.5, entry_remainder_threshold=0.5)
        loose.audio(tone(0.6, OWNER_F0) + tone(1.2, OWNER_F0))
        self.assertTrue(self.entry(self.roles(loose), 0, 1800, ((0, 600),)))
        self.assertIn("gap_max_ms=1500", loose_lines[-1])

    def test_room_noise_under_his_voice_is_not_a_word_but_a_guest_word_is(self):
        # #250 round 6: a pause gap of room noise 40 dB under his speech is not voiced, so
        # neither the gap bound nor the remainder score refuses him for it; a guest's word
        # at speaking level in a gap is still judged, and refuses.
        quiet = array(
            "h",
            (int(90 * math.sin(2 * math.pi * GUEST_F0 * n / RATE)) for n in range(int(0.9 * RATE))),
        )
        shadow, lines = self.shadow()
        shadow.audio(tone(0.6, OWNER_F0) + quiet.tobytes() + tone(0.6, OWNER_F0))
        shadow.audio(tone(0.6, OWNER_F0) + tone(0.4, GUEST_F0))
        roles = self.roles(shadow)
        self.assertTrue(self.entry(roles, 0, 2100, ((0, 600), (1500, 2100))))
        self.assertIn("remainder_ms=0 remainder_gap_ms=0 remainder_score=-", lines[-1])
        self.assertFalse(self.entry(roles, 2100, 3100, ((2100, 2700),)))
        self.assertIn("remainder_gap_ms=400", lines[-1])

    def test_a_gap_mixing_his_word_and_a_guests_refuses_window_by_window(self):
        # Codex P1 on #250 (caff9c4): 300 ms of the owner then 300 ms of a guest in ONE gap
        # fits the gap bound, but its windows over the guest's part score as the guest.
        shadow, lines = self.shadow()
        shadow.audio(tone(0.6, OWNER_F0) + tone(0.3, OWNER_F0) + tone(0.3, GUEST_F0))
        roles = self.roles(shadow)
        self.assertFalse(self.entry(roles, 0, 1200, ((0, 600),)))
        self.assertIn("remainder_gap_ms=600", lines[-1])
        self.assertRegex(lines[-1], r"remainder_score=0\.[0-2]\d\d ")
        # 600 ms + 600 ms (Codex P1 at c9b3907) refuses too, with the bound lifted out of the way.
        wide, wide_lines = self.shadow(entry_gap_max_seconds=2.0)
        wide.audio(tone(0.6, OWNER_F0) + tone(0.6, OWNER_F0) + tone(0.6, GUEST_F0))
        self.assertFalse(self.entry(self.roles(wide), 0, 1800, ((0, 600),)))
        self.assertIn("remainder_gap_ms=1200", wide_lines[-1])

    def test_his_own_inferred_word_passes_window_by_window(self):
        shadow, lines = self.shadow()
        shadow.audio(tone(0.6, OWNER_F0) + tone(0.6, OWNER_F0))
        self.assertTrue(self.entry(self.roles(shadow), 0, 1200, ((0, 600),)))
        self.assertIn("remainder_gap_ms=600 remainder_score=1.000", lines[-1])

    def test_a_clipped_span_refuses(self):
        # Codex P2 on #250: never score what is left of a span the ring no longer holds.
        shadow, _lines = self.shadow(ring_ms=1000)
        shadow.audio(tone(2.0, OWNER_F0))
        self.assertEqual(shadow.entry_score(0, 2000, ((0, 2000),), ["owner"]).outcome, "clipped")
        self.assertFalse(self.entry(self.roles(shadow), 0, 2000, ((0, 2000),)))

    def test_too_little_own_speech_or_no_spans_or_identifier_refuses(self):
        shadow, lines = self.shadow()
        shadow.audio(tone(0.3, OWNER_F0) + tone(0.9, OWNER_F0))
        roles = self.roles(shadow)
        self.assertEqual(shadow.entry_score(0, 1200, ((0, 300),), ["owner"]).outcome, "short")
        self.assertFalse(self.entry(roles, 0, 1200, ((0, 300),)))
        self.assertIn("outcome=refuse reason=short score=-", lines[-1])
        # No pieces noted for this turn: nothing is the label's own.
        self.assertFalse(roles.entry_voice(turn(0, 1200)))
        self.assertEqual(
            shadow.entry_score(0, 1200, ((0, 1200),), ["nobody"]).outcome, "unavailable"
        )
        shadow.close()
        self.assertEqual(
            shadow.entry_score(0, 1200, ((0, 1200),), ["owner"]).outcome, "unavailable"
        )
        orphan = EnrolledRoles(SpeakerPriority.from_dict({"owner": ["owner"]}))
        self.assertFalse(self.entry(orphan, 0, 1200, ((0, 1200),)))

    def test_the_thresholds_and_lengths_come_from_the_config(self):
        shadow, lines = self.shadow(entry_threshold=0.2, entry_remainder_threshold=0.0)
        shadow.audio(tone(0.6, OWNER_F0) + tone(0.6, GUEST_F0))
        self.assertTrue(self.entry(self.roles(shadow), 0, 1200, ((0, 600),)))
        self.assertIn("threshold=0.20 remainder_ms=600", lines[-1])

    def test_the_entry_keys_are_validated(self):
        base = {"python": "/synthetic/python", "model": "/synthetic/model.onnx", "live": True}
        config = SpeakerIdConfig.from_dict(base)
        self.assertEqual(
            (
                config.entry_threshold,
                config.entry_min_seconds,
                config.entry_remainder_threshold,
                config.entry_gap_max_seconds,
                config.entry_window_seconds,
            ),
            (0.35, 0.5, 0.35, 0.6, 0.25),
        )
        tuned = SpeakerIdConfig.from_dict(base | {"entry_remainder_threshold": 0.2})
        self.assertEqual(tuned.entry_remainder_threshold, 0.2)
        for bad in (
            {"entry_threshold": 1.5},
            {"entry_threshold": "0.4"},
            {"entry_threshold": True},
            {"entry_min_seconds": 0.1},
            {"entry_min_seconds": 11},
            {"entry_remainder_threshold": -0.1},
            {"entry_gap_max_seconds": 0.05},
            {"entry_gap_max_seconds": 11},
            {"entry_window_seconds": 0.05},
            {"entry_window_seconds": 6},
            # No length below which a remainder goes unjudged (Codex P1 on #250).
            {"entry_word_seconds": 0.3},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SpeakerIdConfig.from_dict(base | bad)


class SegmentScoringTests(unittest.TestCase):
    """Only the label's own diarization pieces of a turn are embedded (#148)."""

    def shadow(self, embedder, **overrides):
        lines: list[str] = []
        shadow = ShadowSpeakerId(
            settings(**overrides),
            report=lines.append,
            embedder_factory=lambda _settings: embedder,
            entries=lambda _settings: [dict(entry) for entry in ENTRIES],
        )
        shadow.start()
        return shadow, lines

    def test_a_guest_turn_with_an_owner_tail_embeds_only_guest_pieces(self):
        embedder = ToneEmbedder()
        shadow, lines = self.shadow(embedder, bind_min_seconds=1.0)
        received = 0
        for index in range(4):
            # 2 s of the guest, then the owner's 1 s tail joined under the guest's label.
            shadow.audio(tone(2.0, GUEST_F0) + tone(1.0, OWNER_F0))
            current = turn(received, received + 3000, "Speaker B")
            shadow.turn(current, inferred=True, spans=((received, received + 2000),))
            received += 3000
        shadow.close(drain=True)
        self.assertEqual(embedder.frames["owner"], 0)
        self.assertGreater(embedder.frames["guest"], 0)
        self.assertEqual((shadow.offered, shadow.inferred, shadow.scored), (4, 4, 4))
        self.assertEqual(shadow.labelled_ms, 8000)
        state = shadow._labels["Speaker B"]
        self.assertEqual((state.state, state.identity), ("bound", "guest"))
        self.assertLess(state.scores["owner"], 0.01)
        roles = EnrolledRoles(SpeakerPriority(owners=("owner",)))
        roles.source = shadow
        self.assertEqual(roles.role_for(turn(0, 1, "Speaker B")), "participant")
        notes = [Harness.fields(line) for line in lines if line.startswith("speaker_id label=")]
        self.assertEqual({note["turn_ms"] for note in notes}, {"3000"})
        self.assertEqual({note["labelled_ms"] for note in notes}, {"2000"})
        self.assertTrue(lines[-1].endswith(" inferred=4 unsegmented=0 labelled_ms=8000"))

    def test_the_same_turn_scored_whole_would_have_moved_toward_owner(self):
        """Control: the tone embedder does see owner audio when it is in the pieces."""
        embedder = ToneEmbedder()
        shadow, _ = self.shadow(embedder)
        shadow.audio(tone(2.0, GUEST_F0) + tone(1.0, OWNER_F0))
        shadow.turn(turn(0, 3000, "Speaker B"), spans=((0, 3000),))
        shadow.close(drain=True)
        self.assertGreater(embedder.frames["owner"], 0)
        self.assertGreater(shadow._labels["Speaker B"].scores["owner"], 0.3)

    def test_an_owner_turn_with_an_inferred_guest_tail_still_binds_the_owner(self):
        embedder = ToneEmbedder()
        shadow, _ = self.shadow(embedder)  # default bind_min_seconds: 3 s
        received = 0
        for _ in range(2):
            shadow.audio(tone(2.0, OWNER_F0) + tone(1.0, GUEST_F0))
            current = turn(received, received + 3000, "Speaker A")
            shadow.turn(current, inferred=True, spans=((received, received + 2000),))
            received += 3000
        shadow.close(drain=True)
        self.assertEqual(embedder.frames["guest"], 0)
        state = shadow._labels["Speaker A"]
        self.assertEqual((state.turns, state.seconds), (2, 4.0))
        self.assertEqual(shadow.binding("Speaker A"), ("bound", "owner"))

    def test_pieces_are_joined_and_another_voice_between_them_is_left_out(self):
        embedder = ToneEmbedder()
        shadow, lines = self.shadow(embedder)
        # Owner 0-1.5 s, a guest backchannel 1.5-2 s the recognizer dropped, owner 2-3.5 s.
        shadow.audio(tone(1.5, OWNER_F0) + tone(0.5, GUEST_F0) + tone(1.5, OWNER_F0))
        shadow.turn(turn(0, 3500), spans=((0, 1500), (2000, 3500)))
        shadow.close(drain=True)
        self.assertEqual(embedder.frames["guest"], 0)
        self.assertEqual(shadow.scored, 1)
        self.assertEqual(shadow._labels["Speaker A"].seconds, 3.0)
        note = Harness.fields([line for line in lines if "label=" in line][0])
        self.assertEqual((note["turn_ms"], note["labelled_ms"]), ("3500", "3000"))

    def test_min_turn_seconds_applies_to_the_summed_labelled_speech(self):
        embedder = ToneEmbedder()
        shadow, _ = self.shadow(embedder, min_turn_seconds=1.0)
        shadow.audio(tone(4.0, OWNER_F0))
        # A 4 s turn with only 0.8 s of it labelled: too short to score.
        shadow.turn(turn(0, 4000), spans=((0, 400), (3600, 4000)))
        # Two 0.6 s pieces sum to 1.2 s: scored.
        shadow.audio(tone(4.0, OWNER_F0))
        shadow.turn(turn(4000, 8000), spans=((4000, 4600), (7400, 8000)))
        shadow.close(drain=True)
        self.assertEqual((shadow.short, shadow.scored), (1, 1))
        self.assertEqual(shadow.labelled_ms, 2000)

    def test_a_turn_without_pieces_is_skipped_and_counted(self):
        embedder = ToneEmbedder()
        shadow, lines = self.shadow(embedder)
        shadow.audio(tone(8.0, OWNER_F0))
        shadow.turn(turn(0, 2000))  # no pieces were reported
        shadow.turn(turn(2000, 4000), spans=())  # the timeline gave the label none
        shadow.turn(turn(4000, 6000), spans=((0, 1000), (6500, 7000)))  # none inside
        shadow.turn(turn(6000, 8000), inferred=True, spans=[("bad", 1), (7000, 7000)])
        shadow.close(drain=True)
        self.assertEqual(embedder.calls, 0)
        self.assertEqual((shadow.offered, shadow.unsegmented, shadow.scored), (4, 4, 0))
        self.assertIn(
            "speaker_id summary offered=4 scored=0 short=0 overlap=0 dropped=0 clipped=0"
            " inferred=1 unsegmented=4 labelled_ms=0",
            lines,
        )

    def test_pieces_outside_the_turn_are_clipped_to_it(self):
        embedder = ToneEmbedder()
        shadow, _ = self.shadow(embedder)
        shadow.audio(tone(1.0, GUEST_F0) + tone(2.0, OWNER_F0) + tone(1.0, GUEST_F0))
        # Overlapping, unordered pieces reaching past both ends of the 1-3 s turn.
        shadow.turn(turn(1000, 3000), spans=((2500, 4000), (0, 2000), (1500, 2600)))
        shadow.close(drain=True)
        self.assertEqual(embedder.frames["guest"], 0)
        self.assertEqual(shadow.labelled_ms, 2000)


class LabelledSpanTests(unittest.TestCase):
    """The live window reports each turn's own-label, unoverlapped timeline pieces."""

    def test_pieces_exclude_other_speakers_overlap_and_unlabelled_audio(self):
        timeline = [
            {"start_ms": 0, "end_ms": 1000, "speaker": 1},
            {"start_ms": 400, "end_ms": 600, "speaker": 2},  # overlaps A
            {"start_ms": 1200, "end_ms": 1500, "speaker": 1},  # after an unlabelled gap
            {"start_ms": 1400, "end_ms": 1800, "speaker": 2},
            {"start_ms": 1500, "end_ms": 1700, "speaker": 1},  # inside B: overlap only
        ]
        self.assertEqual(
            _labelled_spans("Speaker A", 100, 1900, timeline),
            [(100, 400), (600, 1000), (1200, 1400)],
        )
        self.assertEqual(_labelled_spans("Speaker B", 0, 2000, timeline), [(1700, 1800)])
        self.assertEqual(_labelled_spans("Speaker C", 0, 2000, timeline), [])
        self.assertEqual(_labelled_spans(None, 0, 2000, timeline), [])
        self.assertEqual(_labelled_spans("Speaker A", 500, 500, timeline), [])
        # Touching segments of the same label merge into one piece.
        touching = [
            {"start_ms": 0, "end_ms": 500, "speaker": 1},
            {"start_ms": 500, "end_ms": 900, "speaker": 1},
        ]
        self.assertEqual(_labelled_spans("Speaker A", 0, 1000, touching), [(0, 900)])

    def run_live(self, units, timeline, **options):
        turns, spans, inferred = [], {}, []
        config = LiveConfig(
            "span-test",
            provenance="causal-replay",
            transcriber=units,
            diarizer=timeline,
            on_inferred=inferred.append,
            on_labelled_spans=lambda utterance, pieces: spans.__setitem__(utterance, pieces),
            **options,
        )
        processor = LiveProcessor(config, turns.append)
        for offset in range(0, len(SPEECH), FRAME_BYTES * 10):
            processor.push_pcm16(SPEECH[offset : offset + FRAME_BYTES * 10])
        processor.finish()
        return turns, spans, inferred

    def test_owner_switch_requires_exclusive_coverage_and_public_capture(self):
        epoch = object()
        coverage = CaptureCoverage(lambda: epoch)
        verify = MagicMock(return_value=True)
        units = Units((" Check", 0, 500), (" the", 500, 700), (" time", 800, 1000))
        segments = ((0, 500, 5), (500, 1000, 1))
        options = dict(turn_merge_gap_ms=1000, verify_owner_split=verify, asr_coverage=coverage)
        turns, _, _ = self.run_live(units, Timeline(*segments), **options)
        self.assertEqual(len(turns), 2)  # Missing capture stamp.
        coverage.capture(0, len(SPEECH), epoch, 0)
        turns, _, _ = self.run_live(units, Timeline(*segments, (720, 760, 2)), **options)
        self.assertEqual(len(turns), 2)  # Overlap between words.
        verify.assert_not_called()
        turns, spans, inferred = self.run_live(units, Timeline(*segments), **options)
        verify.assert_called_once_with("Speaker E", "Speaker A", ((0, 500), (500, 1000)))
        (current,) = turns
        self.assertEqual(current.text, "Check the time")
        self.assertEqual(inferred, [current.utterance_id])
        self.assertEqual(spans[current.utterance_id], ((0, 500),))

    def test_owner_switch_inside_a_word_preserves_text_and_counts_the_word_once(self):
        turns, spans, inferred = self.run_live(
            Units((" Turn on the bed", 0, 600), ("room light", 600, 1000)),
            Timeline((0, 600, 5), (600, 1000, 1)),
            turn_merge_gap_ms=1000,
            verify_owner_split=MagicMock(return_value=True),
        )
        (current,) = turns
        self.assertEqual(current.text, "Turn on the bedroom light")
        self.assertEqual(current.speaker_id, "Speaker E")
        # Only "bedroom" spans both strict labels.
        self.assertEqual(
            current.word_attribution, WordAttribution(4, 1, frozenset({"Speaker E", "Speaker A"}))
        )
        self.assertEqual(inferred, [current.utterance_id])
        self.assertEqual(spans[current.utterance_id], ((0, 600),))

    def test_owner_switch_preserves_whitespace_including_an_unlabelled_point(self):
        turns, _, _ = self.run_live(
            Units((" Turn on ", 0, 600), ("\t", 600, 600), (" the light", 600, 1000)),
            Timeline((0, 600, 5), (600, 1000, 1)),
            turn_merge_gap_ms=1000,
            verify_owner_split=MagicMock(return_value=True),
        )
        (current,) = turns
        self.assertEqual(current.text, "Turn on \t the light")
        self.assertEqual(
            current.word_attribution, WordAttribution(4, 0, frozenset({"Speaker E", "Speaker A"}))
        )

    def test_edge_attributed_words_are_outside_the_pieces(self):
        units = Units((" Turn the volume", 0, 600), (" down", 600, 800), (" a bit.", 850, 1000))
        turns, spans, inferred = self.run_live(
            units, Timeline((0, 700, 1)), edge_attribution_ms=300
        )
        self.assertEqual(
            [(t.speaker_id, t.start_ms, t.end_ms) for t in turns], [("Speaker A", 0, 1000)]
        )
        self.assertEqual(inferred, [turns[0].utterance_id])
        self.assertEqual(spans, {turns[0].utterance_id: ((0, 700),)})

    def test_an_untranscribed_voice_inside_the_turn_is_left_out(self):
        units = Units((" Turn the volume", 0, 400), (" down.", 600, 1000))
        turns, spans, _ = self.run_live(units, Timeline((0, 1000, 1), (420, 580, 2)))
        self.assertEqual([t.speaker_id for t in turns], ["Speaker A"])
        self.assertEqual(spans, {turns[0].utterance_id: ((0, 420), (580, 1000))})

    def test_each_turn_gets_its_own_pieces_and_unlabelled_turns_none(self):
        units = Units((" Hello", 0, 300), (" there.", 400, 700), (" Hm.", 800, 950))
        turns, spans, _ = self.run_live(units, Timeline((0, 350, 1), (380, 720, 2)))
        self.assertEqual([t.speaker_id for t in turns], ["Speaker A", "Speaker B", None])
        self.assertEqual([spans[t.utterance_id] for t in turns], [((0, 300),), ((400, 700),), ()])

    def test_without_an_observer_nothing_is_computed_or_reported(self):
        units = Units(
            (" Turn the volume", 0, 600),
        )
        turns = []
        config = LiveConfig(
            "span-test",
            provenance="causal-replay",
            transcriber=units,
            diarizer=Timeline((0, 700, 1)),
        )
        processor = LiveProcessor(config, turns.append)
        with patch("rightyo.live_audio._labelled_spans") as computed:
            for offset in range(0, len(SPEECH), FRAME_BYTES * 10):
                processor.push_pcm16(SPEECH[offset : offset + FRAME_BYTES * 10])
            processor.finish()
        computed.assert_not_called()
        self.assertEqual(len(turns), 1)

    def test_utterance_local_labels_get_no_pieces(self):
        units = Units(
            (" Turn the volume", 0, 600),
        )
        turns, spans, _ = self.run_live(
            units, Timeline((0, 700, 1), provenance="diarization-utterance")
        )
        self.assertEqual(len(turns), 1)
        self.assertEqual(spans, {})

    def test_an_invalid_observer_is_refused(self):
        with self.assertRaises(LiveAudioError):
            LiveConfig("x", transcriber=Units(), diarizer=Timeline(), on_labelled_spans="no")

    def test_joined_fragments_carry_the_union_of_their_pieces(self):
        emitted = []
        merger = TurnMerger(2000, 24000, emitted.append, tail_join_ms=400)
        held = fragment("Turn the volume", 0, 600)
        held["labelled_spans"] = [(0, 600)]
        tail = fragment("down a bit.", 900, 1100, speaker=None)
        tail["labelled_spans"] = []
        merger.offer(held)
        merger.offer(tail)
        more = fragment("Thanks.", 1500, 1800)
        more["labelled_spans"] = [(1500, 1750)]
        merger.offer(more)
        merger.flush()
        self.assertEqual(len(emitted), 1)
        self.assertTrue(emitted[0]["inferred"])
        self.assertEqual(emitted[0]["labelled_spans"], [(0, 600), (1500, 1750)])
        plain = []
        merger = TurnMerger(2000, 24000, plain.append)
        merger.offer(fragment("Turn the volume", 0, 600))
        merger.offer(fragment("down.", 1000, 1200))
        merger.flush()
        self.assertNotIn("labelled_spans", plain[0])


class TurnEveryTwoSeconds:
    """A stand-in processor: one finalized turn per two seconds of audio."""

    def __init__(self, config, on_turn):
        self.config, self.on_turn = config, on_turn
        self.received_ms = self.emitted_ms = 0
        self.count = 0

    def push_pcm16(self, pcm):
        self.received_ms += len(pcm) // 32
        while self.received_ms - self.emitted_ms >= 2000:
            self.count += 1
            start, self.emitted_ms = self.emitted_ms, self.emitted_ms + 2000
            if self.config.on_labelled_spans is not None:
                # The whole turn is its label's own timeline audio (#148).
                self.config.on_labelled_spans(f"live-{self.count}", ((start, self.emitted_ms),))
            self.on_turn(
                Turn(
                    self.config.session_id,
                    f"live-{self.count}",
                    1,
                    start,
                    self.emitted_ms,
                    PRIVATE_TEXT,
                    "Speaker A" if self.count % 2 else "Speaker B",
                    True,
                    False,
                    "fake-local-recognizer",
                    self.config.provenance,
                    "diarization-timeline",
                )
            )

    def finish(self):
        pass

    def close(self):
        pass


class ControllerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        asset = Path(directory.name) / "asset"
        asset.touch()
        demo = Path(directory.name) / "generated-tone.wav"
        with wave.open(str(demo), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(RATE)
            audio.writeframes(tone(8.0))
        self.base = PrototypeConfig(asset, asset, asset, asset, asset, demo)
        self.asset = asset

    def session(self, config, factory):
        lines: list[str] = []
        controller = PrototypeController(
            config,
            processor_factory=TurnEveryTwoSeconds,
            capture_factory=MagicMock(),
            provider_factory=MagicMock(),
            event_publisher=SpeechEvents(),
            report=lines.append,
            speaker_id_factory=factory,
        )
        self.addCleanup(controller.close)
        controller.start({"mode": "demo", "session_id": "shadow-session"})
        wait_for(lambda: controller.snapshot(heartbeat=False)["phase"] == "complete", 5)
        wait_for(lambda: not controller._audio_thread.is_alive(), 5)
        events = json.dumps(controller.drain_events(), sort_keys=True)
        return events, lines

    def test_live_false_starts_no_worker_and_events_are_byte_identical(self):
        baseline, baseline_lines = self.session(self.base, MagicMock())
        factory = MagicMock()
        configured = replace(self.base, speaker_id=SpeakerIdConfig(self.asset, self.asset))
        events, lines = self.session(configured, factory)
        factory.assert_not_called()
        self.assertEqual(events, baseline)
        self.assertEqual(lines, baseline_lines)
        self.assertIn('"transcript"', events)

    def test_live_true_scores_in_the_shadow_and_leaves_events_unchanged(self):
        baseline, _ = self.session(self.base, MagicMock())
        embedder = ScriptedEmbedder()
        created = []

        def factory(settings, *, report):
            shadow = ShadowSpeakerId(
                settings,
                report=report,
                embedder_factory=lambda _settings: embedder,
                entries=lambda _settings: ENTRIES,
            )
            created.append(shadow)
            return shadow

        live = replace(self.base, speaker_id=SpeakerIdConfig(self.asset, self.asset, live=True))
        events, lines = self.session(live, factory)
        self.assertEqual(events, baseline)
        self.assertEqual(len(created), 1)
        notes = [line for line in lines if line.startswith("speaker_id label=")]
        self.assertEqual(len(notes), 4)
        self.assertEqual(embedder.calls, 4)
        self.assertTrue(embedder.closed)
        self.assertNotIn(PRIVATE_TEXT, "\n".join(lines))
        self.assertEqual(created[0]._ring._buffer, bytearray())

    def test_labelled_pieces_are_requested_only_with_an_identifier(self):
        configs = []

        def processor(config, on_turn):
            configs.append(config)
            return TurnEveryTwoSeconds(config, on_turn)

        live = replace(self.base, speaker_id=SpeakerIdConfig(self.asset, self.asset, live=True))
        for config, factory in (
            (self.base, MagicMock()),
            (live, MagicMock(side_effect=RuntimeError("synthetic"))),
        ):
            controller = PrototypeController(
                config,
                processor_factory=processor,
                capture_factory=MagicMock(),
                provider_factory=MagicMock(),
                report=lambda _line: None,
                speaker_id_factory=factory,
            )
            self.addCleanup(controller.close)
            controller.start({"mode": "demo"})
            wait_for(lambda c=controller: c.snapshot(heartbeat=False)["phase"] == "complete", 5)
        self.assertEqual([config.on_labelled_spans for config in configs], [None, None])

    def test_without_a_diagnostic_channel_no_worker_starts(self):
        factory = MagicMock()
        live = replace(self.base, speaker_id=SpeakerIdConfig(self.asset, self.asset, live=True))
        controller = PrototypeController(
            live,
            processor_factory=TurnEveryTwoSeconds,
            capture_factory=MagicMock(),
            provider_factory=MagicMock(),
            speaker_id_factory=factory,
        )
        self.addCleanup(controller.close)
        controller.start({"mode": "demo"})
        wait_for(lambda: controller.snapshot(heartbeat=False)["phase"] == "complete", 5)
        factory.assert_not_called()

    def test_a_factory_failure_never_fails_the_session(self):
        baseline, _ = self.session(self.base, MagicMock())

        def factory(settings, *, report):
            raise RuntimeError("synthetic")

        live = replace(self.base, speaker_id=SpeakerIdConfig(self.asset, self.asset, live=True))
        events, lines = self.session(live, factory)
        self.assertEqual(events, baseline)
        self.assertIn("speaker_id unavailable; shadow identification off for this session", lines)


class ListenTests(unittest.TestCase):
    """`rightyo listen` wires stderr notes in every mode, so shadow ID runs in demo too."""

    def test_demo_listen_writes_shadow_notes_to_stderr(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            asset = root / "asset"
            asset.touch()
            demo = root / "generated-tone.wav"
            with wave.open(str(demo), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(RATE)
                audio.writeframes(tone(4.0))
            config = root / "config.json"
            local = (
                "whisper_executable",
                "whisper_model",
                "diarization_library",
                "diarization_model",
                "microphone_helper",
            )
            config.write_text(
                json.dumps(
                    {
                        **{key: str(asset) for key in local},
                        "demo_audio": str(demo),
                        "speaker_id": {"python": str(asset), "model": str(asset), "live": True},
                    }
                )
            )
            embedder = ScriptedEmbedder()

            def shadow(settings, *, report):
                return ShadowSpeakerId(
                    settings,
                    report=report,
                    embedder_factory=lambda _settings: embedder,
                    entries=lambda _settings: ENTRIES,
                )

            def factory(loaded, *, event_publisher, report=None):
                return PrototypeController(
                    loaded,
                    event_publisher=event_publisher,
                    report=report,
                    processor_factory=TurnEveryTwoSeconds,
                    capture_factory=MagicMock(side_effect=AssertionError("no microphone")),
                    provider_factory=MagicMock(side_effect=AssertionError("no hosted")),
                    speaker_id_factory=shadow,
                )

            args = Namespace(
                config=config,
                mode="demo",
                session_id="listen-shadow",
                use_jev=False,
                allow_hosted=False,
            )
            output = io.StringIO()
            with patch("sys.stderr", io.StringIO()) as errors:
                self.assertEqual(listen(args, output=output, controller_factory=factory), 0)
                # `listen` returns once the session completes; the worker closes after.
                wait_for(lambda: "speaker_id summary" in errors.getvalue(), 5)
            log = errors.getvalue()
            self.assertIn("rightyo: speaker_id start enrolled=2", log)
            notes = [line for line in log.splitlines() if "speaker_id label=" in line]
            self.assertGreaterEqual(len(notes), 1)
            self.assertNotIn(PRIVATE_TEXT, log)
            self.assertIn(PRIVATE_TEXT, output.getvalue())  # the transcript still went out


if __name__ == "__main__":
    unittest.main()
