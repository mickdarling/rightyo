"""Offline tests: no capture, hosted calls, downloaded models or native inference."""

import array
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rightyo.addressedness import dismissal_shaped
from rightyo.contracts import Dismissal, SpeakerPriority, WordAttribution
from rightyo.live_audio import (
    BYTES_PER_MS,
    FRAME_BYTES,
    SPEAKER_RENEWAL_LIMIT_MS,
    TIMELINE_WINDOW_MS,
    LiveAudioError,
    LiveConfig,
    LiveProcessor,
    _attribute,
    _counted_units,
    _Diarizer,
    _NativeStream,
    _units,
    _WindowRecovery,
)
from rightyo.tool_events import SpeechEvents
from rightyo.turn_merge import TurnMerger

SILENCE = bytes(FRAME_BYTES)
VOICE = array.array("h", [5000] * 320).tobytes()
THREE_HOURS_MS = 3 * 60 * 60 * 1000


class FakeDiarizer:
    def __init__(self, config):
        self.frames = []
        self.closed = False
        self.flushed = False

    def push(self, pcm):
        self.frames.append(pcm)

    def segments(self):
        # One speaker covering everything pushed so far (a contract-valid timeline).
        pushed_ms = sum(map(len, self.frames)) // BYTES_PER_MS
        return [{"start_ms": 0, "end_ms": pushed_ms + 1000, "speaker": 1}]

    def finish(self):
        self.flushed = True
        return self.segments()

    def close(self):
        self.closed = True


def document(start=0, end=200, text=" Hello."):
    return {"transcription": [{"text": text, "offsets": {"from": start, "to": end}}]}


EDGE_PREFIX = "Rightyo, check the first item."
EDGE_CONTINUATION = "check the next item as well."
EDGE_WORD = "and"
EDGE_POINT_MS = 1924350
EDGE_SETTINGS = {
    "turn_merge_gap_ms": 3000,
    "turn_owner_pause_ms": 2500,
    "turn_complete_hold_ms": 3000,
    "tail_join_ms": 1000,
    "edge_attribution_ms": 300,
    "word_label_coverage": 0.5,
}
EDGE_WORD_TIMES = ((170, 730), (730, 950), (950, 1180), (1180, 1430), (1430, 1690), (1690, 1970))


class EdgeWordDiarizer(FakeDiarizer):
    """Authored timeline with a late coverage-only continuation, or a strict one."""

    def __init__(self, config, *, late=True, other_gap=None, wait=False):
        super().__init__(config)
        self.late = late
        self.other_gap = other_gap
        self.first_shift = 1500 if wait else 0
        self.through_ms = 0

    def segments(self):
        result = [
            {
                "start_ms": 1920660 + self.first_shift,
                "end_ms": 1922220 + self.first_shift,
                "speaker": 1,
            }
        ]
        if self.through_ms < 1926220:
            return result
        if self.other_gap is not None:
            end = EDGE_POINT_MS - self.other_gap
            result.append({"start_ms": end - 160, "end_ms": end, "speaker": 2})
        if self.late:
            # First coverage begins 310 ms after the point, even though the first
            # ASR word starts 60 ms after it. Every real word meets 50% coverage.
            for index, (start, end) in enumerate(EDGE_WORD_TIMES):
                result.append(
                    {
                        "start_ms": 1924240 + (420 if index == 0 else start + 10),
                        "end_ms": 1924240 + end - 10,
                        "speaker": 1,
                    }
                )
        else:
            result.append({"start_ms": 1924410, "end_ms": 1926220, "speaker": 1})
        return result


def publish_edge_window(
    processor,
    *,
    first=False,
    word=EDGE_WORD,
    continuation=EDGE_CONTINUATION,
    word_ms=0,
    wait=False,
    parts=None,
):
    """Feed the real Whisper repair and finalizer at the reported stream times."""
    if first:
        offset, duration = 1920600 + processor._diarizer.first_shift, 1620
        # The second unit's start is repaired by the small-jitter clamp.
        parts = [(" Rightyo,", 80, 400), (" check the first item.", 70, 1610)]
    else:
        offset, duration = 1924240, 1980
        if parts is None:
            parts = [(" " + word, 110, 110 + word_ms)]
            parts.extend(
                (" " + token, start, end)
                for token, (start, end) in zip(continuation.split(), EDGE_WORD_TIMES)
            )
    finalize_edge_window(
        processor,
        offset,
        duration,
        parts,
        25 if first else 26,
        complete=first and not wait,
    )


def finalize_edge_window(
    processor,
    offset,
    duration,
    parts,
    number,
    complete=False,
    *,
    natural_end=False,
):
    decoded = {
        "transcription": [
            document(start, end, text)["transcription"][0] for text, start, end in parts
        ]
    }
    processor._received_ms = offset + duration
    processor._diarizer.through_ms = processor.received_ms
    processor._utterance_start = offset
    processor._utterance = bytearray(duration * BYTES_PER_MS)
    processor._voice_start = offset + parts[0][1]
    processor._utterances = number - 1
    with patch("rightyo.live_audio._transcribe", return_value=decoded):
        processor._finalize(
            processor._diarizer.segments(),
            complete=complete,
            natural_end=natural_end,
        )


class LiveProcessorTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        path = Path(self.directory.name) / "supplied-local-runtime"
        path.touch()
        self.config = LiveConfig("causal-test", path, path, path, path, provenance="causal-replay")
        self.turns = []
        self.native = patch("rightyo.live_audio._Diarizer", FakeDiarizer)
        self.native.start()
        self.addCleanup(self.native.stop)
        self.asr = patch("rightyo.live_audio._transcribe", return_value=document())
        self.transcribe = self.asr.start()
        self.addCleanup(self.asr.stop)
        self.processor = LiveProcessor(self.config, self.turns.append)
        self.addCleanup(self.processor.close)

    def run_edge_word(
        self,
        *,
        word=EDGE_WORD,
        continuation=EDGE_CONTINUATION,
        word_ms=0,
        wait=False,
        bridge=False,
        **diarizer,
    ):
        reports, inferred, heads, spans = [], [], [], []
        stop = SpeakerPriority().is_stop_phrase
        config = replace(
            self.config,
            **EDGE_SETTINGS,
            diarizer=lambda config: EdgeWordDiarizer(config, wait=wait, **diarizer),
            turn_owner=lambda piece: piece["speaker"] == "Speaker A",
            turn_bridge_backchannels=bridge,
            turn_break=lambda text: stop(text) or dismissal_shaped(text),
            report=reports.append,
            on_inferred=inferred.append,
            on_diarized_head=lambda _, head: heads.append(head),
            on_labelled_spans=lambda _, value: spans.append(value),
        )
        processor = LiveProcessor(config, self.turns.append)
        self.addCleanup(processor.close)
        publish_edge_window(processor, first=True, wait=wait)
        self.assertEqual(processor._merger.hold_ms, 3000)
        self.assertFalse(self.turns)
        publish_edge_window(processor, word=word, continuation=continuation, word_ms=word_ms)
        processor.finish()
        self.assertIn("outcome=salvaged window_id=25", reports[0])
        self.assertIn("repaired=1", reports[0])
        if word_ms == 0:
            self.assertIn(
                "outcome=salvaged window_id=26 start_ms=1924240 end_ms=1926220",
                reports[1],
            )
            self.assertIn("repaired=1", reports[1])
        return inferred, heads, spans

    def test_salvaged_zero_length_edge_uses_nearby_labelled_word(self):
        inferred, heads, spans = self.run_edge_word()
        self.assertEqual(
            [(t.text, t.speaker_id, t.start_ms, t.end_ms) for t in self.turns],
            [(f"{EDGE_PREFIX} {EDGE_WORD} {EDGE_CONTINUATION}", "Speaker A", 1920680, 1926210)],
        )
        (turn,) = self.turns
        self.assertEqual(inferred, [turn.utterance_id])
        self.assertEqual(heads, [len(EDGE_PREFIX)])
        self.assertEqual(turn.word_attribution, WordAttribution(5, 7, frozenset({"Speaker A"})))
        self.assertEqual(spans[0][:2], ((1920680, 1922210), (1924660, 1924960)))

    def test_zero_length_edge_refuses_touching_and_nearby_competing_speaker(self):
        for gap in (0, 20, 220):
            with self.subTest(gap=gap):
                self.turns.clear()
                inferred, _, _ = self.run_edge_word(late=False, other_gap=gap)
                self.assertEqual(
                    [(t.text, t.speaker_id, t.overlap) for t in self.turns],
                    [
                        (EDGE_PREFIX, "Speaker A", False),
                        (EDGE_WORD, None, False),
                        (EDGE_CONTINUATION, "Speaker A", False),
                    ],
                )
                self.assertEqual(inferred, [])

    def test_segment_touching_window_from_outside_only_blocks_attribution(self):
        class Diarizer(EdgeWordDiarizer):
            def segments(self):
                return [
                    {"start_ms": 1924100, "end_ms": 1924240, "speaker": 1},
                    {"start_ms": 1924740, "end_ms": 1926220, "speaker": 1},
                ]

        processor = LiveProcessor(
            replace(self.config, **EDGE_SETTINGS, diarizer=Diarizer),
            self.turns.append,
        )
        self.addCleanup(processor.close)
        publish_edge_window(processor, parts=[(" and", 0, 0), (" check", 500, 800)])
        processor.finish()
        self.assertEqual(
            [(t.text, t.speaker_id) for t in self.turns],
            [
                ("and", None),
                ("check", "Speaker A"),
            ],
        )

    def test_competing_speaker_blocks_tail_join_after_wait(self):
        # The previous turn ends 640 ms before the point, inside the 1000 ms tail
        # window. Touching evidence already blocks edge attribution on main.
        inferred, _, _ = self.run_edge_word(late=False, other_gap=0, wait=True)
        self.assertEqual(
            [(t.text, t.speaker_id) for t in self.turns],
            [(EDGE_PREFIX, "Speaker A"), (EDGE_WORD, None), (EDGE_CONTINUATION, "Speaker A")],
        )
        self.assertEqual(inferred, [])

    def test_conflicting_point_backchannel_is_published_separately(self):
        inferred, _, _ = self.run_edge_word(word="yeah", other_gap=0, late=False, bridge=True)
        self.assertEqual(
            [(t.text, t.speaker_id) for t in self.turns],
            [
                (f"{EDGE_PREFIX} {EDGE_CONTINUATION}", "Speaker A"),
                ("yeah", None),
            ],
        )
        self.assertEqual(inferred, [])
        self.assertTrue(all("speaker_conflict" not in t.to_dict() for t in self.turns))

    def test_unlabelled_guest_points_block_tail_join_without_labelled_neighbour(self):
        # Both points are inside B's segment; a zero-length unit has no strict label.
        config = replace(
            self.config,
            **EDGE_SETTINGS,
            diarizer=lambda config: EdgeWordDiarizer(config, wait=True, other_gap=-40),
        )
        processor = LiveProcessor(config, self.turns.append)
        self.addCleanup(processor.close)
        publish_edge_window(processor, first=True, wait=True)
        self.assertTrue(processor._merger.holding)
        publish_edge_window(processor, parts=[(" guest", 110, 110), (" words", 130, 130)])
        processor.finish()
        self.assertEqual(
            [(t.text, t.speaker_id) for t in self.turns],
            [(EDGE_PREFIX, "Speaker A"), ("guest words", None)],
        )

    def test_point_at_privacy_off_does_not_enter_public_owner_turn(self):
        events = SpeechEvents()
        events.start("causal-test", duck=True)
        events.duck(True, now_ms=EDGE_POINT_MS - 100)
        events.duck(False, now_ms=EDGE_POINT_MS)

        def private(start, end):
            return events.heard_ducked(SimpleNamespace(start_ms=start, end_ms=end))

        self.assertTrue(private(EDGE_POINT_MS, EDGE_POINT_MS))
        self.assertFalse(private(EDGE_POINT_MS, 1926210))
        for late in (True, False):
            with self.subTest(coverage_only=late):
                turns, private_turns = [], []
                config = replace(
                    self.config,
                    **EDGE_SETTINGS,
                    private=private,
                    diarizer=lambda config: EdgeWordDiarizer(config, late=late),
                    on_private_turn_audio=lambda turn, _: private_turns.append(turn),
                )
                processor = LiveProcessor(config, turns.append)
                self.addCleanup(processor.close)
                publish_edge_window(processor)
                processor.finish()
                public = [t for t in turns if not events.heard_ducked(t)]
                self.assertEqual(
                    [(t.text, t.speaker_id) for t in public],
                    [
                        (EDGE_CONTINUATION, "Speaker A"),
                    ],
                )
                self.assertEqual(
                    [(t.text, t.speaker_id) for t in private_turns], [(EDGE_WORD, None)]
                )

    def finalize_stale_negation(self, processor):
        processor._unlabelled_before_ms = 1901
        processor._diarizer.segments = lambda: []
        finalize_edge_window(
            processor,
            1800,
            200,
            [(" Don't", 100, 100), (" stop.", 110, 180)],
            2,
        )
        processor.finish()

    def test_renewal_keeps_zero_length_negation_with_stop(self):
        events = SpeechEvents()
        events.start(self.config.session_id, dismissal=Dismissal())
        stop = SpeakerPriority().is_stop_phrase

        def publish(turn):
            self.turns.append(turn)
            events.transcript(turn, now_ms=turn.end_ms, expect_decision=False)

        processor = LiveProcessor(replace(self.config, turn_break=stop, **EDGE_SETTINGS), publish)
        self.addCleanup(processor.close)
        self.finalize_stale_negation(processor)
        self.assertEqual(
            (
                [t.text for t in self.turns],
                [e["scope"] for e in events.drain() if e["type"] == "dismiss"],
            ),
            (["Don't stop."], []),
        )

    def test_renewal_preserves_held_gap_before_zero_length_word(self):
        gaps = []
        processor = LiveProcessor(
            replace(
                self.config,
                edge_attribution_ms=300,
                turn_merge_gap_ms=1200,
                reply_wait_ms=1200,
                on_post_turn_gap=lambda _, gap: gaps.append(gap),
            ),
            self.turns.append,
        )
        self.addCleanup(processor.close)
        finalize_edge_window(processor, 1000, 200, [(" Check the time.", 0, 200)], 1)
        self.assertTrue(processor._merger.holding)
        self.finalize_stale_negation(processor)
        self.assertEqual(
            gaps,
            [
                {
                    "observed": True,
                    "window_ms": 1200,
                    "silence_ms": 700,
                    "following": "unattributed",
                },
            ],
        )
        self.assertEqual([t.text for t in self.turns], ["Check the time.", "Don't stop."])

    def test_private_status_survives_a_zero_length_word(self):
        events = SpeechEvents()
        events.start(self.config.session_id, duck=True)
        events.duck(True, now_ms=0)
        private_turns = []
        processor = LiveProcessor(
            replace(
                self.config,
                **EDGE_SETTINGS,
                private=lambda start, end: events.heard_ducked(
                    SimpleNamespace(start_ms=start, end_ms=end),
                ),
                on_private_turn_audio=lambda turn, _: private_turns.append(turn),
            ),
            lambda turn: events.transcript(turn, now_ms=turn.end_ms, expect_decision=False),
        )
        self.addCleanup(processor.close)
        processor._diarizer.segments = lambda: []
        finalize_edge_window(
            processor,
            1000,
            120,
            [
                (" Are", 20, 40),
                (" you", 40, 40),
                (" listening?", 40, 100),
            ],
            1,
        )
        processor.finish()
        output = events.drain()
        self.assertEqual([e["action"] for e in output if e["type"] == "privacy"], ["status"])
        self.assertFalse(any(e["type"] == "transcript" for e in output))
        self.assertEqual([turn.text for turn in private_turns], ["Are you listening?"])

    def test_private_exit_window_keeps_group_and_vetoes_zero_length_word_timing(self):
        for privacy_end in (40, 60):
            with self.subTest(privacy_word_end_ms=privacy_end):
                private_turns = []
                processor = LiveProcessor(
                    replace(
                        self.config,
                        **EDGE_SETTINGS,
                        private=lambda *_: True,
                        on_private_turn_audio=lambda turn, _: private_turns.append(turn),
                    ),
                    self.turns.append,
                )
                self.addCleanup(processor.close)
                processor._diarizer.segments = lambda: []
                processor._vad = Mock(available=True, chunk_ms=20)
                processor._frame_private = True
                processor._utterance_vad = bytes(20) + b"\x01" * 80 + bytes(20)
                finalize_edge_window(
                    processor,
                    1000,
                    120,
                    [
                        (" Rightyo,", 20, 40),
                        (" privacy", 40, privacy_end),
                        (" off.", privacy_end, 100),
                    ],
                    1,
                    natural_end=True,
                )
                processor.finish()
                self.assertEqual([t.text for t in private_turns], ["Rightyo, privacy off."])
                (turn,) = private_turns
                if privacy_end == 40:
                    self.assertEqual((turn.acoustic_span_ms, turn.exit_timings), (None, ()))
                    self.assertFalse(turn.recognition_complete)
                else:
                    self.assertEqual(turn.acoustic_span_ms, (1020, 1100))
                    self.assertEqual(len(turn.exit_timings), 3)
                    self.assertTrue(turn.recognition_complete)

    def test_outside_edge_blocker_does_not_overflow_valid_backlog_window(self):
        processor = LiveProcessor(replace(self.config, **EDGE_SETTINGS), self.turns.append)
        self.addCleanup(processor.close)
        processor._diarizer.segments = lambda: []

        def defer_recovery(recovery):
            recovery.expires = float("inf")

        with (
            patch.object(_WindowRecovery, "start", defer_recovery),
            # Leave room for 60 ms of PCM, the base entry and two units with five chars.
            patch("rightyo.live_audio.ASR_HELD_BYTES", 3988),
        ):
            finalize_edge_window(processor, 1000, 60, [(" rejected", -100, 40)], 1)
            recovery = processor._recovery
            self.assertIsNotNone(recovery)
            processor._diarizer.segments = lambda: [
                {"start_ms": 1850, "end_ms": 1950, "speaker": 2},
            ]
            finalize_edge_window(processor, 2000, 60, [(" a", 0, 0), (" go", 20, 50)], 2)
            packet = processor._waiting[-1]
            self.assertFalse(packet.overflow, "the valid 3988-byte window became a loss barrier")
            self.assertEqual(packet.held_bytes(), 3988)
            self.transcribe.return_value = document(0, 40, " Recovered.")
            recovery._run()
            processor.finish()
        self.assertEqual([t.text for t in self.turns], ["Recovered.", "a go"])
        self.assertEqual(processor.skipped_utterances, 0)

    def test_labelled_guest_word_does_not_join_either_owner_clause(self):
        self.run_edge_word(late=False, other_gap=-20, word_ms=20)
        self.assertEqual(
            [(t.text, t.speaker_id) for t in self.turns],
            [
                (EDGE_PREFIX, "Speaker A"),
                (EDGE_WORD, "Speaker B"),
                (EDGE_CONTINUATION, "Speaker A"),
            ],
        )

    def test_overlapping_continuation_does_not_join_owner(self):
        self.run_edge_word(late=False, other_gap=-100)
        self.assertEqual(
            [(t.text, t.speaker_id, t.overlap) for t in self.turns],
            [
                (EDGE_PREFIX, "Speaker A", False),
                (EDGE_WORD, None, False),
                ("check", None, True),
                ("the next item as well.", "Speaker A", False),
            ],
        )

    def test_multiword_unlabelled_speech_stays_separate(self):
        inferred, _, _ = self.run_edge_word(word="some other words")
        self.assertEqual(
            [(t.text, t.speaker_id) for t in self.turns],
            [
                (EDGE_PREFIX, "Speaker A"),
                ("some other words", None),
                (EDGE_CONTINUATION, "Speaker A"),
            ],
        )
        self.assertEqual(inferred, [])

    def test_stop_and_dismissal_stay_separate_from_zero_length_edge(self):
        for word, continuation in (
            ("stop", EDGE_CONTINUATION),
            (EDGE_WORD, "stop"),
            ("quiet", EDGE_CONTINUATION),
            (EDGE_WORD, "forget it"),
        ):
            with self.subTest(word=word, continuation=continuation):
                self.turns.clear()
                self.run_edge_word(late=False, word=word, continuation=continuation)
                self.assertEqual([t.text for t in self.turns], [EDGE_PREFIX, word, continuation])

    def test_dismissal_with_zero_length_space_stays_separate_from_edge_word(self):
        config = replace(
            self.config,
            **EDGE_SETTINGS,
            diarizer=lambda config: EdgeWordDiarizer(config, late=False),
            turn_break=dismissal_shaped,
        )
        processor = LiveProcessor(config, self.turns.append)
        self.addCleanup(processor.close)
        publish_edge_window(
            processor,
            parts=[(" and", 110, 110), (" forget", 170, 730), (" ", 730, 730), ("it", 730, 950)],
        )
        processor.finish()
        self.assertEqual(
            [(t.text, t.speaker_id) for t in self.turns],
            [
                ("and", None),
                ("forget it", "Speaker A"),
            ],
        )

    def feed(self, frame, count):
        for _ in range(count):
            self.processor.push_pcm16(frame)

    def test_silence_does_not_decode_and_memory_is_bounded(self):
        self.feed(SILENCE, 1000)
        self.assertEqual(self.processor.buffered_audio_bytes, 240 * 32)
        self.processor.finish()
        self.transcribe.assert_not_called()
        self.assertEqual(self.turns, [])
        self.assertEqual(self.processor.buffered_audio_bytes, 0)

    def test_endpoint_waits_for_native_lookahead_preserves_preroll(self):
        self.feed(SILENCE, 20)
        self.feed(VOICE, 10)
        self.feed(SILENCE, 71)
        self.assertEqual(self.turns, [])
        self.feed(SILENCE, 1)
        self.assertEqual(len(self.turns), 1)
        turn = self.turns[0]
        self.assertEqual(turn.speaker_id, "Speaker A")
        self.assertEqual((turn.start_ms, turn.end_ms), (160, 360))
        self.assertEqual(turn.provenance, "causal-replay")
        self.assertTrue(turn.finalized)
        self.assertEqual(len(self.transcribe.call_args.args[1]), (240 + 200 + 1440) * 32)

    def test_second_utterance_has_global_offsets_same_native_stream(self):
        native = self.processor._diarizer
        self.feed(VOICE, 10)
        self.feed(SILENCE, 72)
        self.feed(VOICE, 10)
        self.feed(SILENCE, 72)
        self.assertIs(self.processor._diarizer, native)
        self.assertEqual([t.start_ms for t in self.turns], [0, 1640])
        self.assertEqual([t.speaker_id for t in self.turns], ["Speaker A", "Speaker A"])
        self.assertEqual([t.utterance_id for t in self.turns], ["live-1", "live-2"])

    def test_long_speech_audio_window_is_bounded(self):
        self.feed(VOICE, 620)
        self.assertEqual(len(self.turns), 1)
        self.assertEqual(len(self.transcribe.call_args.args[1]), 12000 * 32)
        self.assertLessEqual(self.processor.buffered_audio_bytes, 12000 * 32)

    def hold_at_utterance_cap(self, *, merge_gap_ms=3000, **settings):
        self.reports, self.gaps = [], []
        config = replace(
            self.config,
            turn_merge_gap_ms=merge_gap_ms,
            reply_wait_ms=1200,
            report=self.reports.append,
            on_post_turn_gap=lambda _, gap: self.gaps.append(gap),
            **settings,
        )
        self.processor = LiveProcessor(config, self.turns.append)
        self.addCleanup(self.processor.close)
        self.transcribe.return_value = document(0, 11800, " Rightyo, check the first item.")
        self.feed(VOICE, 600)
        self.assertEqual(self.processor.received_ms, 12000)
        self.assertEqual(self.turns, [])

    def input_stalled(self, *durations_ms):
        # Exercise the old timeout action when running this regression against the baseline.
        stall = getattr(self.processor, "input_stalled", None)
        for duration in durations_ms:
            if stall is None:
                self.processor.release_pending()
            else:
                stall(duration)

    def test_input_stall_releases_once_after_remaining_hold(self):
        self.hold_at_utterance_cap()
        # The first poll at or after 11800 + 3000 - 12000 = 2800 ms.
        self.input_stalled(*range(100, 2800, 250))
        self.assertEqual(self.turns, [])
        self.assertEqual(self.reports, [])
        self.input_stalled(2850, 3100)
        self.assertEqual(len(self.turns), 1)
        self.assertEqual(
            self.reports, ["turn_hold released reason=input_stall stalled_ms=2850 hold_ms=3000"]
        )
        self.assertEqual(self.processor.received_ms, 12000)

    def test_input_stall_release_leaves_unreceived_gap_unobserved(self):
        self.hold_at_utterance_cap(merge_gap_ms=2000)
        self.input_stalled(1850)
        self.assertEqual(len(self.turns), 1)
        self.assertEqual(self.gaps, [])

    def test_input_stall_does_not_freeze_owner_gap_before_stream_resumes(self):
        owner = Mock(side_effect=lambda turn: turn["speaker"] == "Speaker A")
        self.hold_at_utterance_cap(merge_gap_ms=2000, turn_owner_pause_ms=5000, turn_owner=owner)
        self.processor._diarizer.segments = lambda: [
            {"start_ms": 0, "end_ms": 12140, "speaker": 1},
            {"start_ms": 12140, "end_ms": 12500, "speaker": 2},
        ]
        self.input_stalled(2000)
        self.assertEqual(self.turns, [])
        owner_checks_at_resume = owner.call_count
        self.transcribe.return_value = document(150, 350, " Speaker B answers.")
        self.feed(SILENCE, 7)
        self.feed(VOICE, 10)
        self.feed(SILENCE, 72)
        self.assertEqual([turn.speaker_id for turn in self.turns], ["Speaker A"])
        self.assertEqual(self.gaps[0]["following"], "different_speaker")
        self.assertEqual(self.gaps[0]["silence_ms"], 340)
        self.assertEqual(owner_checks_at_resume, 1)

    def test_input_stall_hard_cap_leaves_open_utterance_unfinalized(self):
        self.hold_at_utterance_cap()
        self.feed(VOICE, 1)
        # The virtual clock has passed the deadline, but the continuation is open.
        self.input_stalled(250, 2900)
        self.assertEqual(self.turns, [])
        self.input_stalled(3000, 3250)
        self.assertEqual(len(self.turns), 1)
        self.assertEqual(self.gaps, [])
        self.transcribe.assert_called_once()
        self.assertEqual(len(self.reports), 1)
        self.transcribe.return_value = document(0, 20, " Continue.")
        self.processor.finish()
        self.assertEqual(
            [turn.text for turn in self.turns], ["Rightyo, check the first item.", "Continue."]
        )

    def test_brief_input_stall_then_different_speaker_observes_gap(self):
        self.hold_at_utterance_cap()
        self.processor._diarizer.segments = lambda: [
            {"start_ms": 0, "end_ms": 12140, "speaker": 1},
            {"start_ms": 12140, "end_ms": 12500, "speaker": 2},
        ]
        self.input_stalled(100, 200, 300)
        self.transcribe.return_value = document(150, 350, " Speaker B continues.")
        self.feed(SILENCE, 7)
        self.feed(VOICE, 10)
        self.feed(SILENCE, 72)
        self.assertEqual([turn.speaker_id for turn in self.turns], ["Speaker A"])
        self.assertEqual([gap["observed"] for gap in self.gaps], [True])
        self.assertEqual(self.gaps[0]["following"], "different_speaker")
        self.processor.finish()
        self.assertEqual([turn.speaker_id for turn in self.turns], ["Speaker A", "Speaker B"])
        self.assertEqual(self.reports, [])

    def test_brief_input_stall_then_privacy_end_settles_held_turn(self):
        for private in (False, True):
            with self.subTest(private=private):
                self.turns.clear()
                self.hold_at_utterance_cap(private=lambda *_: private)
                self.input_stalled(250)
                self.assertEqual(self.turns, [])
                self.processor._settle_held_at_privacy_end()
                self.assertEqual(len(self.turns), 0 if private else 1)
                self.assertEqual(self.reports, [])
                self.processor.finish()
                self.assertEqual(len(self.turns), 0 if private else 1)

    def test_input_stall_diagnostic_is_withheld_for_private_turn(self):
        self.hold_at_utterance_cap(private=lambda *_: True)
        self.input_stalled(250)
        self.assertEqual(self.turns, [])
        self.input_stalled(3000)
        self.assertEqual(len(self.turns), 1)
        self.assertEqual(self.reports, [])

    def test_brief_input_stall_preserves_delayed_recognition_continuation(self):
        # Keep the first finalized window queued as if it were behind an ASR retry.
        original = LiveProcessor._drain_results
        with patch.object(LiveProcessor, "_drain_results"):
            self.hold_at_utterance_cap()
            self.input_stalled(100, 200, 300)
        original(self.processor)
        self.transcribe.return_value = document(150, 350, " Continue.")
        self.feed(SILENCE, 7)
        self.feed(VOICE, 11)
        self.processor.finish()
        self.assertEqual(
            [turn.text for turn in self.turns], ["Rightyo, check the first item. Continue."]
        )
        self.assertEqual(self.reports, [])

    def test_queued_input_stall_keeps_continuation_opened_during_recovery(self):
        def defer_recovery(recovery):
            recovery.expires = float("inf")

        first = "Rightyo, check the first item."
        # Exercise both the hold deadline and a stale hard cap.
        for stalled_ms in (3000, 3200):
            with self.subTest(stalled_ms=stalled_ms):
                self.turns.clear()
                self.transcribe.side_effect = [
                    document(-100, 11800, " Rejected timing."),
                    document(0, 11800, " " + first),
                    document(150, 350, " Continue."),
                ]
                with patch.object(_WindowRecovery, "start", defer_recovery):
                    self.hold_at_utterance_cap(
                        merge_gap_ms=2000,
                        turn_owner_pause_ms=3200,
                        turn_owner=lambda turn: turn["speaker"] == "Speaker A",
                    )
                    recovery = self.processor._recovery
                    self.assertIsNotNone(recovery)
                    self.input_stalled(stalled_ms)
                    self.feed(SILENCE, 7)
                    self.feed(VOICE, 10)
                    recovery._run()
                    self.feed(VOICE, 1)
                self.processor.finish()
                self.assertEqual([turn.text for turn in self.turns], [first + " Continue."])

    def test_input_stall_waits_for_recovery_and_applies_latest_timeout_on_resume(self):
        def defer_recovery(recovery):
            recovery.expires = float("inf")

        first = "Rightyo, check the first item."
        for reply, expected in (("Continue.", [first + " Continue."]), ("Yeah.", [first, "Yeah."])):
            with self.subTest(reply=reply):
                self.turns.clear()
                self.hold_at_utterance_cap(
                    merge_gap_ms=2000,
                    turn_owner_pause_ms=5000,
                    turn_owner=lambda turn: turn["speaker"] == "Speaker A",
                    turn_bridge_backchannels=True,
                )
                if reply == "Yeah.":
                    self.processor._diarizer.segments = lambda: [
                        {"start_ms": 0, "end_ms": 12140, "speaker": 1},
                        {"start_ms": 12140, "end_ms": 12500, "speaker": 2},
                    ]
                self.transcribe.return_value = document(-100, 350, " Rejected timing.")
                with patch.object(_WindowRecovery, "start", defer_recovery):
                    self.feed(SILENCE, 7)
                    self.feed(VOICE, 10)
                    self.feed(SILENCE, 72)
                    recovery = self.processor._recovery
                    self.assertIsNotNone(recovery)
                    self.assertEqual(self.processor.received_ms, 13780)
                    # The newer stall expires both the original and a joined hold, below the cap.
                    self.input_stalled(250, 3600)
                    self.assertEqual(self.turns, [])
                    self.transcribe.return_value = document(150, 350, " " + reply)
                    recovery._run()
                    self.feed(SILENCE, 1)
                self.assertEqual([turn.text for turn in self.turns], expected)
                self.assertEqual(
                    [report for report in self.reports if "reason=input_stall" in report],
                    ["turn_hold released reason=input_stall stalled_ms=3600 hold_ms=5000"],
                )
                self.processor.finish()
                self.assertEqual([turn.text for turn in self.turns], expected)

    def test_arbitrary_pcm_boundaries_reassemble_without_loss(self):
        self.processor.push_pcm16(VOICE[:10])
        self.assertEqual(self.processor.received_ms, 0)
        self.processor.push_pcm16(VOICE[10:])
        self.assertEqual(self.processor._diarizer.frames, [VOICE])
        self.transcribe.return_value = document(0, 20)
        self.processor.finish()
        self.assertTrue(self.processor._diarizer.flushed)
        self.assertEqual(len(self.turns), 1)

    def test_close_discards_tail_no_decision_no_flush(self):
        self.feed(VOICE, 5)
        self.processor.close()
        self.processor.finish()
        self.assertFalse(self.processor._diarizer.flushed)
        self.transcribe.assert_not_called()
        self.assertEqual(self.turns, [])
        with self.assertRaisesRegex(LiveAudioError, "closed"):
            self.processor.push_pcm16(VOICE)

    def test_finish_tail_uses_final_native_probabilities(self):
        self.feed(VOICE, 10)
        self.processor.finish()
        self.assertTrue(self.processor.closed)
        self.assertTrue(self.processor._diarizer.flushed)
        self.assertEqual(len(self.turns), 1)

    def test_failure_is_explicit_cancels_and_clears_pcm(self):
        self.processor._diarizer.push = Mock(side_effect=LiveAudioError("Local diarizer failed"))
        with self.assertRaisesRegex(LiveAudioError, "diarizer failed"):
            self.processor.push_pcm16(VOICE)
        self.assertTrue(self.processor.failed)
        self.assertTrue(self.processor.closed)
        self.assertEqual(self.processor.buffered_audio_bytes, 0)
        self.assertEqual(self.turns, [])

    def test_asr_failure_does_not_fabricate_final(self):
        self.transcribe.side_effect = LiveAudioError("Local recognizer failed")
        self.feed(VOICE, 10)
        with self.assertRaisesRegex(LiveAudioError, "recognizer failed"):
            self.processor.finish()
        self.assertTrue(self.processor.failed)
        self.assertTrue(self.processor.closed)
        self.assertEqual(self.turns, [])

    def test_stop_cancels_active_asr_and_cannot_register_after_close(self):
        process = Mock()
        process.poll.return_value = None
        self.processor._register_asr(process)
        self.processor.close()
        process.terminate.assert_called_once()
        with self.assertRaisesRegex(LiveAudioError, "stopped"):
            self.processor._register_asr(process)

    def test_stop_interrupts_real_blocked_recognizer_process(self):
        self.asr.stop()
        executable = Path(self.directory.name) / "slow-recognizer"
        executable.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n")
        executable.chmod(0o700)
        self.processor.close()
        self.processor = LiveProcessor(
            LiveConfig(**(vars(self.config) | {"whisper_executable": executable})),
            self.turns.append,
        )
        self.addCleanup(self.processor.close)
        self.feed(VOICE, 10)
        failures = []

        def finalize():
            try:
                self.processor.finish()
            except LiveAudioError as error:
                failures.append(str(error))

        thread = threading.Thread(target=finalize)
        thread.start()
        deadline = time.monotonic() + 3
        while self.processor._asr_process is None and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertIsNotNone(self.processor._asr_process)
        started = time.monotonic()
        self.processor.close()
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertLess(time.monotonic() - started, 3)
        self.assertEqual(len(failures), 1)
        self.assertEqual(self.turns, [])
        self.assertEqual(self.processor.buffered_audio_bytes, 0)

    def test_invalid_frame_fails_closed(self):
        for bad in (b"x", bytes(32002), bytearray(VOICE)):
            processor = LiveProcessor(self.config, self.turns.append)
            with self.assertRaises(LiveAudioError):
                processor.push_pcm16(bad)
            self.assertTrue(processor.failed)
            self.assertTrue(processor.closed)

    def test_unbounded_default_accepts_an_utterance_three_hours_into_the_stream(self):
        self.assertIsNone(self.config.session_budget_ms)
        self.feed(SILENCE, 100)
        # Advance the stream clock instead of computing 540,000 synthetic RMS frames;
        # every later offset is derived from this clock exactly as in a real session.
        self.processor._received_ms = THREE_HOURS_MS
        diarizer = self.processor._diarizer
        diarizer.segments = lambda: [{"start_ms": 0, "end_ms": THREE_HOURS_MS + 2000, "speaker": 1}]
        self.feed(VOICE, 10)
        self.feed(SILENCE, 72)
        self.assertEqual(len(self.turns), 1)
        self.assertEqual(self.turns[0].start_ms, THREE_HOURS_MS - 240)
        self.assertEqual(self.turns[0].end_ms, THREE_HOURS_MS - 240 + 200)
        self.assertEqual(self.turns[0].speaker_id, "Speaker A")
        self.assertEqual(self.processor.received_ms, THREE_HOURS_MS + 82 * 20)
        self.assertFalse(self.processor.failed)
        self.assertLessEqual(self.processor.buffered_audio_bytes, 240 * BYTES_PER_MS)

    def test_configured_budget_ends_at_the_stream_boundary(self):
        config = LiveConfig(**(vars(self.config) | {"session_budget_ms": 2000}))
        processor = LiveProcessor(config, self.turns.append)
        self.addCleanup(processor.close)
        for _ in range(100):
            processor.push_pcm16(SILENCE)
        self.assertEqual(processor.received_ms, 2000)
        self.assertFalse(processor.failed)
        with self.assertRaisesRegex(LiveAudioError, "duration limit"):
            processor.push_pcm16(SILENCE)
        self.assertTrue(processor.failed)
        self.assertTrue(processor.closed)
        # Unframed partial bytes count toward the budget before they form a frame.
        partial = LiveProcessor(config, self.turns.append)
        self.addCleanup(partial.close)
        for _ in range(99):
            partial.push_pcm16(SILENCE)
        partial.push_pcm16(SILENCE[:320])
        with self.assertRaisesRegex(LiveAudioError, "duration limit"):
            partial.push_pcm16(SILENCE)
        self.assertEqual(self.turns, [])

    def test_session_budget_must_be_a_positive_integer_or_absent(self):
        for invalid in (0, -1, True, 1.5, "60", 2000.0):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(LiveAudioError, "budget"):
                LiveConfig(**(vars(self.config) | {"session_budget_ms": invalid}))
        config = LiveConfig(**(vars(self.config) | {"session_budget_ms": THREE_HOURS_MS * 8}))
        self.assertEqual(config.session_budget_ms, THREE_HOURS_MS * 8)

    def test_configuration_requires_explicit_local_assets_and_limits(self):
        with self.assertRaisesRegex(LiveAudioError, "existing"):
            LiveConfig("test", "/missing", "/missing", "/missing", "/missing")
        for name, value in (
            ("energy_threshold", float("nan")),
            ("hangover_ms", 200),
            ("max_utterance_ms", 300000),
            ("timeout_seconds", True),
        ):
            values = vars(self.config) | {name: value}
            with self.assertRaises(LiveAudioError):
                LiveConfig(**values)

    def private_samples_sent_to_asr(self, marks):
        return [
            value
            for call in self.transcribe.call_args_list
            for value in array.array("h", call.args[1])
            if value in marks
        ]

    def test_privacy_off_silences_private_pre_roll_and_partial_audio(self):
        # #242 round 18: quiet audio heard while private waits in the pre-roll (and a part
        # frame in the buffer) with no utterance open; none may lead the next public one.
        quiet = array.array("h", [77] * 320).tobytes()
        self.feed(quiet, 12)
        self.processor.push_pcm16(quiet[:320])
        # Stamped on the controller's clock: all audio received so far, the part frame too.
        self.processor.reset_speakers(12 * FRAME_BYTES + 320)
        self.feed(VOICE, 20)
        self.feed(SILENCE, 73)
        self.assertEqual(self.transcribe.call_count, 1)
        self.assertEqual(self.private_samples_sent_to_asr({77}), [])
        # Public audio is kept: the stream offsets are unchanged and the speech is all there.
        pcm = array.array("h", self.transcribe.call_args.args[1])
        self.assertEqual(pcm.count(5000), 20 * 320)

    def test_privacy_off_silences_the_private_start_of_an_open_utterance(self):
        # The same with speech heard while private still open when privacy ends.
        private = array.array("h", [4321] * 320).tobytes()
        self.feed(SILENCE, 5)
        self.feed(private, 10)
        self.processor.reset_speakers(15 * FRAME_BYTES)
        self.feed(VOICE, 10)
        self.feed(SILENCE, 72)
        self.assertEqual(self.transcribe.call_count, 1)
        self.assertEqual(self.private_samples_sent_to_asr({4321}), [])
        self.assertEqual(array.array("h", self.transcribe.call_args.args[1]).count(5000), 3200)

    def test_audio_pushed_after_the_privacy_end_is_kept(self):
        # Applied in stream order, not when called: audio stamped after the end is public.
        self.processor.reset_speakers(0)
        self.feed(VOICE, 10)
        self.feed(SILENCE, 72)
        self.assertEqual(array.array("h", self.transcribe.call_args.args[1]).count(5000), 3200)

    def test_the_frame_straddling_the_privacy_end_is_silenced_before_it_is_processed(self):
        # #242 round 19: the end falls 10 ms into a frame that ends a private utterance (the
        # hangover finalizes it there). Its private prefix, and the private speech buffered
        # before it, are silenced before the diarizer, the voiced check or ASR see the frame.
        speech = array.array("h", [4321] * 320).tobytes()
        quiet = array.array("h", [77] * 320).tobytes()
        self.feed(SILENCE, 5)
        self.feed(speech, 10)
        self.feed(quiet, 71)
        self.processor.reset_speakers(86 * FRAME_BYTES + 10 * BYTES_PER_MS)
        self.transcribe.assert_not_called()
        straddling = quiet[: 10 * BYTES_PER_MS] + bytes(FRAME_BYTES - 10 * BYTES_PER_MS)
        self.processor.push_pcm16(straddling)
        self.assertEqual(self.transcribe.call_count, 1)
        self.assertEqual(self.private_samples_sent_to_asr({4321, 77}), [])
        self.assertEqual(self.processor._diarizer.frames[-1], bytes(FRAME_BYTES))

    def test_finish_silences_audio_heard_before_a_privacy_end_not_yet_reached(self):
        # The tail and the open utterance are finalized by `finish` without a further frame;
        # the end stamped at the very end of the audio is applied there.
        speech = array.array("h", [4321] * 320).tobytes()
        self.feed(SILENCE, 2)
        self.feed(speech, 5)
        self.processor.push_pcm16(speech[:30])  # under 1 ms: the fake timeline stays in bounds
        self.processor.reset_speakers()
        self.processor.finish()
        self.assertEqual(self.transcribe.call_count, 1)
        self.assertEqual(self.private_samples_sent_to_asr({4321}), [])

    def test_a_privacy_end_set_while_one_is_taken_is_kept(self):
        # Set on the host thread and taken on the audio thread under one lock, so a second end
        # stamped while a frame takes the first is never cleared unapplied.
        self.processor.reset_speakers(FRAME_BYTES // 2)
        with self.processor._private_lock:
            setter = threading.Thread(target=self.processor.reset_speakers, args=(3 * FRAME_BYTES,))
            setter.start()
            setter.join(0.2)
            self.assertTrue(setter.is_alive())
        setter.join(5)
        self.feed(SILENCE, 1)  # the merged end lies past this frame: kept for a later one
        self.assertEqual(self.processor._private_until, 3 * FRAME_BYTES)
        self.feed(SILENCE, 3)
        self.assertIsNone(self.processor._private_until)


class NativeStartupCancellationTests(unittest.TestCase):
    """A real sleeping Python child stands in for model initialization."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        asset = Path(self.directory.name) / "supplied-local-asset"
        asset.touch()
        self.stop = threading.Event()
        self.config = LiveConfig(
            "cancel-startup",
            asset,
            asset,
            asset,
            asset,
            provenance="causal-replay",
            cancelled=self.stop.is_set,
        )
        self.children = []
        self.real_popen = subprocess.Popen
        self.addCleanup(self.reap_children)

    def reap_children(self):
        for child in self.children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=2)
            for stream in (child.stdin, child.stdout):
                if stream is not None:
                    stream.close()

    def spawn_sleeping_child(self, _command, **options):
        child = self.real_popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            **options,
        )
        self.children.append(child)
        return child

    def spawn_ready_then_sleeping_child(self, _command, **options):
        child = self.real_popen(
            [
                sys.executable,
                "-c",
                "import time; print('{\"ok\":true}',flush=True); time.sleep(30)",
            ],
            **options,
        )
        self.children.append(child)
        return child

    def cancel_shortly(self):
        timer = threading.Timer(0.1, self.stop.set)
        timer.start()
        self.addCleanup(timer.join)

    def test_cancel_before_start_does_not_spawn_child(self):
        self.stop.set()
        with patch("rightyo.live_audio.subprocess.Popen") as spawn:
            with self.assertRaisesRegex(LiveAudioError, "stopped"):
                _Diarizer(self.config)
        spawn.assert_not_called()

    def test_stop_interrupts_real_child_initialization_and_reaps_it(self):
        self.cancel_shortly()
        started = time.monotonic()
        with patch("rightyo.live_audio.subprocess.Popen", self.spawn_sleeping_child):
            with self.assertRaisesRegex(LiveAudioError, "stopped"):
                _Diarizer(self.config)
        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual(len(self.children), 1)
        self.assertIsNotNone(self.children[0].poll())

    def test_stop_interrupts_waiting_for_native_response_and_reaps_it(self):
        with patch("rightyo.live_audio.subprocess.Popen", self.spawn_ready_then_sleeping_child):
            diarizer = _Diarizer(self.config)
        self.addCleanup(diarizer.close)
        self.cancel_shortly()
        started = time.monotonic()
        with self.assertRaisesRegex(LiveAudioError, "stopped"):
            diarizer.segments()
        self.assertLess(time.monotonic() - started, 1)
        self.assertIsNotNone(self.children[0].poll())

    def test_cancel_guard_must_be_callable(self):
        with self.assertRaisesRegex(LiveAudioError, "cancellation guard"):
            LiveConfig(**(vars(self.config) | {"cancelled": True}))


def _native_stream(segments, pushed_bytes):
    """A ctypes-free stand-in: no library is loaded and no model is provisioned."""
    stream = _NativeStream.__new__(_NativeStream)
    stream.model = ctypes.c_void_p(1)
    stream.stream = ctypes.c_void_p(1)
    stream.pushed_bytes = pushed_bytes
    pushed = []

    def list_segments(_stream, _model, output, _capacity, count):
        count._obj.value = len(segments)
        if output is not None:
            for slot, (start, end, speaker) in zip(output, segments):
                slot.start_time, slot.end_time, slot.speaker = start, end, speaker
        return 0

    def push(_stream, _floats, samples, _rate):
        pushed.append(samples)
        return 0

    stream.lib = Mock(
        nemo_speech_diar_segments=list_segments, nemo_speech_diar_stream_push_f32=push
    )
    return stream, pushed


class NativeSegmentBoundTests(unittest.TestCase):
    def test_segment_times_are_bounded_by_pushed_audio_not_a_fixed_ceiling(self):
        three_hours = THREE_HOURS_MS * BYTES_PER_MS
        stream, _ = _native_stream([(10799.0, 10800.9, 1)], three_hours)
        self.assertEqual(
            stream.segments(), [{"start_ms": 10799000, "end_ms": 10800900, "speaker": 1}]
        )
        for segments, pushed in (
            ([(10799.0, 10801.5, 1)], three_hours),
            ([(0.5, 5.0, 1)], 0),
            ([(0.5, 5.0, 1)], 3 * 1000 * BYTES_PER_MS),
            ([(0.5, 5.0, 9)], 10 * 1000 * BYTES_PER_MS),
        ):
            stream, _ = _native_stream(segments, pushed)
            with self.subTest(segments=segments, pushed=pushed):
                with self.assertRaisesRegex(LiveAudioError, "Invalid local diarizer result"):
                    stream.segments()
        stream, _ = _native_stream([(0.5, 5.0, 1)], 5 * 1000 * BYTES_PER_MS)
        self.assertEqual(stream.segments(), [{"start_ms": 500, "end_ms": 5000, "speaker": 1}])

    def test_worker_failures_are_value_free_and_carry_no_reason_codes(self):
        for line, expected in (
            (b'{"ok":false,"reason":"timeline-limit"}\n', LiveAudioError),
            (b'{"ok":false,"reason":"private-detail"}\n', LiveAudioError),
            (b'{"ok":false}\n', LiveAudioError),
        ):
            with self.subTest(line=line):
                reader, writer = os.pipe()
                diarizer = _Diarizer.__new__(_Diarizer)
                diarizer.timeout = 1
                diarizer.cancelled = lambda: False
                diarizer.process = Mock(stdout=os.fdopen(reader, "rb", buffering=0))
                diarizer.buffer = bytearray()
                os.write(writer, line)
                os.close(writer)
                try:
                    with self.assertRaises(expected) as error:
                        diarizer._receive()
                    self.assertIs(type(error.exception), expected)
                    self.assertNotIn("private-detail", str(error.exception))
                finally:
                    diarizer.process.stdout.close()

    def test_push_advances_the_bound_by_the_audio_actually_pushed(self):
        stream, pushed = _native_stream([(0.0, 1.5, 1)], 0)
        with self.assertRaises(LiveAudioError):
            stream.segments()
        stream.push(bytes(1000 * BYTES_PER_MS))
        self.assertEqual(pushed, [16000])
        self.assertEqual(stream.pushed_bytes, 1000 * BYTES_PER_MS)
        self.assertEqual(stream.segments(), [{"start_ms": 0, "end_ms": 1500, "speaker": 1}])


SEGMENT_MS = 300  # a speaker change every 300 ms: far denser than real conversation


def _session_timeline(until_ms):
    """Contiguous segments cycling three speakers, as the native stream would report."""
    return [
        (start / 1000, min(start + SEGMENT_MS, until_ms) / 1000, start // SEGMENT_MS % 3 + 1)
        for start in range(0, until_ms, SEGMENT_MS)
    ]


def _as_dicts(segments):
    return [
        {"start_ms": round(start * 1000), "end_ms": round(end * 1000), "speaker": speaker}
        for start, end, speaker in segments
    ]


class WindowedTimelineTests(unittest.TestCase):
    """#54: a simulated multi-hour session; no library, model or audio is involved."""

    def test_multi_hour_session_never_hits_a_segment_limit_and_stays_bounded(self):
        bound = TIMELINE_WINDOW_MS // SEGMENT_MS + 1
        for hours in (1, 3, 6):
            now = hours * 60 * 60 * 1000 + 170  # not aligned to a segment boundary
            full = _session_timeline(now)
            stream, _ = _native_stream(full, now * BYTES_PER_MS)
            window = stream.segments()
            with self.subTest(hours=hours, session_segments=len(full)):
                self.assertGreater(len(full), 18000 if hours > 1 else 11000)
                self.assertLessEqual(len(window), bound)
                self.assertEqual(window, [s for s in _as_dicts(full) if s["end_ms"] > now - 60000])
                # The segment straddling the cutoff is kept; the one before it is not.
                self.assertLess(window[0]["start_ms"], now - TIMELINE_WINDOW_MS)

    def test_attribution_over_any_utterance_matches_the_whole_session_timeline(self):
        now = 6 * 60 * 60 * 1000 + 170
        full = _as_dicts(_session_timeline(now))
        stream, _ = _native_stream(_session_timeline(now), now * BYTES_PER_MS)
        window = stream.segments()
        # Words anywhere an un-finalized utterance can reach (15 s plus a tail), at and
        # across segment boundaries, plus words spanning the whole utterance.
        earliest = now - 15000 - 40
        probes = [(start, start + 200) for start in range(earliest, now - 200, 397)]
        probes += [(earliest + 140, earliest + 160), (earliest, now), (now - 300, now)]
        for start, end in probes:
            with self.subTest(start=start, end=end):
                self.assertEqual(_attribute(start, end, window), _attribute(start, end, full))
        self.assertIn(("Speaker C", False), {_attribute(s, e, window) for s, e in probes})

    def test_a_quiet_window_keeps_one_segment_so_provenance_is_unchanged(self):
        now = 2 * 60 * 60 * 1000
        stream, _ = _native_stream([(1.0, 2.0, 2), (5.0, 9.0, 1)], now * BYTES_PER_MS)
        self.assertEqual(stream.segments(), [{"start_ms": 5000, "end_ms": 9000, "speaker": 1}])
        stream, _ = _native_stream([], now * BYTES_PER_MS)
        self.assertEqual(stream.segments(), [])

    def test_processor_turns_match_a_whole_session_timeline_across_hours(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "supplied-local-runtime"
        path.touch()
        results = {}
        for mode in ("window", "full"):
            turns = []
            clock = {}

            class SessionDiarizer:
                def __init__(self, _config):
                    pass

                def push(self, _pcm):
                    pass

                def segments(self):
                    now = clock["processor"].received_ms
                    if mode == "full":
                        return _as_dicts(_session_timeline(now))
                    stream, _ = _native_stream(_session_timeline(now), now * BYTES_PER_MS)
                    return stream.segments()

                finish = segments

                def close(self):
                    pass

            config = LiveConfig("windowed", path, path, path, path, diarizer=SessionDiarizer)
            # The whole-session baseline exceeds the per-response bound by design; only
            # the comparison run skips that check.
            check = patch("rightyo.live_audio._check_timeline") if mode == "full" else nullcontext()
            with check, patch("rightyo.live_audio._transcribe", return_value=document()):
                processor = LiveProcessor(config, turns.append)
                clock["processor"] = processor
                for hours in (1, 2, 4):
                    # Advance the stream clock instead of computing millions of RMS frames.
                    processor._received_ms = hours * 60 * 60 * 1000 + 40 * hours
                    for _ in range(10):
                        processor.push_pcm16(VOICE)
                    for _ in range(72):
                        processor.push_pcm16(SILENCE)
                processor.close()
            results[mode] = turns
        self.assertEqual(len(results["window"]), 3)
        self.assertEqual(results["window"], results["full"])
        # Both attributed and boundary-straddling (unknown) words occur.
        speakers = [t.speaker_id for t in results["window"]]
        self.assertIn(None, speakers)
        self.assertTrue(any(speakers))


class ConservativeAlignmentTests(unittest.TestCase):
    def test_channel_ids_are_not_reassigned_when_only_returning_speaker_is_present(self):
        timeline = [{"start_ms": 10000, "end_ms": 12000, "speaker": 2}]
        self.assertEqual(_attribute(10100, 11900, timeline), ("Speaker B", False))

    def test_gap_or_speaker_change_never_uses_majority_assignment(self):
        self.assertEqual(
            _attribute(
                0,
                1000,
                [
                    {"start_ms": 0, "end_ms": 900, "speaker": 1},
                    {"start_ms": 900, "end_ms": 1000, "speaker": 2},
                ],
            ),
            (None, False),
        )
        self.assertEqual(
            _attribute(
                0,
                1000,
                [
                    {"start_ms": 0, "end_ms": 990, "speaker": 1},
                ],
            ),
            (None, False),
        )

    def test_overlap_is_unknown_and_flagged(self):
        self.assertEqual(
            _attribute(
                100,
                200,
                [
                    {"start_ms": 0, "end_ms": 300, "speaker": 1},
                    {"start_ms": 100, "end_ms": 250, "speaker": 2},
                ],
            ),
            (None, True),
        )

    def test_tokens_reconstruct_complete_words_including_zero_time_punctuation(self):
        value = document(0, 600, " Hello world.")
        value["transcription"][0]["tokens"] = [
            {"text": "[_BEG_]"},
            {"text": " Hel", "offsets": {"from": 100, "to": 150}},
            {"text": "lo", "offsets": {"from": 150, "to": 200}},
            {"text": " world", "offsets": {"from": 300, "to": 500}},
            {"text": ".", "offsets": {"from": 500, "to": 500}},
            {"text": "[_TT_30]"},
        ]
        self.assertEqual(
            _units(value, 600),
            [
                {"text": " Hello", "start_ms": 100, "end_ms": 200},
                {"text": " world.", "start_ms": 300, "end_ms": 500},
            ],
        )

    def test_padding_is_bounded_to_received_audio_and_zero_words_stay_unknown(self):
        value = document(0, 1000, " Hello and bye.")
        value["transcription"][0]["tokens"] = [
            {"text": " Hello", "offsets": {"from": 100, "to": 300}},
            {"text": " and", "offsets": {"from": 400, "to": 400}},
            {"text": " bye", "offsets": {"from": 450, "to": 600}},
            {"text": ".", "offsets": {"from": 1000, "to": 1000}},
        ]
        units = _units(value, 700)
        self.assertEqual(units[-1]["end_ms"], 700)
        self.assertEqual(units[1]["start_ms"], units[1]["end_ms"])
        self.assertEqual(
            _attribute(
                units[1]["start_ms"],
                units[1]["end_ms"],
                [
                    {"start_ms": 0, "end_ms": 700, "speaker": 1},
                ],
            ),
            (None, False),
        )
        self.assertEqual("".join(u["text"] for u in units), " Hello and bye.")

    def test_missing_or_inconsistent_token_timing_preserves_whole_text(self):
        for tokens in (
            [{"text": " Hello."}],
            [{"text": " Wrong.", "offsets": {"from": 0, "to": 200}}],
            [{"text": " Hello.", "offsets": {"from": 300, "to": 100}}],
        ):
            value = document()
            value["transcription"][0]["tokens"] = tokens
            self.assertEqual(
                _units(value, 200),
                [
                    {"text": " Hello.", "start_ms": 0, "end_ms": 200},
                ],
            )

    def test_malformed_vendor_result_is_sanitized(self):
        for bad in ({}, {"transcription": "private transcript"}, {"transcription": ["x"]}):
            with self.assertRaises(LiveAudioError) as caught:
                _units(bad, 200)
            self.assertNotIn("private transcript", str(caught.exception))
            self.assertNotIn(json.dumps(bad), str(caught.exception))

    def test_an_unusable_segment_keeps_the_others_in_source_order(self):
        # #285 supersedes the whole-window suppression in #78; session safety remains.
        for start, end in (
            (-1, 20),
            (150, 100),
            (1001, 1100),
            (300, 2001),
            (300.0, 400),
            (float("nan"), 400),
            (None, None),
        ):
            for position in (0, 1, 2):
                with self.subTest(start=start, end=end, position=position):
                    value = document(0, 300, " First")
                    value["transcription"].append(
                        {"text": " last.", "offsets": {"from": 300, "to": 800}}
                    )
                    value["transcription"].insert(
                        position, {"text": " missing", "offsets": {"from": start, "to": end}}
                    )
                    self.assertEqual(
                        _counted_units(value, 1000),
                        (
                            [
                                {"text": " First", "start_ms": 0, "end_ms": 300},
                                {"text": " last.", "start_ms": 300, "end_ms": 800},
                            ],
                            1,
                        ),
                    )

    def test_zero_length_segments_keep_text_without_inventing_a_duration(self):
        value = document(0, 300, " First")
        value["transcription"] += [
            {"text": " point", "offsets": {"from": 300, "to": 300}},
            {"text": " last.", "offsets": {"from": 300, "to": 800}},
        ]
        self.assertEqual(
            _counted_units(value, 1000),
            (
                [
                    {"text": " First", "start_ms": 0, "end_ms": 300},
                    {"text": " point", "start_ms": 300, "end_ms": 300},
                    {"text": " last.", "start_ms": 300, "end_ms": 800},
                ],
                0,
            ),
        )
        blank = document(0, 300, " First")
        blank["transcription"].append({"text": " ", "offsets": {"from": 300, "to": 300}})
        self.assertEqual(
            _counted_units(blank, 1000),
            (
                [
                    {"text": " First", "start_ms": 0, "end_ms": 300},
                    {"text": " ", "start_ms": 300, "end_ms": 300},
                ],
                0,
            ),
        )

    def test_out_of_order_word_timing_falls_back_to_the_whole_segment(self):
        # "not" ends before "do" does: word units would let a boundary drop "not".
        value = document(0, 900, " do not stop")
        value["transcription"][0]["tokens"] = [
            {"text": " do", "offsets": {"from": 0, "to": 600}},
            {"text": " not", "offsets": {"from": 100, "to": 300}},
            {"text": " stop", "offsets": {"from": 300, "to": 900}},
        ]
        self.assertEqual(
            _counted_units(value, 1000),
            ([{"text": " do not stop", "start_ms": 0, "end_ms": 900}], 0),
        )

    def test_slight_overrun_is_clamped_to_received_audio(self):
        self.assertEqual(
            _counted_units(document(50, 1150), 200),
            ([{"text": " Hello.", "start_ms": 50, "end_ms": 200}], 0),
        )

    def renewable_config(self, diarizer):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "supplied-local-runtime"
        path.touch()
        return LiveConfig(
            "reset-test", path, path, path, path, provenance="causal-replay", diarizer=diarizer
        )

    def test_reset_speakers_starts_a_fresh_diarizer_on_the_stream_clock(self):
        # Codex P1 on #242: when privacy ends, no channel a private voice took survives.
        made = []

        def diarizer(config):
            made.append(FakeDiarizer(config))
            return made[-1]

        processor = LiveProcessor(self.renewable_config(diarizer), lambda _turn: None)
        self.addCleanup(processor.close)
        for _ in range(10):
            processor.push_pcm16(SILENCE)
        renewed = []
        processor.on_speakers_renewed = lambda: renewed.append(len(made[-1].frames))
        processor.reset_speakers()
        processor.push_pcm16(SILENCE)
        self.assertEqual(len(made), 2)
        # Round 15: told once, before the fresh diarizer's first frame.
        self.assertEqual(renewed, [0])
        self.assertTrue(made[0].closed)
        self.assertEqual(len(made[0].frames), 10)
        self.assertEqual(len(made[1].frames), 1)
        # The new diarizer's own clock starts at zero; its timeline is shifted onto the stream.
        self.assertEqual(processor._diarizer.segments()[0]["start_ms"], 200)

    def test_reset_speakers_waits_for_an_open_utterance(self):
        made = []

        def diarizer(config):
            made.append(FakeDiarizer(config))
            return made[-1]

        processor = LiveProcessor(self.renewable_config(diarizer), lambda _turn: None)
        self.addCleanup(processor.close)
        renewed = []
        processor.on_speakers_renewed = lambda: renewed.append(processor._received_ms)
        processor.push_pcm16(VOICE)
        processor.reset_speakers()
        for _ in range(5):
            processor.push_pcm16(VOICE)
        self.assertEqual(len(made), 1)  # Its labels stay with the turn under way.
        self.assertEqual(renewed, [])  # Round 15: told only when the fresh diarizer takes over.

    def test_the_fresh_diarizer_waits_for_the_privacy_end(self):
        # #242 round 20: the end is stamped ahead of the frames still being pushed (the
        # controller counts a chunk before pushing it); quiet frames heard while private must
        # go to the old diarizer, never the fresh one.
        made = []

        def diarizer(config):
            made.append(FakeDiarizer(config))
            return made[-1]

        processor = LiveProcessor(self.renewable_config(diarizer), lambda _turn: None)
        self.addCleanup(processor.close)
        quiet = array.array("h", [77] * 320).tobytes()
        for _ in range(3):
            processor.push_pcm16(SILENCE)
        processor.reset_speakers(8 * FRAME_BYTES)
        for _ in range(5):
            processor.push_pcm16(quiet)
        for _ in range(3):
            processor.push_pcm16(SILENCE)
        self.assertEqual(len(made), 2)
        self.assertEqual(len(made[0].frames), 8)
        self.assertEqual(len(made[1].frames), 3)
        self.assertFalse(any(77 in array.array("h", frame) for frame in made[1].frames))

    def test_an_end_stamped_while_a_deferred_renewal_is_taken_is_kept(self):
        # #242 round 21: a renewal still deferred from an earlier end is taken on the frame where
        # the host stamps a new one ahead; that new end's renewal must survive, so the private
        # frames up to it never reach the diarizer that serves public speech.
        made = []

        def diarizer(config):
            made.append(FakeDiarizer(config))
            return made[-1]

        processor = LiveProcessor(self.renewable_config(diarizer), lambda _turn: None)
        self.addCleanup(processor.close)
        quiet = array.array("h", [77] * 320).tobytes()
        for _ in range(3):
            processor.push_pcm16(SILENCE)
        processor._speaker_reset = True  # deferred from an earlier end, already reached
        holding = TurnMerger.holding

        def stamped(merger):
            # The host thread runs here, between the frame's reads of the request and the end.
            if processor._received_ms == 60 and processor._private_until is None:
                processor.reset_speakers(8 * FRAME_BYTES)
            return holding.fget(merger)

        with patch.object(TurnMerger, "holding", property(stamped)):
            for _ in range(5):
                processor.push_pcm16(quiet)
        for _ in range(3):
            processor.push_pcm16(SILENCE)
        # One renewal, at the new end: the private frames all went to the old diarizer.
        self.assertEqual(len(made), 2)
        self.assertEqual(len(made[0].frames), 8)
        self.assertFalse(any(77 in array.array("h", frame) for frame in made[-1].frames))
        self.assertFalse(processor._speaker_reset)

    def steady_speech(self, made, turns, **settings):
        """A processor whose diarizers label everyone with their own channel (the first made
        `speaker=2`, "Speaker B", later ones "Speaker A") and whose recognizer gives one word
        per 200 ms; turns are merged across a 2 s gap."""

        class Diarizer(FakeDiarizer):
            def __init__(self, config):
                super().__init__(config)
                self.speaker = 2 if not made else 1

            def segments(self):
                return [{**segment, "speaker": self.speaker} for segment in super().segments()]

        class Words:
            recognizer_id = "steady-words"

            def transcribe(self, pcm, _register):
                duration = len(pcm) // BYTES_PER_MS
                return [
                    {"text": " w", "start_ms": start, "end_ms": min(start + 200, duration)}
                    for start in range(0, duration, 200)
                ]

        def diarizer(config):
            made.append(Diarizer(config))
            return made[-1]

        config = replace(
            self.renewable_config(diarizer),
            transcriber=Words(),
            turn_merge_gap_ms=2000,
            max_utterance_ms=4000,
            **settings,
        )
        processor = LiveProcessor(config, turns.append)
        self.addCleanup(processor.close)
        return processor

    def test_steady_speech_cannot_postpone_the_renewal_past_ten_seconds(self):
        # #242 round 21: continuous speech with merged, held turns never leaves a frame with
        # nothing open; the renewal is forced 10 s after the privacy end is reached, not before.
        made, turns, renewed = [], [], []
        processor = self.steady_speech(made, turns)
        processor.on_speakers_renewed = lambda: renewed.append(processor._received_ms)
        for _ in range(50):
            processor.push_pcm16(VOICE)
        end = 3000  # stamped ahead of the audio pushed so far (round 20)
        processor.reset_speakers(end * BYTES_PER_MS)
        for _ in range(1500):  # 30 s more of steady speech
            processor.push_pcm16(VOICE)
        self.assertEqual(len(made), 2)
        self.assertEqual(len(renewed), 1)
        self.assertGreaterEqual(renewed[0], end)
        self.assertLessEqual(renewed[0], end + SPEAKER_RENEWAL_LIMIT_MS)
        self.assertTrue(made[0].closed)

    def test_an_end_stamped_as_a_renewal_starts_is_renewed_at_its_own_end(self):
        # #242 round 22: the request is claimed before the swap, so an end stamped between the
        # claim and the new diarizer keeps its own renewal; its private frames never reach the
        # diarizer that serves public speech.
        made = []

        def diarizer(config):
            made.append(FakeDiarizer(config))
            return made[-1]

        processor = LiveProcessor(self.renewable_config(diarizer), lambda _turn: None)
        self.addCleanup(processor.close)
        renew = processor._renew_diarizer

        def stamped():
            if len(made) == 1:
                processor.reset_speakers(processor._received_ms * BYTES_PER_MS + 5 * FRAME_BYTES)
            renew()

        processor._renew_diarizer = stamped
        quiet = array.array("h", [77] * 320).tobytes()
        processor.push_pcm16(SILENCE)
        processor.reset_speakers()
        for _ in range(5):
            processor.push_pcm16(quiet)
        for _ in range(3):
            processor.push_pcm16(SILENCE)
        self.assertEqual(len(made), 3)
        self.assertFalse(any(77 in array.array("h", frame) for frame in made[-1].frames))

    def test_privacy_ending_again_never_restarts_the_renewal_bound(self):
        # #242 round 22: privacy back on and ended again within every 10 s, under steady merged
        # speech, must not keep the diarizer that heard private voices labelling public turns.
        made, turns, renewed = [], [], []
        processor = self.steady_speech(made, turns)
        processor.on_speakers_renewed = lambda: renewed.append(processor._received_ms)
        private = array.array("h", [4321] * 320).tobytes()
        for _ in range(100):
            processor.push_pcm16(private)
        for _ in range(10):
            processor.reset_speakers()
            for _ in range(400):
                processor.push_pcm16(VOICE)
            for _ in range(25):
                processor.push_pcm16(private)
        self.assertTrue(renewed)
        self.assertLessEqual(renewed[0], 2000 + SPEAKER_RENEWAL_LIMIT_MS)
        for earlier, later in zip(renewed, renewed[1:], strict=False):
            self.assertLessEqual(later - earlier, SPEAKER_RENEWAL_LIMIT_MS + 8500)

    def test_a_turn_spanning_a_forced_renewal_keeps_no_old_label(self):
        # #242 round 21: the turn under way when the renewal is forced was labelled by the old
        # diarizer (seeded while private); it is published unlabelled, with no label evidence.
        # Privacy ends 1 s in (forced mid-utterance, a turn held too) or 10 s in (held only).
        for lead_frames in (50, 500):
            with self.subTest(lead_ms=lead_frames * 20):
                made, turns, renewed, spans, inferred = [], [], [], [], []
                processor = self.steady_speech(
                    made,
                    turns,
                    on_labelled_spans=lambda turn_id, _pieces, spans=spans: spans.append(turn_id),
                    on_inferred=inferred.append,
                    edge_attribution_ms=400,
                )
                processor.on_speakers_renewed = lambda turns=turns, renewed=renewed: renewed.append(
                    len(turns)
                )
                for _ in range(lead_frames):
                    processor.push_pcm16(VOICE)
                processor.reset_speakers()
                for _ in range(1000):
                    processor.push_pcm16(VOICE)
                for _ in range(200):
                    processor.push_pcm16(SILENCE)
                processor.release_pending()
                self.assertEqual(len(renewed), 1)
                before, after = turns[: renewed[0]], turns[renewed[0] :]
                self.assertTrue(all(turn.speaker_id == "Speaker B" for turn in before))
                self.assertTrue(after)
                # The turn under way is unlabelled; later ones carry only the fresh labels.
                self.assertIsNone(after[0].speaker_id)
                self.assertNotIn("Speaker B", {turn.speaker_id for turn in after})
                self.assertIn("Speaker A", {turn.speaker_id for turn in after})
                # No label evidence (speaker-ID spans, inferred marks) for an unlabelled turn.
                stale = {turn.utterance_id for turn in after if turn.speaker_id is None}
                self.assertFalse(stale & (set(spans) | set(inferred)))

    def test_a_supplied_diarizer_instance_is_never_replaced(self):
        supplied = FakeDiarizer(None)
        processor = LiveProcessor(self.renewable_config(supplied), lambda _turn: None)
        self.addCleanup(processor.close)
        processor.reset_speakers()
        processor.push_pcm16(SILENCE)
        self.assertIs(processor._diarizer, supplied)

    def test_whisper_suppresses_a_bad_utterance_and_keeps_listening(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "supplied-local-runtime"
        path.touch()
        config = LiveConfig("skip-test", path, path, path, path, provenance="causal-replay")
        bad = document(-100, 60, " Missing fixture.")
        good = document(0, 160, " Do not stop.")
        turns, reports = [], []
        with (
            patch("rightyo.live_audio._Diarizer", FakeDiarizer),
            patch("rightyo.live_audio._transcribe", side_effect=[bad, bad, good]),
        ):
            processor = LiveProcessor(
                LiveConfig(**{**config.__dict__, "report": reports.append}), turns.append
            )
            for _ in range(2):
                for _ in range(10):
                    processor.push_pcm16(VOICE)
                for _ in range(72):
                    processor.push_pcm16(SILENCE)
                recovery = processor._recovery
                if recovery is not None:
                    self.assertTrue(recovery.done.wait(3))
                    processor._drain_results()
            processor.finish()
        self.assertFalse(processor.failed)
        # Nothing from the suppressed utterance; the next valid one is published whole.
        self.assertEqual([t.text for t in turns], ["Do not stop."])
        self.assertGreater(turns[0].start_ms, 1000)  # From the second utterance.
        self.assertEqual(processor.skipped_segments, 2)
        self.assertEqual(processor.skipped_utterances, 1)
        self.assertEqual(len(reports), 1)
        self.assertIn("asr_window outcome=lost window_id=1 start_ms=0 end_ms=1640", reports[0])
        self.assertIn("rejected=2 reasons=0,2,0,0,0,0", reports[0])
        # Heard in privacy (hailing-station #735 S-1): counted, never reported.
        turns, reports = [], []
        with (
            patch("rightyo.live_audio._Diarizer", FakeDiarizer),
            patch("rightyo.live_audio._transcribe", side_effect=[bad, bad, good]),
        ):
            processor = LiveProcessor(
                LiveConfig(
                    **{
                        **config.__dict__,
                        "report": reports.append,
                        "private": lambda _start_ms, _end_ms: True,
                    }
                ),
                turns.append,
            )
            for _ in range(2):
                for _ in range(10):
                    processor.push_pcm16(VOICE)
                for _ in range(72):
                    processor.push_pcm16(SILENCE)
                recovery = processor._recovery
                if recovery is not None:
                    self.assertTrue(recovery.done.wait(3))
                    processor._drain_results()
            processor.finish()
        # Nor counted in the session's totals, which the terminal event reports.
        self.assertEqual((processor.skipped_segments, processor.skipped_utterances), (0, 0))
        self.assertEqual(reports, [])

    def test_reporter_must_be_callable(self):
        with self.assertRaisesRegex(LiveAudioError, "reporter"):
            LiveConfig("report-test", transcriber=object, diarizer=object, report="stderr")


if __name__ == "__main__":
    unittest.main()
