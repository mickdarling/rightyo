"""#285: authored recognizer documents and synthetic PCM, without native inference."""

import io
import json
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from test_edge_attribution import Timeline
from test_live_audio import SILENCE, VOICE, FakeDiarizer

from rightyo.contracts import Addressing
from rightyo.live_audio import (
    ASR_HELD_BYTES,
    ASR_HELD_WINDOWS,
    BYTES_PER_MS,
    LiveAudioError,
    LiveConfig,
    LiveProcessor,
    _checked_units,
    _FinalizedWindow,
    _recognizer_window,
    _WindowRecovery,
)
from rightyo.memory import TranscriptMemory
from rightyo.tool import _stderr
from rightyo.tool_events import SpeechEvents


def segment(text, start, end):
    return {"text": text, "offsets": {"from": start, "to": end}}


def doc(*segments):
    return {"transcription": list(segments)}


BAD = segment(" UNUSABLE_FIXTURE", -500, 100)
GOOD = segment(" RECOVERED_FIXTURE", 20, 180)
RUNAWAY = doc(segment(" RUNAWAY_CANARY", 0, 30000))


def timed_reply(offset=0):
    return doc(
        {
            **segment(" Blue flag.", offset, offset + 340),
            "tokens": [
                {"text": "[_BEG_]"},
                {**segment(" Blue", offset + 20, offset + 160), "p": 0.75},
                {**segment(" flag", offset + 160, offset + 300), "p": 0.5},
                segment(".", offset + 300, offset + 300),
                {"text": "[_TT_30]"},
            ],
        }
    )


class WhisperWindowRecoveryTests(unittest.TestCase):
    def processor(self, **options):
        turns, reports = [], []
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        asset = Path(directory.name) / "authored-asset"
        asset.touch()
        # Configuration requires existing assets; native inference is still fully faked.
        config = LiveConfig(
            "window-replay",
            whisper_executable=asset,
            whisper_model=asset,
            diarizer=FakeDiarizer(None),
            provenance="causal-replay",
            report=reports.append,
        )
        with patch("rightyo.live_audio.recognizer_dir", return_value="/var/empty"):
            processor = LiveProcessor(replace(config, **options), turns.append)
        self.addCleanup(processor.close)
        return processor, turns, reports

    def feed(self, processor):
        for _ in range(10):
            processor.push_pcm16(VOICE)
        for _ in range(72):
            processor.push_pcm16(SILENCE)
        self.assertFalse(processor.failed)
        self.assertFalse(processor.closed)

    def settle(self, processor):
        recovery = processor._recovery
        if recovery is not None:
            self.assertTrue(recovery.done.wait(3), "authored recovery did not finish")
            processor._drain_results()

    def cap_and_tail(self, processor):
        for _ in range(600 + 17):  # 12000 ms cap, then 340 ms more voice
            processor.push_pcm16(VOICE)
        for _ in range(72):  # WAIT at 1000 ms, hangover at 1440 ms
            processor.push_pcm16(SILENCE)

    def test_exact_whisper_argv_on_first_pass_and_each_kind_of_retry(self):
        prompt = "Café Orbit, O'Brien & Atlas"
        prompted = {"whisper_prompt": prompt, "whisper_max_context": 64}
        vocabulary = ["--max-context", "64", "--prompt", prompt]
        for options, flags, rejected in (
            ({}, ["--max-context", "0"], BAD),
            ({"whisper_max_context": 256}, ["--max-context", "256"], BAD),
            (prompted, vocabulary, segment(" runaway", 0, 30000)),
            (prompted, vocabulary, segment(" reversed", 100, 0)),
        ):
            with self.subTest(flags=flags, rejected=rejected):
                processor, turns, reports = self.processor(**options)
                asset = str(processor.config.whisper_model.resolve())
                expected = [
                    asset,
                    "--model",
                    asset,
                    "--file",
                    "-",
                    "--output-json-full",
                    "--output-file",
                    "-",
                    "--no-prints",
                    *flags,
                    "--suppress-nst",
                ]
                child = Mock()
                child.wait.return_value = 0
                with (
                    patch("rightyo.live_audio.recognizer_dir", return_value="/var/empty"),
                    patch("rightyo.live_audio.subprocess.Popen", return_value=child) as launch,
                    patch(
                        "rightyo.live_audio._bounded_stdout",
                        side_effect=[
                            json.dumps(doc(rejected)).encode(),
                            json.dumps(doc(GOOD)).encode(),
                        ],
                    ),
                ):
                    self.feed(processor)
                    processor.finish()
                self.assertEqual([call.args[0] for call in launch.call_args_list], [expected] * 2)
                self.assertEqual([turn.text for turn in turns], ["RECOVERED_FIXTURE"])
                self.assertNotIn(prompt, str(reports))

    def test_prompt_is_absent_from_recognizer_timeout_and_exception_chain(self):
        processor, _, _ = self.processor(whisper_prompt="Atlas", whisper_max_context=64)
        with (
            patch("rightyo.live_audio.recognizer_dir", return_value="/var/empty"),
            patch("rightyo.live_audio.subprocess.Popen"),
            patch(
                "rightyo.live_audio._bounded_stdout",
                side_effect=subprocess.TimeoutExpired(["--prompt", "Atlas"], 1),
            ),
            self.assertRaisesRegex(LiveAudioError, "^Local recognizer timed out$") as error,
        ):
            processor._transcriber.transcribe(VOICE)
        self.assertIsNone(error.exception.__context__)

    def test_prompted_runaway_segment_ends_cannot_bridge_adjacent_turns(self):
        processor, turns, reports = self.processor(
            whisper_prompt="Atlas", whisper_max_context=64, turn_merge_gap_ms=5000
        )
        runaway = doc(segment(" Atlas", 0, 30000))
        with patch(
            "rightyo.live_audio._transcribe",
            side_effect=[doc(segment(" Before", 0, 100)), runaway, runaway, doc(GOOD)],
        ) as decode:
            self.feed(processor)
            self.feed(processor)
            self.settle(processor)
            self.assertTrue(decode.call_args.args[0].padded)
            self.feed(processor)
            processor.finish()
        self.assertEqual(decode.call_count, 4)
        self.assertEqual([t.text for t in turns], ["Before", "RECOVERED_FIXTURE"])
        self.assertEqual(processor.skipped_utterances, 1)
        self.assertIn("outcome=lost window_id=2", reports[0])
        self.assertIn("reasons=0,2,0,0,0,0", reports[0])
        self.assertNotIn("Atlas", str(reports))

    def test_privacy_exit_cancels_prompted_retry_and_discards_late_name(self):
        processor, turns, reports = self.processor(
            whisper_prompt="Atlas", whisper_max_context=64, private=lambda start, end: start < 1640
        )
        child, entered, release = Mock(), threading.Event(), threading.Event()

        def decode(config, pcm, register):
            if isinstance(config, LiveConfig):
                return doc(GOOD if release.is_set() else BAD)
            register(child)
            entered.set()
            release.wait(3)
            return doc(segment(" Atlas", 0, 100))

        with patch("rightyo.live_audio._transcribe", side_effect=decode):
            processor.begin_privacy(0)
            try:
                self.feed(processor)
                self.assertTrue(entered.wait(2))
                worker = processor._recovery
                original = worker.pcm
                self.assertNotIn("Atlas", repr(worker.config))
                self.assertEqual(processor.end_privacy(1640 * BYTES_PER_MS), (0, "privacy_unknown"))
                child.kill.assert_called_once()
                self.assertTrue(worker.cancelled.is_set())
                self.assertFalse(any(original))
            finally:
                release.set()
            self.settle(processor)
            self.assertIsNone(worker.result)
            self.feed(processor)
            processor.finish()
        self.assertEqual([t.text for t in turns], ["RECOVERED_FIXTURE"])
        self.assertEqual(reports, [])

    def test_prompt_never_supplies_a_name_for_empty_or_silent_audio(self):
        processor, turns, reports = self.processor(
            whisper_prompt="Atlas", whisper_max_context=64, private=lambda start, end: start < 200
        )
        with patch("rightyo.live_audio.subprocess.Popen") as launch:
            self.assertEqual(processor._transcriber.transcribe(b""), [])
            self.assertEqual(processor._transcriber.transcribe(SILENCE * 10), [])
            processor.begin_privacy(0)
            processor.push_pcm16(VOICE * 10)
            processor.end_privacy(200 * BYTES_PER_MS)
            # The privacy cutoff erases all speech from this still-open window.
            for _ in range(100):
                processor.push_pcm16(SILENCE)
            processor.finish()
        launch.assert_not_called()
        self.assertEqual((turns, reports), ([], []))

    def test_empty_prompted_decode_emits_nothing_and_never_retries(self):
        processor, turns, reports = self.processor(whisper_prompt="Atlas", whisper_max_context=64)
        with patch("rightyo.live_audio._transcribe", return_value=doc()) as decode:
            self.feed(processor)
            processor.finish()
        decode.assert_called_once()
        self.assertEqual((turns, reports), ([], []))

    def test_cap_continuation_recovers_with_trailing_silence_only_in_retry_wav(self):
        processor, turns, reports = self.processor(
            turn_merge_gap_ms=3000, end_of_turn=lambda pcm: 0.01, end_of_turn_silence_ms=1000
        )
        prefix = doc(segment(" Keep the", 0, 11900))
        rejected = doc(segment(" invalid", 0, 2790))  # 10 ms past the original allowance
        recovered = doc(segment(" blue flag", 20, 340))
        waves = []

        def inspect_wav(_pipe, data):
            with wave.open(io.BytesIO(data)) as wav:
                waves.append(wav.readframes(wav.getnframes()))

        child = Mock()
        child.wait.return_value = 0
        with (
            patch("rightyo.live_audio.recognizer_dir", return_value="/var/empty"),
            patch("rightyo.live_audio.subprocess.Popen", return_value=child),
            patch("rightyo.live_audio._feed", side_effect=inspect_wav),
            patch(
                "rightyo.live_audio._bounded_stdout",
                side_effect=[json.dumps(d).encode() for d in (prefix, rejected, recovered)],
            ),
        ):
            self.cap_and_tail(processor)
            processor.finish()
        tail = VOICE * 17 + SILENCE * 72
        self.assertEqual(waves, [VOICE * 600, tail, tail + bytes(500 * BYTES_PER_MS)])
        self.assertEqual(processor.received_ms, 13780)
        self.assertEqual(
            [(t.text, t.start_ms, t.end_ms) for t in turns], [("Keep the blue flag", 0, 12340)]
        )
        self.assertIn("outcome=wait", reports[0])
        self.assertIn("outcome=redecoded window_id=2 start_ms=12000 end_ms=13780", reports[1])

    def test_padding_cannot_supply_negation_or_remove_loss_barrier(self):
        for invalid in (
            segment(" not", 0, 2790),
            segment(" not", 1780, 1790),
            segment(" not", 1790, 1890),
            {**segment(" not", 10, 1890), "tokens": [segment(" not", 1790, 1890)]},
        ):
            with self.subTest(invalid=invalid):
                processor, turns, reports = self.processor(turn_merge_gap_ms=3000)
                with patch(
                    "rightyo.live_audio._transcribe",
                    side_effect=[
                        doc(segment(" Do", 0, 11900)),
                        doc(segment(" not", 0, 2790)),
                        doc(invalid),
                        doc(segment(" stop", 0, 100)),
                    ],
                ) as decode:
                    self.cap_and_tail(processor)
                    self.feed(processor)
                    processor.finish()
                self.assertEqual(decode.call_count, 4)
                self.assertEqual([t.text for t in turns], ["Do", "stop"])
                self.assertIn("outcome=lost window_id=2", reports[0])
                self.assertIn("reasons=0,2,0,0,0,0", reports[0])

    def test_only_all_bounds_gets_padding_and_overrun_clamps_to_original(self):
        for rejected, padded in (
            (doc(BAD, BAD), True),
            (doc(BAD, segment(" reversed", 100, 0)), False),
            (doc(segment(" reversed", 100, 0)), False),
        ):
            with self.subTest(rejected=rejected):
                processor, turns, _ = self.processor()
                with patch(
                    "rightyo.live_audio._transcribe",
                    side_effect=[rejected, doc(segment(" recovered", 100, 1940))],
                ) as decode:
                    self.feed(processor)
                    processor.finish()
                self.assertEqual(decode.call_count, 2)
                self.assertIs(decode.call_args.args[0].padded, padded)
                self.assertEqual([(t.start_ms, t.end_ms) for t in turns], [(100, 1640)])

    def test_short_double_bounds_recovers_only_fresh_original_clock_tokens(self):
        # #387 durations, with authored offsets on either side of the existing clamp.
        for duration in (3380, 3100, 2880, 4640, 2580, 1820, 1800, 5980):
            with self.subTest(duration=duration):
                processor, turns, reports = self.processor()
                first = doc(segment(" FIRST_CANARY", 0, duration + 1010))
                original = _recognizer_window(first, duration)
                retry = _recognizer_window(RUNAWAY, duration, padded=True)
                for attempt in (original, retry):
                    self.assertEqual(attempt.reasons, (0, 1, 0, 0, 0, 0))
                    self.assertEqual((attempt.units, attempt.repaired), ([], 0))
                pcm = VOICE * (duration // 20 - 72) + SILENCE * 72
                with patch(
                    "rightyo.live_audio._transcribe", side_effect=[first, RUNAWAY, timed_reply()]
                ) as decode:
                    for start in range(0, len(pcm), 6400):
                        processor.push_pcm16(pcm[start : start + 6400])
                    processor.finish()
                self.assertEqual(decode.call_count, 3)
                _, padded, final = decode.call_args_list
                self.assertEqual((padded.args[0].silence_ms, final.args[0].silence_ms), (500, 1000))
                self.assertTrue(0 < final.args[0].timeout_seconds <= 5)
                self.assertEqual(final.args[1], pcm)
                self.assertEqual(b"".join(processor._diarizer.frames), pcm)
                self.assertEqual(processor.received_ms, duration)
                self.assertEqual(
                    [(t.text, t.start_ms, t.end_ms, t.speaker_id) for t in turns],
                    [("Blue flag.", 20, 300, "Speaker A")],
                )
                self.assertFalse(turns[0].recognition_complete)
                self.assertIsNone(turns[0].exit_available)
                self.assertEqual((processor.skipped_segments, processor.skipped_utterances), (2, 0))
                self.assertIn("outcome=redecoded", reports[0])
                self.assertIn("segments=1 retry_segments=1 units=2 repaired=0", reports[0])
                self.assertIn("rejected=2 reasons=0,2,0,0,0,0 short_segments=1", reports[0])
                self.assertNotIn("CANARY", str(reports))

    def test_short_initial_end_clamp_keeps_multiple_units_without_retry(self):
        for duration, count in ((2300, 4), (1300, 2), (2420, 6)):
            with self.subTest(duration=duration):
                tokens = [segment(" word", i * 100, i * 100 + 90) for i in range(count)]
                reply = doc({**segment(" word" * count, 0, duration + 1000), "tokens": tokens})
                processor, turns, reports = self.processor()
                with patch("rightyo.live_audio._transcribe", return_value=reply) as decode:
                    for _ in range(duration // 20):
                        processor.push_pcm16(VOICE)
                    processor.finish()
                decode.assert_called_once()
                self.assertEqual([t.text for t in turns], [(" word" * count).strip()])
                self.assertIn("outcome=salvaged", reports[0])
                self.assertIn(f"retry_segments=0 units={count} repaired=1 rejected=0", reports[0])

    def test_short_fallback_uses_only_the_remaining_deadline(self):
        processor, turns, reports = self.processor(timeout_seconds=2)

        def decode(config, pcm, register):
            if not isinstance(config, LiveConfig):
                processor._recovery.started -= 2
            return RUNAWAY

        with patch("rightyo.live_audio._transcribe", side_effect=decode) as transcribe:
            processor.push_pcm16(VOICE * 50)
            processor.push_pcm16(VOICE * 41)
            processor.finish()
        self.assertEqual(transcribe.call_count, 2)
        self.assertEqual(turns, [])
        self.assertIn("outcome=lost", reports[0])
        self.assertIn("reasons=0,2,0,0,1,0 short_segments=0", reports[0])

    def test_short_fallback_requires_two_single_segment_end_failures(self):
        for first, retry in (
            (doc(BAD), RUNAWAY),
            (RUNAWAY, doc(BAD)),
            (doc(segment(" after", 1820, 30000)), RUNAWAY),
            (RUNAWAY, doc(segment(" after", 1820, 2000))),
            (doc(BAD, BAD), RUNAWAY),
            (RUNAWAY, doc(BAD, BAD)),
            (RUNAWAY, doc()),
            (RUNAWAY, doc(segment(" reversed", 300, 100))),
        ):
            with self.subTest(first=first, retry=retry):
                processor, turns, reports = self.processor()
                with patch("rightyo.live_audio._transcribe", side_effect=[first, retry]) as decode:
                    processor.push_pcm16(VOICE * 50)
                    processor.push_pcm16(VOICE * 41)
                    processor.finish()
                self.assertEqual(decode.call_count, 2)
                self.assertEqual(turns, [])
                self.assertNotIn("short_segments", reports[0])

    def test_untrusted_short_result_stays_a_loss_barrier(self):
        def timed(*tokens, end=1820):
            text = "".join(t["text"] for t in tokens)
            return doc({**segment(text, 0, end), "tokens": list(tokens)})

        for last in (
            RUNAWAY,
            doc(),
            doc(GOOD),  # no token evidence
            doc({**GOOD, "tokens": [segment(" mismatch", 20, 180)]}),
            doc(*timed_reply()["transcription"], BAD),
            timed(GOOD, end=1821),
            timed(GOOD, segment(" padding", 1820, 2000)),
            timed(GOOD, segment(" overrun", 200, 1821)),
            timed(GOOD, segment(" hangover", 400, 640)),
            timed(GOOD, segment(" point", 200, 200)),
            timed(GOOD, segment(" reversed", 240, 220)),
            timed(GOOD, segment(" overlap", 100, 200)),
            timed(GOOD, segment(" invalid", False, 180)),
            timed(GOOD, {"text": " untimed"}),
            LiveAudioError("CANARY"),
        ):
            with self.subTest(last=last):
                processor, turns, reports = self.processor(turn_merge_gap_ms=5000)
                with patch(
                    "rightyo.live_audio._transcribe",
                    side_effect=[doc(GOOD), RUNAWAY, RUNAWAY, last, doc(GOOD)],
                ) as decode:
                    self.feed(processor)
                    processor.push_pcm16(VOICE * 9)
                    self.feed(processor)  # 380 ms voice + 1440 ms hangover
                    self.settle(processor)
                    self.feed(processor)
                    processor.finish()
                self.assertEqual(decode.call_count, 5)
                self.assertEqual([t.text for t in turns], ["RECOVERED_FIXTURE"] * 2)
                self.assertEqual(processor.skipped_utterances, 1)
                self.assertIn("outcome=lost window_id=2", reports[0])
                self.assertIn("short_segments=", reports[0])
                self.assertNotIn("CANARY", str(reports))

    def test_split_rejects_padding_and_outside_tokens_without_bridging_gaps(self):
        processor, turns, reports = self.processor(turn_merge_gap_ms=5000)
        left = doc(
            segment(" First", 5000, 5400),
            {**segment(" padding", 5800, 6000), "tokens": [segment(" padding", 6000, 6080)]},
        )
        right = doc(
            segment(" Second", 20, 200),
            {**segment(" outside", 240, 360), "tokens": [segment(" outside", -1, 360)]},
            segment(" Third", 400, 600),
            {**segment(" overrun", 5600, 5900), "tokens": [segment(" overrun", 5800, 6001)]},
            segment(" past", 6000, 6020),
        )
        with patch(
            "rightyo.live_audio._transcribe", side_effect=[doc(BAD), doc(BAD), left, right]
        ) as decode:
            for _ in range(12):
                processor.push_pcm16(VOICE * 50)
            processor.finish()
        self.assertEqual(decode.call_count, 4)
        self.assertEqual(
            [(t.text, t.start_ms, t.end_ms) for t in turns],
            [("First", 5000, 5400), ("Second", 6020, 6200), ("Third", 6400, 6600)],
        )
        self.assertEqual((processor.skipped_segments, processor.skipped_utterances), (6, 0))
        self.assertIn("reasons=0,6,0,0,0,0 split_ms=6000 split_segments=2,5", reports[0])
        self.assertNotIn("padding", str(reports))

    def test_split_only_after_two_all_bounds_results_on_long_windows(self):
        for duration, retry, count in (
            (5980, doc(BAD), 2),
            (6000, doc(), 2),
            (6000, doc(BAD, segment(" reversal", 100, 0)), 2),
            (6000, doc(BAD, GOOD), 2),
            (6000, doc(BAD), 4),
        ):
            with self.subTest(duration=duration, retry=retry):
                processor, turns, reports = self.processor()
                with patch(
                    "rightyo.live_audio._transcribe",
                    side_effect=[doc(BAD), retry, LiveAudioError("CANARY"), doc(GOOD)],
                ) as decode:
                    for _ in range(duration // 20):
                        processor.push_pcm16(VOICE)
                    processor.finish()
                self.assertEqual(decode.call_count, count)
                if count == 4:
                    self.assertEqual([(t.start_ms, t.end_ms) for t in turns], [(3020, 3180)])
                    self.assertIn("reasons=0,2,0,0,1,0", reports[0])
                    self.assertNotIn("CANARY", str(reports))

    def test_split_shares_the_retry_deadline_and_keeps_a_finished_half(self):
        processor, turns, reports = self.processor()

        def decode(config, pcm, register):
            if len(pcm) == 6000 * BYTES_PER_MS:
                # Simulate a first half using the rest of the job's decoder budget.
                processor._recovery.started -= 5
                return doc(GOOD)
            return doc(BAD)

        with patch("rightyo.live_audio._transcribe", side_effect=decode) as transcribe:
            for _ in range(12):
                processor.push_pcm16(VOICE * 50)
            processor.finish()
        self.assertEqual(transcribe.call_count, 3)
        self.assertEqual([t.text for t in turns], ["RECOVERED_FIXTURE"])
        self.assertIn("reasons=0,2,0,0,1,0 split_ms=6000 split_segments=1,0", reports[0])

    def test_no_split_for_private_or_unknown_window(self):
        for private in (True, None):
            with self.subTest(private=private):
                processor, turns, reports = self.processor(private=lambda *_: private)
                with (
                    patch("rightyo.live_audio._transcribe", return_value=doc(BAD)) as decode,
                    patch("rightyo.live_audio._quiet_split_ms") as split,
                ):
                    for _ in range(12):
                        processor.push_pcm16(VOICE * 50)
                    processor.finish()
                split.assert_not_called()
                self.assertEqual(decode.call_count, 2)  # original local exit path only
                self.assertEqual((turns, reports), ([], []))
                self.assertEqual((processor.skipped_segments, processor.skipped_utterances), (0, 0))

    def test_private_unknown_or_mixed_frame_cannot_start_short_fallback(self):
        for verdict in (True, None, RuntimeError(), "frame"):
            with self.subTest(verdict=verdict):

                def private(start, end):
                    if isinstance(verdict, Exception):
                        raise verdict
                    if verdict == "frame":
                        return (start, end) == (0, 20)
                    return verdict

                processor, turns, reports = self.processor(private=private)
                with patch(
                    "rightyo.live_audio._transcribe", side_effect=[RUNAWAY, RUNAWAY, timed_reply()]
                ) as decode:
                    processor.push_pcm16(SILENCE + VOICE * 8)
                    self.feed(processor)
                    processor.finish()
                self.assertEqual(decode.call_count, 2)
                self.assertEqual((turns, reports), ([], []))
                self.assertEqual((processor.skipped_segments, processor.skipped_utterances), (0, 0))

    def test_privacy_at_exact_end_cancels_short_fallback_and_wipes_pcm(self):
        processor, turns, reports = self.processor()
        child, entered, release = Mock(), threading.Event(), threading.Event()

        def decode(config, pcm, register):
            if getattr(config, "silence_ms", 0) != 1000:
                return RUNAWAY
            register(child)
            entered.set()
            release.wait(5)
            return timed_reply()

        with patch("rightyo.live_audio._transcribe", side_effect=decode) as transcribe:
            try:
                processor.push_pcm16(VOICE * 9)
                self.feed(processor)
                self.assertTrue(entered.wait(2))
                worker = processor._recovery
                self.assertTrue(any(worker.pcm))
                processor.begin_privacy(1820 * BYTES_PER_MS)
                child.kill.assert_called_once()
                self.assertTrue(worker.cancelled.is_set())
                self.assertFalse(any(transcribe.call_args.args[1]))
            finally:
                release.set()
            processor.finish()
        self.assertIsNone(worker.result)
        self.assertEqual((turns, reports), ([], []))
        self.assertEqual(processor.buffered_audio_bytes, 0)

    def test_privacy_at_public_end_cancels_first_half_and_prevents_second(self):
        processor, turns, reports = self.processor()
        child, entered, release = Mock(), threading.Event(), threading.Event()
        inputs = []

        def decode(config, pcm, register):
            inputs.append(pcm)
            if len(inputs) <= 2:
                return doc(BAD)
            register(child)
            entered.set()
            release.wait(5)
            return doc(GOOD)

        with patch("rightyo.live_audio._transcribe", side_effect=decode):
            try:
                for _ in range(12):
                    processor.push_pcm16(VOICE * 50)
                self.assertTrue(entered.wait(2))
                processor.begin_privacy(12000 * BYTES_PER_MS)
                child.kill.assert_called_once()
                self.assertFalse(any(inputs[1]))
                self.assertFalse(any(inputs[2]))
            finally:
                release.set()
            self.settle(processor)
            processor.finish()
        self.assertEqual(len(inputs), 3)
        self.assertEqual((turns, reports), ([], []))

    def test_privacy_cancels_padded_retry_and_wipes_original_buffer(self):
        processor, turns, reports = self.processor()
        child, registered, release = Mock(), threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def decode(config, pcm, register):
            if config.timeout_seconds != 5:
                return doc(BAD)
            if config.padded:
                register(child)
                registered.set()
            release.wait(3)
            return doc(GOOD)

        with patch("rightyo.live_audio._transcribe", side_effect=decode):
            self.feed(processor)
            self.assertTrue(registered.wait(2))
            worker = processor._recovery
            original = worker.pcm
            processor.begin_privacy(100 * BYTES_PER_MS)
            child.kill.assert_called_once()
            self.assertTrue(worker.cancelled.is_set())
            self.assertFalse(any(original))
            release.set()
            processor.finish()
        self.assertIsNone(worker.result)
        self.assertEqual((turns, reports), ([], []))

    def test_mixed_good_and_bad_segments_keep_good_text_and_times(self):
        processor, turns, reports = self.processor(turn_merge_gap_ms=5000)
        mixed = doc(segment(" PREFIX_FIXTURE", 0, 100), BAD, segment(" TAIL_FIXTURE", 200, 300))
        with patch("rightyo.live_audio._transcribe", return_value=mixed) as decode:
            self.feed(processor)
            processor.finish()
        self.assertEqual(decode.call_count, 1)
        self.assertEqual(
            [(t.text, t.start_ms, t.end_ms, t.speaker_id) for t in turns],
            [
                ("PREFIX_FIXTURE", 0, 100, "Speaker A"),
                ("TAIL_FIXTURE", 200, 300, "Speaker A"),
            ],
        )
        self.assertIn("outcome=salvaged", reports[0])
        for piece in mixed["transcription"]:
            self.assertNotIn(piece["text"].strip(), reports[0])
        self.assertIn("segments=3 retry_segments=0 units=2", reports[0])
        self.assertEqual(processor.skipped_utterances, 0)

    def test_bad_first_segment_keeps_later_segments(self):
        processor, turns, _reports = self.processor()
        with patch("rightyo.live_audio._transcribe", return_value=doc(BAD, GOOD)) as decode:
            self.feed(processor)
            processor.finish()
        self.assertEqual(decode.call_count, 1)
        self.assertEqual(
            [(t.text, t.start_ms, t.end_ms) for t in turns],
            [
                ("RECOVERED_FIXTURE", 20, 180),
            ],
        )

    def test_fixable_offsets_are_clamped_and_zero_duration_stays_a_point(self):
        value = doc(
            segment(" zero", 100, 100),
            segment(" reversal", 200, 180),
            segment(" neighbour", 180, 400),
            segment(" padding", 500, 2000),
        )
        window = _recognizer_window(value, 1000)
        self.assertEqual(
            [(u["start_ms"], u["end_ms"]) for u in window.units],
            [
                (100, 100),
                (200, 200),
                (200, 400),
                (500, 1000),
            ],
        )
        self.assertEqual(window.repaired, 4)
        self.assertEqual(window.rejected, 0)
        self.assertIsNotNone(_checked_units(window.units, 1000))
        processor, turns, reports = self.processor()
        with patch("rightyo.live_audio._transcribe", return_value=value):
            self.feed(processor)
            processor.finish()
        self.assertTrue(turns)
        self.assertIsNone(turns[0].speaker_id)  # no invented duration/direct owner evidence
        self.assertIn("outcome=salvaged", reports[0])

    def test_just_outside_tolerances_are_rejected_without_poisoning_later_text(self):
        for bad in (
            segment(" bounds", 0, 2001),
            segment(" reversal", 200, 179),
            segment(" order", 79, 180),
            segment(" boolean", False, 180),
            segment(" nan", float("nan"), 180),
        ):
            with self.subTest(bad=bad):
                window = _recognizer_window(
                    doc(segment(" first", 100, 150), bad, segment(" last", 300, 400)), 1000
                )
                self.assertEqual([u["text"] for u in window.units], [" first", " last"])
                self.assertEqual(window.rejected, 1)
                self.assertEqual(window.gaps, {1})

    def test_out_of_order_segment_does_not_discard_later_segments(self):
        window = _recognizer_window(
            doc(
                segment(" first", 100, 300),
                segment(" backwards", 0, 50),
                segment(" last", 400, 500),
            ),
            1000,
        )
        self.assertEqual([u["text"] for u in window.units], [" first", " last"])
        self.assertEqual(window.reasons, (0, 0, 0, 1, 0, 0))

    def test_valid_overlapping_segments_fall_back_without_losing_text_or_gap(self):
        first = segment(" first words", 0, 500)
        first["tokens"] = [
            {"text": " first", "offsets": {"from": 0, "to": 100}},
            {"text": " words", "offsets": {"from": 400, "to": 500}},
        ]
        window = _recognizer_window(doc(first, BAD, segment(" next", 200, 600)), 1000)
        self.assertEqual(
            window.units,
            [
                {"text": " first words", "start_ms": 0, "end_ms": 500},
                {"text": " next", "start_ms": 200, "end_ms": 600},
            ],
        )
        self.assertEqual(window.rejected, 1)
        self.assertEqual(window.gaps, {1})
        self.assertIsNotNone(_checked_units(window.units, 1000))

    def test_all_bad_then_recovered_redecodes_exactly_once_with_the_same_pcm(self):
        processor, turns, reports = self.processor()
        with patch("rightyo.live_audio._transcribe", side_effect=[doc(BAD), doc(GOOD)]) as decode:
            self.feed(processor)
            processor.finish()
        self.assertEqual(decode.call_count, 2)
        first, retry = decode.call_args_list
        # Recovery owns wipeable PCM; it must retry the exact samples, even when
        # the replaceable initial transcriber required an immutable bytes input.
        self.assertEqual(first.args[1], retry.args[1])
        self.assertTrue(callable(first.args[2]))
        self.assertTrue(callable(retry.args[2]))  # separate, cancellable process ownership
        self.assertEqual(first.args[0].whisper_executable, retry.args[0].whisper_executable)
        self.assertEqual(first.args[0].whisper_model, retry.args[0].whisper_model)
        self.assertEqual(retry.args[0].timeout_seconds, 5.0)
        self.assertEqual(
            [(t.text, t.start_ms, t.end_ms) for t in turns],
            [
                ("RECOVERED_FIXTURE", 20, 180),
            ],
        )
        self.assertEqual(processor.skipped_utterances, 0)
        self.assertIn("outcome=redecoded window_id=1 start_ms=0 end_ms=1640", reports[0])
        for piece in (BAD, GOOD):
            self.assertNotIn(piece["text"].strip(), reports[0])

    def test_pcm_is_retained_until_validation_and_retry_respect_shorter_timeout(self):
        processor, turns, _reports = self.processor(timeout_seconds=0.2)
        calls = []

        def decode(config, pcm, register):
            calls.append(config)
            retained = processor._utterance if len(calls) == 1 else processor._waiting[0].pcm
            self.assertEqual(bytes(retained), pcm)
            self.assertEqual(len(pcm), 1640 * BYTES_PER_MS)
            return doc(BAD) if len(calls) == 1 else doc(GOOD)

        with patch("rightyo.live_audio._transcribe", side_effect=decode):
            self.feed(processor)
            processor.finish()
        self.assertEqual(calls[-1].timeout_seconds, 0.2)
        self.assertEqual(processor.buffered_audio_bytes, 0)
        self.assertEqual(len(turns), 1)

    def test_all_bad_retry_failures_emit_gap_and_session_survives(self):
        for retry in (
            doc(BAD),
            doc(),
            LiveAudioError("Local recognizer timed out"),
            RuntimeError("AUTHORED_EXCEPTION_CONTENT"),
            {},
        ):
            with self.subTest(retry=retry):
                processor, turns, reports = self.processor()
                with patch(
                    "rightyo.live_audio._transcribe", side_effect=[doc(BAD), retry, doc(GOOD)]
                ) as decode:
                    self.feed(processor)
                    self.settle(processor)
                    self.assertEqual(decode.call_count, 2)
                    self.assertEqual(turns, [])
                    self.feed(processor)
                    processor.finish()
                self.assertEqual(decode.call_count, 3)
                self.assertEqual([t.text for t in turns], ["RECOVERED_FIXTURE"])
                self.assertGreater(turns[0].start_ms, 1640)
                self.assertEqual(processor.skipped_utterances, 1)
                self.assertEqual(len(reports), 1)
                self.assertIn("outcome=lost window_id=1 start_ms=0 end_ms=1640", reports[0])
                self.assertRegex(reports[0], r"reasons=[0-9,]+ asr_elapsed_ms=\d+$")
                self.assertNotIn("AUTHORED_EXCEPTION_CONTENT", reports[0])

    def test_gap_diagnostic_contains_no_recognizer_text(self):
        output = io.StringIO()
        processor, _turns, _reports = self.processor(report=_stderr)
        with (
            redirect_stderr(output),
            patch("rightyo.live_audio._transcribe", return_value=doc(BAD)),
        ):
            self.feed(processor)
            processor.finish()
        diagnostic = output.getvalue()
        self.assertNotIn(BAD["text"].strip(), diagnostic)
        self.assertRegex(diagnostic, r"^rightyo: asr_window outcome=lost window_id=1 ")
        # Exact grammar prevents even an arbitrary added word/text/path from leaking.
        self.assertIsNotNone(
            re.fullmatch(
                r"rightyo: asr_window outcome=lost window_id=1 start_ms=0 end_ms=1640 "
                r"segments=1 retry_segments=1 units=0 repaired=0 rejected=2 "
                r"reasons=0,2,0,0,0,0 asr_elapsed_ms=\d+\n",
                diagnostic,
            )
        )

    def test_loss_at_window_edges_prevents_joining_across_it(self):
        for broken in (doc(BAD, GOOD), doc(GOOD, BAD), doc(BAD)):
            with self.subTest(broken=broken):
                processor, turns, _reports = self.processor(turn_merge_gap_ms=5000)
                responses = [doc(GOOD), broken]
                if len(broken["transcription"]) == 1:
                    responses.append(doc(BAD))  # recovery fails as well
                responses.append(doc(GOOD))
                with patch("rightyo.live_audio._transcribe", side_effect=responses):
                    for _ in range(3):
                        self.feed(processor)
                        self.settle(processor)
                    processor.finish()
                self.assertGreaterEqual(len(turns), 2)
                # No turn spans both windows on opposite sides of the unresolved loss.
                self.assertTrue(all(not (t.start_ms < 1640 and t.end_ms > 3280) for t in turns))

    def test_edge_attribution_cannot_bridge_a_dropped_middle_segment(self):
        processor, turns, _reports = self.processor(
            edge_attribution_ms=1000,
            turn_merge_gap_ms=5000,
            diarizer=Timeline((0, 150, 1)),
        )
        mixed = doc(segment(" LABELLED", 0, 100), BAD, segment(" UNKNOWN", 200, 300))
        with patch("rightyo.live_audio._transcribe", return_value=mixed):
            self.feed(processor)
            processor.finish()
        self.assertEqual(
            [(t.text, t.speaker_id) for t in turns],
            [
                ("LABELLED", "Speaker A"),
                ("UNKNOWN", None),
            ],
        )

    def test_literal_twenty_ms_jitter_repairs_but_twenty_one_is_rejected(self):
        accepted = _recognizer_window(doc(segment(" accepted", 200, 180)), 1000)
        self.assertEqual(
            accepted.units,
            [
                {"text": " accepted", "start_ms": 200, "end_ms": 200},
            ],
        )
        self.assertEqual(accepted.rejected, 0)
        rejected = _recognizer_window(doc(segment(" rejected", 200, 179)), 1000)
        self.assertEqual(rejected.units, [])
        self.assertEqual(rejected.rejected, 1)
        # Check the neighbour-order boundary independently too.
        for onset, texts in ((80, [" first", " next"]), (79, [" first"])):
            window = _recognizer_window(
                doc(segment(" first", 100, 150), segment(" next", onset, 160)), 1000
            )
            self.assertEqual([u["text"] for u in window.units], texts)

    def test_configured_first_decode_timeout_and_literal_five_second_retry_deadline(self):
        processor, turns, _reports = self.processor(timeout_seconds=120)
        with patch("rightyo.live_audio._transcribe", side_effect=[doc(BAD), doc(GOOD)]) as decode:
            self.feed(processor)
            processor.finish()
        self.assertEqual(
            [call.args[0].timeout_seconds for call in decode.call_args_list], [120.0, 5.0]
        )
        self.assertEqual([t.text for t in turns], ["RECOVERED_FIXTURE"])

    def test_default_first_decode_allows_thirteen_second_synthetic_child(self):
        processor, turns, _reports = self.processor()
        clock = [100.0]
        child = Mock(args=["authored-local-asr"], stdin=io.BytesIO(), stdout=io.BytesIO())
        child.poll.return_value = 0
        child.wait.return_value = 0

        def read(process, deadline):
            self.assertIs(process, child)
            clock[0] += 13.0  # scaled child runtime, no real 13 s sleep or model
            if clock[0] > deadline:
                raise subprocess.TimeoutExpired(child.args, 13.0)
            return json.dumps(doc(GOOD)).encode()

        with (
            patch("rightyo.live_audio.recognizer_dir", return_value="/var/empty"),
            patch("rightyo.live_audio.subprocess.Popen", return_value=child),
            patch("rightyo.live_audio._bounded_stdout", side_effect=read),
            patch("rightyo.live_audio.time.monotonic", side_effect=lambda: clock[0]),
        ):
            try:
                self.feed(processor)  # exercise the real CLI deadline/wait path with a fake child
                processor.finish()
            except LiveAudioError:
                self.fail("configured 30-second first decode rejected a 13-second synthetic child")
        self.assertEqual(processor.config.timeout_seconds, 30)
        self.assertEqual(child.wait.call_args.kwargs["timeout"], 17.0)
        self.assertEqual([t.text for t in turns], ["RECOVERED_FIXTURE"])

    def test_zero_length_at_exact_audio_end_is_kept_without_a_speaker_or_retry(self):
        value = doc(segment(" END_POINT", 1000, 1000))
        window = _recognizer_window(value, 1000)
        self.assertEqual(
            window.units,
            [
                {"text": " END_POINT", "start_ms": 1000, "end_ms": 1000},
            ],
        )
        self.assertEqual((window.repaired, window.rejected), (1, 0))
        processor, turns, _reports = self.processor()
        with patch("rightyo.live_audio._transcribe", return_value=value) as decode:
            for _ in range(50):
                processor.push_pcm16(VOICE)
            processor.finish()
        self.assertEqual(decode.call_count, 1)
        self.assertEqual(
            [(t.text, t.start_ms, t.end_ms, t.speaker_id) for t in turns],
            [("END_POINT", 1000, 1000, None)],
        )

    def test_review_reproduction_excludes_timeline_evidence_before_the_loss(self):
        value = doc(
            segment(" PREFIX", 0, 100),
            BAD,
            segment(" UNKNOWN", 200, 300),
            segment(" LOCAL", 1000, 1100),
        )
        for before in ((), ((0, 150, 1),), ((0, 200, 1),)):
            with self.subTest(before=before):
                processor, turns, _reports = self.processor(
                    edge_attribution_ms=100, diarizer=Timeline(*before, (1000, 1150, 1))
                )
                with patch("rightyo.live_audio._transcribe", return_value=value):
                    self.feed(processor)
                    processor.finish()
                self.assertEqual(
                    [(t.text, t.speaker_id) for t in turns][1:],
                    [("UNKNOWN", None), ("LOCAL", "Speaker A")],
                )

    def test_touching_competing_speaker_blocks_edge_inference_at_both_run_edges(self):
        for units, timeline, expected in (
            (
                doc(segment(" LABELLED", 0, 100), segment(" UNKNOWN", 200, 300)),
                Timeline((0, 150, 1), (300, 400, 2)),
                [("LABELLED", "Speaker A"), ("UNKNOWN", None)],
            ),
            (
                doc(segment(" UNKNOWN", 100, 200), segment(" LABELLED", 300, 400)),
                Timeline((0, 100, 2), (250, 400, 1)),
                [("UNKNOWN", None), ("LABELLED", "Speaker A")],
            ),
            (
                doc(segment(" LABELLED", 0, 100), segment(" UNKNOWN", 1540, 1640)),
                Timeline((0, 150, 1), (1640, 1740, 2)),
                [("LABELLED", "Speaker A"), ("UNKNOWN", None)],
            ),
        ):
            with self.subTest(units=units):
                processor, turns, _reports = self.processor(
                    edge_attribution_ms=2000, diarizer=timeline
                )
                with patch("rightyo.live_audio._transcribe", return_value=units):
                    self.feed(processor)
                    processor.finish()
                self.assertEqual([(t.text, t.speaker_id) for t in turns], expected)

    def test_recovery_preserves_privacy_barriers_and_accepts_the_public_request(self):
        from test_duck_mode import DuckControllerTests

        for end_privacy in (True, False):
            for recover_before_next in (True, False):
                with self.subTest(end_privacy=end_privacy, early=recover_before_next):
                    events = SpeechEvents()
                    events.start(
                        "window-replay", now_ms=0, addressing=Addressing(names=("Jarvis",))
                    )
                    events.drain()
                    controller = DuckControllerTests.controller(
                        self, constructor={"event_publisher": events}
                    )
                    controller._decision_status = "ready"
                    work, memory, accepted = queue.Queue(), TranscriptMemory(), []
                    processor, turns, _reports, entered, release, first, retries, decode = (
                        self.blocked_retry(
                            turn_merge_gap_ms=5000, private=controller._heard_private_span
                        )
                    )
                    controller._processor = processor

                    def accept(turn):
                        turns.append(turn)
                        accepted.append(
                            controller._accept(controller._generation, work, memory, turn)
                        )

                    processor.on_turn = accept

                    def feed(frames):
                        for frame in frames:
                            self.assertTrue(
                                controller._feed(controller._generation, processor, frame, "stdin")
                            )

                    def responses(config, pcm, register):
                        if config.timeout_seconds == 5.0 or not first:
                            return decode(config, pcm, register)
                        first.append(pcm)
                        # Second window begins at 1640 (200 ms silent pre-roll).
                        return doc(segment(" Jarvis, add the authored quokka.", 240, 400))

                    with patch("rightyo.live_audio._transcribe", side_effect=responses):
                        try:
                            feed([VOICE] * 10 + [SILENCE] * 72)
                            self.assertTrue(entered.wait(2))
                            self.assertEqual(controller._received_ms, 1640)
                            controller.duck(True)
                            feed([SILENCE] * 10)
                            self.assertEqual(controller._received_ms, 1840)
                            if end_privacy:
                                controller.duck(False)
                            if recover_before_next:
                                release.set()
                                self.settle(processor)
                                self.assertEqual(
                                    [t.text for t in turns],
                                    ["RECOVERED_FIXTURE"] if end_privacy else [],
                                )
                            feed([VOICE] * 10 + [SILENCE] * 72)
                            self.assertEqual(turns if not recover_before_next else turns[1:], [])
                        finally:
                            release.set()
                        processor.finish()
                    self.assertEqual(len(retries), 1)
                    self.assertEqual(
                        [(t.start_ms, t.end_ms) for t in turns],
                        [(20, 180), (1880, 2040)] if end_privacy else [(1880, 2040)],
                    )
                    # Existing fail-closed policy: while privacy is still on, even an
                    # earlier public span is private at acceptance. Settle discards it;
                    # the private continuation must still stand alone, never joined.
                    self.assertEqual(accepted, [False, False] if end_privacy else [True])
                    queued = [work.get_nowait() for _ in range(work.qsize())]
                    self.assertEqual(queued, turns if end_privacy else [])
                    public = [
                        e["turn"]["text"] for e in events.drain() if e["type"] == "transcript"
                    ]
                    self.assertEqual(public, [t.text for t in queued])

    def test_input_stall_barrier_waits_for_recovery_and_precedes_later_text(self):
        processor, turns, _reports, entered, release, _first, _retries, decode = self.blocked_retry(
            turn_merge_gap_ms=5000
        )
        with patch("rightyo.live_audio._transcribe", side_effect=decode):
            try:
                self.feed(processor)
                self.assertTrue(entered.wait(2))
                for _ in range(100):
                    processor.release_pending()
                self.assertEqual(len(processor._waiting), 1)
                self.feed(processor)
                self.assertEqual(turns, [])
            finally:
                release.set()
            processor.finish()
        self.assertEqual(
            [(t.text, t.start_ms, t.end_ms) for t in turns],
            [("RECOVERED_FIXTURE", 20, 180), ("LATER_FIXTURE", 1660, 1820)],
        )

    def blocked_retry(self, *, later_bad=False, **options):
        processor, turns, reports = self.processor(**options)
        entered, release = threading.Event(), threading.Event()
        first_calls, retry_calls = [], []

        def decode(config, pcm, register):
            if config.timeout_seconds == 5.0:
                retry_calls.append(pcm)
                entered.set()
                deadline = time.monotonic() + 5
                while not release.wait(0.01):
                    if register.__self__.cancelled.is_set():
                        raise LiveAudioError("Authored retry cancelled")
                    if time.monotonic() >= deadline:
                        raise LiveAudioError("Authored retry watchdog")
                return doc(GOOD)
            first_calls.append(pcm)
            if len(first_calls) == 1 or later_bad:
                return doc(BAD)
            return doc(segment(" LATER_FIXTURE", 20, 180))

        self.addCleanup(release.set)
        return processor, turns, reports, entered, release, first_calls, retry_calls, decode

    def test_hung_retry_does_not_block_ingestion_or_let_later_results_overtake(self):
        processor, turns, _reports, entered, release, first, retries, decode = self.blocked_retry()
        finished = threading.Event()
        errors = []

        def ingest():
            try:
                self.feed(processor)
                self.feed(processor)
            except BaseException as error:
                errors.append(error)
            finally:
                finished.set()

        with patch("rightyo.live_audio._transcribe", side_effect=decode):
            producer = threading.Thread(target=ingest)
            producer.start()
            try:
                self.assertTrue(entered.wait(2))
                self.assertTrue(finished.wait(2), "ingestion waited for the blocked retry")
                self.assertEqual(errors, [])
                self.assertFalse(release.is_set())
                self.assertEqual(processor.received_ms, 3280)
                self.assertEqual((len(first), len(retries)), (2, 1))
                self.assertEqual(len(processor._waiting), 2)
                self.assertEqual(turns, [])
            finally:
                release.set()
                producer.join(3)
            processor.finish()
        self.assertFalse(producer.is_alive())
        self.assertEqual(
            [(t.text, t.start_ms) for t in turns],
            [("RECOVERED_FIXTURE", 20), ("LATER_FIXTURE", 1660)],
        )
        self.assertEqual([t.utterance_id for t in turns], ["live-1", "live-2"])

    def test_two_invalid_windows_queue_and_both_recover_in_order(self):
        processor, turns, reports, entered, release, first, retries, decode = self.blocked_retry(
            later_bad=True
        )
        with patch("rightyo.live_audio._transcribe", side_effect=decode):
            try:
                self.feed(processor)
                self.assertTrue(entered.wait(2))
                self.feed(processor)
                processor.release_pending()
                self.assertEqual((len(first), len(retries)), (2, 1))
                self.assertEqual(len(processor._recoveries), 2)
                self.assertEqual((turns, reports), ([], []))
            finally:
                release.set()
            processor.finish()
        self.assertEqual(len(retries), 2)
        self.assertEqual(
            [(t.text, t.start_ms) for t in turns],
            [("RECOVERED_FIXTURE", 20), ("RECOVERED_FIXTURE", 1660)],
        )
        self.assertEqual(processor.skipped_utterances, 0)
        self.assertEqual(len(reports), 2)
        self.assertTrue(all("outcome=redecoded" in report for report in reports))
        self.assertIn("window_id=1", reports[0])
        self.assertIn("window_id=2", reports[1])
        self.assertNotIn("UNUSABLE_FIXTURE", " ".join(reports))

    def test_recoverable_oldest_and_three_good_windows_are_all_retained(self):
        processor, turns, reports, entered, release, first, retries, decode = self.blocked_retry()
        with patch("rightyo.live_audio._transcribe", side_effect=decode):
            try:
                self.feed(processor)
                self.assertTrue(entered.wait(2))
                recovery = processor._recovery
                for count in (2, 3, 4):
                    self.feed(processor)
                    self.assertEqual(len(processor._waiting), count)
                    self.assertFalse(recovery.cancelled.is_set())
                    self.assertEqual(turns, [])
                self.assertEqual((len(first), len(retries)), (4, 1))
                self.assertEqual(processor.buffered_audio_bytes, 4 * 1640 * 32)
            finally:
                release.set()
            processor.finish()
        self.assertEqual([t.text for t in turns], ["RECOVERED_FIXTURE"] + ["LATER_FIXTURE"] * 3)
        self.assertEqual([t.start_ms for t in turns], [20, 1660, 3300, 4940])
        self.assertEqual(processor.skipped_utterances, 0)
        self.assertEqual(len(reports), 1)
        self.assertIn("outcome=redecoded window_id=1", reports[0])
        self.assertEqual(processor.buffered_audio_bytes, 0)

    def test_four_recovery_slots_drop_only_the_newest_when_full(self):
        processor, turns, reports, entered, release, first, retries, decode = self.blocked_retry(
            later_bad=True
        )
        with patch("rightyo.live_audio._transcribe", side_effect=decode):
            try:
                self.feed(processor)
                self.assertTrue(entered.wait(2))
                recovery = processor._recovery
                for _ in range(4):
                    self.feed(processor)
                self.assertEqual(len(processor._recoveries), 4)
                self.assertEqual(len(retries), 1)
                self.assertFalse(recovery.cancelled.is_set())
                self.assertEqual((turns, reports), ([], []))
            finally:
                release.set()
            processor.finish()
        self.assertEqual((len(first), len(retries)), (5, 4))
        self.assertEqual([t.text for t in turns], ["RECOVERED_FIXTURE"] * 4)
        self.assertEqual([t.start_ms for t in turns], [20, 1660, 3300, 4940])
        self.assertEqual(processor.skipped_utterances, 1)
        self.assertEqual(len(reports), 5)
        self.assertTrue(all("outcome=redecoded" in report for report in reports[:4]))
        self.assertIn("outcome=lost window_id=5 start_ms=6560 end_ms=8200", reports[4])
        self.assertIn("reasons=0,1,0,0,0,1", reports[4])
        self.assertEqual(processor.buffered_audio_bytes, 0)

    def test_compacted_rejection_does_not_overflow_a_smaller_public_window(self):
        processor, turns, reports = self.processor()
        entered, release = threading.Event(), threading.Event()

        def packet(number, duration, document):
            offset = (number - 1) * 15000
            window = _recognizer_window(document, duration)
            return _FinalizedWindow(
                bytearray(b"\x01\x00" * (duration * 16)),
                offset,
                offset + duration,
                offset,
                number,
                [],
                "causal-replay",
                True,
                window.units,
                window,
                (0, 0),
                duration,
                False,
            )

        def retry(*_):
            entered.set()
            if not release.wait(3):
                raise AssertionError("test did not release authored retry")
            return doc(GOOD)

        with patch("rightyo.live_audio._transcribe", side_effect=retry):
            try:
                for number in range(1, 5):
                    processor._queue_window(packet(number, 15000, doc(BAD)))
                self.assertTrue(entered.wait(1))
                self.assertEqual(len(processor._recoveries), 4)
                recovery = processor._recovery
                for number in range(5, 39):
                    processor._queue_window(packet(number, 15000, doc(GOOD)))
                held_bytes = sum(
                    entry.held_bytes() for entry in processor._waiting if not entry.retry_pending
                )
                rejected = packet(39, 15000, doc(BAD))
                public = packet(40, 200, doc(segment(" PUBLIC_AFTER_REJECTION", 20, 180)))
                self.assertEqual((held_bytes, rejected.held_bytes()), (16_374_672, 481_536))
                self.assertEqual(public.held_bytes(), 8_028)
                self.assertGreater(held_bytes + rejected.held_bytes(), ASR_HELD_BYTES)
                rejected_pcm = rejected.pcm
                processor._queue_window(rejected)
                processor._queue_window(public)
                self.assertFalse(any(rejected_pcm))
                self.assertEqual(rejected.pcm, bytearray())
                self.assertLessEqual(
                    held_bytes + rejected.held_bytes() + public.held_bytes(), ASR_HELD_BYTES
                )
                self.assertFalse(rejected.overflow or public.overflow)
                self.assertFalse(recovery.cancelled.is_set())
            finally:
                release.set()
            processor._drain_results(wait=True)
        self.assertEqual(
            [turn.text for turn in turns],
            ["RECOVERED_FIXTURE"] * 38 + ["PUBLIC_AFTER_REJECTION"],
        )
        self.assertEqual(processor.skipped_utterances, 1)
        self.assertTrue(all("PUBLIC_AFTER_REJECTION" not in report for report in reports))

    def test_overflow_barrier_drops_thousand_token_timings_and_vad_mask(self):
        processor, _, _, entered, release, _, _, decode = self.blocked_retry()
        tokens = [segment(" a", i, i + 1) for i in range(1000)]
        result = _recognizer_window(doc({**segment(" a" * 1000, 0, 1000), "tokens": tokens}), 2000)
        self.assertEqual(len(result.spoken_intervals), 1000)
        packet = _FinalizedWindow(
            bytearray(2000 * BYTES_PER_MS),
            2000,
            4000,
            2000,
            2,
            [],
            "causal-replay",
            True,
            result.units,
            result,
            (0, 0),
            2000,
            False,
            exit_voice_span=(0, 1000),
            vad_mask=bytes(2000),
            vad_block_ms=32,
        )
        price = packet.held_bytes(compacted=True)
        with (
            patch("rightyo.live_audio._transcribe", side_effect=decode),
            patch("rightyo.live_audio.ASR_HELD_BYTES", price),
        ):
            try:
                self.feed(processor)
                self.assertTrue(entered.wait(2))
                processor._queue_window(packet)
                self.assertIs(processor._waiting[-1], packet)
                self.assertTrue(packet.overflow)
                self.assertEqual(packet.held_bytes(), price)
                self.assertIsNone(packet.window.spoken_intervals)
                self.assertIsNone(packet.vad_mask)
                self.assertLessEqual(
                    sum(p.held_bytes() for p in processor._waiting if not p.retry_pending), price
                )
            finally:
                release.set()
            processor.finish()

    def test_public_rejection_keeps_pcm_when_callback_frees_retry_slot(self):
        processor, turns, reports = self.processor()
        entered, release = threading.Event(), threading.Event()
        retry_lengths = []

        def packet(number, duration, document, offset):
            window = _recognizer_window(document, duration)
            return _FinalizedWindow(
                bytearray(b"\x01\x00" * (duration * 16)),
                offset,
                offset + duration,
                offset,
                number,
                [],
                "causal-replay",
                True,
                window.units,
                window,
                (0, 0),
                duration,
                False,
            )

        def decode(_config, pcm, _register):
            retry_lengths.append(len(pcm))
            if len(retry_lengths) == 1:
                entered.set()
                if not release.wait(10):
                    raise AssertionError("test did not release authored retry")
            return doc(GOOD)

        def privacy_off(start, end):
            # Closing the older private interval frees recovery slots while the
            # public packet is still awaiting its final admission decision.
            processor.end_privacy(800 * BYTES_PER_MS)
            return False

        with patch("rightyo.live_audio._transcribe", side_effect=decode):
            try:
                for index in range(4):
                    processor._queue_window(packet(index + 1, 200, doc(BAD), index * 200))
                self.assertTrue(entered.wait(1))
                for index in range(ASR_HELD_WINDOWS):
                    processor._queue_window(
                        packet(index + 5, 40, doc(segment(" HELD_PUBLIC", 0, 20)), 800 + index * 40)
                    )
                public = packet(ASR_HELD_WINDOWS + 5, 200, doc(BAD), 800 + ASR_HELD_WINDOWS * 40)
                processor._finalizing = public
                self.assertEqual(len(processor._recoveries), 4)
                with patch.object(processor, "_heard_private", side_effect=privacy_off) as privacy:
                    processor._queue_window(public)
                self.assertEqual(
                    privacy.call_args_list[0].args,
                    (public.offset, public.offset + public.duration_ms),
                )
                self.assertFalse(public.discarded)
                self.assertTrue(public.retry_pending)
                self.assertEqual(len(public.pcm), 200 * BYTES_PER_MS)
                self.assertFalse(public.window.reasons[5])
            finally:
                release.set()
            processor._drain_results(wait=True)
        self.assertEqual(retry_lengths, [200 * BYTES_PER_MS] * 2)
        self.assertEqual(turns[-1].text, "RECOVERED_FIXTURE")
        self.assertEqual(processor.skipped_utterances, 0)
        self.assertTrue(all("RECOVERED_FIXTURE" not in report for report in reports))

    def test_result_hold_overflow_never_cancels_the_older_recovery(self):
        processor, turns, reports, entered, release, _first, _retries, decode = self.blocked_retry()
        with (
            patch("rightyo.live_audio._transcribe", side_effect=decode),
            patch("rightyo.live_audio.ASR_HELD_WINDOWS", 1),
        ):
            try:
                self.feed(processor)
                self.assertTrue(entered.wait(2))
                recovery = processor._recovery
                for _ in range(3):
                    self.feed(processor)
                self.assertFalse(recovery.cancelled.is_set())
                self.assertEqual(len(processor._waiting), 3)  # recovery, one good, tail gap
                self.assertEqual(processor._waiting[-1].loss_count, 2)
                self.assertEqual((turns, reports), ([], []))
            finally:
                release.set()
            processor.finish()
        self.assertEqual([t.text for t in turns], ["RECOVERED_FIXTURE", "LATER_FIXTURE"])
        self.assertEqual(processor.skipped_utterances, 2)
        self.assertIn("window_id=3 last_window_id=4 windows_lost=2", reports[1])
        self.assertIn("start_ms=3280 end_ms=6560", reports[1])

    def test_result_payload_bound_preserves_oldest_and_reports_only_tail_loss(self):
        processor, turns, reports, entered, release, _first, _retries, decode = self.blocked_retry()
        with (
            patch("rightyo.live_audio._transcribe", side_effect=decode),
            patch("rightyo.live_audio.ASR_HELD_BYTES", 1),
        ):
            try:
                self.feed(processor)
                self.assertTrue(entered.wait(2))
                recovery = processor._recovery
                self.feed(processor)
                self.assertFalse(recovery.cancelled.is_set())
                self.assertEqual(len(processor._waiting), 2)
                self.assertEqual(processor._waiting[-1].pcm, b"")
            finally:
                release.set()
            processor.finish()
        self.assertEqual([t.text for t in turns], ["RECOVERED_FIXTURE"])
        self.assertEqual(processor.skipped_utterances, 1)
        self.assertIn("outcome=lost window_id=2", reports[1])

    def test_expired_retry_resolves_loss_without_waiting_for_the_blocked_worker(self):
        processor, turns, reports, entered, release, _first, _retries, decode = self.blocked_retry()
        with patch("rightyo.live_audio._transcribe", side_effect=decode):
            try:
                self.feed(processor)
                self.assertTrue(entered.wait(2))
                self.feed(processor)
                recovery = processor._recovery
                recovery.expires = 0  # authored supervisor deadline already expired
                processor.release_pending()
                self.assertTrue(recovery.cancelled.is_set())
                self.assertFalse(release.is_set())
                self.assertEqual([t.text for t in turns], ["LATER_FIXTURE"])
                self.assertIn("outcome=lost window_id=1", reports[0])
                processor.finish()  # cancelled worker does not delay EOF either
                self.assertEqual(processor.buffered_audio_bytes, 0)
            finally:
                release.set()
            self.assertTrue(recovery.done.wait(2))
        self.assertEqual(len(turns), 1)

    def test_speaker_renewal_cannot_reuse_a_delayed_old_channel(self):
        processor, turns, _reports, entered, release, _first, _retries, decode = self.blocked_retry(
            diarizer=FakeDiarizer
        )
        with patch("rightyo.live_audio._transcribe", side_effect=decode):
            try:
                self.feed(processor)
                self.assertTrue(entered.wait(2))
                old = processor._diarizer
                processor.reset_speakers()
                for _ in range(10):
                    processor.push_pcm16(SILENCE)
                self.assertIs(processor._diarizer, old)  # pending window defers renewal
                for _ in range(500):
                    processor.push_pcm16(SILENCE)
                self.assertIsNot(processor._diarizer, old)  # existing forced bound still applies
                self.assertTrue(old.closed)
            finally:
                release.set()
            processor.finish()
        self.assertEqual([t.text for t in turns], ["RECOVERED_FIXTURE"])
        self.assertIsNone(turns[0].speaker_id)

    def test_stop_cancels_recovery_and_discards_held_results_without_late_callbacks(self):
        processor, turns, reports, entered, release, _first, _retries, decode = self.blocked_retry()
        with patch("rightyo.live_audio._transcribe", side_effect=decode):
            try:
                self.feed(processor)
                self.assertTrue(entered.wait(2))
                self.feed(processor)
                recovery = processor._recovery
                processor.close()
                self.assertTrue(recovery.cancelled.is_set())
                self.assertEqual(processor.buffered_audio_bytes, 0)
            finally:
                release.set()
            self.assertTrue(recovery.done.wait(2))
            processor.release_pending()
        self.assertEqual((turns, reports), ([], []))

    def test_close_during_worker_start_reaps_child_and_releases_all_recovery_data(self):
        processor, turns, reports = self.processor()
        constructing, allow_start = threading.Event(), threading.Event()
        stop_attempted, spawned, reaped = threading.Event(), threading.Event(), threading.Event()
        allow_cleanup, stopped, stopped_again = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        repeat_join = threading.Event()
        workers, published, children, errors = [], [], [], []
        actual_lock = processor._recovery_lock

        class ObservedLock:
            def __enter__(self):
                if threading.current_thread().name == "authored-stop":
                    stop_attempted.set()  # Stop is about to contend for the held lock.
                actual_lock.acquire()
                return self

            def __exit__(self, *_args):
                actual_lock.release()

        processor._recovery_lock = ObservedLock()
        original_start, original_join = _WindowRecovery.start, _WindowRecovery.join

        def start(worker):
            workers.append(worker)
            published.append(processor._recovery)
            constructing.set()
            if not allow_start.wait(10):
                raise AssertionError("authored startup watchdog")
            original_start(worker)
            # Keep the creation/start lock held until a real synthetic child exists.
            if not spawned.wait(5):
                raise AssertionError("authored child startup watchdog")

        def join(worker):
            if threading.current_thread().name == "authored-stop-again":
                repeat_join.set()
            original_join(worker)

        def decode(config, _pcm, register):
            if config.timeout_seconds != 5.0:
                return doc(BAD)
            child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            children.append(child)
            spawned.set()
            try:
                try:
                    register(child)
                except LiveAudioError:
                    pass  # Stop may win the registration lock; the child still must be reaped.
                child.wait(timeout=5)
                reaped.set()
                if not allow_cleanup.wait(10):
                    raise AssertionError("authored cleanup watchdog")
                return doc(GOOD)  # Deliberate late result after Stop: never retain or emit it.
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=5)

        def ingest():
            try:
                for frame in [VOICE] * 10 + [SILENCE] * 72:
                    processor.push_pcm16(frame)
            except LiveAudioError:
                pass  # Concurrent Stop may end the active push.
            except BaseException as error:
                errors.append(error)

        def stop(done):
            try:
                processor.close()
            except BaseException as error:
                errors.append(error)
            finally:
                done.set()

        ingest_thread = threading.Thread(target=ingest, name="authored-input")
        stop_thread = threading.Thread(target=stop, args=(stopped,), name="authored-stop")
        repeat_thread = threading.Thread(
            target=stop, args=(stopped_again,), name="authored-stop-again"
        )
        with (
            patch("rightyo.live_audio._transcribe", side_effect=decode),
            patch.object(_WindowRecovery, "start", new=start),
            patch.object(_WindowRecovery, "join", new=join),
            patch.object(
                processor._diarizer, "close", wraps=processor._diarizer.close
            ) as close_diarizer,
        ):
            ingest_thread.start()
            try:
                self.assertTrue(constructing.wait(5))
                worker = workers[0]
                stop_thread.start()
                self.assertTrue(stop_attempted.wait(5))
                self.assertFalse(processor.closed)  # Stop cannot cross construction/start.
                self.assertFalse(stopped.is_set())
                allow_start.set()
                self.assertTrue(reaped.wait(5))
                # Cleanup is paused: Stop must join OUTSIDE the lock, and PCM remains
                # accounted for even after Stop removed both owner-side queues.
                with processor._recovery_lock:
                    self.assertTrue(processor.closed)
                    self.assertEqual((len(processor._waiting), len(processor._recoveries)), (0, 0))
                self.assertEqual(processor.buffered_audio_bytes, 1640 * 32)
                self.assertEqual(worker.packet.pcm, b"")
                self.assertFalse(stopped.is_set())
                repeat_thread.start()
                self.assertTrue(repeat_join.wait(5))
                self.assertFalse(stopped_again.is_set())
                self.assertEqual((turns, reports), ([], []))
            finally:
                allow_start.set()
                allow_cleanup.set()
                for thread in (ingest_thread, stop_thread, repeat_thread):
                    if thread.ident is not None:
                        thread.join(timeout=12)
                for child in children:
                    if child.poll() is None:
                        child.kill()
                    child.wait(timeout=5)
            self.assertTrue(stopped.is_set())
            self.assertTrue(stopped_again.is_set())
            self.assertFalse(any(t.is_alive() for t in (ingest_thread, stop_thread, repeat_thread)))
            self.assertEqual(errors, [])
            self.assertIs(published[0], worker)  # Publication BEFORE start is an invariant.
            self.assertEqual(len(children), 1)
            self.assertIsNotNone(children[0].poll())
            self.assertFalse(worker.thread.is_alive())
            self.assertTrue(worker.done.is_set())
            self.assertEqual(worker.pcm, b"")
            self.assertIsNone(worker._initial)
            self.assertIsNone(worker.result)
            self.assertIsNone(worker.packet.window)
            self.assertEqual(
                (worker.packet.pcm, worker.packet.units, worker.packet.timeline), (b"", [], [])
            )
            self.assertIsNone(processor._recovery)
            self.assertEqual(processor.buffered_audio_bytes, 0)
            processor.close()
            processor.close()
            close_diarizer.assert_called_once()
            processor.release_pending()
            self.assertEqual((turns, reports), ([], []))

    def test_close_before_scheduling_never_constructs_or_starts_recovery(self):
        processor, turns, reports = self.processor()
        processor.close()
        with patch("rightyo.live_audio._WindowRecovery") as factory:
            processor._drain_results()
            with processor._recovery_lock:
                processor._start_recovery_locked()
            factory.assert_not_called()
        self.assertEqual(processor.buffered_audio_bytes, 0)
        self.assertEqual((turns, reports), ([], []))

    def test_deferred_windows_keep_their_utterance_local_speaker_namespaces(self):
        diarizer = FakeDiarizer(None)
        diarizer.speaker_provenance = "diarization-utterance"
        processor, turns, _reports, entered, release, _first, _retries, decode = self.blocked_retry(
            diarizer=diarizer
        )
        with patch("rightyo.live_audio._transcribe", side_effect=decode):
            try:
                self.feed(processor)
                self.assertTrue(entered.wait(2))
                self.feed(processor)
            finally:
                release.set()
            processor.finish()
        self.assertEqual([t.speaker_id for t in turns], ["u1 Speaker A", "u2 Speaker A"])

    def test_silent_window_does_not_retry(self):
        processor, turns, reports = self.processor()
        with patch("rightyo.live_audio._transcribe", return_value=doc()) as decode:
            self.feed(processor)
            processor.finish()
        self.assertEqual(decode.call_count, 1)
        self.assertEqual(turns, [])
        self.assertEqual(reports, [])

    def test_private_window_has_no_diagnostics_or_public_loss_counts(self):
        processor, _turns, reports = self.processor(private=lambda start, end: True)
        with patch("rightyo.live_audio._transcribe", return_value=doc(BAD)):
            self.feed(processor)
            processor.finish()
        self.assertEqual(reports, [])
        self.assertEqual((processor.skipped_segments, processor.skipped_utterances), (0, 0))


if __name__ == "__main__":
    unittest.main()
