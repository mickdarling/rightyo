"""#352: synthetic input and authored CLI documents only."""

import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from test_live_audio import SILENCE, VOICE, FakeDiarizer
from test_whisper_window_recovery import BAD, GOOD, RUNAWAY, doc, segment, timed_reply

from rightyo.asr_trace import AsrTrace
from rightyo.capture import StdinPcmCapture
from rightyo.live_audio import LiveConfig, LiveProcessor
from rightyo.prototype import PrototypeConfig, PrototypeController, PrototypeError
from rightyo.tool_events import SpeechEvents

WINDOW = VOICE * 10 + SILENCE * 72
SHORT = VOICE * 9 + WINDOW  # 1,820 ms including hangover
ASSET = Path(__file__)


def push(processor, data):
    for start in range(0, len(data), 6400):
        processor.push_pcm16(data[start : start + 6400])


class AsrTraceTests(unittest.TestCase):
    def setUp(self):
        self.lines, self.turns = [], []
        self.events = SpeechEvents()
        self.events.start("trace-test", duck=True)
        self.trace = AsrTrace(lambda: self.events.capture_epoch, self.lines.append)
        self.addCleanup(self.trace.close)
        self.enterContext(patch("rightyo.live_audio.recognizer_dir", return_value="/var/empty"))

    def processor(self, **options):
        config = LiveConfig(
            "SESSION_CANARY",
            ASSET,
            ASSET,
            diarizer=FakeDiarizer(None),
            provenance="causal-replay",
            asr_trace=self.trace,
            **options,
        )
        processor = LiveProcessor(config, self.turns.append)
        self.addCleanup(processor.close)
        return processor

    def drain(self):
        self.trace.close()
        self.trace._thread.join(2)
        self.assertFalse(self.trace._thread.is_alive())

    def public(self, pcm):
        self.trace.capture(0, len(pcm), self.events.capture_epoch, 7)

    def test_strict_opt_in(self):
        with tempfile.TemporaryDirectory() as root:
            config = Path(root) / "config.json"
            assets = dict.fromkeys(
                (
                    "whisper_executable",
                    "whisper_model",
                    "diarization_library",
                    "diarization_model",
                    "microphone_helper",
                ),
                str(ASSET),
            )
            config.write_text(json.dumps(assets))
            self.assertFalse(PrototypeConfig.load(config).asr_trace)
            for value in (True, False, 1, "true", None):
                config.write_text(json.dumps(dict(assets, asr_trace=value)))
                if type(value) is bool:
                    self.assertIs(PrototypeConfig.load(config).asr_trace, value)
                else:
                    with self.assertRaises(PrototypeError):
                        PrototypeConfig.load(config)

    def test_public_window_turn_link_and_closed_numeric_grammar(self):
        processor = self.processor(turn_merge_gap_ms=3000, end_of_turn=lambda pcm: 0.01)
        pcm = VOICE * 617 + SILENCE * 72
        self.public(pcm)
        word = segment(" WORD_CANARY", 20, 300)
        tail = {**word, "tokens": [{**word, "p": 0.875, "id": "ID_CANARY"}]}
        with patch(
            "rightyo.live_audio._transcribe",
            side_effect=[
                doc(segment(" FIRST_CANARY", 0, 11900)),
                doc(segment(" BAD_CANARY", 0, 2790)),
                doc(tail),
            ],
        ):
            push(processor, pcm)
            processor.finish()
        self.drain()
        self.assertEqual([t.text for t in self.turns], ["FIRST_CANARY WORD_CANARY"])
        self.assertEqual(len(self.lines), 3)
        first, second, turn = self.lines
        self.assertIn("window_id=1 start_ms=0 end_ms=12000 close=cap", first)
        self.assertIn("first_active_ms=0 last_active_ms=11980 complete=0 outcome=ok", first)
        self.assertRegex(
            second,
            (
                r"^asr_window_trace window_id=2 start_ms=12000 end_ms=13780 close=hangover "
                r"first_active_ms=12000 last_active_ms=12320 complete=0 outcome=salvaged "
                r"segments=1 rejected=1 offsets_ms=\+0/\+1010 retry_mode=silence "
                r"retry_outcome=ok retry_segments=1 retry_offsets_ms=none asr_elapsed_ms=\d+ "
                r"queue_depth=7 recovery_depth=0$"
            ),
        )
        self.assertRegex(
            turn,
            (
                r"^asr_turn turn_id=1 window_ids=1,2 start_ms=0 end_ms=12300 duration_ms=12300 "
                r"energy_db=-\d+\.\d\d mean_p=0\.8750 segments=2 dropped=0 has_speaker=1 "
                r"release=eof$"
            ),
        )
        for canary in ("Speaker A", "CANARY", "whisper", str(ASSET), repr(VOICE[:4])):
            self.assertNotIn(canary, "".join(self.lines))

    def test_empty_salvage_signed_offsets_loss_and_release_reason(self):
        processor = self.processor(turn_merge_gap_ms=3000)
        pcm = WINDOW * 3
        self.public(pcm)
        with patch(
            "rightyo.live_audio._transcribe",
            side_effect=[doc(), doc(BAD, GOOD), doc(BAD), doc(segment(" BAD", 1650, 1750))],
        ):
            push(processor, pcm)
            processor.finish()
        self.drain()
        self.assertEqual(len(self.lines), 4)
        self.assertIn("outcome=empty", self.lines[0])
        self.assertIn("outcome=salvaged", self.lines[1])
        self.assertIn("outcome=lost", self.lines[2])
        self.assertIn("offsets_ms=-500/-1540 retry_mode=silence retry_outcome=lost", self.lines[2])
        self.assertIn("retry_offsets_ms=+1650/+110", self.lines[2])
        self.assertIn("window_ids=2 ", self.lines[3])
        self.assertIn("release=loss", self.lines[3])

    def test_split_trace_counts_contributing_segments_and_preserves_word_boundary(self):
        processor = self.processor()
        pcm = VOICE * 600
        self.public(pcm)
        word = segment("Second", 100, 200)
        with patch(
            "rightyo.live_audio._transcribe",
            side_effect=[
                doc(BAD),
                doc(BAD),
                doc(segment("First", 0, 5900)),
                doc({**word, "tokens": [{**word, "p": 0.75}]}),
            ],
        ):
            push(processor, pcm)
            processor.finish()
        self.drain()
        self.assertEqual([t.text for t in self.turns], ["First Second"])
        self.assertIn("outcome=salvaged", self.lines[0])
        self.assertIn("retry_outcome=lost", self.lines[0])
        self.assertIn("window_ids=1 start_ms=0 end_ms=6200", self.lines[1])
        self.assertIn("mean_p=0.7500 segments=2", self.lines[1])

    def test_short_trace_separates_padding_token_loss_from_fresh_decode(self):
        processor = self.processor()
        self.public(SHORT)
        padded = {
            **segment(" PADDING_CANARY", 10, 1900),
            "tokens": [segment(" PADDING_CANARY", 1820, 1900)],
        }
        with patch(
            "rightyo.live_audio._transcribe", side_effect=[RUNAWAY, doc(padded), timed_reply()]
        ):
            push(processor, SHORT)
            processor.finish()
        self.drain()
        self.assertEqual([t.text for t in self.turns], ["Blue flag."])
        window, turn = self.lines
        self.assertIn("outcome=salvaged segments=1 rejected=2 offsets_ms=+0/+28180", window)
        self.assertIn("retry_outcome=lost retry_segments=1 retry_offsets_ms=+10/+80", window)
        self.assertIn("short_segments=1 short_offsets_ms=none token_bounds=1", window)
        self.assertIn("window_ids=1 start_ms=20 end_ms=300", turn)
        self.assertIn("mean_p=0.6250 segments=1", turn)
        for value in ("CANARY", "Blue", "flag"):
            self.assertNotIn(value, str(self.lines))

    def test_short_loss_traces_three_original_window_errors(self):
        processor = self.processor()
        self.public(SHORT)
        with patch("rightyo.live_audio._transcribe", return_value=RUNAWAY) as decode:
            push(processor, SHORT)
            processor.finish()
        self.drain()
        self.assertEqual(decode.call_count, 3)
        self.assertEqual(self.turns, [])
        self.assertEqual(len(self.lines), 1)
        self.assertIn("outcome=lost segments=1 rejected=3", self.lines[0])
        self.assertIn("short_segments=1 short_offsets_ms=+0/+28180", self.lines[0])
        self.assertNotIn("CANARY", str(self.lines))

    def test_short_fallback_refuses_unstamped_mixed_and_stale_capture(self):
        epoch = self.events.capture_epoch
        stale = object()
        for first, rest in ((None, epoch), (stale, epoch), (stale, stale), (None, None)):
            with self.subTest(first=first, rest=rest):
                reports = []
                processor = self.processor(report=reports.append)
                pcm = SILENCE + SHORT
                self.trace.capture(0, 2, first, 0)  # even one sample of pre-roll matters
                self.trace.capture(2, len(pcm), rest, 0)
                with patch(
                    "rightyo.live_audio._transcribe", side_effect=[RUNAWAY, RUNAWAY, timed_reply()]
                ) as decode:
                    push(processor, pcm)
                    processor.finish()
                self.assertEqual(decode.call_count, 2)
                self.assertEqual(reports, [])
                self.assertEqual((processor.skipped_segments, processor.skipped_utterances), (0, 0))
        self.drain()
        self.assertEqual((self.turns, self.lines), ([], []))

    def test_short_publication_rechecks_epoch_after_last_decode(self):
        reports, spans = [], []
        processor = self.processor(
            report=reports.append, on_labelled_spans=lambda uid, pieces: spans.append(pieces)
        )
        self.public(SHORT)

        def decode(config, pcm, register):
            if getattr(config, "silence_ms", 0) != 1000:
                return RUNAWAY
            self.events.duck(True, now_ms=1820)
            self.events.duck(False, now_ms=1820)
            return timed_reply()

        with patch("rightyo.live_audio._transcribe", side_effect=decode) as transcribe:
            push(processor, SHORT)
            processor.finish()
        self.drain()
        self.assertEqual(transcribe.call_count, 3)
        self.assertEqual((self.turns, self.lines, reports, spans), ([], [], [], []))
        self.assertEqual((processor.skipped_segments, processor.skipped_utterances), (0, 0))

    def test_short_recovery_checks_capture_stamps_even_without_trace(self):
        for mixed in (False, True):
            with self.subTest(mixed=mixed):
                events = SpeechEvents()
                controller = PrototypeController(
                    PrototypeConfig(*([ASSET] * 5)),
                    event_publisher=events,
                    audio_input=io.BytesIO(SHORT),
                    audio_provenance="causal-replay",
                )
                self.addCleanup(controller.close)
                enqueue = StdinPcmCapture._enqueue

                def stamp(capture, data):
                    if mixed and capture._stream.tell() == len(data):
                        capture._chunk_epoch = None
                    enqueue(capture, data)

                with (
                    patch("rightyo.prototype.recognizer_dir", return_value="/var/empty"),
                    patch("rightyo.live_audio._Diarizer", FakeDiarizer),
                    patch.object(StdinPcmCapture, "_enqueue", stamp),
                    patch("rightyo.prototype.AsrTrace") as trace,
                    patch(
                        "rightyo.live_audio._transcribe",
                        side_effect=[RUNAWAY, RUNAWAY, timed_reply()],
                    ) as decode,
                ):
                    controller.start({"mode": "stdin"})
                    controller._audio_thread.join(3)
                    self.assertEqual(controller._phase, "complete")
                trace.assert_not_called()
                self.assertEqual(decode.call_count, 2 if mixed else 3)
                stream = [e["turn"]["text"] for e in events.drain() if e["type"] == "transcript"]
                self.assertEqual(stream, [] if mixed else ["Blue flag."])

    def test_both_halves_lost_reports_bounded_numeric_evidence_per_attempt(self):
        reports = []
        processor = self.processor(report=reports.append)
        pcm = VOICE * 600
        self.public(pcm)
        padding = {
            **segment(" PADDING_CANARY", 11000, 12100),
            "tokens": [segment(" PADDING_CANARY", 12000, 12100)],
        }
        with patch(
            "rightyo.live_audio._transcribe",
            side_effect=[
                doc(segment(" OVERSHOOT_CANARY", 10, 13500)),
                doc(padding),
                doc(segment(" LEFT_CANARY", 0, 30000)),
                doc(segment(" RIGHT_CANARY", 6000, 10**30)),
            ],
        ) as decode:
            push(processor, pcm)
            processor.finish()
        self.drain()
        self.assertEqual(decode.call_count, 4)
        self.assertEqual(self.turns, [])
        self.assertEqual((processor.skipped_segments, processor.skipped_utterances), (4, 1))
        self.assertEqual(len(reports), 1)
        self.assertIn("asr_window outcome=lost window_id=1 start_ms=0 end_ms=12000", reports[0])
        self.assertIn("units=0 repaired=0 rejected=4 reasons=0,4,0,0,0,0", reports[0])
        self.assertIn("split_ms=6000 split_segments=1,1", reports[0])
        self.assertNotIn("offsets_ms", reports[0])
        self.assertEqual(len(self.lines), 1)
        self.assertIn("outcome=lost segments=1 rejected=4 offsets_ms=+10/+1500", self.lines[0])
        self.assertIn(
            "retry_outcome=lost retry_segments=1 retry_offsets_ms=+11000/+100", self.lines[0]
        )
        self.assertIn("left_offsets_ms=+0/+24000 right_offsets_ms=+6000/+999999", self.lines[0])
        self.assertIn("token_bounds=1", self.lines[0])
        self.assertNotIn("CANARY", str(reports + self.lines))

    def test_smart_turn_closure_and_unchanged_observers(self):
        calls = []
        processor = self.processor(
            end_of_turn=lambda pcm: 0.99,
            on_diarized_head=lambda uid, head: calls.append((uid, head)),
            on_labelled_spans=lambda uid, spans: calls.append((uid, spans)),
        )
        self.public(WINDOW)
        with patch("rightyo.live_audio._transcribe", return_value=doc(GOOD)):
            push(processor, WINDOW)
            processor.finish()
        self.drain()
        self.assertEqual(len(self.turns), 1)
        self.assertEqual(calls, [("live-1", len(self.turns[0].text)), ("live-1", ((20, 180),))])
        self.assertIn("close=smart_turn", self.lines[0])
        self.assertIn("release=complete", self.lines[1])

    def test_frame_private_unknown_or_mixed_with_public_word_times(self):
        for verdict in (True, None, "unknown", RuntimeError()):

            def private(start, end):
                if start >= 20:
                    return False
                if isinstance(verdict, Exception):
                    raise verdict
                return verdict

            processor = self.processor(private=private)
            self.public(WINDOW)
            with patch("rightyo.live_audio._transcribe", return_value=doc(GOOD)):
                push(processor, WINDOW)
                processor.finish()
        self.drain()
        self.assertEqual(self.lines, [])
        self.assertEqual(len(self.turns), 4)

    def test_private_capture_backlog_after_off_and_unstamped_partial_pre_roll(self):
        for private_bytes in (len(WINDOW), 2):
            with self.subTest(private_bytes=private_bytes):
                events = self.events
                config = PrototypeConfig(None, None, None, None, None, asr_trace=True)
                controller = PrototypeController(config, event_publisher=events)
                self.addCleanup(controller._closed.set)
                capture = StdinPcmCapture(io.BytesIO())
                controller._capture = capture
                controller._attach_capture_mask(capture)
                self.assertIsNone(events.unlabelled_scorer)
                controller.duck(True)
                data = io.BytesIO(SILENCE + WINDOW)

                def read(limit):
                    if data.tell() >= private_bytes and events.ducked:
                        controller.duck(False)
                    return data.read(min(limit, private_bytes) if not data.tell() else limit)

                capture._receive(read)
                self.assertFalse(events.ducked)
                processor = self.processor(private=controller._heard_private_span)
                with patch("rightyo.live_audio._transcribe", return_value=doc(GOOD)):
                    while capture.queue_depth:
                        controller._feed(controller._generation, processor, capture.read(), "stdin")
                    processor.finish()
        self.drain()
        self.assertEqual(self.lines, [])
        self.assertEqual(len(self.turns), 2)

    def test_held_turn_cannot_cross_empty_privacy_epoch_or_mixed_source(self):
        processor = self.processor(turn_merge_gap_ms=3000)
        self.public(WINDOW)
        with patch("rightyo.live_audio._transcribe", return_value=doc(GOOD)):
            push(processor, WINDOW)
            self.events.duck(True, now_ms=1640)
            self.events.duck(False, now_ms=1640)
            self.trace.capture(len(WINDOW), 2 * len(WINDOW), self.events.capture_epoch, 0)
            push(processor, WINDOW)
            processor.finish()
        self.drain()
        self.assertEqual(len(self.turns), 1)
        self.assertTrue(any("window_id=2 " in line for line in self.lines))
        self.assertFalse(any(line.startswith("asr_turn") for line in self.lines))

    def test_delayed_retry_loses_trace_eligibility_on_epoch_change(self):
        processor = self.processor()
        self.public(WINDOW)
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def decode(config, pcm, register):
            if config.timeout_seconds != 5:
                return doc(BAD)
            started.set()
            release.wait(5)
            return doc(GOOD)

        with patch("rightyo.live_audio._transcribe", side_effect=decode):
            push(processor, WINDOW)
            self.assertTrue(started.wait(2))
            self.events.duck(True, now_ms=1640)
            self.events.duck(False, now_ms=1640)
            release.set()
            processor.finish()
        self.drain()
        self.assertEqual(self.lines, [])
        self.assertEqual(len(self.turns), 1)

    def test_stalled_sink_never_blocks_host_privacy_or_stop_and_stale_queue_is_dropped(self):
        stalled, release, stopped = threading.Event(), threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def blocked(line):
            self.lines.append(line)
            stalled.set()
            release.wait(5)

        # Seven records per window. Saturate the 64-slot queue while the host
        # still gets all six turn fragments per window, in order.
        parts = []
        for start in range(0, 600, 100):
            parts.extend([segment(" WORD", start, start + 50), BAD])
        config = PrototypeConfig(*([ASSET] * 5), asr_trace=True, turn_merge_gap_ms=0)
        events = SpeechEvents()
        controller = PrototypeController(
            config,
            event_publisher=events,
            audio_input=io.BytesIO(WINDOW * 10),
            audio_provenance="causal-replay",
        )
        self.addCleanup(controller.close)
        with (
            patch("rightyo.prototype.recognizer_dir", return_value="/var/empty"),
            patch("rightyo.live_audio._Diarizer", FakeDiarizer),
            patch("rightyo.live_audio._transcribe", return_value=doc(*parts)),
            patch("rightyo.asr_trace._stderr", blocked),
        ):
            controller.start({"mode": "stdin"})
            self.assertTrue(stalled.wait(2))
            controller._audio_thread.join(2)
            self.assertFalse(controller._audio_thread.is_alive())
            self.assertEqual(controller._phase, "complete")
            trace = controller._session_processor.config.asr_trace
            self.assertTrue(trace._thread.is_alive())
            self.assertTrue(trace._pending.full())
            self.assertEqual(sum(e["type"] == "transcript" for e in events.drain()), 60)

            def stop():
                controller.duck(True)
                controller.stop()
                stopped.set()

            thread = threading.Thread(target=stop, daemon=True)
            thread.start()
            try:
                self.assertTrue(stopped.wait(1))
                self.assertTrue(events.ducked)
            finally:
                release.set()
                thread.join(2)
                trace._thread.join(2)
            self.assertEqual(len(self.lines), 1)
