"""Synthetic PCM, real anonymous pipes and authored recognizer replies. No model required."""

import io
import json
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from test_edge_attribution import Timeline
from test_live_audio import SILENCE, VOICE, FakeDiarizer, document
from test_prototype import FakeCapture, await_condition
from test_whisper_window_recovery import RUNAWAY, timed_reply

from rightyo.live_audio import (
    BYTES_PER_MS,
    LiveAudioError,
    LiveConfig,
    LiveProcessor,
    WhisperConfigError,
    WhisperCppTranscriber,
)
from rightyo.prototype import PrototypeConfig, PrototypeController, PrototypeError
from rightyo.speech_backends import speech_summary, transcriber_spec
from rightyo.tool_events import SpeechEvents
from rightyo.whisper_worker import WhisperWorker

HELPER = """
import json, os, struct, sys, time
assert os.environ['HOME'] == os.environ['TMPDIR']
assert os.path.samefile(os.getcwd(), os.environ['HOME'])
assert sys.argv[2:] == ['64', 'Café Orbit']
source = sys.stdin.buffer
while header := source.read(8):
    request, size = struct.unpack('<II', header)
    data = source.read(size)
    assert len(data) == size
    segment = dict(text=' Synthetic.', offsets={'from': 0, 'to': 180})
    reply = dict(id=request, transcription=[segment])
    if mode == 'crash':
        os._exit(3)
    if mode == 'hang':
        time.sleep(60)
    if mode == 'bounds':
        segment['offsets']['to'] = 30000
    if mode == 'id':
        reply['id'] += 1
    if mode == 'malformed':
        reply['transcription'] = None
    if mode == 'oversize':
        print('x' * 2097153, flush=True)
    if mode == 'multiple':
        print(json.dumps(reply) + '\\n' + json.dumps(reply), flush=True)
    else:
        print(json.dumps(reply), flush=True)
"""

SPEC = dict(kind="whisper.cpp", persistent_worker=True, prompt="Café Orbit", max_context=64)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.helper = self.root / "rightyo-whisper-worker"
        self.cli = self.root / "whisper-cli"
        self.cli.touch()
        self.config = LiveConfig(
            "warm-replay",
            whisper_executable=self.cli,
            whisper_model=self.cli,
            diarizer=FakeDiarizer,
            provenance="causal-replay",
            whisper_persistent_worker=True,
            whisper_prompt=SPEC["prompt"],
            whisper_max_context=64,
        )
        self.turns = []
        self.reports = []
        self.install("good")

    def install(self, mode):
        self.helper.write_text(f"#!{sys.executable}\nmode = {mode!r}\n" + HELPER)
        self.helper.chmod(0o700)

    def decoder(self, **changes):
        decoder = WhisperCppTranscriber(replace(self.config, **changes))
        self.addCleanup(decoder.close)
        return decoder

    def processor(self, **changes):
        p = LiveProcessor(
            replace(self.config, report=self.reports.append, **changes), self.turns.append
        )
        self.addCleanup(p.close)
        return p

    @staticmethod
    def feed(p):
        p.push_pcm16(VOICE * 10)
        p.push_pcm16(SILENCE * 50)
        p.push_pcm16(SILENCE * 22)

    def controller(self, private=False):
        events = SpeechEvents()
        events.duck(private, now_ms=0)
        capture = FakeCapture(self.cli)
        config = PrototypeConfig(*([self.cli] * 5), transcriber=SPEC)
        controller = PrototypeController(
            config,
            event_publisher=events,
            capture_factory=lambda _: capture,
            processor_factory=lambda cfg, emit: LiveProcessor(
                replace(cfg, diarizer=FakeDiarizer), emit
            ),
        )
        self.addCleanup(controller.close)
        controller.start({"mode": "microphone"})
        await_condition(lambda: capture.started)
        return controller, capture

    def test_public_start_prewarms_before_capture_and_first_window_reuses_pid(self):
        with patch.object(
            WhisperWorker, "_spawn", autospec=True, side_effect=WhisperWorker._spawn
        ) as spawn:
            controller, capture = self.controller()
            processor = controller._processor
            worker = processor._whisper_worker
            await_condition(lambda: worker._process is not None)
            child = worker._process
            self.assertEqual(processor.received_ms, 0)
            with patch.object(processor, "_register_asr", wraps=processor._register_asr) as seen:
                for pcm in (VOICE * 10, SILENCE * 50, SILENCE * 22):
                    capture.pcm.put(pcm)
                await_condition(lambda: seen.called and not worker._busy)
                seen.assert_called_once_with(child)
            self.assertEqual(worker._process.pid, child.pid)
            spawn.assert_called_once()
            controller.stop()
            self.assertIsNotNone(child.poll())

    def test_private_start_skips_worker_until_off_then_privacy_kills_idle_child(self):
        with patch.object(
            WhisperWorker, "_spawn", autospec=True, side_effect=WhisperWorker._spawn
        ) as spawn:
            controller, capture = self.controller(private=True)
            worker = controller._processor._whisper_worker
            self.assertIsNone(worker._starter)
            spawn.assert_not_called()
            capture.pcm.put(SILENCE)
            await_condition(lambda: controller._processor.received_ms == 20)
            controller.duck(False)
            await_condition(lambda: worker._process is not None)
            child = worker._process
            controller.duck(False)
            self.assertIs(worker._process, child)
            controller.duck(True)
            self.assertIsNone(worker._process)
            self.assertIsNotNone(child.poll())
            spawn.assert_called_once()

    def test_prewarm_requires_explicit_public_state_and_opt_in(self):
        with patch.object(WhisperWorker, "prewarm") as warm:
            for state in (True, None, 0, RuntimeError()):
                predicate = Mock(side_effect=[state, state])
                p = self.processor(private=predicate)
                p.begin_privacy(0)
                p.end_privacy(0)
                p.close()
            self.processor().close()
            self.processor(whisper_persistent_worker=False, private=lambda *_: False).close()
            warm.assert_not_called()

    def delayed_start(self):
        """Suspend Popen before a handle exists, without holding any lifecycle locks."""
        entered = threading.Event()
        release = threading.Event()
        children = []
        spawn = WhisperWorker._spawn

        def delayed(worker):
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            child = spawn(worker)
            children.append(child)
            return child

        delay = patch.object(WhisperWorker, "_spawn", delayed)
        delay.start()
        self.addCleanup(delay.stop)
        p = self.processor(private=lambda *_: False)
        self.addCleanup(release.set)
        self.assertTrue(entered.wait(3))
        self.assertTrue(p._whisper_worker._starter.daemon)
        return p, children, release

    def test_decode_during_launch_coalesces_and_capture_can_continue(self):
        p, children, release = self.delayed_start()
        worker = p._whisper_worker
        for _ in range(5):
            worker.prewarm()
        p.push_pcm16(SILENCE)
        self.assertEqual(p.received_ms, 20)
        results = []
        with patch.object(worker, "_acquire", wraps=worker._acquire) as acquire:
            thread = threading.Thread(
                target=lambda: results.extend(p._transcriber.transcribe(VOICE * 10)), daemon=True
            )
            thread.start()
            await_condition(lambda: acquire.called)
            release.set()
            thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(results[0]["text"], " Synthetic.")
        self.assertEqual(children, [worker._process])

    def test_privacy_during_launch_reaps_late_child_then_warms_fresh_generation(self):
        p, children, release = self.delayed_start()
        worker = p._whisper_worker
        starter = worker._starter
        p.begin_privacy(0)
        self.assertIsNone(worker._process)
        p.end_privacy(0)
        self.assertIs(worker._starter, starter)
        release.set()
        starter.join(3)
        self.assertFalse(starter.is_alive())
        self.assertEqual(len(children), 2)
        self.assertIsNotNone(children[0].poll())
        self.assertTrue(children[0].stdout.closed)
        self.assertIs(worker._process, children[1])
        self.assertIsNone(children[1].poll())

    def check_cancelled_launch(self, closing):
        p, children, release = self.delayed_start()
        worker = p._whisper_worker
        starter = worker._starter
        if closing:
            p.close()
            p.end_privacy(0)
        else:
            p.begin_privacy(0)
        self.assertTrue(starter.is_alive())
        release.set()
        starter.join(3)
        self.assertFalse(starter.is_alive())
        self.assertIsNone(worker._process)
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll())
        self.assertTrue(children[0].stdin.closed)

    def test_stop_during_launch_never_resurrects_a_child(self):
        self.check_cancelled_launch(True)

    def test_privacy_during_launch_never_resurrects_a_child(self):
        self.check_cancelled_launch(False)

    def test_failed_prewarm_does_not_fail_initial_decode(self):
        with patch.object(WhisperWorker, "_spawn", side_effect=OSError) as spawn:
            p = self.processor(private=lambda *_: False)
            await_condition(lambda: p._whisper_worker._starter is None)
            spawn.assert_called_once()
        self.assertFalse(self.reports)
        self.feed(p)
        p.finish()
        self.assertEqual([turn.text for turn in self.turns], ["Synthetic."])

    def test_privacy_wins_while_public_predicate_is_outstanding(self):
        def stale_public(start, end):
            p.begin_privacy(0)
            return False

        p = self.processor(private=stale_public, defer_whisper_prewarm=True)
        with patch.object(WhisperWorker, "_spawn") as spawn:
            p.prewarm_whisper()
            p.close()
            spawn.assert_not_called()

    def test_retiring_private_decode_cannot_kill_fresh_public_worker(self):
        private = True
        p = self.processor(private=lambda *_: private)
        worker = p._whisper_worker
        entered = threading.Event()
        release = threading.Event()
        original = worker.decode

        def decode(*args, **kwargs):
            entered.set()
            release.wait(5)
            return original(*args, **kwargs)

        with patch.object(worker, "decode", side_effect=decode):
            thread = threading.Thread(target=self.feed, args=(p,), daemon=True)
            thread.start()
            try:
                self.assertTrue(entered.wait(3))
                private = False
                p.end_privacy(1640 * BYTES_PER_MS)
                await_condition(lambda: worker._process is not None)
                fresh = worker._process
            finally:
                release.set()
                thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertFalse(p.failed)
        self.assertIs(worker._process, fresh)
        self.assertIsNone(fresh.poll())
        self.assertFalse(self.turns)

    def test_close_guards_both_pipes_wait_and_recovery_cleanup(self):
        p = self.processor()
        child = Mock()
        child.stdin.close.side_effect = ValueError
        child.stdout.close.side_effect = OSError
        child.wait.side_effect = [subprocess.TimeoutExpired(SPEC["prompt"], 2), 0]
        p._whisper_worker._process = child
        p._recovery = recovery = Mock()
        p.close()
        child.kill.assert_called_once()
        child.stdin.close.assert_called_once()
        child.stdout.close.assert_called_once()
        await_condition(lambda: child.wait.call_count == 2)
        recovery.cancel.assert_called_once()
        recovery.join.assert_called_once()
        self.assertTrue(p._diarizer.closed)

    def test_unexpected_reset_error_still_cancels_recovery_and_closes_diarizer(self):
        p = self.processor()
        p._recovery = recovery = Mock()
        with patch.object(p._whisper_worker, "reset", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                p.close()
        recovery.cancel.assert_called_once()
        self.assertTrue(p._diarizer.closed)

    def test_local_only_strict_switch_and_safe_summary(self):
        self.assertEqual(transcriber_spec(SPEC), SPEC)
        plain = {"kind": "whisper.cpp"}
        self.assertEqual(speech_summary(SPEC, None), speech_summary(plain, None))
        path = self.root / "config.json"
        raw = dict.fromkeys(
            (
                "microphone_helper",
                "whisper_model",
                "whisper_executable",
                "diarization_model",
                "diarization_library",
            ),
            str(self.cli),
        )
        path.write_text(json.dumps(raw | {"transcriber": SPEC}))
        config = PrototypeConfig.load(path)
        self.assertEqual(config.transcriber, SPEC)
        self.assertNotIn("Café", repr(config))
        for value in (1, 0, "false", [], None):
            with self.subTest(value=value):
                path.write_text(
                    json.dumps(raw | {"transcriber": SPEC | {"persistent_worker": value}})
                )
                with self.assertRaises(PrototypeError):
                    PrototypeConfig.load(path)
                with self.assertRaises(WhisperConfigError):
                    replace(self.config, whisper_persistent_worker=value)
        with self.assertRaises(LiveAudioError):
            transcriber_spec(dict(kind="hosted-openai-compatible", persistent_worker=True))
        with self.assertRaises(WhisperConfigError):
            replace(self.config, transcriber=lambda cfg: None)
        self.helper.unlink()
        path.write_text(json.dumps(raw | {"transcriber": SPEC}))
        with self.assertRaisesRegex(PrototypeError, "worker executable unavailable"):
            PrototypeConfig.load(path)
        with self.assertRaises(WhisperConfigError):
            self.decoder()
        self.assertIsNone(self.decoder(whisper_persistent_worker=False).worker)

    def test_reuse_silence_idle_crash_and_close(self):
        d = self.decoder()
        seen = []
        for pcm in (b"", SILENCE * 10):
            self.assertEqual(d.transcribe(pcm, seen.append), [])
        self.assertFalse(seen)
        for _ in range(2):
            self.assertEqual(d.transcribe(VOICE * 500, seen.append)[0]["text"], " Synthetic.")
        self.assertIs(seen[0], seen[1])
        seen[0].kill()
        seen[0].wait(timeout=3)
        d.transcribe(VOICE * 10, seen.append)
        self.assertIsNot(seen[0], seen[-1])
        self.assertTrue(seen[0].stdin.closed)
        d.close()
        d.close()
        self.assertIsNotNone(seen[-1].poll())
        self.assertTrue(seen[-1].stdout.closed)
        with self.assertRaises(LiveAudioError):
            d.transcribe(VOICE * 10)

    def test_malformed_oversized_duplicate_and_stale_replies_stop_child(self):
        for mode in ("malformed", "oversize", "multiple", "id"):
            with self.subTest(mode=mode):
                self.install(mode)
                d = self.decoder()
                seen = []
                with self.assertRaisesRegex(LiveAudioError, "^Local recognizer failed$") as caught:
                    d.transcribe(VOICE * 10, seen.append)
                self.assertIsNone(caught.exception.__context__)
                self.assertIsNotNone(seen[0].poll())
                self.assertIsNone(d.worker._process)
                self.assertIsNone(d._window)

    def test_one_isolated_retry_after_crash_or_timeout_then_clean_restart(self):
        for mode in ("crash", "hang"):
            with self.subTest(mode=mode):
                self.turns.clear()
                self.install(mode)
                p = self.processor(timeout_seconds=1)
                with patch("rightyo.live_audio._transcribe", return_value=document()) as retry:
                    self.feed(p)
                    self.assertIsNone(p._whisper_worker._process)
                    self.install("good")
                    self.feed(p)
                    p.finish()
                retry.assert_called_once()
                options = retry.call_args.args[0]
                self.assertFalse(options.padded)
                self.assertEqual(
                    (options.whisper_max_context, options.whisper_prompt), (64, SPEC["prompt"])
                )
                self.assertEqual([turn.text for turn in self.turns], ["Hello.", "Synthetic."])
                self.assertTrue(any("worker_failed=1" in line for line in self.reports))

    def test_runaway_segment_rejected_on_both_attempts(self):
        self.install("bounds")
        p = self.processor()
        with patch("rightyo.live_audio._transcribe", return_value=document(end=30000)) as retry:
            self.feed(p)
            p.finish()
        retry.assert_called_once()
        options, pcm, _ = retry.call_args.args
        self.assertTrue(options.padded)
        self.assertEqual(options.whisper_max_context, 64)
        self.assertEqual(options.whisper_prompt, SPEC["prompt"])
        self.assertEqual(len(pcm), 1640 * BYTES_PER_MS)
        self.assertFalse(self.turns)
        self.assertEqual(p.skipped_segments, 2)
        self.assertEqual(p.skipped_utterances, 1)

    def test_short_worker_bounds_retry_wavs_preserve_original_samples_and_stream_offset(self):
        self.install("bounds")
        spans = []
        p = self.processor(
            diarizer=Timeline((1200, 1600, 1)),
            on_labelled_spans=lambda uid, pieces: spans.append(pieces),
        )
        # One second before the window, then 240 ms pre-roll and 900 ms of voice.
        pcm = SILENCE * 12 + VOICE * 45 + SILENCE * 72
        reply = timed_reply(240)
        waves = []

        def inspect(_pipe, data):
            with wave.open(io.BytesIO(data)) as wav:
                waves.append(wav.readframes(wav.getnframes()))

        child = Mock()
        child.wait.return_value = 0
        original = subprocess.Popen

        def launch(argv, **kwargs):
            # Only mock the CLI. The primary uses the authored pipe helper.
            return child if argv[0] == str(self.cli.resolve()) else original(argv, **kwargs)

        with (
            patch("rightyo.live_audio.subprocess.Popen", side_effect=launch),
            patch("rightyo.live_audio._feed", side_effect=inspect),
            patch(
                "rightyo.live_audio._bounded_stdout",
                side_effect=[json.dumps(d).encode() for d in (RUNAWAY, reply)],
            ),
        ):
            p.push_pcm16(SILENCE * 50)
            for start in range(0, len(pcm), 32000):
                p.push_pcm16(pcm[start : start + 32000])
            p.finish()
        self.assertEqual(waves, [pcm + bytes(ms * BYTES_PER_MS) for ms in (500, 1000)])
        self.assertEqual([(t.start_ms, t.end_ms) for t in self.turns], [(1260, 1540)])
        self.assertEqual(spans, [((1260, 1540),)])

    def test_double_bounds_splits_original_pcm_and_preserves_stream_speaker_evidence(self):
        self.install("bounds")
        labelled = []
        p = self.processor(
            diarizer=Timeline((1200, 1600, 1), (6200, 6600, 2)),
            on_labelled_spans=lambda uid, spans: labelled.append((uid, spans)),
        )
        # One second outside the window, then 240 ms of pre-roll. The quietest
        # central frame is 5 s into the window, away from the midpoint.
        left = SILENCE * 12 + VOICE * 238
        right = SILENCE + VOICE * 349
        pcm = SILENCE * 50 + left + right
        attempts = []

        def decode(config, data, register):
            attempts.append((config, bytes(data)))
            return [
                document(end=30000),
                document(240, 480, " First"),
                document(260, 520, " Second"),
            ][len(attempts) - 1]

        with patch("rightyo.live_audio._transcribe", side_effect=decode):
            for start in range(0, len(pcm), 32000):
                p.push_pcm16(pcm[start : start + 32000])
            p.finish()
        self.assertEqual([data for _, data in attempts], [left + right, left, right])
        self.assertEqual([c.padded for c, _ in attempts], [True, False, False])
        self.assertTrue(all(c.whisper_max_context == 64 for c, _ in attempts))
        self.assertTrue(all(c.whisper_prompt == SPEC["prompt"] for c, _ in attempts))
        first, second, third = (c.timeout_seconds for c, _ in attempts)
        self.assertTrue(0 < third <= second < first == 5)
        self.assertEqual(
            [(t.text, t.start_ms, t.end_ms, t.speaker_id) for t in self.turns],
            [("First", 1240, 1480, "Speaker A"), ("Second", 6260, 6520, "Speaker B")],
        )
        self.assertEqual(labelled, [("live-1", ((1240, 1480),)), ("live-2", ((6260, 6520),))])
        self.assertEqual([t.word_attribution.strict_word_count for t in self.turns], [1, 1])
        self.assertTrue(all(t.exit_available is None for t in self.turns))
        self.assertEqual((p.skipped_segments, p.skipped_utterances), (2, 0))
        self.assertIn("outcome=redecoded window_id=1 start_ms=1000 end_ms=13000", self.reports[0])
        self.assertIn("split_ms=5000 split_segments=1,1", self.reports[0])

    def test_privacy_aborts_inflight_even_at_exact_public_end_then_can_resume(self):
        self.install("hang")
        p = self.processor()
        errors = []

        def run():
            try:
                self.feed(p)
            except Exception as error:
                errors.append(error)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 3
        while p._asr_process is None and time.monotonic() < deadline:
            time.sleep(0.01)
        child = p._asr_process
        self.assertIsNotNone(child)
        original = p._finalizing.pcm
        p.begin_privacy(1640 * BYTES_PER_MS)
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertIsNotNone(child.poll())
        self.assertFalse(any(original))
        self.assertIsNone(p._recovery)
        self.assertFalse(self.turns)
        self.assertFalse(self.reports)
        self.assertFalse(p.closed)
        p.end_privacy(1640 * BYTES_PER_MS)
        self.install("good")
        self.feed(p)
        p.finish()
        self.assertEqual([turn.text for turn in self.turns], ["Synthetic."])

    def test_privacy_cancels_active_retry_and_idle_primary(self):
        self.install("bounds")
        p = self.processor()
        entered = threading.Event()
        release = threading.Event()

        def retry(config, pcm, register):
            entered.set()
            release.wait(3)
            return document()

        with patch("rightyo.live_audio._transcribe", side_effect=retry):
            try:
                self.feed(p)
                self.assertTrue(entered.wait(3))
                active = p._recovery
                original = active.pcm
                child = p._whisper_worker._process
                p.begin_privacy(1640 * BYTES_PER_MS)
                self.assertIsNotNone(child.poll())
                self.assertTrue(active.cancelled.is_set())
                self.assertFalse(any(original))
            finally:
                release.set()
            p.finish()
        self.assertFalse(self.turns)
        self.assertIsNone(active.result)

    def test_unknown_or_private_audio_never_leaves_resident_child(self):
        for private in (True, None):
            p = self.processor(private=lambda *args: private)
            self.feed(p)
            self.assertIsNone(p._whisper_worker._process)
            p.finish()

    def test_injected_local_decoder_is_still_killed_on_privacy_and_close(self):
        decoder = self.decoder()
        p = self.processor(whisper_persistent_worker=False, transcriber=decoder)
        self.feed(p)
        first = decoder.worker._process
        p.begin_privacy(1640 * BYTES_PER_MS)
        self.assertIsNotNone(first.poll())
        p.end_privacy(1640 * BYTES_PER_MS)
        self.feed(p)
        second = decoder.worker._process
        p.close()
        self.assertIsNotNone(second.poll())

    def test_cancellation_guard_aborts_without_retry(self):
        self.install("hang")
        stop = threading.Event()
        decoder = self.decoder(cancelled=stop.is_set)
        seen = []
        with self.assertRaises(LiveAudioError):
            decoder.transcribe(VOICE * 10, lambda proc: (seen.append(proc), stop.set()))
        self.assertIsNone(decoder._window)
        self.assertIsNotNone(seen[0].poll())

    def test_stop_even_when_worker_does_not_read_a_full_request(self):
        self.helper.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n")
        d = self.decoder()
        started = threading.Event()
        seen = []

        def run():
            try:
                d.transcribe(VOICE * 750, lambda proc: (seen.append(proc), started.set()))
            except LiveAudioError:
                pass

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.assertTrue(started.wait(3))
        d.close()
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertIsNotNone(seen[0].poll())
        self.assertTrue(seen[0].stdin.closed)


# Build the actual request loop against a model-free whisper.cpp test double.
# The load marker must arrive before the parent writes even a request header.
WHISPER_STUB = """
#include <cstdio>
enum sampling { WHISPER_SAMPLING_BEAM_SEARCH, WHISPER_SAMPLING_GREEDY };
struct whisper_context {};
struct whisper_state {};
struct whisper_full_params {
    struct { int best_of; } greedy;
    bool print_progress, token_timestamps, suppress_nst, no_context;
    int n_max_text_ctx;
    const char *initial_prompt;
};
struct options { bool flash_attn; };
struct token { int id, t0, t1; float p; };
const char *whisper_version() { return "1.9.4"; }
whisper_full_params whisper_full_default_params(sampling) { return {}; }
options whisper_context_default_params() { return {}; }
whisper_context *whisper_init_from_file_with_params_no_state(const char *, options) {
    std::fputs("loaded\\n", stderr);
    return new whisper_context;
}
void whisper_free(whisper_context *m) { delete m; }
whisper_state *whisper_init_state(whisper_context *) { return new whisper_state; }
void whisper_free_state(whisper_state *s) { delete s; }
int whisper_full_with_state(whisper_context *, whisper_state *, whisper_full_params,
                            float *, int) { return 0; }
int whisper_full_n_segments_from_state(whisper_state *) { return 1; }
const char *whisper_full_get_segment_text_from_state(whisper_state *, int) { return nullptr; }
int whisper_full_get_segment_t0_from_state(whisper_state *, int) { return 0; }
int whisper_full_get_segment_t1_from_state(whisper_state *, int) { return 1; }
int whisper_full_n_tokens_from_state(whisper_state *, int) { return 2; }
token whisper_full_get_token_data_from_state(whisper_state *, int, int) { return {}; }
const char *whisper_token_to_str(whisper_context *, int) { return nullptr; }
"""


@unittest.skipUnless(shutil.which("c++"), "C++17 compiler required")
class NativeWorkerTests(unittest.TestCase):
    def test_context_parsing_startup_order_and_null_text(self):
        source = Path(__file__).resolve().parents[1] / "native" / "whisper_worker.cpp"
        with tempfile.TemporaryDirectory() as directory:
            helper = Path(directory) / "worker"
            (helper.parent / "whisper.h").write_text(WHISPER_STUB)
            subprocess.run(
                ["c++", "-std=c++17", "-I", directory, source, "-o", helper],
                check=True,
                timeout=30,
            )
            for bad in ("64abc", "64 ", "257", ""):
                result = subprocess.run(
                    [helper, "stub", bad, ""], input=b"", capture_output=True, timeout=3
                )
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stderr, b"")
            with subprocess.Popen(
                [helper, "stub", "64", ""],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as child:
                try:
                    self.assertTrue(select.select([child.stderr], [], [], 3)[0])
                    self.assertEqual(child.stderr.readline(), b"loaded\n")
                    reply, _ = child.communicate(struct.pack("<IIh", 7, 2, 1), timeout=3)
                finally:
                    child.kill()
            self.assertEqual(child.returncode, 0)
            segment = json.loads(reply)["transcription"][0]
            self.assertEqual(segment["text"], "")
            self.assertEqual([token["text"] for token in segment["tokens"]], ["", ""])
