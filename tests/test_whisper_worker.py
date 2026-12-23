"""Synthetic PCM, real anonymous pipes and authored recognizer replies. No model required."""

import json
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from test_live_audio import SILENCE, VOICE, FakeDiarizer, document

from rightyo.live_audio import (
    BYTES_PER_MS,
    LiveAudioError,
    LiveConfig,
    LiveProcessor,
    WhisperConfigError,
    WhisperCppTranscriber,
)
from rightyo.prototype import PrototypeConfig, PrototypeError
from rightyo.speech_backends import speech_summary, transcriber_spec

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
