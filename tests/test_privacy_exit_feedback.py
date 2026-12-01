"""Privacy feedback exercised with authored turns, PCM and voice/VAD decisions."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_conversation import decided
from test_duck_mode import OURS, SESSION, heard
from test_duck_mode import enrolled as enrolled_roles
from test_silero_vad import AdversarialReplay, Replay, fake_worker, tones

from rightyo import tool_events
from rightyo.live_speaker_id import BYTES_PER_MS, EnrolledRoles, EntryScore, PrivateTurnAudio
from rightyo.prototype import PrototypeConfig, PrototypeController
from rightyo.self_voice import SelfVoiceConfig
from rightyo.tool_events import MAX_PLAYBACKS, MAX_PRIVATE_SEEN, SpeechEvents


class RefusedExitFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.notes = []
        self.roles = enrolled_roles()
        self.roles.source.labels["Speaker B"] = ("bound", "guest")
        self.roles.exit_audio = PrivateTurnAudio()
        self.roles.source.settings = SimpleNamespace(entry_threshold=0.35)
        self.roles.source._report = Mock()
        self.events = SpeechEvents(report=self.notes.append, retention_ms=6000)
        self.initial_events = self.start()

    def start(self, session=SESSION):
        self.events.start(
            session,
            addressing=OURS,
            priority=self.roles,
            duck=True,
            self_voice=SelfVoiceConfig(enabled=True),
        )
        started = self.events.drain()
        self.events.duck(True, now_ms=0, ack=True)
        return [*started, *self.assert_actions("on")]

    def assert_actions(self, *actions):
        events = self.events.drain()
        for event in events:
            # Mirror haild's validatePrivacy and reject any new fields on the wire.
            self.assertEqual(event["type"], "privacy")
            self.assertIn(event["action"], {"on", "exit", "status"})
            keys = {"type", "action", "schema_version", "sequence", "session_id", "emitted_at_ms"}
            if event["action"] == "on":
                keys.add("at_ms")
                self.assertIs(type(event["at_ms"]), int)
                self.assertGreaterEqual(event["at_ms"], 0)
            self.assertEqual(set(event), keys)
        self.assertEqual([event["action"] for event in events], list(actions))
        self.assertTrue(self.events.ducked)
        return events

    def defer(
        self,
        text="Jarvis, privacy off.",
        *,
        at=100,
        uid=None,
        speaker=None,
        scores=(0.9, 0.9),
        final_probe=False,
        incomplete=False,
        inferred=False,
        emission_clock=None,
    ):
        score = self.roles.source.exit_score = Mock(
            side_effect=[EntryScore(value, None, 0, "scored") for value in scores]
        )
        pending = []
        name = text.find("Jarvis")
        if "privacy off" in text:
            phrase = "privacy off"
        elif "start listening" in text:
            phrase = "start listening"
        else:
            phrase = ""
        timings = []
        if name >= 0:
            timings.append((name, name + len("Jarvis"), at, at + 400))
        if phrase:
            left = text.index(phrase)
            timings.append((left, left + len(phrase), at + 500, at + 1000))
        guard = Mock(side_effect=[True] * len(timings) + [final_probe])
        turn = replace(
            heard(uid or f"acoustic-{at}", at, at + 1000, text, speaker),
            session_id=self.events._session,
            acoustic_span_ms=(at, at + 1000),
            exit_timings=tuple(timings),
            exit_available=guard,
            defer_exit=pending.append,
            recognition_loss_end_ms=at + 1 if incomplete else 0,
        )
        audio = self.roles.exit_audio
        audio.replace(turn, bytearray(b"\x01\x00" * 16_000))
        original = audio.pcm
        checks = self.events.prepare_transcript(turn, inferred=inferred)
        after_prepare = (len(audio.pcm), audio.key is not None, any(original))
        self.events.transcript(
            turn, turn.end_ms, voice_checks=checks, inferred=inferred, emission_clock=emission_clock
        )
        return pending, score, original, guard, after_prepare

    def test_private_voice_and_pcm_trace_matches_5a61f4f(self):
        # This table is the observed 5a61f4f trace. Check the same trace in both
        # worktrees using the real PrivateTurnAudio and EnrolledRoles.exit_voice.
        # Counts are select, exit approval, enrolled owner lookup, verifier, VAD probe.
        # PCM is sampled after prepare, during the hold, and after resolution.
        empty = (0, False, False)
        two_parts = (900 * BYTES_PER_MS, True, False)
        one_part = (400 * BYTES_PER_MS, True, False)
        silent = ((0, 0, 0, 0, 0), empty, empty, empty)
        corpus = (
            ("Jarvis, privacy off.", {}, ((1, 1, 2, 2, 3), two_parts, two_parts, empty)),
            (
                "Jarvis, start listening.",
                {"final_probe": True},
                ((1, 1, 2, 2, 3), two_parts, two_parts, empty),
            ),
            (
                "Jarvis, privacy off.",
                {"scores": (0.1, 0.9)},
                ((1, 1, 1, 1, 1), two_parts, two_parts, empty),
            ),
            ("Jarvis, start listening to the podcast", {}, silent),
            ("Jarvis, privacy off?", {}, silent),
            ("Jarvis; privacy off.", {}, silent),
            ("Jarvis, don't start listening.", {}, silent),
            ("Jarvis is going to start listening to the podcast", {}, silent),
            ("The kettle is on.", {}, silent),
            ("Jarvis, privacy off.", {"incomplete": True}, silent),
            ("Jarvis, privacy off.", {"inferred": True}, silent),
            ("Jarvis", {}, ((1, 1, 2, 1, 2), one_part, one_part, empty)),
        )
        for index, (text, options, expected) in enumerate(corpus):
            with self.subTest(text=text, **options):
                with (
                    patch.object(
                        self.roles, "select_exit_audio", wraps=self.roles.select_exit_audio
                    ) as select,
                    patch.object(
                        self.events, "_exit_approval", wraps=self.events._exit_approval
                    ) as approval,
                    patch.object(
                        self.roles, "enrolled_owner", wraps=self.roles.enrolled_owner
                    ) as owner,
                ):
                    pending, score, original, guard, prepared = self.defer(
                        text, uid=f"parity-{index}", **options
                    )
                    audio = self.roles.exit_audio
                    held = (len(audio.pcm), audio.key is not None, any(original))
                    retained = audio.pcm
                    with patch.object(tool_events, "monotonic", return_value=30.0, create=True):
                        for resolve in pending:
                            resolve(3000)
                    released = (len(audio.pcm), audio.key is not None, any(original))
                    self.assertFalse(any(retained))
                    counts = (
                        select.call_count,
                        approval.call_count,
                        owner.call_count,
                        score.call_count,
                        guard.call_count,
                    )
                    self.assertEqual((counts, prepared, held, released), expected)
                self.events.drain()

    def test_bound_owner_near_misses_are_silent_without_checks(self):
        with patch.object(self.events, "_exit_approval", wraps=self.events._exit_approval) as owner:
            for index, phrase in enumerate(
                (
                    "Jarvis, privacy off?",
                    "Jarvis, start listening to the podcast",
                    "Jarvis; privacy off.",
                    "Jarvis, don't start listening.",
                    "Jarvis, can you turn privacy off?",
                    "Jarvis, privacy off.",
                )
            ):
                with self.subTest(phrase=phrase):
                    start = index * 11_000
                    turn = heard(f"near-{index}", start, start + 1000, phrase)
                    if index == 5:
                        turn = replace(turn, recognition_loss_end_ms=start + 1)
                    self.events.transcript(turn, turn.end_ms)
                    owner.assert_not_called()
                    self.assert_actions()

    def test_ordinary_speech_mention_is_silent(self):
        turn = heard("mention", 100, 1100, "Jarvis is going to start listening to the podcast")
        self.events.transcript(turn, turn.end_ms)
        self.assert_actions()

    def test_name_only_veto_is_silent_after_its_existing_voice_check(self):
        pending, score, _, _, _ = self.defer("Jarvis")
        (resolve,) = pending
        resolve(3000)
        self.assert_actions()
        self.assertEqual(score.call_count, 1)
        self.assertIsNone(self.events._private_name_end)

    def test_only_final_vad_veto_of_verified_named_exit_gets_status(self):
        pending, score, pcm, guard, _ = self.defer(emission_clock=lambda: 4000)
        self.assert_actions()
        (resolve,) = pending
        resolve(3000)
        (status,) = self.assert_actions("status")
        self.assertEqual(status["emitted_at_ms"], 1100)
        self.assertEqual(score.call_count, 2)
        self.assertEqual(guard.call_count, 3)
        self.assertFalse(any(pcm))

    def test_refused_exit_feedback_keeps_event_timestamps_monotonic(self):
        pending, score, _, guard, _ = self.defer(emission_clock=lambda: 4000)
        (resolve,) = pending
        resolve(3000)
        self.assertEqual((score.call_count, guard.call_count), (2, 3))
        following = heard("status-after-refusal", 1500, 2000, "Are you listening?")
        self.events.transcript(following, following.end_ms)
        events = [*self.initial_events, *self.assert_actions("status", "status")]
        for previous, current in zip(events, events[1:], strict=False):
            self.assertGreater(current["sequence"], previous["sequence"])
            self.assertGreaterEqual(current["emitted_at_ms"], previous["emitted_at_ms"])

    def test_split_exit_gets_status_only_when_both_parts_have_owner_evidence(self):
        pending, name_score, _, _, _ = self.defer("Jarvis,", final_probe=True)
        (resolve,) = pending
        resolve(3000)
        self.assert_actions()
        self.assertEqual(name_score.call_count, 1)
        pending, phrase_score, _, _, _ = self.defer("privacy off.", at=3200)
        (resolve,) = pending
        resolve(6100)
        self.assert_actions("status")
        self.assertEqual(phrase_score.call_count, 1)
        self.assertIsNone(self.events._private_name_end)

    def test_accepted_exit_still_emits_exit_only(self):
        pending, score, _, _, _ = self.defer(final_probe=True)
        (resolve,) = pending
        resolve(3000)
        self.assert_actions("exit")
        self.assertEqual(score.call_count, 2)

    def test_veto_before_scoring_and_failed_owner_check_stay_silent(self):
        for at, scores, expected_checks in ((None, (0.9, 0.9), 0), (3000, (0.9, 0.1), 2)):
            with self.subTest(at=at, scores=scores):
                pending, score, pcm, _, _ = self.defer(scores=scores, uid=f"veto-{at}")
                (resolve,) = pending
                resolve(at)
                self.assert_actions()
                self.assertEqual(score.call_count, expected_checks)
                self.assertFalse(any(pcm))

    def test_existing_status_question_takes_precedence(self):
        pending, score, _, _, _ = self.defer("Are you listening? Jarvis, privacy off.")
        (resolve,) = pending
        resolve(3000)
        self.assert_actions("status")
        self.assertEqual(score.call_count, 2)
        pending, _, _, _, _ = self.defer(at=5000)
        (resolve,) = pending
        resolve(8000)
        self.assert_actions("status")

    def test_status_on_split_name_prevents_a_second_status(self):
        pending, name_score, _, _, _ = self.defer("Are you listening? Jarvis,", final_probe=True)
        (resolve,) = pending
        resolve(3000)
        self.assert_actions("status")
        pending, phrase_score, _, _, _ = self.defer("privacy off.", at=3200)
        (resolve,) = pending
        resolve(6100)
        self.assertEqual((name_score.call_count, phrase_score.call_count), (1, 1))
        self.assert_actions()

    def test_reply_window_on_sample_clock_vetoes_feedback(self):
        config = PrototypeConfig(None, None, None, None, None)
        controller = PrototypeController(config, event_publisher=self.events)
        self.addCleanup(controller.close)
        controller._event_terminal = False
        controller._received_ms = 1100
        controller.reply_window("clip", 500 * 16, 1000 * 16, 0)
        pending, score, _, guard, _ = self.defer()
        (resolve,) = pending
        resolve(3000)
        self.assertEqual((score.call_count, guard.call_count), (2, 3))
        self.assert_actions()

    def test_reply_end_without_start_vetoes_feedback_within_echo_margin(self):
        self.events.reply("ended", now_ms=1000)
        for index, (start, expected) in enumerate(((1100, ()), (1300, ()), (1301, ("status",)))):
            with self.subTest(start=start):
                pending, score, _, guard, _ = self.defer(at=start)
                (resolve,) = pending
                with patch.object(tool_events, "monotonic", return_value=index * 30, create=True):
                    resolve(5000)
                self.assertEqual((score.call_count, guard.call_count), (2, 3))
                self.assert_actions(*expected)

    def test_settled_non_enrolled_participant_vetoes_feedback(self):
        for index, (binding, expected) in enumerate(
            (
                (("unknown", "mick"), ()),
                (None, ("status",)),
                (("insufficient", "mick"), ("status",)),
            )
        ):
            with self.subTest(binding=binding):
                self.roles.source.labels["Speaker C"] = binding
                source = self.roles.source
                with (
                    patch.object(source, "binding_snapshot", wraps=source.binding_snapshot) as read,
                    patch.object(tool_events, "monotonic", return_value=30.0 * index, create=True),
                ):
                    pending, score, _, guard, _ = self.defer(
                        at=100 + index * 4000, speaker="Speaker C"
                    )
                    (resolve,) = pending
                    resolve(3000 + index * 4000)
                self.assertEqual((score.call_count, guard.call_count), (2, 3))
                self.assert_actions(*expected)
                self.assertEqual(read.call_count, 1 + len(expected))

    def test_feedback_timestamp_cannot_expire_a_pending_public_decision(self):
        # The public turn ends at 1 s. A decision at 6.9 s is still within 6 s
        # retention even if the controller's stream clock has reached 7.1 s.
        self.events.duck(False, now_ms=0)
        public = heard("public", 100, 1000, "Jarvis, open the synthetic ledger.")
        self.events.transcript(public, 1000)
        self.assertEqual([e["type"] for e in self.events.drain()], ["transcript"])
        self.events.duck(True, now_ms=1500)
        pending, _, _, _, _ = self.defer(at=2000, emission_clock=lambda: 7100)
        (resolve,) = pending
        resolve(6000)
        feedback = self.events.drain()
        self.events.decision(decided(public, "attend"), 6900)
        events = self.events.drain()
        self.assertEqual([e["type"] for e in events], ["attention", "request"])
        self.assertEqual([e["emitted_at_ms"] for e in events], [6900, 6900])
        self.assertEqual(events[-1]["turn"]["utterance_id"], "public")
        # The baseline has no refusal event and must dispatch the same request.
        for status in feedback:
            self.assertEqual(
                (status["type"], status["action"], status["emitted_at_ms"]),
                ("privacy", "status", 3000),
            )

    def test_cooldown_survives_privacy_toggles_but_resets_on_session_start(self):
        with patch.object(tool_events, "monotonic", return_value=30.0, create=True):
            pending, _, _, _, _ = self.defer()
            (resolve,) = pending
            resolve(3000)
            self.assert_actions("status")
            self.events.duck(False, now_ms=3500)
            self.events.duck(True, now_ms=4000)
            pending, _, _, _, _ = self.defer(at=4100)
            (resolve,) = pending
            resolve(6000)
            self.assert_actions()
            self.events.end("stopped", 6500)
            self.events.drain()
            self.start("next-session")
            pending, _, _, _, _ = self.defer()
            (resolve,) = pending
            resolve(3000)
            self.assert_actions("status")

    def test_evicted_playback_vetoes_delayed_feedback_without_changing_scoring(self):
        self.events.reply("started", now_ms=100)
        self.events.reply("ended", now_ms=1100)
        for index in range(MAX_PLAYBACKS):
            start = 2000 + index * 100
            self.events.reply("started", now_ms=start)
            self.events.reply("ended", now_ms=start + 50)
        pending, score, _, _, _ = self.defer()
        (resolve,) = pending
        resolve(4000)
        self.assert_actions()
        self.assertEqual(score.call_count, 2)
        start = 2000 + MAX_PLAYBACKS * 100 + 1000
        pending, score, _, _, _ = self.defer(at=start)
        (resolve,) = pending
        resolve(start + 3000)
        self.assert_actions("status")
        self.assertEqual(score.call_count, 2)

    def test_current_non_owner_binding_vetoes_feedback_even_with_passing_isolated_voice(self):
        pending, score, _, _, _ = self.defer(speaker="Speaker B")
        (resolve,) = pending
        resolve(3000)
        self.assert_actions()
        self.assertEqual(score.call_count, 2)

    def test_playback_reported_during_final_probe_vetoes_feedback(self):
        pending, score, _, guard, _ = self.defer()

        def probe():
            if guard.call_count < 3:
                return True
            self.events.reply("started", now_ms=1000)
            return False

        guard.side_effect = probe
        (resolve,) = pending
        resolve(3000)
        self.assert_actions()
        self.assertEqual(score.call_count, 2)

    def test_non_owner_rebind_during_final_probe_vetoes_feedback(self):
        pending, score, _, guard, _ = self.defer(speaker="Speaker A")

        def probe():
            if guard.call_count < 3:
                return True
            self.roles.source.labels["Speaker A"] = ("bound", "guest")
            return False

        guard.side_effect = probe
        (resolve,) = pending
        resolve(3000)
        self.assert_actions()
        self.assertEqual(score.call_count, 2)

    def test_feedback_cooldown_uses_monotonic_emission_time_for_delayed_turns(self):
        for start, monotonic, expected in (
            (100, 30.0, ("status",)),
            (20_000, 39.999, ()),
            (5000, 40.0, ("status",)),
        ):
            with self.subTest(start=start, monotonic=monotonic):
                pending, score, _, _, _ = self.defer(at=start)
                (resolve,) = pending
                with patch.object(tool_events, "monotonic", return_value=monotonic, create=True):
                    resolve(25_000)
                self.assert_actions(*expected)
                self.assertEqual(score.call_count, 2)

    def test_reoffer_after_private_id_eviction_cannot_play_feedback_again(self):
        with patch.object(tool_events, "monotonic", return_value=30.0, create=True) as clock:
            pending, _, _, _, _ = self.defer()
            (resolve,) = pending
            resolve(3000)
            self.assert_actions("status")
            for index in range(MAX_PRIVATE_SEEN):
                start = 2000 + index * 100
                turn = heard(f"ordinary-{index}", start, start + 100, "The kettle is on.")
                self.events.transcript(turn, turn.end_ms)
            self.assert_actions()
            self.assertNotIn("acoustic-100", self.events._private_seen)
            clock.return_value = 60.0
            pending, score, _, _, _ = self.defer()
            (resolve,) = pending
            resolve(80_000)
            self.assert_actions()
            self.assertEqual(score.call_count, 2)
            # A different delayed turn still qualifies, even though its speech
            # timestamp is less than ten seconds after the original's.
            pending, _, _, _, _ = self.defer(at=3000)
            (resolve,) = pending
            resolve(83_000)
            self.assert_actions("status")

    def test_refusal_reason_appears_only_in_privacy_off_summary(self):
        pending, _, _, _, _ = self.defer()
        (resolve,) = pending
        resolve(3000)
        self.assert_actions("status")
        self.assertEqual(self.notes, [])
        self.events.duck(False, now_ms=4000)
        (summary,) = self.notes
        self.assertTrue(summary.startswith("privacy off: "))
        self.assertIn(" exit_refused=1 ", summary)
        self.assertIn(" exit_refused_voice_unavailable=1", summary)


class RefusedExitWorkerReplayTests(Replay, unittest.TestCase):
    # Reuse the baseline replay and authored subprocess without changing existing tests.
    exercise = AdversarialReplay.exercise
    clean_timed_control = AdversarialReplay.clean_timed_control

    def worker(self, speech):
        self.vad = fake_worker(self, speech)
        return self.vad

    def test_final_worker_veto_gives_feedback_but_an_exit_question_stays_silent(self):
        exit_voice = EnrolledRoles.exit_voice

        def close_worker_after_owner_checks(roles, turn, match):
            result = exit_voice(roles, turn, match)
            self.assertEqual(result, "pass")
            self.vad.close()
            return result

        with patch.object(EnrolledRoles, "exit_voice", new=close_worker_after_owner_checks):
            self.clean_timed_control(0, worker_action="during_hold", expected=(["status"], 2))
        fan = tones((50, 1000))
        voice = tones((50, 1000), (200, 3000), (400, 1000))
        self.exercise(
            fan * 4 + voice * 10 + fan * 24,
            [(416, 672)],
            (400, 1400),
            words=[(400, 500, "Jarvis,"), (500, 580, " privacy"), (580, 1400, " off?")],
            expected=([], 0),
        )
