"""Synthetic PCM, scripted word timings and enrolled bindings for the #326 live path."""

import threading
import unittest
from dataclasses import replace
from unittest.mock import patch

from test_conversation import SESSION, decided
from test_edge_attribution import SPEECH, Timeline, Units
from test_live_speaker_id import ENTRIES, Harness, ScriptedEmbedder, settings, tone, wait_for
from test_presence_identity import Bindings
from test_request_outcomes import outcome
from test_turn_merge import BoundShadow
from test_unlabelled_voiceprint import DiagnosticEmbedder

from rightyo.contracts import Addressing, Conversation, Dismissal, SpeakerPriority, WordAttribution
from rightyo.live_audio import FRAME_BYTES, LiveConfig, LiveProcessor
from rightyo.live_speaker_id import EnrolledRoles
from rightyo.tool_events import SpeechEvents

OWNER, OTHER = "Speaker A", "Speaker B"
MODE = Conversation(require_guest_address=True, follow_up_min_probability=0.5)
BODY_TAIL = ((" Show the", 0, 400), (" chart", 480, 700))
OWNER_BODY = ((0, 420, 1),)
DIAGNOSTIC_KEYS = {
    "strict_word_count",
    "inferred_word_count",
    "strict_speakers",
    "standing_reason",
    "speaker_label",
    "speaker_bound_to_owner",
    "speaker_binding_state",
    "speaker_binding_source",
    "speaker_provenance",
    "diagnostic_error",
    "voiceprint_owner_score",
    "voiceprint_speech_ms",
    "voiceprint_unavailable",
}


class StrictOwnerStandingTests(unittest.TestCase):
    def start(self, mode=MODE, *, roles=None, **options):
        if roles is None:
            roles = EnrolledRoles(SpeakerPriority(owners=("owner",)))
            roles.source = BoundShadow({OWNER: ("bound", "owner"), OTHER: ("bound", "guest")})
        self.events = SpeechEvents(request_control=True)
        self.events.start(
            SESSION,
            conversation=mode,
            priority=roles,
            addressing=Addressing.from_names(["Jarvis"]),
            **options,
        )
        self.events.drain()

    def replay(self, *windows, **settings):
        """One second of authored speech and two of silence per scripted ASR window."""
        turns, inferred, heads = [], set(), {}
        units, timeline = Units(), Timeline()
        processor = LiveProcessor(
            LiveConfig(
                SESSION,
                provenance="causal-replay",
                transcriber=units,
                diarizer=timeline,
                edge_attribution_ms=300,
                tail_join_ms=1000,
                pre_roll_ms=20,
                on_inferred=inferred.add,
                on_diarized_head=heads.__setitem__,
                **settings,
            ),
            turns.append,
        )
        self.addCleanup(processor.close)
        for words, segments in windows:
            units.units = Units(*words).units
            timeline.timeline = Timeline(*segments).timeline
            for offset in range(0, len(SPEECH), FRAME_BYTES * 10):
                processor.push_pcm16(SPEECH[offset : offset + FRAME_BYTES * 10])
        processor.finish()
        return [(t, t.utterance_id in inferred, heads[t.utterance_id]) for t in turns]

    def submit(self, replayed, *, label="attend", score=0.98, after_transcript=None):
        turn, inferred, head = replayed
        self.assertFalse(turn.overlap)
        self.events.transcript(turn, turn.end_ms, inferred=inferred, diarized_head=head)
        if after_transcript is not None:
            after_transcript()
        event = decided(turn, label, attend=score, confidence=score)
        if label == "uncertain":
            # A raw attend plurality below the ordinary request floor.
            decision = replace(
                event.decision,
                attention_choice="attend",
                probabilities={"attend": score, "ignore": 0.30, "uncertain": 0.70 - score},
            )
            event = replace(event, decision=decision)
        self.events.decision(event, turn.end_ms)
        return self.events.drain()

    def publish(self, replayed, *, label="attend", score=0.98, dispatch=True):
        output = self.submit(replayed, label=label, score=score)
        (transcript,) = [e["turn"] for e in output if e["type"] == "transcript"]
        self.assertNotIn("word_attribution", transcript)
        (attention,) = [e for e in output if e["type"] == "attention"]
        evidence = attention["decision"]
        requests = [e for e in output if e["type"] == "request"]
        self.assertEqual(len(requests), int(dispatch))
        if dispatch:
            self.assertEqual(requests[0]["request_id"], attention["request_id"])
            self.assertEqual(requests[0]["turn"], transcript)
            self.assertEqual(requests[0]["decision"], evidence)
        else:
            self.assertNotIn("request_id", attention)
        return evidence

    def assert_standing(self, evidence, strict, inferred, speakers, reason):
        self.assertEqual(evidence["strict_word_count"], strict)
        self.assertEqual(evidence["inferred_word_count"], inferred)
        self.assertEqual(evidence["strict_speakers"], speakers)
        self.assertEqual(evidence["standing_reason"], reason)

    def test_unnamed_owner_with_edge_word_or_joined_tail(self):
        for start in (480, 860):  # After the timeline by 60 ms (edge) or 440 ms (tail join).
            with self.subTest(start=start):
                self.start()
                words = (BODY_TAIL[0], (" chart", start, 1000))
                (turn,) = self.replay((words, OWNER_BODY))
                self.assertTrue(turn[1])
                self.assert_standing(self.publish(turn), 2, 1, [OWNER], "strict_owner")

    def test_undelimited_owner_address_with_inferred_last_or_first_word(self):
        words = ((" Jarvis", 0, 180), (" the chart is", 260, 660), (" ready", 720, 920))
        for start, end, head in ((0, 680, len("Jarvis the chart is")), (220, 940, None)):
            with self.subTest(start=start):
                self.start()
                (turn,) = self.replay((words, ((start, end, 1),)))
                self.assertEqual(turn[1:], (True, head))
                self.assert_standing(self.publish(turn), 4, 1, [OWNER], "strict_owner")

    def test_joined_inferred_wake_name_promotes_owner_abstention(self):
        self.start()
        words = ((" Jarvis", 0, 150), (" the chart is ready", 720, 1000))
        (turn,) = self.replay(
            (words, ((680, 1000, 1),)),
            turn_merge_gap_ms=1000,
            turn_wake_word=lambda text: text == "Jarvis",
            turn_owner=lambda fragment: fragment["speaker"] == OWNER,
        )
        self.assertEqual(turn[1:], (True, None))
        evidence = self.publish(turn, label="uncertain", score=0.44)
        self.assertEqual(evidence["label"], "attend")
        self.assertNotIn("follow_up", evidence)
        self.assert_standing(evidence, 4, 1, [OWNER], "strict_owner")

    def test_only_owners_word_is_an_inferred_tail_of_a_guest_request(self):
        self.start()
        # B covers the body. A speaks only in the tail, with too little coverage
        # for a strict label. Tail joining publishes it with B's turn.
        words = ((" Jarvis the chart is", 0, 400), (" ready", 800, 1000))
        (turn,) = self.replay((words, ((0, 420, 2), (850, 950, 1))))
        self.assertEqual((turn[0].speaker_id, turn[1]), (OTHER, True))
        evidence = self.publish(turn, dispatch=False)
        self.assertTrue(evidence["guest_unaddressed"])
        self.assert_standing(evidence, 4, 1, [OTHER], "strict_other")

    def test_conflicting_strict_label_on_a_bound_turn_stays_guest(self):
        self.start()
        (turn,) = self.replay((BODY_TAIL, ((0, 420, 2),)))
        # The live splitter normally separates labels. Even a producer that gives
        # this composite the owner's turn label cannot erase B's strict words.
        heard, inferred, head = turn
        evidence = self.publish((replace(heard, speaker_id=OWNER), inferred, head), dispatch=False)
        self.assert_standing(evidence, 2, 1, [OTHER], "strict_other")

    def test_coverage_only_on_bound_owner_has_no_strict_words(self):
        self.start()
        # Partial coverage supplies A's label for the first unit; the edge pass
        # labels the last word. Neither supplies a strictly covered word.
        (turn,) = self.replay((BODY_TAIL, ((0, 350, 1),)), word_label_coverage=0.8)
        self.assertEqual((turn[0].speaker_id, turn[1]), (OWNER, True))
        evidence = self.publish(turn, dispatch=False)
        self.assertTrue(evidence["guest_unaddressed"])
        self.assert_standing(evidence, 0, 3, [], "no_strict_words")

    def test_collapsed_restart_discards_the_superseded_strict_words(self):
        self.start()
        (turn,) = self.replay(
            (((" Read the chart", 0, 900),), ((0, 1000, 1),)),
            (((" Read the chart now", 20, 1000),), ((3100, 4000, 1),)),
            end_of_turn=lambda pcm: 1.0,
            turn_complete_hold_ms=3000,
            turn_collapse_restarts=True,
            word_label_coverage=0.8,
        )
        self.assertEqual(turn[0].text, "Read the chart now")
        self.assertEqual(turn[0].speaker_id, OWNER)
        self.assert_standing(self.publish(turn, dispatch=False), 0, 4, [], "no_strict_words")

    def collapsed_named_restart(self, verb):
        opening, last, _ = ("Jarvis " + verb).rsplit(" ", 2)
        ((current, inferred, head),) = self.replay(
            (
                ((" " + opening, 0, 750), (" " + last, 790, 900)),
                ((0, 770, 1),),
            ),
            (
                ((" Jarvis " + verb, 20, 1000),),
                ((3000, 4200, 1),),
            ),
            end_of_turn=lambda pcm: 1.0,
            turn_complete_hold_ms=3000,
            turn_collapse_restarts=True,
            word_label_coverage=0.8,
        )
        self.assertEqual(current.text, "Jarvis " + verb)
        self.assertIsNone(head)
        self.assertTrue(inferred)
        self.assertEqual(current.word_attribution, WordAttribution(5, 0, frozenset({OWNER})))
        return current, inferred, head

    def test_owner_vocative_fallback_after_full_restart_with_strict_replacement(self):
        for verb in ("read the chart now", "stop the charts now"):
            with self.subTest(verb=verb):
                bindings = Bindings()
                bindings.set(OWNER, "bound", "owner")
                bindings.set(OTHER, "bound", "guest")
                roles = EnrolledRoles(
                    SpeakerPriority(owners=("owner",), stop_phrases=("Jarvis stop the charts now",))
                )
                roles.source = bindings
                notes = []
                self.start(
                    Conversation(cue_when_others_ms=120000), roles=roles, dismissal=Dismissal()
                )
                self.events._report = notes.append
                current, inferred, head = self.collapsed_named_restart(verb)
                guest = replace(
                    current,
                    utterance_id="guest",
                    start_ms=0,
                    end_ms=1100,
                    text="Please open the ledger",
                    speaker_id=OTHER,
                    word_attribution=WordAttribution(4, 0, frozenset({OTHER})),
                )
                self.events.transcript(guest, guest.end_ms)
                self.events.decision(decided(guest, "attend"), guest.end_ms)
                self.assertTrue(any(e["type"] == "request" for e in self.events.drain()))
                witness = replace(
                    guest,
                    utterance_id="witness",
                    speaker_id="Speaker C",
                    start_ms=1200,
                    end_ms=2300,
                    word_attribution=WordAttribution(4, 0, frozenset({"Speaker C"})),
                )
                self.events.transcript(witness, witness.end_ms, expect_decision=False)
                bindings.presence_scores[witness.speaker_id, witness.utterance_id] = True
                current = replace(
                    current, start_ms=current.start_ms + 2400, end_ms=current.end_ms + 2400
                )
                bindings.owner_turns.add((current.speaker_id, current.utterance_id))
                self.events.transcript(
                    current, current.end_ms, inferred=inferred, diarized_head=head
                )
                self.assertTrue(self.events._others_present_restrict(current))
                self.assertEqual(
                    self.events._authority_role(current.utterance_id, "owner"), "unknown"
                )
                self.events.decision(decided(current, "attend"), current.end_ms)
                output = self.events.drain()
                if verb.startswith("stop"):
                    (dismiss,) = (e for e in output if e["type"] == "dismiss")
                    self.assertEqual(dismiss["scope"], ["playback"])
                    self.assertFalse(dismiss["withdrawn_request_ids"])
                    self.assertFalse(any(e["type"] == "request" for e in output))
                else:
                    self.assertTrue(any(e["type"] == "request" for e in output), notes)
                self.assertFalse(any(e["type"] == "override" for e in output))
                self.assertIn("attention_passed reason=owner_vocative_fallback", notes)
                self.assertIn(SESSION + ":guest", self.events._open)

    def restart_with_voiceprint(self, vector, *, gate=None, with_head=False):
        h = Harness(
            ScriptedEmbedder(
                [[1, 0, 0], [0, 1, 0]] + ([[1, 0, 0]] if gate is not None else []) + [vector],
                gate=gate,
            ),
            config=settings(roles=True, single_turn_bind_threshold=0.7),
            entries=ENTRIES[:2],
        )
        h.shadow.start()
        self.addCleanup(h.shadow.close)
        if gate is not None:
            gate.set()
            self.addCleanup(gate.set)
        h.speak(1.5, OWNER)
        wait_for(lambda: h.shadow.scored == 1)
        current, inferred, head = self.collapsed_named_restart("read the chart now")
        roles = EnrolledRoles(SpeakerPriority(owners=("owner",)))
        roles.source = h.shadow
        self.start(Conversation(cue_when_others_ms=120000), roles=roles)
        self.events._report = h.lines.append
        witness = replace(
            current,
            utterance_id="witness",
            start_ms=1500,
            end_ms=3000,
            speaker_id=OTHER,
            word_attribution=WordAttribution(5, 0, frozenset({OTHER})),
        )
        h.shadow.audio(tone(1.5))
        h.shadow.turn(witness, spans=((1500, 3000),))
        wait_for(lambda: h.shadow.scored == 2)
        self.events.transcript(witness, witness.end_ms, expect_decision=False)
        start = 3000
        if gate is not None:
            gate.clear()
            blocker = replace(current, utterance_id="blocker", start_ms=3000, end_ms=4500)
            h.shadow.audio(tone(1.5))
            h.shadow.turn(blocker, spans=((3000, 4500),))
            wait_for(lambda: h.embedder.calls == 3)
            start = 4500
        current = replace(current, start_ms=start, end_ms=start + 1500)
        self.events.transcript(
            current,
            current.end_ms,
            inferred=inferred,
            diarized_head=len(current.text) if with_head else head,
        )
        h.shadow.audio(tone(1.5))
        h.shadow.turn(current, spans=((current.start_ms, current.end_ms),), inferred=inferred)
        return h, current

    def test_queued_restart_score_can_admit_a_vocative(self):
        gate = threading.Event()
        h, current = self.restart_with_voiceprint([1, 0, 0], gate=gate)
        check_started, decision_done = threading.Event(), threading.Event()
        match = h.shadow.matches_owner_turn

        def check(*args):
            check_started.set()
            return match(*args)

        def decide():
            self.events.decision(decided(current, "attend"), current.end_ms)
            decision_done.set()

        with patch.object(h.shadow, "matches_owner_turn", side_effect=check):
            thread = threading.Thread(target=decide)
            thread.start()
            try:
                self.assertTrue(check_started.wait(2))
                decision_done.wait(0.1)
            finally:
                gate.set()
                thread.join(3)
        self.assertTrue(decision_done.is_set())
        self.assertTrue(any(e["type"] == "request" for e in self.events.drain()), h.lines)
        self.assertIn("attention_passed reason=owner_vocative_fallback", h.lines)

    def test_available_head_passes_without_waiting_for_this_turns_score(self):
        h, current = self.restart_with_voiceprint([1, 0, 0], gate=threading.Event(), with_head=True)
        with patch.object(
            h.shadow, "matches_owner_turn", wraps=h.shadow.matches_owner_turn
        ) as check:
            self.events.decision(decided(current, "attend"), current.end_ms)
        check.assert_not_called()
        self.assertEqual(h.shadow.scored, 2)
        self.assertTrue(any(e["type"] == "request" for e in self.events.drain()), h.lines)
        self.assertIn("attention_passed reason=owner_vocative", h.lines)

    def test_uncertain_restart_keeps_one_vocative_verdict_after_timeout(self):
        gate = threading.Event()
        h, current = self.restart_with_voiceprint([1, 0, 0], gate=gate)

        def report(line):
            h.lines.append(line)
            if line == "attention_blocked reason=head_unknown":
                gate.set()
                wait_for(lambda: h.shadow.scored == 4)

        self.events._report = report
        with patch("rightyo.live_speaker_id.ENTRY_CHECK_TIMEOUT_S", 0):
            self.events.decision(decided(current, "uncertain"), current.end_ms)
        self.assertEqual(h.shadow.scored, 4)
        self.assertFalse(any(e["type"] == "request" for e in self.events.drain()), h.lines)
        self.assertEqual(
            [
                line
                for line in h.lines
                if line.startswith(("attention_blocked", "attention_passed"))
            ],
            [
                "attention_blocked reason=head_unknown",
                "attention_blocked reason=others_present role_at=accept",
            ],
        )

    def test_restart_vocative_refuses_an_owner_guest_score_tie(self):
        h, current = self.restart_with_voiceprint([2**-0.5, 2**-0.5, 0])
        wait_for(lambda: h.shadow.scored == 3)
        self.assertEqual(h.shadow.binding(OWNER), ("bound", "owner"))
        self.events.decision(decided(current, "attend"), current.end_ms)
        self.assertFalse(any(e["type"] == "request" for e in self.events.drain()), h.lines)
        self.assertIn("attention_blocked reason=head_unknown", h.lines)

    def test_restart_vocative_requires_this_turns_owner_voice(self):
        for owner, guest, allowed in (
            (0.30, 0.95, False),
            (0.61, 0.78, False),
            (0.75, 0.66, False),
            (0.95, 0.30, True),
        ):
            with self.subTest(owner=owner, guest=guest):
                vector = [owner, guest, (1 - owner**2 - guest**2) ** 0.5]
                h, current = self.restart_with_voiceprint(vector)
                wait_for(lambda: h.shadow.scored == 3)
                self.assertEqual(h.shadow.binding(OWNER), ("bound", "owner"))
                self.assertEqual(h.fields(h.notes()[-1])["turn_score"], f"{owner:.3f}")
                self.assertTrue(self.events._others_present_restrict(current))
                self.events.decision(decided(current, "attend"), current.end_ms)
                self.assertEqual(any(e["type"] == "request" for e in self.events.drain()), allowed)
                self.assertIn(
                    "attention_passed reason=owner_vocative_fallback"
                    if allowed
                    else "attention_blocked reason=head_unknown",
                    h.lines,
                )

    def test_spoken_answer_floor_with_a_mixed_opening_and_answer(self):
        for guest_policy, floor in ((True, 0.40), (False, 0.40), (False, None)):
            with self.subTest(guest_policy=guest_policy, floor=floor):
                self.start(
                    replace(
                        MODE,
                        require_guest_address=guest_policy,
                        answer_follow_up_min_probability=floor,
                        answer_follow_up_window_ms=5000,
                    )
                )
                answer = ((" Repeat your last", 40, 480), (" answer.", 700, 920))
                if floor is None:
                    # Preserve the original keys-off baseline assertions below.
                    self.events._publish_standing_diagnostics = False
                opening, follow = self.replay((BODY_TAIL, OWNER_BODY), (answer, ((3000, 3500, 1),)))
                self.assertTrue(opening[1] and follow[1])
                self.publish(opening)
                for state, at in (
                    ("accepted", 1100),
                    ("reply_started", 1400),
                    ("reply_ended", 1900),
                ):
                    self.assertTrue(
                        self.events.request_outcome(outcome(opening[0].utterance_id, state), at)
                    )
                evidence = self.publish(
                    follow, label="uncertain", score=0.44, dispatch=floor is not None
                )
                if floor is not None:
                    self.assertTrue(evidence["follow_up"])
                    self.assert_standing(evidence, 3, 1, [OWNER], "strict_owner")
                else:
                    self.assertEqual(evidence["label"], "uncertain")
                    self.assertNotIn("standing_reason", evidence)

    def test_keys_off_preserve_main_direct_attend_evidence(self):
        for channel, role in ((1, "owner"), (2, "participant")):
            with self.subTest(role=role):
                self.start(replace(MODE, require_guest_address=False))
                (turn,) = self.replay((BODY_TAIL, ((0, 420, channel),)))
                self.assertTrue(turn[1])
                speaker = OWNER if channel == 1 else OTHER
                self.assertEqual(
                    self.publish(turn),
                    {
                        "label": "attend",
                        "recipient_kind": "system",
                        "confidence": 0.98,
                        "model": "mock-v1",
                        "provider": "mock",
                        "role": role,
                        "strict_word_count": 2,
                        "inferred_word_count": 1,
                        "strict_speakers": [speaker],
                        "standing_reason": "strict_owner" if channel == 1 else "strict_other",
                        "speaker_label": speaker,
                        "speaker_bound_to_owner": channel == 1,
                        "speaker_binding_state": "bound",
                        "speaker_binding_source": "voiceprint",
                        "speaker_provenance": "diarization-timeline",
                    },
                )

    def test_keys_off_publish_standing_and_speaker_evidence(self):
        self.start(replace(MODE, require_guest_address=False))
        owner, unlabelled = self.replay((BODY_TAIL, OWNER_BODY), (BODY_TAIL, ()))
        evidence = self.publish(owner)
        self.assert_standing(evidence, 2, 1, [OWNER], "strict_owner")
        self.assertEqual(evidence["speaker_label"], OWNER)
        self.assertIs(evidence["speaker_bound_to_owner"], True)
        self.assertEqual(evidence["speaker_binding_state"], "bound")
        self.assertEqual(evidence["speaker_binding_source"], "voiceprint")
        self.assertEqual(evidence["speaker_provenance"], "diarization-timeline")
        self.assertNotIn("voiceprint_owner_score", evidence)
        self.assertNotIn("diagnostic_error", evidence)

        evidence = self.publish(unlabelled)
        self.assert_standing(evidence, 0, 0, [], "no_strict_words")
        self.assertIsNone(evidence["speaker_label"])
        self.assertIs(evidence["speaker_bound_to_owner"], False)
        self.assertIsNone(evidence["speaker_binding_source"])
        self.assertIsNone(evidence["speaker_binding_state"])
        self.assertEqual(evidence["speaker_provenance"], unlabelled[0].speaker_provenance)
        self.assertIsNone(evidence["voiceprint_owner_score"])
        self.assertIsNone(evidence["voiceprint_speech_ms"])
        self.assertEqual(evidence["voiceprint_unavailable"], "no_turn_embedding")

    def test_pending_turn_uses_its_accepted_binding(self):
        self.start(replace(MODE, require_guest_address=False))
        first, later = self.replay((BODY_TAIL, ((0, 1000, 2),)), (BODY_TAIL, ((3000, 4000, 2),)))
        first, later = first[0], later[0]
        source = self.events._priority.source
        source.labels[OTHER] = ("tentative", "owner")
        self.events.transcript(first, first.end_ms)
        source.labels[OTHER] = ("bound", "owner")
        self.events.transcript(later, later.end_ms)
        self.events.decision(decided(first, "attend"), later.end_ms)
        evidence = next(e["decision"] for e in self.events.drain() if e["type"] == "attention")
        self.assertEqual(evidence["speaker_binding_state"], "tentative")
        self.assertEqual(evidence["speaker_binding_source"], "voiceprint")
        self.assertIs(evidence["speaker_bound_to_owner"], False)

    def test_configured_owner_label_has_no_enrolled_binding(self):
        self.start(roles=EnrolledRoles(SpeakerPriority(owners=(OWNER,))))
        (turn,) = self.replay((BODY_TAIL, OWNER_BODY))
        evidence = self.publish(turn, dispatch=False)
        self.assertEqual(evidence["role"], "owner")
        self.assertEqual(evidence["standing_reason"], "strict_other")
        self.assertEqual(evidence["speaker_binding_source"], "configured_label")
        self.assertIsNone(evidence["speaker_binding_state"])
        self.assertIs(evidence["speaker_bound_to_owner"], False)

    def test_diagnostic_failure_preserves_request(self):
        self.start(replace(MODE, require_guest_address=False))
        (turn,) = self.replay((BODY_TAIL, OWNER_BODY))
        with patch.object(
            self.events._priority, "resolved_binding_evidence", side_effect=ValueError
        ):
            evidence = self.publish(turn)
        self.assertIs(evidence["diagnostic_error"], True)
        self.assertEqual(evidence["label"], "attend")
        self.assert_standing(evidence, 2, 1, [OWNER], "strict_owner")

    def test_diagnostics_preserve_full_decision_stream(self):
        full = ((0, 1000, 1),)
        turns = self.replay(
            (BODY_TAIL, full),
            (((" Repeat your last", 40, 480), (" answer.", 700, 920)), ((3000, 3500, 1),)),
            (BODY_TAIL, ((6000, 7000, 2),)),
            (BODY_TAIL, ()),
            (BODY_TAIL, ()),
            (BODY_TAIL, ((15000, 16000, 1),)),
        )
        opening, follow, other, unlabelled, private, after = turns
        self.assertTrue(follow[1])
        self.assertIsNone(unlabelled[0].speaker_id)
        self.assertIsNone(private[0].speaker_id)

        def scene(keys_on, diagnostics):
            self.start(
                replace(
                    MODE,
                    require_guest_address=keys_on,
                    answer_follow_up_min_probability=0.4 if keys_on else None,
                    answer_follow_up_window_ms=5000,
                ),
                duck=True,
            )
            self.events._publish_standing_diagnostics = diagnostics
            stream = self.submit(opening)
            for state, at in (("accepted", 1100), ("reply_started", 1400), ("reply_ended", 1900)):
                self.assertTrue(
                    self.events.request_outcome(outcome(opening[0].utterance_id, state), at)
                )
            stream.extend(self.submit(follow, label="uncertain", score=0.44))
            stream.extend(self.submit(other))
            stream.extend(self.submit(unlabelled))
            self.events.duck(True, now_ms=private[0].start_ms, ack=True)
            privacy = self.events.drain()
            self.assertEqual([e["type"] for e in privacy], ["privacy"])
            stream.extend(privacy)
            self.assertEqual(self.submit(private), [])
            self.events.duck(False, now_ms=private[0].end_ms)
            stream.extend(self.submit(after))
            self.events.end("stopped", after[0].end_ms)
            stream.extend(self.events.drain())
            evidence = [e["decision"] for e in stream if e["type"] == "attention"]
            self.assertEqual(len(evidence), 5)
            self.assertEqual(evidence[1].get("follow_up", False), keys_on)
            self.assertEqual(evidence[2].get("guest_unaddressed", False), keys_on)
            for e in stream:
                if "decision" in e:
                    decision = e["decision"]
                    self.assertEqual("standing_reason" in decision, diagnostics)
                    if not diagnostics:
                        self.assertTrue(DIAGNOSTIC_KEYS.isdisjoint(decision))
                    e["decision"] = {k: v for k, v in decision.items() if k not in DIAGNOSTIC_KEYS}
            return stream

        for keys_on in (False, True):
            with self.subTest(keys_on=keys_on):
                self.assertEqual(scene(keys_on, True), scene(keys_on, False))

    def test_unlabelled_scoring_preserves_decisions_with_policy_keys_off_and_on(self):
        opening, follow, other, one, private, two, three = self.replay(
            (BODY_TAIL, ((0, 1000, 1),)),
            (((" Repeat your last", 40, 480), (" answer.", 700, 920)), ((3000, 3500, 1),)),
            (BODY_TAIL, ((6000, 7000, 2),)),
            *((BODY_TAIL, ()) for _ in range(4)),
        )
        self.assertTrue(follow[1])
        for unlabelled in (one, private, two, three):
            self.assertIsNone(unlabelled[0].speaker_id)

        def scene(keys_on, scoring):
            model = DiagnosticEmbedder()
            shadow = Harness(
                model, config=settings(roles=True, bind_min_seconds=0.5, min_turn_seconds=0.5)
            ).shadow
            self.addCleanup(shadow.close)
            shadow.start()
            shadow.audio(tone(1) * 21)
            model.vectors = [[1, 0, 0], [0, 1, 0]]
            for labelled in (opening[0], other[0]):
                shadow.turn(labelled, spans=[(labelled.start_ms, labelled.end_ms)], wait=True)
            roles = EnrolledRoles(SpeakerPriority(owners=("owner",)))
            roles.source = shadow
            self.start(
                replace(
                    MODE,
                    require_guest_address=keys_on,
                    answer_follow_up_min_probability=0.4 if keys_on else None,
                    answer_follow_up_window_ms=5000,
                ),
                roles=roles,
                duck=True,
            )
            self.events._score_unlabelled = scoring
            self.events.unlabelled_scorer = shadow.try_unlabelled_score
            stream = self.submit(opening)
            for state, at in (("accepted", 1100), ("reply_started", 1400), ("reply_ended", 1900)):
                self.assertTrue(
                    self.events.request_outcome(outcome(opening[0].utterance_id, state), at)
                )
            stream.extend(self.submit(follow, label="uncertain", score=0.44))
            stream.extend(self.submit(other))

            def emit_unlabelled(replayed):
                events = self.submit(
                    replayed, after_transcript=lambda: wait_for(lambda: shadow._diagnostic is None)
                )
                evidence = next(e["decision"] for e in events if e["type"] == "attention")
                self.assertEqual(isinstance(evidence["voiceprint_owner_score"], float), scoring)
                stream.extend(events)

            emit_unlabelled(one)
            self.events.duck(True, now_ms=private[0].start_ms, ack=True)
            stream.extend(self.events.drain())
            self.assertEqual(self.submit(private), [])
            self.events.duck(False, now_ms=private[0].end_ms)
            emit_unlabelled(two)
            emit_unlabelled(three)
            self.events.end("stopped", three[0].end_ms)
            stream.extend(self.events.drain())
            evidence = [e["decision"] for e in stream if e["type"] == "attention"]
            self.assertEqual(len(evidence), 6)
            self.assertEqual(evidence[0]["standing_reason"], "strict_owner")
            self.assertEqual(evidence[1].get("follow_up", False), keys_on)
            self.assertEqual(evidence[2].get("guest_unaddressed", False), keys_on)
            self.assertEqual(len(model.windows), 3 if scoring else 0)
            for e in stream:
                if "decision" in e:
                    e["decision"] = {
                        k: v
                        for k, v in e["decision"].items()
                        if k
                        not in {
                            "voiceprint_owner_score",
                            "voiceprint_speech_ms",
                            "voiceprint_unavailable",
                        }
                    }
            return stream

        for keys_on in (False, True):
            with self.subTest(keys_on=keys_on):
                self.assertEqual(scene(keys_on, True), scene(keys_on, False))
