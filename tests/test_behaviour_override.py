"""Spawn-time behaviour overrides using authored turns and inert assets only."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_conversation import SESSION, decided, turn
from test_host_contract import HOST_CLOSED_KEYS, maximal_config

from rightyo.cli import main
from rightyo.prototype import PrototypeConfig
from rightyo.tool import listen
from rightyo.tool_events import encode_json
from scripts.emit_started_event import started_event


class BehaviourOverrideTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        asset = self.root / "inert-asset"
        asset.touch()
        maximum = maximal_config(asset)
        self.base = {key: value for key, value in maximum.items() if value == str(asset)}
        self.base.update(
            addressing={"names": ["Jarvis"], "variants": {"Jarvis": ["Jervis"]}},
            conversation={"follow_up_min_probability": 0.6, "require_cue": True},
            acknowledgement={
                "min_confidence": 0.7,
                "follow_up_min_confidence": 0.7,
                "dedup_window_ms": 0,
            },
        )
        self.config = self.root / "base.json"
        self.override = self.root / "authored-private-path.json"

    def run_listener(self, override, *, direct=False, coaching=False):
        """Run the CLI and real publisher through an inert controller with authored input."""
        self.config.write_text(json.dumps(self.base), encoding="utf-8")
        argv = [
            "listen",
            "--mode",
            "stdin",
            "--provenance",
            "synthetic",
            "--session-id",
            SESSION,
            "--config",
            str(self.config),
        ]
        if override:
            argv += ["--behaviour-override", str(self.override)]
        if coaching:
            argv += ["--coaching", "--control-fd", "3"]
        stdout, stderr = io.StringIO(), io.StringIO()

        def controller(config, *, event_publisher, **_kwargs):
            def start(options):
                event_publisher.start(
                    options["session_id"],
                    now_ms=0,
                    addressing=config.addressing,
                    conversation=config.conversation,
                    acknowledgement=config.acknowledgement,
                )
                first = turn("t1", 0, 900, "Jarvis, add milk")
                second = turn("t2", 1500, 2300, "and eggs")
                event_publisher.transcript(first, first.end_ms)
                event_publisher.decision(decided(first, "attend"), first.end_ms + 100)
                event_publisher.transcript(second, second.end_ms)
                event_publisher.decision(
                    decided(
                        second,
                        "attend" if direct else "uncertain",
                        attend=0.75,
                        confidence=0.75,
                    ),
                    second.end_ms + 100,
                )

            return SimpleNamespace(
                start=start,
                snapshot=lambda: {"phase": "complete"},
                drain_events=event_publisher.drain,
                stop=lambda: None,
                close=lambda: None,
            )

        def listen_with_fixture(args):
            return listen(args, controller_factory=controller, audio_input=io.BytesIO())

        with (
            patch("rightyo.tool.listen", side_effect=listen_with_fixture),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            try:
                status = main(argv)
            except SystemExit as error:
                status = error.code
        return (
            status,
            [json.loads(line) for line in stdout.getvalue().splitlines()],
            stderr.getvalue(),
        )

    def request(self, changes=None, **options):
        if changes is not None:
            self.override.write_text(json.dumps(changes), encoding="utf-8")
        status, events, stderr = self.run_listener(changes is not None, **options)
        self.assertEqual(status, 0, stderr)
        if changes is None:
            self.assertNotIn("behaviour_override", stderr)
        second = [e for e in events if e["type"] == "request" and e["turn"]["utterance_id"] == "t2"]
        self.assertLessEqual(len(second), 1)
        return (second[0] if second else None), stderr

    def test_follow_up_probability_changes_promotion(self):
        self.assertIsNotNone(self.request()[0])
        self.assertIsNone(self.request({"conversation": {"follow_up_min_probability": 0.8}})[0])
        promoted, _ = self.request({"conversation": {"follow_up_min_probability": 0.75}})
        self.assertIs(promoted["decision"]["follow_up"], True)

    def test_direct_acknowledgement_floor_changes_acknowledgement_only(self):
        baseline, _ = self.request(direct=True)
        self.assertIs(baseline["acknowledge"], True)
        effective, _ = self.request({"acknowledgement": {"min_confidence": 0.8}}, direct=True)
        self.assertIs(effective["acknowledge"], False)
        self.assertEqual(effective["decision"], baseline["decision"])

    def test_follow_up_acknowledgement_floor_changes_acknowledgement_only(self):
        baseline, _ = self.request()
        self.assertIs(baseline["acknowledge"], True)
        effective, _ = self.request({"acknowledgement": {"follow_up_min_confidence": 0.8}})
        self.assertIs(effective["acknowledge"], False)
        self.assertEqual(effective["decision"], baseline["decision"])

    def test_started_reports_follow_up_acknowledgement_floor_set_only_by_override(self):
        del self.base["acknowledgement"]["follow_up_min_confidence"]
        status, baseline, _ = self.run_listener(False)
        self.assertEqual(status, 0)
        self.assertNotIn("follow_up_min_confidence", baseline[0]["acknowledgement"])
        self.override.write_text('{"acknowledgement":{"follow_up_min_confidence":0.8}}')
        status, effective, stderr = self.run_listener(True)
        self.assertEqual(status, 0, stderr)
        floor = effective[0]["acknowledgement"].get("follow_up_min_confidence")
        self.assertEqual(floor, 0.8)
        baseline[0]["acknowledgement"]["follow_up_min_confidence"] = floor
        self.assertEqual(encode_json(effective[0]), encode_json(baseline[0]))
        self.assertIn(f"acknowledgement.follow_up_min_confidence={floor}\n", stderr)
        self.assertIn(
            f"ack outcome=skip reason=low_confidence attend_confidence=0.75 "
            f"min={floor:.2f} follow_up=true",
            stderr,
        )
        self.assertIs([e for e in effective if e["type"] == "request"][-1]["acknowledge"], False)

    def assert_refused(self, rule):
        status, events, stderr = self.run_listener(True)
        self.assertEqual(status, 2)
        self.assertEqual(events, [])
        self.assertEqual(stderr.count("\n"), 1)
        self.assertTrue(stderr.startswith(f"rightyo: Behaviour override {rule}"), stderr)
        self.assertNotIn(self.override.name, stderr)
        self.assertNotIn("private-content", stderr)

    def test_out_of_scope_and_unknown_keys_are_refused(self):
        prohibited = (
            "privacy",
            "duck",
            "gating",
            "energy_threshold",
            "vad",
            "silero_vad",
            "capture",
            "diarization",
            "diarizer",
            "speaker_id",
            "speakers",
            "roles",
            "authority",
            "presence",
            "turns",
            "end_of_turn",
            "models",
            "paths",
            "decision",
            "self_voice",
            "transcriber",
            "meeting",
            "media",
            "audio_retention",
            "session_budget_seconds",
            "request_former",
            "dismissal",
            "addressing",
            "other_agents",
            "whisper_executable",
            "whisper_model",
            "diarization_library",
            "diarization_model",
            "microphone_helper",
            "demo_audio",
            "private-content",
        )
        for key in prohibited:
            with self.subTest(key=key):
                self.override.write_text(json.dumps({key: {}}))
                self.assert_refused("requires an object with allowed sections only")
        for section, keys in {
            "acknowledgement": ("enabled", "dedup_window_ms", "trigger_mode", "private-content"),
            "conversation": (
                "enabled",
                "window_ms",
                "closing_phrases",
                "appendix_ms",
                "require_cue",
                "cue_min_attend",
                "continuation_cue",
                "cue_when_others_ms",
                "presence_min_ms",
                "presence_min_words",
                "answer_follow_up_min_probability",
                "answer_follow_up_window_ms",
                "require_guest_address",
                "private-content",
            ),
        }.items():
            for key in keys:
                with self.subTest(section=section, key=key):
                    self.override.write_text(json.dumps({section: {key: True}}))
                    self.assert_refused(f"{section} requires allowed keys only")

    def test_types_ranges_and_nonfinite_values_are_refused(self):
        for section, key, bad_values in (
            ("conversation", "follow_up_min_probability", (0, -0.1, 1.1, None, True, "0.7")),
            ("acknowledgement", "min_confidence", (-0.1, 1.1, None, True, "0.7")),
            ("acknowledgement", "follow_up_min_confidence", (-0.1, 1.1, None, True, "0.7")),
        ):
            for value in bad_values:
                with self.subTest(key=key, value=value):
                    self.override.write_text(json.dumps({section: {key: value}}))
                    self.assert_refused(section)
        for numeric in ("NaN", "Infinity", "-Infinity", "1e999", "9" * 500):
            with self.subTest(number=numeric[:10]):
                self.override.write_text('{"acknowledgement":{"min_confidence":' + numeric + "}}")
                self.assert_refused(
                    "requires valid UTF-8 JSON"
                    if numeric.endswith(("y", "N"))
                    else "acknowledgement"
                )

    def test_invalid_json_and_duplicate_keys_are_refused(self):
        for data, rule in (
            (b"private-content", "requires valid UTF-8 JSON"),
            (b"\xff", "requires valid UTF-8 JSON"),
            (b"[]", "requires an object"),
            (b'{"conversation": null}', "conversation requires allowed keys only"),
            (b'{"conversation": {}, "conversation": {}}', "has duplicate keys"),
            (
                b'{"acknowledgement": {"min_confidence": 0.5, "min_confidence": 0.6}}',
                "has duplicate keys",
            ),
        ):
            with self.subTest(data=data):
                self.override.write_bytes(data)
                self.assert_refused(rule)

    def test_unsafe_unreadable_and_oversized_file_refusal(self):
        self.assert_refused("requires a readable, user-owned regular file")
        self.override.write_bytes(b"{}" + b" " * 4095)
        self.assert_refused("exceeds 4096 bytes")
        self.override.write_bytes(b"{}" + b" " * 4094)
        self.assertEqual(self.run_listener(True)[0], 0)
        for mode in (0o620, 0o602):
            with self.subTest(mode=mode):
                self.override.chmod(mode)
                self.assert_refused("requires a readable, user-owned regular file")
        self.override.unlink()
        target = self.root / "target.json"
        target.write_bytes(b"{}")
        self.override.symlink_to(target)
        self.assert_refused("requires a readable, user-owned regular file")
        self.override.unlink()
        os.mkfifo(self.override)
        self.assert_refused("requires a readable, user-owned regular file")

    def test_override_refuses_change_across_read(self):
        self.override.write_text('{"conversation":{"follow_up_min_probability":0.6}}')
        self.override.chmod(0o666)
        real_fstat = os.fstat
        with self.override.open("r+b") as writer:
            self.override.chmod(0o600)

            def change_after_stat(fd):
                info = real_fstat(fd)
                if (info.st_dev, info.st_ino) == (before.st_dev, before.st_ino) and not changed:
                    writer.write(b'{"conversation":{"follow_up_min_probability":0.8}} ')
                    writer.flush()
                    os.utime(self.override, ns=(info.st_atime_ns, info.st_mtime_ns - 10**9))
                    changed.append(True)
                return info

            changed = []
            before = self.override.stat()
            with patch("rightyo.prototype.os.fstat", side_effect=change_after_stat):
                self.assert_refused("changed while reading")
            self.assertTrue(changed)

    def test_override_refuses_hard_link(self):
        self.override.write_text("{}")
        os.link(self.override, self.root / "other-link.json")
        self.assert_refused("requires a readable, user-owned regular file, singly linked")

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS ACL tooling")
    def test_override_refuses_macos_write_acl_on_mode_0600_file(self):
        self.override.write_text('{"conversation":{"follow_up_min_probability":0.8}}')
        self.override.chmod(0o600)
        try:
            result = subprocess.run(
                ["/bin/chmod", "+a", "everyone allow read", str(self.override)],
                check=False,
                capture_output=True,
            )
        except FileNotFoundError:
            self.skipTest("macOS chmod unavailable")
        if b"not supported" in result.stderr.lower():
            self.skipTest("temporary filesystem does not support macOS ACLs")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.run_listener(True)[0], 0)
        for ace in ("everyone deny write", "everyone allow write"):
            subprocess.run(
                ["/bin/chmod", "-N", str(self.override)], check=True, capture_output=True
            )
            subprocess.run(
                ["/bin/chmod", "+a", ace, str(self.override)], check=True, capture_output=True
            )
            self.assertEqual(self.override.stat().st_mode & 0o777, 0o600)
            if ace.startswith("everyone deny"):
                self.assertEqual(self.run_listener(True)[0], 0)
            else:
                self.assert_refused("refuses file ACLs that grant write access")

    def test_coaching_refuses_behaviour_override_before_reporting_effective_values(self):
        self.override.write_text('{"conversation":{"follow_up_min_probability":0.8}}')
        with patch("rightyo.coaching_listen.run", return_value=0) as coaching_run:
            status, events, stderr = self.run_listener(True, coaching=True)
        self.assertEqual(stderr, "rightyo: --behaviour-override is refused with --coaching\n")
        self.assertEqual(status, 2)
        self.assertEqual(events, [])
        coaching_run.assert_not_called()

    def test_override_cannot_enable_a_missing_base_section(self):
        for section, key in (
            ("conversation", "follow_up_min_probability"),
            ("acknowledgement", "min_confidence"),
        ):
            saved = self.base.pop(section)
            self.override.write_text(json.dumps({section: {key: 0.8}}))
            self.assert_refused(f"requires configured {section}")
            self.base[section] = saved

    def test_report_only_effective_settings_with_fallback_and_inactive_section(self):
        del self.base["conversation"]
        del self.base["acknowledgement"]["follow_up_min_confidence"]
        _, stderr = self.request({"acknowledgement": {"min_confidence": 0.123456789}})
        expected = (
            "rightyo: behaviour_override conversation.follow_up_min_probability=inactive "
            "acknowledgement.min_confidence=0.123456789 "
            "acknowledgement.follow_up_min_confidence=0.123456789"
        )
        self.assertEqual(
            [line for line in stderr.splitlines() if "behaviour_override" in line], [expected]
        )

    def test_started_wire_only_changes_existing_advertised_values(self):
        self.config.write_text(json.dumps(maximal_config(self.root / "inert-asset")))
        baseline = started_event(PrototypeConfig.load(self.config))
        self.override.write_text(
            json.dumps(
                {
                    "conversation": {"follow_up_min_probability": 0.82},
                    "acknowledgement": {"min_confidence": 0.88, "follow_up_min_confidence": 0.95},
                }
            )
        )
        effective = PrototypeConfig.load(self.config, behaviour_override=self.override)
        wire = encode_json(started_event(effective))

        # Mirrors RightyoInputEvent at Hailing Station 3aff753ba16567444630f856915e706fbff40dda:
        # conversation and acknowledgement decode as optional raw JSONValue, with no schema
        # on their contents. Conversation is only accepted on a session.started event.
        decoded = json.loads(wire)
        self.assertEqual((decoded["type"], decoded["phase"]), ("session", "started"))
        raw_conversation, raw_ack = decoded.get("conversation"), decoded.get("acknowledgement")
        self.assertIsNotNone(raw_conversation)
        self.assertIsNotNone(raw_ack)
        for name, keys in HOST_CLOSED_KEYS.items():
            self.assertEqual(set(decoded[name]), keys)
        baseline["conversation"]["follow_up_min_probability"] = 0.82
        baseline["acknowledgement"].update(min_confidence=0.88, follow_up_min_confidence=0.95)
        self.assertEqual(wire, encode_json(baseline))
