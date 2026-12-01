"""Explicit replay experiments; default output contains no transcript text or source IDs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from rightyo.addressedness import SCENES
from rightyo.contracts import (
    PROVENANCE,
    Addressing,
    ContractError,
    Dismissal,
    RequestForming,
    SpeakerPriority,
    Turn,
)
from rightyo.credentials import CredentialError
from rightyo.pipeline import ReplayRunner
from rightyo.providers import JevProvider, MockProvider, ProviderError, replay_request_budget

MAX_INPUT_BYTES = 1048576
MAX_INPUT_TURNS = 1000


def load_turns(path: Path) -> list[Turn]:
    try:
        with path.open("rb") as stream:
            content = stream.read(MAX_INPUT_BYTES + 1)
    except OSError:
        raise ContractError("input file could not be read") from None
    if len(content) > MAX_INPUT_BYTES:
        raise ContractError("input file exceeds size limit")
    try:
        if path.suffix.lower() == ".jsonl":
            raw = [json.loads(line) for line in content.splitlines() if line.strip()]
        else:
            document = json.loads(content)
            if not isinstance(document, dict) or document.get("schema_version") != 1:
                raise ContractError("input requires schema_version 1 and a turns array")
            raw = document.get("turns")
    except (ValueError, UnicodeError):
        raise ContractError("input is not valid replay JSON") from None
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_INPUT_TURNS:
        raise ContractError("input requires between 1 and 1000 turns")
    turns = [Turn.from_dict(item) for item in raw]
    if len({turn.session_id for turn in turns}) != 1:
        raise ContractError("evaluate one explicit session at a time")
    # Utterance-scoped labels are unique only by construction in the live processor; a
    # file could repeat a prefix across utterances, so this provenance never loads.
    if any(turn.speaker_provenance == "diarization-utterance" for turn in turns):
        raise ContractError(
            "utterance-local speaker provenance is produced only by the live processor"
        )
    return turns


def save_turns(path: Path, turns: list[Turn]) -> None:
    if not 1 <= len(turns) <= MAX_INPUT_TURNS:
        raise ContractError("output requires between 1 and 1000 turns")
    # Private transcript exports must stay outside the development checkout.
    resolved = path.resolve()
    if any((parent / ".git").exists() for parent in resolved.parents):
        raise ContractError("transcript exports must be stored outside the repository")
    payload = (
        json.dumps(
            {"schema_version": 1, "turns": [turn.to_dict() for turn in turns]},
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
    if len(payload.encode("utf-8")) > MAX_INPUT_BYTES:
        raise ContractError("output file exceeds replay input size limit")
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
    except OSError:
        raise ContractError("output could not be created; choose a new external file") from None


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    turns = load_turns(args.input)
    # Validate the entire session before sending any of it to a hosted provider.
    # Count committed turns rather than raw revisions/partials/duplicates.
    preflight = ReplayRunner(
        MockProvider(), no_speakers=args.no_speakers, playback_active=args.playback
    )
    required_requests = sum(preflight.process(turn) is not None for turn in turns)
    if args.provider == "jev" and required_requests > args.max_requests:
        raise ProviderError("session exceeds Jev request budget; no requests were sent")
    provider = (
        MockProvider()
        if args.provider == "mock"
        else JevProvider(
            allow_hosted=args.allow_hosted,
            max_requests=replay_request_budget(args.max_requests),
            timeout_seconds=args.timeout,
            min_confidence=args.min_confidence,
        )
    )
    runner = ReplayRunner(provider, no_speakers=args.no_speakers, playback_active=args.playback)
    events = []
    for turn in turns:
        event = runner.process(turn)
        if event is not None:
            events.append(event)
    speaker_provenance = sorted({turn.speaker_provenance for turn in turns})
    return {
        "schema_version": 1,
        "mode": "transcript-file-replay",
        "hosted_text_processing": args.provider == "jev",
        "speaker_ablation": args.no_speakers,
        "speaker_capability": (
            "supplied-speaker-labels"
            if any(turn.speaker_id is not None for turn in turns)
            else "unknown-speakers"
        ),
        "speaker_provenance": speaker_provenance,
        "results": [event.public_dict(include_text=args.include_text) for event in events],
        "metrics": {
            "input_events": len(turns),
            "committed_decisions": len(events),
            "partial_events": runner.partial_turns,
            "skipped_events": runner.skipped,
            "label_counts": dict(Counter(event.decision.label for event in events)),
            "provider_ms_total": round(sum(event.provider_ms for event in events), 3),
            "pipeline_ms_total": round(sum(event.total_ms for event in events), 3),
            "asr_ms": None,
            "speaker_finalization_ms": None,
            "utterance_completion_ms": None,
        },
        "limitations": [
            "Transcript replay does not measure acoustic streaming or live response latency.",
            "Mock rules do not establish model accuracy."
            if args.provider == "mock"
            else "Jev confidence is distribution-derived; it does not authenticate speakers.",
        ],
    }


def addressing_from_args(args: argparse.Namespace) -> Addressing | None:
    """Validated runtime forms of address from repeatable --name flags, or none."""
    names = getattr(args, "names", None)
    return None if not names else Addressing.from_names(names)


def priority_from_args(args: argparse.Namespace) -> SpeakerPriority | None:
    """Validated speaker roles from --owner/--trusted/--owner-only/--role-source, or none."""
    owners = getattr(args, "owners", None) or []
    trusted = getattr(args, "trusted", None) or []
    owner_only = bool(getattr(args, "owner_only", False))
    source = getattr(args, "role_source", None)
    if not owners and not trusted and not owner_only and source is None:
        return None
    return SpeakerPriority.from_dict(
        {
            "owner": owners,
            "trusted": trusted,
            "owner_only": owner_only,
            **({} if source is None else {"source": source}),
        }
    )


def forming_from_args(args: argparse.Namespace) -> RequestForming | None:
    """Validated request forming from --request-former, or none (off by default)."""
    kind = getattr(args, "request_former", None)
    return None if kind is None else RequestForming.from_dict({"kind": kind})


def _add_request_former_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--request-former",
        choices=("template",),
        metavar="KIND",
        help="also emit a formed_request string on each request (template; off by default)",
    )


def dismissal_from_args(args: argparse.Namespace) -> Dismissal | None:
    """Natural dismissal with the defaults from --dismissal, or none (off by default)."""
    return Dismissal() if getattr(args, "dismissal", False) else None


def _add_dismissal_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dismissal",
        action="store_true",
        help="judge natural dismissals and emit dismiss events (#98; off by default)",
    )


def _add_speaker_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--owner",
        dest="owners",
        action="append",
        metavar="SPEAKER",
        help="a speaker label whose turns take precedence (repeatable; none by default)",
    )
    parser.add_argument(
        "--trusted",
        dest="trusted",
        action="append",
        metavar="SPEAKER",
        help="a speaker label with trusted standing (repeatable)",
    )
    parser.add_argument(
        "--owner-only", action="store_true", help="deliver requests from owners only"
    )
    parser.add_argument(
        "--role-source",
        choices=("configured", "model"),
        help="assign unconfigured speakers by configuration (default) or the Jev provider",
    )


def _session_budget(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError("session budget must be a positive number of seconds")
    return value


def _add_session_budget_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--session-budget",
        type=_session_budget,
        metavar="SECONDS",
        help="end the session after this many seconds (default: no session ceiling)",
    )


def _add_name_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--name",
        dest="names",
        action="append",
        metavar="NAME",
        help="a form of address the system answers to (repeatable; none configured by default)",
    )


def _record_seconds(low: int, high: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            value = 0
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"record between {low} and {high} seconds")
        return value

    return parse


def _add_enroll_parser(commands) -> None:
    enroll = commands.add_parser(
        "enroll",
        help="manage local speaker voiceprints (stored only on this machine; #137)",
    )
    actions = enroll.add_subparsers(dest="enroll_command", required=True)

    def common(parser, *, config_required):
        parser.add_argument(
            "--config",
            type=Path,
            required=config_required,
            help="local configuration with a speaker_id section",
        )
        parser.add_argument(
            "--store",
            type=Path,
            help="enrollment directory (default: the speaker_id store, else "
            "~/Library/Application Support/RightyO/enrollment)",
        )

    def source(parser, low, high):
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument(
            "--from",
            dest="audio",
            type=Path,
            metavar="WAV",
            help="16 kHz mono 16-bit PCM WAV, read into memory only",
        )
        group.add_argument(
            "--record",
            type=_record_seconds(low, high),
            metavar="SECONDS",
            help="record this many seconds from the microphone into memory only",
        )

    add = actions.add_parser(
        "add", help="enroll a speaker from 20 s or more of speech (record 30 s or more)"
    )
    add.add_argument("--id", required=True, help="identifier: lowercase letters, digits, - or _")
    add.add_argument("--name", help="display name (default: the identifier)")
    add.add_argument("--replace", action="store_true", help="replace an existing voiceprint")
    source(add, 30, 120)
    common(add, config_required=True)
    listing = actions.add_parser("list", help="list enrolled speakers")
    common(listing, config_required=False)
    remove = actions.add_parser("delete", help="delete one voiceprint or all of them")
    target = remove.add_mutually_exclusive_group(required=True)
    target.add_argument("--id")
    target.add_argument("--all", action="store_true")
    common(remove, config_required=False)
    check = actions.add_parser("verify", help="score a clip against enrolled voiceprints")
    source(check, 1, 30)
    common(check, config_required=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RightyO explicit transcript-first experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser(
        "evaluate", help="evaluate a bounded JSON/JSONL transcript session"
    )
    replay.add_argument("--input", type=Path, required=True)
    replay.add_argument("--provider", choices=("mock", "jev"), default="mock")
    replay.add_argument(
        "--allow-hosted", action="store_true", help="send transcript/context to Jev"
    )
    replay.add_argument("--max-requests", type=int, default=20)
    replay.add_argument("--timeout", type=float, default=10)
    replay.add_argument("--min-confidence", type=float, default=0.7)
    replay.add_argument(
        "--no-speakers", action="store_true", help="hide labels from decision provider"
    )
    replay.add_argument(
        "--playback", action="store_true", help="explicit assistant playback context"
    )
    replay.add_argument(
        "--include-text", action="store_true", help="include private text and IDs in output"
    )
    local = commands.add_parser(
        "audio-import", help="transcribe a supplied local file with whisper.cpp"
    )
    local.add_argument("--audio", type=Path, required=True)
    local.add_argument("--whisper-executable", type=Path, required=True)
    local.add_argument("--model", type=Path, required=True)
    local.add_argument("--session-id", required=True)
    diarization = local.add_mutually_exclusive_group()
    diarization.add_argument("--diarization-input", type=Path)
    diarization.add_argument(
        "--diarization-executable", type=Path, help="existing local nemo-speech binary"
    )
    local.add_argument(
        "--diarization-model", type=Path, help="existing local Nemotron 3 GGUF; no downloads"
    )
    local.add_argument(
        "--diarization-backend",
        choices=("auto", "cpu", "metal"),
        help="native diarization backend (default: auto with a native executable)",
    )
    local.add_argument(
        "--output", type=Path, required=True, help="new private JSON file outside repo"
    )
    local.add_argument("--timeout", type=float, default=120)
    timeline = commands.add_parser(
        "timeline-import", help="join supplied local transcript/speaker data"
    )
    timeline.add_argument("--input", type=Path, required=True)
    timeline.add_argument(
        "--output", type=Path, required=True, help="new private JSON file outside repo"
    )
    prototype = commands.add_parser("prototype", help="open an idle local Mac speech lab")
    prototype.add_argument("--config", type=Path, required=True, help="local asset configuration")
    prototype.add_argument("--port", type=int, default=8765)
    prototype.add_argument(
        "--allow-hosted",
        action="store_true",
        help="send session audio to the hosted speech backends named in the configuration",
    )
    _add_name_option(prototype)
    _add_session_budget_option(prototype)
    listen = commands.add_parser("listen", help="explicit foreground speech JSONL tool")
    listen.add_argument("--config", type=Path, required=True)
    listen.add_argument(
        "--behaviour-override", type=Path, help="host-owned JSON with spawn-time behaviour settings"
    )
    listen.add_argument(
        "--mode",
        choices=("microphone", "demo", "stdin"),
        required=True,
        help="stdin reads headerless mono 16 kHz s16le PCM until EOF",
    )
    listen.add_argument(
        "--provenance",
        choices=sorted(PROVENANCE),
        help="required with --mode stdin: where the piped audio came from (no default)",
    )
    listen.add_argument("--session-id", help="host-selected session ID (otherwise generated)")
    listen.add_argument(
        "--control-fd",
        type=int,
        help=(
            "with --mode stdin: an inherited file descriptor carrying host JSON lines "
            '{"reply": "started"} / {"reply": "ended"} (#124), {"media": true|false} and'
            ' {"duck": true|false} or {"duck": false, "after_sample": N}, where N counts'
            " complete 16 kHz mono s16le samples written to stdin since session start"
        ),
    )
    listen.add_argument(
        "--self-voice-manifest", type=Path, help="absolute path to host-rendered self references"
    )
    listen.add_argument("--use-jev", action="store_true")
    listen.add_argument("--allow-hosted", action="store_true")
    listen.add_argument(
        "--start-private",
        action="store_true",
        help=(
            "start in privacy mode (internally duck, hailing-station #735): nothing heard is"
            " kept or emitted from the first frame until the host's privacy-off control"
            ' applies ({"duck": false} or {"duck": false, "after_sample": N})'
        ),
    )
    listen.add_argument(
        "--coaching",
        action="store_true",
        help="opt-in owner-private coaching; stdin PCM plus trusted coaching controls",
    )
    listen.add_argument(
        "--coaching-mock-suggestions",
        type=Path,
        help="with --coaching: bounded authored JSON suggestions keyed by final utterance ID",
    )
    listen.add_argument(
        "--coaching-provider",
        choices=("mock", "jev"),
        default="mock",
        help="with --coaching: advice provider (default mock; Jev selects authored catalog text)",
    )
    listen.add_argument(
        "--coaching-allow-hosted-text",
        action="store_true",
        help="explicit consent for Jev to receive bounded coaching transcript/profile text",
    )
    listen.add_argument(
        "--coaching-max-requests",
        type=int,
        help="required for Jev coaching: maximum hosted attempts in this child (1..100)",
    )
    listen.add_argument(
        "--coaching-advice-catalog",
        type=Path,
        help="required for Jev coaching: bounded JSON object of authored advice ID/text pairs",
    )
    _add_name_option(listen)
    listen.add_argument(
        "--scene",
        choices=sorted(SCENES),
        help=(
            "a built-in scene for this session, replacing the configuration's: default, or "
            "clear-requests (only clear requests to the assistant; precision first)"
        ),
    )
    _add_session_budget_option(listen)
    _add_request_former_option(listen)
    _add_dismissal_option(listen)
    tool_replay = commands.add_parser("tool-replay", help="emit tool JSONL from supplied text")
    tool_replay.add_argument("--input", type=Path, required=True)
    tool_replay.add_argument("--provider", choices=("mock", "jev"), default="mock")
    tool_replay.add_argument("--allow-hosted", action="store_true")
    tool_replay.add_argument("--max-requests", type=int, default=20)
    tool_replay.add_argument("--timeout", type=float, default=10)
    tool_replay.add_argument("--min-confidence", type=float, default=0.7)
    _add_name_option(tool_replay)
    _add_speaker_options(tool_replay)
    _add_request_former_option(tool_replay)
    _add_dismissal_option(tool_replay)
    coach_replay = commands.add_parser(
        "coach-replay", help="emit coaching JSONL from an authored synthetic fixture"
    )
    coach_replay.add_argument("--input", type=Path, required=True)
    _add_enroll_parser(commands)
    args = parser.parse_args(argv)
    if args.command == "enroll":
        from rightyo.enroll import run

        return run(args)
    try:
        if args.command == "coach-replay":
            from rightyo.coach_replay import run

            return run(args)
        if args.command in {"listen", "tool-replay"}:
            from rightyo.prototype import PrototypeError
            from rightyo.tool import listen, replay

            try:
                return listen(args) if args.command == "listen" else replay(args)
            except PrototypeError as error:
                print(f"rightyo: {error}", file=sys.stderr)
                return 2
            except (OSError, BrokenPipeError):
                print("rightyo: tool input or output unavailable", file=sys.stderr)
                return 2
        if args.command == "prototype":
            from rightyo.prototype import PrototypeError, serve

            try:
                serve(
                    args.config,
                    args.port,
                    addressing=addressing_from_args(args),
                    session_budget_seconds=args.session_budget,
                    allow_hosted=args.allow_hosted,
                )
            except (PrototypeError, OSError):
                print(
                    "rightyo: prototype setup failed; check local assets and port", file=sys.stderr
                )
                return 2
            except KeyboardInterrupt:
                return 0
            return 0
        if args.command == "evaluate":
            result = evaluate(args)
        else:
            from rightyo.audio import AudioError, load_timeline, transcribe_whisper_cpp

            try:
                raw = (
                    load_timeline(args.input)
                    if args.command == "timeline-import"
                    else transcribe_whisper_cpp(
                        args.audio,
                        executable=args.whisper_executable,
                        model_path=args.model,
                        session_id=args.session_id,
                        diarization_path=args.diarization_input,
                        diarization_executable=args.diarization_executable,
                        diarization_model=args.diarization_model,
                        diarization_backend=args.diarization_backend,
                        timeout_seconds=args.timeout,
                    )
                )
            except AudioError:
                raise ContractError(
                    "local audio/timeline import failed; check configured inputs"
                ) from None
            turns = [Turn.from_dict(item) for item in raw]
            save_turns(args.output, turns)
            result = {"imported_turns": len(turns), "hosted_text_processing": False}
        print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2))
        return 0
    except (ContractError, ProviderError, CredentialError) as error:
        print(f"rightyo: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
