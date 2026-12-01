"""Explicit foreground speech tools: versioned local JSONL, no application actions."""

from __future__ import annotations

import json
import os
import re
import signal
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import TextIO

from rightyo.addressedness import SCENES
from rightyo.cli import (
    addressing_from_args,
    dismissal_from_args,
    forming_from_args,
    load_turns,
    priority_from_args,
)
from rightyo.contracts import ContractError, SpeakerPriority
from rightyo.live_speaker_id import input_route
from rightyo.pipeline import ReplayRunner
from rightyo.prototype import (
    PrototypeConfig,
    PrototypeController,
    PrototypeError,
    validate_session_budget,
)
from rightyo.providers import (
    ConfiguredPriorityProvider,
    JevProvider,
    MockProvider,
    ModelPriorityProvider,
    ProviderError,
    replay_request_budget,
    request_former_for,
)
from rightyo.tool_events import OwnerVoice, SpeechEvents, encode_json

# Set by the host (haild) when it spawns `listen` (rightyo#164). Exactly "1" opts in to
# owner-voice status: the `owner_voice` object in `started` and `owner_voice` events,
# which a strict consumer refuses unless it asked for them.
OWNER_VOICE_EVENTS_ENV = "RIGHTYO_OWNER_VOICE_EVENTS"
# Optional: whole seconds of scored speech before `unrecognized` (5-600, default 20).
OWNER_VOICE_THRESHOLD_ENV = "RIGHTYO_OWNER_VOICE_THRESHOLD_S"
# Optional: the input route kind, one of HailProtocol's diagnostic `route` tokens; it only
# annotates the content-free `speaker_id` stderr notes. Anything else is ignored.
INPUT_ROUTE_ENV = "RIGHTYO_INPUT_ROUTE"


def host_options(environ=None) -> dict:
    """The controller options the host set in the environment (rightyo#164).

    Invalid values are reported on stderr (without echoing them) and ignored, so a bad
    setting never starts a session with an unvalidated route or threshold.
    """
    environ = os.environ if environ is None else environ
    options = {}
    if environ.get(OWNER_VOICE_EVENTS_ENV) == "1":
        owner_voice = OwnerVoice()
        raw = environ.get(OWNER_VOICE_THRESHOLD_ENV)
        if raw is not None:
            try:
                if not (raw.isascii() and raw.isdigit()):
                    raise ContractError("invalid owner voice threshold")
                owner_voice = OwnerVoice(int(raw))
            except ContractError:
                _stderr(f"invalid {OWNER_VOICE_THRESHOLD_ENV}; using {owner_voice.threshold_s}")
        options["owner_voice"] = owner_voice
    raw = environ.get(INPUT_ROUTE_ENV)
    if raw is not None:
        route = input_route(raw)
        if route is None:
            _stderr(f"invalid {INPUT_ROUTE_ENV}; ignored")
        else:
            options["input_route"] = route
    return options


def _emit(events, output: TextIO):
    for event in events:
        # ASCII JSON escapes preserve every Unicode string even when a host's
        # text pipe is configured with a narrower encoding than UTF-8.
        output.write(encode_json(event) + "\n")
        output.flush()


def replay(args, *, output=None) -> int:
    """Replay explicit supplied text; mock is visibly labelled fixture behavior."""
    output = sys.stdout if output is None else output
    addressing = addressing_from_args(args)
    speakers = priority_from_args(args)
    former = request_former_for(forming_from_args(args))
    dismissal = dismissal_from_args(args)
    model_roles = speakers is not None and speakers.source == "model"
    if model_roles and args.provider != "jev":
        raise ProviderError("model-assigned speaker roles require the Jev provider")
    turns = load_turns(args.input)
    preflight = ReplayRunner(MockProvider(), addressing=addressing)
    committed = [turn for turn in turns if preflight.process(turn) is not None]
    required_requests = len(committed)
    if model_roles:
        # One role question per newly observed unconfigured speaker shares the budget.
        required_requests += len(
            {
                turn.speaker_id
                for turn in committed
                if turn.speaker_id is not None and speakers.configured_role(turn.speaker_id) is None
            }
        )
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
    priority = None
    if speakers is not None:
        priority = (
            ModelPriorityProvider(provider, speakers)
            if model_roles
            else ConfiguredPriorityProvider(speakers)
        )
    runner = ReplayRunner(
        provider,
        addressing=addressing,
        dismissal_phrases=(
            None if dismissal is None else (speakers or SpeakerPriority()).stop_phrases
        ),
    )
    events = SpeechEvents()
    now = 0
    events.start(
        turns[0].session_id,
        now_ms=now,
        addressing=addressing,
        priority=priority,
        former=former,
        dismissal=dismissal,
    )
    _emit(events.drain(), output)
    try:
        for turn in committed:
            now = max(now, turn.end_ms)
            events.transcript(turn, now_ms=now)
            decision = runner.process(turn)
            if decision is not None:
                events.decision(decision, now_ms=now)
            _emit(events.drain(), output)
        events.end(phase="stopped", now_ms=now)
        _emit(events.drain(), output)
        return 0
    except (ContractError, ProviderError):
        events.end(phase="error", now_ms=now, reason="replay-failed")
        _emit(events.drain(), output)
        raise
    finally:
        runner.clear()


def _stderr(message: str) -> None:
    print(f"rightyo: {message}", file=sys.stderr, flush=True)


MAX_CONTROL_LINE = 512


def _read_control(fd: int, controller) -> None:
    """Forward the host's control lines to the session until EOF (#124).

    Bounded lines of `{"reply": "started"}` or `{"reply": "ended"}` (an ended reply may add
    `"asked": true` when it ended with a question, #199), and the host's media mode
    `{"media": true}` or `{"media": false}` (hailing-station #551), and its duck mode
    `{"duck": true}`, `{"duck": false}` or `{"duck": false, "after_sample": N}`
    (N complete stdin samples since session start), and meeting mode
    `{"meeting": true|false}` (hailing-station#735 meeting mode (#227)); anything else is
    reported on stderr (content-free) and skipped. The reader never ends the session.
    """
    try:
        with os.fdopen(fd, "rb", buffering=0) as source:
            pending, discarding = b"", False
            while True:
                chunk = source.read(MAX_CONTROL_LINE)
                if not chunk:
                    return
                pending += chunk
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    if discarding:
                        # The rest of an overlong line is never read as a line of its own.
                        discarding = False
                    elif len(line) > MAX_CONTROL_LINE:
                        _stderr("control line too long; skipped")
                    elif line.strip():
                        _apply_control(line, controller)
                if len(pending) > MAX_CONTROL_LINE:
                    if not discarding:
                        _stderr("control line too long; skipped")
                    pending, discarding = b"", True
    except OSError:
        _stderr("control input unavailable; reply timing off")


def _unique_control_keys(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate control key")
        value[key] = item
    return value


WINDOW_KEYS = {"type", "reply", "from_sample", "to_sample", "tail_ms"}
ECHO_KEYS = {"type", "reply", "from_sample", "to_sample", "class", "confidence"}


def _apply_self_voice(message, controller):
    reply = message["reply"]
    start, end = message["from_sample"], message["to_sample"]
    if not isinstance(reply, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", reply):
        raise ValueError
    if type(start) is not int or start < 0 or (end is not None and type(end) is not int):
        raise ValueError
    if set(message) == WINDOW_KEYS:
        tail = message["tail_ms"]
        if (
            message["type"] != "reply_window"
            or (end is not None and end < start)
            or type(tail) is not int
            or not 0 <= tail <= 2000
        ):
            raise ValueError
        controller.reply_window(reply, start, end, tail)
    else:
        confidence = message["confidence"]
        if (
            message["type"] != "self_echo"
            or end is None
            or end <= start
            or message["class"] not in ("echo_only", "mixed")
            or (
                confidence is not None
                and (type(confidence) not in (int, float) or not 0 <= confidence <= 1)
            )
        ):
            raise ValueError
        controller.self_echo(reply, start, end, message["class"], confidence)


def _apply_control(line: bytes, controller) -> None:
    """Apply one control. Only privacy-off accepts an exact stdin sample position."""
    try:
        message = json.loads(line, object_pairs_hook=_unique_control_keys)
        if not isinstance(message, dict) or set(message) not in (
            {"reply"},
            {"reply", "asked"},
            {"media"},
            {"duck"},
            {"duck", "after_sample"},
            {"meeting"},
            {"request_outcome"},
            WINDOW_KEYS,
            ECHO_KEYS,
        ):
            raise ValueError
        if "type" in message:
            _apply_self_voice(message, controller)
        elif "request_outcome" in message:
            controller.request_outcome(message["request_outcome"])
        elif "media" in message:
            controller.media(message["media"])
        elif "after_sample" in message:
            if message["duck"] is not False:
                raise ValueError
            controller.duck_after_sample(message["after_sample"])
        elif "duck" in message:
            controller.duck(message["duck"])
        elif "meeting" in message:
            controller.meeting(message["meeting"])
        elif "asked" in message:
            if message["reply"] != "ended" or type(message["asked"]) is not bool:
                raise ValueError
            controller.reply("ended", asked=message["asked"])
        else:
            controller.reply(message["reply"])
    except ContractError:
        # The session failed while applying a valid line (#735 S-8: a `privacy` ack that
        # overran the event backlog, after the duck itself was applied). The reader lives
        # on, so later lines (an off included) still apply; the host's ack deadline fails
        # closed on the missing ack.
        _stderr("control line not acknowledged; session failed")
    except (ValueError, TypeError, AttributeError, PrototypeError):
        _stderr("invalid control line; skipped")


def listen(args, *, output=None, controller_factory=PrototypeController, audio_input=None) -> int:
    """The command itself authorizes foreground capture; startup/import never does.

    ``--mode stdin`` reads headerless mono 16 kHz s16le PCM from stdin (or
    ``audio_input``) instead of the Mac microphone; EOF is a clean stop.
    """
    if args.use_jev and not args.allow_hosted:
        raise PrototypeError("Jev requires both --use-jev and --allow-hosted")
    # Stdin bytes carry no origin: the host declares it, and only for stdin.
    provenance = getattr(args, "provenance", None)
    if (args.mode == "stdin") != (provenance is not None):
        raise PrototypeError("--provenance is required with, and only with, --mode stdin")
    control_fd = getattr(args, "control_fd", None)
    if control_fd is not None and (args.mode != "stdin" or control_fd < 3):
        raise PrototypeError("--control-fd needs --mode stdin and a descriptor above 2")
    output = sys.stdout if output is None else output
    addressing = addressing_from_args(args)
    behaviour_override = getattr(args, "behaviour_override", None)
    coaching = getattr(args, "coaching", False)
    if behaviour_override is not None and coaching:
        raise PrototypeError("--behaviour-override is refused with --coaching")
    config = PrototypeConfig.load(Path(args.config), behaviour_override=behaviour_override)
    # The configuration's `decision` section is the file form of --use-jev --allow-hosted
    # (both validated at load). Flags still apply on their own; neither source can turn
    # the other's Jev selection off, and the section never consents to hosted speech.
    use_jev = args.use_jev or config.hosted_decisions
    # --allow-hosted is the one consent for sending text (Jev) or audio (configured
    # hosted speech backends); it is meaningless, and refused, without either.
    if config.hosted_speech and not args.allow_hosted:
        raise PrototypeError("Hosted speech backends require --allow-hosted")
    if args.allow_hosted and not (use_jev or config.hosted_speech):
        raise PrototypeError("--allow-hosted requires --use-jev or a hosted speech backend")
    if addressing is not None:
        # Command-line names take precedence over the configuration file's names.
        config = replace(config, addressing=addressing)
    budget = getattr(args, "session_budget", None)
    if budget is not None:
        # The command line's budget likewise replaces the configuration file's.
        config = replace(config, session_budget_seconds=validate_session_budget(budget))
    scene = getattr(args, "scene", None)
    if scene is not None and not use_jev:
        # Only Jev reads the scene; refused rather than silently doing nothing.
        raise PrototypeError("--scene requires Jev decisions")
    if scene is not None:
        # A built-in scene for this session replaces the configuration file's, like --name.
        config = replace(config, decision_scene=SCENES[scene])
    forming = forming_from_args(args)
    if forming is not None:
        # The command-line former replaces the configuration file's, like --name.
        config = replace(config, request_former=forming)
    if dismissal_from_args(args) is not None and config.dismissal is None:
        # --dismissal turns natural dismissal on with the defaults; a configuration
        # file's `dismissal` section keeps its own values.
        config = replace(config, dismissal=dismissal_from_args(args))
    # Stdout carries the events; acknowledgement-gating notes (#132) go to stderr.
    # Starting private (hailing-station #735 S-2b) is honoured only where privacy mode v3 is
    # advertised; anywhere else it is refused rather than starting un-private.
    start_private = getattr(args, "start_private", False) is True
    if start_private and coaching:
        raise PrototypeError("--start-private is refused with --coaching")
    if start_private and config.hosted_speech:
        raise PrototypeError("--start-private is refused with a hosted speech backend")
    if behaviour_override is not None:
        _stderr(config.behaviour_summary())
    # A coaching listener's control descriptor carries only coaching records (it refuses a
    # duck or meeting line), so it advertises neither mode (hailing-station #735).
    events = SpeechEvents(
        report=None if coaching else _stderr,
        retain_transcripts=not coaching,
        duck_control=not coaching,
        meeting_control=not coaching,
        request_control=not coaching,
    )
    if start_private:
        # Exactly as if `{"duck": true}` arrived at stream time 0, before any audio: the
        # session's privacy span starts at 0 and `started` reports `"private": true`.
        events.duck(True, now_ms=0)
    consent = {"allow_hosted_speech": True} if config.hosted_speech else {}
    # Content-free session notes (end-of-turn scores, capture, shadow speaker
    # identification) go to stderr in every mode.
    consent["report"] = _stderr
    manifest = getattr(args, "self_voice_manifest", None)
    if manifest is not None:
        if config.self_voice.enabled and config.speaker_id is not None and config.speaker_id.live:
            consent["self_voice_manifest"] = manifest
        else:
            _stderr("self_profile voices=0 unavailable reason=disabled")
    if args.mode == "stdin":
        consent["audio_input"] = sys.stdin.buffer if audio_input is None else audio_input
        consent["audio_provenance"] = provenance
    # Host opt-ins from the environment (rightyo#164); absent, nothing changes.
    consent.update(host_options())
    if coaching:
        from rightyo.coaching_listen import run

        return run(
            args,
            config=config,
            events=events,
            consent=consent,
            controller_factory=controller_factory,
            output=output,
            use_jev=use_jev,
        )
    if (
        getattr(args, "coaching_mock_suggestions", None) is not None
        or getattr(args, "coaching_provider", "mock") != "mock"
        or getattr(args, "coaching_allow_hosted_text", False)
        or getattr(args, "coaching_max_requests", None) is not None
        or getattr(args, "coaching_advice_catalog", None) is not None
    ):
        raise PrototypeError("coaching provider options require --coaching")
    controller = controller_factory(config, event_publisher=events, **consent)
    # Signal handlers are installed only by this explicit foreground operation.
    previous = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.getsignal(signal.SIGTERM)

        def interrupted(_signum, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupted)
    try:
        options = {"mode": args.mode, "use_jev": use_jev}
        if args.session_id is not None:
            options["session_id"] = args.session_id
        controller.start(options)
        if control_fd is not None:
            threading.Thread(
                target=_read_control, args=(control_fd, controller), daemon=True
            ).start()
        while True:
            # Same controller lease, owned by this foreground consumer rather than a page.
            state = controller.snapshot()
            _emit(controller.drain_events(), output)
            if state["phase"] in {"complete", "idle", "error"}:
                overrun = getattr(controller, "input_overrun", False)
                result = 2 if state["phase"] == "error" or overrun else 0
                controller.stop()
                _emit(controller.drain_events(), output)
                return result
            threading.Event().wait(0.05)
    except KeyboardInterrupt:
        controller.stop()
        _emit(controller.drain_events(), output)
        return 2 if getattr(controller, "input_overrun", False) else 0
    finally:
        controller.close()
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
