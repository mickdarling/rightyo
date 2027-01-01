"""Validated turn and decision boundaries, separate from downstream actions."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, fields
from typing import Any, Callable

LABELS = frozenset({"attend", "ignore", "uncertain"})
# The dismissal judgement (#98): `stop` and `disengage` dismiss the assistant; `none` is
# not a dismissal of the assistant; `uncertain` abstains.
DISMISSAL_LABELS = frozenset({"stop", "disengage", "none", "uncertain"})
DISMISSING = frozenset({"stop", "disengage"})
DEFAULT_DISMISSAL_WINDOW_MS = 10000
MAX_DISMISSAL_WINDOW_MS = 60000
DEFAULT_DISMISSAL_COOLDOWN_MS = 30000
MAX_DISMISSAL_COOLDOWN_MS = 600000
DEFAULT_COOLDOWN_MIN_CONFIDENCE = 0.9
# Conversation mode (#82): how long after a request its speaker stays engaged, and the
# attend probability an engaged speaker's undecided follow-up needs to become a request.
DEFAULT_CONVERSATION_WINDOW_MS = 20000
MAX_CONVERSATION_WINDOW_MS = 120000
# An appendix (#199) is a quick continuation of a just-formed request; keep it short.
MAX_APPENDIX_MS = 5000
DEFAULT_ANSWER_FOLLOW_UP_WINDOW_MS = 3000
MAX_ANSWER_FOLLOW_UP_WINDOW_MS = 5000
DEFAULT_FOLLOW_UP_MIN_PROBABILITY = 0.4
DEFAULT_CLOSING_PHRASES = (
    "that's all",
    "thanks that's all",
    "thank you that's all",
    "that'll be all",
    "that will be all",
    "that's it for now",
    "that's it",
    "we're done",
    "all done",
    "never mind",
    "nevermind",
)
MAX_CLOSING_PHRASES = 16
# Acknowledgement gating (#132): the attend confidence a request needs for the host to
# play its instant acknowledgement (#105) when the turn uses no configured name.
DEFAULT_ACK_MIN_CONFIDENCE = 0.7
# One acknowledgement per spoken request (#122): how long, in stream time from the end of
# an acknowledged request's turn, a later request goes unacknowledged; 0 turns it off.
DEFAULT_ACK_DEDUP_WINDOW_MS = 8000
MAX_ACK_DEDUP_WINDOW_MS = 60000
# Host-supplied listener descriptions (#69). Bound both decoded fields and the ASCII
# JSON wire representation: non-ASCII prose can expand substantially when serialized.
MAX_LISTENER_PROFILE_TEXT_CHARS = 1024
MAX_LISTENER_PROFILE_BYTES = 4096
MAX_LISTENER_PROFILE_PRIORITY = 100
MAX_LISTENER_PROFILE_COOLDOWN_MS = 600000
CONVERSATION_REASONS = frozenset({"request", "timeout", "other_human", "closed", "dismissed"})
PROVENANCE = frozenset({"synthetic", "recorded-file", "causal-replay", "live-microphone"})
SPEAKER_PROVENANCE = frozenset(
    {"authored-fixture", "diarization-timeline", "diarization-utterance", "unknown"}
)
# Labels from a per-utterance diarizer are scoped by utterance number so that equal
# labels from independent requests never merge into one participant.
UTTERANCE_SCOPE = re.compile(r"u[0-9]+ ")


def utterance_scoped_speaker(utterance: int, label: str) -> str:
    """The speaker id a `diarization-utterance` turn must carry: `u<n> <label>`."""
    return f"u{utterance} {label}"


MAX_TEXT_CHARS = 4000
MAX_ADDRESS_NAMES = 8
MAX_ADDRESS_NAME_CHARS = 48
MAX_NAME_VARIANTS = 8
MAX_TOTAL_NAME_VARIANTS = 32
_NAME_KEY_SEPARATORS = re.compile(r"[^0-9a-z]+")
_ADDRESS_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_. -]{0,%d}" % (MAX_ADDRESS_NAME_CHARS - 1))
# Speaker roles are allowlisted literals that describe precedence inside RightyO. They
# are configuration or model output, never authentication, and unlock nothing downstream.
SPEAKER_ROLES = frozenset({"owner", "trusted", "participant", "unknown"})
MODEL_SPEAKER_ROLES = frozenset({"trusted", "participant", "unknown"})
ROLE_SOURCES = frozenset({"configured", "model"})
DEFAULT_STOP_PHRASES = ("stop", "cancel", "ignore that", "never mind")
MAX_OWNER_SPEAKERS = 8
MAX_TRUSTED_SPEAKERS = 32
MAX_STOP_PHRASES = 16
_STOP_PHRASE = re.compile(r"[A-Za-z0-9' ]{1,48}")
_PHRASE_SEPARATORS = re.compile(r"[^\w]+")
# A turn whose last clause ends in a question mark (closing quotes, brackets, "!", periods,
# ellipses, their full-width forms and whitespace after it aside) is a question, never a
# closing (#167).
_QUESTION_END = re.compile(r"[?\uff1f][\s!.\u2026\uff01\uff1f\u3002\"'\u201d\u2019)\]]*\Z")
# Closing tolerance (#167): courtesy or filler words that may surround a closing phrase.
_COURTESY = frozenset(
    {
        ("okay",),
        ("ok",),
        ("alright",),
        ("all", "right"),
        ("great",),
        ("perfect",),
        ("excellent",),
        ("thanks",),
        ("thank", "you"),
        ("cheers",),
        ("cool",),
    }
)


class ContractError(ValueError):
    """A public-safe boundary error: never includes the input value."""


def identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_. -]{1,96}", value):
        raise ContractError(f"invalid {name}")
    return value


def address_name(value: Any) -> str:
    """One runtime form of address: a sanitized display name, not a wake-word grammar."""
    if (
        not isinstance(value, str)
        or not _ADDRESS_NAME.fullmatch(value)
        or value != value.strip()
        or "  " in value
        or value.endswith((".", "-"))
    ):
        # Single spaces and no trailing punctuation: a name never reads as prompt prose
        # and the mock prefix never becomes "name.," or "name-:".
        raise ContractError("invalid address name")
    return value


def speaker_role(value: Any) -> str:
    # Type first: an unhashable value must raise the sanitized error, not a TypeError.
    if not isinstance(value, str) or value not in SPEAKER_ROLES:
        raise ContractError("invalid speaker role")
    return value


def normalize_phrase(text: str) -> str:
    """Casefolded words only: apostrophes removed, punctuation and whitespace collapsed."""
    stripped = text.replace("'", "").replace("’", "")
    return " ".join(_PHRASE_SEPARATORS.sub(" ", stripped).casefold().split())


def _speaker_list(values: Any, name: str, limit: int) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise ContractError(f"{name} speakers must be a list")
    if len(values) > limit:
        raise ContractError(f"too many {name} speakers")
    return tuple(identifier(value, f"{name} speaker") for value in values)


def integer(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int or not minimum <= value <= 2**53 - 1:
        raise ContractError(f"invalid {name}")
    return value


def probability(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ContractError("invalid provider probability")
    return float(value)


def name_key(text: str) -> str:
    """Casefolded ASCII letters and digits only, so "Righty-O" and "righty o" compare equal."""
    return _NAME_KEY_SEPARATORS.sub("", text.casefold())


@dataclass(frozen=True)
class ListenerProfile:
    """Versioned descriptions supplied explicitly by the embedding host, never speech.

    These are model-neutral inputs, not permission to invoke an agent. Delivery and
    pacing are hints for downstream consumers; this contract makes no decisions.
    """

    listener_id: str
    name: str
    domain: str
    speak_when: str
    stay_quiet_when: str
    delivery: str
    priority: int = 0
    cooldown_ms: int = 0
    version: int = 1

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != 1:
            raise ContractError("unsupported listener profile version")
        identifier(self.listener_id, "listener id")
        if self.listener_id != self.listener_id.strip():
            raise ContractError("invalid listener id")
        address_name(self.name)
        for value in (self.domain, self.speak_when, self.stay_quiet_when):
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > MAX_LISTENER_PROFILE_TEXT_CHARS
                or any(
                    ord(char) < 32 and char not in "\t\r\n" or ord(char) == 127 for char in value
                )
            ):
                raise ContractError("invalid listener profile description")
            try:
                value.encode("utf-8")
            except UnicodeError:
                raise ContractError("invalid listener profile description") from None
        if not isinstance(self.delivery, str) or self.delivery not in {"room", "owner_private"}:
            raise ContractError("invalid listener profile delivery")
        if (
            type(self.priority) is not int
            or not 0 <= self.priority <= MAX_LISTENER_PROFILE_PRIORITY
        ):
            raise ContractError("invalid listener profile priority")
        if (
            type(self.cooldown_ms) is not int
            or not 0 <= self.cooldown_ms <= MAX_LISTENER_PROFILE_COOLDOWN_MS
        ):
            raise ContractError("invalid listener profile cooldown")
        if len(json.dumps(self.to_dict(), ensure_ascii=True, separators=(",", ":"))) > (
            MAX_LISTENER_PROFILE_BYTES
        ):
            raise ContractError("listener profile byte budget exceeded")

    @classmethod
    def from_dict(cls, raw: Any) -> ListenerProfile:
        if not isinstance(raw, dict) or "version" not in raw:
            raise ContractError("listener profile must be a versioned object")
        try:
            return cls(**raw)
        except TypeError:
            raise ContractError("missing or unrecognized listener profile fields") from None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "listener_id": self.listener_id,
            "name": self.name,
            "domain": self.domain,
            "speak_when": self.speak_when,
            "stay_quiet_when": self.stay_quiet_when,
            "delivery": self.delivery,
            "priority": self.priority,
            "cooldown_ms": self.cooldown_ms,
        }


@dataclass(frozen=True)
class Addressing:
    """Names the system answers to, supplied at runtime and never hard-coded.

    A name is evidence of addressing, not a requirement or a transcript filter; the
    decision provider still judges the addressee from the complete turn and context.

    `variants` optionally lists, per name, other spellings a speech recognizer is known
    to produce for it (#72), as `((name, (variant, ...)), ...)`. They are evidence of the
    same name, never a separate name, and are configuration, not a built-in list.
    """

    names: tuple[str, ...]
    variants: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        if type(self.names) is not tuple or not 1 <= len(self.names) <= MAX_ADDRESS_NAMES:
            raise ContractError(f"addressing requires between 1 and {MAX_ADDRESS_NAMES} names")
        # Matching ignores case, spaces and punctuation (`name_key`), so uniqueness does
        # too: "Righty O" and "RightyO" would be the same name to every matcher.
        seen = set()
        for name in self.names:
            key = name_key(address_name(name))
            if key in seen:
                raise ContractError("duplicate address name")
            seen.add(key)
        if type(self.variants) is not tuple:
            raise ContractError("invalid address name variants")
        owners = set()
        total = 0
        for entry in self.variants:
            if type(entry) is not tuple or len(entry) != 2 or type(entry[1]) is not tuple:
                raise ContractError("invalid address name variants")
            name, spellings = entry
            if not isinstance(name, str) or name not in self.names or name in owners:
                raise ContractError("address name variants must name a configured name once")
            owners.add(name)
            if not 1 <= len(spellings) <= MAX_NAME_VARIANTS:
                raise ContractError(f"each name takes between 1 and {MAX_NAME_VARIANTS} variants")
            total += len(spellings)
            for spelling in spellings:
                key = name_key(address_name(spelling))
                if key in seen:
                    raise ContractError("duplicate address name")
                seen.add(key)
        if total > MAX_TOTAL_NAME_VARIANTS:
            raise ContractError(f"at most {MAX_TOTAL_NAME_VARIANTS} address name variants")

    @classmethod
    def from_names(cls, names: Any, variants: Any = None) -> Addressing:
        if isinstance(names, (str, bytes)) or not isinstance(names, (list, tuple)):
            raise ContractError("addressing names must be a list")
        if variants is None:
            return cls(tuple(names))
        if not isinstance(variants, dict) or not all(
            isinstance(spellings, list) for spellings in variants.values()
        ):
            raise ContractError("address name variants must map names to lists")
        return cls(
            tuple(names),
            tuple((name, tuple(spellings)) for name, spellings in variants.items()),
        )

    @classmethod
    def from_dict(cls, raw: Any) -> Addressing:
        if not isinstance(raw, dict) or "names" not in raw or set(raw) - {"names", "variants"}:
            raise ContractError("addressing must be an object with names and optional variants")
        if "variants" in raw and raw["variants"] is None:
            raise ContractError("address name variants must map names to lists")
        return cls.from_names(raw["names"], raw.get("variants"))

    def spellings(self, name: str) -> tuple[str, ...]:
        """The configured variants of one name, or none."""
        return next((spellings for owner, spellings in self.variants if owner == name), ())

    def name_for(self, phrase: str) -> str | None:
        """The configured name a whole phrase spells, by name or variant, ignoring case,
        spaces and punctuation; None when it spells none of them."""
        key = name_key(phrase)
        if not key:
            return None
        for name in self.names:
            if key in {name_key(spelling) for spelling in (name, *self.spellings(name))}:
                return name
        return None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"names": list(self.names)}
        if self.variants:
            result["variants"] = {name: list(spellings) for name, spellings in self.variants}
        return result


# A formed request is a convenience rendering of the raw turns for hosts that cannot
# reason over them; it is bounded like turn text and carries no authority of its own.
REQUEST_FORMER_KINDS = frozenset({"template"})
MAX_FORMED_REQUEST_CHARS = 4 * MAX_TEXT_CHARS


def formed_request_text(value: Any) -> str:
    """The same text validation as turn text, plus a non-empty, bounded length."""
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_FORMED_REQUEST_CHARS:
        raise ContractError("invalid formed request length")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise ContractError("formed request must be valid UTF-8") from None
    return value


@dataclass(frozen=True)
class RequestForming:
    """Which optional request former renders ``formed_request``; absent means off."""

    kind: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in REQUEST_FORMER_KINDS:
            raise ContractError("invalid request former kind")

    @classmethod
    def from_dict(cls, raw: Any) -> RequestForming:
        if not isinstance(raw, dict) or set(raw) != {"kind"}:
            raise ContractError("request_former must be an object with only kind")
        return cls(raw["kind"])

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind}


@dataclass(frozen=True)
class SpeakerPriority:
    """Hard-coded speaker roles and the owner's precedence rules.

    Owners and trusted speakers are anonymous session labels or enrolled identifiers
    supplied by configuration. A role is descriptive data for precedence and routing
    inside RightyO; it is not an authenticated identity and never unlocks a host gate.
    """

    owners: tuple[str, ...] = ()
    trusted: tuple[str, ...] = ()
    owner_only: bool = False
    stop_phrases: tuple[str, ...] = DEFAULT_STOP_PHRASES
    source: str = "configured"

    def __post_init__(self) -> None:
        if type(self.owners) is not tuple or type(self.trusted) is not tuple:
            raise ContractError("speaker lists must be tuples")
        _speaker_list(self.owners, "owner", MAX_OWNER_SPEAKERS)
        _speaker_list(self.trusted, "trusted", MAX_TRUSTED_SPEAKERS)
        listed = [*self.owners, *self.trusted]
        if len(set(listed)) != len(listed):
            raise ContractError("a speaker may hold only one configured role")
        if type(self.owner_only) is not bool:
            raise ContractError("invalid owner_only flag")
        if type(self.stop_phrases) is not tuple or not 1 <= len(self.stop_phrases) <= (
            MAX_STOP_PHRASES
        ):
            raise ContractError(f"stop phrases require between 1 and {MAX_STOP_PHRASES} entries")
        normalized = set()
        for phrase in self.stop_phrases:
            if not isinstance(phrase, str) or not _STOP_PHRASE.fullmatch(phrase):
                raise ContractError("invalid stop phrase")
            words = normalize_phrase(phrase)
            if not words or words in normalized:
                raise ContractError("empty or duplicate stop phrase")
            normalized.add(words)
        if self.source not in ROLE_SOURCES:
            raise ContractError("invalid speaker role source")

    def configured_role(self, speaker_id: str | None) -> str | None:
        if speaker_id in self.owners:
            return "owner"
        if speaker_id in self.trusted:
            return "trusted"
        return None

    def is_stop_phrase(self, text: str) -> bool:
        """Whole-utterance match after casefolding and punctuation removal."""
        words = normalize_phrase(text)
        return any(words == normalize_phrase(phrase) for phrase in self.stop_phrases)

    @classmethod
    def from_dict(cls, raw: Any) -> SpeakerPriority:
        allowed = {"owner", "trusted", "owner_only", "stop_phrases", "source"}
        if not isinstance(raw, dict) or set(raw) - allowed:
            raise ContractError("speakers must be an object with known keys only")
        values: dict[str, Any] = {}
        if "owner" in raw:
            values["owners"] = _speaker_list(raw["owner"], "owner", MAX_OWNER_SPEAKERS)
        if "trusted" in raw:
            values["trusted"] = _speaker_list(raw["trusted"], "trusted", MAX_TRUSTED_SPEAKERS)
        if "owner_only" in raw:
            values["owner_only"] = raw["owner_only"]
        if "stop_phrases" in raw:
            phrases = raw["stop_phrases"]
            if isinstance(phrases, (str, bytes)) or not isinstance(phrases, (list, tuple)):
                raise ContractError("stop phrases must be a list")
            values["stop_phrases"] = tuple(phrases)
        if "source" in raw:
            values["source"] = raw["source"]
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner": list(self.owners),
            "trusted": list(self.trusted),
            "owner_only": self.owner_only,
            "stop_phrases": list(self.stop_phrases),
            "source": self.source,
        }


@dataclass(frozen=True)
class Dismissal:
    """Natural dismissal and barge-in (#98); absent means off and nothing changes.

    `window_ms` bounds self-withdrawal: a speaker's dismissal withdraws that speaker's
    own request whose turn ended at most this long before the dismissal started.
    `cooldown_ms` (0 turns it off) is how long after a `disengage` dismissal an attended
    turn that uses no configured name needs at least `cooldown_min_confidence` to form a
    request.
    """

    window_ms: int = DEFAULT_DISMISSAL_WINDOW_MS
    cooldown_ms: int = DEFAULT_DISMISSAL_COOLDOWN_MS
    cooldown_min_confidence: float = DEFAULT_COOLDOWN_MIN_CONFIDENCE
    # Same-turn attend probability required for decision dismissals (#282); None is off.
    min_attend: float | None = None

    def __post_init__(self) -> None:
        if type(self.window_ms) is not int or not 1 <= self.window_ms <= MAX_DISMISSAL_WINDOW_MS:
            raise ContractError("invalid dismissal window")
        if (
            type(self.cooldown_ms) is not int
            or not 0 <= self.cooldown_ms <= MAX_DISMISSAL_COOLDOWN_MS
        ):
            raise ContractError("invalid dismissal cooldown")
        probability(self.cooldown_min_confidence)
        if self.min_attend is not None:
            probability(self.min_attend)

    @classmethod
    def from_dict(cls, raw: Any) -> Dismissal:
        allowed = {"window_ms", "cooldown_ms", "cooldown_min_confidence", "min_attend"}
        if not isinstance(raw, dict) or set(raw) - allowed:
            raise ContractError("dismissal must be an object with known keys only")
        return cls(**raw)

    def to_capability(self) -> dict[str, Any]:
        """Host's closed v1 object; local policy settings must never be advertised."""
        return {
            "version": 1,
            "window_ms": self.window_ms,
            "cooldown_ms": self.cooldown_ms,
            "cooldown_min_confidence": self.cooldown_min_confidence,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.to_capability(),
            **({"min_attend": self.min_attend} if self.min_attend is not None else {}),
        }


@dataclass(frozen=True)
class Conversation:
    """Conversation mode (#82); absent means off and nothing changes.

    A request engages its speaker for `window_ms` after the request turn ends, and each
    later request extends it. While engaged, that speaker's turn whose decision is
    `uncertain` but whose attend probability reaches `follow_up_min_probability`, with a
    recipient of `system` or `unknown`, forms a request as a follow-up. A confident
    `ignore`, another recipient, or another speaker never does. The speaker returns to
    ambient when the window lapses, when Jev confidently judges their turn addressed to
    another person, on a `closing_phrases` match
    (courtesy words around it are tolerated, `is_closing`), or on a dismissal.

    `appendix_ms` (#199; 0, the default, is off): the engaged speaker's `uncertain` turn
    starting within this long after their latest direct request ended is an appendix to it
    ("... and eggs") and needs no follow-up attend probability. Every other follow-up rule
    applies (a confident `ignore` still never is one), it never names another agent, and
    each direct request takes at most one appendix.
    """

    window_ms: int = DEFAULT_CONVERSATION_WINDOW_MS
    follow_up_min_probability: float = DEFAULT_FOLLOW_UP_MIN_PROBABILITY
    closing_phrases: tuple[str, ...] = DEFAULT_CLOSING_PHRASES
    appendix_ms: int = 0
    # With `require_cue` (#199), a follow-up also needs a cue that it continues the exchange
    # (`follow_up_cued`): the name, second person, a referring word or an adding opener.
    require_cue: bool = False
    # With `require_cue`, a follow-up whose attend probability reaches `cue_min_attend`
    # (#199; None, the default, is off) needs no cue: Jev is already fairly sure of it.
    cue_min_attend: float | None = None
    # With `require_cue`, `continuation_cue` (#213) lets the engaged speaker's own turn that
    # Jev chose to attend, starting once the assistant has begun replying, continue the
    # exchange without a cue: their whole message is answered, not just a "yes".
    continuation_cue: bool = False
    # Apply the meeting attention bar after another diarized voice (#283); 0 is off.
    # Every request needs owner authority plus the assistant name; no follow-ups.
    cue_when_others_ms: int = 0
    presence_min_ms: int = 1000
    presence_min_words: int = 3
    # Optional attend floor for a verified owner's directed turn after a spoken answer.
    answer_follow_up_min_probability: float | None = None
    answer_follow_up_window_ms: int = DEFAULT_ANSWER_FOLLOW_UP_WINDOW_MS
    # In ambient mode only, guests need a direct address and only a bound owner engages.
    require_guest_address: bool = False

    def __post_init__(self) -> None:
        if (
            type(self.window_ms) is not int
            or not 1000 <= self.window_ms <= MAX_CONVERSATION_WINDOW_MS
        ):
            raise ContractError("invalid conversation window")
        if probability(self.follow_up_min_probability) <= 0:
            raise ContractError("invalid follow-up probability")
        if (
            self.answer_follow_up_min_probability is not None
            and probability(self.answer_follow_up_min_probability) <= 0
        ):
            raise ContractError("invalid answer follow-up probability")
        if (
            type(self.answer_follow_up_window_ms) is not int
            or not 1 <= self.answer_follow_up_window_ms <= MAX_ANSWER_FOLLOW_UP_WINDOW_MS
        ):
            raise ContractError("invalid answer follow-up window")
        if type(self.appendix_ms) is not int or not 0 <= self.appendix_ms <= MAX_APPENDIX_MS:
            raise ContractError("invalid appendix window")
        if (
            type(self.cue_when_others_ms) is not int
            or not 0 <= self.cue_when_others_ms <= MAX_CONVERSATION_WINDOW_MS
        ):
            raise ContractError("invalid other-voice cue window")
        if (
            type(self.presence_min_ms) is not int
            or not 0 <= self.presence_min_ms <= MAX_CONVERSATION_WINDOW_MS
            or type(self.presence_min_words) is not int
            or not 0 <= self.presence_min_words <= 1000
        ):
            raise ContractError("invalid other-voice presence minimum")
        if type(self.require_guest_address) is not bool:
            raise ContractError("invalid guest address requirement")
        if type(self.require_cue) is not bool:
            raise ContractError("invalid follow-up cue requirement")
        if self.cue_min_attend is not None and probability(self.cue_min_attend) <= 0:
            raise ContractError("invalid follow-up cue bypass")
        if type(self.continuation_cue) is not bool:
            raise ContractError("invalid continuation cue")
        phrases = self.closing_phrases
        if not isinstance(phrases, tuple) or len(phrases) > MAX_CLOSING_PHRASES:
            raise ContractError("invalid closing phrases")
        for phrase in phrases:
            if not isinstance(phrase, str) or not _STOP_PHRASE.fullmatch(phrase):
                raise ContractError("invalid closing phrase")
            if not normalize_phrase(phrase):
                raise ContractError("invalid closing phrase")

    def is_closing(self, text: str) -> bool:
        """Whether the turn is a closing, tolerating courtesies around it (#167).

        Ignoring case, apostrophes and punctuation, the turn must consist only of closing
        phrases and courtesy words (okay, thanks, thank you, and so on), with at least one
        closing phrase. So "Okay. That's it. Thank you." closes, and a configured phrase
        still matches across punctuation, but any other word in the turn, such as a new
        request, means it is no closing. Nor is a turn that ends as a question: a bare
        "That's it?" is surprise, not a goodbye.
        """
        return True in self._closing_parse(text)

    def is_courtesy_only(self, text: str) -> bool:
        """Whether a non-question turn contains only courtesies and no closing (#296)."""
        parsed = self._closing_parse(text)
        return False in parsed and True not in parsed

    def _closing_parse(self, text: str) -> set[bool]:
        """Parse courtesy/closing units; each result says whether a closing was seen."""
        if _QUESTION_END.search(text):
            return set()
        words = tuple(normalize_phrase(text).split())
        if not words:
            return set()
        phrases = {tuple(normalize_phrase(phrase).split()) for phrase in self.closing_phrases}
        units = [(unit, False) for unit in _COURTESY] + [(unit, True) for unit in phrases]
        # reach[i]: whether words[:i] parses into units, and whether one was a closing phrase.
        reach: list[set[bool]] = [set() for _ in range(len(words) + 1)]
        reach[0].add(False)
        for index in range(len(words)):
            if not reach[index]:
                continue
            for unit, closing in units:
                if words[index : index + len(unit)] == unit:
                    reach[index + len(unit)].update(seen or closing for seen in reach[index])
        return reach[len(words)]

    @classmethod
    def from_dict(cls, raw: Any) -> Conversation:
        allowed = {
            "window_ms",
            "follow_up_min_probability",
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
        }
        if not isinstance(raw, dict) or set(raw) - allowed:
            raise ContractError("conversation must be an object with known keys only")
        values = dict(raw)
        if "closing_phrases" in values:
            phrases = values["closing_phrases"]
            if isinstance(phrases, (str, bytes)) or not isinstance(phrases, (list, tuple)):
                raise ContractError("closing phrases must be a list")
            values["closing_phrases"] = tuple(phrases)
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "window_ms": self.window_ms,
            "follow_up_min_probability": self.follow_up_min_probability,
            **(
                {
                    "answer_follow_up_min_probability": self.answer_follow_up_min_probability,
                    "answer_follow_up_window_ms": self.answer_follow_up_window_ms,
                }
                if self.answer_follow_up_min_probability is not None
                else {}
            ),
            "closing_phrases": list(self.closing_phrases),
            # An added key, only when on: hosts ignore keys they do not know.
            **({"appendix_ms": self.appendix_ms} if self.appendix_ms else {}),
            **({"require_cue": True} if self.require_cue else {}),
            **({"cue_min_attend": self.cue_min_attend} if self.cue_min_attend is not None else {}),
            **({"continuation_cue": True} if self.continuation_cue else {}),
            **({"require_guest_address": True} if self.require_guest_address else {}),
            **({"cue_when_others_ms": self.cue_when_others_ms} if self.cue_when_others_ms else {}),
            **({"presence_min_ms": self.presence_min_ms} if self.presence_min_ms != 1000 else {}),
            **(
                {"presence_min_words": self.presence_min_words}
                if self.presence_min_words != 3
                else {}
            ),
        }


@dataclass(frozen=True)
class Acknowledgement:
    """Instant-acknowledgement gating (#132); absent means off and nothing changes.

    With it on, every `request` event carries `acknowledge`: true when the turn uses a
    configured name or its attend confidence reaches `min_confidence`, false otherwise.
    The request is formed either way; only the host's instant acknowledgement (#105)
    is withheld, so a reply stays the receiving agent's decision.

    One acknowledgement per spoken request (#122): after an acknowledged request, a later
    request whose turn starts within `dedup_window_ms` of that request's end is not
    acknowledged, unless the host has reported the answer starting to play in between.
    0 turns this off.
    """

    min_confidence: float = DEFAULT_ACK_MIN_CONFIDENCE
    dedup_window_ms: int = DEFAULT_ACK_DEDUP_WINDOW_MS
    # A separate bar for a conversation follow-up's attend probability (#199), so a
    # mid-confidence follow-up delivered to the agent never plays the instant
    # acknowledgement. None uses `min_confidence`, as before. A named turn is acknowledged.
    follow_up_min_confidence: float | None = None

    def __post_init__(self) -> None:
        probability(self.min_confidence)
        if self.follow_up_min_confidence is not None:
            probability(self.follow_up_min_confidence)
        if (
            type(self.dedup_window_ms) is not int
            or not 0 <= self.dedup_window_ms <= MAX_ACK_DEDUP_WINDOW_MS
        ):
            raise ContractError("invalid acknowledgement dedup window")

    @classmethod
    def from_dict(cls, raw: Any) -> Acknowledgement:
        allowed = {"min_confidence", "dedup_window_ms", "follow_up_min_confidence"}
        if not isinstance(raw, dict) or set(raw) - allowed:
            raise ContractError("acknowledgement must be an object with known keys only")
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        # An added key, not a new version: hosts treat the object's presence as the
        # capability and ignore keys they do not know.
        return {
            "version": 1,
            "min_confidence": self.min_confidence,
            "dedup_window_ms": self.dedup_window_ms,
            **(
                {"follow_up_min_confidence": self.follow_up_min_confidence}
                if self.follow_up_min_confidence is not None
                else {}
            ),
        }


@dataclass(frozen=True)
class WordAttribution:
    """Text-free timeline evidence for the words retained in a processor turn."""

    strict_word_count: int = 0
    inferred_word_count: int = 0
    strict_speakers: frozenset[str] = frozenset()


_INTERNAL_TURN_FIELDS = frozenset(
    {
        "word_attribution",
        "enrollment_join",
        "recognition_loss_end_ms",
        "acoustic_span_ms",
        "exit_available",
        "defer_exit",
        "exit_timings",
    }
)


@dataclass(frozen=True)
class Turn:
    session_id: str
    utterance_id: str
    revision: int
    start_ms: int
    end_ms: int
    text: str
    speaker_id: str | None
    finalized: bool
    overlap: bool
    recognizer_id: str
    provenance: str
    speaker_provenance: str = "unknown"
    # Internal evidence from the processor, outside the transcript/replay contract.
    word_attribution: WordAttribution | None = field(default=None, kw_only=True, compare=False)
    enrollment_join: bool = field(default=False, kw_only=True, compare=False)
    recognition_loss_end_ms: int = field(default=0, kw_only=True, compare=False)
    # Stream-relative observed speech edges for the private split clock.
    acoustic_span_ms: tuple[int, int] | None = field(default=None, kw_only=True, compare=False)
    # (first character, past last character, stream start ms, stream end ms)
    # for each spoken token of a qualified private recognition.
    exit_timings: tuple[tuple[int, int, int, int], ...] = field(
        default=(), kw_only=True, compare=False, repr=False
    )
    # Revalidate the originating private window at publication. Never exported or imported.
    exit_available: Callable[[], bool] | None = field(
        default=None, kw_only=True, compare=False, repr=False
    )
    # Schedule a content-free approval on the originating processor's audio clock.
    defer_exit: Callable[[Callable[[int | None], None]], None] | None = field(
        default=None, kw_only=True, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        for name in ("session_id", "utterance_id", "recognizer_id", "speaker_provenance"):
            identifier(getattr(self, name), name)
        if self.speaker_id is not None:
            identifier(self.speaker_id, "speaker_id")
        integer(self.revision, "revision", 1)
        integer(self.start_ms, "start_ms")
        integer(self.end_ms, "end_ms")
        integer(self.recognition_loss_end_ms, "recognition_loss_end_ms")
        if self.acoustic_span_ms is not None:
            span = self.acoustic_span_ms
            if (
                type(span) is not tuple
                or len(span) != 2
                or any(type(ms) is not int for ms in span)
                or not 0 <= span[0] < span[1]
            ):
                raise ContractError("invalid acoustic span")
        if self.end_ms < self.start_ms:
            raise ContractError("turn timestamps are reversed")
        if not isinstance(self.text, str) or len(self.text) > MAX_TEXT_CHARS:
            raise ContractError("invalid turn text length")
        valid_encoding = False
        try:
            self.text.encode("utf-8")
            valid_encoding = True
        except UnicodeError:
            pass
        if not valid_encoding:
            raise ContractError("turn text must be valid UTF-8")
        if type(self.finalized) is not bool or type(self.overlap) is not bool:
            raise ContractError("invalid turn flags")
        if self.provenance not in PROVENANCE:
            raise ContractError("invalid turn provenance")
        if self.speaker_provenance not in SPEAKER_PROVENANCE:
            raise ContractError("invalid speaker provenance")
        if (
            self.speaker_provenance == "diarization-utterance"
            and self.speaker_id is not None
            and not UTTERANCE_SCOPE.match(self.speaker_id)
        ):
            # Enforced at the contract so replayed or imported turns cannot merge
            # unrelated voices, or match a configured role, through a bare label.
            raise ContractError("utterance-local speaker ids must be utterance-scoped")

    @property
    def recognition_complete(self) -> bool:
        """The turn has duration and follows the last incomplete recognition window."""
        return self.recognition_loss_end_ms <= self.start_ms < self.end_ms

    @classmethod
    def from_dict(cls, raw: Any) -> Turn:
        if not isinstance(raw, dict):
            raise ContractError("turn must be an object")
        if not _INTERNAL_TURN_FIELDS.isdisjoint(raw):
            raise ContractError("unrecognized turn field")
        try:
            return cls(**raw)
        except TypeError:
            raise ContractError("missing or unrecognized turn fields") from None

    def to_dict(self) -> dict[str, Any]:
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in _INTERNAL_TURN_FIELDS
        }


@dataclass(frozen=True)
class ProviderDecision:
    label: str
    recipient: str
    confidence: float
    probabilities: dict[str, float]
    model: str
    provider_id: str
    recipient_confidence: float
    recipient_speaker_id: str | None = None
    attention_choice: str | None = None
    # The dismissal judgement (#98), present only when the question was asked: the
    # policy-applied label, the raw choice and the probability mass of the dismissing
    # options (`stop` plus `disengage`).
    dismissal: str | None = None
    dismissal_choice: str | None = None
    dismissal_confidence: float | None = None
    # True when the dismissal answer was missing or malformed and degraded to `uncertain`.
    dismissal_malformed: bool = False
    # With the answered gate on (#199): the stream time a different speaker started within
    # the reply window after this unnamed turn, or None. The event layer decides whether it
    # withholds the turn (not while the assistant's own audio was playing then).
    answered_at_ms: int | None = None

    def __post_init__(self) -> None:
        if self.label not in LABELS:
            raise ContractError("invalid attention label")
        dismissal = (self.dismissal, self.dismissal_choice, self.dismissal_confidence)
        if dismissal != (None, None, None):
            if (
                self.dismissal not in DISMISSAL_LABELS
                or self.dismissal_choice not in DISMISSAL_LABELS
            ):
                raise ContractError("invalid dismissal label")
            probability(self.dismissal_confidence)
        if self.attention_choice is not None and self.attention_choice not in LABELS:
            raise ContractError("invalid raw attention choice")
        if self.answered_at_ms is not None and (
            type(self.answered_at_ms) is not int or self.answered_at_ms < 0
        ):
            raise ContractError("invalid answered time")
        identifier(self.recipient, "recipient")
        identifier(self.model, "model")
        identifier(self.provider_id, "provider_id")
        if self.recipient_speaker_id is not None:
            identifier(self.recipient_speaker_id, "recipient_speaker_id")
        probability(self.confidence)
        probability(self.recipient_confidence)
        if set(self.probabilities) != LABELS:
            raise ContractError("invalid attention probability options")
        if abs(sum(probability(p) for p in self.probabilities.values()) - 1) > 1e-5:
            raise ContractError("attention probabilities do not sum to one")


@dataclass(frozen=True)
class DecisionEvent:
    turn: Turn
    decision: ProviderDecision
    decision_revision: int
    provider_ms: float
    total_ms: float

    def public_dict(self, *, include_text: bool = False) -> dict[str, Any]:
        # IDs and speaker labels can encode private metadata. Output them only with text consent.
        result: dict[str, Any] = {
            "label": self.decision.label,
            "attention_choice": self.decision.attention_choice or self.decision.label,
            "policy_abstained": self.decision.label
            != (self.decision.attention_choice or self.decision.label),
            "recipient_kind": (
                "known_speaker"
                if self.decision.recipient.startswith("speaker_")
                else self.decision.recipient
            ),
            "confidence": self.decision.confidence,
            "recipient_confidence": self.decision.recipient_confidence,
            "probabilities": self.decision.probabilities,
            "model": self.decision.model,
            "provider": self.decision.provider_id,
            "revision": self.decision_revision,
            "start_ms": self.turn.start_ms,
            "end_ms": self.turn.end_ms,
            "speaker_known": self.turn.speaker_id is not None,
            "overlap": self.turn.overlap,
            "provenance": self.turn.provenance,
            "provider_ms": round(self.provider_ms, 3),
            "total_ms": round(self.total_ms, 3),
        }
        if self.decision.dismissal is not None:
            # Present only when the dismissal question was asked (#98).
            result["dismissal"] = self.decision.dismissal
            result["dismissal_confidence"] = self.decision.dismissal_confidence
        if include_text:
            result["turn"] = self.turn.to_dict()
            result["recipient"] = self.decision.recipient
            result["recipient_speaker_id"] = self.decision.recipient_speaker_id
        return result
