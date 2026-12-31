"""Versioned bounded speech events; no routing, replies, or application actions."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import re
import unicodedata
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import RLock
from time import monotonic

from rightyo.addressedness import (
    LINE_BREAKS,
    answer_shaped,
    dismissal_shaped,
    follow_up_cued,
    guest_address_tail,
    mentions_name,
    ordinary_control_word_request,
    possible_aside,
    question_shaped,
    spoken_reply_cue,
)
from rightyo.contracts import (
    DISMISSING,
    Acknowledgement,
    Addressing,
    ContractError,
    Conversation,
    DecisionEvent,
    Dismissal,
    SpeakerPriority,
    Turn,
    WordAttribution,
    formed_request_text,
    identifier,
    integer,
    name_key,
    speaker_role,
)
from rightyo.live_speaker_id import BYTES_PER_MS, PresenceBinding, PresenceScore
from rightyo.memory import TranscriptMemory
from rightyo.providers import ConfiguredPriorityProvider, ProviderError
from rightyo.request_outcomes import TERMINAL, OutcomeApplied
from rightyo.request_outcomes import validate as validate_request_outcome
from rightyo.self_voice import MAX_SPANS, SelfVoice

MAX_EVENT_BYTES = 1200000
# #326: the reported uncued asides scored 0.69 and 0.51. Limit the opt-in
# aside check to that weak evidence band; the configured follow-up floor is separate.
ASIDE_CUE_BELOW_ATTEND = 0.70
# The duck-mode control version advertised on `started` (hailing-station #735). Version 2
# is privacy mode, which keeps nothing; version 3 (S-8) also acks every `{"duck": true}`
# line it applies with a `privacy` `on` event, and a host enters privacy only for 3+.
DUCK_VERSION = 3
# Diagnostic precedence and summary order (hailing-station #946 step 0).
EXIT_REFUSAL_REASONS = (
    "inferred",
    "no_owner_check",
    "playback",
    "unlabelled",
    "unbound",
    "not_owner",
    "error",
    "voice_below_threshold",
    "voice_unavailable",
)
# Privacy mode's local phrases (hailing-station #735 S-1), as filler-free word tuples. The
# exit needs a configured name and the owner; the status works for anyone, named or not;
# the entry is the host's (S-2) and is only released as a whole turn here.
PRIVACY_EXIT = (
    ("i'm", "back"),
    ("i", "am", "back"),
    ("start", "listening"),
    ("privacy", "off"),
    ("privacy", "mode", "off"),
)
PRIVACY_EXIT_FILLER = frozenset({"um", "uh", "ok", "okay", "hey", "so", "please", "well"})
PRIVACY_EXIT_TRAILING = frozenset({"now", "please", "again"})
PRIVACY_STATUS = (
    ("what", "mode", "am", "i", "in"),
    ("are", "you", "recording"),
    ("are", "you", "listening"),
)
# Privacy entry is intentional-only, as the host's rule (S-2): one of these phrases as the
# whole turn, after an optional leading name or address, with only `PRIVACY_EDGE` words
# before and after it. Never mid-sentence, with a trailing object, or as a question.
PRIVACY_ENTRY = frozenset(
    {
        ("stop", "recording"),
        ("stop", "the", "recording"),
        ("stop", "all", "recording"),
        ("stop", "the", "recordings"),
        ("stop", "listening"),
        ("privacy", "mode"),
        ("go", "private"),
    }
)
PRIVACY_EDGE = frozenset({"please", "okay", "ok", "now", "um", "uh", "so", "thanks"})
# A turn that may be a privacy entry anywhere it is judged, the host's wider grammar
# included (hailing-station #735): it says "privacy" or "private", or "stop" with
# "recording" or "listening". Only these turns get the entry voice check
# (`role_source: "voiceprint_label"`), so ordinary turns never wait on it.
PRIVACY_ENTRY_WORDS = frozenset({"privacy", "private"})
PRIVACY_STOPPED = frozenset({"recording", "recordings", "listening"})
# Words that may open an address before the name ("hey Jarvis, privacy mode").
PRIVACY_ADDRESS = frozenset({"hey"})
# The older, wider filler set for status matching.
PRIVACY_FILLER = frozenset(
    {
        "um",
        "umm",
        "uh",
        "uhm",
        "er",
        "erm",
        "ah",
        "hmm",
        "mm",
        "oh",
        "ok",
        "okay",
        "so",
        "hey",
        "well",
        "please",
    }
)
# A lone name fragment ("Jarvis,") and an exit said this soon after it are one named exit.
PRIVACY_SPLIT_NAME_MS = 4000
PRIVACY_EXIT_FEEDBACK_SECONDS = 10
# Recent matched private turn IDs and their end times, outside the 1,000-turn budget.
MAX_PRIVATE_SEEN = 64
# Duck-mode spans remembered per session; beyond this many the oldest two are merged into
# one, which can only make more turns count as heard in duck mode. They are never pruned by
# retention: a held or joined turn can start well before the retention cutoff it ends after.
MAX_DUCK_SPANS = 64
# How long a reply reported as playing can keep a conversation engaged when its end is
# never reported (#124).
MAX_REPLY_HOLD_MS = 180000
# How long after a conversation lapsed by timeout a spoken reply can still revive it (#158).
REVIVE_WINDOW_MS = 600_000
MAX_QUEUE_BYTES = 4194304
MAX_PENDING_BYTES = 1048576
# The context a role provider sees when a speaker first appears.
ROLE_CONTEXT_TURNS = 8
# What a host should do on a `dismiss` (#98), by kind. A late withdrawal of a request
# whose decision was still pending names only `pending_request`.
DISMISS_SCOPES = {
    "stop": ["playback", "pending_request"],
    "disengage": ["playback", "pending_request", "engagement"],
}
# Delivered requests a later dismissal can still withdraw; the oldest is dropped beyond.
MAX_WITHDRAWABLE = 32
# Speakers whose last explicit conversation end is remembered (#167).
MAX_ENDED_SPEAKERS = 64
# The assistant's own playback remembered for the answered gate (#199), and how close to it
# another speaker's start still counts as its echo rather than a person.
MAX_PLAYBACKS = 8
PLAYBACK_MARGIN_MS = 300
# A request of at most this many words, without a name, starting this soon after the latest
# one ended, by the same or an unidentified speaker, is a tag on it ("right?"), so the latest
# request in a decision's context stays the one it tags (#199).
TAG_MAX_WORDS = 2
TAG_MS = 10_000
# A bound guest's display name on a `transcript` event (hailing-station #434): the bound
# HailProtocol's `AmbientOverheard.name` accepts, in Unicode scalars, and the categories it
# refuses (control, format, surrogate, private use, unassigned, line/paragraph separator).
MAX_SPEAKER_NAME_SCALARS = 64
REFUSED_NAME_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})
# Owner-voice status (rightyo#164): the default and allowed seconds of scored speech before
# an enrolled owner never bound counts as "not recognised on this input".
DEFAULT_OWNER_VOICE_THRESHOLD_S = 20
MIN_OWNER_VOICE_THRESHOLD_S = 5
MAX_OWNER_VOICE_THRESHOLD_S = 600
# Whole temporal tails after the optional "the" are not handoff task objects (#268).
HANDOFF_TEMPORAL_TAILS = frozenset(
    {
        "day",
        "today",
        "tonight",
        "night",
        "now",
        "moment",
        "time being",
        "week",
        "this week",
        "weekend",
        "morning",
        "this morning",
        "afternoon",
        "this afternoon",
        "evening",
        "this evening",
        "year",
    }
)
# Closed-class/courtesy words alone cannot supply a handoff task object (#268).
HANDOFF_FUNCTION_WORDS = frozenset(
    "a an the this that these those i me my mine myself we us our ours ourselves "
    "you your yours yourself yourselves he him his himself she her hers herself "
    "it its itself they them their theirs themselves who whom whose which what "
    "whatever whichever whoever whomever all any anybody anyone anything both each "
    "either everybody everyone everything few many most much neither nobody none "
    "noone nothing one other others several some somebody someone something such "
    "am is are was were be being been do does did have has had can could may might "
    "must shall should will would ought need dare and as because but if nor or so "
    "than though unless until when whenever where wherever whether while why how "
    "about above across after against along among around at before behind below "
    "beneath beside besides between beyond by despite down during except for from "
    "in inside into like near of off on onto out outside over past since through "
    "throughout till to toward towards under underneath unlike up upon via with "
    "within without not no yes only also even just still yet already again very "
    "too quite rather then there here now please thanks that's don't doesn't "
    "didn't isn't aren't wasn't weren't haven't hasn't hadn't can't couldn't "
    "won't wouldn't shouldn't mustn't i'm you're he's she's it's we're they're".split()
)


@dataclass
class _PendingOwner:
    identity: str
    start_ms: int
    end_ms: int
    lost_overlap: bool
    answer: tuple[str, int, bool] | None = None


class _SpokenReplyEvidence:
    """Playback on the received-audio clock and pending turns' owner bindings (#326)."""

    def __init__(self):
        self.pending_owners = {}
        # Unscoped playback has no request ID. Only a marked question can distinguish
        # a completed reply from an acknowledgement. Bounded by the session turn limit.
        self.legacy_pending = set()
        self.last_delivered = None
        # One legacy channel plus at most one open clip per request (1,000 turns/session).
        self.playing = {}
        self.closed = deque(maxlen=MAX_PLAYBACKS)
        self.forgotten_until = 0

    def accept_owner(self, identity, turn, engaged):
        pending = _PendingOwner(
            identity, turn.start_ms, turn.end_ms, turn.start_ms < self.forgotten_until
        )
        if engaged is not None:
            for at, asked in reversed(engaged.get("spoken_answers", ())):
                if at <= turn.start_ms:
                    if asked is not None:
                        pending.answer = (engaged["request_id"], at, asked)
                    break
        self.pending_owners[turn.utterance_id] = pending

    def note_answer(self, engaged, at, asked):
        """Record a spoken answer or its invalidation at this audio edge."""
        history = engaged.get("spoken_answers")
        if asked is None and (not history or history[-1][1] is None):
            return
        if history is None:
            history = engaged["spoken_answers"] = deque(maxlen=MAX_PLAYBACKS)
        history.append((at, asked))
        for pending in self.pending_owners.values():
            if at <= pending.start_ms:
                pending.answer = (engaged["request_id"], at, asked) if asked is not None else None

    def report(self, phase, scope, at, request):
        """Return the request at clip start, or the inferred owner of an end-only edge."""
        started_for = request
        prior = self.playing.pop(scope, None)
        start = at
        if prior is not None:
            start, started_for = prior
        # [at, at] for an end without a start vetoes only turns straddling that edge.
        if start < at or phase == "ended":
            if len(self.closed) == self.closed.maxlen:
                left, right = self.closed[0]
                self.forgotten_until = max(self.forgotten_until, right)
                # A pending decision keeps the actual overlap. Only a newly arriving
                # transcript needs the conservative boundary for forgotten spans.
                for pending in self.pending_owners.values():
                    if left < pending.end_ms and pending.start_ms < right:
                        pending.lost_overlap = True
            self.closed.append((start, at))
        if phase == "started":
            self.playing[scope] = (at, request)
        return started_for

    def overlaps(self, turn, pending):
        return (
            pending.lost_overlap
            or any(start < turn.end_ms for start, _ in self.playing.values())
            or any(start < turn.end_ms and turn.start_ms < end for start, end in self.closed)
        )


class OwnerVoice:
    """Owner-voice status events (rightyo#164); absent means off and nothing changes.

    With it, a session whose role provider reports owner-voice evidence advertises
    `owner_voice: {"threshold_s": N}` in `started` and may emit `owner_voice` events:
    `unrecognized` once, after at least `threshold_s` seconds of speech were scored by live
    identification while an enrolled owner voiceprint was compared and no label bound to
    it; then `recognized` once, if an owner binding follows. Never scores, ids or names.
    """

    __slots__ = ("threshold_s",)

    def __init__(self, threshold_s=DEFAULT_OWNER_VOICE_THRESHOLD_S):
        integer(threshold_s, "owner voice threshold", MIN_OWNER_VOICE_THRESHOLD_S)
        if threshold_s > MAX_OWNER_VOICE_THRESHOLD_S:
            raise ContractError("invalid owner voice threshold")
        self.threshold_s = threshold_s

    def to_dict(self):
        return {"threshold_s": self.threshold_s}


def speaker_name(value):
    """`value` when it is a display name a host may show, else None (never raises).

    1 to 64 Unicode scalars, no control, format or line-breaking characters, and no
    leading or trailing whitespace.
    """
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= MAX_SPEAKER_NAME_SCALARS
        or value != value.strip()
        or any(unicodedata.category(char) in REFUSED_NAME_CATEGORIES for char in value)
    ):
        return None
    return value


def _privacy_words(text, filler=PRIVACY_FILLER):
    """`text` as lowercase words of letters, digits and apostrophes, with `filler` dropped.

    Digits are kept: a configured name may hold them ("R2D2"), and a number in a turn is
    a word of its own, never silently removed from around a phrase.
    """
    cleaned = "".join(c if c.isalnum() or c == "'" else " " for c in text.replace("\u2019", "'"))
    return [word for word in cleaned.lower().split() if word not in filler]


def _filler_for(addressing):
    """The filler dropped before matching, less any word of a configured name or variant: a
    name such as "Okay" or "Hey" is still a name, so its owner keeps the way back in."""
    if addressing is None:
        return PRIVACY_FILLER
    named = {
        word
        for name in addressing.names
        for spelling in (name, *addressing.spellings(name))
        for word in _privacy_words(spelling, ())
    }
    return PRIVACY_FILLER - named


def _matched_words(words, addressing):
    """Privacy words with filler dropped, except where a filler word is part of a
    configured name or variant matched at that place (round 18): "please" stays in "Please
    Jarvis, I'm back", but is still filler in "Jarvis, please, I'm back"."""
    filler = _filler_for(addressing)
    words = [word for word in words if word not in filler]
    if filler == PRIVACY_FILLER:
        return words
    named = set()
    for at in range(len(words)):
        for width in range(1, min(3, len(words) - at) + 1):
            if addressing.name_for(" ".join(words[at : at + width])) is not None:
                named.update(range(at, at + width))
    return [word for at, word in enumerate(words) if word not in PRIVACY_FILLER or at in named]


def _negated(words, at):
    """Whether "don't" or "do not" comes in the three words before `at`."""
    before = words[max(0, at - 3) : at]
    return any(
        word in {"don't", "dont"} or (word == "do" and before[index + 1 : index + 2] == ["not"])
        for index, word in enumerate(before)
    )


def _phrase_at(words, at, phrases):
    return any(tuple(words[at : at + len(phrase)]) == phrase for phrase in phrases)


def _phrase_in(words, phrases):
    """Whether one of `phrases` appears anywhere in `words`, not negated."""
    return any(
        _phrase_at(words, at, phrases) and not _negated(words, at) for at in range(len(words))
    )


def _exit_matches(text, addressing, *, open_name, split_join=""):
    """Parse the exit and both split fragments without discarding unknown words."""
    # Apply the same grammar to both ellipsis spellings, then map the matched spans
    # back to the transcript offsets used for audio selection.
    offsets = None
    if "…" in text:
        offsets = []
        for index, char in enumerate(text):
            offsets.extend([index] * (3 if char == "…" else 1))
        offsets.append(len(text))
        text = text.replace("…", "...")

    # Keep character offsets for sentence breaks and the vocative's question exemption.
    # Only whitespace and punctuation separate words. Marks, format characters and
    # unfamiliar symbols survive as literal input that must match the grammar.
    spellings = {
        spelling
        for name in (addressing.names if addressing else ())
        for spelling in (name, *addressing.spellings(name))
    }
    source = text.replace("’", "'")
    dotted = sorted((s for s in spellings if "." in s), key=len, reverse=True)
    if dotted:
        # Keep literal intra-name periods inside the address token. An apostrophe
        # preserves its source offset and is already ignored in the name key.
        pattern = "|".join(map(re.escape, dotted))
        source = re.sub(
            rf"(?<!\w)(?:{pattern})(?!\w)", lambda m: m[0].replace(".", "'"), source, flags=re.I
        )
    cleaned = "".join(
        " " if c != "'" and unicodedata.category(c).startswith("P") else c for c in source
    )
    tokens = list(re.finditer(r"\S+", cleaned))
    words = [token.group().lower() for token in tokens]
    name_keys = {name_key(spelling) for spelling in spellings}
    # Retain the source sentence of each word through phrase and name matching.
    boundaries = ".!?;" + LINE_BREAKS
    sentences = []
    sentence = 0
    for at, token in enumerate(tokens):
        if at:
            for i in range(tokens[at - 1].end(), token.start()):
                if source[i] in boundaries:
                    sentence = i + 1
        sentences.append(sentence)

    def addressed(end, sentence_end, phrase_sentence=None):
        # A name of at most three words must consume the last non-filler before
        # the phrase. Try filler words as names too (including configured variants).
        last = max((i for i in range(end) if words[i] not in PRIVACY_EXIT_FILLER), default=-1)
        head = True
        for at in range(end):
            sentence = sentences[at]
            if at and sentence != sentences[at - 1]:
                head = True
            if head and at + 3 > last and (phrase_sentence is None or sentence == phrase_sentence):
                for stop in range(max(at + 1, last + 1), min(end, at + 3) + 1):
                    key = "".join(words[at:stop]).casefold().replace("'", "")
                    if key not in name_keys or sentences[stop - 1] != sentence:
                        continue
                    # At a sentence head only the approved fillers can precede
                    # the address, which also excludes any in-sentence negation.
                    if not question_shaped(
                        text[sentence:sentence_end], address_end=tokens[stop - 1].end() - sentence
                    ):
                        return tokens[at].start(), tokens[stop - 1].end()
            head = head and words[at] in PRIVACY_EXIT_FILLER
        return None

    matches = {}
    name = addressed(len(words), len(text), sentences[-1]) if words else None
    if name is not None:
        # A terminal period can classify a standalone name for other callers.
        # Arming a split requires the sentence to remain open at the join.
        after = source[name[1] : len(source) if open_name else tokens[-1].end()]
        if not any(ch in boundaries for ch in after) or (
            source[tokens[-1].end() :].strip(" \t") == "..."
            and not any(ch in boundaries for ch in source[name[1] : tokens[-1].end()])
        ):
            matches["name"] = (name,)
    end = len(words)
    while end and words[end - 1] in PRIVACY_EXIT_TRAILING:
        end -= 1
    for phrase in PRIVACY_EXIT:
        start = end - len(phrase)
        if start < 0 or tuple(words[start:end]) != phrase or sentences[start] != sentences[end - 1]:
            continue
        sentence_end = next((s for s in sentences[end:] if s != sentences[end - 1]), len(text))
        phrase_sentence = sentences[start]
        if start and text[tokens[start - 1].end() : tokens[start].start()].strip(" \t") == "...":
            # The existing vocative grammar allows a three-dot hesitation before
            # the phrase. Internal name/phrase breaks above retain their meaning.
            phrase_sentence = sentences[start - 1]
        address = addressed(start, sentence_end, phrase_sentence)
        prefix = source[: tokens[start].start()]
        if split_join in ("...", "…"):
            joins = not prefix.strip(" \t")
        else:
            filler_end = tokens[start - 1].end() if start else 0
            joins = not any(ch in boundaries for ch in prefix) or (
                (not split_join or start > 0)
                and prefix[filler_end:].strip(" \t") == "..."
                and not any(ch in boundaries for ch in prefix[:filler_end])
            )
        phrase_span = (tokens[start].start(), tokens[end - 1].end())
        if address is not None:
            matches["exit"] = (address, phrase_span)
        elif (
            joins
            and all(w in PRIVACY_EXIT_FILLER for w in words[:start])
            and not question_shaped(text[:sentence_end])
        ):
            matches["rest"] = (phrase_span,)
        break
    if offsets is not None:
        return {
            kind: tuple((offsets[left], offsets[right]) for left, right in spans)
            for kind, spans in matches.items()
        }
    return matches


def privacy_phrase(text, addressing, *, recognition_complete=True, open_name=False, split_join=""):
    """Classify local privacy phrases. Exit evidence requires complete recognition,
    a statement and a sentence-initial address (or two whole split fragments).
    Status and standalone entry retain their own grammars.
    """
    unfiltered = _privacy_words(text, ())
    words = _matched_words(unfiltered, addressing)
    kinds = (
        set(_exit_matches(text, addressing, open_name=open_name, split_join=split_join))
        if recognition_complete
        else set()
    )
    if _phrase_in(words, PRIVACY_STATUS):
        kinds.add("status")
    if not text.rstrip().endswith("?") and _standalone_entry(unfiltered, addressing):
        kinds.add("entry")
    return frozenset(kinds)


def _completes_split(turn, name_end):
    """Both fragments must follow the last ASR loss, even if it emitted no turn."""
    onset = turn.acoustic_span_ms[0] if turn.acoustic_span_ms else turn.start_ms
    return (
        name_end is not None
        and name_end >= turn.recognition_loss_end_ms
        and 0 <= onset - name_end <= PRIVACY_SPLIT_NAME_MS
    )


def _entry_shaped(text):
    """Whether `text` may be a privacy entry, by its words alone (`PRIVACY_ENTRY_WORDS`).
    Nothing is kept: the words exist only inside this call."""
    words = set(re.findall(r"[a-z]+", str(text).lower()))
    return bool(words & PRIVACY_ENTRY_WORDS) or ("stop" in words and bool(words & PRIVACY_STOPPED))


def _standalone_entry(words, addressing):
    """Whether `words` (filler kept) are an entry phrase as the whole turn: edge words, an
    optional address and name, edge words, the phrase, then only edge words."""

    def edges(at):
        while at < len(words) and words[at] in PRIVACY_EDGE:
            at += 1
        return at

    at = edges(0)
    starts = {at}
    if addressing is not None:
        named = at + 1 if at < len(words) and words[at] in PRIVACY_ADDRESS else at
        for width in range(1, 4):
            if named + width <= len(words) and (
                addressing.name_for(" ".join(words[named : named + width])) is not None
            ):
                starts.add(edges(named + width))
    for start in starts:
        for phrase in PRIVACY_ENTRY:
            end = start + len(phrase)
            if tuple(words[start:end]) == phrase and all(w in PRIVACY_EDGE for w in words[end:]):
                return True
    return False


def _starts_named(text, addressing):
    """Whether a turn opens with our name or variant (#735), after only the leading
    edge words and optional address allowed by privacy entry. Never a mid-sentence name.
    """
    return _starts_named_end(text, addressing) is not None


def _starts_named_end(text, addressing):
    """Earliest end of an opening name, in original text offsets (#292)."""
    return min((end for _, end in _opening_names(text, addressing)), default=None)


def _opening_names(text, addressing):
    """Yield opening name spans before lower/casefold can expand Unicode characters."""
    if addressing is None:
        return
    cleaned = "".join(c if c.isalnum() or c == "'" else " " for c in text.replace("\u2019", "'"))
    tokens = list(re.finditer(r"\S+", cleaned))
    words = [token.group().lower() for token in tokens]
    at = 0
    starts = {at}
    while at < len(words) and words[at] in PRIVACY_EDGE:
        at += 1
        starts.add(at)
    # Try before dropping an edge word too: a configured name may itself be "Okay".
    starts |= {at + 1 for at in starts if at < len(words) and words[at] in PRIVACY_ADDRESS}

    def key(value):
        return "".join(char for char in value if char.isalnum()).casefold()

    named_keys = {
        key(spelling)
        for name in addressing.names
        for spelling in (name, *addressing.spellings(name))
    }
    named_keys.discard("")
    if not named_keys:
        return
    # A name may be split anywhere ("Righty O"), so each character can be a word.
    # Drop apostrophe-only words after locating starts; they add no name characters.
    word_keys = [key(word) for word in words]
    starts = {sum(bool(word) for word in word_keys[:at]) for at in starts}
    tokens = [token for token, word in zip(tokens, word_keys) if word]
    words = [word for word in word_keys if word]
    max_width = max(map(len, named_keys))
    for at in starts:
        for width in range(1, min(max_width, len(words) - at) + 1):
            if "".join(words[at : at + width]) in named_keys:
                yield tokens[at].start(), tokens[at + width - 1].end()


def _named_handoff(text, addressing):
    """Veto only the whole named `all/it for you for/on/about <task>` form (#268)."""
    if addressing is None:
        return False
    text = " ".join(text.casefold().replace("\u2019", "'").split())
    name, comma, body = text.partition(",")
    if not comma or addressing.name_for(name.strip()) is None:
        return False
    # Fixed exclusions anywhere, including inside the task or the addressed name.
    # Keep compounds intact: a stop-loss report does not contain a stop command.
    left, right = r"(?<![\w-])", r"(?![\w-])"
    if re.search(
        left + r"(?:stop (?:speaking|talking|reading|listening)|quit|be quiet|shut up|"
        r"go away|hang up|never mind|that's enough|leave it|leave me alone|end the call|"
        r"we're done(?: here)?|call it a day|take it easy|take care|write me off|"
        r"catch you later|check you later|talk later|see you|bye|goodbye|good night)" + right,
        text,
    ):
        return False
    clauses = re.split(r"[,\.?!;]|\b(?:and|then)\b", text)
    if any(re.fullmatch(r"\s*(?:please\s+)?stop(?:\s+(?:please|thanks))?\s*", c) for c in clauses):
        return False
    word = r"[^\W_]+(?:[-'][^\W_]+)*"
    match = re.fullmatch(
        r"\s*(?:that's all|that is all|that's it) for you (?:for|on|about) "
        r"(?:the )?(?P<task>" + word + r"(?: " + word + r")*?)"
        r"(?:,? (?:please|thanks))?",
        body,
    )
    # A whole temporal tail, courtesy words or function words alone are not a task object.
    if match is None or match["task"] in HANDOFF_TEMPORAL_TAILS:
        return False
    return any(
        word not in HANDOFF_FUNCTION_WORDS and any(c.isalpha() for c in word)
        for word in match["task"].split()
    )


def _control_word_task(text, addressing, stop_rules, conversation):
    """Match the whole task, with at most one exact configured vocative."""
    if any(char in text for char in LINE_BREAKS):
        return False

    def is_control(phrase):
        return stop_rules.is_stop_phrase(phrase) or (
            conversation is not None and conversation.is_closing(phrase)
        )

    if is_control(text):
        return False
    if addressing is not None:
        # Names can contain punctuation. Compare the original prefix using only casefold.
        prefix = re.match(r"([^,:]+)[,:]", text)
        if prefix is not None:
            name = prefix[1]
            if any(
                name.casefold() == spelling.casefold()
                for canonical in addressing.names
                for spelling in (canonical, *addressing.spellings(canonical))
            ):
                if is_control(name) or dismissal_shaped(name):
                    return False
                text = text[prefix.end() :]
                if is_control(text):
                    return False
    # Only the task matcher normalizes apostrophes and whitespace.
    return ordinary_control_word_request(text)


def _role_state(record):
    """The bounded fields a role provider needs; session/source identifiers are omitted."""
    state = {name: record[name] for name in ("text", "speaker_id", "start_ms", "end_ms", "overlap")}
    if "role" in record:
        state["role"] = record["role"]
    return state


def _with_role(turn, role):
    record = turn.to_dict()
    if role is not None:
        record["role"] = role
    return record


def _unlabelled(record):
    """#242 round 25: a record heard before the speakers were forgotten (#735 S-1), as what is
    derived from it after the forget sees it: no speaker label, which may now name someone
    else, and no owner or trusted role, which only that label gave."""
    record = {**record, "speaker_id": None}
    if record.get("role") in {"owner", "trusted"}:
        record["role"] = "unknown"
    return record


def encode_json(payload):
    """The ASCII-safe JSON representation shared by wire output and byte budgets."""
    return json.dumps(payload, ensure_ascii=True, allow_nan=False)


def _speech_summary(value):
    """A validated, detached copy of the advertised speech backends, or None."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"transcriber", "diarizer"}:
        raise ContractError("invalid speech backend summary")
    summary = {}
    for stage, entry in value.items():
        if not isinstance(entry, dict) or set(entry) != {"kind", "id"}:
            raise ContractError("invalid speech backend summary")
        identifier(entry["kind"], f"{stage} kind")
        identifier(entry["id"], f"{stage} id")
        summary[stage] = {"kind": entry["kind"], "id": entry["id"]}
    return summary


def _audio_input(value):
    """A detached copy of the advertised host-supplied audio input format."""
    expected = {"source": "stdin", "encoding": "s16le", "sample_rate": 16000, "channels": 1}
    if value != expected:
        raise ContractError("invalid audio input summary")
    return dict(expected)


@dataclass
class _PresenceCandidate:
    utterance_id: str
    end_ms: int
    label: str
    binding: PresenceBinding | None
    score: PresenceScore = "pending"


@dataclass(frozen=True)
class _VoiceChecks:
    """One turn's checks, valid only in the publisher/identity generation sampled."""

    turn: Turn
    inferred: bool
    generation: int
    speaker_epoch: int | None
    split: int | None
    exit: tuple[bool, str | None] = (False, "voice_unavailable")
    exit_origin: str | None = None
    exit_feedback_eligible: bool = False  # carried only with an accepted split name
    defer_verification: bool = False
    binding: tuple | None = None
    entry: bool = False


@dataclass
class _DeferredPrivateExit:
    checks: _VoiceChecks
    privacy_span: list[int | None]
    status: bool
    join: str | None
    name: _VoiceChecks | None
    emission_clock: Callable[[], int] | None
    playback_excluded: bool = False


@dataclass
class _LegacyRequest:
    end_ms: int
    guest: bool
    awaiting: str  # ack_end, answer_start, or answer_end

    def completed_by(self, phase):
        if self.awaiting == "ack_end" and phase == "ended":
            self.awaiting = "answer_start"
        elif self.awaiting == "answer_start" and phase == "started":
            self.awaiting = "answer_end"
        elif self.awaiting == "answer_end" and phase == "ended":
            return True
        return False


class SpeechEvents:
    """Local v1 producer. Frozen request context never observes later turns.

    Consumers still need their own stale-session and once-only dispatch policy.
    Overflow fails closed rather than silently losing a request. Cancellation
    releases pending plaintext; a normal end preserves already queued delivery.
    """

    _publish_standing_diagnostics = True  # Suppressed only by differential tests.
    _score_unlabelled = True  # Private differential-test switch.

    def __init__(
        self,
        *,
        retention_ms=300000,
        max_pending=128,
        report=None,
        retain_transcripts=True,
        duck_control=True,
        meeting_control=True,
        request_control=False,
    ):
        if type(retain_transcripts) is not bool:
            raise ContractError("invalid transcript retention setting")
        if type(duck_control) is not bool:
            raise ContractError("invalid duck control setting")
        if type(meeting_control) is not bool:
            raise ContractError("invalid meeting control setting")
        # Whether this publisher's host control channel takes `{"duck": ...}` lines
        # (hailing-station #735): false for a coaching listener, whose control descriptor
        # carries only coaching records, so a live controller never advertises duck mode.
        self.duck_control = duck_control
        # Ordinary meeting controls are independent of privacy's speech-backend limits.
        self.meeting_control = meeting_control
        if type(request_control) is not bool:
            raise ContractError("invalid request control setting")
        self.request_control = request_control
        self.self_voice = None
        self._request_outcomes = {}
        self._request_outcome_ends = {}
        self._scoped_replies = False
        self._retain_transcripts = retain_transcripts
        # At least five: one open request plus the owner's transcript, attention and
        # request, with a terminal slot, so the static and dynamic override bounds agree.
        integer(max_pending, "max_pending", 5)
        if max_pending > 128:
            raise ContractError("invalid event queue budget")
        self.retention_ms = retention_ms
        self.max_pending = max_pending
        # Optional content-free diagnostics (labels and numbers only, never text or ids).
        self._report = report
        self._acknowledgement = None
        # Open non-owner requests are bounded below the queue capacity, with headroom for
        # the owner's transcript, attention and request, so one owner decision's burst of
        # overrides can never overflow the queue; exceeding the bound fails closed.
        self.max_open = max_pending - 4
        self._lock = RLock()
        self._voice_generation = 0
        self._memory = TranscriptMemory(retention_ms=retention_ms)
        self._session = None
        self._sequence = self._now = 0
        self._active = False
        self._terminal = False
        self._attention_enabled = True
        self._sessions = set()
        self._queue = deque()
        self._queue_bytes = 0
        self._pending = {}
        self._pending_guest_bindings = {}
        self._pending_voiceprints = {}
        self.unlabelled_scorer = None  # Attached to the current live worker, if provisioned.
        self._pending_bytes = 0
        self._seen = {}
        self._decided = set()
        # Speaker roles are fixed per speaker when first emitted; open requests are the
        # emitted non-owner requests an owner's attended turn or stop phrase supersedes.
        self._priority = None
        self._roles = {}
        # Live identification roles (#137 step 4b): resolved per turn from the provider's
        # current bindings instead of fixed per speaker, with enrolled precedence.
        self._per_turn = False
        # Turns whose speaker label was partly inferred (edge attribution or tail join):
        # they keep their role for attention and precedence, never for owner authority.
        # Utterance id -> turn end, pruned by retention like the other per-turn state.
        self._inferred = {}
        self._diarized_heads = {}
        self._open = {}
        # Pending non-owner turns an owner superseded before their decisions arrived,
        # mapped to the owner's utterance: their late decisions never emit a request.
        self._superseded = {}
        # Per speaker key, the end of their latest direct (non-follow-up) request: the one
        # appendix it may take (#199) is measured from here, and taking it clears the entry.
        self._appendix_from = {}
        # (end_ms, text, utterance_id, speaker_id) of the latest request formed this session,
        # or None, also after a dismissal or an explicit end (#199).
        self.last_request = None
        # Unanswered legacy requests under the ambient policy, bounded by retention.
        # Supersession retires host authority, but late playback can still arrive.
        self._legacy_requests = {}
        self._legacy_playback_request = None
        self._last_request_was_guest = False
        self._legacy_echo_only = False
        # Recent [start, end] stream times of the assistant's own playback (end None while
        # it plays), as the host reports them (#124); bounded.
        self._playbacks = deque(maxlen=MAX_PLAYBACKS)
        self._playback_scopes = {}
        self._playback_veto_through = -1
        self._spoken_replies = None
        # Eligible voice times, labels and entry-time timeline bindings (#283, #307). The
        # session accepts at most 1,000 turns, so this cannot discard qualifying history.
        self._cue_voices = deque(maxlen=1000)
        self._pending_presence: dict[str, _PresenceCandidate] = {}
        self._presence_checks: dict[str, list[_PresenceCandidate]] = {}
        # Stream time the latest reply ended with a question to the owner (#199), or None;
        # cleared when the next reply starts.
        self._asked_at = None
        # Stream time the assistant began replying to the latest request (#213), or None;
        # cleared with the question, but a later reply to the same request keeps it.
        self._replied_at = None
        # "off" without a provider, "ready" with one, "unavailable" after a hosted role
        # question failed, or "rejected" after a provider contract violation; either
        # degrades roles to configured/unknown for the rest of the session.
        self.role_status = "off"
        self._degraded_turn = None
        # Optional request forming renders a convenience string beside the raw turns;
        # off by default, and the raw turn/context are unchanged either way.
        self._former = None
        self._addressing = None
        # Bound guests' display names on transcripts (hailing-station #434), off by default.
        self._names = False
        # Other agents' names (#161): a turn naming one, and not this assistant, is never ours.
        self._other_agents = None
        # Media mode (hailing-station #551), set by the host while the owner watches TV or
        # videos: only the owner's voice naming this assistant attends, and no follow-ups.
        self._media = False
        # Turns accepted while media mode was on (utterance id -> turn end, pruned by
        # retention): the mode each pending turn is decided under (see `_media_for`).
        self._media_turns = {}
        # hailing-station#735 meeting mode (#227): independent of media and privacy,
        # with the same acceptance-time snapshot and retention as media.
        self._meeting = False
        self._meeting_turns = {}
        # Frozen settled presence and pending-only restrictions: id -> turn end.
        self._others_turns = {}
        self._pending_others_turns = {}
        # Privacy mode (internally duck, v3; hailing-station #735 S-1), set by the host: a
        # turn heard while it is on is never emitted, decided or kept, and is matched only
        # for the local exit and status phrases (see `duck`). Like media mode it outlasts
        # sessions.
        self._duck = False
        self.capture_epoch = object()
        self._voiceprint_masks = []  # Exact stream byte ranges, including capture backlog.
        # The stream time the enrolled owner's lone name fragment ended, heard while privacy
        # was on (a split exit), its verification generation and join punctuation. Cleared by every
        # other turn, private or not, and whenever the mode changes.
        self._private_name_end = None
        self._private_name_checks = None
        self._private_name_join = ""
        self._deferred_private_exit: _DeferredPrivateExit | None = None
        self._private_seen = {}
        self._private_seen_through = -1
        self._last_exit_feedback = float("-inf")
        # Whether `transcript` events may carry `role_source` this session: a live session
        # with privacy control and roles (see `start` and `_role_source`).
        self._role_sources = False
        # Whether this session advertised `duck`, so a host's `{"duck": true}` gets a
        # `privacy` `on` ack (#735 S-8; see `duck`).
        self._duck_acks = False
        # Counts only, reported when privacy goes off.
        self._private_counts = dict.fromkeys(
            (
                "discarded",
                "exit",
                "exit_refused",
                "status",
                "failed",
                "exit_unnamed",
                "exit_name_refused",
                *(f"exit_refused_{reason}" for reason in EXIT_REFUSAL_REASONS),
            ),
            0,
        )
        # This session's duck-mode spans, [on_ms, off_ms or None] in stream time, bounded by
        # MAX_DUCK_SPANS: a turn overlapping one was heard in duck mode (`heard_ducked`).
        self._duck_spans = []
        # Owner-voice status (rightyo#164), off by default: the settings, and the last state
        # emitted this session (None, "unrecognized" or "recognized"; each at most once).
        self._owner_voice = None
        self._owner_voice_state = None
        # Natural dismissal (#98), off unless configured at start.
        self._dismissal = None
        self._stop_rules = SpeakerPriority()
        # Delivered requests a dismissal can withdraw: request id -> request turn facts.
        self._delivered = {}
        # Pending turns withdrawn before their decisions arrived -> the dismissal's fields.
        self._withdrawn = {}
        # Turns already dismissed, mapped to whether the turn's own decision may still
        # dismiss it fully: only the stop-phrase fast path limited by incomparable
        # attribution, not by the speaker's role, which would limit the decision too.
        self._dismissed = {}
        # Cool-downs after `disengage`: speaker label -> (from_ms, until_ms); the key None
        # applies to every speaker (a dismissal whose speaker cannot be compared).
        self._cooldowns = {}
        # Conversation mode (#82), off unless configured at start, and the one engaged
        # speaker: {"key", "speaker_id", "from_ms", "until_ms"}, plus "replying_since" while
        # the host reports a reply playing (#124), or None when ambient.
        self._conversation = None
        self._engaged = None
        # The last engagement that lapsed by timeout, kept so a later spoken reply can revive
        # it (rightyo#158): {"engaged": <the engagement>, "at_ms": <when it lapsed>}, or None.
        self._dormant = None
        # Utterances accepted before the speakers were last forgotten (hailing-station #735 S-1)
        # and not yet decided: their labels may now name someone else. Always within `_pending`.
        self._label_stale = set()
        # #242 round 25: every utterance transcribed before the speakers were last forgotten
        # this session. What is derived from one after the forget (a formed request's context,
        # a role question's past turns) carries no label or role of it (`_unlabelled`); the
        # published transcript, request turn and context keep them, as fingerprinted.
        self._old_labels = set()
        # #242 round 25: per queued request with a formed string, the request record and the
        # context utterances it was formed with unlabelled, so a re-render after a pruning
        # (`expire`) says what the first one did, never the published turn's old label.
        self._formed = {}
        # Set once the speakers are forgotten (round 17, Jarvis): a diarizer label configured as
        # the owner or trusted may now name anyone, so until the session restarts only a live
        # voiceprint binding gives those roles.
        self._labels_renewed = False
        # Per speaker key, the start of the latest explicit end of that speaker's
        # conversation (#167): their request said before it, decided out of order after it,
        # never re-opens it. Other speakers' requests are unaffected. Bounded (`_mark_ended`).
        self._ended = {}
        # One acknowledgement per spoken request (#122), with acknowledgement gating on:
        # the last acknowledged request's un-answered acknowledgement,
        # {"until_ms", "heard_end"}, or None. See `_hold_ack` and `reply`.
        self._pending_ack = None

    def _payload(self, kind, sequence, fields):
        return {
            "schema_version": 1,
            "type": kind,
            "session_id": self._session,
            "sequence": sequence,
            "emitted_at_ms": self._now,
            **fields,
        }

    @staticmethod
    def _size(payload):
        return len(encode_json(payload)) + 1  # Include the JSONL newline.

    def _role_source(self, turn, role, inferred, *, entry_voice=False):
        """ "voiceprint" when `turn` is the owner by live voiceprint identification, else
        None (hailing-station #735, #807): the published role is `owner`, it came from a
        live identification binding of the label to an enrolled owner voice when the role
        was resolved for this turn, and no word of the turn has an inferred label.
        "voiceprint_label" for the same binding when some words have an inferred label
        (edge attribution or a tail join), only for a turn that may be a privacy entry
        (`_entry_shaped`) whose whole span, inferred words included, the entry voice check
        passes (`entry_voice`; #735, Mick: "I should be the only one to be able to turn it
        on"). So a guest's word joined under the owner's label pulls the score down and is
        refused. Never for a label configured as the owner, a guest, an unbound or
        unlabelled speaker, and only in a live session with privacy control and roles.
        Never raises.
        """
        if role != "owner" or not self._role_sources or not self._per_turn:
            return None
        try:
            check = getattr(self._priority, "resolved_by_voiceprint", None)
            if not callable(check) or check(turn.utterance_id) is not True:
                return None
            if not inferred:
                return "voiceprint"
            if _entry_shaped(turn.text) and entry_voice:
                return "voiceprint_label"
        except Exception:  # noqa: BLE001 - a source is descriptive and never fails the turn
            pass
        return None

    def _speaker_name(self, turn, role):
        """A bound guest's validated display name for this turn, or None (#434).

        Only when names are on, never for an owner, and never for an inferred-label turn,
        whose words may not all be the bound voice's. Never raises.
        """
        if not self._names or role in (None, "owner") or turn.utterance_id in self._inferred:
            return None
        try:
            return speaker_name(self._priority.name_for(turn, role))
        except Exception:  # noqa: BLE001 - a name is optional and never fails the turn
            return None

    def _emit(self, kind, **fields):
        if kind == "dismiss" or (
            kind == "conversation"
            and fields.get("state") == "ambient"
            and fields.get("reason") in {"dismissed", "closed"}
        ):
            # A dismissed, withdrawn or explicitly closed exchange is no context (#199).
            # Talk to another person or a lapsed window keeps it: a follow-up 30 to 120 s
            # later still refers back. Any dismissal clears it, which errs on the safe side.
            self.last_request = None
        self._sequence += 1
        payload = self._payload(kind, self._sequence, fields)
        size = self._size(payload)
        if (
            size > MAX_EVENT_BYTES
            or len(self._queue) >= self.max_pending
            or self._queue_bytes + size > MAX_QUEUE_BYTES
        ):
            self._clear_content()
            self._active = False
            raise ContractError("speech event consumer backlog exceeded")
        self._queue.append((payload, size))
        self._queue_bytes += size

    def _clear_content(self):
        self._memory.clear()
        self._pending.clear()
        self._pending_guest_bindings.clear()
        self._discard_voiceprints()
        self._pending_bytes = 0
        self._queue.clear()
        self._queue_bytes = 0
        self._open.clear()
        self._superseded.clear()
        self._appendix_from.clear()
        self.last_request = None
        self._legacy_requests.clear()
        self._legacy_playback_request = None
        self._last_request_was_guest = False
        self._legacy_echo_only = False
        self._cue_voices.clear()
        self._pending_presence.clear()
        self._presence_checks.clear()
        self._others_turns.clear()
        self._pending_others_turns.clear()
        self._playbacks.clear()
        self._playback_veto_through = -1
        self._deferred_private_exit = None
        self._playback_scopes.clear()
        self._spoken_replies = None
        self._asked_at = None
        self._replied_at = None
        self._delivered.clear()
        self._withdrawn.clear()
        self._formed.clear()
        self._request_outcomes.clear()
        self._request_outcome_ends.clear()
        self._scoped_replies = False

    def start(
        self,
        session_id,
        now_ms=0,
        *,
        attention_enabled=True,
        addressing=None,
        priority=None,
        former=None,
        speech=None,
        audio_input=None,
        dismissal=None,
        conversation=None,
        acknowledgement=None,
        meeting_ask_anywhere=True,
        other_agents=None,
        owner_voice=None,
        duck=False,
        meeting=False,
        self_voice=None,
    ):
        with self._lock:
            identifier(session_id, "session_id")
            if owner_voice is not None and not isinstance(owner_voice, OwnerVoice):
                raise ContractError("invalid owner voice settings")
            if acknowledgement is not None and not isinstance(acknowledgement, Acknowledgement):
                raise ContractError("invalid acknowledgement")
            if dismissal is not None and not isinstance(dismissal, Dismissal):
                raise ContractError("invalid dismissal")
            if conversation is not None and not isinstance(conversation, Conversation):
                raise ContractError("invalid conversation")
            speech = _speech_summary(speech)
            if audio_input is not None:
                audio_input = _audio_input(audio_input)
            integer(now_ms, "now_ms")
            if type(attention_enabled) is not bool:
                raise ContractError("invalid attention capability")
            if not self._retain_transcripts and attention_enabled:
                raise ContractError("attention requires transcript retention")
            if type(duck) is not bool:
                raise ContractError("invalid duck capability")
            if type(meeting) is not bool:
                raise ContractError("invalid meeting capability")
            if type(meeting_ask_anywhere) is not bool:
                raise ContractError("invalid meeting ask_anywhere setting")
            if other_agents is not None and not isinstance(other_agents, Addressing):
                raise ContractError("invalid other agents")
            if addressing is not None and not isinstance(addressing, Addressing):
                raise ContractError("invalid addressing")
            if priority is not None and (
                not callable(getattr(priority, "assign", None))
                or not isinstance(getattr(priority, "priority", None), SpeakerPriority)
            ):
                raise ContractError("invalid speaker priority provider")
            if former is not None and not callable(getattr(former, "form", None)):
                raise ContractError("invalid request former")
            if former is not None:
                identifier(getattr(former, "kind", None), "request former kind")
            if self._active or self._queue:
                raise ContractError("finish and drain the previous event session")
            session_key = hashlib.sha256(session_id.encode("utf-8")).digest()
            if session_key in self._sessions:
                raise ContractError("restart requires a new event session identity")
            if len(self._sessions) >= 1000:
                raise ContractError("event publisher session budget exceeded")
            self._sessions.add(session_key)
            self._attention_enabled = attention_enabled
            self._clear_content()
            self._seen.clear()
            self._decided.clear()
            self._roles.clear()
            self._inferred.clear()
            self._diarized_heads.clear()
            self._media_turns.clear()
            self._meeting_turns.clear()
            self._meeting_ask_anywhere = meeting_ask_anywhere
            # A new session's stream clock starts again; a mode still on covers all of it.
            self._duck_spans = [[0, None]] if self._duck else []
            self.capture_epoch = None if self._duck else object()
            self._voiceprint_masks.clear()
            self._clear_private_name()
            self._voice_generation += 1
            self._private_seen.clear()
            self._private_seen_through = -1
            self._last_exit_feedback = float("-inf")
            self._role_sources = duck and priority is not None
            self._duck_acks = duck
            self._priority = priority
            self.unlabelled_scorer = None
            self._per_turn = (
                priority is not None
                and getattr(priority, "per_turn", False) is True
                and callable(getattr(priority, "role_for", None))
            )
            self._former = former
            self._names = (
                self._per_turn
                and getattr(priority, "emit_names", False) is True
                and callable(getattr(priority, "name_for", None))
            )
            self._addressing = addressing
            self._other_agents = other_agents
            # Only a per-turn provider that reports owner-voice evidence (live speaker
            # identification roles) can ever say anything, so only it is advertised.
            self._owner_voice = (
                owner_voice
                if self._per_turn and callable(getattr(priority, "owner_voice", None))
                else None
            )
            self._owner_voice_state = None
            self._dismissal = dismissal
            # The configured stop phrases, or the defaults when roles are off.
            self._stop_rules = SpeakerPriority() if priority is None else priority.priority
            self._dismissed.clear()
            self._cooldowns.clear()
            self._conversation = conversation
            if (
                conversation is not None
                and conversation.answer_follow_up_min_probability is not None
            ):
                self._spoken_replies = _SpokenReplyEvidence()
            self.self_voice = (
                SelfVoice(self_voice, track_spoken_replies=self._spoken_replies is not None)
                if self_voice and self_voice.enabled
                else None
            )
            self._acknowledgement = acknowledgement
            self._pending_ack = None
            self._engaged = None
            self._dormant = None
            self._label_stale.clear()
            self._old_labels.clear()
            self._labels_renewed = False
            self._ended.clear()
            self.role_status = "off" if priority is None else "ready"
            self._degraded_turn = None
            self._session = session_id
            self._sequence = 0
            self._now = now_ms
            self._active = True
            self._terminal = False
            self._emit(
                "session",
                phase="started",
                capabilities={
                    "activation": "finalized-turn" if attention_enabled else "disabled",
                    "partials": False,
                    "speakers": "anonymous" if priority is None else "enrolled",
                    "context": True,
                    **({"self_echo": 1} if self.self_voice is not None else {}),
                    **({"duck_after_sample": 1} if duck else {}),
                },
                # Configured forms of address are advertised beside, not inside, the
                # existing capability set so strict consumers of that set are unchanged.
                **({} if addressing is None else {"addressing": addressing.to_dict()}),
                # And for guest names (hailing-station #434): a host that accepts this
                # object must accept `speaker_name` on `transcript` events, which is never
                # emitted without it.
                **(
                    {"speaker_names": {"max_scalars": MAX_SPEAKER_NAME_SCALARS}}
                    if self._names
                    else {}
                ),
                # And for owner-voice status (rightyo#164): a host that accepts this object
                # must accept `owner_voice` events, which are never emitted without it.
                **(
                    {}
                    if self._owner_voice is None
                    else {"owner_voice": self._owner_voice.to_dict()}
                ),
                # Likewise for request forming: a separate top-level object, never a key
                # inside the strictly validated capability set.
                **({} if former is None else {"request_forming": {"kind": former.kind}}),
                # And for the selected speech backends: kinds and display-safe ids only.
                **({} if speech is None else {"speech": speech}),
                # And for a host-supplied PCM stream: where the live audio came from.
                **({} if audio_input is None else {"audio_input": audio_input}),
                # And for natural dismissal (#98): a host that accepts this object must
                # accept `dismiss` events, which are never emitted without it.
                **({} if dismissal is None else {"dismissal": dismissal.to_capability()}),
                # And for conversation mode (#82): a host that accepts this object must
                # accept `conversation` events, which are never emitted without it.
                **({} if conversation is None else {"conversation": conversation.to_dict()}),
                # And for acknowledgement gating (#132): a host that accepts this object
                # plays its instant acknowledgement only for a request whose
                # `acknowledge` is true; the field is never emitted without it.
                **(
                    {}
                    if acknowledgement is None
                    else {"acknowledgement": acknowledgement.to_dict()}
                ),
                # And for privacy mode (internally duck, hailing-station #735), when the
                # producer takes the duck controls (live `listen`, not
                # replay): a host enters it only for a child that advertised version 3+, and
                # must then accept `privacy` events, which are never emitted without it.
                # `private` reports a session that starts in privacy mode.
                **(
                    {"duck": {"version": DUCK_VERSION, **({"private": True} if self._duck else {})}}
                    if duck
                    else {}
                ),
                # Ordinary host control, including hosted speech; older Decodable hosts
                # ignore this optional top-level key (hailing-station#735, #227).
                **({"meeting": {"version": 1}} if meeting else {}),
                **({"request_outcomes": {"version": 1}} if self.request_control else {}),
            )

    def expire(self, now_ms):
        with self._lock:
            integer(now_ms, "now_ms")
            self._now = max(self._now, now_ms)
            self._memory.expire(self._now)
            cutoff = self._now - self.retention_ms
            for key, (turn, _context, size, _role, _binding) in list(self._pending.items()):
                if turn.end_ms <= cutoff:
                    del self._pending[key]
                    if self._spoken_replies is not None:
                        self._spoken_replies.pending_owners.pop(key, None)
                    self._pending_guest_bindings.pop(key, None)
                    self._presence_checks.pop(key, None)
                    ticket = self._pending_voiceprints.pop(key, None)
                    if ticket is not None:
                        ticket.cancel("no_turn_embedding")
                    self._pending_bytes -= size
            # Reclaim accounting as well as plaintext when a frozen context shrinks.
            self._pending_bytes = 0
            for key, (turn, context, _size, role, binding) in list(self._pending.items()):
                context["turns"] = [t for t in context["turns"] if t["end_ms"] > cutoff]
                size = len(encode_json(context))
                self._pending[key] = (turn, context, size, role, binding)
                self._pending_bytes += size
            for request_id, end_ms in list(self._request_outcome_ends.items()):
                if end_ms <= cutoff:
                    self._retire_request_outcome(request_id)
            for request_id, end_ms in list(self._open.items()):
                if end_ms <= cutoff:
                    del self._open[request_id]
            for request_id, request in list(self._legacy_requests.items()):
                if request.end_ms <= cutoff:
                    del self._legacy_requests[request_id]
            for request_id, facts in list(self._delivered.items()):
                if facts["end_ms"] <= cutoff:
                    del self._delivered[request_id]
            for key in list(self._withdrawn):
                if key not in self._pending:
                    del self._withdrawn[key]
            for key, end_ms in list(self._inferred.items()):
                if end_ms <= cutoff:
                    del self._inferred[key]
            for key, (end_ms, _head) in list(self._diarized_heads.items()):
                if end_ms <= cutoff:
                    del self._diarized_heads[key]
            for key, end_ms in list(self._media_turns.items()):
                if end_ms <= cutoff:
                    del self._media_turns[key]
            for key, end_ms in list(self._meeting_turns.items()):
                if end_ms <= cutoff:
                    del self._meeting_turns[key]
            for snapshots in (self._others_turns, self._pending_others_turns):
                for key, end_ms in list(snapshots.items()):
                    if end_ms <= cutoff:
                        del snapshots[key]
            for key in list(self._superseded):
                if key not in self._pending:
                    del self._superseded[key]
            kept = deque()
            self._queue_bytes = 0
            for payload, _size in self._queue:
                if payload["type"] in {"transcript", "request", "attention"}:
                    end = payload.get("turn", {}).get("end_ms", payload.get("speech_end_ms"))
                    if end is not None and end <= cutoff:
                        continue
                    if payload["type"] == "request":
                        turns = [t for t in payload["context"]["turns"] if t["end_ms"] > cutoff]
                        if len(turns) != len(payload["context"]["turns"]):
                            payload["context"]["turns"] = turns
                            if "formed_request" in payload:
                                # The convenience string must not outlive the retention
                                # window either: re-render it from the pruned context,
                                # failing closed exactly as at emission. An unpruned
                                # request keeps its string byte-identical.
                                # #242 round 25: from the record it was first formed with,
                                # never the published turn, which keeps a label the forget
                                # may have made stale.
                                record, unlabelled = self._formed[payload["request_id"]]
                                # #242 round 26: a request formed before a later forget is
                                # re-rendered as one formed after it: its asker and every
                                # context turn heard before the forget unlabelled, with no
                                # owner or trusted role. Its `turn` and `context` keep theirs.
                                if record["utterance_id"] in self._old_labels:
                                    record = _unlabelled(record)
                                unlabelled = unlabelled | {
                                    t["utterance_id"]
                                    for t in turns
                                    if t["utterance_id"] in self._old_labels
                                }
                                payload["formed_request"] = self._render_request(
                                    record, turns, unlabelled
                                )
                size = len(encode_json(payload)) + 1
                # A re-rendered string may grow, so the rebuilt queue is held to the
                # same per-event, count and aggregate bounds as emission, failing closed
                # the same way rather than letting the backlog exceed its budget.
                if (
                    size > MAX_EVENT_BYTES
                    or len(kept) >= self.max_pending
                    or self._queue_bytes + size > MAX_QUEUE_BYTES
                ):
                    self._clear_content()
                    self._active = False
                    raise ContractError("speech event consumer backlog exceeded")
                kept.append((payload, size))
                self._queue_bytes += size
            self._queue = kept
            queued = {p["request_id"] for p, _size in kept if p["type"] == "request"}
            for request_id in [r for r in self._formed if r not in queued]:
                del self._formed[request_id]
            self._poll_owner_voice()

    def _poll_owner_voice(self):
        """Emit an owner-voice status change (rightyo#164), each state at most once.

        Polled with `expire`, which the session's timer and consumer call often. Reads the
        provider's current evidence without blocking: `unrecognized` first, then
        `recognized` only after it; a session whose owner bound before the threshold
        never emits either.
        """
        if (
            self._owner_voice is None
            or not self._active
            or self._duck
            or self._owner_voice_state == "recognized"
        ):
            # Not while private (rightyo#244): a private turn's handling polls too, so the
            # change would be timed by private speech. The first poll after the exit says it.
            return
        try:
            state = self._priority.owner_voice(self._owner_voice.threshold_s)
        except Exception:  # noqa: BLE001 - a status is optional and never fails the session
            return
        if state == ("recognized" if self._owner_voice_state else "unrecognized"):
            self._owner_voice_state = state
            self._emit("owner_voice", state=state)

    def _clear_private_name(self):
        self._private_name_end = None
        self._private_name_checks = None
        self._private_name_join = ""

    def _armed_name_end(self):
        name = self._private_name_checks
        if (
            self._private_name_end is not None
            and name is not None
            and name.generation == self._voice_generation
            and self._name_evidence_current(name)
        ):
            return self._private_name_end
        return None

    def _name_evidence_current(self, name):
        turn = name.turn
        epoch = getattr(getattr(self._priority, "source", None), "epoch", None)
        return (
            name is self._private_name_checks
            and name.speaker_epoch == epoch
            and self._exit_precheck(turn, name.inferred) is None
            and self._binding_unchanged(name, turn, require_revision=turn.speaker_id is not None)
            and (name.exit_origin != "binding" or self._binding_exit_check(turn, False)[0])
        )

    def prepare_transcript(self, turn, *, inferred=False):
        """Snapshot candidate checks, then score without any caller's controller lock.

        transcript revalidates this ticket after scoring; mode changes, Stop, speaker
        forget and intervening turns invalidate it. No native wait holds our lock either.
        Only exit and entry approvals cross the scoring window. Roles, owner vocative
        and attention authority are resolved afterward from current bindings.
        """
        with self._lock:
            if (
                not self._active
                or not isinstance(turn, Turn)
                or not turn.finalized
                or turn.session_id != self._session
                or type(inferred) is not bool
            ):
                return None
            ticket = _VoiceChecks(
                turn,
                inferred,
                self._voice_generation,
                getattr(getattr(self._priority, "source", None), "epoch", None),
                self._armed_name_end(),
                binding=self._binding_snapshot(turn),
            )
            binding = None
            entry = None
            if self.heard_ducked(turn):
                if (
                    self._in_current_privacy(turn)
                    and turn.utterance_id not in self._seen
                    and turn.utterance_id not in self._private_seen
                ):
                    with contextlib.suppress(Exception):
                        matches = (
                            _exit_matches(
                                turn.text,
                                self._addressing,
                                open_name=True,
                                split_join=self._private_name_join,
                            )
                            if turn.recognition_complete
                            else {}
                        )
                        match = matches.get("exit")
                        if match is None and _completes_split(turn, ticket.split):
                            match = matches.get("rest")
                        if match is None:
                            match = matches.get("name")
                        if match is not None and turn.acoustic_span_ms is not None:
                            # Keep each matched part isolated through confirmation.
                            reason = self._exit_precheck(turn, inferred)
                            if reason:
                                self._clear_exit_audio(turn)
                                return replace(ticket, exit=(False, reason))
                            select = getattr(self._priority, "select_exit_audio", None)
                            if (
                                turn.defer_exit is not None
                                and callable(select)
                                and select(turn, match)
                            ):
                                return replace(ticket, defer_verification=True)
                            self._clear_exit_audio(turn)
                            return ticket
                        if match is not None:
                            binding = self._binding_exit_check(turn, inferred)
                if binding is None:
                    # No owner check will consume this turn. Silence may follow it
                    # indefinitely, so wipe at classification, before publication.
                    self._clear_exit_audio(turn)
            elif (
                inferred
                and self._role_sources
                and self._per_turn
                and turn.utterance_id not in self._seen
                and _entry_shaped(turn.text)
            ):
                with contextlib.suppress(Exception):
                    role = self._priority.role_for(turn)
                    resolved = getattr(self._priority, "resolved_by_voiceprint", None)
                    if (
                        role == "owner"
                        and callable(resolved)
                        and resolved(turn.utterance_id) is True
                    ):
                        entry = getattr(self._priority, "entry_voice", None)
        if binding is not None:
            outcome, origin = self._exit_approval(turn, inferred, binding=binding, match=match)
            ticket = replace(ticket, exit=outcome, exit_origin=origin)
        if callable(entry):
            with contextlib.suppress(Exception):
                ticket = replace(ticket, entry=entry(turn) is True)
        return ticket

    def _binding_snapshot(self, turn):
        """Identity evidence only, never audio/text. Unknown providers fail closed.

        Real speaker ID supplies a per-label revision as well as the binding, so an
        owner -> guest -> owner transition cannot reuse an old approval. Legacy adapters
        supply their current binding, but cannot authorize a binding-derived exit.
        """
        try:
            source = getattr(self._priority, "source", None)
            snapshot = getattr(source, "binding_snapshot", None)
            if callable(snapshot):
                revision, binding = snapshot(turn.speaker_id)
                evidence = (revision, binding)
            else:
                lookup = getattr(source, "binding", None)
                if not callable(lookup):
                    return None
                evidence = (None, lookup(turn.speaker_id))
            return self._priority, source, turn.speaker_id, evidence
        except Exception:  # noqa: BLE001 - private exceptions may contain words
            return None

    def _binding_unchanged(self, checks, turn, *, require_revision=False):
        return (
            checks.binding is not None
            and (not require_revision or checks.binding[3][0] is not None)
            and checks.binding == self._binding_snapshot(turn)
        )

    def _voice_checks_current(self, checks, turn, inferred):
        return (
            isinstance(checks, _VoiceChecks)
            and checks.turn is turn
            and checks.inferred == inferred
            and checks.generation == self._voice_generation
            and checks.speaker_epoch
            == getattr(getattr(self._priority, "source", None), "epoch", None)
        )

    def transcript(
        self,
        turn,
        now_ms,
        *,
        expect_decision=True,
        inferred=False,
        diarized_head=None,
        voice_checks=None,
        self_turn=False,
        emission_clock=None,
    ):
        """Emit one final turn; `inferred` marks a speaker label partly inferred (#137).

        `diarized_head` is the leading diarized run's character length in `turn.text`
        (#292), internal only. If it is unavailable, the attention bar can use strict
        word attribution and the turn's own voiceprint for a currently bound owner.

        An inferred turn (edge-attributed words or a tail join) keeps its role for
        attention and precedence, but never exercises owner or trusted authority:
        no override, no owner stop phrase, and a playback-only dismissal that withdraws
        nothing and leaves the speaker's engagement in place.

        The live controller supplies its stream clock for a deferred private status.
        """
        if voice_checks is None and not self_turn:
            voice_checks = self.prepare_transcript(turn, inferred=inferred)
        with self._lock:
            checks_current = self._voice_checks_current(voice_checks, turn, inferred)
            if not self._active:
                raise ContractError("speech event session is not active")
            if not isinstance(turn, Turn) or not turn.finalized or turn.session_id != self._session:
                raise ContractError("event producer requires a final turn in its active session")
            if type(expect_decision) is not bool:
                raise ContractError("invalid decision expectation")
            if type(inferred) is not bool:
                raise ContractError("invalid inferred-label flag")
            integer(now_ms, "now_ms")
            self.expire(max(now_ms, turn.end_ms))
            if self.heard_ducked(turn):
                if self_turn:
                    self._clear_private_name()
                    self._voice_generation += 1
                    self._clear_exit_audio()
                    return
                # Privacy mode (hailing-station #735 S-1): matched locally, then dropped. No
                # transcript, no memory, no decision, no digest of the words, and no use of
                # the session's turn budget.
                # Matched only while privacy is on (round 18): a turn of an ended period
                # released while it is still off is dropped unmatched, since matching it
                # would repeat its status on every offer (its id is not kept).
                # #242 round 23: and only if heard entirely since the mode last went on. A
                # turn of an earlier period released once privacy is on again is dropped
                # unmatched too, with no id kept: no `status`, no exit, and no count in the
                # new period, which it was not heard in.
                uid = turn.utterance_id
                if (
                    self._duck
                    and self._in_current_privacy(turn)
                    and uid not in self._seen
                    and uid not in self._private_seen
                ):
                    # Kept only while privacy is on; cleared at its end (#735 S-1).
                    if len(self._private_seen) == MAX_PRIVATE_SEEN:
                        evicted_end = self._private_seen.pop(next(iter(self._private_seen)))
                        self._private_seen_through = max(self._private_seen_through, evicted_end)
                    self._private_seen[uid] = turn.end_ms
                    self._private(
                        turn, inferred, voice_checks if checks_current else None, emission_clock
                    )
                return
            # Any turn heard outside privacy ends a split exit.
            self._clear_private_name()
            self._voice_generation += 1
            if self_turn and self.self_voice.config.transcripts == "suppress":
                # The host matches privacy entry on the public transcript stream.
                try:
                    if "entry" not in privacy_phrase(turn.text, self._addressing):
                        return
                except Exception:  # noqa: BLE001 - let the host check entry on the transcript
                    pass
            digest = hashlib.sha256(
                json.dumps(turn.to_dict(), sort_keys=True).encode("utf-8")
            ).digest()
            previous = self._seen.get(turn.utterance_id)
            if previous is None and self.self_voice is not None:
                previous = self.self_voice.published.get(turn.utterance_id)
            if previous is not None:
                if previous != digest:
                    raise ContractError("final event turn cannot be revised")
                return
            if self_turn:
                if turn.end_ms > self._now - self.retention_ms:
                    self._emit("transcript", turn=_with_role(turn, "unknown"))
                    published = self.self_voice.published
                    if len(published) == MAX_SPANS:
                        del published[next(iter(published))]
                    published[turn.utterance_id] = digest
                return
            if len(self._seen) >= 1000:
                raise ContractError("event session turn budget exceeded")
            context = self._memory.snapshot(self._now)
            context["turns"] = [t for t in context["turns"] if t["end_ms"] <= turn.start_ms]
            # Request turns and context retain the role published on this transcript.
            role = None
            if self._per_turn:
                role = speaker_role(self._priority.role_for(turn))
            elif self._priority is not None:
                role = self._assign_role(turn, context["turns"])
            if (
                role in {"owner", "trusted"}
                and self._labels_renewed
                and not self._voiceprinted(turn)
            ):
                # A configured label after the speakers were forgotten may name anyone (#735
                # S-1, round 17): fail closed until the session restarts.
                role = "unknown"
            if inferred and role is not None:
                self._inferred[turn.utterance_id] = turn.end_ms
            if type(diarized_head) is int and 0 < diarized_head <= len(turn.text):
                self._diarized_heads[turn.utterance_id] = (turn.end_ms, diarized_head)
            if self._media:
                self._media_turns[turn.utterance_id] = turn.end_ms
            if self._meeting:
                self._meeting_turns[turn.utterance_id] = turn.end_ms
            if self._retain_transcripts:
                self._memory.append(turn, role=role)
            self._seen[turn.utterance_id] = digest
            if turn.end_ms <= self._now - self.retention_ms:
                return
            standing, guest = self._attention_standing(turn, role)
            # A guest may withdraw only work heard under this same binding. Capture
            # it at acceptance, before another turn can reuse the diarizer label.
            guest_binding = None
            if (
                self._dismissal is not None
                and not inferred
                and turn.speaker_provenance == "diarization-timeline"
                and checks_current
                and guest
                and self._binding_unchanged(voice_checks, turn)
            ):
                _revision, binding = voice_checks.binding[3]
                match binding:
                    case ("bound", str(identity)) if identity:
                        guest_binding = voice_checks.binding
            if expect_decision and self._attention_enabled:
                size = len(encode_json(context))
                if len(self._pending) >= 32 or self._pending_bytes + size > MAX_PENDING_BYTES:
                    self._clear_content()
                    self._active = False
                    raise ContractError("pending attention context budget exceeded")
                owner = self._answer_owner(turn, standing)
                if owner is not None:
                    self._spoken_replies.accept_owner(owner, turn, self._engaged)
                # A delayed decision can use this acceptance role after another turn
                # has replaced the provider's last resolution. Keep only public fields.
                binding = None
                if self._publish_standing_diagnostics and not (
                    self._per_turn and role in {"owner", "trusted"}
                ):
                    binding = self._speaker_binding_evidence(turn, role)
                if turn.speaker_id is None and self._publish_standing_diagnostics:
                    self._offer_voiceprint(turn)
                self._pending[turn.utterance_id] = (turn, context, size, role, binding)
                if guest_binding is not None:
                    self._pending_guest_bindings[turn.utterance_id] = guest_binding
                self._pending_bytes += size
            self._hear_other_voice(turn, role)
            self._emit_transcript(
                turn,
                role,
                inferred,
                entry_voice=checks_current
                and voice_checks.entry
                and self._binding_unchanged(voice_checks, turn),
            )
            if self._dismissal is not None and self._stop_rules.is_stop_phrase(turn.text):
                # The deterministic fast path (#98): an exact stop phrase dismisses at
                # once, without waiting for (or depending on) the decision model.
                plan = self._plan(
                    turn,
                    role,
                    "stop",
                    "stop-phrase",
                    None,
                    loose=False,
                    guest=guest,
                    guest_binding=guest_binding,
                    authority=self._authority_role(turn.utterance_id, role),
                )
                if plan is not None:
                    self._dismissed[turn.utterance_id] = plan["upgradable"]
                    self._emit("dismiss", **self._apply(turn, plan))
                    # Ending one's own engagement affects no one else, so even a dismissal
                    # limited to playback ends it; an inferred label's dismissal may not
                    # be the engaged speaker's own (#137), so it leaves it.
                    if not guest and turn.utterance_id not in self._inferred:
                        self._disengage(turn, "dismissed")

    def _emit_transcript(self, turn, role, inferred, *, entry_voice):
        name = None if inferred else self._speaker_name(turn, role)
        source = self._role_source(turn, role, inferred, entry_voice=entry_voice)
        self._emit(
            "transcript",
            turn=_with_role(turn, role),
            **({} if name is None else {"speaker_name": name}),
            **({} if source is None else {"role_source": source}),
        )

    @staticmethod
    def _comparable(first, second):
        """Whether two turns' speaker labels can be compared (session-stable, labelled)."""
        return (
            first["speaker_id"] is not None
            and second["speaker_id"] is not None
            and not first["overlap"]
            and not second["overlap"]
            and first["speaker_provenance"] == second["speaker_provenance"]
            and (
                first["speaker_provenance"] != "diarization-utterance"
                or first["speaker_id"].split(" ", 1)[0] == second["speaker_id"].split(" ", 1)[0]
            )
        )

    @staticmethod
    def _cooldown_key(facts):
        """The per-speaker cool-down key, or None when the label holds for one utterance.

        The key carries the speaker provenance: two sources may reuse a label, and labels
        from different provenances are never the same speaker (`_comparable`).
        """
        if (
            facts["speaker_id"] is None
            or facts["overlap"]
            or facts["speaker_provenance"] == "diarization-utterance"
        ):
            return None
        return (facts["speaker_provenance"], facts["speaker_id"])

    def _withdrawable(self, dismissing, facts, loose):
        """Whether a dismissal may withdraw a request turn: the speaker's own, recent one.

        The request must have ended at or before the dismissal started (a request that
        overlaps the dismissal is concurrent work, not withdrawn) and at most `window_ms`
        before it, from the same speaker label. When the labels cannot be compared
        (no label, overlap, or utterance-local labels from different utterances), it is
        withdrawn only when `loose`: a model-judged dismissal addressed to the system on an
        anonymous session. A different known speaker's request is never withdrawn.
        """
        dismisser = self._facts(dismissing)
        if facts["end_ms"] > dismissing.start_ms:
            return False
        if dismissing.start_ms - facts["end_ms"] > self._dismissal.window_ms:
            return False
        if self._comparable(dismisser, facts):
            return dismisser["speaker_id"] == facts["speaker_id"]
        return loose

    def _idle_for_control_word_task(self, turn):
        """Require affirmative evidence of idle state without consulting dismissal authority."""
        # This turn is already popped. Even an unrelated undecided turn may be work.
        if self._pending:
            return False
        start = turn.start_ms
        cutoff = start - self._dismissal.window_ms
        if (
            any(facts["end_ms"] >= cutoff for facts in self._delivered.values())
            or any(end >= cutoff for end in self._open.values())
            or any(end >= cutoff for end in self._request_outcome_ends.values())
            or (self.last_request is not None and self.last_request[0] >= cutoff)
        ):
            return False
        spoken = self._spoken_replies
        return not (
            self._legacy_requests
            or any(state not in TERMINAL for state in self._request_outcomes.values())
            or (self._pending_ack is not None and start < self._pending_ack["until_ms"])
            or self._playback_scopes
            or start <= self._playback_veto_through
            or self._playback_overlaps(start, turn.end_ms)
            or (
                spoken is not None
                and (spoken.playing or spoken.legacy_pending or start < spoken.forgotten_until)
            )
            or (self.self_voice is not None and self.self_voice.playback_since(start))
        )

    @staticmethod
    def _facts(turn):
        return {
            "end_ms": turn.end_ms,
            "speaker_id": turn.speaker_id,
            "speaker_provenance": turn.speaker_provenance,
            "overlap": turn.overlap,
        }

    def _authority(self, role):
        """What a speaker's dismissal may do: "full", "playback" only, or None (nothing).

        Anonymous sessions: full. Enrolled: owners and trusted speakers have full effect;
        other speakers only stop playback (and withdraw their own requests); with
        `owner_only`, only owners dismiss at all.
        """
        if self._priority is None:
            return "full"
        rules = self._priority.priority
        if role == "owner":
            return "full"
        if rules.owner_only:
            return None
        return "full" if role == "trusted" else "playback"

    def _voiceprinted(self, turn):
        """Whether `turn`'s role came from a live voiceprint binding, not a configured label."""
        resolved = getattr(self._priority, "resolved_by_voiceprint", None)
        return self._per_turn and callable(resolved) and resolved(turn.utterance_id) is True

    def _current_role(self, turn, role):
        """A turn's emitted owner or trusted role, re-checked against the binding now.

        With live identification (#137), a label whose binding no longer gives it that
        role is treated as `unknown` for policy (owner-only, follow-ups, authority and the
        owner's supersession exemption). Never blocks; never upgrades a role; the
        published role is unchanged.
        """
        if not self._per_turn or role not in {"owner", "trusted"}:
            return role
        try:
            now = self._priority.role_for(turn)
        except Exception:  # noqa: BLE001 - identification never fails the session
            now = "unknown"
        return role if now == role else "unknown"

    def _answer_owner(self, turn, standing):
        if self._spoken_replies is not None and standing == "strict_owner":
            with contextlib.suppress(Exception):
                owner = self._priority.resolved_owner_identity(turn)
                if isinstance(owner, str) and owner:
                    return owner
        return None

    def _authority_role(self, key, role):
        """The role a turn exercises authority with: an inferred label never grants one.

        A turn with inferred-label words (#137) has no override, owner stop phrase,
        dismissal authority or owner supersession, whatever role it carries, and its
        dismissal withdraws nothing (see `_plan`).
        """
        if key in self._inferred and role in {"owner", "trusted"}:
            return "unknown"
        return role

    def _named(self, turn):
        return mentions_name(self._addressing, turn.text) or _starts_named(
            turn.text, self._addressing
        )

    def _verified_owner(self, turn, role):
        """Require the owner's role and its current enrolled voiceprint binding."""
        check = getattr(self._priority, "enrolled_owner", None)
        if role != "owner" or not self._per_turn or not callable(check):
            return False
        try:
            return check(turn) is True
        except Exception:  # noqa: BLE001 - identification never fails the session
            return False

    def _guest_addressed_us(self, turn):
        return any(
            guest_address_tail(turn.text[end:])
            for _, end in _opening_names(turn.text, self._addressing)
        )

    def _plan(
        self, turn, role, kind, reason, confidence, *, loose, guest, guest_binding, authority=None
    ):
        """What a dismissal does, without changing state; None when it does nothing.

        `role` is the turn's published role; `authority`, when given, is the role it acts
        with (see `_authority_role`).
        """
        authority = self._authority(role if authority is None else authority)
        if authority is None:
            return None
        dismisser = self._facts(turn)
        # Only a model-judged dismissal by a fully trusted speaker withdraws on
        # incomparable attribution; the fast path never does.
        loose = loose and not guest and authority == "full" and self._priority is None
        # A turn with inferred-label words (#137) may be another voice under the
        # speaker's label: it withdraws nothing, delivered or pending.
        can_withdraw = turn.utterance_id not in self._inferred and (
            not guest
            or (guest_binding is not None and guest_binding == self._binding_snapshot(turn))
        )
        delivered = [
            request_id
            for request_id, facts in self._delivered.items()
            if can_withdraw
            and (not guest or facts.get("guest_binding") == guest_binding)
            and self._withdrawable(turn, facts, loose)
        ]
        pending = [
            key
            for key, (earlier, *_) in self._pending.items()
            if can_withdraw
            and (not guest or self._pending_guest_bindings.get(key) == guest_binding)
            and key != turn.utterance_id
            and (
                key not in self._withdrawn or (not guest and self._withdrawn[key].get("guest_only"))
            )
            # Its label may now name someone else (round 17): no dismissal by label reaches it.
            and key not in self._label_stale
            and self._withdrawable(turn, self._facts(earlier), loose)
        ]
        # The stop-phrase fast path from a speaker whose label cannot be compared only
        # stops playback; so does any dismissal from a speaker without full authority.
        # A guest can still stop playback and withdraw their own requests. A
        # reused label never grants a blanket withdrawal or an owner cooldown.
        limited = (
            guest
            or authority != "full"
            or (reason == "stop-phrase" and self._cooldown_key(dismisser) is None)
        )
        scope = ["playback"] if limited else list(DISMISS_SCOPES[kind])
        fields = {
            "utterance_id": turn.utterance_id,
            "speech_end_ms": turn.end_ms,
            "speaker_id": turn.speaker_id,
            **({} if role is None else {"role": role}),
            "scope": scope,
            "withdrawn_request_ids": delivered,
            "reason": reason,
            "confidence": confidence,
        }
        if kind == "disengage" and not limited and self._dismissal.cooldown_ms:
            fields["cooldown_until_ms"] = turn.end_ms + self._dismissal.cooldown_ms
        # Only a limit from incomparable attribution can be lifted by the turn's decision.
        upgradable = limited and authority == "full" and not guest
        return {
            "fields": fields,
            "pending": pending,
            "limited": limited,
            "upgradable": upgradable,
            "guest": guest,
        }

    def _apply(self, turn, plan):
        """Withdraw what a planned dismissal covers and return its `dismiss` fields."""
        fields = plan["fields"]
        for request_id in fields["withdrawn_request_ids"]:
            del self._delivered[request_id]
            self._open.pop(request_id, None)
            self._retire_request_outcome(request_id)
        for key in plan["pending"]:
            # Its decision is still to come: if it would form a request, it is withdrawn.
            self._withdrawn[key] = {
                **{k: fields[k] for k in ("utterance_id", "speech_end_ms", "speaker_id")},
                **({"role": fields["role"]} if "role" in fields else {}),
                "scope": ["pending_request"],
                "reason": fields["reason"],
                "confidence": fields["confidence"],
                **({"guest_only": True} if plan["guest"] else {}),
            }
        if "cooldown_until_ms" in fields:
            key = self._cooldown_key(self._facts(turn))
            until = fields["cooldown_until_ms"]
            current = self._cooldowns.get(key)
            if current is None or until > current[1]:
                self._cooldowns[key] = (turn.end_ms, until)
        return fields

    def _cooled(self, turn, decision):
        """Whether a cool-down after `disengage` holds this attended turn back (#98).

        A cool-down started by a speaker with a comparable label applies to that speaker
        only; one whose speaker cannot be compared applies to everyone.
        """
        if not self._cooldowns or self._dismissal is None:
            return False
        keys = [None]
        speaker = self._cooldown_key(self._facts(turn))
        if speaker is not None:
            keys.append(speaker)
        active = any(
            start <= turn.start_ms < until
            for start, until in (self._cooldowns[k] for k in keys if k in self._cooldowns)
        )
        return (
            active
            and decision.confidence < self._dismissal.cooldown_min_confidence
            and not self._named(turn)
        )

    def _engaged_with(self, turn):
        """Whether `turn` is the engaged speaker's, within the engagement window (#82).

        Only a session-stable, unoverlapped speaker label is ever engaged, so an
        unattributed turn or another speaker's never matches (rightyo#113).
        """
        engaged = self._engaged
        return (
            engaged is not None
            and self._cooldown_key(self._facts(turn)) == engaged["key"]
            # Decisions may arrive out of turn order: speech from before the request
            # that engaged is never a follow-up.
            and engaged["from_ms"] <= turn.start_ms < self._window_end(engaged)
        )

    def _unattributed_closing(self, turn):
        """Whether `turn` is a closing with no speaker label at all said inside the window
        while one speaker is engaged (#167). It ends that engagement: if someone else said
        it, the cost is one lost follow-up window, which fails safe. A labelled turn without
        a cooldown key (overlapping, utterance-local) names someone, so it does not count."""
        engaged = self._engaged
        return (
            engaged is not None
            and turn.speaker_id is None
            and self._closing_floor(engaged) <= turn.start_ms < self._window_end(engaged)
            and self._conversation.is_closing(turn.text)
        )

    @staticmethod
    def _closing_floor(engaged):
        """The earliest start an explicit end needs to end `engaged` (#167): the
        engagement's start or the speaker's latest request (which `_engage` records as
        `revived_over_ms`), so one decided out of order never ends a newer conversation."""
        return max(engaged["from_ms"], engaged.get("revived_over_ms", 0))

    def _ends_for(self, turn, engaged, reason):
        """Whether an explicit end said in `turn` belongs to `engaged`: the speaker's own
        labelled turn, or, for a closing only, a turn with no speaker label (#167)."""
        return self._cooldown_key(self._facts(turn)) == engaged["key"] or (
            turn.speaker_id is None and reason == "closed"
        )

    @staticmethod
    def _window_end(engaged):
        """The engagement window's end: held open while a reply plays, up to a bound."""
        replying = engaged.get("replying_since")
        if replying is None:
            return engaged["until_ms"]
        return max(engaged["until_ms"], replying + MAX_REPLY_HOLD_MS)

    def media(self, on):
        """The host's media mode (hailing-station #551), on or off; it outlasts sessions.

        While on, an attend needs this assistant's name and, with speaker roles, the
        owner's authority; every follow-up is refused. Stop phrases and dismissals are
        unchanged. With no names configured, nothing attends. Emits nothing.
        """
        if type(on) is not bool:
            raise ContractError("invalid media mode")
        with self._lock:
            self._media = on

    def meeting(self, on):
        """hailing-station#735 meeting mode (#227): owner + name, optional named-owner
        promotion anywhere, no follow-ups. Keeps transcripts/context; emits nothing.
        Without speaker roles, nothing attends; inferred/unlabelled turns never pass.
        Like media, held across sessions and snapshotted when accepting each turn.
        """
        if type(on) is not bool:
            raise ContractError("invalid meeting mode")
        with self._lock:
            self._meeting = on

    def duck(self, on, *, now_ms, ack=False):
        """The host's privacy mode (internally duck, v3; hailing-station #735), on or off;
        it outlasts sessions.

        `now_ms` is the stream time it changed, on the received-audio clock turns are timed
        in, and is required (#238): a default to the latest event time could drift from it. A
        turn heard in privacy (`heard_ducked`) keeps no transcript (see `_private`): no
        `transcript`, attention, request, follow-up, acknowledgement or conversation event,
        no memory or context, and no hosted decision or role question. Only a local match
        of the exit and status phrases may emit a content-free `privacy` event. An exit
        candidate alone may consume one wipeable sentence for owner verification; a stop
        phrase is a no-op. A turn accepted before it was turned on and
        heard before it is still decided, but engages no conversation while it is on.

        Privacy preserves the public conversation, dormant state and follow-up eligibility
        (#291). Private turns cannot extend or end it. Normal public timeout and dismissal
        rules still apply after the exit. Turning it off reports counts only.

        `ack` (#735 S-8) is true only for a host's applied `{"duck": true}` control line. Each
        such on, a redundant one while already on included, then emits one content-free
        `privacy` `on` event with `at_ms` = `now_ms`, after the mode and its span are set, so
        it follows every event queued before the stamp: the host counts one ack per on-line
        it wrote. Only in a running session that advertised `duck`. Never for off, nor for
        a session that starts private (`--start-private`), whose `started` is the proof. A
        backlog failure raises after the mode is applied (the session ends; the host's ack
        deadline fails closed).
        """
        if type(on) is not bool or type(ack) is not bool:
            raise ContractError("invalid duck mode")
        integer(now_ms, "now_ms")
        with self._lock:
            at = now_ms
            self._clear_exit_audio()
            # A change of mode always ends a split exit.
            self._clear_private_name()
            self._voice_generation += 1
            if on and not self._duck:
                self.capture_epoch = None
                for ticket in self._pending_voiceprints.values():
                    ticket.cancel("private")
                # Keep the entry/ack clock identical to the former conversation end,
                # without ending or otherwise changing the public engagement.
                if self._engaged is not None and self._active:
                    self._now = max(self._now, at)
                self._duck_spans.append([at, None])
                if len(self._duck_spans) > MAX_DUCK_SPANS:
                    first, second = self._duck_spans[0], self._duck_spans.pop(1)
                    first[1] = second[1]
            elif not on and self._duck and self._duck_spans and self._duck_spans[-1][1] is None:
                # The off edge is exclusive (see `heard_ducked`); [t, t] covers nothing.
                self._duck_spans[-1][1] = max(at, self._duck_spans[-1][0])
            if not on and self._duck:
                # Ids of turns heard in privacy are kept only while it is on (#735 S-1).
                self._private_seen.clear()
                self._private_seen_through = -1
                counts, self._private_counts = (
                    self._private_counts,
                    dict.fromkeys(self._private_counts, 0),
                )
                if self._report is not None:
                    # Counts only, never words, ids or speakers.
                    with contextlib.suppress(Exception):
                        self._report(
                            "privacy off: "
                            + " ".join(f"{key}={value}" for key, value in counts.items())
                        )
            self._duck = on
            if not on and self.capture_epoch is None:
                self.capture_epoch = object()
            if on and ack and self._active and self._duck_acks:
                self._emit("privacy", action="on", at_ms=at)

    def _private(self, turn, inferred, checks, emission_clock):
        """Match a turn heard in privacy against the local phrases, then drop it.

        Called with the lock held. Emits at most one content-free `privacy` event: "exit"
        for a named exit by the enrolled owner (see `_may_exit`), or "status" for a status
        question or an owner-verified exit vetoed by the final VAD probe.
        Nothing else does anything: a stop phrase is a no-op, since nothing is playing or
        being recorded. A matcher failure counts and matches nothing; its exception, which
        might carry the words, never leaves here.
        """
        self._private_counts["discarded"] += 1
        try:
            kinds = privacy_phrase(
                turn.text,
                self._addressing,
                recognition_complete=turn.recognition_complete,
                open_name=True,
                split_join=self._private_name_join,
            )
        except Exception:  # noqa: BLE001 - the words must never reach an error or a log
            kinds = frozenset()
            self._private_counts["failed"] += 1
            self._clear_exit_audio()
        split, self._private_name_end = self._armed_name_end(), None
        allowed, reason, feedback_owner = (
            self._revalidate_exit(checks, turn, inferred)
            if checks is not None and checks.split == split
            else (False, "voice_unavailable", False)
        )
        self._voice_generation += 1
        # Only a turn heard entirely since the mode last went on, while it is still on, is
        # matched at all (#242 round 23, see `transcript`): one heard in an earlier private
        # period and released late can never end this one, answer its status or be counted.
        remainder = "exit" not in kinds and "rest" in kinds and _completes_split(turn, split)
        named = "exit" in kinds or remainder
        status = "status" in kinds
        join = None
        if not named and "name" in kinds:
            ending = turn.text.rstrip(" \t")
            if ending.endswith(("...", "…")):
                join = "..."
            elif ending[-1].isalnum() or ending.endswith(("'", "’")):
                join = ""
            else:
                join = ","
        name = self._private_name_checks if remainder else None
        if name is None:
            self._clear_private_name()
        if (
            (named or join is not None)
            and checks
            and checks.split == split
            and checks.defer_verification
        ):
            ticket = replace(
                checks,
                turn=replace(turn, text="", exit_timings=(), defer_exit=None),
                generation=self._voice_generation,
            )
            candidate = _DeferredPrivateExit(
                ticket, self._duck_spans[-1], status, join, name, emission_clock
            )
            self._deferred_private_exit = candidate
            turn.defer_exit(lambda at_ms: self._resolve_private_exit(candidate, at_ms))
            return
        if named:
            self._clear_exit_audio(turn)
            if name is not None and not self._name_evidence_current(name):
                allowed, reason = False, "voice_unavailable"
            self._clear_private_name()
            if allowed and turn.acoustic_span_ms is None:
                self._emit_private_exit()
                return
            self._count_exit_refused(reason or "voice_unavailable")
        elif join is not None:
            if allowed and turn.acoustic_span_ms is None:
                self._arm_name(checks, join, feedback_eligible=feedback_owner and not status)
            else:
                self._private_counts["exit_name_refused"] += 1
                self._count_exit_refused(reason or "voice_unavailable")
        elif "rest" in kinds:
            self._private_counts["exit_unnamed"] += 1
        self._clear_exit_audio(turn)
        if status:
            self._emit_private_status()

    def _arm_name(self, checks, join, *, feedback_eligible):
        turn = checks.turn
        self._private_name_end = turn.acoustic_span_ms[1] if turn.acoustic_span_ms else turn.end_ms
        self._private_name_join = join
        self._private_name_checks = replace(
            checks,
            exit_feedback_eligible=feedback_eligible,
            generation=self._voice_generation,
            turn=replace(turn, text="", exit_timings=(), exit_available=None, defer_exit=None),
        )

    def _emit_private_status(self):
        self._private_counts["status"] += 1
        self._emit("privacy", action="status")

    def _emit_private_exit(self):
        self._private_counts["exit"] += 1
        self._emit("privacy", action="exit")

    @staticmethod
    def _exit_available(turn):
        try:
            return turn.exit_available is not None and turn.exit_available() is True
        except Exception:  # Private guard failures never expose content.
            return False

    def _settle_private_exit(self, candidate, at_ms, *, exited=False):
        if self._deferred_private_exit is candidate:
            self._deferred_private_exit = None
        if (
            candidate.status
            and not exited
            and self._active
            and self._duck
            and candidate.privacy_span is self._duck_spans[-1]
        ):
            if candidate.emission_clock is not None:
                self._now = max(self._now, candidate.emission_clock())
            elif at_ms is not None:
                self._now = max(self._now, at_ms)
            self._emit_private_status()

    def _resolve_private_exit(self, candidate, at_ms):
        checks, join, name = candidate.checks, candidate.join, candidate.name
        turn = checks.turn
        with self._lock:
            if (
                not self._active
                or not self._in_current_privacy(turn)
                or not self._voice_checks_current(checks, turn, checks.inferred)
            ):
                self._clear_exit_audio(turn)
                self._settle_private_exit(candidate, at_ms)
                return
            if (
                at_ms is None
                or not self._exit_available(turn)
                or (name is not None and not self._name_evidence_current(name))
            ):
                self._clear_private_name()
                self._clear_exit_audio(turn)
                self._count_exit_refused("voice_unavailable")
                if join is not None:
                    self._private_counts["exit_name_refused"] += 1
                self._settle_private_exit(candidate, at_ms)
                return
            binding = self._binding_exit_check(turn, checks.inferred)
        outcome, origin = self._exit_approval(turn, checks.inferred, binding=binding)
        checks = replace(checks, exit=outcome, exit_origin=origin)
        with self._lock:
            if not self._active or not self._voice_checks_current(checks, turn, checks.inferred):
                self._settle_private_exit(candidate, at_ms)
                return
            allowed, reason, feedback_owner = self._revalidate_exit(checks, turn, checks.inferred)
            if name is not None and not self._name_evidence_current(name):
                allowed, reason = False, "voice_unavailable"
                feedback_owner = False
            self._clear_private_name()
            if allowed:
                if join is None:
                    self._now = max(self._now, at_ms)
                    self._settle_private_exit(candidate, at_ms, exited=True)
                    self._emit_private_exit()
                    return
                self._arm_name(
                    checks, join, feedback_eligible=feedback_owner and not candidate.status
                )
            else:
                if join is not None:
                    self._private_counts["exit_name_refused"] += 1
                self._count_exit_refused(reason)
                if (
                    join is None
                    and feedback_owner
                    and (name is None or name.exit_feedback_eligible)
                ):
                    self._emit_exit_feedback(candidate, checks)
            self._settle_private_exit(candidate, at_ms)

    def _emit_exit_feedback(self, candidate, checks):
        turn = checks.turn
        first = candidate.name.turn if candidate.name is not None else turn
        start_ms = min(first.start_ms, (first.acoustic_span_ms or (first.start_ms,))[0])
        end_ms = max(turn.end_ms, turn.acoustic_span_ms[1])
        playback_through = self._playback_veto_through
        if (
            candidate.status
            or self._deferred_private_exit is not candidate
            or not self._voice_checks_current(checks, turn, checks.inferred)
            or not self._in_current_privacy(turn)
            or (turn.speaker_id is not None and not self._binding_unchanged(checks, turn))
            or candidate.playback_excluded
            or self._playback_scopes
            # The watermark also covers end-only reports with no retained span.
            or (playback_through >= 0 and start_ms <= playback_through + PLAYBACK_MARGIN_MS)
            or self._playback_overlaps(start_ms, end_ms)
            or (self.self_voice is not None and self.self_voice.playback_since(start_ms))
            # Re-offers of finalized turns keep their audio times. Do not change
            # matching or scoring when a turn is too old to dedupe its feedback.
            or turn.end_ms <= self._private_seen_through
        ):
            return
        now = monotonic()
        if now - self._last_exit_feedback >= PRIVACY_EXIT_FEEDBACK_SECONDS:
            self._emit_private_status()
            self._last_exit_feedback = now

    def _revalidate_exit(self, checks, turn, inferred):
        outcome = checks.exit
        feedback_owner = False
        if outcome[0]:
            allowed, reason = self._binding_exit_check(turn, inferred)
            if checks.exit_origin == "binding":
                if not allowed or not self._binding_unchanged(checks, turn, require_revision=True):
                    outcome = False, reason or "voice_unavailable"
            elif checks.exit_origin == "voice":
                if not allowed and reason in {"inferred", "playback", "no_owner_check"}:
                    outcome = False, reason
            else:
                outcome = False, "voice_unavailable"
            # The refusal token groups a settled non-enrolled participant ("unknown")
            # with unbound labels. The saved snapshot distinguishes them without
            # another lookup. Feedback still checks that the snapshot is current.
            unbound = False
            if reason == "unbound" and checks.binding is not None:
                _, binding = checks.binding[3]
                unbound = binding is None or binding[0] == "insufficient"
            feedback_owner = outcome[0] and (
                allowed or unbound or (reason == "unlabelled" and turn.speaker_id is None)
            )
        if outcome[0] and turn.acoustic_span_ms is not None:
            # The worker can die while the isolated owner check runs outside
            # the lock. Both the full exit and a split name need a live judge.
            if not self._exit_available(turn):
                outcome = False, "voice_unavailable"
        if outcome[0] and not self._voice_checks_current(checks, turn, inferred):
            outcome = False, "voice_unavailable"
            feedback_owner = False
        return (*outcome, feedback_owner)

    def _in_current_privacy(self, turn):
        """Whether `turn` was heard entirely since privacy last went on, and it is still on
        (#735 S-1). Called with the lock held."""
        return self._duck and bool(self._duck_spans) and turn.start_ms >= self._duck_spans[-1][0]

    def _may_exit(self, turn, inferred):
        """Whether `turn` may leave privacy: an enrolled-owner binding OR this turn's
        isolated owner-voice check, with no inferred words or host playback. A configured
        owner label alone never suffices. Called only for matched candidates; never raises.
        """
        return self._exit_check(turn, inferred)[0]

    def _count_exit_refused(self, reason):
        self._private_counts["exit_refused"] += 1
        self._private_counts[f"exit_refused_{reason}"] += 1

    def _clear_exit_audio(self, turn=None):
        clear = getattr(self._priority, "clear_exit_audio", None)
        if callable(clear):
            with contextlib.suppress(Exception):
                if turn is None:
                    clear()
                else:
                    clear(turn)

    def _exit_check(self, turn, inferred, *, binding=None):
        return self._exit_approval(turn, inferred, binding=binding)[0]

    def _exit_approval(self, turn, inferred, *, binding=None, match=None):
        """Check binding OR this turn's voice, retaining the conservative prechecks.

        Always erase candidate audio, even if a binding passes or a precheck refuses.
        """
        try:
            if binding is None:
                with self._lock:
                    binding = self._binding_exit_check(turn, inferred)
            allowed, reason = binding
            if reason in {"inferred", "playback", "no_owner_check"}:
                return (False, reason), None
            if allowed and turn.acoustic_span_ms is None:
                return (True, None), "binding"
            voice = getattr(self._priority, "exit_voice", None)
            if callable(voice):
                outcome = voice(turn, match)
                if outcome == "pass":
                    return (True, None), "voice"
                if outcome in {"voice_below_threshold", "voice_unavailable"}:
                    return (False, outcome), None
            return (False, reason or "voice_unavailable"), None
        except Exception:  # noqa: BLE001 - private exceptions may contain words
            return (False, "voice_unavailable"), None
        finally:
            self._clear_exit_audio(turn)

    def _exit_precheck(self, turn, inferred):
        if inferred:
            return "inferred"
        if not self._per_turn or not callable(getattr(self._priority, "enrolled_owner", None)):
            return "no_owner_check"
        candidate = self._deferred_private_exit
        if (
            candidate is not None and candidate.checks.turn is turn and candidate.playback_excluded
        ) or any(self._playback_excludes(turn, span) for span in self._playbacks):
            return "playback"
        return None

    @staticmethod
    def _playback_excludes(turn, span):
        start, end = span
        return start - PLAYBACK_MARGIN_MS <= turn.end_ms and (
            end is None or turn.start_ms <= end + PLAYBACK_MARGIN_MS
        )

    def _binding_exit_check(self, turn, inferred):
        """The existing binding decision, with a fixed, content-free refusal token.

        Diagnostic lookups happen only after refusal and cannot grant an exit.
        """
        reason = self._exit_precheck(turn, inferred)
        if reason:
            return False, reason
        try:
            result = self._priority.enrolled_owner(turn)
            if result is True:
                return True, None
            explain = getattr(self._priority, "enrolled_owner_refusal_reason", None)
            if callable(explain):
                reason = explain(turn)
                if reason in EXIT_REFUSAL_REASONS:
                    return False, reason
            if result is None:
                return False, "unlabelled" if turn.speaker_id is None or turn.overlap else "unbound"
            return False, "not_owner"
        except Exception:  # noqa: BLE001 - identification never fails the session
            return False, "error"

    def heard_ducked(self, turn):
        """Whether `turn` was heard in duck mode: it is on now (a turn accepted while it is
        on counts, whenever it was said), or the turn's span overlaps a span it was on.

        A turn joined from pieces said before and after a change counts as heard in duck
        mode, so the mode's end never releases speech heard during it, held or joined. The
        on edge is inclusive (a turn ending as it went on counts) and the off edge is
        exclusive: the off is stamped at or after the end of all audio received by then,
        so a piece heard in duck mode ends at or before it and, unless it is empty, starts
        before it; speech starting at the off was heard after it. An empty piece exactly at
        the off may have ended there, so it counts (#238, fail closed). A span [t, t] (on
        and off with no audio between) covers nothing.
        """
        with self._lock:
            return self._duck or any(
                turn.end_ms >= on_ms
                and (
                    off_ms is None
                    or turn.start_ms < off_ms
                    or turn.start_ms == turn.end_ms == off_ms
                )
                for on_ms, off_ms in self._duck_spans
                if off_ms is None or off_ms > on_ms
            )

    def forget_speakers(self, *, now_ms):
        """Drop everything held per speaker label (hailing-station #735 S-1): when privacy
        ends the diarizer starts afresh, so a label may now name someone else. The roles fixed
        per label, the engaged speaker and a lapsed engagement a reply could revive, cool-downs,
        explicit ends, appendix windows, and delivered requests a later dismissal by label could
        withdraw: none may carry to a voice that inherits the label (round 16).

        `now_ms` is the stream time of the forget, on the received-audio clock turns are timed
        in, and is required, like `duck`'s. A conversation engaged when the speakers are
        forgotten (a public request after the exit, engaged before the fresh diarizer took
        over) is ended aloud (rightyo#244): `conversation` back to `ambient`, reason `timeout`
        (no turn named), `at_ms` = `now_ms`, said once everything is dropped, so a failed emit
        (a full backlog raises) cannot leave the forget half done. The host is always told."""
        integer(now_ms, "now_ms")
        with self._lock:
            self._voice_generation += 1
            self._clear_private_name()
            self._clear_exit_audio()
            for ticket in self._pending_voiceprints.values():
                ticket.cancel("no_turn_embedding")
            ended = (
                self._engaged["speaker_id"] if self._engaged is not None and self._active else None
            )
            self._cue_voices.clear()
            self._pending_presence.clear()
            # Keep settled per-turn verdicts, then drop the references to old labels.
            for key in tuple(self._presence_checks):
                self._decide_presence(self._pending[key][0], include_pending=False)
            self._roles.clear()
            self._request_outcomes.clear()
            self._request_outcome_ends.clear()
            self._pending_ack = None
            self._engaged = None
            self._dormant = None
            self._cooldowns.clear()
            self._ended.clear()
            self._appendix_from.clear()
            self._delivered.clear()
            self._pending_guest_bindings.clear()
            # A turn accepted under the old labels and decided later keeps nothing by its label
            # either (round 17): its request still goes, without engagement, appendix,
            # explicit end, cool-down or a withdrawable record.
            self._label_stale = set(self._pending)
            if self._spoken_replies is not None:
                self._spoken_replies.pending_owners.clear()
            # #242 round 25: nothing derived after the forget names a label from before it,
            # or a role only that label gave: not a formed request's context or a role
            # question's past turns (`_old_labels`), not the latest request a later decision
            # is told of, nor a pending turn's withdrawal, whose `dismiss` is still to come.
            self._old_labels.update(self._seen)
            if self.last_request is not None:
                self.last_request = (*self.last_request[:3], None)
            for key, fields in self._withdrawn.items():
                self._withdrawn[key] = _unlabelled(fields)
            if not self._labels_renewed and self._report is not None:
                # Counts and states only: which labels, never.
                with contextlib.suppress(Exception):
                    self._report(
                        "speakers forgotten: configured owner and trusted labels give no role "
                        "until the session restarts"
                    )
            self._labels_renewed = True
            if ended is not None:
                # As at the privacy entry: the host refuses an `at_ms` after `emitted_at_ms`.
                self._now = max(self._now, now_ms)
                self._emit(
                    "conversation",
                    state="ambient",
                    reason="timeout",
                    speaker_id=ended,
                    at_ms=now_ms,
                )

    @property
    def ducked(self):
        """Whether duck mode is on now (see `duck`)."""
        with self._lock:
            return self._duck

    def _media_for(self, turn):
        """Whether media mode applies to `turn`: whether it was on when the turn was accepted.

        Only that snapshot counts (Codex review of #196), so a change while a hosted decision
        is pending applies to neither direction: a turn heard during the show stays gated after
        the host turns it off, and a request made just before the owner turns it on still stands.
        """
        return turn.utterance_id in self._media_turns

    def _media_attends(self, turn, authority):
        """Whether an attend turn passes media mode's bar (see `media`)."""
        named = self._named(turn)
        return named and (self._priority is None or authority == "owner")

    def _media_blocks(self, turn, authority):
        """Whether media mode rejects this turn if considered for attention."""
        return self._media_for(turn) and not self._media_attends(turn, authority)

    def _meeting_for(self, turn):
        """Acceptance-time snapshot, in both directions, just like `_media_for` (#227)."""
        return turn.utterance_id in self._meeting_turns

    def _meeting_attends(self, turn, authority):
        """Meeting's bar (#227): media's bar plus a labelled owner, with no exception for a
        session without speaker roles. Passing it implies passing media's, so meeting with
        media on is exactly as strict as meeting alone.
        """
        return (
            turn.speaker_id is not None
            and authority == "owner"
            and self._media_attends(turn, authority)
        )

    def _meeting_blocks(self, turn, authority):
        """Whether meeting mode rejects this turn if considered for attention."""
        return self._meeting_for(turn) and not self._meeting_attends(turn, authority)

    def _owner_vocative_bar(self, turn, role):
        """Content-free result for #292; this grants attention only, never authority."""
        try:
            if role != "owner":
                return "not_owner"
            check = getattr(self._priority, "enrolled_owner", None)
            if (
                not self._voiceprinted(turn)
                or self._current_role(turn, role) != "owner"
                or not callable(check)
                or check(turn) is not True
            ):
                return "not_voiceprinted"
            end = _starts_named_end(turn.text, self._addressing)
            if end is None:
                return "not_vocative"
            head = self._diarized_heads.get(turn.utterance_id)
            if head is None or head[0] != turn.end_ms:
                words = turn.word_attribution
                # A restart can replace the inferred words while the original inference
                # flag still withholds authority. Only the retained words qualify here.
                if (
                    words is not None
                    and words.strict_word_count > 0
                    and words.inferred_word_count == 0
                    and words.strict_speakers == {turn.speaker_id}
                    and self._priority.matches_owner_turn(turn) is True
                ):
                    return "owner_vocative_fallback"
                return "head_unknown"
            return "owner_vocative" if end <= head[1] else "name_inferred"
        except Exception:  # noqa: BLE001 - attribution failures never grant attention
            return "head_unknown"

    def _attention_blocked(self, turn, authority, role):
        """The rejecting bar: explicit meeting, media, then automatic meeting, or None.

        Decide once so direct attends and both promotions use the same vocative verdict.
        """
        if self._meeting_blocks(turn, authority):
            return "meeting"
        if self._media_blocks(turn, authority):
            return "media"
        if self._automatic_meeting(turn) and not self._meeting_attends(turn, authority):
            reason = self._owner_vocative_bar(turn, role)
            passed = reason in {"owner_vocative", "owner_vocative_fallback"}
            if role is not None and self._report is not None:
                # The tool report sink adds `rightyo:` on stderr; no words or labels.
                with contextlib.suppress(Exception):
                    self._report(f"attention_{'passed' if passed else 'blocked'} reason={reason}")
            if not passed:
                return "others_present"
        return None

    def _meeting_promote(self, turn, authority, decision, evidence):
        """Explicit or automatic meeting: owner + name anywhere beats only abstention,
        never ignore/another agent. Inferred labels carry no authority.
        Kept separate from #251's start-of-turn promotion; an attend needs no promotion.
        The caller has already checked the shared attention bar.
        """
        mode = (
            "meeting"
            if self._meeting_for(turn)
            else ("others_present" if self._others_present_settled(turn) else None)
        )
        if (
            mode is not None
            and self._meeting_ask_anywhere
            and not self._duck
            and self._meeting_attends(turn, authority)
            and decision.label == "uncertain"
            and evidence["label"] == "uncertain"
        ):
            evidence["label"] = "attend"
            evidence["recipient_kind"] = "system"
            # Optional evidence, like `media`; strict hosts ignore unknown keys.
            evidence[mode] = "ask_anywhere"

    def _retire_request_outcome(self, request):
        self._request_outcomes.pop(request, None)
        self._request_outcome_ends.pop(request, None)
        if self._spoken_replies is not None:
            current = self._engaged or (self._dormant or {}).get("engaged")
            if current is not None and current["request_id"] == request:
                current.pop("answer_owner", None)
                current.pop("spoken_answers", None)
        if self._pending_ack is not None and self._pending_ack.get("request_id") == request:
            self._pending_ack = None

    def request_outcome(self, value, now_ms, *, audio_ms=None):
        """Apply only a known request's monotonic lifecycle; acknowledge after application.

        A terminal outcome clears matching pending state, never playback or a newer request.
        Duplicate identical states are acknowledged without extending any window. Unknown,
        foreign, retired and backwards transitions have no effect and no acknowledgement.
        """
        value = validate_request_outcome(value)
        integer(now_ms, "now_ms")
        if audio_ms is not None:
            integer(audio_ms, "audio_ms")
        with self._lock:
            if not self.request_control or not self._active or value["session_id"] != self._session:
                return False
            self.expire(now_ms)
            if not self._active:
                return False
            request, state = value["request_id"], value["state"]
            previous = self._request_outcomes.get(request)
            playback = None
            if state == "reply_ended" and (previous is None or previous in TERMINAL):
                # A late actual end may close only its own echo span, never revive a request.
                at = now_ms if audio_ms is None else audio_ms
                if self._spoken_replies is not None and request in self._spoken_replies.playing:
                    self._playback_veto_through = max(self._playback_veto_through, self._now, at)
                    self._spoken_replies.report("ended", request, at, None)
                span = self._playback_scopes.pop(request, None)
                if span is not None:
                    self._playback_veto_through = max(self._playback_veto_through, self._now)
                    span[1] = now_ms
                    playback = "ended"
            if previous is None or (previous in TERMINAL and state != previous):
                return OutcomeApplied(False, playback)
            if state == "accepted" and previous not in {"pending", "accepted"}:
                return False
            if state.startswith("reply_") and previous not in {"accepted", "reply_started", state}:
                return False
            self._now = max(self._now, now_ms)
            if not self._scoped_replies:
                # Negotiation retires legacy semantic authority (an ack may already play).
                # Its physical spans remain until their own actual end is reported.
                self._asked_at = self._replied_at = None
                self._legacy_requests.clear()
                self._legacy_playback_request = None
                for engagement in (self._engaged, (self._dormant or {}).get("engaged")):
                    if engagement is not None:
                        engagement.pop("replying_since", None)
                        engagement.pop("spoken_answers", None)
                if self._spoken_replies is not None:
                    self._spoken_replies.legacy_pending.clear()
                    self._spoken_replies.last_delivered = None
                    for pending in self._spoken_replies.pending_owners.values():
                        pending.answer = None
            self._scoped_replies = True
            result = OutcomeApplied(True)
            if state != previous:
                self._request_outcomes[request] = state
                if state == "accepted":
                    pass
                elif state in {"failed", "timed_out", "cancelled"}:
                    if (
                        self._pending_ack is not None
                        and self._pending_ack.get("request_id") == request
                    ):
                        self._pending_ack = None
                    if self._engaged is not None and self._engaged.get("request_id") == request:
                        # A failure is not a completed answer and cannot later revive engagement.
                        ended = self._engaged["speaker_id"]
                        self._engaged = None
                        self._asked_at = self._replied_at = None
                        self._emit(
                            "conversation",
                            state="ambient",
                            reason="request_ended",
                            speaker_id=ended,
                            at_ms=self._now,
                        )
                    if (
                        self._dormant is not None
                        and self._dormant["engaged"].get("request_id") == request
                    ):
                        self._dormant = None
                    if (
                        self.last_request is not None
                        and request == self._session + ":" + self.last_request[2]
                    ):
                        self.last_request = None
                    self._open.pop(request, None)
                    self._delivered.pop(request, None)
                elif state == "reply_published":
                    at = (
                        audio_ms
                        if self._spoken_replies is not None and audio_ms is not None
                        else now_ms
                    )
                    self._published(request, now_ms, value.get("asked", False), at)
                else:
                    # Scoped real reply reports are different from acknowledgement clips.
                    if (
                        self._pending_ack is not None
                        and self._pending_ack.get("request_id") == request
                    ):
                        self._pending_ack = None
                    result = OutcomeApplied(True, state.removeprefix("reply_"))
                    self.reply(
                        state.removeprefix("reply_"),
                        now_ms,
                        asked=value.get("asked", False),
                        request_id=request,
                        **({"audio_ms": audio_ms} if audio_ms is not None else {}),
                    )
            self._emit("request_outcome", request_id=request, state=state, version=1)
            return result

    def _published(self, request, now_ms, asked, at):
        """Exact host reply publication is answer completion, never physical playback."""
        if self._pending_ack is not None and self._pending_ack.get("request_id") == request:
            self._pending_ack = None
        self._open.pop(request, None)
        self._delivered.pop(request, None)
        current = self._engaged or (self._dormant or {}).get("engaged")
        if self._duck or current is None or current.get("request_id") != request:
            return
        self._lapse(at)
        current = self._engaged or self._revive(at)
        if current is not None:
            # Timed from confirmed publication, not claimed hearing. Pacing and physical
            # playback remain the host/client's responsibility, and create no echo span here.
            current.pop("replying_since", None)
            current["until_ms"] = max(current["until_ms"], at + self._conversation.window_ms)
            self._asked_at = now_ms if asked else None
            self._replied_at = now_ms

    @property
    def scoped_replies(self):
        with self._lock:
            return self._scoped_replies

    def _legacy_guest_reply(self, phase):
        """Pair legacy phases before updating echo spans or the owner's conversation."""
        if phase == "started" or "legacy" not in self._playback_scopes:
            # An end without a start has the same attribution problem as a new start.
            # With competing requests, only a scoped outcome can identify the answer.
            self._legacy_playback_request = (
                next(iter(self._legacy_requests)) if len(self._legacy_requests) == 1 else None
            )
            guests = [key for key, request in self._legacy_requests.items() if request.guest]
            self._legacy_echo_only = self._last_request_was_guest or bool(guests)
            if self._pending_ack is not None:
                # The sole guest's clip/answer cadence can release its own ack hold
                # even when a competing owner makes the reply itself ambiguous.
                self._pending_ack["guest_playback"] = guests == [self._pending_ack["request_id"]]
        request = self._legacy_requests.get(self._legacy_playback_request)
        if request is not None and not self._duck and request.completed_by(phase):
            del self._legacy_requests[self._legacy_playback_request]
        return self._legacy_echo_only

    def reply(self, phase, now_ms, asked=False, *, request_id=None, audio_ms=None):
        """The host's report that the assistant's spoken reply `started` or `ended` (#124).

        While engaged, a playing reply holds the window open, and its end restarts the
        window from that moment, so follow-ups are timed from the end of what was spoken,
        not from the request. Ignored when conversation mode is off or nothing is engaged.

        With acknowledgement gating on, a reply that starts after an acknowledgement's own
        clip has ended answers it (#122), so the next request may be acknowledged again.
        `asked` (#199): the reply ended with a question to the owner, so an answer-shaped
        follow-up ("yes", "go ahead") carries its own cue until the next reply starts.

        Emits nothing.
        """
        with self._lock:
            if phase not in {"started", "ended"} or type(asked) is not bool:
                raise ContractError("invalid reply phase")
            if asked and phase != "ended":
                raise ContractError("invalid reply phase")
            integer(now_ms, "now_ms")
            at = now_ms if audio_ms is None else integer(audio_ms, "audio_ms")
            if self._spoken_replies is None:
                at = now_ms
            # Once a host opts into request identity, unscoped playback (ack clips included)
            # cannot revive, answer or extend any request. Echo spans remain recorded below.
            current = self._engaged or (self._dormant or {}).get("engaged")
            unscoped = self._scoped_replies and (
                request_id is None or current is None or current.get("request_id") != request_id
            )
            guest_reply = (
                self._active
                and not self._scoped_replies
                and request_id is None
                and self._conversation is not None
                and self._conversation.require_guest_address
                and self._legacy_guest_reply(phase)
            )
            if self._active and self._spoken_replies is not None:
                clip_request = request_id
                pending = self._spoken_replies.legacy_pending
                if not self._scoped_replies and not self._duck:
                    last = self._spoken_replies.last_delivered
                    if not pending or (len(pending) == 1 and last in pending):
                        clip_request = last
                if len(self._spoken_replies.closed) == MAX_PLAYBACKS:
                    prior = self._spoken_replies.playing.get(request_id)
                    if phase == "ended" or (prior is not None and prior[0] < at):
                        self._playback_veto_through = max(
                            self._playback_veto_through, self._now, now_ms
                        )
                started_for = self._spoken_replies.report(phase, request_id, at, clip_request)
                if not self._scoped_replies and asked and not self._duck:
                    # An ambiguous guest clip cannot resolve an outstanding owner request.
                    if (
                        not guest_reply
                        or clip_request == started_for == self._legacy_playback_request
                    ):
                        pending.discard(started_for)
            if self._active and not unscoped and not guest_reply and not self._duck:
                self._asked_at = now_ms if asked else None
                if self._replied_at is None:
                    # The first phase reported since the request: a host may forward only
                    # a reply's end, and then it had begun by then.
                    self._replied_at = now_ms
            if self._active:
                # The assistant's own audio, so its echo is never taken for a person's answer.
                scope = request_id or "legacy"
                # Keep both clocks and the most recent eviction even for transcripts
                # that have yet to arrive. End-only reports are playback evidence too.
                self._playback_veto_through = max(self._playback_veto_through, at, now_ms)
                if phase == "started":
                    old = self._playback_scopes.pop(scope, None)
                    if old is not None:
                        old[1] = now_ms
                        if guest_reply:
                            self._end_replaced_hold(at)
                    if len(self._playback_scopes) >= MAX_PLAYBACKS:
                        # An evicted open scope no longer has a provable end.
                        self._playback_veto_through = float("inf")
                        del self._playback_scopes[next(iter(self._playback_scopes))]
                    span = [now_ms, None]
                    if len(self._playbacks) == MAX_PLAYBACKS:
                        # A confirming candidate keeps its veto through deque eviction.
                        evicted = self._playbacks[0]
                        edge = self._now if evicted[1] is None else evicted[1] + PLAYBACK_MARGIN_MS
                        self._playback_veto_through = max(
                            self._playback_veto_through, self._now, edge
                        )
                        candidate = self._deferred_private_exit
                        if candidate is not None and self._playback_excludes(
                            candidate.checks.turn, evicted
                        ):
                            candidate.playback_excluded = True
                        name = self._private_name_checks
                        if name is not None and self._playback_excludes(name.turn, evicted):
                            self._clear_private_name()
                    self._playbacks.append(span)
                    self._playback_scopes[scope] = span
                else:
                    span = self._playback_scopes.pop(scope, None)
                    if span is not None:
                        span[1] = now_ms
            if unscoped:
                return
            if guest_reply:
                self.expire(now_ms)
                if not self._duck and self._pending_ack and self._pending_ack.get("guest_playback"):
                    self._answer_ack(phase)
                return
            if self._duck:
                # Privacy keeps the public conversation but suppresses its events.
                # Reconcile only a hold already created publicly: a private start must
                # not engage or revive a conversation, nor leave a new hold behind.
                if (
                    self._active
                    and self._conversation is not None
                    and current is not None
                    and phase == "ended"
                    and "replying_since" in current
                ):
                    current.pop("replying_since")
                    current["until_ms"] = max(
                        current["until_ms"], at + self._conversation.window_ms
                    )
                return
            if self._active and self._pending_ack is not None:
                self._answer_ack(phase)
            engaged = self._engaged
            if self._conversation is None:
                return
            if not self._active:
                self._reply_note(phase, "inactive", None)
                return
            # The stream clock moves with the report through the normal expiry path, so
            # anything emitted here is stamped no earlier than the time it names (haild
            # requires at_ms <= emitted_at_ms) and content past retention is reclaimed first.
            self.expire(now_ms)
            if engaged is not None and at >= self._window_end(engaged):
                # Lapsed already, though no decision has said so yet: say so now.
                self._lapse(at)
                engaged = None
            if engaged is None:
                engaged = self._revive(at)
                if engaged is None:
                    self._reply_note(phase, "not_engaged", None)
                    return
                action = "revived"
            else:
                action = None
            if self._spoken_replies is not None:
                confirmed = (
                    phase == "ended"
                    and clip_request == started_for == engaged["request_id"]
                    and (self._scoped_replies or (request_id is None and asked))
                )
                self._spoken_replies.note_answer(engaged, at, asked if confirmed else None)
            if phase == "started":
                engaged.setdefault("replying_since", at)
                self._reply_note(phase, action or "held", self._window_end(engaged) - at)
            else:
                engaged.pop("replying_since", None)
                engaged["until_ms"] = max(engaged["until_ms"], at + self._conversation.window_ms)
                self._reply_note(phase, action or "extended", self._window_end(engaged) - at)

    def _end_replaced_hold(self, now_ms):
        """The replacement start is the physical end of the preceding owner reply."""
        engaged = self._engaged
        if engaged is None or "replying_since" not in engaged:
            return
        deadline = self._window_end(engaged)
        del engaged["replying_since"]
        if now_ms >= deadline:
            # A guest report cannot revive a hold that already reached its time cap.
            engaged["until_ms"] = deadline
        else:
            engaged["until_ms"] = max(engaged["until_ms"], now_ms + self._conversation.window_ms)

    def _forget_dormant(self, turn, reason):
        """An explicit end by the lapsed speaker, even after the lapse, is never revived (#158).

        So does an unattributed closing (#167). Either counts only when said after the
        speaker's latest request in the lapsed engagement (`_closing_floor`): an older end
        decided late never forgets the newer conversation.
        """
        dormant = self._dormant
        if dormant is None:
            return
        engaged = dormant["engaged"]
        if self._ends_for(turn, engaged, reason) and turn.start_ms >= self._closing_floor(engaged):
            self._dormant = None
            self._mark_ended(engaged["key"], turn)

    def _end_revived(self, turn, reason):
        """An explicit end decided after a reply revived its speaker's lapsed conversation
        ends the revival (rightyo#158): the turn predates the revival, so it is no follow-up,
        but it was said to the conversation the reply revived. Emits nothing, as reviving
        emitted nothing."""
        engaged = self._engaged
        if (
            engaged is not None
            and "revived_over_ms" in engaged
            and self._ends_for(turn, engaged, reason)
            and engaged["revived_over_ms"] <= turn.start_ms < engaged["from_ms"]
        ):
            self._engaged = None
            self._mark_ended(engaged["key"], turn)
            if self._report is not None:
                try:
                    self._report(f"revival action=ended reason={reason}")
                except Exception:  # noqa: BLE001
                    pass

    def _revive(self, now_ms):
        """A spoken reply re-engages the speaker whose conversation lapsed by timeout within
        REVIVE_WINDOW_MS (rightyo#158): the assistant spoke to them again, so their answer is a
        follow-up. Only speech after the reply counts. An explicit end (closing, dismissal,
        another person) left nothing dormant. Emits nothing: engagement events name a request."""
        dormant = self._dormant
        if self._duck or dormant is None or now_ms - dormant["at_ms"] > REVIVE_WINDOW_MS:
            return None
        self._dormant = None
        engaged = {
            key: value for key, value in dormant["engaged"].items() if key != "replying_since"
        }
        # Any explicit end said since the lapsed engagement began, decided only after this
        # reply, ends the revival (`_end_revived`). A revival of a revival keeps the first
        # boundary (`_lapse` carries it), or the end of a request said since (`_engage`).
        engaged.setdefault("revived_over_ms", engaged["from_ms"])
        engaged["from_ms"] = engaged["until_ms"] = now_ms
        self._engaged = engaged
        return engaged

    def _reply_note(self, phase, action, left_ms):
        """The content-free reply-report diagnostic (rightyo#158): the phase, what it did to
        the conversation window, and how long the window then had left. Best-effort."""
        if self._report is None:
            return
        left = "none" if left_ms is None else str(left_ms)
        try:
            self._report(f"reply phase={phase} action={action} window_left_ms={left}")
        except Exception:  # noqa: BLE001
            pass

    def _answer_ack(self, phase):
        """Track the pending acknowledgement through the host's playback reports (#122).

        The host reports every playback, the acknowledgement clip included, so the first
        `started` after an acknowledgement is usually that clip. A `started` clears the
        pending acknowledgement only after an `ended` has been heard: clip, then answer.
        When the reports run together (a host collapsing a burst to its last phase, or one
        continuous playback), the answer is not told apart and the window decides instead.
        """
        if phase == "ended":
            self._pending_ack["heard_end"] = True
        elif self._pending_ack["heard_end"]:
            self._pending_ack = None

    def _hold_ack(self, turn, request_id):
        """Hold an emitted acknowledgement as pending until answered or the window ends."""
        window = self._acknowledgement.dedup_window_ms
        if window > 0:
            # Only reached with nothing pending or a lapsed hold (an acknowledged turn
            # never starts inside a pending window), so this never shortens a hold.
            self._pending_ack = {
                "until_ms": turn.end_ms + window,
                "heard_end": False,
                "request_id": request_id,
            }

    def _lapse(self, now_ms):
        """Return to ambient once stream time passes the engagement window (#82)."""
        engaged = self._engaged
        if not self._duck and engaged is not None and now_ms >= self._window_end(engaged):
            self._engaged = None
            # A question belongs to its conversation (#199); a revival starts a new reply.
            self._asked_at = None
            self._replied_at = None
            self._dormant = {"engaged": engaged, "at_ms": self._window_end(engaged)}
            self._emit(
                "conversation",
                state="ambient",
                reason="timeout",
                speaker_id=engaged["speaker_id"],
                at_ms=self._window_end(engaged),
            )

    def _mark_ended(self, key, turn):
        """Record, for the speaker whose conversation `turn` ended, the end's start (#167).

        `key` is the ended engagement's, which an unattributed closing's turn lacks. Each
        speaker's boundary only moves forward. Beyond MAX_ENDED_SPEAKERS, the least recently
        ended speaker with no turn awaiting its decision is dropped: fewer turns than that
        can be pending (`_pending` holds at most 32), so one always qualifies, and a
        boundary a pending request may still need is never lost.
        """
        previous = self._ended.pop(key, None)
        self._ended[key] = turn.start_ms if previous is None else max(previous, turn.start_ms)
        if len(self._ended) > MAX_ENDED_SPEAKERS:
            waiting = {self._cooldown_key(self._facts(t)) for t, *_ in self._pending.values()}
            stale = next(k for k in self._ended if k not in waiting)
            del self._ended[stale]

    def _disengage(self, turn, reason):
        """Return the engaged speaker to ambient because of their own `turn`, or because of
        an unattributed closing inside the window (#167)."""
        # An engagement whose window ended before this turn began lapses first, so an end
        # said just after the window (the stop-phrase fast path, before any decision has
        # lapsed it) still forgets it rather than leaving it to be revived (#158).
        self._lapse(turn.start_ms)
        self._forget_dormant(turn, reason)
        unattributed = reason == "closed" and self._unattributed_closing(turn)
        if self._engaged is None or not (unattributed or self._engaged_with(turn)):
            own = self._cooldown_key(self._facts(turn))
            if own is not None:
                # Not the engaged speaker (another holds the engagement, or none does): the
                # end still bounds the speaker's own older requests (#167), as when decided.
                self._mark_ended(own, turn)
            return
        if turn.start_ms < self._closing_floor(self._engaged):
            # Said before the speaker's newer request, decided out of order after it (#167):
            # it ended the conversation that request has since moved past, not this one.
            return
        speaker_id = self._engaged["speaker_id"]
        self._asked_at = None
        self._replied_at = None
        self._mark_ended(self._engaged["key"], turn)
        self._engaged = None
        # An explicit end is never revived by a later reply.
        self._dormant = None
        self._emit(
            "conversation",
            state="ambient",
            reason=reason,
            # The engaged speaker's label, which an unattributed closing's turn lacks.
            speaker_id=speaker_id,
            utterance_id=turn.utterance_id,
            at_ms=turn.end_ms,
        )

    def _engage(self, turn, request_id, role=None, owner=None):
        """Engage a request's speaker, or extend their window; one speaker at a time.

        With live identification roles (#113), an engaged owner or trusted speaker keeps
        the engagement for their window: another speaker's request is still delivered, but
        does not move the engagement to them.
        """
        key = self._cooldown_key(self._facts(turn))
        # Equal timestamps are legal. Preserve causal transcript order for distinct turns,
        # even when their decisions complete in the opposite order (native review #263).
        ordinal = next((i for i, name in enumerate(self._seen) if name == turn.utterance_id), -1)
        order = (turn.end_ms, turn.start_ms, ordinal)
        if self._conversation is None or key is None or self._duck:
            # A public request decided while private is still delivered, but opens no
            # conversation, whose events would be timed by the private window (rightyo#244).
            return
        if turn.start_ms < self._ended.get(key, turn.start_ms):
            # Said before an explicit end of this speaker's conversation that was decided
            # first (#167): the request is still delivered, but does not re-open it.
            return
        until = turn.end_ms + self._conversation.window_ms
        if self._engaged is not None and order < self._engaged.get(
            "request_order", (self._engaged["from_ms"], -1, -1)
        ):
            # Decided out of order: an older request never takes the engagement from a
            # newer one (or shortens it).
            return
        if self._engaged is not None and self._engaged["key"] == key:
            # Each exchange extends the window; the state itself does not change. A new
            # request outranks any older end still to be decided against a revival (#158):
            # its end becomes the boundary. While engaged, [its end, from_ms) is empty, so it
            # ends nothing; after a later lapse, a revival keeps it (`_revive`'s setdefault).
            # It only moves forward: an older request decided late never lowers it.
            self._engaged["until_ms"] = max(self._engaged["until_ms"], until)
            self._engaged["revived_over_ms"] = max(
                self._engaged.get("revived_over_ms", turn.end_ms), turn.end_ms
            )
            if order > self._engaged.get("request_order", (self._engaged["from_ms"], -1, -1)):
                if self._scoped_replies:
                    self._engaged.pop("replying_since", None)
                self._engaged["request_id"] = request_id
                self._engaged["request_order"] = order
                if self._spoken_replies is not None:
                    self._engaged["answer_owner"] = owner
                    self._engaged.pop("spoken_answers", None)
            if self._per_turn:
                self._engaged["role"] = role
            return
        if (
            self._per_turn
            and self._engaged is not None
            and self._engaged.get("role") in {"owner", "trusted"}
            and role not in {"owner", "trusted"}
        ):
            # Enrolled precedence: the window has not lapsed (`_lapse` ran first).
            return
        self._dormant = None
        self._engaged = {
            "request_id": request_id,
            "request_order": order,
            "key": key,
            "speaker_id": turn.speaker_id,
            "from_ms": turn.end_ms,
            "until_ms": until,
        }
        if self._per_turn:
            self._engaged["role"] = role
        if self._spoken_replies is not None:
            self._engaged["answer_owner"] = owner
        self._emit(
            "conversation",
            state="engaged",
            reason="request",
            speaker_id=turn.speaker_id,
            utterance_id=turn.utterance_id,
            request_id=request_id,
            at_ms=turn.end_ms,
            until_ms=until,
        )

    def _follow_up_refusal(self, turn, role, decision, evidence, unavailable, owner, *, guest):
        """The refusal reason (None when eligible) and the probability floor used for this turn.

        `not_engaged` covers conversation mode off and any turn but the engaged speaker's
        within the window; every other token is about the engaged speaker's own turn (#153).
        """
        conversation = self._conversation
        if conversation is None or guest:
            return "not_engaged", None
        cue = self._spoken_reply_cue(turn, owner, decision)
        attend = decision.probabilities["attend"]
        floor = conversation.answer_follow_up_min_probability
        spoken_cue = cue if cue is not None and attend >= floor else None
        # A later clip can revive this same request after a pending turn has finished.
        # Its answer evidence below is bounded by the window at speech time.
        if not self._engaged_with(turn) and not spoken_cue:
            return "not_engaged", None
        bar = self._follow_up_bar(role)
        if self._meeting_for(turn):
            return "meeting", bar
        if self._media_for(turn):
            # Media mode: a show's dialogue in the window is never a follow-up.
            return "media", bar
        if evidence.get("others_present") is True:
            return "others_present", bar
        if unavailable is not None:
            return "unavailable", bar
        if evidence.get("answered_by_other"):
            # Another person answered it within the reply window, unnamed (#199).
            return "answered", bar
        if evidence["label"] != "uncertain":
            return "label", bar
        if decision.recipient not in {"system", "unknown"}:
            return "recipient", bar
        if attend < bar and not self._appendix(turn):
            if cue is not None:
                bar = min(bar, floor)
            if attend < bar:
                return "below_bar", bar
        if conversation.is_closing(turn.text):
            # A closing phrase ends the conversation; it is never a request of its own.
            return "closing", bar
        if (
            conversation.is_courtesy_only(turn.text)
            and not self._named(turn)
            and spoken_cue != "answer"
            and not self._question_pending(turn)
        ):
            # Courtesy alone is not a follow-up, even with appendix or cue waivers (#296).
            return "courtesy", bar
        presence_cue = (
            conversation.require_guest_address
            and self._others_present_restrict(turn)
            and attend < ASIDE_CUE_BELOW_ATTEND
            and possible_aside(turn.text)
        )
        if (conversation.require_cue or presence_cue) and not (
            spoken_cue
            or follow_up_cued(turn.text, self._addressing)
            or self._answers_question(turn)
            or (
                conversation.require_cue
                and (self._cue_waived(decision) or self._continues(turn, decision))
            )
        ):
            # Preserve the configured floor; an ambiguous aside around another
            # speaker still needs evidence that it continues this exchange.
            return ("no_cue" if conversation.require_cue else "no_cue_others"), bar
        if self._automatic_meeting(turn):
            # Like explicit meeting, automatic meeting never admits a follow-up. A named
            # owner abstention may already have passed the shared promotion above.
            return ("others_present" if self._named(turn) else "no_cue_others"), bar
        if role is not None and self._priority.priority.owner_only and role != "owner":
            # Owner-only mode never lets another speaker's turn become a request.
            return "owner_only", bar
        return None, bar

    def _cue_waived(self, decision):
        """Whether Jev's attend probability reaches the conversation's `cue_min_attend`."""
        bar = self._conversation.cue_min_attend
        return bar is not None and decision.probabilities["attend"] >= bar

    def _question_pending(self, turn):
        """Whether the assistant's question is pending when this turn starts."""
        asked = self._asked_at
        return asked is not None and turn.start_ms >= asked

    def _answers_question(self, turn):
        """Whether a turn starting after a reply that asked the owner a question answers it."""
        return self._question_pending(turn) and answer_shaped(turn.text)

    def _spoken_reply_cue(self, turn, pending, decision):
        """The request-bound linguistic cue, independent of the score being compared."""
        if (
            self._spoken_replies is None
            or decision.recipient != "system"
            or pending is None
            or pending.answer is None
            or self._engaged is None
            or pending.identity != self._engaged.get("answer_owner")
            or self._cooldown_key(self._facts(turn)) != self._engaged["key"]
        ):
            return None
        if (
            self._scoped_replies
            and self._request_outcomes.get(self._engaged["request_id"]) != "reply_ended"
        ):
            return None
        request, ended, asked = pending.answer
        if request != self._engaged["request_id"]:
            return None
        since_reply = turn.start_ms - ended
        if not (
            0 <= since_reply <= self._conversation.answer_follow_up_window_ms
            and since_reply < self._conversation.window_ms
            and ended >= self._engaged["request_order"][0]
        ):
            return None
        if self._spoken_replies.overlaps(turn, pending) or (
            self.self_voice is not None
            and self.self_voice.overlaps_spoken_reply(turn.start_ms, turn.end_ms)
        ):
            return None
        return spoken_reply_cue(turn.text, asked=asked)

    def _continues(self, turn, decision):
        """Whether the engaged speaker's own turn continues the exchange (#213): with
        `continuation_cue` on, it starts once the assistant began replying to the latest
        request (an acknowledgement clip's report counts), even over that reply, and Jev
        chose to attend it. The caller has already
        checked it is the engaged speaker's, inside the window; an unattributed turn or
        another speaker's never is."""
        replied = self._replied_at
        return (
            self._conversation.continuation_cue
            and replied is not None
            and turn.start_ms >= replied
            and (decision.attention_choice or decision.label) == "attend"
        )

    def _is_tag(self, turn):
        """Whether a request is a short tag on the latest one ("right?"), not its own (#199)."""
        last = self.last_request
        return (
            last is not None
            and len(turn.text.split()) <= TAG_MAX_WORDS
            and not mentions_name(self._addressing, turn.text)
            and 0 <= turn.start_ms - last[0] <= TAG_MS
            and turn.speaker_id in {None, last[3]}
        )

    def _follow_up_note(self, refusal, held, bar, decision):
        """The content-free diagnostic for an engaged speaker's undecided turn (#153): the
        outcome, the reason, Jev's attend probability and the bar in force. Never text or ids.

        `formed` means the turn became a request; `held` means it passed the follow-up checks
        but a cooldown, stop, dismissal, supersession or withdrawal kept it back. Values carry
        up to six significant digits, so a near miss never prints as a tie.
        """
        attend = decision.probabilities.get("attend", 0.0)
        outcome = "refused" if refusal else "held" if held else "formed"
        return (
            f"follow_up outcome={outcome} reason={refusal or held or 'passed'}"
            f" attend={attend:.6g} bar={bar:.6g}"
        )

    def _playback_overlaps(self, start_ms, end_ms):
        """Host-reported playback, including the shared echo margin (#199, #283)."""
        return any(
            start - PLAYBACK_MARGIN_MS <= end_ms
            and (end is None or start_ms <= end + PLAYBACK_MARGIN_MS)
            for start, end in self._playbacks
        )

    def _hear_other_voice(self, turn, role):
        """Record scored speech and freeze the public turn's earlier presence candidates."""
        if self._conversation is None or not self._conversation.cue_when_others_ms:
            return
        window = self._conversation.cue_when_others_ms
        speaker_id = self._engaged["speaker_id"] if self._engaged else turn.speaker_id
        timeline = turn.speaker_provenance == "diarization-timeline" and not turn.overlap
        if (
            turn.speaker_id is not None
            and turn.end_ms - turn.start_ms >= self._conversation.presence_min_ms
            and len(turn.text.split()) >= self._conversation.presence_min_words
            and not (self._per_turn and role in {"owner", "trusted"})
            and not self._playback_overlaps(turn.start_ms, turn.end_ms)
        ):
            words = turn.word_attribution
            if not self._per_turn:
                self._cue_voices.append((turn.end_ms, turn.speaker_id, None))
            elif (
                timeline
                and words is not None
                and words.strict_word_count >= self._conversation.presence_min_words
                and words.strict_word_count > words.inferred_word_count
                and words.strict_speakers == {turn.speaker_id}
            ):
                snapshot = None
                with contextlib.suppress(Exception):
                    snapshot = self._priority.presence_entry(turn)
                self._pending_presence[turn.utterance_id] = _PresenceCandidate(
                    turn.utterance_id, turn.end_ms, turn.speaker_id, snapshot
                )
        pending = []
        for key, candidate in list(self._pending_presence.items()):
            age = turn.start_ms - candidate.end_ms
            if age > window:
                del self._pending_presence[key]
                continue
            score = self._resolve_presence(candidate, just_accepted=key == turn.utterance_id)
            if score == "pending" and candidate.label != speaker_id and 0 <= age <= window:
                pending.append(candidate)
        if pending and turn.utterance_id in self._pending:
            self._presence_checks[turn.utterance_id] = pending
        candidates = [
            (speaker, snapshot)
            for at, speaker, snapshot in self._cue_voices
            if speaker != speaker_id and 0 <= turn.start_ms - at <= window
        ]
        if not candidates:
            return
        same_identity = 0
        if self._per_turn and timeline and role in {"owner", "trusted"}:
            engaged_key = self._engaged["key"] if self._engaged else None
            if not self._engaged or engaged_key == ("diarization-timeline", speaker_id):
                with contextlib.suppress(Exception):
                    same_identity = self._priority.same_identity_count(
                        candidates, current=turn.speaker_id, engaged=speaker_id
                    )
        others = same_identity < len(candidates)
        if others:
            self._others_turns[turn.utterance_id] = turn.end_ms
        if same_identity and self._report is not None:
            with contextlib.suppress(Exception):
                self._report(
                    f"attention_presence others_present={int(others)} same_identity={same_identity}"
                )

    def _resolve_presence(self, candidate: _PresenceCandidate, *, just_accepted=False):
        if candidate.score != "pending":
            return candidate.score
        score = None
        key = candidate.utterance_id
        with contextlib.suppress(Exception):
            score = self._priority.take_presence_score(candidate.label, key)
        if score == "pending" or (score is None and just_accepted):
            # Normal live scoring is offered just after the transcript is published.
            return "pending"
        candidate.score = score
        if self._pending_presence.get(key) is candidate:
            del self._pending_presence[key]
            if score is True:
                self._cue_voices.append((candidate.end_ms, candidate.label, candidate.binding))
        return score

    def _decide_presence(self, turn, *, include_pending=True):
        """Resolve only the earlier candidates frozen for this decision, without waiting."""
        candidates = self._presence_checks.pop(turn.utterance_id, ())
        key = turn.utterance_id
        pending = False
        for candidate in candidates:
            score = self._resolve_presence(candidate)
            if score is True:
                self._others_turns[key] = turn.end_ms
                return
            pending |= score == "pending"
        if include_pending and pending and key not in self._others_turns:
            self._pending_others_turns[key] = turn.end_ms

    def _others_present_restrict(self, turn):
        """Prior settled presence or eligible scoring still pending at decision time."""
        return self._others_present_settled(turn) or turn.utterance_id in self._pending_others_turns

    def _others_present_settled(self, turn):
        """Prior positive presence, including legacy evidence in session-label mode."""
        return turn.utterance_id in self._others_turns

    def _ambient_guest_policy(self, turn):
        # Only public turns reach decision. Meeting and media use their heard-time modes.
        return (
            self._conversation is not None
            and self._conversation.require_guest_address
            and not self._meeting_for(turn)
            and not self._media_for(turn)
        )

    def _attention_standing(self, turn, role):
        """Snapshot standing and guest policy against the same binding lookup."""
        guest_policy = self._ambient_guest_policy(turn)
        if not guest_policy and self._spoken_replies is None:
            return None, False
        reason = self._standing_reason(turn, role)
        return reason, guest_policy and reason != "strict_owner"

    def _standing_reason(self, turn, role):
        words = turn.word_attribution
        if words is None:
            # Older callers supply only a whole-turn label and the inference flag.
            # A mixed turn from them cannot demonstrate which words were strict.
            if turn.utterance_id in self._inferred:
                return "attribution_unknown"
        elif not words.strict_word_count:
            return "no_strict_words"
        elif words.strict_speakers != {turn.speaker_id}:
            return "strict_other"
        return "strict_owner" if self._verified_owner(turn, role) else "strict_other"

    def _speaker_binding_evidence(self, turn, role):
        """Read the resolution already used for policy. Never resolve a role or take a receipt."""
        try:
            state = source = None
            bound_owner = False
            if turn.speaker_id is not None and self._priority is not None:
                resolved = getattr(self._priority, "resolved_binding_evidence", None)
                binding = resolved(turn) if callable(resolved) else None
                if binding is not None:
                    state, bound_owner = binding
                    states = {"bound", "tentative", "insufficient", "unknown"}
                    if (
                        type(state) is not str
                        or state not in states
                        or type(bound_owner) is not bool
                    ):
                        raise ValueError("invalid binding state")
                    source = "voiceprint"
                elif role in {"owner", "trusted"}:
                    rules = getattr(self._priority, "priority", None)
                    configured = getattr(rules, "configured_role", None)
                    if callable(configured) and configured(turn.speaker_id) == role:
                        source = "configured_label"
            return {
                "speaker_bound_to_owner": bound_owner,
                "speaker_binding_state": state,
                "speaker_binding_source": source,
            }
        except Exception:  # noqa: BLE001 - never expose provider failures or their contents
            return {"diagnostic_error": True}

    def exclude_voiceprint_audio(self, start_byte, end_byte):
        """Capture and controller clocks share byte zero. Never retain PCM here."""
        if start_byte >= end_byte:
            return
        with self._lock:
            spans = self._voiceprint_masks
            if spans and spans[-1][1] == start_byte:
                spans[-1][1] = end_byte
            else:
                spans.append([start_byte, end_byte])
                if len(spans) > MAX_DUCK_SPANS:
                    spans[0][1] = spans.pop(1)[1]  # Conservatively cover the oldest gap.

    def _voiceprint_masked(self, turn):
        return any(
            turn.start_ms * BYTES_PER_MS < right and turn.end_ms * BYTES_PER_MS > left
            for left, right in self._voiceprint_masks
        )

    def owner_split_epoch(self, span):
        """Only uninterrupted public input clear of playback can repair a label switch."""
        with self._lock:
            if (
                not self._active
                or self.heard_ducked(span)
                or self._voiceprint_masked(span)
                or self._playback_overlaps(span.start_ms, span.end_ms)
                or (
                    self.self_voice is not None
                    and self.self_voice.overlaps_spoken_reply(span.start_ms, span.end_ms)
                )
            ):
                return None
            return self.capture_epoch

    def _offer_voiceprint(self, turn):
        # transcript() already excluded turns heard in privacy. Also exclude raw
        # input that waited in a capture queue across a change of privacy epoch.
        if (
            not self._score_unlabelled
            or self.unlabelled_scorer is None
            or self._priority is None
            or self._voiceprint_masked(turn)
        ):
            return
        with contextlib.suppress(Exception):  # A diagnostic cannot fail admission.
            owners = self._priority.priority.owners
            if owners:
                self._pending_voiceprints[turn.utterance_id] = self.unlabelled_scorer(
                    turn.start_ms, turn.end_ms, owners
                )

    def _discard_voiceprints(self):
        for ticket in self._pending_voiceprints.values():
            ticket.cancel("no_turn_embedding")
        self._pending_voiceprints.clear()

    def _standing_evidence(self, turn, role, standing, voiceprint=None):
        """Explain a public decision without supplying standing to any policy."""
        try:
            evidence = {
                "speaker_label": turn.speaker_id,
                "speaker_provenance": turn.speaker_provenance,
            }
            words = turn.word_attribution
            if words is not None:
                reason = standing if standing is not None else self._standing_reason(turn, role)
                evidence.update(
                    standing_reason=reason,
                    strict_word_count=integer(words.strict_word_count, "strict_word_count"),
                    inferred_word_count=integer(words.inferred_word_count, "inferred_word_count"),
                    strict_speakers=sorted(
                        identifier(s, "speaker_id") for s in words.strict_speakers
                    ),
                )
            if turn.speaker_id is None:
                score, speech_ms, reason = None, None, "no_turn_embedding"
                if self.heard_ducked(turn) or self._voiceprint_masked(turn):
                    reason = "private"
                elif voiceprint is not None:
                    score, speech_ms, reason = voiceprint.take()
                evidence.update(voiceprint_owner_score=score, voiceprint_speech_ms=speech_ms)
                if reason is not None:
                    evidence["voiceprint_unavailable"] = reason
            return evidence
        except Exception:  # noqa: BLE001 - diagnostic failures never abort a decision
            return {"diagnostic_error": True}

    def _ambient_guest(self, turn, role):
        return (
            self._ambient_guest_policy(turn) and self._standing_reason(turn, role) != "strict_owner"
        )

    def _automatic_meeting(self, turn):
        return self._others_present_restrict(turn) and not self._ambient_guest_policy(turn)

    def _answered(self, turn, decision, role):
        """Whether another person's answer withholds `turn` (#199): the pipeline saw a
        different speaker start within the reply window, no playback of the assistant's own
        (a reply or acknowledgement the host reported) was running then, so it was not our
        own audio, and the speaker is not an enrolled owner or trusted speaker, whose
        requests a guest's quick word never vetoes."""
        at = decision.answered_at_ms
        if at is None or (self._per_turn and role in {"owner", "trusted"}):
            return False
        if self.self_voice is not None and self.self_voice.excludes_answer(at):
            return False
        return not self._playback_overlaps(at, at)

    def _appendix(self, turn):
        """Whether the engaged speaker's undecided `turn` starts within the appendix window
        after their latest direct request ended (#199) and names no other agent. Only a
        direct request opens the window, so an appendix never opens another."""
        window = self._conversation.appendix_ms
        if not window or mentions_name(self._other_agents, turn.text):
            return False
        since = self._appendix_from.get(self._cooldown_key(self._facts(turn)))
        return since is not None and 0 <= turn.start_ms - since <= window

    def _follow_up_bar(self, role):
        """The follow-up attend bar: optionally lower for enrolled owners and trusted (#113)."""
        bar = self._conversation.follow_up_min_probability
        enrolled = getattr(self._priority, "follow_up_min_probability", None)
        if self._per_turn and enrolled is not None and role in {"owner", "trusted"}:
            return min(bar, enrolled)
        return bar

    def _assign_role(self, turn, past):
        """Fix a speaker's role the first time that speaker is emitted in this session."""
        if turn.speaker_id is None:
            return "unknown"
        role = self._roles.get(turn.speaker_id)
        if role is not None:
            return role
        # #242 round 25: a past turn from before the forget carries no label or role here.
        recent = [
            _role_state(
                _unlabelled(record) if record["utterance_id"] in self._old_labels else record
            )
            for record in past[-ROLE_CONTEXT_TURNS:]
        ]
        current = _role_state(turn.to_dict())
        participants = sorted(
            {r["speaker_id"] for r in [*recent, current] if r["speaker_id"] is not None}
        )
        state = {
            "past_turns": recent,
            "current_turn": current,
            "known_participants": participants,
            # Only the retained participants' roles travel with the request: the whole
            # session's role map could exceed the payload budget, which prunes turns only.
            "roles": {s: self._roles[s] for s in participants if s in self._roles},
        }
        rules = self._priority.priority
        degraded = None
        try:
            assigned = self._priority.assign(state)
            if not isinstance(assigned, dict):
                raise ContractError("invalid speaker role assignment")
            validated = {
                identifier(speaker, "speaker_id"): speaker_role(value)
                for speaker, value in assigned.items()
            }
            if any(v == "owner" and s not in rules.owners for s, v in validated.items()):
                # Owners come only from configuration; a provider naming one is rejected.
                degraded = "rejected"
            if not set(validated) <= set(state["known_participants"]):
                # A role for a speaker not yet observed would let that speaker's first
                # real turn skip the provider; treat it as a contract violation.
                degraded = "rejected"
            # The configured overlay always wins: a configured owner or trusted speaker
            # keeps that role whatever the provider answered or omitted.
            validated = {s: rules.configured_role(s) or v for s, v in validated.items()}
            configured = rules.configured_role(turn.speaker_id)
            if configured is not None:
                validated[turn.speaker_id] = configured
        except ProviderError:
            # A hosted role question failed (timeout, unavailability, budget, cancellation).
            degraded = "unavailable"
        if degraded is not None:
            # Degrade rather than abort: this speaker takes the configured role or unknown,
            # later speakers use configured roles only, and the session keeps listening.
            self._priority = ConfiguredPriorityProvider(rules)
            self.role_status = degraded
            # The turn whose decision evidence will carry the degradation on the stream.
            self._degraded_turn = turn.utterance_id
            validated = {turn.speaker_id: rules.configured_role(turn.speaker_id) or "unknown"}
        for speaker, value in validated.items():
            # An earlier fixed role is never revised by a later answer.
            self._roles.setdefault(speaker, value)
        # A provider that omits the current speaker still fixes that speaker's role.
        return self._roles.setdefault(turn.speaker_id, "unknown")

    def decision(self, event, now_ms, *, unavailable=None):
        """Emit one turn's attention evidence and, when attended, its request.

        ``unavailable`` names why a live turn's hosted decision was transiently
        unavailable (#71). The placeholder decision must be `uncertain`, so it never
        forms a request, and its evidence carries `decision_status: "unavailable"` and
        that `reason` beside the unchanged keys.
        """
        with self._lock, contextlib.ExitStack() as cleanup:
            if not self._active or not self._attention_enabled:
                return
            if not isinstance(event, DecisionEvent) or event.turn.session_id != self._session:
                raise ContractError("decision event belongs to another session")
            if unavailable is not None:
                identifier(unavailable, "unavailable reason")
                if event.decision.label != "uncertain":
                    raise ContractError("an unavailable decision must be uncertain")
            integer(now_ms, "now_ms")
            self.expire(max(now_ms, event.turn.end_ms))
            key = event.turn.utterance_id
            if key in self._decided:
                return
            pending = self._pending.pop(key, None)
            voiceprint = self._pending_voiceprints.pop(key, None)
            if voiceprint is not None:
                cleanup.callback(voiceprint.cancel, "no_turn_embedding")
            guest_binding = self._pending_guest_bindings.pop(key, None)
            if pending is None:
                return
            turn, context, size, role, binding_evidence = pending
            owner = None
            if self._spoken_replies is not None:
                owner = self._spoken_replies.pending_owners.pop(key, None)
            self._pending_bytes -= size
            if turn != event.turn:
                self._presence_checks.pop(key, None)
                raise ContractError("decision does not match the committed transcript")
            self._decide_presence(turn)
            self._decided.add(key)
            heard = turn
            stale = key in self._label_stale
            if stale:
                # Accepted before the speakers were forgotten (#735 S-1, round 17): its label may
                # now name someone else, so it is treated as unlabelled for everything keyed by
                # the label. The request itself still carries the turn as heard.
                self._label_stale.discard(key)
                turn = replace(turn, speaker_id=None, word_attribution=WordAttribution())
            # Keep public evidence separate from recipient-based host target selection.
            evidence = {
                name: value
                for name, value in event.public_dict().items()
                if name in {"label", "recipient_kind", "confidence", "provider", "model"}
            }
            if unavailable is not None:
                # Optional keys, like role_status: strict hosts ignore unknown keys.
                evidence["decision_status"] = "unavailable"
                evidence["reason"] = unavailable
            if event.decision.dismissal is not None:
                # Optional keys too, present only when the dismissal question was asked.
                evidence["dismissal"] = event.decision.dismissal
                evidence["dismissal_confidence"] = event.decision.dismissal_confidence
                if event.decision.dismissal_malformed:
                    # A degraded answer, as distinct from a genuine `uncertain`.
                    evidence["dismissal_status"] = "malformed"
            stop = False
            # The published role stays as emitted (the host fingerprints it); policy uses
            # the role re-checked now (#137), and authority also drops inferred labels.
            current = self._current_role(turn, role)
            if stale and current in {"owner", "trusted"} and not self._voiceprinted(heard):
                # #242 round 23: a configured label's owner or trusted role was fixed before the
                # speakers were forgotten, and the label may now name someone else. Like a turn
                # accepted after it (round 17), it is `unknown` for policy: no override or
                # supersession, owner-only gating, owner stop phrase, follow-up or authority.
                current = "unknown"
            # #242 round 24: a stale turn's decision publishes the role policy uses, so one
            # downgraded above, or by `_current_role` for its now-unlabelled turn, is `unknown`
            # (the host keeps a `role: "owner"` decision's utterance as the owner's). It goes in
            # the attention and request `decision` alike, which must fingerprint the same
            # decision, and in its dismiss. The request's `turn` keeps the role its transcript
            # published before the forget, so it still matches that transcript's fingerprint.
            decided = current if stale else role
            authority = self._authority_role(key, current)
            # An epoch-zero first bind can inform public attention without changing the
            # accepted transcript, dismissal authority, supersession or engagement priority.
            receipt_role = None
            lookup = getattr(self._priority, "first_bind_role", None)
            if (
                self._per_turn
                and role == "unknown"
                and not self._duck
                and not stale
                and key not in self._inferred
                and callable(lookup)
            ):
                receipt_role = lookup(turn)
            attention_role = receipt_role or current
            attention_authority = receipt_role or authority
            standing, guest = self._attention_standing(turn, attention_role)
            if owner is not None and self._answer_owner(turn, standing) != owner.identity:
                owner = None
            diagnostics = {}
            if self._publish_standing_diagnostics:
                if receipt_role is not None:
                    binding_evidence = {
                        "speaker_bound_to_owner": receipt_role == "owner",
                        "speaker_binding_state": "bound",
                        "speaker_binding_source": "first_bind_receipt",
                    }
                elif binding_evidence is None or stale:
                    binding_evidence = self._speaker_binding_evidence(turn, current)
                diagnostics = self._standing_evidence(turn, attention_role, standing, voiceprint)
                diagnostics.update(binding_evidence)
            if role is not None:
                evidence["role"] = receipt_role or decided
                if key == self._degraded_turn:
                    # The stream shows where model lookups degraded, not only the object.
                    evidence["role_status"] = self.role_status
                rules = self._priority.priority
                if (
                    rules.owner_only
                    and (guest or attention_role != "owner")
                    and evidence["label"] == "attend"
                ):
                    # Owner-only mode: other speakers remain context, never a request.
                    evidence["label"] = "ignore"
                stop = authority == "owner" and rules.is_stop_phrase(turn.text)
            request_id = self._session + ":" + key
            superseded_by = self._superseded.pop(key, None)
            withdrawn_by = self._withdrawn.pop(key, None)
            # A pending turn's final attention role may arrive after the guest
            # dismissal. Only an actual guest request is eligible for it.
            if withdrawn_by is not None and withdrawn_by.pop("guest_only", False) and not guest:
                withdrawn_by = None
            # A model-judged dismissal (#98), unless the stop-phrase fast path already
            # dismissed this turn at its transcript.
            kind = None
            if (
                self._dismissal is not None
                and event.decision.dismissal in DISMISSING
                and self._dismissed.get(key, True)
            ):
                bar = self._dismissal.min_attend
                if bar is not None and event.decision.probabilities["attend"] < bar:
                    # The model judged a dismissal without enough evidence that this turn
                    # addressed the assistant (#282). Preserve its confidence, abstain from
                    # every decision dismissal effect, including a late fast-path upgrade.
                    evidence["dismissal"] = "uncertain"
                    if self._report is not None:
                        try:
                            self._report("dismissal outcome=uncertain reason=below_attend_bar")
                        except Exception:  # noqa: BLE001 - diagnostics never fail a decision
                            pass
                elif key not in self._dismissed and _named_handoff(turn.text, self._addressing):
                    # Preserve confidence; this narrow policy abstains from dismissal.
                    evidence["dismissal"] = "uncertain"
                elif (
                    key not in self._dismissed
                    and event.decision.label == "attend"
                    and event.decision.recipient == "system"
                    and self._idle_for_control_word_task(turn)
                    and _control_word_task(
                        turn.text, self._addressing, self._stop_rules, self._conversation
                    )
                ):
                    evidence["dismissal"] = "uncertain"
                else:
                    kind = event.decision.dismissal
            dismissed = kind is not None or key in self._dismissed
            to_other_agent = mentions_name(self._other_agents, turn.text) and not mentions_name(
                self._addressing, turn.text
            )
            if to_other_agent:
                # Addressed to another agent (#161), such as the owner's dot: never a request,
                # a follow-up or an acknowledgement here, and it ends this assistant's
                # conversation with them below. Naming this assistant too keeps it ours.
                evidence["label"] = "ignore"
            blocked = self._attention_blocked(turn, attention_authority, attention_role)
            if guest and not self._guest_addressed_us(turn):
                blocked = "guest_unaddressed"
            if evidence["label"] == "attend" and blocked is not None:
                # Shared meeting/media/others-present bars apply to direct attends too.
                # Like media, only an attend is relabeled:
                # an abstention stays `uncertain` (unavailable evidence stays as documented,
                # and it never ends a conversation). Both promotions reuse this verdict.
                evidence["label"] = "ignore"
                evidence[blocked] = True
            elif (
                blocked is None and unavailable is None and not stop and not dismissed and not guest
            ):
                self._meeting_promote(turn, attention_authority, event.decision, evidence)
            if self._answered(turn, event.decision, current):
                # Another person answered this unnamed turn at once (#199): it is theirs. An
                # optional key, like media: strict hosts ignore unknown keys.
                if evidence["label"] == "attend":
                    evidence["label"] = "uncertain"
                evidence["answered_by_other"] = True
            named_owner = (
                unavailable is None
                and event.decision.label == "uncertain"
                and evidence["label"] == "uncertain"
                and not evidence.get("answered_by_other")
                and not stop
                and not dismissed
                and not self._duck
                and not guest
                and self._verified_owner(turn, attention_role)
                and _starts_named(turn.text, self._addressing)
            )
            if named_owner:
                if blocked is not None:
                    # A promotion faces the same meeting and media gates as a provider-labeled
                    # attend; those gates relabel only an attend, so this check is the one
                    # that refuses an abstention the bars reject.
                    named_owner = False
                    evidence["label"] = "ignore"
                    evidence[blocked] = True
                else:
                    # #735: the owner's direct address beats abstention, never an ignore. Like
                    # a follow-up, keep the provider's recipient and confidence as evidence;
                    # the ordinary request path acknowledges and re-engages the conversation.
                    evidence["label"] = "attend"
            would_attend = named_owner or (
                evidence["label"] == "attend" and evidence["recipient_kind"] == "system"
            )
            # False: no follow-up note; None: a formed follow-up; else the refusal token.
            follow_up_note: str | None | bool = False
            follow_up_text = None
            if self._conversation is not None:
                # The window is judged in stream time at each decided turn.
                self._lapse(turn.start_ms)
                refusal = None
                if not would_attend:
                    refusal, bar = self._follow_up_refusal(
                        turn, current, event.decision, evidence, unavailable, owner, guest=guest
                    )
                    if refusal != "not_engaged":
                        # Noted once the hold-backs below have had their say (#153).
                        follow_up_note = refusal
                if not would_attend and refusal is None:
                    # An engaged speaker's undecided follow-up (#82): the request evidence
                    # says so, beside Jev's unchanged recipient and confidence.
                    evidence["label"] = "attend"
                    evidence["follow_up"] = True
                    would_attend = True
            if (
                would_attend
                and not dismissed
                and withdrawn_by is None
                and self._cooled(turn, event.decision)
            ):
                # After "go away", an unnamed attend needs more confidence for a while.
                evidence["label"] = "uncertain"
                evidence["cooldown"] = True
                # A follow-up held back is not reported as one.
                evidence.pop("follow_up", None)
                would_attend = False
            attended = (
                would_attend
                and not stop
                and not dismissed
                and superseded_by is None
                and withdrawn_by is None
            )
            if follow_up_note is not False and self._report is not None:
                held = None
                if follow_up_note is None and not attended:
                    held = (
                        "cooldown"
                        if evidence.get("cooldown")
                        else "stop"
                        if stop
                        else "dismissed"
                        if dismissed
                        else "superseded"
                        if superseded_by is not None
                        else "withdrawn"
                    )
                # Written last, like the acknowledgement note, once the request is out.
                follow_up_text = self._follow_up_note(follow_up_note, held, bar, event.decision)
            overriding = not guest and authority == "owner" and (attended or stop or dismissed)
            plan = None
            if kind is not None:
                plan = self._plan(
                    turn,
                    decided,
                    kind,
                    "decision",
                    event.decision.dismissal_confidence,
                    loose=event.decision.recipient == "system",
                    guest=guest,
                    guest_binding=guest_binding,
                    authority=authority,
                )
            # A pending turn withdrawn earlier only produces an event when it would have
            # formed a request.
            late = (
                withdrawn_by is not None
                and would_attend
                and not dismissed
                and not stop
                and superseded_by is None
            )
            # Dismiss events this decision emits, in order: a late withdrawal of this
            # turn's own request, then this turn's own dismissal.
            extra = []
            if late:
                extra.append({**withdrawn_by, "withdrawn_request_ids": [request_id]})
            if plan is not None:
                extra.append(plan["fields"])
            # Form before any reservation or emission so the burst reserve below counts
            # the exact request bytes, formed string included, and a failing former
            # fails closed before anything of this decision is queued.
            # #242 round 25: formed with the decided role and the label as decided (none for a
            # stale turn), like everything else derived at the decision; only the request's
            # `turn` and `context` keep what their transcripts published.
            formed = (
                self._form_request(request_id, turn, evidence.get("role"), context)
                if attended
                else {}
            )
            ack, ack_note = (
                self._acknowledge(turn, event.decision, evidence) if attended else ({}, None)
            )
            evidence.update(diagnostics)
            to_supersede = []
            if overriding:
                # Earlier is decided by turn time (end_ms at or before the owner's), not by
                # emission order: decisions arrive out of order, and a request spoken after
                # the owner's turn is not what the owner was superseding.
                to_supersede = [r for r, end in self._open.items() if end <= turn.end_ms]
                # The whole burst plus the owner's own attention/request/terminal must fit
                # the undrained queue; otherwise fail closed before emitting any override,
                # never a partial batch.
                # Plus one `conversation` event when conversation mode is on (#82).
                spare = 1 if self._conversation is not None else 0
                if len(to_supersede) + 3 + len(extra) + spare > self.max_pending - len(self._queue):
                    self._clear_content()
                    self._active = False
                    raise ContractError("speech event consumer backlog exceeded")
                # Byte accounting with the exact payloads about to be emitted, in the
                # sequence order they will receive, plus a terminal event upper bound
                # (longest identifier reason, sequence digit growth), so the burst can
                # never trip the queue byte bound part way through.
                first = self._sequence + 1
                burst = sum(
                    self._size(
                        self._payload(
                            "override",
                            first + 1 + offset,
                            {"superseded_request_id": r, "by_utterance_id": key, "role": "owner"},
                        )
                    )
                    for offset, r in enumerate(to_supersede)
                )
                reserve = self._size(
                    self._payload(
                        "attention",
                        first,
                        {
                            "utterance_id": key,
                            "speech_end_ms": turn.end_ms,
                            "decision": evidence,
                            **({"request_id": request_id} if attended else {}),
                        },
                    )
                )
                after = first + 1 + len(to_supersede)
                for offset, fields in enumerate(extra):
                    reserve += self._size(self._payload("dismiss", after + offset, fields))
                after += len(extra)
                if attended:
                    reserve += self._size(
                        self._payload(
                            "request",
                            after,
                            {
                                "request_id": request_id,
                                # #242 round 25: the exact request emitted below, whose
                                # turn is the heard one, label included.
                                "turn": _with_role(heard, role),
                                "decision": evidence,
                                "context": context,
                                "decision_at_ms": self._now,
                                **formed,
                                **ack,
                            },
                        )
                    )
                if spare:
                    after += 1
                    reserve += self._size(
                        self._payload(
                            "conversation",
                            after,
                            {
                                "state": "engaged",
                                "reason": "other_human",
                                "speaker_id": turn.speaker_id,
                                "utterance_id": key,
                                "request_id": request_id,
                                "at_ms": 2**53 - 1,
                                "until_ms": 2**53 - 1,
                            },
                        )
                    )
                reserve += 32 + self._size(
                    self._payload(
                        "session",
                        after + 1,
                        {
                            "phase": "cancelled",
                            "reason": "x" * 96,
                            "role_status": "unavailable",
                            "input_gaps": {
                                "gaps": 1,
                                "dropped_bytes": 2**53 - 1,
                                "discarded_tail_bytes": 1,
                            },
                            "skipped_segments": 2**53 - 1,
                            "skipped_utterances": 2**53 - 1,
                        },
                    )
                )
                if self._queue_bytes + burst + reserve > MAX_QUEUE_BYTES:
                    self._clear_content()
                    self._active = False
                    raise ContractError("speech event consumer backlog exceeded")
            self._emit(
                "attention",
                utterance_id=key,
                speech_end_ms=turn.end_ms,
                decision=evidence,
                **({"request_id": request_id} if attended else {}),
            )
            if superseded_by is not None and would_attend:
                # The owner superseded this turn before its decision arrived: keep the
                # evidence trail, name the request it would have carried, deliver nothing.
                self._emit(
                    "override",
                    superseded_request_id=request_id,
                    by_utterance_id=superseded_by,
                    role="owner",
                )
            if late:
                # A dismissal withdrew this turn while its decision was pending (#98).
                self._emit("dismiss", **extra[0])
            if overriding:
                # The owner's own attended turn or a stop phrase supersedes every earlier
                # open non-owner request before any new request of the owner's is
                # delivered, and every earlier non-owner turn still awaiting its decision.
                for superseded in to_supersede:
                    self._emit(
                        "override",
                        superseded_request_id=superseded,
                        by_utterance_id=key,
                        role="owner",
                    )
                    del self._open[superseded]
                    self._delivered.pop(superseded, None)
                    self._retire_request_outcome(superseded)
                for other, (earlier, _, _, other_role, _) in self._pending.items():
                    if (
                        # #242 round 24: a turn pending across a forget has no owner's
                        # exemption, as it has no owner authority at its decision (round
                        # 23): its label may now name someone else.
                        other in self._label_stale
                        or self._authority_role(other, self._current_role(earlier, other_role))
                        != "owner"
                        or self._ambient_guest(earlier, other_role)
                    ) and earlier.end_ms <= turn.end_ms:
                        self._superseded.setdefault(other, key)
            if plan is not None:
                self._dismissed[key] = plan["upgradable"]
                self._emit("dismiss", **self._apply(turn, plan))
            manages_conversation = self._conversation is not None and not guest
            if manages_conversation and self._engaged_with(turn):
                # A close ends engagement even if the closing turn itself was attended,
                # and never re-engages. With the timeout above (emitted before any
                # reservation), this decision emits at most one more `conversation`
                # event: a disengaging turn never also engages.
                if plan is not None:
                    if key not in self._inferred:
                        self._disengage(turn, "dismissed")
                elif self._conversation.is_closing(turn.text):
                    self._disengage(turn, "closed")
                elif to_other_agent or (
                    evidence["label"] == "ignore"
                    and (
                        event.decision.recipient == "other_human"
                        or event.decision.recipient.startswith("speaker_")
                    )
                ):
                    self._disengage(turn, "other_human")
            elif manages_conversation and self._unattributed_closing(turn):
                # A closing with no speaker label inside the window ends the one engagement
                # (#167); a dismissal or a turn to another person still needs the label.
                self._disengage(turn, "closed")
            elif manages_conversation:
                # The same explicit ends, said after the conversation lapsed (#158), whether
                # it is still dormant or a reply already revived it before this decision.
                if plan is not None:
                    reason = "dismissed"
                elif self._conversation.is_closing(turn.text):
                    reason = "closed"
                elif to_other_agent or (
                    evidence["label"] == "ignore"
                    and (
                        event.decision.recipient == "other_human"
                        or event.decision.recipient.startswith("speaker_")
                    )
                ):
                    reason = "other_human"
                else:
                    reason = None
                # As when engaged, an inferred turn's dismissal (#137) ends nothing, dormant
                # or revived: its words may not be the labelled speaker's.
                if reason is not None and (plan is None or key not in self._inferred):
                    self._forget_dormant(turn, reason)
                    self._end_revived(turn, reason)
                    own = self._cooldown_key(self._facts(turn))
                    if own is not None:
                        # The speaker's own end bounds their own older requests (#167) even
                        # when another speaker holds the engagement now: decided in order,
                        # such a request would have engaged first and then ended here.
                        self._mark_ended(own, turn)
            conversational_request = attended and manages_conversation
            if conversational_request and self._conversation.appendix_ms:
                own = self._cooldown_key(self._facts(turn))
                if evidence.get("follow_up"):
                    # One appendix per direct request (#199): a follow-up never reopens it.
                    self._appendix_from.pop(own, None)
                elif own is not None:
                    self._appendix_from[own] = max(
                        self._appendix_from.get(own, turn.end_ms), turn.end_ms
                    )
            if attended:
                if self._spoken_replies is not None and not self._scoped_replies:
                    self._spoken_replies.legacy_pending.add(request_id)
                    self._spoken_replies.last_delivered = request_id
                # The latest request formed, for a decision's context (#199): the heard
                # words, as past turns carry them, not a former's rewrite. A short tag on
                # it ("right?") leaves it in place. A guest's direct request is delivered
                # independently of the owner's question and follow-up window.
                self._last_request_was_guest = guest
                if (
                    self._conversation is not None
                    and self._conversation.require_guest_address
                    and not self._scoped_replies
                ):
                    self._legacy_requests[request_id] = _LegacyRequest(
                        turn.end_ms, guest, "ack_end" if ack.get("acknowledge") else "answer_end"
                    )
                if not guest:
                    self._asked_at = None
                    self._replied_at = None
                    self._dormant = None
                if not self._is_tag(turn):
                    self.last_request = (
                        turn.end_ms,
                        turn.text,
                        turn.utterance_id,
                        turn.speaker_id,
                    )
                self._emit(
                    "request",
                    request_id=request_id,
                    turn=_with_role(heard, role),
                    decision=evidence,
                    context=context,
                    decision_at_ms=self._now,
                    **formed,
                    **ack,
                )
                if self._dismissal is not None and not stale:
                    if len(self._delivered) >= MAX_WITHDRAWABLE:
                        # Bounded: the oldest delivered request can no longer be withdrawn.
                        del self._delivered[next(iter(self._delivered))]
                    self._delivered[request_id] = self._facts(turn)
                    if guest_binding is not None and guest:
                        self._delivered[request_id]["guest_binding"] = guest_binding
                if role is not None and (guest or authority != "owner"):
                    if len(self._open) >= self.max_open:
                        # Fail closed before an owner's override burst could overflow the
                        # queue; nothing is silently dropped.
                        self._clear_content()
                        self._active = False
                        raise ContractError("open request budget exceeded")
                    self._open[request_id] = turn.end_ms
                if conversational_request and not self._conversation.is_closing(turn.text):
                    self._engage(turn, request_id, decided, owner.identity if owner else None)
                if self.request_control:
                    if len(self._request_outcomes) >= 128:
                        old = next(iter(self._request_outcomes))
                        self._retire_request_outcome(old)
                    self._request_outcomes[request_id] = "pending"
                    self._request_outcome_ends[request_id] = turn.end_ms
                if ack.get("acknowledge") is True:
                    self._hold_ack(turn, request_id)
                if ack_note is not None and self._report is not None:
                    # Best-effort and last: a failed diagnostic write (a closed stderr)
                    # must never undo or skip the request's state transitions above.
                    try:
                        self._report(ack_note)
                    except Exception:  # noqa: BLE001
                        pass
            if self._report is not None:
                note = None
                if evidence.get("others_present") is True:
                    note = "attention_blocked reason=others_present"
                elif named_owner:
                    note = "attention_promoted reason=named_owner"
                with contextlib.suppress(Exception):
                    source = getattr(self._priority, "source", None)
                    if callable(getattr(source, "first_bind_identity", None)):
                        origin = "receipt" if receipt_role is not None else "accept"
                        note = f"{note or 'attention_decision'} role_at={origin}"
                    if note is not None:
                        self._report(note)
            if follow_up_text is not None:
                # After the request, if any, is out: a former or queue failure that ends the
                # session raises before this, so `formed` is never reported for a lost one.
                try:
                    self._report(follow_up_text)
                except Exception:  # noqa: BLE001
                    pass

    def _acknowledge(self, turn, decision, evidence):
        """The optional ``acknowledge`` field and its diagnostic note (#132).

        Both are absent unless acknowledgement gating is configured.

        A request is acknowledged when its turn uses a configured name or its attend
        confidence reaches the threshold. That confidence is the decision's own for a
        direct `attend`, and Jev's attend probability for a follow-up, whose
        `confidence` belongs to the `uncertain` choice it was promoted from. Either way it
        is not acknowledged while an earlier acknowledgement is still pending (#122).
        """
        gate = self._acknowledgement
        if gate is None:
            return {}, None
        follow_up = evidence.get("follow_up") is True
        score = decision.probabilities["attend"] if follow_up else decision.confidence
        named = self._named(turn)
        bar = gate.min_confidence
        if follow_up and gate.follow_up_min_confidence is not None:
            # A follow-up's own, usually stricter, bar (#199).
            bar = gate.follow_up_min_confidence
        acknowledge = named or score >= bar
        reason = "named" if named else "confident" if acknowledge else "low_confidence"
        pending = self._pending_ack
        if acknowledge and pending is not None and turn.start_ms < pending["until_ms"]:
            # One acknowledgement per spoken request (#122): a fragment or quick follow-up
            # of a request still awaiting its answer is delivered without another one.
            acknowledge = False
            reason = "pending_ack"
        # The diagnostic note is content-free: labels and numbers, never text or ids.
        note = (
            f"ack outcome={'ack' if acknowledge else 'skip'} reason={reason}"
            f" attend_confidence={score:.2f} min={bar:.2f}"
            f" follow_up={'true' if follow_up else 'false'}"
        )
        return {"acknowledge": acknowledge}, note

    def _form_request(self, request_id, turn, role, context):
        """The optional ``formed_request`` field, present only when a former is configured.

        `turn` and `role` are as decided: a stale turn's has no label and its decided role
        (#242 round 25). Context turns from before the speakers were forgotten are rendered
        unlabelled. What it was formed with is kept for a re-render (`expire`).

        A former that raises or returns an invalid value fails closed: the session's
        content is released and the error ends the session, never a silently dropped field.
        """
        if self._former is None:
            return {}
        record = _with_role(turn, role)
        unlabelled = frozenset(
            t["utterance_id"] for t in context["turns"] if t["utterance_id"] in self._old_labels
        )
        formed = self._render_request(record, context["turns"], unlabelled)
        self._formed[request_id] = (record, unlabelled)
        return {"formed_request": formed}

    def _render_request(self, record, context_turns, unlabelled):
        """Run the former on the bounded state for one request record and its context;
        context turns in `unlabelled` are rendered without their label and owner role."""
        context_turns = [
            _unlabelled(t) if t["utterance_id"] in unlabelled else t for t in context_turns
        ]
        state = {
            "current_turn": copy.deepcopy(record),
            "context_turns": copy.deepcopy(context_turns),
            "addressing": None if self._addressing is None else self._addressing.to_dict(),
            "speakers": "anonymous" if self._priority is None else "enrolled",
        }
        formed = None
        try:
            formed = formed_request_text(self._former.form(state))
        except Exception:
            pass
        if formed is None:
            self._clear_content()
            self._active = False
            raise ContractError("request forming failed")
        return formed

    def end(
        self,
        phase="cancelled",
        now_ms=0,
        reason=None,
        input_gaps=None,
        skipped_segments=None,
        skipped_utterances=None,
    ):
        with self._lock:
            if phase not in {"stopped", "cancelled", "error"}:
                raise ContractError("invalid event terminal phase")
            integer(now_ms, "now_ms")
            if skipped_segments is not None:
                integer(skipped_segments, "skipped_segments", 1)
            if skipped_utterances is not None:
                integer(skipped_utterances, "skipped_utterances", 1)
            if reason is not None:
                identifier(reason, "reason")
            if input_gaps is not None:
                if not isinstance(input_gaps, dict) or set(input_gaps) != {
                    "gaps",
                    "dropped_bytes",
                    "discarded_tail_bytes",
                }:
                    raise ContractError("invalid input gap report")
                for name, value in input_gaps.items():
                    integer(value, name)
                input_gaps = dict(input_gaps)
            if self._session is None or self._terminal:
                return
            self.expire(now_ms)
            if phase != "stopped":
                self._queue.clear()
                self._queue_bytes = 0
                # #242 round 26: no queued request is left to re-render.
                self._formed.clear()
            self._memory.clear()
            self._pending.clear()
            self._pending_guest_bindings.clear()
            self._discard_voiceprints()
            self._pending_bytes = 0
            self._cue_voices.clear()
            self._pending_presence.clear()
            self._presence_checks.clear()
            self._others_turns.clear()
            self._pending_others_turns.clear()
            self._open.clear()
            self._legacy_requests.clear()
            self._legacy_playback_request = None
            self._delivered.clear()
            self._withdrawn.clear()
            self._private_seen.clear()
            self._private_seen_through = -1
            self._clear_private_name()
            self._deferred_private_exit = None
            self._voice_generation += 1
            self._clear_exit_audio()
            self._request_outcomes.clear()
            self._request_outcome_ends.clear()
            self._playback_scopes.clear()
            self._spoken_replies = None
            self._active = False
            self._terminal = True
            self._emit(
                "session",
                phase=phase,
                **({"reason": reason} if reason else {}),
                # Only enrolled sessions report role health; anonymous output is unchanged.
                **({"role_status": self.role_status} if self._priority is not None else {}),
                # Stdin input only: audio dropped under back-pressure, never buffered unbounded.
                **({} if input_gaps is None else {"input_gaps": input_gaps}),
                # Live input only, and only when nonzero (#78): whisper.cpp segments skipped
                # and whole utterances suppressed for unusable timestamps while the session
                # kept listening.
                **({} if skipped_segments is None else {"skipped_segments": skipped_segments}),
                **(
                    {} if skipped_utterances is None else {"skipped_utterances": skipped_utterances}
                ),
            )

    def drain(self):
        with self._lock:
            result = [payload for payload, _size in self._queue]
            self._queue.clear()
            self._queue_bytes = 0
            # Delivered: never re-rendered again.
            self._formed.clear()
            return copy.deepcopy(result)
