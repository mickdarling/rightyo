"""Configuration-selected speech backends, including opt-in hosted ones.

Hosted backends send audio only after explicit `allow_hosted` consent, use stdlib
HTTP with no environment proxies, refuse redirects, bound response bytes and raise
sanitized errors without audio, transcript, URL, or credential content. Endpoint
schemas were read from the official sources on 2026-10-02 and are cited on each
class. Nothing here is an accuracy claim for any hosted model.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import ipaddress
import json
import math
import re
import secrets
import socket
import ssl
import threading
import time
import unicodedata
import urllib.parse
import wave
from typing import Any, Callable

from rightyo.credentials import CredentialError, load_diarizer_api_key, load_transcriber_api_key
from rightyo.live_audio import (
    BYTES_PER_MS,
    SAMPLE_RATE,
    LiveAudioError,
    LiveConfig,
    NemotronCppDiarizer,
    WhisperConfigError,
    WhisperCppTranscriber,
    validate_whisper_options,
)
from rightyo.providers import Diarizer, Transcriber

MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_AUDIO_MS = 16000  # the largest utterance window plus the diarizer's margin
DEEPGRAM_ENDPOINT = "https://api.deepgram.com/v1/listen"
DEEPGRAM_DIARIZE_MODELS = ("latest", "v1", "v2")
SYNTHETIC_KIND = "synthetic-authored"
MAX_SYNTHETIC_UTTERANCES = 32
MAX_SYNTHETIC_TEXT_CHARS = 1024
MAX_SYNTHETIC_SCRIPT_BYTES = 16384
MAX_SYNTHETIC_AUDIO_MS = 900000
TRANSCRIBER_KINDS = ("whisper.cpp", "hosted-openai-compatible", SYNTHETIC_KIND)
DIARIZER_KINDS = ("nemotron.cpp", "hosted-deepgram", SYNTHETIC_KIND)
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")
_LANGUAGE = re.compile(r"[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})?")
_UNSAFE = re.compile(r"[^A-Za-z0-9_. -]")
# Endpoint pieces: printable ASCII with no whitespace or controls; a DNS hostname
# (IDNA names in their ASCII form); an RFC 3986 path of segments of `pchar`.
_VISIBLE = re.compile(r"[\x21-\x7e]+")
_HOSTNAME = re.compile(
    r"(?=.{1,253}$)[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*\.?"
)
_PATH = re.compile(r"(?:/(?:[A-Za-z0-9\-._~!$&'()*+,;=:@]|%[0-9A-Fa-f]{2})*)*")
MERGE_GAP_MS = 300  # same-speaker words further apart than this stay separate segments
MAX_STALLED_CONNECTS = 4  # abandoned resolver threads the process tolerates before refusing
# Helper threads abandoned inside a name lookup, shared by every client so that a
# session restart cannot reset the bound. They hold no audio.
_STALLED: list[threading.Thread] = []
_ACTIVE = [0]  # connect slots reserved by exchanges in flight, process-wide
_STALLED_LOCK = threading.Lock()
READ_POLL_SECONDS = 0.05  # how often the waiting loop re-checks cancel/deadline
READ_ABORT_JOIN_SECONDS = 2  # how long an aborted reader is given to notice the shutdown
MIN_TRANSPORT_SECONDS = 0.1  # the least a nearly exhausted budget gives the transport


class HostedSpeechError(LiveAudioError):
    """Sanitized hosted-backend failure: no audio, transcript, URL or credential content."""


def _authored_script(value: Any) -> list[str]:
    """A finite authored transcript script; never text decoded from the input audio."""
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_SYNTHETIC_UTTERANCES:
        raise LiveAudioError("Invalid synthetic authored script")
    if any(
        not isinstance(text, str)
        or not text.strip()
        or len(text) > MAX_SYNTHETIC_TEXT_CHARS
        or any(unicodedata.category(char).startswith("C") for char in text)
        or any(char in "\u2028\u2029" for char in text)
        for text in value
    ):
        raise LiveAudioError("Invalid synthetic authored script")
    encoded = json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    if len(encoded) > MAX_SYNTHETIC_SCRIPT_BYTES:
        raise LiveAudioError("Synthetic authored script exceeds its byte budget")
    return list(value)


def _synthetic_source(config: LiveConfig) -> None:
    # Defense in depth: callers bypassing PrototypeController still cannot use this
    # mock to label real speech or reach a native/provider fallback.
    if config.provenance != "synthetic":
        raise LiveAudioError("Synthetic speech backends require synthetic audio provenance")


class SyntheticAuthoredTranscriber:
    """Consume one authored text per real PCM utterance, with no recognition claim.

    Framing and endpointing remain LiveProcessor's work. The script never cycles;
    extra utterances fail closed rather than fabricating another transcript.
    """

    recognizer_id = "synthetic-authored-v1"

    def __init__(self, config: LiveConfig, utterances: list[str]):
        _synthetic_source(config)
        self._utterances = tuple(_authored_script(utterances))
        self._index = 0
        self._cancelled = config.cancelled

    def transcribe(self, pcm: bytes, register=None) -> list[dict[str, Any]]:
        if self._cancelled is not None and self._cancelled():
            raise LiveAudioError("Synthetic speech processing was cancelled")
        if (
            not isinstance(pcm, bytes)
            or not pcm
            or len(pcm) % 2
            or len(pcm) > MAX_AUDIO_MS * BYTES_PER_MS
        ):
            raise LiveAudioError("Invalid synthetic utterance audio")
        if self._index >= len(self._utterances):
            raise LiveAudioError("Synthetic authored script exhausted")
        text = self._utterances[self._index]
        self._index += 1
        return [{"text": text, "start_ms": 0, "end_ms": len(pcm) // BYTES_PER_MS}]


class SyntheticAuthoredDiarizer:
    """One explicitly synthetic speaker covering received PCM, without retaining audio.

    This constant-space mock does not detect speakers or imply diarization quality.
    Its finite stream ceiling matches the coaching session's maximum lifetime.
    """

    diarizer_id = "synthetic-authored-v1"
    speaker_provenance = "authored-fixture"

    def __init__(self, config: LiveConfig):
        _synthetic_source(config)
        self._received_bytes = 0
        self._cancelled = config.cancelled
        self.closed = False

    def push(self, pcm: bytes) -> None:
        if self.closed or (self._cancelled is not None and self._cancelled()):
            raise LiveAudioError("Synthetic speech processing was cancelled")
        if not isinstance(pcm, bytes) or len(pcm) % 2 or len(pcm) > 32000:
            raise LiveAudioError("Invalid synthetic stream audio")
        if self._received_bytes + len(pcm) > MAX_SYNTHETIC_AUDIO_MS * BYTES_PER_MS:
            raise LiveAudioError("Synthetic stream exceeded its audio budget")
        self._received_bytes += len(pcm)

    def segments(self) -> list[dict[str, Any]]:
        if self.closed:
            return []
        until = self._received_bytes // BYTES_PER_MS
        return [] if until == 0 else [{"start_ms": 0, "end_ms": until, "speaker": 1}]

    def finish(self) -> list[dict[str, Any]]:
        return self.segments()

    def close(self) -> None:
        self.closed = True
        self._received_bytes = 0


class _ReadDeadline(Exception):
    """The wall-clock deadline passed while reading a response body."""


class _ReadCancelled(Exception):
    """The owner cancelled while a response body was being read."""


class _ReadFailed(Exception):
    """The body read ended without content; details stay on the reader thread."""


class _OpenDeadline(Exception):
    """The wall-clock deadline passed before a response existed."""


def provenance_id(prefix: str, *parts: str) -> str:
    """A `contracts.identifier`-safe label naming the backend family and its model.

    Characters outside the identifier charset become `-`, and a 12-hex SHA-256 prefix of
    the original names is appended so sanitized or truncated names cannot collide; the
    whole stays within 96 characters. Only the configured model/version names are
    included, never an endpoint or key.
    """
    digest = hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:12]
    safe = " ".join(_UNSAFE.sub("-", part) for part in parts)
    budget = 96 - len(prefix) - len(digest) - 2
    return f"{prefix} {safe[:budget].strip()} {digest}"


def _valid_host(netloc: str, hostname: str) -> bool:
    """A DNS hostname (IDNA in ASCII form), an IPv4 address, or a bracketed IPv6 literal.

    IPv6 zone identifiers (`%en0`) are refused: they name a local interface, not a host.
    """
    if netloc.startswith("["):
        if "%" in hostname:
            return False
        try:
            ipaddress.IPv6Address(hostname)
        except ValueError:
            return False
        return True
    return _HOSTNAME.fullmatch(hostname) is not None


def _https_endpoint(value: Any, label: str) -> str:
    parts = None
    # A bare trailing `?` or `#` parses as an empty query/fragment yet would still
    # corrupt the appended query, so the delimiters themselves are refused.
    if (
        isinstance(value, str)
        and len(value) <= 2048
        and _VISIBLE.fullmatch(value)
        and not set(value) & set("?#")
    ):
        try:
            parts = urllib.parse.urlsplit(value)
            # `.port` raises for a malformed or out-of-range port; 0 is refused here.
            port = parts.port
            if port is not None and not 1 <= port <= 65535:
                raise ValueError
        except ValueError:
            parts = None
    if (
        parts is None
        or parts.scheme != "https"
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or "@" in parts.netloc
        or not _valid_host(parts.netloc, parts.hostname)
        or not _PATH.fullmatch(parts.path)
    ):
        # Query and fragment are refused: the backend appends its own query string.
        raise LiveAudioError(f"{label} requires an https endpoint")
    return value


def _timeout(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 120:
        raise LiveAudioError("Invalid hosted processing timeout")
    return value


def _name(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise LiveAudioError(f"Invalid {label}")
    return value


def _wav(pcm: bytes) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(SAMPLE_RATE)
        target.writeframes(pcm)
    return buffer.getvalue()


def _interval(start: Any, end: Any, duration_ms: int, label: str) -> tuple[int, int]:
    """Seconds to bounded utterance-relative milliseconds, as the local path bounds them."""
    if (
        type(start) not in (int, float)
        or type(end) not in (int, float)
        or not math.isfinite(start)
        or not math.isfinite(end)
        or not 0 <= start <= end
    ):
        raise HostedSpeechError(f"{label} timestamp is invalid")
    start_ms, end_ms = round(start * 1000), round(end * 1000)
    if start_ms > duration_ms or end_ms > duration_ms + 1000:
        raise HostedSpeechError(f"{label} timestamp is invalid")
    return start_ms, min(end_ms, duration_ms)


def _abort_response(response: Any) -> None:
    """End a body read in progress by shutting the connection, then closing the response.

    urllib's response wraps `http.client.HTTPResponse` -> `BufferedReader` (`fp`) ->
    `SocketIO` (`raw`) -> socket (`_sock`); shutting the first layer with `shutdown`
    makes a blocked `recv` return, so the reader thread ends without a step timeout.
    """
    layer = response
    for _ in range(6):
        if callable(getattr(layer, "shutdown", None)):
            try:
                layer.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            break
        following = None
        for name in ("raw", "fp", "_sock"):
            candidate = getattr(layer, name, None)
            if candidate is not None:
                following = candidate
                break
        if following is None:
            break
        layer = following
    try:
        response.close()
    except OSError:
        pass


def _abort_connection(connection: Any) -> None:
    """Wake any blocked connect/send/recv on the connection's socket, then close it."""
    sock = getattr(connection, "sock", None)
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
    try:
        connection.close()
    except OSError:
        pass


def _stalled_count() -> int:
    """Prune finished resolver threads and count those still alive, process-wide."""
    with _STALLED_LOCK:
        _STALLED[:] = [thread for thread in _STALLED if thread.is_alive()]
        return len(_STALLED)


class _ConnectSlot:
    """One reservation against the process-wide bound, taken before any other work.

    Exchanges in flight and resolvers abandoned in a lookup share the bound, and the
    reservation is made atomically under the lock, so concurrent clients cannot all
    observe the count below the limit before any of them is registered. A slot is
    released when the exchange ends, or converted into a stalled entry when its
    helper thread is abandoned.
    """

    def __init__(self) -> None:
        self.open = True

    @classmethod
    def reserve(cls, label: str) -> _ConnectSlot:
        with _STALLED_LOCK:
            _STALLED[:] = [thread for thread in _STALLED if thread.is_alive()]
            if len(_STALLED) + _ACTIVE[0] >= MAX_STALLED_CONNECTS:
                raise HostedSpeechError(f"{label} has too many stalled connections; retry later")
            _ACTIVE[0] += 1
        return cls()

    def release(self, stalled: threading.Thread | None = None) -> None:
        if not self.open:
            return
        self.open = False
        with _STALLED_LOCK:
            _ACTIVE[0] -= 1
            if stalled is not None:
                _STALLED.append(stalled)


class _HostedClient:
    """One consented endpoint: bounded, sanitized, redirect-free, credential at use only.

    The exchange uses a caller-owned `http.client.HTTPSConnection` rather than an opaque
    opener, so a stop or the deadline can close the socket from the waiting thread and
    the helper thread checks an abort flag before sending headers, before sending the
    audio and before waiting for the response: no audio is uploaded after the caller
    gave up, and a name lookup that returns late finds the flag set and closes without
    connecting. Redirects are never followed (a 3xx status is refused).
    """

    def __init__(
        self,
        label: str,
        *,
        allow_hosted: bool,
        timeout_seconds: float,
        cancelled: Callable[[], bool] | None,
        load_key: Callable[..., str],
    ) -> None:
        if allow_hosted is not True:
            raise HostedSpeechError(f"{label} requires explicit hosted consent to send audio")
        self.label = label
        self.timeout = _timeout(timeout_seconds)
        self.cancelled = cancelled if cancelled is not None else (lambda: False)
        self.load_key = load_key

    def _read_body(self, response: Any, deadline: float) -> bytes:
        """Read at most the byte cap, ending early on cancellation or the deadline.

        A helper thread performs the blocking read with the transport's own inactivity
        timeout, so a pause shorter than the remaining budget is tolerated and chunked
        framing is never interrupted; the waiting loop polls the cancellation guard and
        the wall-clock deadline and, on either, shuts the connection so the read returns.
        """
        outcome: dict[str, Any] = {}

        def read() -> None:
            try:
                outcome["content"] = response.read(MAX_RESPONSE_BYTES + 1)
            except BaseException:
                # Any transport detail stays on this thread; the caller reports a
                # sanitized failure.
                outcome["failed"] = True

        thread = threading.Thread(target=read, name="rightyo-hosted-read", daemon=True)
        thread.start()
        while thread.is_alive():
            if self.cancelled():
                _abort_response(response)
                thread.join(READ_ABORT_JOIN_SECONDS)
                raise _ReadCancelled
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _abort_response(response)
                thread.join(READ_ABORT_JOIN_SECONDS)
                raise _ReadDeadline
            thread.join(min(READ_POLL_SECONDS, remaining))
        if "content" not in outcome:
            # The transport's own inactivity timeout equals the remaining budget, so a
            # read that dies at the deadline is reported as the deadline, not a failure.
            if time.monotonic() >= deadline:
                raise _ReadDeadline
            raise _ReadFailed
        return outcome["content"]

    def _wait(
        self,
        thread: threading.Thread,
        state: dict[str, Any],
        connection: Any,
        deadline: float,
        slot: _ConnectSlot,
    ) -> None:
        """Poll cancellation and the deadline while `thread` runs; abandon it on either."""
        while thread.is_alive():
            cancelled = self.cancelled()
            remaining = deadline - time.monotonic()
            if cancelled or remaining <= 0:
                state["abort"] = True
                _abort_connection(connection)
                # The exchange's slot becomes the abandoned thread's stalled entry.
                slot.release(stalled=thread)
                raise _ReadCancelled if cancelled else _OpenDeadline
            thread.join(min(READ_POLL_SECONDS, remaining))

    def _connect(self, connection: Any, deadline: float, slot: _ConnectSlot) -> None:
        """Phase one: resolve and connect on a helper thread that holds no audio.

        A name lookup cannot be interrupted, so on cancellation or the deadline the
        caller shuts the socket, records the thread as stalled and returns at once; the
        thread's closure references only the connection, never the request body, and
        when the resolver finally returns it finds the abort flag and closes without
        connecting. At most `MAX_STALLED_CONNECTS` such threads may be alive in the
        process, whichever clients abandoned them; beyond that a new request is refused
        rather than growing without bound, and a session restart does not reset it.
        """
        state = {"abort": False}
        outcome: dict[str, Any] = {}
        cancelled = self.cancelled

        def check() -> None:
            if state["abort"] or cancelled():
                raise _ReadCancelled
            if time.monotonic() >= deadline:
                raise _OpenDeadline

        def run() -> None:
            try:
                # Parent polling may not run before this helper is scheduled.
                check()
                connection.connect()
                check()
            except BaseException as error:
                outcome["error"] = error
                _abort_connection(connection)

        thread = threading.Thread(target=run, name="rightyo-hosted-connect", daemon=True)
        thread.start()
        self._wait(thread, state, connection, deadline, slot)
        if "error" in outcome:
            raise outcome["error"]

    def _send(
        self,
        connection: Any,
        target: str,
        body: bytes,
        headers: dict[str, str],
        deadline: float,
        slot: _ConnectSlot,
    ) -> Any:
        """Phase two: send the request and wait for the response headers.

        The body is handed to the helper thread only now, after the connection exists
        and the abort gate passed, through a one-slot hand-off the thread empties; the
        thread drops its reference as soon as the bytes are sent. Because the socket is
        already connected, shutting it on cancellation or the deadline makes a blocked
        send or receive raise promptly, so this thread never outlives the exchange by
        more than that.
        """
        state = {"abort": False}
        outcome: dict[str, Any] = {}
        handoff = [body]
        cancelled = self.cancelled

        def check() -> None:
            if state["abort"] or cancelled():
                raise _ReadCancelled
            if time.monotonic() >= deadline:
                raise _OpenDeadline

        def run() -> None:
            payload = b""
            try:
                check()
                payload = handoff.pop()
                check()
                connection.putrequest("POST", target)
                for name, value in headers.items():
                    check()
                    connection.putheader(name, value)
                # endheaders is the first wire write; preparation above is local.
                check()
                connection.endheaders()
                check()
                connection.send(payload)
                payload = b""
                check()
                response = connection.getresponse()
                outcome["response"] = response
                check()
            except BaseException as error:
                outcome["error"] = error
                if "response" in outcome:
                    _abort_response(outcome["response"])
                _abort_connection(connection)
            finally:
                payload = b""
                handoff.clear()

        thread = threading.Thread(target=run, name="rightyo-hosted-send", daemon=True)
        thread.start()
        try:
            self._wait(thread, state, connection, deadline, slot)
        except (_ReadCancelled, _OpenDeadline):
            if "response" in outcome:
                _abort_response(outcome["response"])
            raise
        if "error" in outcome:
            raise outcome["error"]
        return outcome["response"]

    def post(self, url: str, body: bytes, headers: dict[str, str], scheme: str) -> dict[str, Any]:
        """Payload-free boundary: a failure is re-raised fresh, without the inner frames.

        The frames below hold the utterance (`body`) and the response document; the
        sanitized message is carried out, `body` is dropped from this frame, and a new
        error is raised outside the handler, so no retained traceback holds the audio.
        """
        message = None
        try:
            return self._guarded_post(url, body, headers, scheme)
        except HostedSpeechError as error:
            message = str(error)
        del body
        raise HostedSpeechError(message) from None

    def _guarded_post(
        self, url: str, body: bytes, headers: dict[str, str], scheme: str
    ) -> dict[str, Any]:
        if self.cancelled():
            raise HostedSpeechError(f"{self.label} request was cancelled")
        # Reserve capacity first, before any credential is loaded or header built, so a
        # refusal never has a credential anywhere in its frames.
        slot = _ConnectSlot.reserve(self.label)
        try:
            return self._post(url, body, headers, scheme, slot)
        finally:
            slot.release()

    def _post(
        self, url: str, body: bytes, headers: dict[str, str], scheme: str, slot: _ConnectSlot
    ) -> dict[str, Any]:
        # One wall-clock deadline covers the credential lookup and the whole exchange.
        deadline = time.monotonic() + self.timeout
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "https" or not parts.hostname:
            raise HostedSpeechError(f"{self.label} requires an https endpoint")
        target = (parts.path or "/") + ("?" + parts.query if parts.query else "")
        # The TLS context and the connection object exist before any credential is
        # loaded, so a TLS setup failure can never retain a key in its traceback.
        try:
            context = self._tls_context(deadline)
        except (ssl.SSLError, OSError, ValueError):
            context = None
        if context is None:
            raise HostedSpeechError(f"{self.label} TLS configuration is unavailable")
        failure = None
        content = b""
        status = None
        response = None
        request_headers: dict[str, str] = {}
        # From here on every exit passes the `finally` that strips the credential.
        try:
            # TLS setup already spent part of the shared budget; the lookup gets the rest.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HostedSpeechError(f"{self.label} request exceeded its deadline")
            key = None
            try:
                key = self.load_key(cancelled=self.cancelled, timeout_seconds=remaining)
            except CredentialError:
                pass
            if key is None:
                if self.cancelled():
                    raise HostedSpeechError(f"{self.label} request was cancelled")
                raise HostedSpeechError(f"{self.label} credential is unavailable")
            if self.cancelled():
                del key
                raise HostedSpeechError(f"{self.label} request was cancelled")
            # Only the budget the credential lookup left is given to the transport, so
            # the whole operation stays within one `timeout_seconds` of its start.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                del key
                raise HostedSpeechError(f"{self.label} request exceeded its deadline")
            request_headers.update(
                {
                    **headers,
                    "Authorization": scheme + key,
                    "Content-Length": str(len(body)),
                    "Accept": "application/json",
                }
            )
            del key
            # No connection object exists until a credential is in hand; construction
            # touches no network, and any failure here still strips the header below.
            connection = http.client.HTTPSConnection(
                parts.hostname,
                parts.port or 443,
                timeout=max(remaining, MIN_TRANSPORT_SECONDS),
                context=context,
            )
            # Never reconnect behind the caller's back: a socket closed on abort stays closed.
            connection.auto_open = 0
        except BaseException:
            request_headers.pop("Authorization", None)
            raise
        # The transport's timeout is per operation, so a slowly dripping body could
        # outlive it; the exchange and the body read run on helper threads that the
        # deadline or cancellation stops waiting for, closing the connection.
        try:
            self._connect(connection, deadline, slot)
            if self.cancelled():
                raise _ReadCancelled
            response = self._send(connection, target, body, request_headers, deadline, slot)
            status = response.status
            if type(status) is int and 200 <= status <= 299:
                content = self._read_body(response, deadline)
        except _OpenDeadline:
            failure = f"{self.label} request exceeded its deadline"
        except _ReadDeadline:
            failure = f"{self.label} response exceeded the request deadline"
        except _ReadCancelled:
            failure = f"{self.label} request was cancelled"
        except _ReadFailed:
            failure = f"{self.label} connection failed or timed out"
        except (TimeoutError, socket.timeout, OSError, http.client.HTTPException):
            failure = f"{self.label} connection failed or timed out"
        finally:
            request_headers.pop("Authorization", None)
            if response is not None:
                try:
                    response.close()
                except OSError:
                    pass
            _abort_connection(connection)
        if (
            failure is None
            and status is not None
            and not (type(status) is int and 200 <= status <= 299)
        ):
            if type(status) is int and 300 <= status <= 399:
                # Never follow a redirect: the credential must not reach another host.
                failure = f"{self.label} redirect refused"
            elif status in (429, 503):
                failure = f"{self.label} temporarily unavailable; no automatic retry"
            elif type(status) is int and 100 <= status <= 599:
                failure = f"{self.label} request failed (HTTP {status})"
            else:
                failure = f"{self.label} request failed"
        # Raise outside the handlers so reflected bodies never survive as __context__.
        if failure is not None:
            raise HostedSpeechError(failure)
        if len(content) > MAX_RESPONSE_BYTES:
            raise HostedSpeechError(f"{self.label} response exceeds size limit")
        document = None
        try:
            document = json.loads(content)
        except (ValueError, UnicodeError, RecursionError):
            pass
        if not isinstance(document, dict):
            raise HostedSpeechError(f"{self.label} returned an invalid response")
        return document

    def _tls_context(self, deadline: float):
        """Ordinary TLS initialization; deadline-bound subclasses may override it."""
        return ssl.create_default_context()


def _multipart(fields: list[tuple[str, str]], filename: str, audio: bytes) -> tuple[bytes, str]:
    boundary = "rightyo-" + secrets.token_hex(16)
    parts = []
    for name, value in fields:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
        )
    body = "".join(parts).encode("utf-8")
    body += (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="{filename}"\r\nContent-Type: audio/wav\r\n\r\n'
    ).encode("ascii")
    body += audio + f"\r\n--{boundary}--\r\n".encode("ascii")
    return body, f"multipart/form-data; boundary={boundary}"


def _punctuate(words: list[str], text: str) -> list[str] | None:
    """Carry the response's punctuation onto bare words when both align exactly."""
    lowered = text.lower()
    cursor = 0
    result = []
    for word in words:
        index = lowered.find(word.lower(), cursor)
        if index < 0:
            return None
        # Only whitespace and leading punctuation (quotes, brackets) may precede a word.
        prefix = text[cursor:index].strip()
        if any(char.isalnum() or char.isspace() for char in prefix):
            return None
        end = index + len(word)
        while end < len(text) and not text[end].isspace():
            end += 1
        result.append(prefix + text[index:end])
        cursor = end
    if text[cursor:].strip():
        return None
    return result


def _monotonic(units: list[dict[str, Any]]) -> bool:
    """Units must not run backwards: starts and ends both non-decreasing in order.

    Reordered units would otherwise make a turn's start exclude earlier words or emit
    turns in decreasing time order; slight overlaps between neighbours are tolerated.
    """
    return all(
        later["start_ms"] >= earlier["start_ms"] and later["end_ms"] >= earlier["end_ms"]
        for earlier, later in zip(units, units[1:])
    )


def openai_units(document: dict[str, Any], duration_ms: int) -> list[dict[str, Any]]:
    """Utterance-relative units from a verbose_json transcription object."""
    label = "Hosted transcriber"
    text = document.get("text")
    if not isinstance(text, str) or len(text) > 4000:
        raise HostedSpeechError(f"{label} returned an invalid response")
    words, segments = document.get("words"), document.get("segments")
    if not text.strip():
        # Silence is only silence when nothing was timed: every timed field that is
        # present must be a list whose units, if any, carry blank text; anything else
        # contradicts the empty transcript and must not be dropped as if unsaid.
        for name, field in (("words", "word"), ("segments", "text")):
            if name not in document:
                continue
            value = document[name]
            if not isinstance(value, list) or not all(
                isinstance(unit, dict)
                and isinstance(unit.get(field), str)
                and not unit[field].strip()
                for unit in value
            ):
                raise HostedSpeechError(f"{label} returned inconsistent word timing")
        return []
    if isinstance(words, list) and words:
        if len(words) > 4000:
            raise HostedSpeechError(f"{label} returned an invalid response")
        units = []
        for word in words:
            value = word.get("word") if isinstance(word, dict) else None
            if not isinstance(value, str) or not value.strip() or len(value) > 200:
                raise HostedSpeechError(f"{label} returned an invalid response")
            start, end = _interval(word.get("start"), word.get("end"), duration_ms, label)
            units.append({"text": " " + value.strip(), "start_ms": start, "end_ms": end})
        if not _monotonic(units):
            raise HostedSpeechError(f"{label} returned inconsistent word timing")
        punctuated = _punctuate([unit["text"].strip() for unit in units], text)
        if punctuated is not None:
            for unit, value in zip(units, punctuated):
                unit["text"] = " " + value
            return units
        # Words that do not cover `text` in order would truncate or reorder the
        # transcript; use the complete segments instead, or fail closed.
        if not isinstance(document.get("segments"), list) or not document.get("segments"):
            raise HostedSpeechError(f"{label} returned inconsistent word timing")
    segments = document.get("segments")
    if isinstance(segments, list) and segments:
        if len(segments) > 1000:
            raise HostedSpeechError(f"{label} returned an invalid response")
        units = []
        for segment in segments:
            value = segment.get("text") if isinstance(segment, dict) else None
            if not isinstance(value, str) or len(value) > 4000:
                raise HostedSpeechError(f"{label} returned an invalid response")
            if not value.strip():
                continue
            start, end = _interval(segment.get("start"), segment.get("end"), duration_ms, label)
            if not value[:1].isspace():
                value = " " + value
            units.append({"text": value, "start_ms": start, "end_ms": end})
        # Segments must reproduce the transcript in time order; otherwise the response
        # is inconsistent.
        if " ".join("".join(unit["text"] for unit in units).split()) != " ".join(
            text.split()
        ) or not _monotonic(units):
            raise HostedSpeechError(f"{label} returned inconsistent segments")
        return units
    raise HostedSpeechError(f"{label} returned no timed units")


class OpenAICompatibleTranscriber:
    """`Transcriber` over `POST <endpoint>` in the OpenAI audio transcription schema.

    Schema read 2026-10-02 from the official OpenAPI document
    (github.com/openai/openai-openapi, main bb9b870, `info.version` 2.3.0), operation
    `POST /audio/transcriptions` on `https://api.openai.com/v1`: multipart/form-data
    fields `file`, `model`, `response_format`, optional `language`, and
    `timestamp_granularities[]` (`word`, `segment`); "`response_format` must be set
    `verbose_json` to use timestamp granularities", which "is not available for
    `gpt-4o-transcribe-diarize`", and `gpt-4o-transcribe`/`gpt-4o-mini-transcribe`
    support only `json`. The verbose_json response has `text`, `words[]` (`word`,
    `start`, `end` in seconds) and `segments[]` (`start`, `end`, `text`).

    Word units are preferred, with the response's punctuation restored when words and
    `text` align exactly and bare words otherwise; without `words` the segments are
    used; without either the utterance fails closed. Any other server must follow the
    same schema. `register` is accepted and ignored: cancellation is the `cancelled`
    guard before each request plus the request timeout.
    """

    recognizer_id = "hosted-openai-compatible"  # instances append the configured model

    def __init__(
        self,
        *,
        endpoint: str,
        model: str,
        allow_hosted: bool = False,
        language: str | None = None,
        timeout_seconds: float = 30,
        cancelled: Callable[[], bool] | None = None,
        load_key: Callable[..., str] = load_transcriber_api_key,
    ) -> None:
        self.endpoint = _https_endpoint(endpoint, "Hosted transcriber")
        self.model = _name(model, "hosted transcriber model")
        self.recognizer_id = transcriber_id({"kind": "hosted-openai-compatible", "model": model})
        if language is not None and (
            not isinstance(language, str) or not _LANGUAGE.fullmatch(language)
        ):
            raise LiveAudioError("Invalid hosted transcriber language")
        self.language = language
        self._client = _HostedClient(
            "Hosted transcriber",
            allow_hosted=allow_hosted,
            timeout_seconds=timeout_seconds,
            cancelled=cancelled,
            load_key=load_key,
        )

    def transcribe(
        self, pcm: bytes, register: Callable[[Any], None] | None = None
    ) -> list[dict[str, Any]]:
        # Payload-free boundary, as in `_HostedClient.post`: `pcm`, the multipart body
        # and the response document never survive in a failure's traceback.
        message = None
        try:
            return self._transcribe(pcm)
        except HostedSpeechError as error:
            message = str(error)
        del pcm
        raise HostedSpeechError(message) from None

    def _transcribe(self, pcm: bytes) -> list[dict[str, Any]]:
        if (
            not isinstance(pcm, bytes)
            or not pcm
            or len(pcm) % 2
            or len(pcm) > MAX_AUDIO_MS * BYTES_PER_MS
        ):
            raise HostedSpeechError("Invalid utterance audio")
        fields = [
            ("model", self.model),
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word"),
            ("timestamp_granularities[]", "segment"),
        ]
        if self.language is not None:
            fields.append(("language", self.language))
        body, content_type = _multipart(fields, "utterance.wav", _wav(pcm))
        document = self._client.post(self.endpoint, body, {"Content-Type": content_type}, "Bearer ")
        return openai_units(document, len(pcm) // BYTES_PER_MS)


def deepgram_timeline(
    document: dict[str, Any], window_ms: int, offset_ms: int
) -> list[dict[str, Any]]:
    """Stream-relative speaker runs from one pre-recorded response's labelled words."""
    label = "Hosted diarizer"
    words = None
    try:
        words = document["results"]["channels"][0]["alternatives"][0].get("words")
    except (KeyError, IndexError, TypeError, AttributeError):
        pass
    if not isinstance(words, list) or len(words) > 4000:
        raise HostedSpeechError(f"{label} returned an invalid response")
    # Evidence that the diarizer ran: per developers.deepgram.com/docs/diarization (read
    # 2026-10-03) `metadata.diarize_info` "is either present with both fields
    # [`model_uuid`, `arch`] or absent entirely", and "An absent block on a request that
    # asked for diarization means the diarizer did not run." A transcription without it
    # must not pass as valid unknown-speaker output.
    metadata = document.get("metadata")
    info = metadata.get("diarize_info") if isinstance(metadata, dict) else None
    if (
        not isinstance(info, dict)
        or not isinstance(info.get("model_uuid"), str)
        or not isinstance(info.get("arch"), str)
    ):
        raise HostedSpeechError(f"{label} diarization unavailable")
    timeline: list[dict[str, Any]] = []
    previous = None
    for word in words:
        if not isinstance(word, dict):
            raise HostedSpeechError(f"{label} returned an invalid response")
        start, end = _interval(word.get("start"), word.get("end"), window_ms, label)
        speaker = word.get("speaker")
        if speaker is None:
            # An unlabelled word breaks the run; the gap stays unknown downstream.
            previous = None
            continue
        if type(speaker) is not int or not 0 <= speaker <= 25:
            raise HostedSpeechError(f"{label} returned an invalid response")
        start, end = start + offset_ms, end + offset_ms
        # Only words that touch or nearly touch are joined; a longer gap between two
        # words of one speaker stays uncovered so a unit inside it remains unknown.
        if (
            previous is not None
            and previous["speaker"] == speaker + 1
            and start >= previous["start_ms"]
            and start - previous["end_ms"] <= MERGE_GAP_MS
        ):
            previous["end_ms"] = max(previous["end_ms"], end)
        else:
            previous = {"speaker": speaker + 1, "start_ms": start, "end_ms": end}
            timeline.append(previous)
    return [segment for segment in timeline if segment["start_ms"] < segment["end_ms"]]


class DeepgramDiarizer:
    """`Diarizer` over Deepgram pre-recorded `POST https://api.deepgram.com/v1/listen`.

    Read 2026-10-02 from developers.deepgram.com/docs/pre-recorded-audio and
    developers.deepgram.com/docs/diarization: the raw audio is the request body with
    `Content-Type: audio/wav` and `Authorization: Token <key>`; query `model` selects
    the model and `diarize_model` (`latest`, `v1`, `v2`) enables diarization ("The
    `diarize` parameter is deprecated. Use `diarize_model` instead"). Participation in
    Deepgram's Model Improvement Program "is the default"; per
    developers.deepgram.com/docs/the-deepgram-model-improvement-partnership-program and
    developers.deepgram.com/trust-security/your-data (read 2026-10-02), "Add
    `mip_opt_out=true` as a query parameter of all API requests that you want to be
    excluded from the Model Improvement Program", and "Opting out gives you zero data
    retention". Every request here carries `mip_opt_out=true`. The response's
    `results.channels[0].alternatives[0].words[]` carries `word`, `start`, `end`
    (seconds), `speaker` (zero-based integer) and `speaker_confidence`.

    Labels are assigned per request. Each `segments`/`finish` call sends only the
    trailing `window_ms` of pushed audio, sized to cover one utterance, and returns
    that window's timeline in stream milliseconds with consecutive words of one
    speaker at most `MERGE_GAP_MS` apart merged into a segment (a wider gap stays
    uncovered, so a unit inside it is unknown). "Speaker A" in one utterance is therefore not
    known to be the same person as "Speaker A" in the next: the service documents no
    cross-request label stability and none is invented here, so turns carry
    `speaker_provenance="diarization-utterance"`. Audio outside the window is not
    retained, and the whole-session timeline cap of the native backend does not apply.
    """

    speaker_provenance = "diarization-utterance"

    def __init__(
        self,
        *,
        allow_hosted: bool = False,
        endpoint: str = DEEPGRAM_ENDPOINT,
        model: str = "nova-3",
        diarize_model: str = "latest",
        window_ms: int = MAX_AUDIO_MS,
        timeout_seconds: float = 30,
        cancelled: Callable[[], bool] | None = None,
        load_key: Callable[..., str] = load_diarizer_api_key,
    ) -> None:
        self.endpoint = _https_endpoint(endpoint, "Hosted diarizer")
        self.model = _name(model, "hosted diarizer model")
        if diarize_model not in DEEPGRAM_DIARIZE_MODELS:
            raise LiveAudioError("Invalid hosted diarizer version")
        self.diarize_model = diarize_model
        # `speaker_provenance` stays the allowlisted contract value; this names the backend.
        self.diarizer_id = diarizer_id(
            {"kind": "hosted-deepgram", "model": model, "diarize_model": diarize_model}
        )
        if type(window_ms) is not int or not 1000 <= window_ms <= MAX_AUDIO_MS:
            raise LiveAudioError("Invalid hosted diarizer window")
        self.window_bytes = window_ms * BYTES_PER_MS
        self._client = _HostedClient(
            "Hosted diarizer",
            allow_hosted=allow_hosted,
            timeout_seconds=timeout_seconds,
            cancelled=cancelled,
            load_key=load_key,
        )
        self.pushed_bytes = 0
        self.closed = False
        self._buffer = bytearray()

    def push(self, pcm: bytes) -> None:
        if self.closed:
            raise HostedSpeechError("Hosted diarizer is closed")
        if not isinstance(pcm, bytes) or len(pcm) % 2 or len(pcm) > self.window_bytes:
            raise HostedSpeechError("Invalid audio frame")
        self._buffer.extend(pcm)
        self.pushed_bytes += len(pcm)
        if len(self._buffer) > self.window_bytes:
            del self._buffer[: len(self._buffer) - self.window_bytes]

    def segments(self) -> list[dict[str, Any]]:
        # Payload-free boundary: the audio window and response document stay in the
        # inner frames, which a re-raised failure does not carry.
        message = None
        try:
            return self._segments()
        except HostedSpeechError as error:
            message = str(error)
        raise HostedSpeechError(message) from None

    def _segments(self) -> list[dict[str, Any]]:
        if self.closed:
            raise HostedSpeechError("Hosted diarizer is closed")
        if not self._buffer:
            return []
        window = bytes(self._buffer)
        # Every request opts out of Deepgram's Model Improvement Program (see the class
        # docstring): consented audio is for this session's labels only.
        query = urllib.parse.urlencode(
            {"model": self.model, "diarize_model": self.diarize_model, "mip_opt_out": "true"}
        )
        document = self._client.post(
            self.endpoint + "?" + query, _wav(window), {"Content-Type": "audio/wav"}, "Token "
        )
        offset_ms = (self.pushed_bytes - len(window)) // BYTES_PER_MS
        return deepgram_timeline(document, len(window) // BYTES_PER_MS, offset_ms)

    def finish(self) -> list[dict[str, Any]]:
        return self.segments()

    def close(self) -> None:
        self.closed = True
        self._buffer.clear()


def _spec(value: Any, kinds: tuple[str, ...], allowed: dict[str, set[str]]) -> dict[str, Any]:
    if value is None:
        return {"kind": kinds[0]}
    if not isinstance(value, dict) or value.get("kind") not in kinds:
        raise LiveAudioError("Unknown speech backend kind")
    if set(value) - allowed[value["kind"]] - {"kind"}:
        raise LiveAudioError("Unknown speech backend setting")
    return dict(value)


def transcriber_spec(value: Any) -> dict[str, Any]:
    """Validate a `transcriber` configuration section; None selects whisper.cpp."""
    spec = _spec(
        value,
        TRANSCRIBER_KINDS,
        {
            "whisper.cpp": {"prompt", "max_context", "persistent_worker"},
            "hosted-openai-compatible": {"endpoint", "model", "language", "timeout_seconds"},
            SYNTHETIC_KIND: {"utterances"},
        },
    )
    if spec["kind"] == "whisper.cpp":
        if "prompt" in spec and spec["prompt"] is None:
            raise WhisperConfigError("Omit the Whisper prompt setting to disable it")
        validate_whisper_options(
            spec.get("max_context", 0), spec.get("prompt"), spec.get("persistent_worker", False)
        )
    elif spec["kind"] == SYNTHETIC_KIND:
        spec["utterances"] = _authored_script(spec.get("utterances"))
    elif spec["kind"] == "hosted-openai-compatible":
        spec["endpoint"] = _https_endpoint(spec.get("endpoint"), "Hosted transcriber")
        spec["model"] = _name(spec.get("model"), "hosted transcriber model")
        spec["timeout_seconds"] = _timeout(spec.get("timeout_seconds", 30))
        language = spec.get("language")
        if language is not None and (
            not isinstance(language, str) or not _LANGUAGE.fullmatch(language)
        ):
            raise LiveAudioError("Invalid hosted transcriber language")
        spec["language"] = language
    return spec


def diarizer_spec(value: Any) -> dict[str, Any]:
    """Validate a `diarizer` configuration section; None selects the native Nemotron stream."""
    spec = _spec(
        value,
        DIARIZER_KINDS,
        {
            "nemotron.cpp": set(),
            "hosted-deepgram": {"endpoint", "model", "diarize_model", "timeout_seconds"},
            SYNTHETIC_KIND: set(),
        },
    )
    if spec["kind"] == "hosted-deepgram":
        spec["endpoint"] = _https_endpoint(
            spec.get("endpoint", DEEPGRAM_ENDPOINT), "Hosted diarizer"
        )
        spec["model"] = _name(spec.get("model", "nova-3"), "hosted diarizer model")
        if spec.get("diarize_model", "latest") not in DEEPGRAM_DIARIZE_MODELS:
            raise LiveAudioError("Invalid hosted diarizer version")
        spec["diarize_model"] = spec.get("diarize_model", "latest")
        spec["timeout_seconds"] = _timeout(spec.get("timeout_seconds", 30))
    return spec


def is_hosted(spec: dict[str, Any]) -> bool:
    return spec["kind"].startswith("hosted-")


def is_synthetic(spec: dict[str, Any]) -> bool:
    return spec["kind"] == SYNTHETIC_KIND


def utterance_local_labels(spec: dict[str, Any]) -> bool:
    """Whether the selected diarizer's labels hold only within one utterance.

    Such labels are namespaced per utterance (`u7 Speaker A`), so a configured role for
    `Speaker A` could never match one; only a session-stable diarizer can carry roles.
    """
    implementation = _DIARIZERS.get(spec["kind"])
    provenance = getattr(implementation, "speaker_provenance", "diarization-timeline")
    return provenance == "diarization-utterance"


def transcriber_id(spec: dict[str, Any]) -> str:
    """The `recognizer_id` the selected transcriber stamps on turns (display-safe)."""
    if is_synthetic(spec):
        return SyntheticAuthoredTranscriber.recognizer_id
    if spec["kind"] == "hosted-openai-compatible":
        return provenance_id("hosted-openai-compatible", _name(spec["model"], "model"))
    return WhisperCppTranscriber.recognizer_id


def diarizer_id(spec: dict[str, Any]) -> str:
    """A display-safe id naming the selected diarizer and its version.

    The hosted id names the configured model and diarizer version; Deepgram's response
    metadata may name a more specific resolved model, which is not surfaced here because
    the id is advertised when the session starts, before any request.
    """
    if is_synthetic(spec):
        return SyntheticAuthoredDiarizer.diarizer_id
    if spec["kind"] == "hosted-deepgram":
        model = _name(spec["model"], "model")
        version = spec["diarize_model"]
        if version not in DEEPGRAM_DIARIZE_MODELS:
            raise LiveAudioError("Invalid hosted diarizer version")
        return provenance_id("hosted-deepgram", model, version)
    return NemotronCppDiarizer.diarizer_id


def speech_summary(transcriber: dict[str, Any], diarizer: dict[str, Any]) -> dict[str, Any]:
    """The `speech` object advertised on a live session's `started` event.

    Kinds and ids only: never an endpoint, local path, model file or credential.
    """
    transcriber, diarizer = transcriber_spec(transcriber), diarizer_spec(diarizer)
    return {
        "transcriber": {"kind": transcriber["kind"], "id": transcriber_id(transcriber)},
        "diarizer": {"kind": diarizer["kind"], "id": diarizer_id(diarizer)},
    }


_DIARIZERS = {
    "nemotron.cpp": NemotronCppDiarizer,
    "hosted-deepgram": DeepgramDiarizer,
    SYNTHETIC_KIND: SyntheticAuthoredDiarizer,
}
SERVICE_NAMES = {
    "whisper.cpp": "Whisper (configured model)",
    "nemotron.cpp": "Nemotron 3 (configured GGUF)",
    "hosted-openai-compatible": "OpenAI-compatible hosted",
    "hosted-deepgram": "Deepgram hosted",
    SYNTHETIC_KIND: "Authored synthetic mock (no speech recognition)",
}


def describe(spec: dict[str, Any]) -> dict[str, Any]:
    """A display-safe summary of a validated spec: kind, hosted flag and service name.

    Never includes the endpoint, model name, language or any credential, so it can be
    shown to a page or written to a snapshot.
    """
    return {
        "kind": spec["kind"],
        "hosted": is_hosted(spec),
        "service": SERVICE_NAMES[spec["kind"]],
        # True only for a diarizer whose labels hold within one utterance; the page
        # words its legend from this.
        "utterance_local": utterance_local_labels(spec),
    }


def transcriber_factory(
    spec: dict[str, Any], *, allow_hosted: bool = False
) -> Callable[[LiveConfig], Transcriber] | None:
    """A `LiveConfig.transcriber` value for a validated spec; None keeps the local default."""
    spec = transcriber_spec(spec)
    if spec["kind"] == "whisper.cpp":
        return None
    if is_synthetic(spec):
        return lambda config: SyntheticAuthoredTranscriber(config, spec["utterances"])

    def build(config: LiveConfig) -> Transcriber:
        return OpenAICompatibleTranscriber(
            endpoint=spec["endpoint"],
            model=spec["model"],
            allow_hosted=allow_hosted,
            language=spec["language"],
            timeout_seconds=spec["timeout_seconds"],
            cancelled=config.cancelled,
        )

    return build


def diarizer_factory(
    spec: dict[str, Any], *, allow_hosted: bool = False
) -> Callable[[LiveConfig], Diarizer] | None:
    """A `LiveConfig.diarizer` value for a validated spec; None keeps the local default."""
    spec = diarizer_spec(spec)
    if spec["kind"] == "nemotron.cpp":
        return None
    if is_synthetic(spec):
        return SyntheticAuthoredDiarizer

    def build(config: LiveConfig) -> Diarizer:
        return DeepgramDiarizer(
            allow_hosted=allow_hosted,
            endpoint=spec["endpoint"],
            model=spec["model"],
            diarize_model=spec["diarize_model"],
            window_ms=config.max_utterance_ms + 1000,
            timeout_seconds=spec["timeout_seconds"],
            cancelled=config.cancelled,
        )

    return build
