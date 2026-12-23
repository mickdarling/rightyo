"""Bounded pipe client for the optional, locally built whisper.cpp helper."""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import selectors
import struct
import subprocess
import threading
import time
from functools import partial
from pathlib import Path


class WorkerUnavailable(Exception):
    """A deadline or broken pipe. Only the processor may schedule recovery."""


def worker_executable(cli: str | Path) -> Path:
    """Look beside the configured CLI, which may itself be a symlink."""
    helper = Path(cli).absolute().with_name("rightyo-whisper-worker")
    if not helper.is_file() or not os.access(helper, os.X_OK):
        raise ValueError
    return helper


def _exchange(process, pcm, limit, deadline, cancelled):
    """One request at a time. No feeder thread or unbounded blocking pipe writes."""
    request = secrets.randbits(32)
    with selectors.DefaultSelector() as selector:

        def ready():
            while True:
                if cancelled and cancelled():
                    raise InterruptedError
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError
                if selector.select(min(left, 0.05)):
                    return

        writer = process.stdin.fileno()
        reader = process.stdout.fileno()
        selector.register(writer, selectors.EVENT_WRITE)
        for part in (struct.pack("<II", request, len(pcm)), pcm):
            view = memoryview(part)
            while view:
                ready()
                try:
                    count = os.write(writer, view)
                except BlockingIOError:
                    continue
                if not count:
                    raise BrokenPipeError
                view = view[count:]
        selector.unregister(writer)
        selector.register(reader, selectors.EVENT_READ)
        reply = bytearray()
        while True:
            ready()
            try:
                chunk = os.read(reader, min(65536, limit + 1 - len(reply)))
            except BlockingIOError:
                continue
            if not chunk:
                raise BrokenPipeError
            reply.extend(chunk)
            if len(reply) > limit:
                raise ValueError
            if b"\n" in chunk:
                if not chunk.endswith(b"\n") or reply.count(b"\n") != 1:
                    raise ValueError
                break
    result = json.loads(reply.decode("utf-8"))
    if not isinstance(result, dict) or type(result.get("id")) is not int or result["id"] != request:
        raise ValueError
    return result


def _reap(process):
    with contextlib.suppress(OSError):
        process.kill()
    process.stdin.close()
    process.stdout.close()
    process.wait(timeout=2)


class WhisperWorker:
    """One lazy child per transcriber. Never hold the lock over I/O or registration."""

    def __init__(self, config, sandbox, limit):
        self._command = [
            str(worker_executable(config.whisper_executable)),
            str(Path(config.whisper_model).resolve()),
            str(config.whisper_max_context),
            config.whisper_prompt or "",
        ]
        self._sandbox = sandbox
        self._limit = limit
        self._timeout = config.timeout_seconds
        self._cancelled = config.cancelled
        self._lock = threading.Lock()
        self._process = None
        self._busy = False
        self._closed = False

    def reset(self, *, closing=False):
        cleanup = self.interrupt(closing=closing)
        if cleanup is not None:
            cleanup()

    def interrupt(self, *, closing=False):
        """Detach and kill at the boundary. Reap outside the owner's lifecycle lock."""
        with self._lock:
            self._closed |= closing
            process, self._process = self._process, None
            if process is None:
                return
            with contextlib.suppress(OSError):
                process.kill()
            # The I/O owner closes busy descriptors to avoid fd reuse races.
            return None if self._busy else partial(_reap, process)

    def _acquire(self):
        with self._lock:
            if self._closed or self._busy:
                raise ValueError
            if self._process is not None and self._process.poll() is not None:
                _reap(self._process)
                self._process = None
            if self._process is None:
                self._process = subprocess.Popen(
                    self._command,
                    cwd=self._sandbox,
                    env={"PATH": os.defpath, "HOME": self._sandbox, "TMPDIR": self._sandbox},
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=0,
                )
            self._busy = True
            return self._process

    def decode(self, pcm, register):
        if len(pcm) > 15 * 32000 or len(pcm) % 2:
            raise ValueError
        if not any(pcm):
            return {"transcription": []}
        deadline = time.monotonic() + self._timeout
        process = self._acquire()
        success = False
        try:
            if register is not None:
                register(process)
            for pipe in (process.stdin, process.stdout):
                os.set_blocking(pipe.fileno(), False)
            result = _exchange(process, pcm, self._limit, deadline, self._cancelled)
            if self._cancelled and self._cancelled():
                raise InterruptedError
            with self._lock:
                if self._process is not process:
                    raise InterruptedError
                self._busy = False
                success = True
            return result
        except (BrokenPipeError, TimeoutError):
            with self._lock:
                interrupted = self._process is not process
            if interrupted or (self._cancelled and self._cancelled()):
                raise InterruptedError from None
        finally:
            if not success:
                with self._lock:
                    self._process = None
                    self._busy = False
                _reap(process)
        raise WorkerUnavailable
