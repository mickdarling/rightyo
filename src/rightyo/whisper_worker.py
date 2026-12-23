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


def _kill(process):
    with contextlib.suppress(OSError):
        process.kill()


def _wait(process):
    # TimeoutExpired.cmd contains the prompt. Never propagate it from teardown.
    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
        process.wait(timeout=2)


def _reap(process, *, boundary=False):
    _kill(process)
    for pipe in (process.stdin, process.stdout):
        with contextlib.suppress(OSError, ValueError):
            pipe.close()
    if boundary:
        # Normally SIGKILL settles immediately. Don't stall a host control
        # transition on a slow OS wait for an already detached, killed child.
        try:
            process.wait(timeout=0.02)
        except (subprocess.TimeoutExpired, OSError):
            with contextlib.suppress(RuntimeError):
                threading.Thread(target=_wait, args=(process,), daemon=True).start()
    else:
        _wait(process)


class WhisperWorker:
    """One child per transcriber. Never hold the lock over I/O or registration."""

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
        self._lock = threading.Condition()
        self._process = None
        self._busy = False
        self._closed = False
        self._generation = 0
        self._starter = None
        self._pending = False

    @property
    def generation(self):
        with self._lock:
            return self._generation

    def reset(self, *, closing=False, generation=None):
        cleanup = self.interrupt(closing=closing, generation=generation)
        if cleanup is not None:
            cleanup()
        if closing:
            with self._lock:
                starter = self._starter
            if starter is not None and starter is not threading.current_thread():
                # Popen itself is not cancellable. A late return owns its own reap.
                starter.join(timeout=0.05)

    def interrupt(self, *, closing=False, generation=None):
        """Invalidate even an unpublished spawn. Run cleanup outside lifecycle locks."""
        with self._lock:
            if generation is not None and generation != self._generation:
                return
            self._closed |= closing
            self._generation += 1
            self._pending = False
            self._lock.notify_all()
            process, self._process = self._process, None
            if process is None:
                return
            # The I/O owner closes busy descriptors to avoid fd reuse races.
            return partial(_kill, process) if self._busy else partial(_reap, process, boundary=True)

    def _spawn(self):
        # The native helper loads weights before reading its first header.
        # No synthetic audio, decoder state or protocol change is needed.
        return subprocess.Popen(
            self._command,
            cwd=self._sandbox,
            env={"PATH": os.defpath, "HOME": self._sandbox, "TMPDIR": self._sandbox},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )

    def prewarm(self, *, generation=None):
        """Coalesce requests, including a new public interval during a cancelled spawn."""
        with self._lock:
            if self._closed or self._process is not None or self._pending:
                return
            if generation is not None and generation != self._generation:
                return
            self._pending = True
            if self._starter is None:
                self._starter = threading.Thread(
                    target=self._warm, name="rightyo-whisper-prewarm", daemon=True
                )
                try:
                    self._starter.start()
                except RuntimeError:
                    self._starter = None
                    self._pending = False

    def _warm(self):
        while True:
            with self._lock:
                self._lock.wait_for(lambda: not self._busy or not self._pending)
                if not self._pending or self._process is not None:
                    self._pending = False
                    self._starter = None
                    self._lock.notify_all()
                    return
                generation = self._generation
            process = None
            try:
                if self._cancelled and self._cancelled():
                    continue
                if generation != self.generation:
                    continue
                process = self._spawn()
                if process.poll() is not None:
                    continue
                with self._lock:
                    if generation == self._generation:
                        self._process = process
                        process = None
            except Exception:  # Best effort only. Leave the next decode free to start cold.
                pass
            finally:
                if process is not None:
                    _reap(process)
                with self._lock:
                    if generation == self._generation:
                        self._pending = False

    def _acquire(self, generation, deadline):
        with self._lock:
            if not self._lock.wait_for(
                lambda: self._starter is None or generation != self._generation,
                timeout=max(0, deadline - time.monotonic()),
            ):
                raise WorkerUnavailable
            if self._closed or generation != self._generation:
                raise InterruptedError
            if self._busy:
                raise ValueError
            self._busy = True
            process = self._process
        try:
            if process is not None and process.poll() is not None:
                _reap(process)
                process = None
            if process is None:
                if generation != self.generation:
                    raise InterruptedError
                try:
                    process = self._spawn()
                except OSError:
                    raise WorkerUnavailable from None
            with self._lock:
                if generation != self._generation:
                    raise InterruptedError
                self._process = process
            return process
        except BaseException:
            self._discard(process)
            raise

    def _discard(self, process):
        if process is not None:
            _reap(process)
        with self._lock:
            self._process = None
            self._busy = False
            self._lock.notify_all()

    def decode(self, pcm, register, *, generation=None):
        if len(pcm) > 15 * 32000 or len(pcm) % 2:
            raise ValueError
        if not any(pcm):
            return {"transcription": []}
        deadline = time.monotonic() + self._timeout
        process = self._acquire(self.generation if generation is None else generation, deadline)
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
                self._lock.notify_all()
                success = True
            return result
        except (BrokenPipeError, TimeoutError):
            with self._lock:
                interrupted = self._process is not process
            if interrupted or (self._cancelled and self._cancelled()):
                raise InterruptedError from None
        finally:
            if not success:
                self._discard(process)
        raise WorkerUnavailable
