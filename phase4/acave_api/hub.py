"""One long-lived INDI connection shared by the whole service.

A single worker thread owns the :class:`IndiClient`: it pumps the socket, runs queued calls
(device commands) one at a time, publishes a read-only snapshot of every property, and runs
the registered *watchers* on every pass (safety checks such as the mount park guard). Other
threads never touch the client; they use :meth:`DeviceHub.call` and :meth:`snapshot`.
"""

from __future__ import annotations

import copy
import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, TypeVar

from acave_devices.errors import AcaveError, DeviceTimeout, IndiConnectionError
from acave_devices.indi import IndiClient, Message, Property

log = logging.getLogger(__name__)
T = TypeVar("T")
Props = dict[tuple[str, str], Property]


def _call_name(fn: Callable) -> str:
    """Where a hub call comes from, for messages: "CameraService.prepare.<locals>.setup" -> "CameraService.prepare"
    ... setup; a lambda names its file and line."""
    code = getattr(fn, "__code__", None)
    name = getattr(fn, "__qualname__", "") or repr(fn)
    if code is not None and name.endswith("<lambda>"):
        return f"{name.replace('.<locals>.<lambda>', '')} (lambda, {code.co_filename.rsplit('/', 1)[-1]}:{code.co_firstlineno})"
    return name.replace(".<locals>.", ".")


class DeviceHub:
    def __init__(self, host: str = "127.0.0.1", port: int = 7624, timeout: float = 15.0,
                 pump_s: float = 0.05, snapshot_s: float = 0.5) -> None:
        self.host, self.port, self.timeout = host, port, timeout
        self.pump_s, self.snapshot_s = pump_s, snapshot_s
        self._calls: queue.Queue[tuple[Callable[[IndiClient], Any], Future[Any]]] = queue.Queue()
        self._watchers: list[Callable[[IndiClient], None]] = []
        self._listeners: list[Callable[[], None]] = []
        self._msg_listeners: list[Callable[[Message], None]] = []
        self._repeat: dict[tuple[str, str], tuple[float, int]] = {}  # line -> (last logged, repeats since)
        self._snap: Props = {}
        self._snap_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.connected = False
        self.last_error = ""
        self.messages: deque[dict] = deque(maxlen=100)  # recent driver log lines (also in the journal)
        self.heard: dict[str, float] = {}  # INDI device -> when it last sent anything (monotonic)
        self.pumped_at = 0.0  # when the worker last read from indiserver (it reads nothing while a call runs)
        self._running: tuple[str, float] | None = None  # the call the worker is in: (its name, since when)

    # ------------------------------------------------------------ lifecycle
    def start(self) -> DeviceHub:
        self._thread = threading.Thread(target=self._run, name="indi-hub", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(5)

    def watch(self, fn: Callable[[IndiClient], None]) -> None:
        """Run ``fn(client)`` in the worker thread after every pump (keep it quick)."""
        self._watchers.append(fn)

    def on_change(self, fn: Callable[[], None]) -> None:
        """Called (in the worker thread) after a new snapshot is published."""
        self._listeners.append(fn)

    def on_message(self, fn: Callable[[Message], None]) -> None:
        """Called (in the worker thread) for every driver message (keep it quick)."""
        self._msg_listeners.append(fn)

    # ---------------------------------------------------------------- reads
    def snapshot(self) -> Props:
        with self._snap_lock:
            return self._snap

    def prop(self, device: str, name: str) -> Property | None:
        return self.snapshot().get((device, name))

    def values(self, device: str, name: str) -> dict[str, object]:
        p = self.prop(device, name)
        return dict(p.values) if p else {}

    def devices(self) -> set[str]:
        return {d for d, _ in self.snapshot()}

    def find(self, prefixes: tuple[str, ...]) -> str | None:
        """First INDI device whose name starts with one of ``prefixes``."""
        return next((d for d in sorted(self.devices()) if d.startswith(prefixes)), None)

    # --------------------------------------------------------------- writes
    def call(self, fn: Callable[[IndiClient], T], timeout: float | None = None) -> T:
        """Run ``fn(client)`` in the worker thread and return its result (or raise its error)."""
        if not self.connected:
            raise IndiConnectionError(f"not connected to indiserver at {self.host}:{self.port}"
                                      + (f" ({self.last_error})" if self.last_error else ""))
        fut: Future[T] = Future()
        self._calls.put((fn, fut))
        wait_s = timeout if timeout is not None else self.timeout + 15
        try:
            return fut.result(wait_s)
        except FutureTimeout:
            # say which call held things up (without it, a failure here says nothing more)
            never_started = fut.cancel()
            run = self._running
            why = ""
            if run is not None:
                busy = f"{run[0]} (running {time.monotonic() - run[1]:.0f} s)"
                why = f": waited in line behind {busy}" if never_started else f": {busy}"
            raise DeviceTimeout(f"no answer through indiserver within {wait_s:.0f} s{why}") from None

    # ---------------------------------------------------------------- worker
    def _run(self) -> None:
        while not self._stop.is_set():
            client = IndiClient(self.host, self.port, self.timeout)
            client.on_message = self._message
            try:
                client.connect()
            except AcaveError as exc:
                self._disconnected(str(exc))
                self._stop.wait(2.0)
                continue
            self.connected, self.last_error = True, ""
            log.info("connected to indiserver %s:%s", self.host, self.port)
            try:
                self._serve(client)
            except AcaveError as exc:
                log.warning("indiserver connection lost: %s", exc)
                self._disconnected(str(exc))
            except Exception as exc:  # noqa: BLE001 - never let the one INDI thread die: every value would freeze
                log.exception("INDI worker failed; reconnecting")
                self._disconnected(f"internal error: {exc}")
                self._stop.wait(1.0)
            finally:
                client.close()
        self.connected = False

    def _message(self, m: Message) -> None:
        if m.device:
            self.heard[m.device] = time.monotonic()
        for fn in self._msg_listeners:
            try:
                fn(m)
            except Exception:
                log.exception("message listener failed")
        key = (m.device, m.text)  # a failing driver can repeat lines many times a second: log each once a minute
        now = time.monotonic()
        last, quiet = self._repeat.get(key, (0.0, 0))
        if now - last < 60.0:
            self._repeat[key] = (last, quiet + 1)
            return
        if len(self._repeat) > 500:
            self._repeat.clear()
        self._repeat[key] = (now, 0)
        log.info("[%s] %s%s", m.device, m.text, f" (repeated {quiet} times in the last minute)" if quiet else "")
        self.messages.append({"device": m.device, "text": m.text, "timestamp": m.timestamp})

    def ping(self, device: str) -> None:
        """Ask ``device`` for its CONNECTION property: a working driver answers at once (``heard`` moves on), a
        hung one does not (a camera driver can hang after a stopped recording and stay silent while its last
        properties still show it connected)."""
        name = device.replace('"', "")
        self.call(lambda c: c._send(f'<getProperties version="1.7" device="{name}" name="CONNECTION"/>'),  # noqa: SLF001
                  timeout=10)

    def device_messages(self, device: str, limit: int = 10) -> list[dict]:
        return [m for m in list(self.messages) if m["device"] == device][-limit:]

    def _disconnected(self, why: str) -> None:
        self.connected, self.last_error = False, why
        self._fail_pending(IndiConnectionError(why))
        with self._snap_lock:
            self._snap = {}
        self._notify()

    def _fail_pending(self, exc: Exception) -> None:
        while True:
            try:
                _, fut = self._calls.get_nowait()
            except queue.Empty:
                return
            fut.set_exception(exc)

    def _serve(self, client: IndiClient) -> None:
        last_snap = 0.0
        while not self._stop.is_set():
            got = client.pump(self.pump_s)
            self.pumped_at = time.monotonic()
            if got:
                now = time.monotonic()
                for dev, _name in got:
                    self.heard[dev] = now
            changed = bool(got)
            while True:
                try:
                    fn, fut = self._calls.get_nowait()
                except queue.Empty:
                    break
                if fut.set_running_or_notify_cancel():
                    self._running = (_call_name(fn), time.monotonic())
                    try:
                        fut.set_result(fn(client))
                    except IndiConnectionError:
                        fut.set_exception(IndiConnectionError("lost connection to indiserver"))
                        raise
                    except Exception as exc:  # noqa: BLE001 - handed to the caller
                        fut.set_exception(exc)
                    finally:
                        self._running = None
                changed = True
            for w in self._watchers:
                try:
                    w(client)
                except IndiConnectionError:
                    raise
                except Exception:  # a broken watcher must not stop the hub
                    log.exception("watcher failed")
            if changed or time.monotonic() - last_snap > self.snapshot_s:
                with self._snap_lock:
                    self._snap = copy.deepcopy(client.stream.props)
                last_snap = time.monotonic()
                self._notify()

    def _notify(self) -> None:
        for fn in self._listeners:
            try:
                fn()
            except Exception:
                log.exception("listener failed")
