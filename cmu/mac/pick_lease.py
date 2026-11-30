"""The driver lease for the pick tools (seepick.py, pick_map.py and pickrun.py through pick_map), so a remote page cannot
write over a running pick test (FAULTS.json stand-written-over-running-pick-test).

The lease is enforced only by the phone page's writer, microduck-simulator/desktop/duck-command.py: lease_refusal
(:138-154) refuses a page's non-stop set/merge/supply while another client's record in <command file>.driver is less
than IDLE_S (20 s) old by time.monotonic(), under flock on <command file>.driver.lock (lease_lock :91-96, holder :99-108).
walk_wired.py never reads the lease. The pick tools write the command file directly on the same machine (the A7Z, beside
the camera), so taking the lease means writing a record duck-command.py honours: the same file, lock, JSON keys
{"id", "name", "last"} and clock.

What still passes on purpose: a page's Stop and Torque off (duck-command.is_stop: monitor, off, or a zero walk marked
"stop") and its "Take over" (op "take", after a confirm). Both hand the lease to the page; the next command a pick tool
sends then raises LeaseLost and the tool stops writing, so the page's stop stays in force.
"""
import contextlib
import fcntl
import json
import os
import signal
import threading
import time

IDLE_S = 20.0       # duck-command.IDLE_S: a record older than this is free
RENEW_S = 5.0       # the renew thread's period (covers a tool blocked in input(), e.g. pick_map's "put the ball" ask)
SEND_RENEW_S = 1.0  # a command renews the record at most this often
CLIENT_ID = "pick-test"


class LeaseLost(RuntimeError):
    """Another client (a page's Stop, Torque off or Take over) holds the lease: this tool stops writing commands."""


class PickLease:
    def __init__(self, cmd_path, client_id=CLIENT_ID, name=CLIENT_ID, renew_s=RENEW_S, log=print):
        self.path = cmd_path + ".driver"
        self.lock_path = self.path + ".lock"
        self.id, self.name, self.renew_s, self.log = client_id, name, renew_s, log
        self.held, self.lost = False, None
        self.last_renew = -1e9
        self._stop = threading.Event()
        self._thread = None
        self._old_handlers = {}

    @contextlib.contextmanager
    def _lock(self):
        with open(self.lock_path, "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _holder(self):
        try:
            with open(self.path) as f:
                d = json.load(f)
        except (OSError, ValueError):
            return None
        try:
            return d if 0 <= time.monotonic() - d["last"] <= IDLE_S else None
        except (KeyError, TypeError):
            return None

    def _write(self):
        tmp = self.path + ".pick.tmp"
        with open(tmp, "w") as f:
            json.dump({"id": self.id, "name": self.name, "last": time.monotonic()}, f)
        os.replace(tmp, self.path)
        self.last_renew = time.monotonic()

    def take(self):
        """Take the lease for this test (as a page's "Take over" does)."""
        with self._lock():
            d = self._holder()
            if d and d.get("id") != self.id:
                self.log(f"lease: taken over from {d.get('name')} for the pick test")
            self._write()
        self.held, self.lost = True, None

    def renew(self):
        """Renew while this tool holds it (or it went free); False once another client took it."""
        if self.lost is not None:
            return False
        with self._lock():
            d = self._holder()
            if d and d.get("id") != self.id:
                self.lost = d.get("name") or d.get("id")
                self.held = False
                return False
            self._write()
        return True

    def release(self):
        """Remove the record if it is this tool's (a page that took over keeps its own)."""
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        with self._lock():
            try:
                with open(self.path) as f:
                    d = json.load(f)
            except (OSError, ValueError):
                d = None
            if d and d.get("id") == self.id:
                os.remove(self.path)
        self.held = False

    def guard(self, send):
        """send, taking the lease before the first command and renewing it; LeaseLost once another client holds it."""
        def leased(cmd):
            if not self.held and self.lost is None:
                self.take()
            elif time.monotonic() - self.last_renew >= SEND_RENEW_S:
                self.renew()
            if self.lost is not None:
                raise LeaseLost(f"{self.lost} took the driver lease (a Stop, Torque off or Take over from a page): "
                                "the pick test stops writing commands")
            send(cmd)
        return leased

    def _run(self):
        while not self._stop.wait(self.renew_s):
            if not self.renew():
                return

    def __enter__(self):
        self.take()
        self._thread = threading.Thread(target=self._run, name="pick-lease", daemon=True)
        self._thread.start()
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGHUP):   # timeout(1) and a dropped ssh: unwind so __exit__ releases
                self._old_handlers[sig] = signal.signal(sig, _exit_on_signal)
        return self

    def __exit__(self, *exc):
        self.release()
        for sig, h in self._old_handlers.items():
            signal.signal(sig, h)
        self._old_handlers.clear()
        return False


def _exit_on_signal(signum, frame):
    raise SystemExit(128 + signum)
