"""Cooperative stop policy; no subprocess or GPU work is needed to poll it."""

from contextlib import contextmanager
from dataclasses import dataclass
import ctypes
import signal
import sys
import time


@dataclass(frozen=True)
class PowerStatus:
    on_ac: bool | None
    percent: int | None
    has_battery: bool | None
    remaining_minutes: int | None = None


class _SystemPowerStatus(ctypes.Structure):
    _fields_ = [
        ("ac", ctypes.c_ubyte),
        ("flags", ctypes.c_ubyte),
        ("percent", ctypes.c_ubyte),
        ("saver", ctypes.c_ubyte),
        ("lifetime", ctypes.c_uint32),
        ("full_lifetime", ctypes.c_uint32),
    ]


def read_power_status() -> PowerStatus:
    if sys.platform != "win32":
        return PowerStatus(None, None, None)
    status = _SystemPowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return PowerStatus(None, None, None)
    return PowerStatus(
        on_ac=bool(status.ac) if status.ac in (0, 1) else None,
        percent=status.percent if status.percent <= 100 else None,
        has_battery=not bool(status.flags & 128) if status.flags != 255 else None,
        remaining_minutes=status.lifetime // 60 if status.lifetime != 0xFFFFFFFF else None,
    )


class StopController:
    """Latch the first stop request; call from safe training/validation boundaries."""

    def __init__(self, max_minutes: float | None, reserve_percent: int,
                 *, clock=time.monotonic, read_power=read_power_status):
        self.clock = clock
        self.read_power = read_power
        self.deadline = None if max_minutes is None else clock() + max_minutes * 60
        self.reserve_percent = reserve_percent
        self.next_power_check = -float("inf")
        self.reason = None

    def __call__(self) -> str | None:
        if self.reason is not None:
            return self.reason
        now = self.clock()
        if self.deadline is not None and now >= self.deadline:
            self.reason = "session time limit reached"
        elif now >= self.next_power_check:
            self.next_power_check = now + 5
            supply = self.read_power()
            if supply.on_ac is not True and supply.has_battery is not False:
                if supply.percent is not None and supply.percent <= self.reserve_percent:
                    self.reason = f"battery {supply.percent}% reached reserve {self.reserve_percent}%"
                elif supply.percent is None and self.deadline is None:
                    self.reason = "battery level is unknown; set a session limit with --max-minutes"
        return self.reason

    def _signal(self, signum, _frame):
        # Do not raise during torch/optimizer or filesystem calls.
        if self.reason is None:
            self.reason = f"stop requested via {signal.Signals(signum).name}"

    @contextmanager
    def signals(self):
        originals = {}
        try:
            for name in ("SIGINT", "SIGBREAK", "SIGTERM"):
                sig = getattr(signal, name, None)
                if sig is not None:
                    originals[sig] = signal.signal(sig, self._signal)
            yield self
        finally:
            for sig, previous in originals.items():
                signal.signal(sig, previous)
