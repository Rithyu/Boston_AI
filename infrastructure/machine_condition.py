"""The measurement condition a run was taken under (docs/TESTING.md section 4a).

A figure destined for the report must come from a controlled run: browser and IDE closed, CPU load
recorded before the run, mode stated. `sample_before_run` records what the machine was doing;
`SuspendWatch` detects a system suspend inside the measured window, which `perf_counter` counts
through and which therefore produces impossible latencies.

Nothing here decides a figure is good. It records the condition so a reader can tell a controlled
reading from an uncontrolled one, and marks a run that spanned a suspend as invalid.
"""

from __future__ import annotations

import ctypes
import sys
import time
from dataclasses import asdict, dataclass, field

import psutil

# Process names (lower case, without .exe) that break the controlled condition. Browsers and IDEs,
# per the definition in TESTING.md 4a; the list is what is checked, so it is printed with the result.
BROWSERS = ("brave", "chrome", "msedge", "firefox", "opera", "vivaldi")
IDES = ("code", "cursor", "pycharm64", "pycharm", "idea64", "devenv", "windsurf")

# A suspend shows as perf_counter running ahead of unbiased interrupt time. Real suspends last
# seconds or more; the two clocks agree to well under a millisecond otherwise.
SUSPEND_TOLERANCE_S = 0.5


def _unbiased_interrupt_s() -> float | None:
    """Seconds of interrupt time excluding time spent suspended (Windows only)."""
    if sys.platform != "win32":
        return None
    v = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(v)):
        return None
    return v.value / 1e7  # 100 ns units


@dataclass(frozen=True)
class MachineCondition:
    mode: str
    cpu_load_pct: float
    cpu_sample_s: float
    ram_free_gb: float
    ram_total_gb: float
    on_ac_power: bool | None
    interfering: list[str] = field(default_factory=list)
    checked_names: list[str] = field(default_factory=list)

    @property
    def controlled(self) -> bool:
        return not self.interfering

    def to_dict(self) -> dict:
        return {**asdict(self), "controlled": self.controlled}

    def line(self) -> str:
        state = "CONTROLLED" if self.controlled else f"UNCONTROLLED ({', '.join(self.interfering)} running)"
        ac = {True: "mains", False: "battery", None: "power source unknown"}[self.on_ac_power]
        return (f"condition: {state}; mode {self.mode}; CPU {self.cpu_load_pct:.0f}% over {self.cpu_sample_s:.0f} s "
                f"before the run; RAM free {self.ram_free_gb:.1f} of {self.ram_total_gb:.1f} GB; {ac}")


def interfering_processes(names: list[str] | None = None, *, browsers=BROWSERS, ides=IDES) -> list[str]:
    """Distinct browser/IDE process names among `names` (default: the running processes)."""
    if names is None:
        names = []
        for p in psutil.process_iter(["name"]):
            try:
                names.append(p.info["name"] or "")
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    wanted = set(browsers) | set(ides)
    found = {n.lower().removesuffix(".exe") for n in names} & wanted
    return sorted(found)


def sample_before_run(mode: str, cpu_sample_s: float = 2.0) -> MachineCondition:
    """Blocks for `cpu_sample_s` measuring CPU load. Call before the run starts, not inside it."""
    load = psutil.cpu_percent(interval=cpu_sample_s)
    vm = psutil.virtual_memory()
    batt = psutil.sensors_battery()
    return MachineCondition(
        mode=mode, cpu_load_pct=float(load), cpu_sample_s=cpu_sample_s,
        ram_free_gb=vm.available / 2**30, ram_total_gb=vm.total / 2**30,
        on_ac_power=None if batt is None else bool(batt.power_plugged),
        interfering=interfering_processes(), checked_names=sorted(set(BROWSERS) | set(IDES)))


class SuspendWatch:
    """Measures time spent suspended between start() and stop().

    perf_counter keeps counting through a system suspend; unbiased interrupt time does not. Their
    difference over the run is the time suspended. `suspended_s` is None where it cannot be measured
    (non-Windows), which is reported as "not measured", never as zero.
    """

    def __init__(self, clock=time.perf_counter, unbiased=_unbiased_interrupt_s):
        self._clock, self._unbiased = clock, unbiased
        self._p0 = self._u0 = None
        self.suspended_s: float | None = None

    def start(self) -> SuspendWatch:
        self._p0, self._u0 = self._clock(), self._unbiased()
        return self

    def stop(self) -> float | None:
        p1, u1 = self._clock(), self._unbiased()
        if self._u0 is None or u1 is None:
            self.suspended_s = None
        else:
            self.suspended_s = max(0.0, (p1 - self._p0) - (u1 - self._u0))
        return self.suspended_s

    @property
    def run_invalid(self) -> bool | None:
        return None if self.suspended_s is None else self.suspended_s > SUSPEND_TOLERANCE_S

    def to_dict(self) -> dict:
        return {"suspended_s": self.suspended_s, "tolerance_s": SUSPEND_TOLERANCE_S, "run_invalid": self.run_invalid}
