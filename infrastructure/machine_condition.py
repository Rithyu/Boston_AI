"""The measurement condition a run was taken under (docs/TESTING.md section 4a).

A figure destined for the report must come from a controlled run: browser and IDE closed, CPU load
recorded before the run, mode stated. `sample_before_run` records what the machine was doing;
`SuspendWatch` detects a system suspend inside the measured window. On Windows `perf_counter` counts
through a suspend and produces impossible latencies; on macOS `perf_counter` (mach_absolute_time) stops
while asleep, so latencies stay sane but the run still has a hole in it. Either way the run is invalid.
`machine_profile` records which hardware produced a report (two profiles exist: Windows CPU-only and
Apple Silicon).

Nothing here decides a figure is good. It records the condition so a reader can tell a controlled
reading from an uncontrolled one, and marks a run that spanned a suspend as invalid.
"""

from __future__ import annotations

import ctypes
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field

import psutil

# Process names (lower case, without .exe, without a macOS " Helper (...)" suffix) that break the
# controlled condition. Browsers and IDEs, per the definition in TESTING.md 4a; the list is what is
# checked, so it is printed with the result. Windows names first, then macOS application names.
# "claude" covers the desktop app and the CLI the coding assistant runs in: a run it launches is never
# controlled (TESTING.md 4a, rule 1).
BROWSERS = ("brave", "chrome", "msedge", "firefox", "opera", "vivaldi",
            "google chrome", "safari", "arc", "microsoft edge", "brave browser")
IDES = ("code", "cursor", "pycharm64", "pycharm", "idea64", "devenv", "windsurf",
        "idea", "zed", "claude")

_HELPER = re.compile(r" helper( \(.*\))?$")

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


def _clock_s(clock_id: int | None):
    if clock_id is None:
        return None
    return lambda: time.clock_gettime(clock_id)


def suspend_clocks(platform_name: str = sys.platform):
    """(clock that counts through a suspend, clock that does not) for this platform, or None for the
    second when no such pair exists (then the suspend check is "not measured").

    - Windows: perf_counter counts through suspend; QueryUnbiasedInterruptTime does not.
    - macOS: CLOCK_MONOTONIC counts through sleep; CLOCK_UPTIME_RAW does not. (perf_counter is
      mach_absolute_time, which also stops while asleep, so it cannot serve as the first clock.)
    - Linux: CLOCK_BOOTTIME counts through suspend; CLOCK_MONOTONIC does not.
    """
    if platform_name == "win32":
        return time.perf_counter, _unbiased_interrupt_s
    if platform_name == "darwin":
        through, stops = getattr(time, "CLOCK_MONOTONIC", None), getattr(time, "CLOCK_UPTIME_RAW", None)
    elif platform_name.startswith("linux"):
        through, stops = getattr(time, "CLOCK_BOOTTIME", None), getattr(time, "CLOCK_MONOTONIC", None)
    else:
        through = stops = None
    if through is None or stops is None:
        return time.perf_counter, lambda: None
    return _clock_s(through), _clock_s(stops)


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
    found = {_normalise(n) for n in names} & wanted
    return sorted(found)


def _normalise(name: str) -> str:
    """'Code.exe' -> 'code'; 'Google Chrome Helper (Renderer)' -> 'google chrome'."""
    return _HELPER.sub("", name.lower().removesuffix(".exe").strip())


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

    One clock keeps counting through a system suspend, the other does not (`suspend_clocks`). Their
    difference over the run is the time suspended. `suspended_s` is None where it cannot be measured,
    which is reported as "not measured", never as zero.
    """

    def __init__(self, clock=None, unbiased=None):
        through, stops = suspend_clocks()
        self._clock = clock if clock is not None else through
        self._unbiased = unbiased if unbiased is not None else stops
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


# ---- hardware profile ---------------------------------------------------------------------------

def _sysctl(name: str) -> str | None:
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def _thermal_macos() -> str | None:
    """`pmset -g therm` text, condensed; None when not available (reported as not measured)."""
    try:
        out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    return "; ".join(lines) or None


def _torch_devices() -> dict:
    """Which accelerators torch sees. Imports torch only if it is already importable."""
    try:
        import torch
    except Exception:  # noqa: BLE001 - absence is recorded, not raised
        return {"torch": None, "cuda": None, "mps": None}
    mps = getattr(torch.backends, "mps", None)
    return {"torch": torch.__version__, "cuda": bool(torch.cuda.is_available()),
            "mps": bool(mps.is_available()) if mps is not None else False}


def machine_profile() -> dict:
    """Which machine produced a report. Unknown fields are None ("not measured"), never 0 or ""."""
    chip = None
    model = None
    if sys.platform == "darwin":
        chip = _sysctl("machdep.cpu.brand_string")
        model = _sysctl("hw.model")
    elif sys.platform == "win32":
        chip = platform.processor() or None
    else:
        chip = platform.processor() or None
    profile = {
        "os": platform.system() or None,
        "os_version": platform.release() or None,
        "arch": platform.machine() or None,
        "chip": chip,
        "model": model,
        "cpu_count": os.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "python": platform.python_version(),
        "thermal": _thermal_macos() if sys.platform == "darwin" else None,
        **_torch_devices(),
    }
    profile["label"] = _label(profile)
    return profile


def _label(p: dict) -> str:
    """Short human label, e.g. 'Apple M4 (Mac16,12), 16 GB' or 'Windows, AMD Ryzen ..., 14 GB'."""
    parts = [x for x in (p.get("chip"), f"({p['model']})" if p.get("model") else None) if x]
    head = " ".join(parts) if parts else (p.get("os") or "unknown machine")
    return f"{head}, {p['ram_total_gb']:g} GB" if p.get("ram_total_gb") else head
