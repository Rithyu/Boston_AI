"""The measurement condition is recorded, and a suspend inside a run is detected (TESTING.md 4a)."""

from __future__ import annotations

import sys

import pytest

from infrastructure.machine_condition import (
    SUSPEND_TOLERANCE_S,
    MachineCondition,
    SuspendWatch,
    interfering_processes,
    machine_profile,
    sample_before_run,
    suspend_clocks,
)


def test_browsers_and_ides_break_the_condition_other_processes_do_not():
    names = ["System", "brave.exe", "Code.exe", "Code.exe", "python.exe", "ollama.exe"]
    assert interfering_processes(names) == ["brave", "code"]
    assert interfering_processes(["python.exe", "explorer.exe"]) == []


def test_macos_application_and_helper_names_break_the_condition():
    names = ["Google Chrome Helper (Renderer)", "Safari", "Code Helper (Plugin)", "Claude", "python3.12",
             "SafariBookmarksSyncAgent", "ollama"]
    assert interfering_processes(names) == ["claude", "code", "google chrome", "safari"]
    # background agents of a closed browser do not count
    assert interfering_processes(["SafariLaunchAgent", "chrome_crashpad_handler", "Finder"]) == []


def test_condition_is_controlled_only_with_nothing_interfering():
    base = dict(mode="stepped", cpu_load_pct=4.0, cpu_sample_s=2.0, ram_free_gb=9.0, ram_total_gb=13.7,
                on_ac_power=True)
    ok, bad = MachineCondition(**base), MachineCondition(**base, interfering=["brave"])
    assert ok.controlled and ok.to_dict()["controlled"] is True and "CONTROLLED" in ok.line()
    assert not bad.controlled and "UNCONTROLLED (brave running)" in bad.line()
    assert "mode stepped" in ok.line() and "CPU 4%" in ok.line()


def test_sample_records_real_values():
    c = sample_before_run("realtime", cpu_sample_s=0.2)
    assert 0.0 <= c.cpu_load_pct <= 100.0 and 0 < c.ram_free_gb <= c.ram_total_gb and c.mode == "realtime"


class FakeClocks:
    def __init__(self):
        self.perf = 100.0
        self.unbiased = 50.0

    def run(self, seconds, suspended=0.0):
        self.perf += seconds + suspended   # perf_counter counts through suspend
        self.unbiased += seconds           # unbiased interrupt time does not


def test_suspend_is_detected_from_the_two_clocks_diverging():
    c = FakeClocks()
    w = SuspendWatch(clock=lambda: c.perf, unbiased=lambda: c.unbiased).start()
    c.run(60.0)
    assert w.stop() == pytest.approx(0.0) and w.run_invalid is False
    w.start()
    c.run(60.0, suspended=243.0)
    assert w.stop() == pytest.approx(243.0) and w.run_invalid is True
    assert w.to_dict()["tolerance_s"] == SUSPEND_TOLERANCE_S


def test_suspend_not_measurable_is_none_not_zero():
    w = SuspendWatch(unbiased=lambda: None).start()
    assert w.stop() is None and w.run_invalid is None


def test_each_platform_has_a_suspend_clock_pair_or_says_not_measured():
    for plat in ("win32", "darwin", "linux"):
        through, stops = suspend_clocks(plat)
        assert callable(through) and callable(stops)
    through, stops = suspend_clocks("sunos5")
    assert stops() is None  # no pair: "not measured", never 0


def test_machine_profile_names_the_hardware_and_never_fakes_a_value():
    p = machine_profile()
    assert p["os"] and p["arch"] and p["ram_total_gb"] > 0 and p["label"]
    for k in ("chip", "model", "thermal", "torch"):  # text fields: a value or None, never "" or 0
        assert k in p and (p[k] is None or (isinstance(p[k], str) and p[k]))
    for k in ("cuda", "mps"):  # a real reading (True/False) or None when torch is absent
        assert k in p and (p[k] is None or isinstance(p[k], bool))


@pytest.mark.skipif(sys.platform not in ("win32", "darwin") and not sys.platform.startswith("linux"),
                    reason="no suspend clock pair on this platform")
def test_real_clocks_agree_without_a_suspend():
    w = SuspendWatch().start()
    sum(range(200_000))
    assert w.stop() is not None and w.suspended_s < SUSPEND_TOLERANCE_S
