#!/usr/bin/env python3
"""Measure the energy of any command: GPU board and CPU package.

    measure_energy.py [--frames N] [--output-json FILE] -- COMMAND [ARG ...]

One measurement is: wait until the GPU is back at rest, an idle window, the command, and the tail (the GPU
stays above its resting power for some seconds after a process ends). The command runs in its own process.

Sources, and what each one leaves out:
  gpu_board    NVML total-energy counter: the whole graphics card. Not the CPU, main memory or power supply.
  cpu_package  RAPL package counter: the processor chip. Not main memory, mainboard or power supply. On AMD it is a
               model fed by on-chip data, not a current measurement.
  wall         No meter is supported yet: always "unavailable".
A source that cannot be read is "unavailable" with a reason and null energy, never zero. Only gpu_board and
cpu_package are ever added, because they cover different chips.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

RAPL_ROOT = Path("/sys/class/powercap")
SCHEMA = "nvcr.energy.run.v1"
COVERAGE = {
    "gpu_board": "whole graphics card; excludes CPU, main memory, mainboard, power supply",
    "cpu_package": "processor chip; excludes main memory, mainboard, power supply; modelled on AMD",
    "wall": "whole computer",
}


class Unavailable(Exception):
    """This machine cannot deliver the reading; the message says why."""


class Counter:
    """A wrapping energy counter turned into joules since the first read."""

    def __init__(self, unit_j: float, wrap: int | None = None):
        self.unit_j, self.wrap, self.last, self.total = unit_j, wrap, None, 0

    def add(self, raw: int) -> float:
        if self.last is not None:
            step = raw - self.last
            if step < 0:
                if self.wrap is None:
                    raise RuntimeError(f"energy counter went back from {self.last} to {raw}")
                step += self.wrap
            self.total += step
        self.last = raw
        return self.total * self.unit_j


class GpuBoard:
    name = "gpu_board"

    def __init__(self, index: int = 0):
        try:
            import pynvml
        except ImportError as error:
            raise Unavailable(f"pynvml is not installed: {error}") from error
        self.nv = pynvml
        try:
            pynvml.nvmlInit()
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
        except pynvml.NVMLError as error:
            raise Unavailable(f"NVML: {error}") from error
        self.counter = Counter(1e-3)

    def energy_j(self) -> float:
        return self.counter.add(self.nv.nvmlDeviceGetTotalEnergyConsumption(self.handle))

    def power_w(self) -> float:
        # GetPowerUsage is a one-second average on recent cards; the field is the present value.
        try:
            field = self.nv.nvmlDeviceGetFieldValues(self.handle, [self.nv.NVML_FI_DEV_POWER_INSTANT])[0]
            if field.nvmlReturn == 0 and field.value.uiVal > 0:
                return field.value.uiVal / 1e3
        except (self.nv.NVMLError, AttributeError):
            pass
        return self.nv.nvmlDeviceGetPowerUsage(self.handle) / 1e3

    def state(self) -> dict:
        nv, h = self.nv, self.handle

        def get(call, *args):
            try:
                return call(h, *args)
            except nv.NVMLError:
                return None
        limit = get(nv.nvmlDeviceGetEnforcedPowerLimit)
        return {"sm_clock_mhz": get(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_SM),
                "mem_clock_mhz": get(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_MEM),
                "temperature_c": get(nv.nvmlDeviceGetTemperature, nv.NVML_TEMPERATURE_GPU),
                "power_limit_w": None if limit is None else limit / 1e3,
                "performance_state": get(nv.nvmlDeviceGetPerformanceState),
                "clock_limit_reasons": get(nv.nvmlDeviceGetCurrentClocksThrottleReasons)}

    def compute_processes(self) -> list[int]:
        return [p.pid for p in self.nv.nvmlDeviceGetComputeRunningProcesses(self.handle)]


class CpuPackage:
    name = "cpu_package"

    def __init__(self, root: Path = RAPL_ROOT):
        # Only package domains: core, uncore and dram lie inside or beside them and would be counted twice.
        zones = [z for z in sorted(root.glob("intel-rapl:*"))
                 if (z / "name").is_file() and (z / "name").read_text().strip().startswith("package")]
        if not zones:
            raise Unavailable("no RAPL package domain in /sys/class/powercap")
        self.zones = []
        for zone in zones:
            path = zone / "energy_uj"
            try:
                path.read_text()
            except OSError as error:
                raise Unavailable(f"{path}: {error.strerror}; root must make it readable") from error
            self.zones.append((path, Counter(1e-6, int((zone / "max_energy_range_uj").read_text()))))

    def energy_j(self) -> float:
        return sum(counter.add(int(path.read_text())) for path, counter in self.zones)

    def state(self) -> dict:
        return cpu_state()


def cpu_state() -> dict:
    cpus = Path("/sys/devices/system/cpu")

    def read(path: Path):
        try:
            return path.read_text().strip()
        except OSError:
            return None
    clocks = [int(v) / 1e3 for p in cpus.glob("cpu[0-9]*/cpufreq/scaling_cur_freq") if (v := read(p))]
    temperatures = {}
    for monitor in Path("/sys/class/hwmon").glob("hwmon*"):
        if read(monitor / "name") in ("k10temp", "coretemp"):
            for sensor in monitor.glob("temp*_input"):
                if value := read(sensor):
                    label = read(Path(str(sensor).replace("_input", "_label"))) or sensor.name
                    temperatures[label] = int(value) / 1e3
    return {"governor": read(cpus / "cpu0/cpufreq/scaling_governor"), "boost": read(cpus / "cpufreq/boost"),
            "mean_clock_mhz": sum(clocks) / len(clocks) if clocks else None, "temperature_c": temperatures,
            "load_1min": os.getloadavg()[0] if hasattr(os, "getloadavg") else None}


def open_sources() -> tuple[dict, dict]:
    """The usable sources, and the reason for every other one."""
    sources, missing = {}, {"wall": "no wall meter is connected"}
    for kind in (GpuBoard, CpuPackage):
        try:
            sources[kind.name] = kind()
        except Unavailable as error:
            missing[kind.name] = str(error)
    return sources, missing


def trapezoid(samples: list[tuple[float, float]], start: float, end: float) -> float | None:
    """Joules under (time, watts) samples between start and end; the outer samples are held to the ends."""
    inside = [(t, w) for t, w in samples if start <= t <= end]
    if len(inside) < 2:
        return None
    points = [(start, inside[0][1]), *inside, (end, inside[-1][1])]
    return sum(0.5 * (a[1] + b[1]) * (b[0] - a[0]) for a, b in zip(points, points[1:]))


class Sampler(threading.Thread):
    """Power, clock and temperature of the GPU during the command. A cross-check for the counter, and a log."""

    def __init__(self, source, interval_s: float):
        super().__init__(daemon=True)
        self.source, self.interval_s, self.halt = source, interval_s, threading.Event()
        self.power, self.states, self.cpu_s = [], [], 0.0

    def run(self) -> None:
        while not self.halt.is_set():
            self.power.append((time.monotonic(), self.source.power_w()))
            self.states.append(self.source.state())
            self.cpu_s = time.thread_time()
            self.halt.wait(self.interval_s)

    def stop(self) -> None:
        self.halt.set()
        self.join()

    def summary(self) -> dict:
        def numbers(key):
            return [s[key] for s in self.states if isinstance(s.get(key), (int, float))]
        reasons = 0
        for state in self.states:
            reasons |= state.get("clock_limit_reasons") or 0
        out = {"samples": len(self.power), "interval_s": self.interval_s, "sampler_cpu_s": self.cpu_s,
               "clock_limit_reasons_seen": reasons}
        for key in ("sm_clock_mhz", "temperature_c"):
            values = numbers(key)
            out[key] = {"min": min(values), "mean": sum(values) / len(values), "max": max(values)} if values else None
        return out


def busy_cpu_s() -> float | None:
    """CPU seconds of the whole machine since start-up, without idle and I/O wait."""
    try:
        ticks = [int(t) for t in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
    except OSError:
        return None
    return (sum(ticks) - ticks[3] - ticks[4]) / os.sysconf("SC_CLK_TCK")


def read_all(sources: dict) -> tuple[float, dict]:
    return time.monotonic(), {name: source.energy_j() for name, source in sources.items()}


def settle(source, settled_w: float, limit_s: float) -> float:
    """Wait until a power-reporting source has stayed below settled_w for one second. Returns the seconds waited."""
    start = calm_since = time.monotonic()
    while (now := time.monotonic()) - start < limit_s:
        if source.power_w() > settled_w:
            calm_since = now
        elif now - calm_since >= 1.0:
            break
        time.sleep(0.1)
    return time.monotonic() - start


def run_command(command: list[str], timeout_s: float | None, cwd=None, env=None, log=None):
    """Run and reap one process. Returns (exit code, CPU seconds, peak resident MiB, timed out)."""
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log or subprocess.DEVNULL,
                               stderr=subprocess.STDOUT if log else subprocess.DEVNULL, cwd=cwd, env=env)
    expired = threading.Event()

    def kill():
        expired.set()
        process.kill()
    timer = threading.Timer(timeout_s, kill) if timeout_s else None
    if timer:
        timer.start()
    try:
        _, status, usage = os.wait4(process.pid, 0)
    except BaseException:
        process.kill()
        raise
    finally:
        if timer:
            timer.cancel()
    process.returncode = os.waitstatus_to_exitcode(status)
    return process.returncode, usage.ru_utime + usage.ru_stime, usage.ru_maxrss / 1024, expired.is_set()


def measure(command: list[str], sources: dict, missing: dict, *, idle_s=3.0, settled_w=13.0, settle_limit_s=20.0,
            interval_s=0.1, min_seconds=0.0, timeout_s=None, cwd=None, env=None, log=None) -> dict:
    """One measurement. Energies are gross; `net` subtracts this run's own idle window.

    The NVML counter moves about every 0.1 s, so a short command is started again, as a new process, until min_seconds
    have passed. All energies and times are for the whole window: divide them by `launches`.
    """
    meter = sources.get("gpu_board")
    settle_s = settle(meter, settled_w, settle_limit_s) if meter else None
    idle_start, idle_a = read_all(sources)
    time.sleep(idle_s)
    idle_end, idle_b = read_all(sources)
    before = {name: source.state() for name, source in sources.items()}

    sampler = Sampler(meter, interval_s) if meter else None
    if sampler:
        sampler.start()
    busy = busy_cpu_s()
    start, a = read_all(sources)
    launches, cpu_s, rss_mib = 0, 0.0, 0.0
    while True:
        code, launch_cpu_s, launch_rss, timed_out = run_command(command, timeout_s, cwd, env, log)
        launches, cpu_s, rss_mib = launches + 1, cpu_s + launch_cpu_s, max(rss_mib, launch_rss)
        if code != 0 or time.monotonic() - start >= min_seconds:
            break
    end, b = read_all(sources)
    busy = None if busy is None else busy_cpu_s() - busy
    after = {name: source.state() for name, source in sources.items()}

    tail_s = settle(meter, settled_w, settle_limit_s) if meter else 0.0
    tail_end, c = read_all(sources)
    if sampler:
        sampler.stop()

    seconds, readings = end - start, {}
    for name in COVERAGE:
        if name not in sources:
            readings[name] = {"status": "unavailable", "reason": missing.get(name, "not opened"), "gross_j": None,
                              "idle_w": None, "net_j": None, "tail_net_j": None, "covers": COVERAGE[name]}
            continue
        idle_w = (idle_b[name] - idle_a[name]) / (idle_end - idle_start)
        gross = b[name] - a[name]
        readings[name] = {"status": "ok", "reason": None, "gross_j": gross, "idle_w": idle_w, "net_j": gross - idle_w * seconds,
                          "tail_net_j": c[name] - b[name] - idle_w * (tail_end - end), "covers": COVERAGE[name]}
    if sampler:
        readings[meter.name]["sampled_gross_j"] = trapezoid(sampler.power, start, end)

    parts = [readings[n] for n in ("gpu_board", "cpu_package")]
    complete = all(p["status"] == "ok" for p in parts)
    background = None if busy is None else max(0.0, busy - cpu_s) / seconds
    return {"schema": SCHEMA, "command": command, "exit_code": code, "timed_out": timed_out, "launches": launches,
            "seconds": seconds,
            "cpu_seconds": cpu_s, "peak_rss_mib": rss_mib, "background_cores": background, "settle_s": settle_s,
            "idle_window_s": idle_end - idle_start, "tail_s": tail_s, "readings": readings,
            "total": {"status": "ok" if complete else "unavailable",
                      "covers": "gpu_board + cpu_package",
                      "gross_j": sum(p["gross_j"] for p in parts) if complete else None,
                      "net_j": sum(p["net_j"] for p in parts) if complete else None},
            "state_before": before, "state_after": after, "sampling": sampler.summary() if sampler else None,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - (tail_end - start)))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, help="also print joules per frame")
    parser.add_argument("--idle-seconds", type=float, default=3.0)
    parser.add_argument("--settled-watts", type=float, default=13.0, help="the GPU counts as resting below this power")
    parser.add_argument("--min-seconds", type=float, default=0.0, help="start the command again until this much time has passed")
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("missing command after --")
    if args.frames is not None and args.frames <= 0:
        parser.error("--frames must be positive")
    sources, missing = open_sources()
    result = measure(command, sources, missing, idle_s=args.idle_seconds, settled_w=args.settled_watts,
                     min_seconds=args.min_seconds, timeout_s=args.timeout, log=sys.stderr)
    if args.output_json:
        args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"time {result['seconds']:.3f} s, {result['launches']} launch(es), exit code {result['exit_code']}")
    for name, r in result["readings"].items():
        print(f"{name:14s} " + (f"gross {r['gross_j']:.2f} J, idle {r['idle_w']:.2f} W, net {r['net_j']:.2f} J"
                                if r["status"] == "ok" else f"unavailable: {r['reason']}"))
    total = result["total"]
    if total["status"] == "ok":
        print(f"{'total':14s} gross {total['gross_j']:.2f} J, net {total['net_j']:.2f} J ({total['covers']})")
        if args.frames:
            frames = args.frames * result["launches"]
            print(f"{'per frame':14s} gross {total['gross_j'] / frames:.4f} J, net {total['net_j'] / frames:.4f} J")
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
