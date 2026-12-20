"""Cooperative CUDA pacing. Only reads telemetry, never changes driver settings."""
import math
import os
import subprocess
import threading
import time


COOL_LIMITS = (79, 75)
POLL_SECONDS = 5
SUSTAINED_SECONDS = 10
MAX_WAIT = 120
_HW = "clocks_event_reasons.hw_thermal_slowdown"
_COUNTER = "clocks_event_reasons_counters.hw_thermal_slowdown"


class ThermalAbort(Exception):
    """Must propagate past DSP fallback handlers instead of retrying on the GPU."""


def _query(fields):
    try:
        p = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=" + fields,
                            "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=4, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if p.returncode == 0:
            return p.stdout.strip()
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        pass
    return None


def _celsius(raw):
    try:
        value = float(raw)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def temperature():
    return _celsius(_query("temperature.gpu"))


def _sample():
    # Read the hardware reason specifically. Neither a software thermal cap nor
    # a power limit nor a high temperature alone is a reason to stop rendering.
    row = _query("temperature.gpu," + _HW + "," + _COUNTER)
    if not row:
        row = _query("temperature.gpu,clocks_throttle_reasons.hw_thermal_slowdown")
    degrees, _, rest = (row or "").partition(",")
    flag, _, value = rest.partition(",")
    active = {"active": True, "not active": False}.get(flag.lower().strip())
    try:
        seconds = int(value.strip()) / 1_000_000  # cumulative microseconds, not a flag
    except (ValueError, OverflowError):
        seconds = None
    return active, seconds, _celsius(degrees)


class _Monitor:
    """Sample outside the inference thread. Wait only at cooperative checkpoints."""

    def __init__(self):
        self.stop = threading.Event()
        self.clear = threading.Event()
        self.clear.set()
        self.first = self.last = self.counter = None
        self.degrees = None
        self.warned = False

    def observe(self, now, active, counter):
        if active is not True:
            self.first = self.last = self.counter = None
            if active is False:
                self.clear.set()
            elif not self.warned:
                print("GPU 无法读取硬件热降频状态，未能确认持续热降频。", flush=True)
                self.warned = True
            return

        # Old counters, isolated spikes, gaps and driver resets are not evidence
        # of continuous throttling. On older drivers use consecutive flags only.
        elapsed = now - self.last if self.last is not None else 0
        contiguous = 0 < elapsed <= 3 * POLL_SECONDS
        if contiguous and self.counter is not None and counter is not None:
            contiguous = counter - self.counter >= elapsed * .90
        if not contiguous:
            self.first = now
        self.last, self.counter = now, counter
        if now - self.first >= SUSTAINED_SECONDS:
            self.clear.clear()

    def poll(self):
        while not self.stop.is_set():
            active, counter, self.degrees = _sample()
            if self.stop.is_set():
                return
            self.observe(time.monotonic(), active, counter)
            self.stop.wait(POLL_SECONDS if self.clear.is_set() else 2)

    def checkpoint(self):
        if self.clear.is_set():
            return
        degrees = self.degrees
        label = f" {degrees:.1f} °C" if degrees is not None else ""
        print(f"GPU{label} 持续硬件热降频，暂停计算，等待硬件解除限频", flush=True)
        if not self.clear.wait(MAX_WAIT):
            raise ThermalAbort("显卡硬件热降频持续或状态无法确认，已停止本次任务")
        print("GPU 硬件热降频已解除，继续计算", flush=True)


_monitor = None
_lock = threading.Lock()


def stop_monitor():
    """Drop all history at the end of an outer CUDA job."""
    global _monitor
    with _lock:
        if _monitor is not None:
            _monitor.stop.set()
            _monitor = None


def pause_if_hot(*, block=False):
    global _monitor
    if os.getenv("RVC_THERMAL_GUARD", "1") != "1":
        return
    if os.getenv("RVC_COOL_RUN") != "1":
        with _lock:
            if _monitor is None:
                _monitor = _Monitor()
                threading.Thread(target=_monitor.poll, daemon=True, name="GPU-thermal").start()
            monitor = _monitor
        monitor.checkpoint()
        return

    # Explicit cool mode retains its original pacing and temperature hysteresis.
    temp = temperature()
    pause_at, resume_at = COOL_LIMITS
    if temp is None or temp < pause_at:
        return
    print(f"GPU {temp:.1f} °C，低温模式暂停计算，降至 {resume_at} °C 或以下继续", flush=True)
    started = time.monotonic()
    while temp is not None and temp > resume_at:
        if time.monotonic() - started >= MAX_WAIT:
            raise ThermalAbort("显卡持续高温，已停止本次任务")
        time.sleep(1 if block else 3)
        temp = temperature()
