"""Optional work pacing for sustained jobs. No power, clock or fan changes."""
import os
import subprocess
import time


def temperature():
    try:
        p = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=4, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return float(p.stdout.strip())
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def pause_if_hot(*, block=False):
    if os.getenv("RVC_THERMAL_GUARD") != "1":
        return
    temp = temperature()
    cool = os.getenv("RVC_COOL_RUN") == "1"
    if temp is None or temp < (79 if cool else (83 if block else 85)):
        return
    print(f"GPU {temp:.1f} °C，暂停计算至温度回落", flush=True)
    started = time.monotonic()
    while temp is not None and temp > (75 if cool else 79):
        if time.monotonic() - started >= 120:
            raise RuntimeError("显卡持续高温，已暂停本次任务，可从最近一次保存处恢复")
        time.sleep(1 if block else 3)
        temp = temperature()
