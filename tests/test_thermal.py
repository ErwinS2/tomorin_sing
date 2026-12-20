"""Thermal policy with simulated telemetry. Never heat or configure a GPU."""
import subprocess
import threading

import pytest

from training import gpu_slot, thermal


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    thermal.stop_monitor()
    monkeypatch.delenv("RVC_THERMAL_GUARD", raising=False)
    monkeypatch.delenv("RVC_COOL_RUN", raising=False)
    monkeypatch.setattr(gpu_slot, "LOCK_PATH", tmp_path / "gpu-test.lock")
    yield
    thermal.stop_monitor()


@pytest.mark.parametrize("row,want", [
    ("87.70, Not Active, 16374440", (False,16.37444,87.7)),
    ("90.10, Active, 82004410", (True,82.00441,90.1)),
    ("89, Active, [N/A]", (True,None,89.)),
    ("N/A, Not Active, N/A", (False,None,None)),
    ("91, [Not Supported], 123", (None,.000123,91.)),
    ("not a reading", (None,None,None)),
])
def test_status_decoding(monkeypatch,row,want):
    def query(fields):
        assert fields == ("temperature.gpu,clocks_event_reasons.hw_thermal_slowdown,"
                          "clocks_event_reasons_counters.hw_thermal_slowdown")
        return row
    monkeypatch.setattr(thermal,"_query",query)
    assert thermal._sample()==want


def test_old_driver_and_timeout(monkeypatch):
    rows=iter([None,"87.5, Not Active"])
    monkeypatch.setattr(thermal,"_query",lambda _:next(rows))
    assert thermal._sample()==(False,None,87.5)
    monkeypatch.undo()
    def timeout(*args,**kwargs):
        raise subprocess.TimeoutExpired("nvidia-smi",4)
    monkeypatch.setattr(thermal.subprocess,"run",timeout)
    assert thermal._sample()==(None,None,None)
    assert thermal.temperature() is None


def test_hardware_only_and_counter_stability(capsys):
    watch=thermal._Monitor()
    # Includes an inactive GPU with high lifetime total, isolated events,
    # intermittent readings, a counter reset and a long gap.
    rows=[(0,False,230.),(5,True,233.),(10,False,236.),(15,True,237.),
          (20,True,237.4),(25,True,237.5),(30,True,0.),(60,True,30.),
          (65,None,None),(70,True,32.),(75,True,37.)]
    for t,active,seconds in rows:
        watch.observe(t,active,seconds)
        assert watch.clear.is_set()
    watch.observe(80,True,42.)
    assert not watch.clear.is_set()
    # A missing observation must not pretend that throttling has ended.
    watch.observe(82,None,None)
    assert not watch.clear.is_set()
    watch.observe(84,False,43.)
    assert watch.clear.is_set()
    assert capsys.readouterr().out.count("无法读取")==1


def test_legacy_driver_needs_three_consecutive_samples():
    monitor=thermal._Monitor()
    for t in (0,5,9.9):
        monitor.observe(t,True,None)
        assert monitor.clear.is_set()
    monitor.observe(10,True,None)
    assert not monitor.clear.is_set()


def test_wait_only_after_hardware_alarm_and_bound_timeout(monkeypatch,capsys):
    monitor=thermal._Monitor()
    monitor.degrees=88.
    monkeypatch.setattr(thermal,"_monitor",monitor)
    waits=[]
    def wait(limit):
        waits.append(limit)
        monitor.observe(12,False,11.5)
        return True
    monkeypatch.setattr(monitor.clear,"wait",wait)
    for t in range(0,65,5):
        monitor.observe(t,False,811.)
        thermal.pause_if_hot(block=bool(t%2))
    assert not waits and capsys.readouterr().out==""
    for t in (70,75,80):
        monitor.observe(t,True,t+811.)
        thermal.pause_if_hot(block=True)
    assert waits==[120] and "继续计算" in capsys.readouterr().out
    monitor.clear.clear()
    monkeypatch.setattr(monitor.clear,"wait",lambda limit: False)
    with pytest.raises(thermal.ThermalAbort):
        thermal.pause_if_hot()


def test_default_is_background_and_slot_clears_state(monkeypatch):
    started, release, done=threading.Event(), threading.Event(), threading.Event()
    calls=[]
    def read():
        calls.append(threading.current_thread().name)
        started.set()
        release.wait(timeout=3)
        done.set()
        return False,2.,89.
    monkeypatch.setattr(thermal,"_sample",read)
    monkeypatch.setattr(thermal,"temperature",lambda:pytest.fail("no temperature gate"))
    with gpu_slot.gpu_slot("cuda"):
        thermal.pause_if_hot()
        assert started.wait(2)
        worker=thermal._monitor
        with gpu_slot.gpu_slot("cuda"):
            for _ in range(100):
                thermal.pause_if_hot(block=True)
        assert not worker.stop.is_set() and not done.is_set()
    assert worker.stop.is_set() and thermal._monitor is None
    release.set()
    assert done.wait(2)
    assert calls==["GPU-thermal"]


def test_disabled_does_not_poll(monkeypatch):
    monkeypatch.setenv("RVC_THERMAL_GUARD","0")
    thermal.pause_if_hot()
    assert thermal._monitor is None
