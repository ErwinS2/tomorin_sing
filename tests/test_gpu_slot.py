"""Isolated GPU admission tests. No CUDA devices, torch, or production lock."""
import errno
import inspect
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

from training import gpu_slot as slot


@pytest.fixture(autouse=True)
def private_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(slot, "LOCK_PATH", tmp_path / "cache" / "gpu0.lock")


def test_device_binding_and_reentry(monkeypatch, capsys):
    attempts = []
    original = slot._try_lock

    def probe(handle):
        attempts.append(handle.name)
        if len(attempts) > 1:
            pytest.fail("nested work must not re-lock the file")
        return original(handle)

    monkeypatch.setattr(slot, "_try_lock", probe)

    class Device:
        def __str__(self):
            return "cuda:0"

    @slot.gpu_task
    def nested(value, *, device="cuda"):
        return value, device

    @slot.gpu_task
    def work(value, device="cpu"):
        if str(device) == "cuda:0":
            assert len(attempts) == 1
            with slot.gpu_slot("cuda"):
                return nested(value)
        return nested(value, device=device)

    assert inspect.signature(work).parameters["device"].default == "cpu"
    assert work(1) == (1, "cpu")
    assert work(2, device="cpu") == (2, "cpu")
    assert not slot.LOCK_PATH.parent.exists()
    assert work(3, Device()) == (3, "cuda")
    assert len(attempts) == 1
    assert not capsys.readouterr().out
    with pytest.raises(TypeError, match="device"):
        slot.gpu_task(lambda x: x)


def test_threads_wait_once_and_cpu_can_pass(monkeypatch, capsys):
    notices = []
    waiting, entered, cpu = threading.Event(), threading.Event(), threading.Event()
    announce = slot._announce

    def notice():
        notices.append(1)
        announce()
        waiting.set()

    monkeypatch.setattr(slot, "_announce", notice)

    @slot.gpu_task
    def signal(event, *, device="cuda"):
        event.set()

    gpu_thread = threading.Thread(target=signal, args=(entered,), daemon=True)
    cpu_thread = threading.Thread(target=signal, args=(cpu,), kwargs={"device": "cpu"}, daemon=True)
    with slot.gpu_slot("cuda:0"):
        gpu_thread.start()
        assert waiting.wait(5)
        cpu_thread.start()
        assert cpu.wait(5) and not entered.is_set()
    gpu_thread.join(5)
    cpu_thread.join(5)
    assert entered.is_set() and notices == [1]
    assert capsys.readouterr().out.count("已排队") == 1


def test_file_error_does_not_leak_gate(monkeypatch):
    def fail(_):
        raise OSError(errno.EIO, "bad IO")

    with monkeypatch.context() as patch:
        patch.setattr(slot, "_try_lock", fail)
        with pytest.raises(OSError, match="bad IO"), slot.gpu_slot("cuda"):
            pytest.fail("lock failed")
    with slot.gpu_slot("cuda"):
        assert slot.LOCK_PATH.exists()


_CHILD = """
import sys
from pathlib import Path
from training import gpu_slot as slot
slot.LOCK_PATH = Path(sys.argv[1])
probe = slot._try_lock
misses = []
def observe(handle):
    success = probe(handle)
    if not success:
        misses.append(1)
        if len(misses) == 2:
            slot.LOCK_PATH.with_suffix('.waiting').touch()
    return success
slot._try_lock = observe
with slot.gpu_slot('cuda:0'):
    print('entered', flush=True)
    assert 'torch' not in sys.modules
"""


def test_process_waits_and_exception_releases_lock():
    marker = slot.LOCK_PATH.with_suffix(".waiting")
    child = None
    try:
        with pytest.raises(RuntimeError, match="simulated"), slot.gpu_slot("cuda"):
            child = subprocess.Popen(
                [sys.executable, "-B", "-X", "utf8", "-c", _CHILD, str(slot.LOCK_PATH)],
                cwd=Path(__file__).resolve().parents[1], stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf8",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            deadline = time.monotonic() + 10
            while not marker.exists():
                if child.poll() is not None:
                    pytest.fail("child exited early: " + child.communicate()[0])
                assert time.monotonic() < deadline
                time.sleep(.02)
            assert child.poll() is None
            raise RuntimeError("simulated failure")
        output, _ = child.communicate(timeout=10)
        assert child.returncode == 0, output
        lines = output.splitlines()
        assert len(lines) == 2 and "已排队" in lines[0] and lines[1] == "entered"
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.communicate(timeout=5)
