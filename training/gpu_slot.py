"""One CUDA job at a time in this workspace, across processes and threads.

The launcher owns the slot while it waits for a dedicated CUDA subprocess.
Such a worker must not try to acquire its parent's slot.
"""
from contextlib import contextmanager
import errno
from functools import wraps
import inspect
import os
from pathlib import Path
import threading
import time

from training import thermal


LOCK_PATH = Path(__file__).resolve().parents[1] / ".cache" / "gpu0.lock"
_gate = threading.RLock()
_owner = None


def _after_fork():
    # Do not inherit the parent's recursion state or keep its file lock alive.
    global _gate, _owner
    _gate = threading.RLock()
    if _owner is not None:
        _owner.close()
        _owner = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _try_lock(handle):
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
            raise
        return False
    return True


def _announce():
    print("另一项任务正在使用显卡，本任务已排队，空闲后自动继续。", flush=True)


@contextmanager
def gpu_slot(device):
    """Serialize GPU jobs without importing torch. CPU jobs never open a lock."""
    if str(device).partition(":")[0] != "cuda":
        yield
        return

    global _owner
    gate = _gate
    waiting = not gate.acquire(blocking=False)
    if waiting:
        _announce()
        gate.acquire()
    try:
        # Only the current thread can re-enter the gate while a file is held.
        if _owner is not None:
            yield
            return
        LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        # Keep the inode. Closing the descriptor releases the OS lock even
        # on cancellation or process exit. Never unlink a live waiter's file.
        with LOCK_PATH.open("a+b", buffering=0) as handle:
            while not _try_lock(handle):
                if not waiting:
                    _announce()
                    waiting = True
                time.sleep(.25)
            _owner = handle
            try:
                yield
            finally:
                _owner = None
                thermal.stop_monitor()
    finally:
        gate.release()


def gpu_task(func):
    """Decorate a synchronous job with a named device parameter."""
    signature = inspect.signature(func)
    if "device" not in signature.parameters:
        raise TypeError("gpu_task 需要具名参数 device")

    @wraps(func)
    def guarded(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        with gpu_slot(bound.arguments["device"]):
            return func(*args, **kwargs)

    return guarded
