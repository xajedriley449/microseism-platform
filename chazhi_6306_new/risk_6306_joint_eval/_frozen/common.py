"""Output ownership, run locking, and packaged-source identity."""
import contextlib
import json
import os
import socket
from pathlib import Path
from ._snapshot._legacy.common import *

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


def code_identity():
    return {p.relative_to(HERE).as_posix(): sha(p) for p in HERE.rglob('*')
            if p.is_file() and p.suffix in ('.py', '.ps1', '.json')
            and p.name not in ('package_manifest.json', 'validation_synthetic.json')}


def safe_output(out, project, protected):
    out, project = Path(out).resolve(), Path(project).resolve()
    paths = [HERE, project / 'data', *project.glob('input_*'), *project.glob('risk_6306*')]
    paths += [Path(p).resolve() for p in protected]
    for p in paths:
        require(out != p and p not in out.parents and out not in p.parents, 'Output overlaps protected source: ' + str(p))
    return out


@contextlib.contextmanager
def exclusive(out, clear=False):
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    lock = out.parent / ('.' + out.name + '.direct4d.lock')
    if lock.exists() and clear:
        old = read_json(lock)
        require(old['hostname'] == socket.gethostname(), 'Cannot clear another host lock')
        pid = int(old['pid']); alive = True
        if os.name == 'nt':
            import ctypes
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.OpenProcess.restype = ctypes.c_void_p
            kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            handle = kernel.OpenProcess(0x1000, False, pid)
            if handle: kernel.CloseHandle(handle)
            else: alive = ctypes.get_last_error() != 87
        else:
            try: os.kill(pid, 0)
            except ProcessLookupError: alive = False
            except PermissionError: alive = True
        require(not alive, 'Previous process is alive; do not run concurrently')
        lock.unlink()
    try: fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise ValueError('Another process or stale lock exists: ' + str(lock) + '. After checking, use --clear-lock / -ClearLock.')
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(dict(pid=os.getpid(), hostname=socket.gethostname(), output=str(out)), f)
    try: yield
    finally: lock.unlink(missing_ok=True)
