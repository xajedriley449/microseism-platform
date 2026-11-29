import contextlib
import hashlib
import json
import os
from pathlib import Path
import socket
import numpy as np
import pandas as pd


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.pending')
    tmp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def table(folder, name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    p = folder / (name + '.csv'); tmp = p.with_suffix('.csv.pending')
    frame.to_csv(tmp, index=False, encoding='utf-8-sig'); tmp.replace(p)
    return frame


def save_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.pending')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(clean(value), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def setup(folder, spec):
    folder = Path(folder); p = folder / 'protocol.json'
    if p.exists():
        require(read_json(p) == clean(spec), 'Configuration, code, or inputs changed. Use a NEW --output directory: ' + str(folder))
    else:
        require(not folder.exists() or not any(folder.iterdir()), 'Refusing unrelated nonempty output: ' + str(folder))
        dump(p, spec)


def verified(path):
    p = Path(path) / 'completed.json'
    if not p.exists():
        return False
    record = read_json(p)
    require(record.get('status') == 'complete', 'Invalid completion record: ' + str(p))
    for name, expected in record['hashes'].items():
        require(sha(Path(path) / name) == expected, 'Completed artifact changed: ' + name)
    return True


def finish(folder, names, **extra):
    dump(Path(folder) / 'completed.json', dict(status='complete', hashes={n: sha(Path(folder) / n) for n in names}, **extra))


def safe_output(out, project):
    out = Path(out).resolve(); project = Path(project).resolve()
    require(out != project and out not in project.parents, 'Output cannot contain the project')
    protected = [project / 'data', Path(__file__).resolve().parent]
    protected += list(project.glob('input_*')) + list(project.glob('risk_*'))
    for p in protected:
        p = p.resolve()
        require(out != p and p not in out.parents and out not in p.parents, 'Output overlaps source: ' + str(p))
    return out


@contextlib.contextmanager
def lock(folder, clear=False):
    folder = Path(folder); folder.parent.mkdir(parents=True, exist_ok=True)
    p = folder.parent / ('.' + folder.name + '.count_energy.lock')
    if clear and p.exists():
        old = read_json(p)
        require(old['hostname'] == socket.gethostname(), 'Lock belongs to another host')
        pid = int(old['pid'])
        if os.name == 'nt':
            import ctypes
            k = ctypes.WinDLL('kernel32', use_last_error=True)
            k.OpenProcess.restype = ctypes.c_void_p
            k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            k.CloseHandle.argtypes = [ctypes.c_void_p]
            handle = k.OpenProcess(0x1000, False, pid)
            alive = bool(handle) or ctypes.get_last_error() != 87
            if handle:
                k.CloseHandle(handle)
        else:
            try:
                os.kill(pid, 0); alive = True
            except ProcessLookupError:
                alive = False
            except PermissionError:
                alive = True
        require(not alive, 'The recorded process is still running; refusing to clear lock')
        p.unlink()
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise ValueError('Run lock exists. After the old process has stopped, rerun with --clear-lock: ' + str(p))
    with os.fdopen(fd, 'w') as f:
        json.dump(dict(pid=os.getpid(), hostname=socket.gethostname()), f)
    try:
        yield
    finally:
        p.unlink(missing_ok=True)
