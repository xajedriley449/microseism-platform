"""Atomic artifacts, immutable completion records, and strict output ownership."""
from pathlib import Path
import hashlib
import json
import random
import numpy as np
import pandas as pd
import torch
from ._vendor.data import require, sha, read_json, verify

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


def dump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.pending')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def clean(obj):
    if isinstance(obj, dict): return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [clean(v) for v in obj]
    if isinstance(obj, np.generic): return clean(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj): return None
    return obj


def table(folder, name, rows):
    """Full CSV plus small files for tools with per-file reading limits."""
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name + '.csv')
    tmp = path.with_name(path.name + '.pending')
    frame.to_csv(tmp, index=False, encoding='utf-8-sig'); tmp.replace(path)
    parts = folder / 'readable_parts'; parts.mkdir(exist_ok=True)
    for p in parts.glob(name + '_*.csv'): p.unlink()
    if frame.empty: return
    header = frame.iloc[:0].to_csv(index=False); chunk = []; size = len(header.encode()) + 3; index = 0
    def flush():
        (parts / f'{name}_{index:03d}.csv').write_text(header + ''.join(chunk), encoding='utf-8-sig')
    for i in range(len(frame)):
        line = frame.iloc[[i]].to_csv(index=False, header=False)
        n = len(line.encode()); require(n + len(header.encode()) + 3 <= 90000, 'CSV row too large')
        if chunk and size + n > 90000:
            flush(); index += 1; chunk = []; size = len(header.encode()) + 3
        chunk.append(line); size += n
    if chunk: flush()


def setup(folder, spec):
    folder = Path(folder); p = folder / 'protocol.json'
    if p.exists(): require(read_json(p) == spec, 'Configuration/input/code changed; use a NEW output: ' + str(folder))
    else:
        require(not folder.exists() or not any(folder.iterdir()), 'Refusing unrelated nonempty output: ' + str(folder))
        dump(p, spec)


def completed(folder):
    p = Path(folder) / 'completed.json'
    if not p.exists(): return False
    end = read_json(p)
    require(end.get('status') == 'complete', 'Unexpected completion: ' + str(p))
    verify(folder, end['hashes']); return True


def finish(folder, **extra):
    folder = Path(folder)
    files = sorted(p for p in folder.rglob('*') if p.is_file() and p != folder/'completed.json'
                   and not p.name.endswith('.pending'))
    dump(folder/'completed.json', dict(status='complete', **extra,
         hashes={p.relative_to(folder).as_posix(): sha(p) for p in files}))


def seed_all(seed, threads):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(threads)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def state_digest(model, backbone_only=False):
    h = hashlib.sha256()
    for key, val in model.state_dict().items():
        if backbone_only and not key.startswith(('encoders.', 'fusion.')): continue
        h.update(key.encode()); h.update(val.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def environment(device):
    d = torch.device(device)
    return dict(torch_version=str(torch.__version__), device=str(d),
                cuda_version=torch.version.cuda,
                gpu=torch.cuda.get_device_name(d) if d.type == 'cuda' and torch.cuda.is_available() else None,
                cudnn_version=torch.backends.cudnn.version())


def separate_output(out, baseline, source, project):
    out = Path(out).resolve()
    for p in (baseline, source, HERE, Path(project)/'input_6306_levels',
              Path(project)/'input_6306_daily_xy', Path(project)/'data'):
        p = Path(p).resolve()
        require(out != p and p not in out.parents and out not in p.parents,
                'Output overlaps a protected input/code directory: ' + str(p))
    return out
