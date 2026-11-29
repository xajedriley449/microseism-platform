"""Windows断点：写独立版本，校验后发布；不覆盖旧.pt文件。"""
from pathlib import Path
import errno
import hashlib
import json
import os
import time
import uuid
import torch


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def replace_retry(source, destination):
    """短暂占用时等待，失败时保留旧目标和新临时文件。"""
    delays = (0.05, 0.1, 0.2, 0.4, 0.8, 1.2, 1.6)
    for attempt in range(len(delays) + 1):
        try:
            os.replace(source, destination)
            return
        except OSError as exc:
            transient = (getattr(exc, 'winerror', None) in (5, 32, 33)
                         or exc.errno in (errno.EACCES, errno.EBUSY, errno.EPERM))
            if not transient or attempt == len(delays):
                raise
            time.sleep(delays[attempt])


def atomic_json(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    temp = p.with_name(p.name + '.' + uuid.uuid4().hex + '.tmp')
    with open(temp, 'x', encoding='utf-8') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    replace_retry(temp, p)


def _markers(path):
    p = Path(path)
    return sorted((p.parent / 'checkpoints').glob(p.stem + '.v*.ready.json'))


def checkpoint_path(path):
    """返回最新已提交且SHA256一致的版本；旧目录仍读取原.pt。"""
    p = Path(path)
    markers = _markers(p)
    if not markers:
        return p
    marker = markers[-1]
    record = json.loads(marker.read_text(encoding='utf-8'))
    name = record['file']
    if Path(name).name != name or name != marker.name.removesuffix('.ready.json') + '.pt':
        raise ValueError(f'断点索引非法：{marker}')
    result = marker.parent / name
    if not result.is_file() or file_sha(result) != record['sha256']:
        raise ValueError(f'断点缺失或校验失败，未静默回退：{result}')
    return result


def checkpoint_exists(path):
    return bool(_markers(path)) or Path(path).is_file()


def save_checkpoint(path, value):
    p = Path(path)
    folder = p.parent / 'checkpoints'
    folder.mkdir(parents=True, exist_ok=True)
    markers = _markers(p)
    seq = int(markers[-1].name.split('.v', 1)[1].split('.', 1)[0]) + 1 if markers else 1
    stem = f'{p.stem}.v{seq:020d}.{uuid.uuid4().hex}'
    target = folder / (stem + '.pt')
    # 不重命名、不覆盖已有.pt；中断产生的未提交文件不会被读取。
    with open(target, 'xb') as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    atomic_json(folder / (stem + '.ready.json'),
                {'file': target.name, 'sha256': file_sha(target), 'format': 1})
    # 每种断点保留最近两版；旧版last.pt/best.pt/last.tmp全部保留。
    for old_marker in _markers(p)[:-2]:
        old_file = old_marker.with_name(old_marker.name.removesuffix('.ready.json') + '.pt')
        try:
            old_marker.unlink()
            old_file.unlink(missing_ok=True)
        except OSError:
            pass  # 杀毒/索引程序占用旧版仅影响清理，不影响已提交的新版本。
    return target


def load_checkpoint(path, device='cpu'):
    return torch.load(checkpoint_path(path), map_location=device, weights_only=True)


def _validate_legacy(state, kind, expected):
    if not isinstance(state, dict) or any(state.get(k) != v for k, v in expected.items()):
        raise ValueError('临时断点的实验、执行配置、变体或种子不匹配')
    if not isinstance(state.get('model'), dict) or not state['model']:
        raise ValueError('临时断点缺少模型权重')
    if kind == 'last':
        required = ('optimizer', 'scaler', 'next_epoch', 'next_offset', 'history',
                    'best', 'bad', 'train_loss_sum', 'train_count')
        if any(k not in state for k in required):
            raise ValueError('临时断点不包含完整的续训状态')
        epoch, offset = state['next_epoch'], state['next_offset']
        if not isinstance(epoch, int) or not isinstance(offset, int) or epoch < 1 or offset < 0:
            raise ValueError('临时断点轮次或偏移非法')
        if not isinstance(state['history'], list) or len(state['history']) != epoch - 1:
            raise ValueError('临时断点历史与下一轮次不一致')
        return epoch, offset
    if 'epoch' not in state or 'validation_score' not in state:
        raise ValueError('最佳临时断点缺少验证信息')
    score = float(state['validation_score'])
    if not __import__('math').isfinite(score):
        raise ValueError('最佳临时断点验证分数非法')
    return -score, int(state['epoch'])


def recover_legacy_checkpoint(path, expected):
    """只恢复当前任务中更晚/更优的完整.tmp；任何异常均不改动原文件。"""
    p = Path(path)
    temp = p.with_suffix('.tmp')
    if not temp.is_file():
        return False
    state = torch.load(temp, map_location='cpu', weights_only=True)
    rank = _validate_legacy(state, p.stem, expected)
    if checkpoint_exists(p):
        current = load_checkpoint(p)
        current_rank = _validate_legacy(current, p.stem, expected)
        if rank <= current_rank:
            return False
    recovered = save_checkpoint(p, state)
    atomic_json(p.parent / (p.stem + '_recovery.json'),
                {'source': temp.name, 'source_sha256': file_sha(temp),
                 'recovered': str(recovered.relative_to(p.parent)),
                 'rank': list(rank), **expected})
    print(f'已校验并恢复 {temp} -> {recovered.name}，原文件保留', flush=True)
    return True
