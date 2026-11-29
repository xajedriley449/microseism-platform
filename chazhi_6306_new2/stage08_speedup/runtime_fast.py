"""Stage08 的可选数据管线；不修改模型、优化器、损失或原阶段文件。"""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from data import DailyDataset, AuxiliaryProvider, collate


class FrameCache:
    """进程内按日期缓存，容量单位为 CPU 内存，不写入原始数据。"""
    def __init__(self, cat, scaler, max_mb=1024):
        if cat.cfg['auxiliary'] != 'none':
            raise ValueError('此加速入口只适用 Stage08 的 auxiliary=none。')
        if max_mb <= 0:
            raise ValueError('cache-mb 必须大于 0。')
        self.cat, self.scaler = cat, scaler
        self.limit = int(max_mb * 1024**2)
        self.items = OrderedDict()
        self.bytes = self.hits = self.misses = 0
        self.peak_bytes = 0
        self.lo = np.asarray(cat.domain['min_xyz_m'])
        self.hi = np.asarray(cat.domain['max_xyz_m'])
        self.cell = np.asarray(cat.domain['cell_xyz_m'])
        self.grid_scale = np.asarray(scaler['grid_log_scale'], np.float32)[:, None, None, None]
        self.zero_mining = np.zeros((3, *cat.shape), np.float32)
        self.aux = AuxiliaryProvider(cat)

    def get(self, day):
        day = pd.Timestamp(day)
        if day in self.items:
            self.hits += 1
            self.items.move_to_end(day)
            return self.items[day][0]
        self.misses += 1
        c = self.cat
        raw = c.raw_grid(day)
        grid = np.log1p(raw) / self.grid_scale
        glob = (np.log1p(raw.sum((1, 2, 3), dtype=np.float64)) /
                self.scaler['global_log_scale']).astype(np.float32)
        status = c.monitoring(day)
        flags = np.asarray([float(c.catalog_counts.get(day, 0) > 0),
                            float(status == 'valid'), float(status != 'unknown')], np.float32)
        g = c.group(day) if status != 'invalid' else c.empty
        xyz = g[['local_x_m', 'local_y_m', 'z_m']].to_numpy()
        coord = (xyz - self.lo) / (self.hi - self.lo) * 2 - 1
        ijk = g[['ix_new', 'iy_new', 'iz_new']].to_numpy(dtype=np.int64)
        coarse = ijk // 2
        offset = (xyz - self.lo - coarse * self.cell * 2) / (self.cell * 2) * 2 - 1
        energy = np.log1p(g.energy_j.to_numpy())[:, None] / self.scaler['event_log_energy_scale']
        band = np.eye(4)[g.band.to_numpy(int)]
        tokens = np.concatenate([coord, offset, energy, band], axis=1).astype(np.float32)
        index = (coarse[:, 0] + c.coarse[2] * (coarse[:, 1] + c.coarse[1] * coarse[:, 2])).astype(np.int64)
        item = (grid, glob, flags, tokens, index)
        size = sum(a.nbytes for a in item)
        for a in item:
            a.setflags(write=False)
        while self.items and self.bytes + size > self.limit:
            _, (_, nbytes) = self.items.popitem(last=False)
            self.bytes -= nbytes
        if size <= self.limit:
            self.items[day] = (item, size)
            self.bytes += size
            self.peak_bytes = max(self.peak_bytes, self.bytes)
        return item

    def stats(self):
        return dict(hits=self.hits, misses=self.misses, cached_days=len(self.items),
                    cache_mb=self.bytes / 1024**2, peak_cache_mb=self.peak_bytes / 1024**2,
                    limit_mb=self.limit / 1024**2)


class CachedDailyDataset(DailyDataset):
    def __init__(self, cat, days, scaler, bank):
        super().__init__(cat, days, scaler, bank.aux)
        self.bank = bank

    def __getitem__(self, i):
        c, d = self.cat, self.days[i]
        frames = [d - pd.Timedelta(days=k) for k in range(c.cfg['history_days'], 0, -1)]
        rows = [self.bank.get(day) for day in frames]
        return dict(grid=np.stack([a[0] for a in rows]),
                    **{'global': np.stack([a[1] for a in rows])},
                    flags=np.stack([a[2] for a in rows]),
                    sets=[a[3] for a in rows], indices=[a[4] for a in rows],
                    mining=np.broadcast_to(self.bank.zero_mining, (len(frames), *self.bank.zero_mining.shape)),
                    geology=self.aux.geo, target=c.target(d), date=str(d.date()),
                    target_record_present=bool(c.catalog_counts.get(d, 0) > 0),
                    target_monitoring=c.monitoring(d))


def lean_collate(items):
    """auxiliary=none 时不复制/传输模型未读取的矿业、地质零张量。"""
    B, T = len(items), len(items[0]['sets'])
    N = max(1, max(len(s) for x in items for s in x['sets']))
    tokens = np.zeros((B, T, N, 11), np.float32)
    mask = np.zeros((B, T, N), bool)
    idx = np.zeros((B, T, N), np.int64)
    for b, x in enumerate(items):
        for t, s in enumerate(x['sets']):
            n = len(s)
            tokens[b, t, :n] = s
            mask[b, t, :n] = True
            idx[b, t, :n] = x['indices'][t]
    result = {k: torch.from_numpy(np.stack([x[k] for x in items]))
              for k in ['grid', 'global', 'flags', 'target']}
    result.update(tokens=torch.from_numpy(tokens), event_mask=torch.from_numpy(mask),
                  event_index=torch.from_numpy(idx), dates=[x['date'] for x in items],
                  target_record_present=[x['target_record_present'] for x in items],
                  target_monitoring=[x['target_monitoring'] for x in items])
    return result


_END = object()


def _next_batch(iterator, pin):
    batch = next(iterator, _END)
    if batch is not _END and pin:
        batch = {k: v.pin_memory() if torch.is_tensor(v) else v for k, v in batch.items()}
    return batch


class PrefetchLoader:
    """单个后台线程准备下一批；顺序不变，不在后台使用随机数或 CUDA 运算。"""
    def __init__(self, base, pin=False, prefetch=True):
        self.base, self.pin, self.prefetch = base, pin, prefetch

    def __len__(self):
        return len(self.base)

    def __iter__(self):
        # DataLoader 的 base_seed 在主线程生成，与原始入口消耗相同的 CPU RNG。
        iterator = iter(self.base)
        if not self.prefetch:
            while True:
                batch = _next_batch(iterator, self.pin)
                if batch is _END:
                    return
                yield batch
        else:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix='stage08_input') as pool:
                future = pool.submit(_next_batch, iterator, self.pin)
                while True:
                    batch = future.result()
                    if batch is _END:
                        return
                    future = pool.submit(_next_batch, iterator, self.pin)
                    yield batch


def fast_loader(dataset, batch_size, indices=None, pin=False, prefetch=True):
    selected = dataset if indices is None else Subset(dataset, indices)
    base = DataLoader(selected, batch_size=batch_size, shuffle=False, num_workers=0,
                      collate_fn=lean_collate)
    return PrefetchLoader(base, pin=pin, prefetch=prefetch)


def fast_move(batch, device):
    return {k: v.to(device, non_blocking=v.is_pinned()) if torch.is_tensor(v) else v
            for k, v in batch.items()}


def assert_sample_equal(a, b):
    if a.keys() != b.keys():
        raise AssertionError('样本字段不同')
    for k in a:
        if isinstance(a[k], np.ndarray):
            if a[k].dtype != b[k].dtype or not np.array_equal(a[k], b[k]):
                raise AssertionError('样本不一致：' + k)
        elif k in ['sets', 'indices']:
            if len(a[k]) != len(b[k]) or any(x.dtype != y.dtype or not np.array_equal(x, y)
                                            for x, y in zip(a[k], b[k])):
                raise AssertionError('事件集合不一致：' + k)
        elif a[k] != b[k]:
            raise AssertionError('元信息不一致：' + k)


def verify_inputs(cat, splits, scaler, bank):
    selected = []
    for name in ['train', 'validation']:
        ds = splits[name]
        picks = {0, len(ds) // 2, len(ds) - 1}
        high = [i for i, d in enumerate(ds) if (cat.group(d).band == 3).any()]
        picks.update(high[:2])
        selected.extend(ds[i] for i in sorted(picks))
    original = DailyDataset(cat, selected, scaler)
    cached = CachedDailyDataset(cat, selected, scaler, bank)
    for i in range(len(selected)):
        assert_sample_equal(original[i], cached[i])
    return dict(exact_equal=True, checked_dates=[str(d.date()) for d in selected],
                includes_test=False, checks='全部样本字段、事件顺序、dtype、数值逐元素相等')


@contextmanager
def accelerated(ctx, cache_mb=1024, prefetch=True):
    import core08
    import workflow08
    from common import atomic_json, sha, load_json
    from pathlib import Path
    from datetime import datetime, timezone
    bank = FrameCache(ctx.cat, ctx.scaler, cache_mb)
    checked = verify_inputs(ctx.cat, ctx.splits, ctx.scaler, bank)
    pin = ctx.device.type == 'cuda'
    def dataset(cat, days, scaler, aux=None):
        if cat is not ctx.cat or scaler is not ctx.scaler or aux is not None:
            raise ValueError('缓存必须绑定当前 Context 及其原始训练归一化参数。')
        return CachedDailyDataset(cat, days, scaler, bank)
    def loader(ds, batch_size, indices=None):
        return fast_loader(ds, batch_size, indices, pin=pin, prefetch=prefetch)
    replacements = dict(DailyDataset=dataset, loader=loader, move=fast_move)
    before = []
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    record_path = ctx.out / 'runtime_speedup' / (stamp + '.json')
    prior = {}
    for p in sorted((ctx.out / 'models').glob('*/completed.json')):
        prior[p.parent.name] = load_json(p).get('epochs_completed')
    record = dict(base_identity=ctx.identity, start_utc=stamp, cache_limit_mb=cache_mb,
                  prefetch=prefetch, pinned_cpu_batches=pin,
                  code_sha256={p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
                  completed_jobs_on_entry=prior, input_equivalence=checked,
                  changes=['CPU 逐日缓存', '单线程提前准备下一批', 'CUDA 时 pinned memory 与 non_blocking 传输',
                           '不复制 auxiliary=none 时未使用的 geology/mining 零数组'],
                  unchanged=['batch_size', '样本顺序', '模型', 'AdamW', '学习率', 'FP32', '验证 FP64', '早停', '标签', '随机种子'],
                  timing_note='中途启用时，原 training_seconds 可能混合旧/新管线；不可据此公平比较 A/B/C 速度。')
    atomic_json(record_path, record)
    print('数据等值检查通过；启用 CPU 缓存及下一批预取，沿用原断点。', flush=True)
    started = time.perf_counter()
    try:
        for module in [core08, workflow08]:
            for key, value in replacements.items():
                before.append((module, key, getattr(module, key)))
                setattr(module, key, value)
        yield bank
        record['success'] = True
    finally:
        for module, key, value in reversed(before):
            setattr(module, key, value)
        record.update(elapsed_seconds=time.perf_counter() - started, cache=bank.stats())
        atomic_json(record_path, record)
