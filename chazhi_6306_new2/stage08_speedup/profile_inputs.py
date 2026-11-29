"""只测 CPU 数据准备；不启动训练，不读取/改写训练权重。"""
from pathlib import Path
import argparse
import json
import statistics
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument('--samples', type=int, default=128)
    p.add_argument('--cache-mb', type=int, default=1024)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root / 'stage08_selection'))
    from bootstrap08 import setup
    setup(root)
    import numpy as np
    import torch
    from common import load_json, atomic_json
    from data import Catalog, DailyDataset
    from engine import loader
    from runtime_fast import FrameCache, CachedDailyDataset, fast_loader, verify_inputs
    opts = load_json(root / 'stage08_selection/config.json')
    source = root / opts['source_run']
    cfg = load_json(source / 'protocol.json')['config']
    torch.set_num_threads(opts['cpu_threads'])
    c = Catalog(root, cfg)
    scaler = load_json(source / 'audit/scaler.json')
    splits = c.target_days()
    bank = FrameCache(c, scaler, args.cache_mb)
    checked = verify_inputs(c, splits, scaler, bank)
    count = min(max(1, args.samples), len(splits['train']))
    indices = np.random.default_rng(42).choice(len(splits['train']), size=count, replace=False)
    days = [splits['train'][int(i)] for i in indices]
    ordinary = DailyDataset(c, days, scaler)
    cached = CachedDailyDataset(c, days, scaler, bank)
    def timed(factory):
        t = time.perf_counter()
        n = 0
        for batch in factory():
            n += len(batch['dates'])
        assert n == count
        return time.perf_counter() - t
    old = lambda: loader(ordinary, cfg['batch_size'])
    new = lambda: fast_loader(cached, cfg['batch_size'], pin=False, prefetch=True)
    # 先各运行一次。之后交替计时，单独报告首次填缓存耗时。
    ordinary_first = timed(old)
    cache_first = timed(new)
    original_times, cached_times = [], []
    for _ in range(3):
        original_times.append(timed(old))
        cached_times.append(timed(new))
    result = dict(samples=count, batch_size=cfg['batch_size'], device='cpu_data_loading_only',
                  original_seconds=original_times, cached_seconds=cached_times,
                  original_first_seconds=ordinary_first, cache_first_seconds=cache_first,
                  median_ratio=statistics.median(original_times) / statistics.median(cached_times),
                  input_equivalence=checked, cache=bank.stats(),
                  caution='仅数据加载微基准；不是 GPU 训练提速倍数。首次填缓存不同于缓存命中。')
    out = args.output or root / 'outputs/stage08_speedup_profile.json'
    atomic_json(out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print('结果：' + str(out))


if __name__ == '__main__':
    main()
