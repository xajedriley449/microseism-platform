"""放在7303项目根目录：构建无重复计数、统一时间边界的XY编码。
python step2_build_clean_xy.py
依赖 numpy、pandas。输出与原 input_txyz 分开保存。
"""
from pathlib import Path
from datetime import datetime
import argparse
import csv
import hashlib
import json
import sys

import numpy as np
import pandas as pd


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv_auto(path):
    for encoding in ('utf-8-sig', 'gb18030'):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f'无法识别CSV编码：{path}')


def load_events(coord_path, raw_path):
    coords = read_csv_auto(coord_path)
    coords.columns = coords.columns.str.strip().str.lower()
    raw = read_csv_auto(raw_path)
    raw.columns = raw.columns.str.strip()
    if len(coords) != len(raw):
        raise ValueError('坐标表与原始目录行数不同，不能直接按行对应。')
    if not {'x', 'y', 'e'}.issubset(coords) or not {'日期', '时间'}.issubset(raw):
        raise ValueError('坐标表需要x/y/e，原始目录需要日期/时间列。')
    dt = pd.to_datetime(raw['日期'].astype(str).str.strip() + ' ' + raw['时间'].astype(str).str.strip(), errors='coerce')
    if dt.isna().any():
        raise ValueError('原始目录存在无法解析的日期/时间，请先检查。')
    for key in ('x', 'y', 'e'):
        coords[key] = pd.to_numeric(coords[key], errors='coerce')
    if not np.isfinite(coords[['x', 'y', 'e']].to_numpy()).all() or (coords.e < 0).any():
        raise ValueError('坐标或能量存在缺失/无穷/负能量。')
    if '能量[J]' in raw:
        original_energy = pd.to_numeric(raw['能量[J]'], errors='coerce').to_numpy()
        if not np.allclose(coords.e.to_numpy(), original_energy, rtol=1e-5, atol=1e-5):
            raise ValueError('坐标表与原始目录的能量按行不一致，停止以避免错误配对。')
    if 't' in coords:
        expected = (dt - dt.iloc[0]).dt.total_seconds().to_numpy()
        if not np.allclose(pd.to_numeric(coords.t).to_numpy(), expected, atol=1.0):
            raise ValueError('坐标表t与原始日期时间按行不一致。')
    coords['datetime'] = dt
    coords['event_id'] = np.arange(len(coords))
    # 每行是一个事件，后续始终按唯一行索引筛选，不拼接重叠窗口。
    return coords.sort_values(['datetime', 'event_id']).reset_index(drop=True)


def split_targets(n, seq_len, train_fraction=0.8, val_fraction=0.1):
    split = int(n * train_fraction)
    available = split - seq_len
    if available < 3 or split >= n:
        raise ValueError('帧数不足，无法划分训练、验证、测试。')
    val_count = max(1, int(np.ceil(available * val_fraction)))
    train_end = split - val_count
    if train_end <= seq_len:
        raise ValueError('训练目标数量不足。')
    return list(range(seq_len, train_end)), list(range(train_end, split)), list(range(split, n))


def render_xy(x, y, weights, bounds, grid, sigma_x, sigma_y):
    xmin, xmax, ymin, ymax = bounds
    axis = np.arange(grid, dtype=np.float32)
    # 保持原程序的像素带宽约定；权重和核分别计算，避免逐事件创建二维大矩阵。
    xp = ((x - xmin) / (xmax - xmin) * (grid - 1)).astype(np.float32)
    yp = ((y - ymin) / (ymax - ymin) * (grid - 1)).astype(np.float32)
    sx = sigma_x / (xmax - xmin) * grid
    sy = sigma_y / (ymax - ymin) * grid
    gx = np.exp(-((axis[:, None] - xp[None, :]) ** 2) / (2 * sx ** 2))
    gy = np.exp(-((axis[:, None] - yp[None, :]) ** 2) / (2 * sy ** 2))
    return ((gy * weights.astype(np.float32)[None, :]) @ gx.T).astype(np.float32)


def build(args):
    root = Path(args.project_root).resolve()
    coord = root / args.coord_csv
    raw = root / args.raw_csv
    events = load_events(coord, raw)
    if args.grid < 7 or args.seq_len < 3 or min(args.sigma_x, args.sigma_y, args.sigma_hours, args.window_hours, args.step_hours) <= 0:
        raise ValueError('网格至少7，输入长度至少3，窗口、步长和带宽必须为正。')
    if not 0 < args.train_fraction < 1 or not 0 < args.val_fraction < 1:
        raise ValueError('训练段占比和验证占比必须在0到1之间。')
    first, last = events.datetime.min(), events.datetime.max()
    start = pd.Timestamp(args.start) if args.start else first.floor('D')
    observation_end = pd.Timestamp(args.observation_end) if args.observation_end else last
    if observation_end <= start:
        raise ValueError('观测结束边界必须晚于起点。')
    window = pd.Timedelta(hours=args.window_hours)
    step = pd.Timedelta(hours=args.step_hours)
    # 保守默认：只保留窗口终点不晚于最后记录的窗口，避免尾部不完整窗口。
    starts = []
    current = start
    while current + window <= observation_end:
        starts.append(current)
        current += step
    train, val, test = split_targets(len(starts), args.seq_len, args.train_fraction, args.val_fraction)
    training_cutoff = starts[train[-1]] + window
    fit_events = events[events.datetime < training_cutoff]
    if fit_events.empty:
        raise ValueError('训练阶段没有事件。')
    if args.bounds:
        bounds = list(args.bounds)
        bounds_source = 'user_supplied_fixed_physical_bounds'
    else:
        # 仅由训练事件确定范围，四边各扩一个物理带宽，之后冻结。
        bounds = [float(fit_events.x.min() - args.sigma_x), float(fit_events.x.max() + args.sigma_x),
                  float(fit_events.y.min() - args.sigma_y), float(fit_events.y.max() + args.sigma_y)]
        bounds_source = 'training_events_only_with_one_bandwidth_padding'
    if bounds[1] <= bounds[0] or bounds[3] <= bounds[2]:
        raise ValueError('空间范围必须满足xmin<xmax、ymin<ymax。')
    xmin, xmax, ymin, ymax = bounds
    outside = ((events.x < xmin) | (events.x > xmax) | (events.y < ymin) | (events.y > ymax))
    coverage = {}
    for name, mask in {'train': events.datetime < training_cutoff,
                       'later': (events.datetime >= training_cutoff) & (events.datetime < observation_end)}.items():
        coverage[name] = {'events': int(mask.sum()), 'outside_centres': int((mask & outside).sum())}
    out = root / args.output_dir / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    matrix_dir = out / 'matrix_npy' / 'xy'
    matrix_dir.mkdir(parents=True, exist_ok=False)
    phase_by_index = {i: key for key, indices in [('train', train), ('val', val), ('test', test)] for i in indices}
    times = events.datetime.to_numpy(dtype='datetime64[ns]').astype('int64') / 1e9
    x, y = events.x.to_numpy(), events.y.to_numpy()
    elog = np.log10(1 + events.e.to_numpy())
    history = pd.Timedelta(hours=3 * args.sigma_hours)
    frame_rows = []
    for i, t0 in enumerate(starts):
        t1 = t0 + window
        left = int(np.searchsorted(times, (t0 - history).value / 1e9, side='left'))
        right = int(np.searchsorted(times, t1.value / 1e9, side='left'))
        ids = np.arange(left, right)
        age_hours = (t1.value / 1e9 - times[ids]) / 3600
        weights = elog[ids] * np.exp(-(age_hours ** 2) / (2 * args.sigma_hours ** 2))
        canvas = render_xy(x[ids], y[ids], weights, bounds, args.grid, args.sigma_x, args.sigma_y)
        if not np.isfinite(canvas).all():
            raise ValueError(f'编码出现非有限值：第{i}帧。')
        # 文件名保留完整到秒的时间；计算始终直接使用t0/t1。
        filename = t0.strftime('%Y-%m-%d_%H-%M-%S') + '.npy'
        np.save(matrix_dir / filename, canvas)
        frame_rows.append({'frame_index': i, 'filename': filename,
                           'window_start': t0.isoformat(), 'window_end': t1.isoformat(),
                           'history_start': (t0 - history).isoformat(),
                           'target_split': phase_by_index.get(i, 'history_only'),
                           'events_in_window': int(((times >= t0.value / 1e9) & (times < t1.value / 1e9)).sum()),
                           'unique_events_rendered': len(ids), 'duplicate_event_ids': 0,
                           'outside_centres_rendered': int(outside.iloc[ids].sum()),
                           'raw_min': float(canvas.min()), 'raw_max': float(canvas.max())})
        if (i + 1) % 50 == 0 or i == len(starts) - 1:
            print(f'编码 {i + 1}/{len(starts)}')
    with open(out / 'frame_manifest.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(frame_rows[0])); w.writeheader(); w.writerows(frame_rows)
    config = {
        'data_version': 'clean_xy_v1', 'coord_csv': str(coord), 'raw_csv': str(raw),
        'coord_sha256': digest(coord), 'raw_sha256': digest(raw), 'builder_sha256': digest(__file__),
        'matrix_dir': str(matrix_dir), 'event_count': len(events), 'frame_count': len(starts),
        'seq_len': args.seq_len, 'window_hours': args.window_hours, 'step_hours': args.step_hours,
        'sigma_hours': args.sigma_hours, 'history_hours_before_window': 3 * args.sigma_hours,
        'sigma_x': args.sigma_x, 'sigma_y': args.sigma_y, 'grid': args.grid,
        'bounds': bounds, 'bounds_source': bounds_source, 'coverage': coverage,
        'training_fit_cutoff_exclusive': training_cutoff.isoformat(),
        'first_event': first.isoformat(), 'last_event': last.isoformat(),
        'observation_end': observation_end.isoformat(),
        'observation_end_source': 'explicit_user_boundary' if args.observation_end else 'last_event_conservative',
        'start': start.isoformat(), 'train_targets': train, 'val_targets': val, 'test_targets': test,
        'frame_files': [r['filename'] for r in frame_rows],
        'normalization_for_training': 'per-frame minmax; relative-shape target, not joule forecast',
        'task': 'rolling 24h field updated every12h; target overlaps input; not a disjoint future24h forecast',
    }
    (out / 'dataset_config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    pointer = root / 'output_clean_xy' / 'LATEST_DATASET.txt'
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(str(out.resolve()), encoding='utf-8')
    print(f'\n完成：{out}\n训练/验证/测试目标：{len(train)}/{len(val)}/{len(test)}')
    print(f'空间覆盖检查：{coverage}')
    print('下一条命令：python step3_train_clean_xy.py')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', default=str(Path(__file__).resolve().parent))
    p.add_argument('--coord-csv', default='data/7303_xyzet_rotated.csv')
    p.add_argument('--raw-csv', default='data/7303_all.csv')
    p.add_argument('--output-dir', default='output_clean_xy/datasets')
    p.add_argument('--seq-len', type=int, default=10)
    p.add_argument('--grid', type=int, default=256)
    p.add_argument('--window-hours', type=float, default=24)
    p.add_argument('--step-hours', type=float, default=12)
    p.add_argument('--sigma-hours', type=float, default=12)
    p.add_argument('--sigma-x', type=float, default=68.18)
    p.add_argument('--sigma-y', type=float, default=30.11)
    p.add_argument('--train-fraction', type=float, default=0.8)
    p.add_argument('--val-fraction', type=float, default=0.1, help='前80%%样本中尾部用于验证的比例')
    p.add_argument('--start', help='明确的观测起点；默认首事件当日零点')
    p.add_argument('--observation-end', help='已确认的监测结束边界；默认采用最后事件时间')
    p.add_argument('--bounds', type=float, nargs=4, metavar=('XMIN', 'XMAX', 'YMIN', 'YMAX'))
    args = p.parse_args()
    try:
        build(args)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        p.exit(1, f'\n构建失败：{exc}\n')


if __name__ == '__main__':
    main()
