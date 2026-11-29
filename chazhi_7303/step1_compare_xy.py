"""7303 第一步：使用原 NPY 和已有权重，公平比较 XY 下一帧预测。

放在 chazhi_7303 项目根目录。不会训练，也不会覆盖已有结果。
python step1_compare_xy.py --models baseline
python step1_compare_xy.py --models e
python step1_compare_xy.py --models both
"""
from pathlib import Path
from datetime import datetime
from functools import lru_cache
import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import sys

import numpy as np
import skimage
from skimage.metrics import structural_similarity


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def normalize_frame(path):
    a = np.load(path, allow_pickle=False).astype(np.float32)
    if a.ndim != 2 or min(a.shape) < 7:
        raise ValueError(f'需要至少 7x7 的二维数组：{path}，实际 {a.shape}')
    if not np.isfinite(a).all():
        raise ValueError(f'数组存在 NaN/Inf：{path}')
    lo, hi = a.min(), a.max()
    # 与原版 Dataset 完全相同：每帧独立归一化，常量帧变为零。
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


def metrics(target, prediction):
    p = np.asarray(prediction, dtype=np.float32)
    if p.shape != target.shape or not np.isfinite(p).all():
        raise ValueError(f'预测形状/数值异常：{p.shape}，目标 {target.shape}')
    mse = float(np.mean((target - p) ** 2))
    return {
        'ssim': float(structural_similarity(target, p, data_range=1.0)),
        'mse': mse,
        'mae': float(np.mean(np.abs(target - p))),
        # 保持原项目的 PSNR 极小误差处理，不额外归一化预测图。
        'psnr': float(10 * np.log10(1.0 / mse)) if mse > 1e-10 else 100.0,
    }


def load_model(root, kind, checkpoint, config, device):
    import torch
    name = 'pred_txyz.py' if kind == 'e' else 'pred_txyz_cov3.py'
    source = root / 'run_convlstm-early' / name
    if not source.is_file():
        raise FileNotFoundError(f'缺少原模型代码：{source}')
    # 动态导入原文件；其 __main__ 不执行，因此不会启动训练。
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location(f'original_7303_{kind}', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = (module.SimpleConvLSTMPredictor if kind == 'e'
           else module.EarlyFusionConvLSTMPredictor)
    model = cls(input_channels=1 if kind == 'e' else 3,
                hidden_dim=config.get('hidden_dim', 32),
                num_layers=config.get('num_layers', 2))
    state = torch.load(str(checkpoint), map_location='cpu', weights_only=True)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    elif isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, source


def run(args):
    root = Path(args.project_root).expanduser().resolve()
    def resolve(value, default):
        p = Path(value) if value else Path(default)
        return p.resolve() if p.is_absolute() else (root / p).resolve()

    data_dir = resolve(args.data_dir, 'input_txyz/e_data/matrix_npy/xy')
    paths = sorted(data_dir.glob('*.npy'))
    if not paths:
        raise FileNotFoundError(f'没有找到原始 NPY：{data_dir}\n请检查目录，或使用 --data-dir 指定。')
    chosen = {'baseline': [], 'e': ['e'], 'cov3': ['cov3'],
              'both': ['e', 'cov3']}[args.models]
    checkpoints = {
        'e': resolve(args.e_checkpoint, 'output_txyz/e_data/xy_pred_npy_convlstm/best_model.pth'),
        'cov3': resolve(args.cov3_checkpoint, 'output_txyz/cov3/xy_pred_npy_convlstm/best_model.pth'),
    }
    configs = {}
    config_sources = {}
    for kind in chosen:
        ckpt = checkpoints[kind]
        if not ckpt.is_file():
            raise FileNotFoundError(f'找不到 {kind} 权重：{ckpt}\n可先用 --models baseline 只运行简单基线。')
        config_path = ckpt.parent / 'hyperparameters.json'
        configs[kind] = json.loads(config_path.read_text(encoding='utf-8-sig')) if config_path.exists() else {}
        config_sources[kind] = str(config_path) if config_path.exists() else None
        if not config_path.exists():
            print(f'[提示] {kind} 无 hyperparameters.json，采用仓库默认结构：32隐藏通道、2层。')
    lengths = {int(c.get('seq_len', 10)) for c in configs.values()}
    if len(lengths) > 1:
        raise ValueError('两个模型的 seq_len 不同，请分开核查配置，不直接混合比较。')
    seq_len = args.seq_len if args.seq_len is not None else next(iter(lengths), 10)
    if lengths and lengths != {seq_len}:
        raise ValueError('--seq-len 与模型保存的配置不一致。')
    if seq_len < 3 or not 0 < args.train_fraction < 1:
        raise ValueError('seq_len 必须至少为3，train_fraction 必须在0到1之间。')
    split = int(len(paths) * args.train_fraction)
    if split < seq_len or split >= len(paths):
        raise ValueError(f'数据不足：共{len(paths)}帧，切分位置{split}，序列长度{seq_len}。')

    directories = {'e': data_dir}
    if 'cov3' in chosen:
        directories.update({
            'cov1': resolve(args.cov1_dir, 'input_txyz/t_cov1/matrix_npy/xy'),
            'cov2': resolve(args.cov2_dir, 'input_txyz/xyz_cov2/matrix_npy/xy'),
        })
    maps = {key: {p.name: p for p in directory.glob('*.npy')}
            for key, directory in directories.items()}
    used = paths[split - seq_len:]
    # 不静默丢弃协变量缺失的帧，防止两模型测试对象不同。
    for key, mapping in maps.items():
        missing = [p.name for p in used if p.name not in mapping]
        if missing:
            raise ValueError(f'{key} 缺少{len(missing)}帧，例如 {missing[:3]}；请先补齐同名文件。')

    expected_shape = normalize_frame(used[0]).shape
    manifest = []
    for key, mapping in maps.items():
        for p in used:
            file = mapping[p.name]
            if normalize_frame(file).shape != expected_shape:
                raise ValueError(f'帧尺寸不一致：{file}')
            manifest.append({'channel': key, 'filename': p.name,
                             'path': str(file), 'sha256': sha256(file)})

    @lru_cache(maxsize=max(64, 4 * (seq_len + 1)))
    def frame(key, index):
        return normalize_frame(maps[key][paths[index].name])

    models = {}
    model_info = {}
    device = 'not_used'
    torch_version = None
    if chosen:
        import torch
        torch_version = torch.__version__
        device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
        if device == 'cuda' and not torch.cuda.is_available():
            raise ValueError('当前 PyTorch 无法使用 CUDA，请改为 --device cpu。')
        for kind in chosen:
            model, source = load_model(root, kind, checkpoints[kind], configs[kind], device)
            models[kind] = model
            model_info[kind] = {
                'checkpoint': str(checkpoints[kind]), 'checkpoint_sha256': sha256(checkpoints[kind]),
                'source': str(source), 'source_sha256': sha256(source),
                'config_path': config_sources[kind], 'config': configs[kind],
            }

    output_parent = resolve(args.output_dir, 'output_audit/step1_xy')
    out = output_parent / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / 'input_manifest.csv', manifest)
    metadata = {
        'task': 'existing normalized XY field, next-frame evaluation; no training',
        'project_root': str(root), 'data_dir': str(data_dir), 'total_frames': len(paths),
        'split_index': split, 'seq_len': seq_len, 'train_fraction': args.train_fraction,
        'test_frames': len(paths) - split, 'shape': list(expected_shape),
        'first_target': paths[split].name, 'last_target': paths[-1].name,
        'all_frame_names': [p.name for p in paths], 'models': model_info, 'device': device,
        'python': platform.python_version(), 'numpy': np.__version__,
        'skimage': skimage.__version__, 'torch': torch_version,
        'normalization': 'per-frame minmax, constant frame -> zero; same as original',
        'ssim': 'skimage structural_similarity default window, data_range=1.0',
        'caveat': 'This does not fix original data leakage or certify historical data identity.',
    }
    (out / 'run_info.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'共{len(paths)}帧；输入长度{seq_len}；测试{len(paths)-split}帧；尺寸{expected_shape}')
    print(f'测试目标：{paths[split].name} 至 {paths[-1].name}；设备：{device}')
    rows = []
    for i in range(split, len(paths)):
        target = frame('e', i)
        predictions = {
            'persistence': frame('e', i - 1),
            'mean3': np.mean(np.stack([frame('e', j) for j in range(i - 3, i)]), axis=0),
        }
        for kind, model in models.items():
            channels = ['e'] if kind == 'e' else ['e', 'cov1', 'cov2']
            x = np.stack([np.stack([frame(k, j) for k in channels])
                          for j in range(i - seq_len, i)])
            with torch.inference_mode():
                prediction = model(torch.from_numpy(x).unsqueeze(0).to(device))
            predictions[f'convlstm_{kind}'] = prediction[0, 0].cpu().numpy()
        for method, prediction in predictions.items():
            rows.append({'target_index': i, 'target_file': paths[i].name,
                         'input_first': paths[i - seq_len].name, 'input_last': paths[i - 1].name,
                         'method': method, **metrics(target, prediction)})
            if args.save_predictions:
                folder = out / 'predictions' / method
                folder.mkdir(parents=True, exist_ok=True)
                np.save(folder / paths[i].name, prediction)
        if (i - split + 1) % 10 == 0 or i == len(paths) - 1:
            print(f'完成 {i - split + 1}/{len(paths) - split}')
    write_csv(out / 'per_frame_metrics.csv', rows)
    summary = []
    for method in dict.fromkeys(r['method'] for r in rows):
        group = [r for r in rows if r['method'] == method]
        summary.append({'method': method, 'frames': len(group),
                        **{key: float(np.mean([r[key] for r in group]))
                           for key in ['ssim', 'mse', 'mae', 'psnr']}})
    baseline = summary[0]
    for row in summary:
        row['ssim_gain_vs_persistence'] = row['ssim'] - baseline['ssim']
        row['mse_reduction_vs_persistence'] = baseline['mse'] - row['mse']
        row['mae_reduction_vs_persistence'] = baseline['mae'] - row['mae']
    write_csv(out / 'summary.csv', summary)
    lines = ['方法                  帧数       SSIM          MSE          MAE         PSNR']
    for r in summary:
        lines.append(f"{r['method']:<20} {r['frames']:>4} {r['ssim']:>11.6f} {r['mse']:>12.8f} {r['mae']:>12.8f} {r['psnr']:>11.6f}")
    lines += ['', 'SSIM/PSNR越高越好，MSE/MAE越低越好。',
              '本次沿用原编码和归一化，仅核验相同数据上的预测增益。',
              '它不等同于修复数据泄漏后的最终论文结果。']
    (out / 'summary.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('\n' + '\n'.join(lines))
    print(f'\n结果目录：{out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parent))
    parser.add_argument('--models', choices=['baseline', 'e', 'cov3', 'both'], default='e')
    parser.add_argument('--data-dir')
    parser.add_argument('--cov1-dir')
    parser.add_argument('--cov2-dir')
    parser.add_argument('--e-checkpoint')
    parser.add_argument('--cov3-checkpoint')
    parser.add_argument('--seq-len', type=int)
    parser.add_argument('--train-fraction', type=float, default=0.8)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--output-dir')
    parser.add_argument('--save-predictions', action='store_true')
    args = parser.parse_args()
    try:
        run(args)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError, TypeError) as exc:
        parser.exit(1, f'\n运行失败：{exc}\n如需排查，请保留完整终端信息。\n')


if __name__ == '__main__':
    main()
