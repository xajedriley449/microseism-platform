"""放在7303项目根目录：对修复后的XY数据训练原单通道ConvLSTM。
python step3_train_clean_xy.py
读取step2数据版本；按时间切分；仅按验证损失选择best；最后评价测试集。
"""
from pathlib import Path
from datetime import datetime
import argparse
import importlib.util
import json
import random
import sys

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# step1为上一轮已放在项目根目录的脚本，复用同一归一化/指标实现。
from step1_compare_xy import normalize_frame, metrics, write_csv, sha256


class XYSequences(Dataset):
    def __init__(self, frames, targets, seq_len):
        self.frames = frames
        self.targets = list(targets)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        i = self.targets[index]
        return self.frames[i - self.seq_len:i], self.frames[i]


def original_model(root, hidden, layers):
    source = root / 'run_convlstm-early' / 'pred_txyz.py'
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location('original_7303_e_training', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SimpleConvLSTMPredictor(input_channels=1, hidden_dim=hidden, num_layers=layers), source


def epoch_loss(model, loader, criterion, device, optimizer=None):
    model.train(optimizer is not None)
    total = 0.0
    count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, target in loader:
            x, target = x.to(device), target.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            output = model(x)
            loss = criterion(output, target)
            if not torch.isfinite(loss):
                raise ValueError('训练/验证损失出现NaN或Inf。')
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total += loss.item() * x.shape[0]
            count += x.shape[0]
    return total / count


def train_and_evaluate(args):
    root = Path(args.project_root).resolve()
    sys.path.insert(0, str(root))
    from loss import SharpCompositeLoss
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise ValueError('epochs、batch-size和patience必须为正。')
    if args.dataset_dir:
        dataset_dir = Path(args.dataset_dir)
        if not dataset_dir.is_absolute():
            dataset_dir = root / dataset_dir
    else:
        pointer = root / 'output_clean_xy/LATEST_DATASET.txt'
        if not pointer.exists():
            raise FileNotFoundError('请先运行 python step2_build_clean_xy.py')
        dataset_dir = Path(pointer.read_text(encoding='utf-8').strip())
    dataset_dir = dataset_dir.resolve()
    config_file = dataset_dir / 'dataset_config.json'
    config = json.loads(config_file.read_text(encoding='utf-8'))
    config_hash = sha256(config_file)
    files = [dataset_dir / 'matrix_npy' / 'xy' / f for f in config['frame_files']]
    seq_len = int(config['seq_len'])
    train_ids, val_ids, test_ids = [config[k] for k in ('train_targets', 'val_targets', 'test_targets')]
    if not train_ids or not val_ids or not test_ids:
        raise ValueError('训练/验证/测试不能为空。')
    if not (min(train_ids) >= seq_len and max(train_ids) < min(val_ids)
            and max(val_ids) < min(test_ids) and max(test_ids) < len(files)):
        raise ValueError('目标索引未满足严格的时间先后顺序。')
    if train_ids + val_ids + test_ids != list(range(seq_len, len(files))):
        raise ValueError('目标索引存在重复、缺失或乱序。')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA不可用，请使用 --device cpu。')
    # 全部帧驻留CPU；每批次才传入GPU，避免三百多帧一直占用显存。
    frames = torch.from_numpy(np.stack([normalize_frame(p) for p in files])[:, None])
    shape = list(frames.shape[-2:])
    if shape != [config['grid'], config['grid']]:
        raise ValueError('NPY形状与数据配置不一致。')
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(XYSequences(frames, train_ids, seq_len), batch_size=args.batch_size,
                              shuffle=True, drop_last=False, num_workers=0, generator=generator)
    val_loader = DataLoader(XYSequences(frames, val_ids, seq_len), batch_size=args.batch_size,
                            shuffle=False, drop_last=False, num_workers=0)
    model, model_source = original_model(root, args.hidden_dim, args.num_layers)
    model.to(device)
    criterion = SharpCompositeLoss(l1_weight=1.0, gdl_weight=5.0, energy_factor=15.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-5)
    out = root / 'output_clean_xy/experiments' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    for p in files:
        if not p.exists():
            raise FileNotFoundError(str(p))
    write_csv(out / 'input_manifest.csv', [{'filename': p.name, 'sha256': sha256(p)} for p in files])
    info = {'data_version': config['data_version'], 'dataset_dir': str(dataset_dir),
            'dataset_config_sha256': config_hash, 'device': device,
            'torch': torch.__version__, 'seed': args.seed, 'seq_len': seq_len, 'shape': shape,
            'train_samples': len(train_ids), 'val_samples': len(val_ids), 'test_samples': len(test_ids),
            'model_source': str(model_source), 'model_source_sha256': sha256(model_source),
            'loss_source_sha256': sha256(root / 'loss.py'), 'trainer_sha256': sha256(__file__),
            'arguments': vars(args), 'checkpoint_selection': 'minimum validation composite loss',
            'test_evaluated_only_after_selection': True, 'coverage': config['coverage']}
    print(f'训练/验证/测试：{len(train_ids)}/{len(val_ids)}/{len(test_ids)}；设备{device}；尺寸{shape}')
    print(f'保存目录：{out}')
    best_loss, best_epoch, wait = float('inf'), 0, 0
    logs = []
    interrupted = False
    try:
        for epoch in range(1, args.epochs + 1):
            lr = optimizer.param_groups[0]['lr']
            loss_train = epoch_loss(model, train_loader, criterion, device, optimizer)
            loss_val = epoch_loss(model, val_loader, criterion, device)
            scheduler.step(loss_val)
            improved = loss_val < best_loss
            if improved:
                best_loss, best_epoch, wait = loss_val, epoch, 0
                torch.save(model.state_dict(), out / 'best_model.pth')
            else:
                wait += 1
            # last确实保存本轮权重，随后重载best不会改变这个文件。
            torch.save(model.state_dict(), out / 'last_model.pth')
            logs.append({'epoch': epoch, 'train_loss': loss_train, 'val_loss': loss_val,
                         'learning_rate': lr, 'best_epoch_so_far': best_epoch})
            write_csv(out / 'loss_log.csv', logs)
            print(f'Epoch {epoch}/{args.epochs} train={loss_train:.6f} val={loss_val:.6f} best={best_epoch}')
            if wait >= args.patience:
                print('验证损失触发早停。')
                break
    except KeyboardInterrupt:
        interrupted = True
        print('收到Ctrl+C，使用已经完成验证的最佳模型进行评价。')
    if best_epoch == 0:
        raise ValueError('没有完成任何验证轮次，未生成可评价的模型。')
    model.load_state_dict(torch.load(out / 'best_model.pth', map_location=device, weights_only=True))
    model.eval()
    rows = []
    with torch.inference_mode():
        for i in test_ids:
            target = frames[i, 0].numpy()
            predictions = {
                'persistence': frames[i - 1, 0].numpy(),
                'mean3': frames[i - 3:i, 0].mean(dim=0).numpy(),
                'convlstm_e_clean': model(frames[i - seq_len:i].unsqueeze(0).to(device))[0, 0].cpu().numpy(),
            }
            for method, pred in predictions.items():
                rows.append({'target_index': i, 'target_file': files[i].name,
                             'input_last': files[i - 1].name, 'method': method, **metrics(target, pred)})
    write_csv(out / 'per_frame_metrics.csv', rows)
    summary = []
    for method in ('persistence', 'mean3', 'convlstm_e_clean'):
        group = [r for r in rows if r['method'] == method]
        summary.append({'method': method, 'frames': len(group),
                        **{k: float(np.mean([r[k] for r in group])) for k in ('ssim', 'mse', 'mae', 'psnr')}})
    base = summary[0]
    for row in summary:
        row['ssim_gain_vs_persistence'] = row['ssim'] - base['ssim']
        row['mse_reduction_vs_persistence'] = base['mse'] - row['mse']
        row['mae_reduction_vs_persistence'] = base['mae'] - row['mae']
    write_csv(out / 'summary.csv', summary)
    text = ['方法                    帧数       SSIM          MSE          MAE         PSNR']
    for r in summary:
        text.append(f"{r['method']:<22} {r['frames']:>4} {r['ssim']:>11.6f} {r['mse']:>12.8f} {r['mae']:>12.8f} {r['psnr']:>11.6f}")
    text += ['', f'最佳验证轮次：{best_epoch}；本次完成轮次：{len(logs)}',
             '本轮只验证修复编码后的相对分布预测，不代表灾害概率或绝对能量预测。',
             '新数据版本与旧版本不可按分数直接比较；应分别比较各版本中模型相对基线的增益。']
    (out / 'summary.txt').write_text('\n'.join(text), encoding='utf-8')
    info.update({'best_epoch': best_epoch, 'completed_epochs': len(logs), 'interrupted': interrupted,
                 'best_val_loss': best_loss, 'checkpoint_sha256': sha256(out / 'best_model.pth')})
    (out / 'run_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n' + '\n'.join(text)); print(f'\n结果：{out}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', default=str(Path(__file__).resolve().parent))
    p.add_argument('--dataset-dir')
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--hidden-dim', type=int, default=32)
    p.add_argument('--num-layers', type=int, default=2)
    p.add_argument('--learning-rate', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = p.parse_args()
    try:
        train_and_evaluate(args)
    except (ValueError, FileNotFoundError, RuntimeError, ImportError) as exc:
        p.exit(1, f'\n运行失败：{exc}\n')


if __name__ == '__main__':
    main()
