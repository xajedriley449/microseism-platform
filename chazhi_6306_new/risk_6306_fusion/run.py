"""Explicit single-run CLI. No grid search, early stopping or automatic full batch."""
import argparse
import random
from pathlib import Path
import numpy as np
import pandas as pd
from .core import (ROOT, load, period, select_channels, scale_inputs, fresh,
                   sha, write_json, code_hashes, class_probs)
from .evaluate import report, figures


def predict(model, x, ids, length, device):
    import torch
    model.eval()
    result = []
    with torch.no_grad():
        for i in ids:
            seq = torch.from_numpy(x[i-length:i][None]).to(device)
            result.append(model(seq).sigmoid().cpu().numpy()[0])
    return np.stack(result)


def execute(args):
    c, a, samples = load(args.data)
    length = c['seq_len']
    if args.action == 'baseline':
        ti, ei = period(samples, args.period)
        out = fresh(args.output)
        report(out, a, c, ti, ei)
        write_json(out/'run_config.json', dict(action='baseline', period=args.period,
                   data_config_sha256=sha(args.data/'config.json'), code=code_hashes()))
        return
    import torch
    from torch.utils.data import Dataset, DataLoader
    from .model import ConvLSTM
    if args.threads < 1 or args.epochs < 1 or args.batch_size < 1 or args.hidden < 1:
        raise ValueError('Positive epochs, batch-size, hidden and threads required')
    torch.set_num_threads(args.threads)
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else
                          ('cpu' if args.device == 'auto' else args.device))
    if args.action == 'train':
        ti, ei = period(samples, args.period)
        selected = select_channels(c, args.features)
        specs = [c['channels'][i] for i in selected]
        x, scale = scale_inputs(a['inputs'][:, selected], specs, ti, length)
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        prevalence = a['target'][ti].mean((0, 2, 3)).tolist()
        kwargs = dict(channels=len(selected), hidden=args.hidden, prevalence=prevalence, task=args.task)
        model = ConvLSTM(**kwargs).to(device)
        target = a['target'] if args.task == 'ordinal' else a['target'][:, -1:]

        class Sequences(Dataset):
            def __len__(self):
                return len(ti)

            def __getitem__(self, j):
                i = ti[j]
                return torch.from_numpy(x[i-length:i]), torch.from_numpy(target[i].astype(np.float32))

        loader = DataLoader(Sequences(), batch_size=args.batch_size, shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(args.seed))
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        out = fresh(args.output)
        config = dict(action='train', task=args.task, features=args.features, selected_channels=selected,
                      channel_specs=specs, period=args.period, seed=args.seed, epochs=args.epochs,
                      lr=args.lr, batch_size=args.batch_size, model_kwargs=kwargs,
                      data_config_sha256=sha(args.data/'config.json'), code=code_hashes(),
                      train_dates=a['dates'][ti].tolist(), evaluation_dates=a['dates'][ei].tolist(),
                      train_ids=ti.tolist(), eval_ids=ei.tolist(), scale=scale.tolist(),
                      torch_version=str(torch.__version__), numpy_version=np.__version__, device=str(device),
                      interpretation='Historical backtest; uncalibrated occurrence probability, not rockburst risk')
        write_json(out/'run_config.json', config)
        logs = []
        for epoch in range(args.epochs):
            model.train()
            total = 0.
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(model(xb), yb)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                total += float(loss.detach())*len(xb)
            logs.append(dict(epoch=epoch+1, loss=total/len(ti)))
            print(f'Epoch {epoch+1}/{args.epochs}: {logs[-1]["loss"]:.7f}', flush=True)
        pd.DataFrame(logs).to_csv(out/'loss_log.csv', index=False)
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(dict(state_dict=state, config=config), out/'last_model.pth')
    else:
        if args.checkpoint is None:
            raise ValueError('--checkpoint required')
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        config = checkpoint['config']
        if config['data_config_sha256'] != sha(args.data/'config.json') or config['code'] != code_hashes():
            raise ValueError('Data/code changed since checkpoint; use its original version or retrain')
        ti, ei = np.asarray(config['train_ids'], int), np.asarray(config['eval_ids'], int)
        if a['dates'][ti].tolist() != config['train_dates'] or a['dates'][ei].tolist() != config['evaluation_dates']:
            raise ValueError('Checkpoint date mismatch')
        selected = config['selected_channels']
        x, _ = scale_inputs(a['inputs'][:, selected], config['channel_specs'], ti, length, config['scale'])
        model = ConvLSTM(**config['model_kwargs']).to(device)
        model.load_state_dict(checkpoint['state_dict'])
        args.task = config['task']
        if args.action == 'forecast':
            if not args.date:
                raise ValueError('--date required')
            matches = np.flatnonzero(a['dates'] == args.date)
            if len(matches) != 1:
                raise ValueError('Date must exist in the prepared calendar; online append is not implemented')
            i = int(matches[0])
            if not samples.iloc[i].usable or i <= ti.max():
                raise ValueError('Forecast date must be usable and after all training target dates')
            ei = np.array([i])
        out = fresh(args.output)
        write_json(out/'run_config.json', dict(action=args.action, checkpoint_sha256=sha(args.checkpoint),
                   training_config=config, output_dates=a['dates'][ei].tolist()))
    q = predict(model, x, ei, length, device)
    if args.action == 'forecast':
        arrays = dict(scores=q, dates=a['dates'][ei], x_edges=a['x_edges'], y_edges=a['y_edges'])
        if args.task == 'ordinal':
            arrays['class_probabilities'] = class_probs(q)
        np.savez_compressed(out/'forecast.npz', **arrays)
        if args.figures:
            # Do not overlay future labels in a forecast visualization.
            figures(out, {k: v for k, v in a.items() if k != 'target'}, ei, q, c['thresholds_J'], args.task == 'ordinal')
    else:
        report(out/'evaluation', a, c, ti, ei, q, args.task, args.figures)
    write_json(out/'completed.json', dict(action=args.action, days=len(ei), status='completed'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['baseline', 'train', 'evaluate', 'forecast'])
    p.add_argument('--data', type=Path, default=ROOT/'input_6306_fusion')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--period', choices=['development', 'A', 'B'], default='development')
    p.add_argument('--features', choices=['base', 'face-events', 'face-grid', 'fault', 'face-fault', 'all'], default='base')
    p.add_argument('--task', choices=['ordinal', 'high'], default='ordinal')
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--date')
    p.add_argument('--figures', action='store_true')
    args = p.parse_args()
    if not np.isfinite(args.lr) or args.lr <= 0:
        p.error('--lr must be positive')
    execute(args)


if __name__ == '__main__':
    main()
