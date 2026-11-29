from pathlib import Path
import random
import time
import numpy as np
import torch
from ._base.model import Network, state_digest
from .loss import objective
from .utils import require, dump, read_json, table, setup, verified, finish, save_npz, sha


def environment(device):
    return dict(torch=str(torch.__version__), numpy=np.__version__, device=str(device),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name(device) if str(device).startswith('cuda') else None)


def seed_all(seed, threads):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def save_checkpoint(path, obj):
    path = Path(path); tmp = path.with_name(path.name + '.pending')
    torch.save(obj, tmp); tmp.replace(path)


def batch(stage, ids, device):
    return {k: torch.from_numpy(a).to(device) for k, a in stage.inputs(ids).items()}


def fit(folder, stage, stats, norms, arm, seed, settings, device, protocol_id, weights=None, stop_after=None, diagnostics=False):
    folder = Path(folder); device = torch.device(device)
    seed_all(seed, settings['threads'])
    model = Network(stage, stats, arm, settings['hidden'], seed)
    weights = weights or {}
    cfg = dict(arm=arm, weights=weights, diagnostics=diagnostics, seed=seed, settings=settings, stats=stats, normalizers=norms,
               period=stage.name, train_ids=stage.train.tolist(), eval_ids=stage.evaluation.tolist(),
               protocol_id=protocol_id, environment=environment(device),
               initial_backbone_sha256=state_digest(model.backbone),
                   initial_model_sha256=state_digest(model),
               parameters=sum(p.numel() for p in model.parameters()))
    setup(folder, cfg)
    if verified(folder):
        return read_json(folder / 'training_summary.json')
    model.to(device)
    gradient_rows = []
    if diagnostics:
        from .gradients import measure
        gradient_rows = measure(model, stage, norms, device, 0, weights)
        table(folder, 'gradient_diagnostics', gradient_rows)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
    start_epoch = 0; logs = []; checkpoint = folder / 'resume.pth'
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        require(state['config'] == cfg, 'Resume identity mismatch: ' + str(folder))
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        for item in optimizer.state.values():
            for k, v in item.items():
                if torch.is_tensor(v):
                    item[k] = v.to(device)
        torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        start_epoch = state['epoch']; logs = state['logs']
        require(len(logs) == start_epoch, 'Noncontiguous resume history')
        print('RESUME', folder.name, 'after epoch', start_epoch, flush=True)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start_epoch, settings['epochs']):
        model.train(); tick = time.perf_counter(); total = {}; seen = 0
        order = np.random.default_rng(seed + 100000 * (epoch + 1)).permutation(stage.train)
        for first in range(0, len(order), settings['batch_size']):
            ids = order[first:first+settings['batch_size']]
            c, e = stage.targets(ids); x = batch(stage, ids, device)
            c = torch.from_numpy(c).to(device); e = torch.from_numpy(e.astype(np.float32)).to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x); value, parts = objective(pred, c, e, arm, norms, weights)
            require(bool(torch.isfinite(value)), 'Nonfinite loss; inspect source energies and normalization')
            value.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings['gradient_clip'])
            require(bool(torch.isfinite(norm)), 'Nonfinite gradients')
            optimizer.step(); seen += len(ids)
            for k, v in dict(loss=value, **parts).items():
                total[k] = total.get(k, 0.) + float(v.detach()) * len(ids)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        row = dict(epoch=epoch+1, seconds=time.perf_counter()-tick, **{k: v/seen for k, v in total.items()})
        logs.append(row)
        save_checkpoint(checkpoint, dict(config=cfg, epoch=epoch+1, model=model.state_dict(), optimizer=optimizer.state_dict(),
             torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [], logs=logs))
        table(folder, 'loss_log', logs)
        print(f'{folder.name}: epoch {epoch+1}/{settings["epochs"]} loss={row["loss"]:.6f} seconds={row["seconds"]:.1f}', flush=True)
        if stop_after is not None and epoch+1 == stop_after:
            return None
    if diagnostics:
        gradient_rows += measure(model, stage, norms, device, settings['epochs'], weights)
        table(folder, 'gradient_diagnostics', gradient_rows)
    save_checkpoint(folder / 'model.pth', dict(config=cfg, model=model.state_dict()))
    summary = dict(**cfg, training_seconds=sum(r['seconds'] for r in logs),
                   peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                   checkpoint_policy='fixed final epoch; no evaluation-based selection')
    dump(folder / 'training_summary.json', summary)
    finish(folder, ['protocol.json', 'model.pth', 'loss_log.csv', 'training_summary.json'] + (['gradient_diagnostics.csv'] if diagnostics else []))
    return summary


def predict(folder, stage, ids, device, destination):
    folder = Path(folder); destination = Path(destination); device = torch.device(device)
    require(verified(folder), 'Prediction requires complete trained model')
    cfg = read_json(folder / 'protocol.json')
    identity = dict(model_sha256=sha(folder / 'model.pth'), ids=np.asarray(ids).tolist(), protocol_id=cfg['protocol_id'])
    metadata = destination.with_suffix('.json')
    if destination.exists() and metadata.exists():
        old = read_json(metadata)
        require(old['identity'] == identity and sha(destination) == old['sha256'], 'Prediction cache changed')
        return old
    model = Network(stage, cfg['stats'], cfg['arm'], cfg['settings']['hidden'], cfg['seed']).to(device)
    saved = torch.load(folder / 'model.pth', map_location=device, weights_only=True)
    model.load_state_dict(saved['model']); model.eval(); chunks = {}; tick = time.perf_counter()
    with torch.no_grad():
        # Warm-up excluded from measured inference; model has no mutable evaluation statistics.
        model(batch(stage, ids[:1], device))
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        tick = time.perf_counter()
        for start in range(0, len(ids), cfg['settings']['batch_size']):
            result = model(batch(stage, ids[start:start+cfg['settings']['batch_size']], device))
            for kind, values in result.items():
                a = values.cpu().numpy()
                require(np.isfinite(a).all() and (a >= 0).all(), 'Invalid predicted field')
                require(np.all(a[:, :, stage.volume == 0] == 0), 'Predictions outside domain')
                chunks.setdefault(kind, []).append(a)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - tick
    arrays = {k: np.concatenate(v) for k, v in chunks.items()}
    save_npz(destination, ids=np.asarray(ids), dates=stage.dates[ids], **arrays)
    record = dict(identity=identity, sha256=sha(destination), inference_seconds=elapsed,
                  milliseconds_per_day=1000*elapsed/len(ids), includes_input_assembly_and_device_transfers=True)
    dump(metadata, record)
    return record
