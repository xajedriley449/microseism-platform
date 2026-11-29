"""Identical common network and seeded batches; only objective changes."""
from pathlib import Path
import time
import numpy as np
import torch
from ._snapshot.models import build_pair
from ._snapshot._legacy.common import dump, setup, completed, finish, read_json, require, state_digest, environment, table
from ._snapshot._legacy._vendor.data import history_batch
from ._snapshot._legacy._vendor.model import fit_loss_stats, objective
from ._snapshot._legacy.models import validate_predictions
from .joint import fit_joint_stats, joint_objective, evaluate_field

ARMS = ('projection', 'direct4d')


def build_model(stage, settings, seed, train_ids, mode):
    pair = build_pair(stage, fit_loss_stats(stage, train_ids), settings, seed, mode)
    model = pair[0]
    del pair
    return model


def fit(folder, task, settings, device, arm, mode, identity, _stop_after_epoch=None):
    require(arm in ARMS, 'Unknown supervision arm')
    folder, device = Path(folder), torch.device(device)
    stage, joint, train_ids = task['stage'], task['joint'], task['train']
    model = build_model(stage, settings, task['seed'], train_ids, mode)
    stats, joint_stats = fit_loss_stats(stage, train_ids), fit_joint_stats(joint, train_ids, stage['area'])
    cfg = dict(arm=arm, mode=mode, seed=int(task['seed']), settings=settings, weights=list(task['weights']),
               identity=identity, train_ids=train_ids.tolist(), eval_ids=task['ev'].tolist(), stats=stats,
               joint_stats=joint_stats, joint_label_sha256=joint.digest, preprocessing=stage['audit'],
               initial_state_sha256=state_digest(model), parameters=sum(p.numel() for p in model.parameters()),
               environment=environment(device))
    require(cfg['initial_state_sha256'] == task['initial_state_sha256'], 'Paired full-network initialization differs')
    setup(folder, cfg)
    if completed(folder): return cfg, True
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
    rng = np.random.default_rng(task['seed']); logs = []; start_epoch = 1
    for epoch in range(1, settings['epochs'] + 1):
        ep = folder / 'epochs' / f'{epoch:03d}'
        if not completed(ep): break
        row = read_json(ep / 'record.json')
        require(row['epoch'] == epoch, 'Wrong epoch record')
        logs.append(row); start_epoch = epoch + 1
    for epoch in range(start_epoch + 1, settings['epochs'] + 1):
        require(not (folder / 'epochs' / f'{epoch:03d}' / 'completed.json').exists(), 'Noncontiguous checkpoints')
    if start_epoch > 1:
        blob = torch.load(folder / 'epochs' / f'{start_epoch-1:03d}' / 'checkpoint.pth', map_location='cpu', weights_only=True)
        require(blob['config'] == cfg and blob['epoch'] == start_epoch - 1, 'Resume checkpoint mismatch')
        model.load_state_dict(blob['model']); optimizer.load_state_dict(blob['optimizer'])
        rng.bit_generator.state = blob['numpy_generator_state']; torch.set_rng_state(blob['torch_rng'])
        if device.type == 'cuda': torch.cuda.set_rng_state_all(blob['cuda_rng'])
        print('Resuming', folder.name, 'epoch', start_epoch, flush=True)
    masks = {k: torch.as_tensor(v, dtype=torch.bool, device=device) for k, v in stage['masks'].items()}
    for epoch in range(start_epoch, settings['epochs'] + 1):
        start = time.monotonic(); model.train(); totals = {}; ids = rng.permutation(train_ids)
        batch_digest = __import__('hashlib').sha256(ids.astype(np.int64).tobytes()).hexdigest()
        for j in range(0, len(ids), settings['batch_size']):
            batch = ids[j:j + settings['batch_size']]
            x = {k: torch.from_numpy(v).to(device) for k, v in history_batch(stage['views'], batch).items()}
            optimizer.zero_grad(set_to_none=True)
            if arm == 'projection':
                y = {k: torch.from_numpy(v[batch]).to(device) for k, v in stage['labels'].items()}
                loss, parts = objective(model(x), y, masks, stats, *task['weights'])
            else:
                y = torch.from_numpy(joint.batch(batch)).to(device)
                loss, parts = joint_objective(model(x, return_field=True)['field'], y, masks['xy'], joint_stats)
            require(bool(torch.isfinite(loss)), 'Nonfinite objective')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            for k, v in dict(objective=loss, **parts).items():
                totals[k] = totals.get(k, 0.) + float(v.detach().cpu()) * len(batch) / len(ids)
        row = dict(epoch=epoch, seconds=time.monotonic()-start, batch_order_sha256=batch_digest, **totals)
        ep = folder / 'epochs' / f'{epoch:03d}'; ep.mkdir(parents=True, exist_ok=True)
        tmp = ep / 'checkpoint.pth.pending'
        torch.save(dict(config=cfg, epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        numpy_generator_state=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else []), tmp)
        tmp.replace(ep / 'checkpoint.pth'); dump(ep / 'record.json', row); finish(ep, epoch=epoch)
        logs.append(row)
        print(folder.name, 'epoch', epoch, '/', settings['epochs'], 'loss', round(totals['objective'], 6), flush=True)
        if _stop_after_epoch == epoch: raise RuntimeError('SYNTHETIC_INTERRUPTION')
    table(folder, 'loss_log', logs)
    torch.save(dict(model=model.state_dict(), config=cfg), folder / 'last_model.pth.pending')
    (folder / 'last_model.pth.pending').replace(folder / 'last_model.pth')
    dump(folder / 'run_config.json', cfg); finish(folder, epochs=settings['epochs'], selection='fixed_final_epoch')
    return cfg, False


def load_model(path, task, settings, mode, device):
    model = build_model(task['stage'], settings, task['seed'], task['train'], mode)
    blob = torch.load(Path(path), map_location='cpu', weights_only=True)
    model.load_state_dict(blob['model'], strict=True)
    require(all(torch.isfinite(v).all() for v in model.state_dict().values()), 'Nonfinite model state')
    return model.to(device)


def predict(model, task, settings, device, dates, arm, with_joint_scores=True):
    stage, ids = task['stage'], task['ev']; result = {}; daily = []; events = []
    model.eval(); meta = dict(period=task['period'], seed=task['seed'], arm=arm)
    with torch.no_grad():
        for start in range(0, len(ids), settings['batch_size']):
            batch = ids[start:start + settings['batch_size']]
            x = {k: torch.from_numpy(v).to(device) for k, v in history_batch(stage['views'], batch).items()}
            outputs = model(x, return_field=with_joint_scores)
            if with_joint_scores:
                field = outputs.pop('field').cpu().numpy()
                a, b = evaluate_field(field, task['joint'].batch(batch), stage, batch, dates, meta)
                daily.extend(a); events.extend(b)
            for k, v in outputs.items(): result.setdefault(k, []).append(v.cpu().numpy())
    result = {k: np.concatenate(v) for k, v in result.items()}; result['ids'] = ids.copy()
    validate_predictions(result, stage, ids, 'common')
    return result, daily, events
