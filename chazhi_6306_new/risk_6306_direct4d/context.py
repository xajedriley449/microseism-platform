"""Freeze existing data, engineering features, model identity and comparator."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ._snapshot._legacy.common import read_json, sha, verify, require, state_digest, environment
from ._snapshot._legacy.baseline import load_context as original_context, find_baseline
from ._snapshot._legacy._vendor.model import fit_loss_stats
from ._snapshot.features import load_reports, build_aux, attach
from .train import build_model, load_model, predict
from .joint import make_joint_counts

HERE = Path(__file__).resolve().parent
FROZEN_SETTINGS = dict(epochs=15, hidden=16, batch_size=16, lr=.001, weight_decay=.0001, threads=4)


def source_key(path):
    """Rebase only known project roots; allow a relocated, hash-identical source session."""
    text = str(path).replace('\\', '/')
    for anchor in ('data/', 'input_6306_levels/', 'input_6306_daily_xy/', 'output_6306_rotated_v1/'):
        if '/' + anchor not in text: continue
        tail = text.split('/' + anchor, 1)[1]
        if anchor == 'output_6306_rotated_v1/':
            require('/' in tail, 'Invalid source-session identity')
            tail = tail.split('/', 1)[1]
        return anchor + tail
    raise ValueError('Unrecognized source identity: ' + text)


def check_record(root, end, name, hashes):
    require(name in end['hashes'], 'Artifact absent from original completion: ' + name)
    verify(root, {name: end['hashes'][name]})
    hashes[str(Path(root) / name)] = end['hashes'][name]
    return Path(root) / name


def check_engineering(joint_run, task, settings, joint_protocol, root_end, hashes, device, reuse):
    p, s = task['period'], task['seed']
    folder = Path(joint_run) / 'models' / f'{p}_common_engineering_seed{s}'
    rel = folder.relative_to(joint_run).as_posix()
    end = read_json(check_record(joint_run, root_end, rel + '/completed.json', hashes))
    require(end.get('status') == 'complete' and end.get('epochs') == settings['epochs'], 'Incomplete engineering comparator')
    for name in ('protocol.json', 'run_config.json', 'last_model.pth', 'loss_log.csv'):
        check_record(folder, end, name, hashes)
    cfg = read_json(folder / 'run_config.json')
    require(read_json(folder / 'protocol.json') == cfg, 'Original run protocol/config mismatch')
    require(cfg['identity']['spec'] == joint_protocol and cfg['identity']['period'] == p, 'Engineering experiment identity mismatch')
    require(cfg['arm'] == 'common' and cfg['mode'] == 'engineering' and cfg['seed'] == s, 'Wrong engineering comparator')
    require(cfg['settings'] == settings and cfg['weights'] == task['weights'], 'Original optimization settings differ')
    require(cfg['preprocessing'] == task['stage']['audit'], 'Engineering preprocessing reconstruction differs')
    require(cfg['stats'] == fit_loss_stats(task['stage'], task['train']), 'Training-only loss statistics differ')
    np.testing.assert_array_equal(cfg['train_ids'], task['train']); np.testing.assert_array_equal(cfg['eval_ids'], task['ev'])
    model = build_model(task['stage'], settings, s, task['train'], 'engineering')
    require(state_digest(model) == cfg['initial_state_sha256'], 'Cannot reconstruct original full-network initialization')
    require(sum(x.numel() for x in model.parameters()) == cfg['parameters'], 'Parameter count differs')
    blob = torch.load(folder / 'last_model.pth', map_location='cpu', weights_only=True)
    require(blob['config'] == cfg, 'Original checkpoint/config differs')
    model.load_state_dict(blob['model'], strict=True)
    require(all(torch.isfinite(v).all() for v in model.state_dict().values()), 'Invalid comparator weights')
    log = pd.read_csv(folder / 'loss_log.csv')
    np.testing.assert_array_equal(log.epoch, np.arange(1, settings['epochs'] + 1))
    require(np.isfinite(log.select_dtypes(include='number').to_numpy()).all(), 'Invalid old loss log')
    cache = check_record(joint_run, root_end, f'predictions/{p}_common_engineering_seed{s}.npz', hashes)
    if reuse:
        require(cfg['environment'] == environment(device),
                'Original engineering runtime differs. Restore env2/device or explicitly use --policy refit with a NEW output (12 fits).')
    task.update(old_folder=folder, old_prediction=cache, old_config=cfg,
                initial_state_sha256=cfg['initial_state_sha256'])


def resolve_baseline(project, joint_run, explicit, mode):
    if explicit: return Path(explicit).resolve()
    if mode == 'engineering':
        spec = read_json(Path(joint_run) / 'protocol.json')
        return Path(project) / 'output_6306_projection_supervision_v1' / Path(spec['baseline'].replace('\\', '/')).name
    record = Path(project) / 'output_6306_structure_control_v1' / 'session_main' / 'protocol.json'
    if record.exists():
        return Path(project) / 'output_6306_projection_supervision_v1' / Path(read_json(record)['baseline'].replace('\\', '/')).name
    return find_baseline(project)


def load_context(project, joint_run, baseline, source_run, reports, mode, device, policy):
    ctx, protocol, tasks, hashes, rows = original_context(project, baseline, source_run)
    require(protocol['settings'] == FROZEN_SETTINGS, 'Expected frozen 15-epoch, hidden16, batch16 recipe')
    require(protocol['future_time_bins'] == 4 and protocol['z_bins'] == 16, 'Unexpected T/Z bins')
    aux_info = None; joint_protocol = None
    if mode == 'engineering':
        joint_run = Path(joint_run).resolve()
        root_end = read_json(joint_run / 'completed.json')
        require(root_end.get('status') == 'complete', 'Engineering experiment must be complete')
        hashes[str(joint_run / 'completed.json')] = sha(joint_run / 'completed.json')
        joint_protocol = read_json(check_record(joint_run, root_end, 'protocol.json', hashes))
        require(joint_protocol['settings'] == FROZEN_SETTINGS and joint_protocol['seeds'] == [42, 43, 44], 'Joint recipe changed')
        require(Path(joint_protocol['baseline'].replace('\\', '/')).name == Path(baseline).name, 'Joint uses another baseline')
        for name in ('models.py', 'features.py', 'train.py', 'mining_source.py', '_legacy/models.py',
                     '_legacy/common.py', '_legacy/_vendor/model.py', '_legacy/_vendor/data.py'):
            require(joint_protocol['implementation'].get(name) == sha(HERE / '_snapshot' / name),
                    'Frozen engineering implementation differs: ' + name)
        clean, audit, report_hashes, source = load_reports(reports)
        for old_path, digest in joint_protocol['report_fingerprints'].items():
            name = Path(old_path.replace('\\', '/')).name
            require(name in ('reports_raw.csv', 'source.json'), 'Unknown report provenance')
            current = Path(reports) if name == 'reports_raw.csv' else Path(reports).parent / 'source.json'
            require(sha(current) == digest, 'Report source changed since engineering run')
        hashes.update(report_hashes)
        aux, lineage = build_aux(clean, ctx['arr']); aux_info = (aux, lineage, clean, audit, source)
    periods = {}
    for t in tasks:
        if t['period'] not in periods:
            stage = attach(t['stage'], aux_info[0], t['train']) if mode == 'engineering' else t['stage']
            joint = make_joint_counts(ctx, stage)
            periods[t['period']] = (stage, joint)
        t['stage'], t['joint'] = periods[t['period']]
        if mode == 'engineering':
            check_engineering(joint_run, t, protocol['settings'], joint_protocol, root_end, hashes, device, policy == 'reuse')
        else:
            cfg = t['common_cfg']
            if policy == 'reuse':
                require(cfg['torch_version'] == str(torch.__version__) and torch.device(cfg['device']) == torch.device(device),
                        'Original micro runtime differs. Restore env2 or explicitly refit both arms in a NEW output.')
            t.update(old_folder=t['folder'], old_prediction=t['folder'] / 'predictions.npz', old_config=cfg,
                     initial_state_sha256=cfg['initial_state_sha256'])
    # Check recorded raw identities against the engineering run as well as the original baseline.
    if joint_protocol is not None:
        current = {}
        for path, digest in ctx['fingerprints'].items():
            # The explicitly relocated rotated session may be outside the conventional root.
            candidate = Path(path)
            root = Path(ctx['source_run'])
            key = ('output_6306_rotated_v1/' + candidate.relative_to(root).as_posix()) if root in candidate.parents else source_key(path)
            require(key not in current, 'Ambiguous source identity: ' + key)
            current[key] = digest
        for old, digest in joint_protocol['source_fingerprints'].items():
            require(current.get(source_key(old)) == digest, 'Engineering raw-source identity differs: ' + old)
    return ctx, protocol, tasks, hashes, aux_info


def reproduce(task, settings, mode, device):
    model = load_model(task['old_folder'] / 'last_model.pth', task, settings, mode, device)
    fresh, _, _ = predict(model, task, settings, device, [], 'projection', with_joint_scores=False)
    with np.load(task['old_prediction'], allow_pickle=False) as z: old = {k: z[k].copy() for k in z.files}
    errors = {}
    for name in (*task['stage']['labels'], 'day', 'time', 'ids'):
        require(name in old, 'Missing cached output: ' + name)
        if name == 'ids': np.testing.assert_array_equal(fresh[name], old[name]); continue
        np.testing.assert_allclose(fresh[name], old[name], rtol=2e-5, atol=1e-7,
                                   err_msg='Old predictions cannot be reproduced: ' + name)
        errors[name] = float(np.max(np.abs(fresh[name] - old[name])))
    return errors
