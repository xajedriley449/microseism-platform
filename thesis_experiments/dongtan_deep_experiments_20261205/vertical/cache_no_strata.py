"""Replay the three existing strict D-2 no-strata 6306 checkpoints."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ABLATION = ROOT / 'dongtan_environment_extension_20261205' / 'ablation'
COUPLING = ROOT / 'dongtan_multilevel_coupling_20261205' / 'coupling'
ARCHIVE = COUPLING / 'results_convgru'
OUT = HERE / 'results'
sys.path[:0] = [str(ABLATION), str(COUPLING)]

import run_ablation as ablation
import run_coupling as coupling


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda:0')
    strict = ablation.strict
    archive = coupling.read_json(ARCHIVE / 'cohort.json')
    assert strict.sha(ARCHIVE / 'cohort.json') == coupling.read_json(
        ARCHIVE / 'inference_receipt.json')['cohort_sha256']
    context, _ = ablation.encoder.make_context()
    cases = ablation.cases_with_extension(context)
    assert archive == coupling.serialize_cases(cases)
    grid = context['geo']
    with np.load(ARCHIVE / 'axes.npz', allow_pickle=False) as axes:
        for axis in 'xyz':
            np.testing.assert_array_equal(axes[f'{axis}_edges'], getattr(grid, f'{axis}_edges'))
    directory = ABLATION / 'results'
    protocol = directory / 'protocol.json'
    model_paths = [directory / 'checkpoints' / f'no_strata_seed{seed}.pt' for seed in strict.SEEDS]
    digest = strict.sha(protocol)
    ensemble = ablation.load_models(directory, 'no_strata', device, digest)
    values = strict.static(context, device)
    day_ids = {str(day): i for i, day in enumerate(context['xy'].days)}
    output = OUT / 'mass_no_static.npy'
    partial = output.with_suffix('.incomplete.npy')
    mass = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32,
                                    shape=(len(archive), *grid.shape))
    with torch.inference_mode():
        for idx, item in enumerate(archive):
            probability = ablation.encoder.predict_mass(ensemble, context, day_ids[item['date']], values, device)
            field = probability.cpu().numpy()
            assert field.min() > 0 and abs(field.sum(dtype=np.float64) - 1) < 2e-5
            mass[idx] = field
            if (idx + 1) % 20 == 0 or idx + 1 == len(archive):
                print(f'No-static cache {idx + 1} / {len(archive)}', flush=True)
    mass.flush()
    del mass
    partial.replace(output)
    strict.atomic_json(OUT / 'mass_no_static_receipt.json', {
        'archive_cohort': strict.sha(ARCHIVE / 'cohort.json'),
        'reference_checkpoint_protocol': digest,
        'checkpoint_sha256': {str(p): strict.sha(p) for p in model_paths},
        'cache_sha256': strict.sha(output),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })


if __name__ == '__main__':
    main()
