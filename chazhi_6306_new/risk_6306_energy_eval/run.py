"""6306 cached-prediction energy evaluation. No model loading or training."""
import argparse
from datetime import datetime
from pathlib import Path
import platform
import sys
import time
import traceback
import zipfile
import numpy as np
import pandas as pd
from .core import GROUPS, THRESHOLDS, dump, read_json, sha, require
from .context import load_context
from .evaluate import audit_labels, evaluate
from .report import generate

HERE = Path(__file__).resolve().parent


def safe_output(out, project, joint, source):
    out = Path(out).resolve(); project = Path(project).resolve()
    protected = [HERE, joint, source, project/'data', project/'input_6306_daily_xy', project/'input_6306_levels']
    protected += list(project.glob('risk_6306*'))
    for p in protected:
        p = Path(p).resolve()
        require(out != p and p not in out.parents and out not in p.parents, 'Output overlaps inputs/code: ' + str(p))
    require(out != project, 'Output cannot be project root')
    require(not out.exists(), 'Output already exists; use a NEW --output (default creates a timestamped folder): ' + str(out))
    return out


def archive(out):
    names = sorted(p for p in out.rglob('*') if p.is_file() and p.suffix != '.zip' and p.name != 'ARCHIVE_MANIFEST.json')
    dump(out/'ARCHIVE_MANIFEST.json', {p.relative_to(out).as_posix(): sha(p) for p in names})
    with zipfile.ZipFile(out/'energy_eval_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in names + [out/'ARCHIVE_MANIFEST.json']: z.write(p, p.relative_to(out))


def execute(project, joint, output=None, figures=True, audit_only=False):
    started = time.monotonic()
    print('Verifying recorded inputs and original evaluation metadata...', flush=True)
    ctx = load_context(project, joint)
    output = output or Path(project)/'output_6306_energy_eval_v1'/('session_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out = safe_output(output, project, joint, ctx['source_run']); out.mkdir(parents=True)
    spec = dict(version=1, purpose='posthoc_energy_stratified_evaluation', new_training_runs=0,
                new_inference_runs=0, thresholds_J=THRESHOLDS, event_groups=GROUPS,
                true_grade_unit='maximum energy per next-day XY cell; separately per whole day',
                project=str(Path(project).resolve()), joint=str(Path(joint).resolve()),
                original_area_fractions=ctx['fractions'], audit_only=audit_only, figures=figures,
                code={p.name: sha(p) for p in sorted(HERE.glob('*.py'))},
                python=sys.version, numpy=np.__version__, pandas=pd.__version__, platform=platform.platform(),
                independent_observations='A/B dates and events; seeds are repeated forecasts of the same observations',
                study_status='exploratory posthoc analysis of previously inspected A/B periods')
    dump(out/'protocol.json', spec)
    try:
        counts, grades = audit_labels(ctx, out)
        if audit_only:
            # Audit mode does not claim prediction reproduction or evaluation completion.
            status = 'label_audit_complete'
            dump(out/'SUMMARY.json', dict(status=status, new_training_runs=0, new_inference_runs=0,
                                         predictions_evaluated=False))
        else:
            metrics, summary = evaluate(ctx, out)
            generate(out, ctx, counts, grades, metrics, summary, figures)
            status = 'energy_evaluation_complete'
        ctx['evidence'].verify()
        dump(out/'audit'/'consumed_file_hashes.json', ctx['evidence'].hashes)
        dump(out/'runtime.json', dict(seconds=time.monotonic()-started, inputs_unchanged=True,
                                    new_training_runs=0, new_inference_runs=0))
        dump(out/'completed.json', dict(status=status, new_training_runs=0, new_inference_runs=0))
        archive(out)
        print('COMPLETE: '+str(out/'energy_eval_results.zip'), flush=True)
    except BaseException as exc:
        (out/'completed.json').unlink(missing_ok=True)
        dump(out/'FAILED.json', dict(error=repr(exc), traceback=traceback.format_exc()))
        raise
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=HERE.parent)
    parser.add_argument('--joint-run', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--no-figures', action='store_true')
    args = parser.parse_args(argv)
    # Package integrity check is optional only for developer source trees without a manifest.
    manifest = HERE/'package_manifest.json'
    if manifest.exists():
        for name, digest in read_json(manifest).items():
            require(sha(HERE/name) == digest, 'Package file changed: '+name)
    project = args.project.resolve()
    joint = (args.joint_run or project/'output_6306_engineering_joint_v1'/'session_main').resolve()
    execute(project, joint, args.output, not args.no_figures, args.audit_only)


if __name__ == '__main__': main()
