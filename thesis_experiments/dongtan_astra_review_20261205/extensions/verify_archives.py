"""Run legacy verification entry points without allowing writes to their archives."""

from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARTIFACTS = [
    ('environment', 'dongtan_environment_extension_20261205', 'verify_derivatives.py', '结果核验.json'),
    ('deep', 'dongtan_deep_experiments_20261205', 'verify_review.py', '全流程核验.json'),
    ('coupling_inputs', 'dongtan_multilevel_coupling_20261205', 'verify_inputs.py', '输入核验.json'),
    ('coupling_results', 'dongtan_multilevel_coupling_20261205', 'verify_results.py', '结果核验.json'),
    ('validation', 'dongtan_validation_optimization_20261205', 'verify_all.py', '总核验.json'),
    ('mainline', 'dongtan_mainline_review_20261205', 'verify_all.py', '总核验.json'),
    ('closeout', 'dongtan_experiment_closeout_20261205', 'verify_closeout.py', '总核验.json'),
]


def independent_exec():
    sys.dont_write_bytecode = True
    original = Path.write_text
    results = {}
    for label, directory, script, receipt in ARTIFACTS:
        location = ROOT / directory
        expected = location / receipt
        new = HERE / f'{label}_verification.json'
        script_path = location / script
        prior = sha256(expected.read_bytes()).hexdigest()

        def redirect(path, data, *args, **kwargs):
            assert path == expected, f'Unapproved write in verifier: {path}'
            return original(new, data, *args, **kwargs)

        buffer = io.StringIO()
        sys.path.insert(0, str(location))
        try:
            with patch.object(Path, 'write_text', redirect), redirect_stdout(buffer):
                runpy.run_path(str(script_path), run_name='__main__')
            assert new.is_file()
            assert sha256(expected.read_bytes()).hexdigest() == prior, f'Original changed: {expected}'
            results[label] = {'status':'passed','code':str(script_path),'receipt':new.name,
                              'legacy_receipt_sha256':prior, 'new_receipt_sha256':sha256(new.read_bytes()).hexdigest()}
        except Exception as error:
            results[label] = {'status':'failed','code':str(script_path),'error':repr(error)}
        finally:
            sys.path.pop(0)
        original(HERE / f'{label}_verification.log', buffer.getvalue(), encoding='utf-8')
        print(label, results[label]['status'], flush=True)
    original(HERE / 'verification_index.json', json.dumps(results, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return all(item['status']=='passed' for item in results.values())


if __name__ == '__main__':
    raise SystemExit(0 if independent_exec() else 1)
