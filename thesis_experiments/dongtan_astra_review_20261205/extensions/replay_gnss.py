"""Replay the archived GNSS code with just the output directory replaced."""

import argparse
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoder', choices=('convgru', 'selected'), default='convgru')
    args = parser.parse_args()
    code = ROOT / 'dongtan_environment_extension_20261205/gnss/run_spatial_gnss.py'
    target = HERE / f'gnss_{args.encoder}_raw_replay'
    assert not target.exists()
    sys.path.insert(0, str(code.parent))
    sys.dont_write_bytecode = True
    sys.argv = [str(code), '--encoder', args.encoder]
    text = code.read_text(encoding='utf-8')
    before = 'output = ROOT / f"results_{options.encoder}"'
    assert text.count(before) == 1
    adjusted = text.replace(before, f'output = Path({str(target)!r})')
    exec(compile(adjusted, str(code), 'exec'), {'__name__':'__main__', '__file__':str(code)})
