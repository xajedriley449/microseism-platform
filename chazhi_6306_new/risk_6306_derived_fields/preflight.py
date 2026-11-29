"""Fast dependency/device check, without modifying an existing environment."""
import argparse
import importlib
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cuda');a=p.parse_args()
    print('Python:',sys.executable,sys.version.split()[0],flush=True)
    missing=[]
    for module in ('numpy','pandas','scipy','sklearn','matplotlib','torch'):
        try:
            m=importlib.import_module(module);print(module,getattr(m,'__version__','available'),flush=True)
        except ImportError:
            missing.append(module)
    if missing:
        raise SystemExit('Missing dependencies: '+', '.join(missing)+'. Activate env2; see README. No packages were automatically replaced.')
    import torch
    if a.device=='cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA is unavailable in this Python. Activate the existing GPU env2, or use -Device cpu explicitly.')
    if a.device=='cuda':print('GPU:',torch.cuda.get_device_name(0),flush=True)
    from .run import verify_package
    verify_package();print('PREFLIGHT PASSED',flush=True)


if __name__=='__main__':main()
