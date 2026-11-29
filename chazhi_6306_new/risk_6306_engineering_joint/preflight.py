"""Dependency and folder checks; no installation and no training."""
import importlib
import sys
from pathlib import Path

def main():
    print('Python:',sys.executable,sys.version.split()[0],flush=True)
    missing=[]
    for name in ('numpy','pandas','scipy','sklearn','matplotlib','torch'):
        try:m=importlib.import_module(name);print(name,getattr(m,'__version__','available'),flush=True)
        except ImportError as e:missing.append(name);print(name,'MISSING',str(e),flush=True)
    if missing:raise SystemExit('Activate the existing env2. Missing: '+', '.join(missing)+'. No packages were installed.')
    import torch
    print('CUDA available:',torch.cuda.is_available(),flush=True)
    if torch.cuda.is_available():print('GPU:',torch.cuda.get_device_name(0),flush=True)
    root=Path(__file__).resolve().parent.parent
    for rel in ('input_6306_levels','input_6306_daily_xy','output_6306_rotated_v1',
                'output_6306_projection_supervision_v1','output_6306_structure_control_v1',
                'risk_6306_mining/source/reports_raw.csv','risk_6306_mining/source/source.json'):
        print('FOUND' if (root/rel).exists() else 'MISSING (or specify override)',rel,flush=True)

if __name__=='__main__':main()
