from pathlib import Path
import json,hashlib,os,platform

def load_json(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def atomic_json(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(q,p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fingerprint(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def source_hashes():
    b=Path(__file__).parent
    return {p.name:sha(p) for p in sorted(b.glob('*.py'))}
def environment():
    import torch,numpy,pandas
    return {'python':platform.python_version(),'platform':platform.platform(),'torch':torch.__version__,
       'numpy':numpy.__version__,'pandas':pandas.__version__,'cuda_available':torch.cuda.is_available(),
       'cuda_runtime':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
def save_checkpoint(p,x):
    import torch
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');torch.save(x,q);os.replace(q,p)
def read_checkpoint(p,device='cpu'):
    import torch
    return torch.load(p,map_location=device,weights_only=True)
