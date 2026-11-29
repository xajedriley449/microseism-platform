from pathlib import Path
import hashlib, json, os, platform, sys, time
import numpy as np
import torch
from .checkpoint_io import (atomic_json, checkpoint_path, checkpoint_exists,
    save_checkpoint, load_checkpoint, recover_legacy_checkpoint, replace_retry)

PACKAGE = Path(__file__).resolve().parent
VIEWS = ('XY','XZ','YZ','TX','TY','TZ')
AXES = {'XY':('Y','X'),'XZ':('Z','X'),'YZ':('Z','Y'),
        'TX':('T','X'),'TY':('T','Y'),'TZ':('T','Z')}

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_json(path, value):
    atomic_json(path,value)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for a in iter(lambda:f.read(1024*1024),b''):h.update(a)
    return h.hexdigest()

def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def save_pt(path, value):
    return save_checkpoint(path,value)

def load_pt(path,device='cpu'):
    return load_checkpoint(path,device)

def sync(device):
    if torch.device(device).type=='cuda':torch.cuda.synchronize(device)

def environment():
    return {'python':platform.python_version(),'platform':platform.platform(),
        'torch':str(torch.__version__),'numpy':np.__version__,
        'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name() if torch.cuda.is_available() else None}

class RunLock:
    """OS文件锁；进程退出自动释放，遗留lock文件不影响重新运行。"""
    def __init__(self,path):self.path=Path(path)
    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True);self.f=open(self.path,'a+b')
        if self.path.stat().st_size==0:self.f.write(b'0');self.f.flush()
        self.f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except (OSError,BlockingIOError):
            self.f.close();raise RuntimeError('该输出目录已有运行进程，请勿重复启动。')
        return self
    def __exit__(self,*args):self.f.close()

def setup_source(root):
    folder=Path(root)/'stage06_models'
    if not (folder/'model.py').is_file():raise FileNotFoundError(f'缺少 {folder}/model.py；把stage09_sixviews与stage06_models并列。')
    sys.path.insert(0,str(folder))
