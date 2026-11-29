from pathlib import Path
import hashlib,json,os,platform,signal,sys,time
import numpy as np
import torch
from .checkpoint_io import atomic_json,replace_retry,checkpoint_exists,checkpoint_path,save_checkpoint,load_checkpoint

PACKAGE=Path(__file__).resolve().parent
VIEWS=('XY','XZ','YZ','TX','TY','TZ')
AXES={'XY':('Y','X'),'XZ':('Z','X'),'YZ':('Z','Y'),'TX':('T','X'),'TY':('T','Y'),'TZ':('T','Z')}
def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write_json(p,v):atomic_json(p,v)
def identity(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def sync(device):
    if torch.device(device).type=='cuda':torch.cuda.synchronize(device)
def environment():
    return {'python':platform.python_version(),'platform':platform.platform(),'torch':str(torch.__version__),
      'numpy':np.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name() if torch.cuda.is_available() else None}
def configure_device(spec,fraction):
    d=torch.device(spec)
    if d.type=='cpu':return d
    if d.type!='cuda':raise ValueError('仅支持cpu或cuda:N')
    if not torch.cuda.is_available():raise RuntimeError('未检测到CUDA，请在env2中运行；不会静默转CPU训练。')
    n=0 if d.index is None else d.index
    if not 0<=n<torch.cuda.device_count():raise ValueError('CUDA编号不存在')
    torch.cuda.set_device(n);torch.cuda.set_per_process_memory_fraction(fraction,device=n)
    return torch.device('cuda',n)
class RunLock:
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
        except OSError:
            self.f.close();raise RuntimeError('此输出目录已有运行进程；请勿重复启动。')
        return self
    def __exit__(self,*args):self.f.close()
class StopRequested:
    def __init__(self):self.requested=False
    def __enter__(self):
        self.previous=signal.getsignal(signal.SIGINT)
        def handler(*args):
            if self.requested:raise KeyboardInterrupt
            self.requested=True;print('\n将在完整参数更新后保存断点并退出，请等待。',flush=True)
        signal.signal(signal.SIGINT,handler);return self
    def __exit__(self,*args):signal.signal(signal.SIGINT,self.previous)
def save_npz(path,**arrays):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    import uuid
    q=p.with_name(p.stem+'.'+uuid.uuid4().hex+'.tmp.npz')
    np.savez_compressed(q,**arrays);replace_retry(q,p)

def setup_source(root):
    folder=Path(root)/'stage06_models'
    if not (folder/'data.py').is_file():raise FileNotFoundError('缺少原Stage06数据接口：'+str(folder))
    sys.path.insert(0,str(folder))
