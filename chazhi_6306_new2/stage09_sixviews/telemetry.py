"""可选nvidia-smi后台记录；无法采集不会阻止训练。"""
import csv, datetime, shutil, subprocess, threading
from .utils import write_json

class Telemetry:
    def __init__(self,out,phase):self.out=out;self.phase=phase;self.stop=threading.Event();self.thread=None
    def __enter__(self):
        executable=shutil.which('nvidia-smi')
        if executable is None:
            write_json(self.out/'gpu_monitor_status.json',{'available':False,'reason':'nvidia-smi不在PATH中；不影响训练'});return self
        def sample():
            path=self.out/'gpu_utilization.csv';exists=path.exists()
            try:
                with open(path,'a',encoding='utf-8',newline='') as f:
                    writer=csv.writer(f)
                    if not exists:writer.writerow(['utc_time','phase','gpu_index','gpu_name','gpu_compute_util_percent','memory_util_percent','memory_used_mib','memory_total_mib','power_w'])
                    while not self.stop.is_set():
                        r=subprocess.run([executable,'--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw',
                          '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3,
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                        if r.returncode:raise RuntimeError(r.stderr.strip())
                        for values in csv.reader(r.stdout.splitlines()):
                            writer.writerow([datetime.datetime.now(datetime.timezone.utc).isoformat(),self.phase(),*[v.strip() for v in values]])
                        f.flush();self.stop.wait(2)
                write_json(self.out/'gpu_monitor_status.json',{'available':True,'interval_seconds':2,'all_visible_physical_gpus_logged':True})
            except Exception as e:write_json(self.out/'gpu_monitor_status.json',{'available':False,'reason':str(e)})
        self.thread=threading.Thread(target=sample,daemon=True);self.thread.start();return self
    def __exit__(self,*args):
        self.stop.set()
        if self.thread:self.thread.join(timeout=4)
