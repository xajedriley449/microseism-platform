"""工作面多尺度条件位置辅助监督：仅供固定A/B试验。"""
from __future__ import annotations
import hashlib,json,math
from pathlib import Path
import numpy as np,torch
from face_roi_evaluation import dminus1_face
from face_roi_multiscale_evaluation import roi_geometry

RANGES={"R80":(170.,245.,0.,165.),"R90":(300.,365.,0.,220.),"R95":(425.,415.,0.,245.)}
LEVELS=(2,3)

def state_hash(state):
 h=hashlib.sha256()
 for k,v in state.items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()

class Neighborhood:
 """一次预计算每日三窗mask及C/D窗内事件；训练步不重建几何。"""
 def __init__(self,data,faces,device):
  self.device=device;self.days=[];self.summary=[]
  Z=len(data.z_edges)-1;Y=len(data.y_edges)-1;X=len(data.x_edges)-1
  for i,day in enumerate(data.days):
   face=dminus1_face(day,faces);item={"valid":face["valid"],"source":face["position_source_day"],"windows":{}}
   if face["valid"]:
    ff={"face_u_m":face["face_u_m"],"v_min_m":face["v_min_m"],"v_max_m":face["v_max_m"]}
    for name,rng in RANGES.items():
     roi=roi_geometry(data,ff,rng);xy=roi["xy_mask"];yy,xx=np.where(xy);box=(int(yy.min()),int(yy.max()+1),int(xx.min()),int(xx.max()+1))
     ev={g:[] for g in LEVELS}
     for e in data.events[i]:
      if e[0] in LEVELS and xy[e[2],e[3]]:ev[e[0]].append((e[1],e[2],e[3],float(e[4]),e[5]))
     item["windows"][name]={"box":box,"xy":xy,"events":ev}
   self.days.append(item)
  train=set(map(int,data.splits["train"]))
  for name in RANGES:
   for g in LEVELS:
    self.summary.append({"window":name,"level":"C" if g==2 else "D","valid_training_days":sum(self.days[i]["valid"] for i in train),"events_in":sum(sum(e[3] for e in self.days[i]["windows"][name]["events"][g]) for i in train if self.days[i]["valid"])})

 def loss(self,lxy,lrz,ids):
  """batch日均之前的逐日L_aux；三窗求和后除3，C/D按真实次数。"""
  out=[]
  for b,i in enumerate(map(int,ids)):
   d=self.days[i]
   if not d["valid"]:out.append((lxy[b].sum()+lrz[b].sum())*0);continue
   total=lxy.new_zeros((),dtype=torch.float32)
   for w in d["windows"].values():
    for g in LEVELS:
     ev=w["events"][g]
     if not ev:continue
     lp=lxy[b,g,None].float()+lrz[b,g].float();y0,y1,x0,x1=w["box"]
     logq=torch.logsumexp(lp[:,y0:y1,x0:x1].reshape(-1),0)
     for z,y,x,n,_ in ev:total-=n*(lp[z,y,x]-logq)
   out.append(total/3.)
  return torch.stack(out)

def aux_loss_reference(logp,masks,events):
 """测试用numpy手算。"""
 s=0.
 for mask,by_level in zip(masks,events):
  for g in LEVELS:
   ev=by_level.get(g,[])
   if ev:
    q=np.exp(logp[g][mask]).sum()
    s+=sum(-n*(logp[g,z,y,x]-math.log(q)) for z,y,x,n in ev)
 return s/len(masks)

def protocol_hash(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),default=str).encode()).hexdigest()