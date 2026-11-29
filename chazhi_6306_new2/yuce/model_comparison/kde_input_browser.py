"""高斯输入实验空间浏览；只加载既有seed42检查点。"""
import json,os
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from urllib.parse import urlparse,parse_qs
import numpy as np,torch
from fouryear_data import build_data,LEVELS
from run_fouryear_threeview import build_projections,Cache as OldCache,make_model as old_model,infer,raw_context,groups,mask_for
from run_fouryear_kde_input import OUT,Cache,make_model
from run_kde_spatial_baseline import kde_probabilities

HTML='''<!doctype html><meta charset="utf-8"><title>高斯输入空间浏览</title><style>body{font-family:sans-serif;margin:14px}.row{display:grid;grid-template-columns:repeat(2,minmax(480px,1fr));gap:8px}canvas{border:1px solid #aaa;width:100%}.note{background:#fff4cf;padding:8px}</style><h1>计数＋高斯核输入空间浏览（seed42）</h1><p class=note>红圈=目录事件XY；青色=10%有效面积预算区。颜色显示空间概率相对有效面积均匀分布的倍数，或lambda=mu×p预计次数；均不是实际次数。四方法使用同日同能级统一色标。</p><input id=d type=date min=2023-01-01 max=2024-01-18 value=2023-01-01><select id=l><option>A</option><option>B</option><option>C</option><option>D</option><option>C+D</option></select><select id=mode><option value=ratio>空间分配相对均匀倍数</option><option value=lambda>lambda预计次数</option></select><button onclick=load()>显示</button><div id=info></div><div class=row><canvas></canvas><canvas></canvas><canvas></canvas><canvas></canvas></div><script>const names=['固定80m KDE','旧XY信息等容量','重复计数等容量对照','计数＋高斯核'];async function load(){let a=await(await fetch('/api/day?date='+d.value+'&level='+encodeURIComponent(l.value))).json();info.textContent=a.note;let mx=Math.max(...a.models.flatMap(x=>x[mode.value]),1e-12);document.querySelectorAll('canvas').forEach((c,k)=>{c.width=620;c.height=350;let x=c.getContext('2d'),m=a.models[k],xe=a.x_edges,ye=a.y_edges,H=c.height,sx=c.width/(xe.at(-1)-xe[0]),sy=(H-48)/(ye.at(-1)-ye[0]);m.cells.forEach((q,j)=>{let ix=q%304,iy=Math.floor(q/304),v=Math.log1p(m[mode.value][j])/Math.log1p(mx);x.fillStyle=`rgb(${255*v},${150*(1-v)},${255*(1-v)})`;x.fillRect((xe[ix]-xe[0])*sx,H-48-(ye[iy+1]-ye[0])*sy,(xe[ix+1]-xe[ix])*sx+1,(ye[iy+1]-ye[iy])*sy+1);if(m.selected[j]){x.fillStyle='rgba(0,255,255,.28)';x.fillRect((xe[ix]-xe[0])*sx,H-48-(ye[iy+1]-ye[0])*sy,(xe[ix+1]-xe[ix])*sx+1,(ye[iy+1]-ye[iy])*sy+1)}});a.events.forEach(e=>{x.beginPath();x.arc((e.x-xe[0])*sx,H-48-(e.y-ye[0])*sy,4,0,7);x.strokeStyle='red';x.lineWidth=2;x.stroke()});x.fillStyle='#000';x.fillText(names[k],5,14);x.fillText(`实际 ${a.actual}；预测mu ${m.mu.toFixed(3)}；命中 ${m.hit}/${a.actual}`,5,H-25);x.fillText('青色=10%面积；红圈=目录事件XY',5,H-9)})}load()</script>'''

class Handler(SimpleHTTPRequestHandler):
 def do_GET(self):
  u=urlparse(self.path)
  if u.path=='/api/day':return self.day(parse_qs(u.query))
  return super().do_GET()
 def sendj(self,x):
  b=json.dumps(x,ensure_ascii=False,separators=(',',':')).encode();self.send_response(200);self.send_header('Content-Type','application/json;charset=utf-8');self.send_header('Content-Length',len(b));self.end_headers();self.wfile.write(b)
 def day(self,q):
  day=q['date'][0];level=q['level'][0];i=int(np.where(D.days==day)[0][0]);g=4 if level=='C+D' else LEVELS.index(level);base=CD.base[i].cpu().numpy();preds=[(base,kde_probabilities(D,i,16)),infer(MOLD,CO,[i],1)[i],infer(MD,CD,[i],1)[i],infer(MK,CK,[i],1)[i]];res=[]
  for mu,p in preds:
   rate,space,target=groups(mu,p,D.counts[i])[g];m,_=mask_for(space,D.areas,.1);ids=np.flatnonzero(D.areas>0);ratio=space.flat[ids]/(D.areas.flat[ids]/D.areas.sum());res.append({'mu':rate,'hit':int(target[m].sum()),'cells':ids.tolist(),'ratio':np.round(ratio,4).tolist(),'lambda':np.round(rate*space.flat[ids],7).tolist(),'selected':m.flat[ids].astype(int).tolist()})
  ev=[e for e in EVENTS[day] if e['level']==level or level=='C+D' and e['level'] in ('C','D')];actual=int(D.counts[i,2:].sum() if g==4 else D.counts[i,g].sum());self.sendj({'actual':actual,'events':ev,'models':res,'x_edges':D.x_edges.tolist(),'y_edges':D.y_edges.tolist(),'note':f'{day} {level}；生产状态：{D.status[i]}；后期历史评价。'})

def serve():
 global D,CO,CD,CK,MOLD,MD,MK,EVENTS
 (OUT/'spatial_review.html').write_text(HTML,encoding='utf8');D=build_data();xz,yz,ze,th,w,cuts,agg,rows=build_projections(D);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');CO=OldCache(D,xz,yz,w,True,dev);CD=Cache(D,xz,yz,w,False,dev);CK=Cache(D,xz,yz,w,True,dev);MOLD=old_model(D,ze,agg,dev);MOLD.load_state_dict(torch.load(ROOT/'fouryear_threeview_results'/'xy_information_control_seed42.pt',map_location=dev)['state_dict']);MD=make_model(D,ze,agg,dev);MD.load_state_dict(torch.load(OUT/'xy_count_duplicate_seed42.pt',map_location=dev)['state_dict']);MK=make_model(D,ze,agg,dev);MK.load_state_dict(torch.load(OUT/'xy_count_kde_seed42.pt',map_location=dev)['state_dict']);_,_,EVENTS=raw_context(D);os.chdir(OUT);print('http://127.0.0.1:8780/spatial_review.html');ThreadingHTTPServer(('127.0.0.1',8780),Handler).serve_forever()

ROOT=OUT.parent
if __name__=='__main__':serve()