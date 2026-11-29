"""冻结direct_xyz_seed42：200日有限推理、静态图集与空间偏差诊断。"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,subprocess,sys,time
from collections import defaultdict
from datetime import date,timedelta
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np, torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
from PIL import Image,ImageDraw
import thesis_model_200day_atlas as core
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
import run_fouryear_xyz_projection as xp
from checkpoint_io import protocol,load
from face_roi_evaluation import load_face_rows,dminus1_face
from kde_borehole170 import load_layers

OUT=ROOT/'results/thesis_model_200day_atlas_v1'; CACHE=OUT/'prediction_cache'; FIG=OUT/'figures'; SHEETS=OUT/'contact_sheets'
CP=ROOT/'results/rect5m_xyz_main/direct_xyz_seed42.pt'; EXPECTED_SHA='5e2c8dc177eb21ea01a094f4789b7ad248a023e1ef883b50028c24fe94dbcbe0'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(path,obj):
    path=Path(path);tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');tmp.replace(path)
def write_csv(path,rows):
    rows=list(rows);fields=list(dict.fromkeys(k for r in rows for k in r));path=Path(path);tmp=Path(str(path)+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fields,restval='NA');w.writeheader();w.writerows(rows)
    tmp.replace(path)
def gpu():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,memory.total','--format=csv,noheader,nounits'],text=True,encoding='utf8')
    hit=[[x.strip() for x in r.split(',')] for r in text.splitlines() if 'RTX 4080 SUPER' in r]
    if len(hit)!=1:raise RuntimeError(f'必须唯一RTX4080 SUPER: {hit}')
    os.environ['CUDA_VISIBLE_DEVICES']=hit[0][1];return {'name':hit[0][0],'uuid':hit[0][1],'memory_total_MiB':float(hit[0][2])}
def setup():
    g=gpu(); assert sha(CP)==EXPECTED_SHA and torch.cuda.is_available()
    d=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(d);rec=xp.build_sparse_xyz(d,ze);xp.verify_sparse(d,rec,xz,yz,ze)
    dev=torch.device('cuda'); pc=TrueProjectionCache(d,xz,yz,w,dev);m=xp.make_model(d,ze,agg,dev);meta=load(CP,m,protocol(d,'direct_xyz',42),dev);m.eval()
    vol=np.diff(ze)[:,None,None]*d.areas[None];return g,d,ze,rec,pc,m,dev,vol,meta
def sample_rows(d,rec):
    cand,ids=core.select_200(len(d.days));faces=load_face_rows();rows=[]
    for i in ids:
        day=str(d.days[i]);ev=[e for e in rec[i] if e[0] in (2,3)];f=dminus1_face(day,faces);r=core.roi_slices(d.x_edges,d.y_edges,f)
        rows.append({'sample_order':len(rows)+1,'day_index':int(i),'date':day,'history_start':str(d.days[i-9]),'history_end':str(d.days[i-1]),'target_interval':f'[{day} 00:00,{(date.fromisoformat(day)+timedelta(days=1)).isoformat()} 00:00) Asia/Shanghai','C':sum(e[4] for e in ev if e[0]==2),'D':sum(e[4] for e in ev if e[0]==3),'N':sum(e[4] for e in ev),'period':core.period(day),'D_minus_1_face_valid':f['valid'],'position_source_day':f['position_source_day'],'roi_available':r is not None,'roi_y0':r[0] if r else 'NA','roi_y1':r[1] if r else 'NA','roi_x0':r[2] if r else 'NA','roi_x1':r[3] if r else 'NA'})
    return cand,ids,rows
def key(d,ids):return {'task':'thesis_model_200day_atlas_v1','checkpoint_sha256':sha(CP),'protocol_sha256':protocol(d,'direct_xyz',42)['protocol_sha256'],'domain_sha256':sha(ROOT/'config/domain.json'),'source_sha256':d.metadata['source_sha256'],'sample_indices_sha256':hashlib.sha256(np.asarray(ids,np.int64).tobytes()).hexdigest()}
def infer(state,ids,rows,resume):
    g,d,ze,rec,pc,m,dev,vol,meta=state;CACHE.mkdir(parents=True,exist_ok=True);k=key(d,ids);kp=CACHE/'cache_key.json'
    if kp.exists() and json.loads(kp.read_text(encoding='utf8'))!=k:raise RuntimeError('缓存哈希不匹配')
    atomic(kp,k);done={int(p.stem.split('_')[-1]) for p in CACHE.glob('day_*.npz')} if resume else set();t=time.perf_counter();last=t;new=0;torch.cuda.reset_peak_memory_stats()
    for j in range(0,len(ids),8):
        todo=[(pos,int(i)) for pos,i in enumerate(ids[j:j+8],j) if pos not in done]
        if not todo:continue
        ii=[x[1] for x in todo]
        with torch.inference_mode(),torch.cuda.amp.autocast(True):
            x,a,z,y,h,r=xp.sequences(pc,ii);mu,lxy,lrz=m(x,a,z,h,r);mu,p=xp.dense_prob(mu,lxy,lrz)
        mus=mu.cpu().numpy();ps=p.cpu().numpy()
        for (pos,i),um,pp in zip(todo,mus,ps):
            lam,mu_cd=core.combine_cd(um,pp);rr=rows[pos];roi=None if not rr['roi_available'] else tuple(int(rr[x]) for x in ('roi_y0','roi_y1','roi_x0','roi_x1'))
            gp=core.projections(lam); rp=core.projections(lam,roi) if roi else {x:np.empty((0,0),np.float32) for x in ('XY','XZ','YZ')}
            ev=[e for e in d.events[i] if e[0] in (2,3)];prob=lam/max(mu_cd,1e-300);er=[]
            budgets={b:core.density_budget(prob,vol,b) for b in core.FIXED_BUDGETS}
            for e in ev:
                q=core.event_metrics(lam,mu_cd,e,ze,vol);q.update({'source_row':str(e[5]),'event_id':e[10],'true_level':'C' if e[0]==2 else 'D','x_m':e[6],'y_m':e[7],'z_m':e[8],'energy_j':e[9],'inside_R80':bool(roi and roi[0]<=e[2]<roi[1] and roi[2]<=e[3]<roi[3])})
                for b,mask in budgets.items():q[f'hit_{int(b)}m3']=float(mask[e[1],e[2],e[3]])
                er.append(q)
            np.savez_compressed(CACHE/f'day_{pos:03d}.npz',date=np.array(str(d.days[i])),day_index=i,mu=um.astype('f4'),global_XY=gp['XY'].astype('f4'),global_XZ=gp['XZ'].astype('f4'),global_YZ=gp['YZ'].astype('f4'),roi_XY=rp['XY'].astype('f4'),roi_XZ=rp['XZ'].astype('f4'),roi_YZ=rp['YZ'].astype('f4'),roi=np.array(roi if roi else [-1]*4),events_json=np.array(json.dumps(er,ensure_ascii=False)))
            new+=1
        now=time.perf_counter()
        if now-last>=30 or j+8>=len(ids):print('atlas inference',min(j+8,len(ids)),'/200',round(now-t,1),'s',flush=True);last=now
    return {'new_model_days':new,'inference_seconds':time.perf_counter()-t,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20}
def load_cache():return [np.load(CACHE/f'day_{i:03d}.npz',allow_pickle=False) for i in range(200)]
def diagnostics(d,ze,vol,rows,cache):
    daily=[];events=[]
    for r,q in zip(rows,cache):
        mu=np.asarray(q['mu'],float);mu_cd=float(mu[2]+mu[3]);roi=tuple(q['roi']);valid=roi[0]>=0;er=json.loads(str(q['events_json']))
        p_roi=float(np.asarray(q['roi_XY']).sum()/mu_cd) if valid and mu_cd>0 else 'NA';nroi=sum(x['inside_R80'] for x in er) if valid else 'NA'
        daily.append({**r,'mu_C':mu[2],'mu_D':mu[3],'mu_CD':mu_cd,'count_error_mu_minus_N':mu_cd-r['N'],'count_abs_error':abs(mu_cd-r['N']),'N_R80':nroi,'mu_R80':mu_cd*p_roi if valid else 'NA','p_R80':p_roi,'roi_count_error':mu_cd*p_roi-nroi if valid else 'NA','position_nll_sum':sum(x['nll'] for x in er) if er else 'NA','position_nll_per_event':np.mean([x['nll'] for x in er]) if er else 'NA','mean_peak_error_signed_m':np.mean([x['peak_error_signed_m'] for x in er]) if er else 'NA','mean_peak_abs_error_m':np.mean([abs(x['peak_error_signed_m']) for x in er]) if er else 'NA','mean_true_z_pm10_mass':np.mean([x['true_z_pm10_mass'] for x in er]) if er else 'NA',**{f'hits_{int(b)}m3':sum(x[f'hit_{int(b)}m3'] for x in er) if er else 'NA' for b in core.FIXED_BUDGETS}})
        events += [{**x,'date':r['date'],'period':r['period']} for x in er]
    return daily,events
def render(d,ze,rows,cache,layers):
    FIG.mkdir(parents=True,exist_ok=True);plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    idx=[];t=time.perf_counter()
    for pos,(r,q) in enumerate(zip(rows,cache)):
        arrays=[q['global_XY'],q['global_XZ'],q['global_YZ'],q['roi_XY'],q['roi_XZ'],q['roi_YZ']]; positive=np.concatenate([np.asarray(x).ravel() for x in arrays if x.size]);vmax=float(max(positive.max(),1e-12));lin=max(vmax/100,1e-12);norm=AsinhNorm(linear_width=lin,vmin=0,vmax=vmax)
        fig,axs=plt.subplots(2,3,figsize=(12,7.2),layout='constrained');roi=tuple(q['roi']);ev=json.loads(str(q['events_json']));
        ex=[d.x_edges,(d.x_edges if roi[0]<0 else d.x_edges[roi[2]:roi[3]+1])];ey=[d.y_edges,(d.y_edges if roi[0]<0 else d.y_edges[roi[0]:roi[1]+1])]
        for row in range(2):
            if row and roi[0]<0:
                for ax in axs[row]:ax.text(.5,.5,'D-1工作面位置NA',ha='center',va='center',transform=ax.transAxes);ax.set_axis_off()
                continue
            ims=[]
            ims.append(axs[row,0].pcolormesh(ex[row],ey[row],arrays[row*3],norm=norm,cmap='magma',shading='flat'))
            ims.append(axs[row,1].pcolormesh(ex[row],ze,arrays[row*3+1],norm=norm,cmap='magma',shading='flat'))
            ims.append(axs[row,2].pcolormesh(ey[row],ze,arrays[row*3+2],norm=norm,cmap='magma',shading='flat'))
            for L in layers:
                for ax in axs[row,1:]:ax.axhline(L['bottom_z_m'],c='cyan',lw=.25,alpha=.55)
            use=[e for e in ev if row==0 or e['inside_R80']]
            for e in use:
                marker='*' if e['true_level']=='D' else 'o';kw={'marker':marker,'s':28,'facecolors':'none','edgecolors':'lime','linewidths':.8}
                axs[row,0].scatter(e['x_m'],e['y_m'],**kw);axs[row,1].scatter(e['x_m'],e['z_m'],**kw);axs[row,2].scatter(e['y_m'],e['z_m'],**kw)
            axs[row,0].set(xlabel='X (m)',ylabel='Y (m)',title=('全域' if row==0 else 'R80三维ROI')+' XY')
            axs[row,1].set(xlabel='X (m)',ylabel='Z (m)',title=('全域' if row==0 else 'R80三维ROI')+' XZ')
            axs[row,2].set(xlabel='Y (m)',ylabel='Z (m)',title=('全域' if row==0 else 'R80三维ROI')+' YZ')
            if row==0 and roi[0]>=0:axs[0,0].plot([d.x_edges[roi[2]],d.x_edges[roi[3]],d.x_edges[roi[3]],d.x_edges[roi[2]],d.x_edges[roi[2]]],[d.y_edges[roi[0]],d.y_edges[roi[0]],d.y_edges[roi[1]],d.y_edges[roi[1]],d.y_edges[roi[0]]],c='cyan',lw=.7)
        fig.colorbar(ims[0],ax=axs,label='C+D预计次数/投影格（asinh显示，同图统一原值色标）',shrink=.72)
        fig.suptitle(f"{r['date']}｜{r['period']}｜实际 C/D/N={r['C']}/{r['D']}/{r['N']}｜μC/μD/μCD={q['mu'][2]:.3f}/{q['mu'][3]:.3f}/{q['mu'][2]+q['mu'][3]:.3f}\n目标日原始事件；170孔层界仅水平参照，Z绝对基准pending")
        path=FIG/f"{r['date']}.png";fig.savefig(path,dpi=180,facecolor='white');plt.close(fig);idx.append({'date':r['date'],'file':path.relative_to(OUT).as_posix(),'period':r['period'],'N':r['N'],'roi_available':r['roi_available'],'sha256':sha(path)})
        if (pos+1)%25==0:print('atlas render',pos+1,'/200',round(time.perf_counter()-t,1),'s',flush=True)
    return idx,time.perf_counter()-t
def sheets(rows):
    SHEETS.mkdir(parents=True,exist_ok=True);out=[]
    for year in sorted({r['date'][:4] for r in rows}):
        files=[FIG/f"{r['date']}.png" for r in rows if r['date'].startswith(year)];thumbs=[]
        for p in files:
            im=Image.open(p).convert('RGB');im.thumbnail((360,216));thumbs.append((p,im.copy()))
        cols=4;cw,ch=360,240;sheet=Image.new('RGB',(cols*cw,((len(thumbs)+cols-1)//cols)*ch),'white');dr=ImageDraw.Draw(sheet)
        for i,(p,im) in enumerate(thumbs):x=(i%cols)*cw;y=(i//cols)*ch;sheet.paste(im,(x,y));dr.text((x+4,y+218),p.stem,fill='black')
        p=SHEETS/f'{year}.jpg';sheet.save(p,quality=88);out.append({'year':year,'file':p.relative_to(OUT).as_posix(),'pages':1,'figures':len(files)})
    return out
def summaries(daily):
    out=[]
    for field in ('period','year'):
        groups=defaultdict(list)
        for r in daily:groups[r['period'] if field=='period' else r['date'][:4]].append(r)
        for name,q in groups.items():
            ev=[x for x in q if x['N']>0];rv=[x for x in q if x['roi_available']]
            out.append({'group_type':field,'group':name,'days':len(q),'nonempty_days':len(ev),'events':sum(x['N'] for x in q),'C':sum(x['C'] for x in q),'D':sum(x['D'] for x in q),'mean_count_error':np.mean([x['count_error_mu_minus_N'] for x in q]),'MAE_count':np.mean([x['count_abs_error'] for x in q]),'position_nll_per_event':sum(x['position_nll_sum'] for x in ev)/sum(x['N'] for x in ev) if ev else 'NA','mean_p_R80':np.mean([x['p_R80'] for x in rv]) if rv else 'NA','ROI_mass_deficit_mean_1_minus_p':np.mean([1-x['p_R80'] for x in rv]) if rv else 'NA','mean_peak_signed_error_m':np.average([x['mean_peak_error_signed_m'] for x in ev],weights=[x['N'] for x in ev]) if ev else 'NA','mean_peak_abs_error_m':np.average([x['mean_peak_abs_error_m'] for x in ev],weights=[x['N'] for x in ev]) if ev else 'NA','mean_true_z_pm10_mass':np.average([x['mean_true_z_pm10_mass'] for x in ev],weights=[x['N'] for x in ev]) if ev else 'NA'})
    return out
def finalize(state,cand,ids,rows,run):
    g,d,ze,rec,pc,m,dev,vol,meta=state;cache=load_cache();daily,events=diagnostics(d,ze,vol,rows,cache);layers=load_layers();idx,plotsec=render(d,ze,rows,cache,layers);sheet=sheets(rows);summary=summaries(daily)
    write_csv(OUT/'sample_dates.csv',rows);write_csv(OUT/'daily_diagnostics.csv',daily);write_csv(OUT/'event_diagnostics.csv',events);write_csv(OUT/'summary_by_period.csv',summary);write_csv(OUT/'figure_index.csv',idx);write_csv(OUT/'contact_sheet_index.csv',sheet)
    manifest={'path':str(CP.relative_to(ROOT)),'sha256':sha(CP),'model':'direct_xyz','seed':42,'selected_epoch':meta['selected_epoch'],'parameter_count':meta['parameter_count'],'architecture':'StructuredXYZModel: XY/XZ/YZ encoders + native mu + conditional height','protocol':meta['protocol'],'encoder3d_run':False};atomic(OUT/'model_manifest.json',manifest)
    atomic(OUT/'plot_config.json',{'layout':'2x3 global/3D-R80 ROI XY/XZ/YZ','quantity':'C+D expected count per projection cell','scale':'common within figure AsinhNorm; arrays unchanged','R80':core.R80,'geology':'170 borehole equivalent horizontal layer boundaries; not full-domain observed 3D surfaces','static_only':True})
    maxproj=max(abs(np.asarray(q[x]).sum()-(q['mu'][2]+q['mu'][3])) for q in cache for x in ('global_XY','global_XZ','global_YZ'))
    checks={'candidate_days':len(cand),'sample_days':len(ids),'unique_sample_days':len(set(ids)),'first_index':int(ids[0]),'last_index':int(ids[-1]),'sample_gap_indices':sorted(set(map(int,np.diff(ids)))),'figures':len(idx),'projection_mu_CD_max_abs_error':float(maxproj),'nonuniform_last_z_width_m':float(np.diff(ze)[-1]),'training_runs':0,'optimizer_updates':0,'model_days_total':200,'new_model_days':run['new_model_days'],'encoder3d_model_days':0,'event_identity_preserved':all(x['source_row'] for x in events),'empty_days_kept':sum(r['N']==0 for r in rows),'roi_missing_days_kept':sum(not r['roi_available'] for r in rows),'cache_cannot_restore_arbitrary_3D_queries':True};atomic(OUT/'numeric_checks.json',checks)
    runtime={**run,'plot_seconds':plotsec,'gpu':g,'torch':torch.__version__,'cuda':torch.version.cuda,'status':'completed_and_stopped'};atomic(OUT/'runtime.json',runtime);atomic(OUT/'completion.json',{**checks,**runtime,'old_results_modified':0,'weights_modified':False,'training':False})
    s_all=next(x for x in summary if x['group_type']=='period' and x['group']=='既有历史评价');text=f'''# 论文冻结主模型200日预测场图集与空间偏差诊断\n\n状态：`completed_and_stopped`。唯一模型为正式`direct_xyz_seed42.pt`（SHA `{sha(CP)}`，epoch {meta['selected_epoch']}）；训练0、optimizer更新0，encoder3d未运行。\n\n## 采样与图件\n\n从首个具备9日完整历史的目标日开始每5日形成{len(cand)}个候选，再按候选索引均匀取200个唯一日期，含首尾；间隔仅5/10日。保留空日，不按事件或图面选择。200张主图在`figures/`，分年浏览在`contact_sheets/`。全域与R80均先裁三维场再投影，三个投影质量守恒；图用同图统一原值asinh色标。\n\n## 诊断边界\n\n- 预测为`lambda_C+lambda_D`，不是概率平均；mu为冻结模型原生输出。目标为当天[D00:00,D+1 00:00)原始事件。\n- R80固定为D-1工作面训练期80%候选：后170m、前245m、低Y 0m、高Y 165m；不是物理边界。位置NA日保留。\n- `daily_diagnostics.csv`给出总量、ROI质量、非空日NLL、垂向峰偏差、真实Z±10m质量及固定预算命中；`event_diagnostics.csv`保留source_row/event_id。\n- 汇总证据见`summary_by_period.csv`。既有历史评价段：非空日{s_all['nonempty_days']}，位置NLL/事件={s_all['position_nll_per_event']:.4f}，平均R80质量={s_all['mean_p_R80']:.4f}，垂向峰有符号偏差={s_all['mean_peak_signed_error_m']:.2f}m，真实Z±10m质量={s_all['mean_true_z_pm10_mass']:.4f}。平面偏移以事件位置NLL和固定体积命中诊断；ROI质量不足以1-p(R80)诊断；过分弥散以小预算命中和事件概率诊断；垂向偏置以上述有符号峰差及±10m质量诊断。它们是单seed200日描述，不是全期正式性能或改善声明。\n\n## 限制\n\n2020—2021图是训练期回顾，2022是开发验证，2023以后是已查看的历史评价，不是未见独立测试。170孔层界仅等效水平参照；Z绝对基准、定位精度、监测完整性、未知地质和工作面历史可用时间仍pending。缓存只保存二维投影、mu和事件垂向诊断，不能恢复任意三维查询。\n''';(OUT/'README_中文.md').write_text(text,encoding='utf8')
    files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');ap.add_argument('--render-only',action='store_true');a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True);t=time.perf_counter();state=setup();g,d,ze,rec,pc,m,dev,vol,meta=state;cand,ids,rows=sample_rows(d,rec)
    if a.render_only:
        if len(list(CACHE.glob('day_*.npz')))!=200:raise RuntimeError('render-only缺少200缓存')
        run={'new_model_days':0,'inference_seconds':0.,'peak_allocated_MiB':0.,'peak_reserved_MiB':0.,'mode':'render-only'}
    else:run=infer(state,ids,rows,a.resume);run['mode']='resume' if a.resume else 'fresh'
    finalize(state,cand,ids,rows,run);print(json.dumps({'status':'completed_and_stopped','days':200,'figures':200,'new_model_days':run['new_model_days'],'seconds':time.perf_counter()-t},ensure_ascii=False),flush=True)
if __name__=='__main__':main()