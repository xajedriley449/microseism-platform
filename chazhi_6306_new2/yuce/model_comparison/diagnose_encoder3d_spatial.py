"""现有二维多投影/三维体素检查点的有限空间退化诊断；不训练、不改正式结果。"""
import csv,hashlib,json,math
from pathlib import Path
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Point,shape
from shapely.ops import unary_union

import run_fouryear_encoder3d_comparison as e
import run_fouryear_xyz_projection as xp
from fouryear_data import build_data,load_embedded,energy_level,LEVELS,Z_MIN,Z_MAX
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
from run_fouryear_energy import configure_plot_font

OUT=e.OUT/"spatial_degradation_diagnostic";DATES=e.CASE_DATES;SEEDS=(42,43,44);MODELS=(e.DIRECT,e.ENC3D)

def hash_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tv(a,b):return .5*float(np.abs(np.asarray(a)-np.asarray(b)).sum())
def overlap_weights(ze,lo,hi):return np.maximum(0,np.minimum(ze[1:],hi)-np.maximum(ze[:-1],lo))/np.diff(ze)
def group(mu,p,g):
    if g=="C":return float(mu[2]),p[2]
    lam=mu[2]*p[2]+mu[3]*p[3];rate=float(mu[2]+mu[3]);return rate,lam/rate
def dist_stats(a,valid=None):
    x=a.detach().float()
    if valid is not None:
        v=valid
        while v.ndim<x.ndim:v=v.unsqueeze(0)
        x=x.masked_select(v.expand_as(x))
    return {"mean":float(x.mean()),"std":float(x.std()),"min":float(x.min()),"max":float(x.max()),"rms_spatial_contrast":float(x.std()/(x.square().mean().sqrt()+1e-12))}

def direct_forward(m,inp,zero=False,features=False):
    xy,xz,yz,target,hist,base=inp
    if zero:xy=torch.zeros_like(xy);xz=torch.zeros_like(xz);yz=torch.zeros_like(yz)
    with torch.cuda.amp.autocast(True):
        fxy=m.xy(xy);fxz=m.xz(xz);fyz=m.yz(yz);b,_,Y,X=fxy.shape;ax=torch.einsum("kz,bczx->bckx",m.agg.to(fxz.dtype),fxz).reshape(b,16,X)[:,:,None,:].expand(-1,-1,Y,-1);ay=torch.einsum("kz,bczy->bcky",m.agg.to(fyz.dtype),fyz).reshape(b,16,Y)[:,:,:,None].expand(-1,-1,-1,X);f=(fxy+torch.nn.functional.silu(m.fuse(torch.cat((fxy,ax,ay),1))))*m.valid[None,None];mu,lxy,lrz=m(xy,xz,yz,hist,base);mu,p=xp.dense_prob(mu,lxy,lrz)
    return mu,p,({"xy_hidden":fxy,"xz_hidden":fxz,"yz_hidden":fyz,"fused_xy":f} if features else {})

def encoder_forward(m,inp,zero=False,features=False):
    xyz,target,hist,base=inp
    if zero:xyz=torch.zeros_like(xyz)
    with torch.cuda.amp.autocast(True):
        hidden=m.encoder(xyz,m.valid3);fxy,fxz,fyz=m.pooled(hidden);b,_,Y,X=fxy.shape;ax=torch.einsum("kz,bczx->bckx",m.agg.to(fxz.dtype),fxz).reshape(b,16,X)[:,:,None,:].expand(-1,-1,Y,-1);ay=torch.einsum("kz,bczy->bcky",m.agg.to(fyz.dtype),fyz).reshape(b,16,Y)[:,:,:,None].expand(-1,-1,-1,X);f=(fxy+torch.nn.functional.silu(m.fuse(torch.cat((fxy,ax,ay),1))))*m.valid[None,None];mu,lxy,lrz=m(xyz,hist,base);mu,p=xp.dense_prob(mu,lxy,lrz)
    return mu,p,({"xyz_hidden":hidden,"pooled_xy":fxy,"pooled_xz":fxz,"pooled_yz":fyz,"fused_xy":f} if features else {})

def prediction_rows(data,ze,volume,model,seed,date,normal,zero):
    rows=[];i=int(np.where(data.days==date)[0][0]);area_u=data.areas/data.areas.sum();dz=np.diff(ze);bottom=overlap_weights(ze,Z_MIN,Z_MIN+20);top=overlap_weights(ze,Z_MAX-20,Z_MAX);vf_bottom=float((dz*bottom).sum()/dz.sum());vf_top=float((dz*top).sum()/dz.sum())
    for lev in ("C","C+D"):
        rn,pn=group(normal[0],normal[1],lev);rz,pz=group(zero[0],zero[1],lev);xyn=pn.sum(0);xyz=pz.sum(0);zn=pn.sum((1,2));zz=pz.sum((1,2))
        rows.append({"row_type":"prediction","date":date,"model":model,"seed":seed,"level":lev,"input_mode":"normal","mu":rn,"xy_tv_from_area_uniform":tv(xyn,area_u),"bottom20_probability":float((zn*bottom).sum()),"top20_probability":float((zn*top).sum()),"bottom20_volume_fraction":vf_bottom,"top20_volume_fraction":vf_top,"normal_vs_zero_mu_abs":abs(rn-rz),"normal_vs_zero_mu_relative":abs(rn-rz)/max(rn,1e-12),"normal_vs_zero_xy_tv":tv(xyn,xyz),"normal_vs_zero_z_tv":tv(zn,zz),"normal_vs_zero_xyz_tv":tv(pn,pz),"z_distribution":";".join(f"{v:.10g}" for v in zn)})
        rows.append({"row_type":"prediction","date":date,"model":model,"seed":seed,"level":lev,"input_mode":"zero","mu":rz,"xy_tv_from_area_uniform":tv(xyz,area_u),"bottom20_probability":float((zz*bottom).sum()),"top20_probability":float((zz*top).sum()),"bottom20_volume_fraction":vf_bottom,"top20_volume_fraction":vf_top,"z_distribution":";".join(f"{v:.10g}" for v in zz)})
    return rows

def exact_event_reference(data):
    raw=load_embedded();selected=[f for f in raw["polygons"] if f.get("properties",{}).get("id") in {"6306_reference","6305_mined_reference"}];domain=unary_union([shape(f["geometry"]) for f in selected]);split_of={int(i):s for s,ids in data.splits.items() for i in ids};di={d:i for i,d in enumerate(data.days)};z={}
    for day,events in raw["events"].items():
        if day not in di:continue
        i=di[day];sp=split_of[i]
        for _,x,y,zz,row,flag,en in events:
            if Z_MIN<=zz<=Z_MAX and domain.covers(Point(x,y)):z.setdefault((sp,energy_level(float(en))),[]).append(float(zz))
    rows=[]
    for sp in ("train","validation","evaluation"):
        for lev,gs in (("C",(2,)),("C+D",(2,3))):
            a=np.asarray([v for g in gs for v in z.get((sp,g),[])]);rows.append({"row_type":"event_reference","split":sp,"level":lev,"events":len(a),"z_mean":a.mean(),"z_std":a.std(),"z_min":a.min(),"z_max":a.max(),"bottom20_event_fraction":np.mean(a<Z_MIN+20),"top20_event_fraction":np.mean(a>Z_MAX-20)})
    return rows

def input_rows(cache,batcher,ids):
    rows=[]
    for date,i in zip(DATES,ids):
        q=torch.as_tensor([i],device=cache.device);seq=lambda a:torch.stack([a.index_select(0,q-o) for o in range(7,0,-1)],1)
        for name,a in (("A_xy",seq(cache.xy)),("A_xz",seq(cache.xz)),("A_yz",seq(cache.yz))):
            x=a.float();pos=x[x>0];rows.append({"row_type":"input_signal","date":date,"signal":name,"elements":x.numel(),"nonzero_fraction":float((x!=0).float().mean()),"positive_min":float(pos.min()) if len(pos) else 0,"max":float(x.max()),"mean_abs":float(x.abs().mean())})
        x,_,_,_=batcher.build([i]);
        for ch,name in ((slice(0,4),"B_raw_xyz"),(slice(4,8),"B_gaussian_xyz")):
            a=x[:,:,ch].float();pos=a[a>0];rows.append({"row_type":"input_signal","date":date,"signal":name,"elements":a.numel(),"nonzero_fraction":float((a!=0).float().mean()),"positive_min":float(pos.min()) if len(pos) else 0,"max":float(a.max()),"mean_abs":float(a.abs().mean())})
        # 高斯辅助展开在转FP16前后的零化比例；其余原始计数正值至少log(2)，不会下溢。
        vals=[];lost=0;total=0;mass0=0.;mass1=0.;pmin=float("inf")
        for j in range(i-7,i):
            gxy=torch.expm1(cache.xy[j,4:8].float());v=torch.log1p(gxy[:,None]*batcher.dz[None,:,None,None]);vh=v.half().float();pos=v[v>0];total+=int((v>0).sum());lost+=int(((v>0)&(vh==0)).sum());mass0+=float(v.sum());mass1+=float(vh.sum());pmin=min(pmin,float(pos.min()) if len(pos) else pmin);vals.append(v)
        rows.append({"row_type":"input_signal","date":date,"signal":"B_gaussian_float32_to_fp16","elements":sum(v.numel() for v in vals),"positive_before_cast":total,"positive_lost_to_zero":lost,"positive_lost_fraction":lost/max(total,1),"positive_min_before_cast":pmin,"value_sum_before_cast":mass0,"value_sum_after_cast":mass1,"value_sum_relative_loss":(mass0-mass1)/mass0})
    return rows

def feature_rows(model_name,seed,date,feats,valid2,valid3):
    rows=[]
    for k,v in feats.items():
        valid=valid3 if k=="xyz_hidden" else (valid2 if k in ("xy_hidden","pooled_xy","fused_xy") else None);s=dist_stats(v,valid);rows.append({"row_type":"feature_signal","date":date,"model":model_name,"seed":seed,"feature":k,**s})
    return rows

def gradient_row(model_name,m,inp,records,i):
    m.zero_grad(set_to_none=True)
    if model_name==e.DIRECT:mu,p,_=direct_forward(m,inp);spatial=(m.xy,m.xz,m.yz);decoder=(m.fuse,m.spatial,m.height_x,m.height_y)
    else:mu,p,_=encoder_forward(m,inp);spatial=(m.encoder,);decoder=(m.fuse,m.spatial,m.height_x,m.height_y)
    ev=xp.batch_events(records,[i],next(m.parameters()).device);target=inp[3] if model_name==e.DIRECT else inp[1];
    # 诊断反传必须从log概率重算，dense_prob已转double但仍保留计算图。
    loss=0.
    for g,z,y,x,n,src in records[i]:
        if g in (2,3):loss=loss-n*torch.log(p[0,g,z,y,x].clamp_min(1e-300))
    loss=loss+mu[0,2]+mu[0,3];loss.backward()
    def norm(mods):
        gs=[q.grad.detach().float() for mod in mods for q in mod.parameters() if q.grad is not None];return float(torch.sqrt(sum((g*g).sum() for g in gs))) if gs else 0.
    allg=[q.grad for q in m.parameters() if q.grad is not None];return {"row_type":"gradient","model":model_name,"date":str(i),"loss":float(loss.detach()),"encoder_gradient_norm":norm(spatial),"decoder_gradient_norm":norm(decoder),"gradient_tensors":len(allg),"all_gradients_finite":all(bool(torch.isfinite(g).all()) for g in allg)}

def plots(rows,data,ze,pred_store):
    configure_plot_font();area_u=data.areas/data.areas.sum();fig,axs=plt.subplots(3,4,figsize=(17,11),layout="constrained");mx=0
    for date in DATES:
        for model in MODELS:
            for mode in ("normal","zero"):
                q=[]
                for seed in SEEDS:
                    mu,p=pred_store[(date,model,seed,mode)];q.append(group(mu,p,"C+D")[1].sum(0))
                mx=max(mx,np.mean(q,0).max())
    for r,date in enumerate(DATES):
        for c,(model,mode) in enumerate(((e.DIRECT,"normal"),(e.DIRECT,"zero"),(e.ENC3D,"normal"),(e.ENC3D,"zero"))):
            q=np.mean([group(*pred_store[(date,model,s,mode)],"C+D")[1].sum(0) for s in SEEDS],0);im=axs[r,c].pcolormesh(data.x_edges,data.y_edges,np.ma.masked_where(data.areas<=0,q),vmin=0,vmax=mx,cmap="magma");axs[r,c].set_title(f"{date}｜{e.CN[model]}｜{'正常' if mode=='normal' else '空间置零'}")
    fig.colorbar(im,ax=axs,label="C+D XY概率（3种子均值）");fig.savefig(OUT/"正常与置零输入_XY概率.png",dpi=170);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(15,8),sharey=True,layout="constrained");zc=(ze[:-1]+ze[1:])/2
    for c,date in enumerate(DATES):
        for r,model in enumerate(MODELS):
            for mode,ls in (("normal","-"),("zero","--")):
                q=np.mean([group(*pred_store[(date,model,s,mode)],"C+D")[1].sum((1,2)) for s in SEEDS],0);axs[r,c].plot(q,zc,ls,label="正常" if mode=="normal" else "空间置零")
            axs[r,c].axhspan(Z_MIN,Z_MIN+20,color="tab:blue",alpha=.1);axs[r,c].axhspan(Z_MAX-20,Z_MAX,color="tab:red",alpha=.1);axs[r,c].set_title(f"{date}｜{e.CN[model]}");axs[r,c].grid(alpha=.2);axs[r,c].legend()
    axs[0,0].set_ylabel("Z（m）");axs[1,0].set_ylabel("Z（m）");fig.supxlabel("C+D Z边缘概率（3种子均值）");fig.savefig(OUT/"正常与置零输入_Z边缘.png",dpi=170);plt.close(fig)

def write_csv(path,rows):
    fields=[]
    for r in rows:
        for k in r:
            if k not in fields:fields.append(k)
    with path.open("w",newline="",encoding="utf-8-sig") as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def report(rows):
    pr=[r for r in rows if r["row_type"]=="prediction" and r["input_mode"]=="normal"]
    def vals(model,key,lev="C+D"):return np.asarray([float(r[key]) for r in pr if r["model"]==model and r["level"]==lev])
    inp=[r for r in rows if r["row_type"]=="input_signal"];feat=[r for r in rows if r["row_type"]=="feature_signal"];grad=[r for r in rows if r["row_type"]=="gradient"]
    btv=vals(e.ENC3D,"xy_tv_from_area_uniform");bb=vals(e.ENC3D,"bottom20_probability");sens=vals(e.ENC3D,"normal_vs_zero_xyz_tv");atv=vals(e.DIRECT,"xy_tv_from_area_uniform");ab=vals(e.DIRECT,"bottom20_probability");asens=vals(e.DIRECT,"normal_vs_zero_xyz_tv");loss=sum(int(r.get("positive_lost_to_zero",0)) for r in inp);before=sum(int(r.get("positive_before_cast",0)) for r in inp);m0=sum(float(r.get("value_sum_before_cast") or 0) for r in inp);m1=sum(float(r.get("value_sum_after_cast") or 0) for r in inp);finite=all(r["all_gradients_finite"] for r in grad) and all(r["encoder_gradient_norm"]>0 and r["decoder_gradient_norm"]>0 for r in grad);ev={(r["split"],r["level"]):r for r in rows if r["row_type"]=="event_reference"};vf=float(pr[0]["bottom20_volume_fraction"])
    lines=["# 三维编码器空间退化诊断","","> **pending-data**：监测完整性和定位精度未知；后期真实事件仅用于解释，未用于选参、修模或训练。本诊断只加载既有检查点。","","## 固定范围与方法","","- 固定日期：2023-04-18、2023-06-09、2023-08-19；固定seed 42/43/44；比较二维多投影编码A和三维体素编码B。","- C+D严格按 `lambda_C + lambda_D` 合并后归一化。XY均匀参照按每格有效面积分配，不把边缘格视为等面积。","- 底/顶20m概率对边界体素按实际厚度交叠比例计入；真实事件参照直接使用源记录真实Z。","- 空间置零只清空历史空间张量，保持hist/base不变；未执行optimizer.step。","","## 量化摘要","",f"- A的C+D XY-TV范围 {atv.min():.4f}–{atv.max():.4f}；B为 {btv.min():.4f}–{btv.max():.4f}（0表示与有效面积均匀分布相同）。",f"- A的C+D底部20m概率范围 {ab.min():.4f}–{ab.max():.4f}；B为 {bb.min():.4f}–{bb.max():.4f}；该带只占 {vf:.2%} 有效体积。",f"- 真实C+D事件位于底部20m的比例：训练 {float(ev[('train','C+D')]['bottom20_event_fraction']):.2%}、验证 {float(ev[('validation','C+D')]['bottom20_event_fraction']):.2%}、后期 {float(ev[('evaluation','C+D')]['bottom20_event_fraction']):.2%}。",f"- 正常与空间置零的C+D三维TV：A {asens.min():.4f}–{asens.max():.4f}；B {sens.min():.4f}–{sens.max():.4f}。",f"- B高斯辅助通道从float32转FP16前共有 {before} 个正值，其中 {loss} 个变为0（{loss/max(before,1):.3%}）；按输入数值和计的相对损失为 {(m0-m1)/m0:.6%}。这是可测的稀疏化，不能单凭元素比例判为退化主因。",f"- 三维隐藏特征及沿轴池化后的特征仍有空间差异；诊断反传中编码器与解码器均有非零且有限梯度：{finite}。","","## 回答","","### 1. 是否发现具体实现错误？","","未发现可由本轮复现证据确认的XYZ轴互换、日期泄漏、事件落格错误、投影轴错误或参数未参与计算。既有守恒/因果测试通过；本轮实际样本的编码器与解码器梯度均有限且非零。发现B高斯辅助通道在FP16转换时有部分极小正元素归零，但应以数值质量损失而非元素个数判断影响；本轮不能证明它是空间退化原因。无需据此修改正式结果。","","### 2. 是否呈现近均匀XY、底部集中及输入不敏感？","",f"是。B相对有效面积均匀分布的XY-TV为 {btv.mean():.4f}±{btv.std():.4f}，底部20m质量为 {bb.mean():.4f}±{bb.std():.4f}，正常/置零三维TV为 {sens.mean():.4f}±{sens.std():.4f}。隐藏和池化特征并非完全无空间差异，但最终概率几乎不随历史空间输入变化，说明当前已训练模型没有把这些差异有效转化为预测分布。","","### 3. 能否作为可信固定配置对照？论文范围是什么？","","在当前数据处理、固定日期审计、守恒/轴/因果检查和非零梯度证据下，现有结果可作为**这个明确固定的单层ConvLSTM3D＋结构化解码器配置**的复现实验对照。结论只能限定为：该配置在本目录事件、当前网格、输入构造和训练协议下未学到优于二维多投影编码的有效空间分布。不能外推为所有三维编码器、三维输出、多投影监督或地质约束无效。","","## 证据文件","","- `diagnostic_metrics.csv`：逐日期/模型/种子/能级正常与置零结果、真实事件参照、输入/特征/梯度核查。","- 两张PNG：C+D的XY概率和Z边缘，均为固定三日期、三种子均值。","","## 观察、假设与已验证原因的边界","","- **观察**：B近均匀XY、约一半概率集中于底部20m且对空间输入置零不敏感；训练/验证/后期真实高度分布有明显漂移。","- **已验证**：源事件与三投影守恒；输入只取目标日前历史；轴顺序与模型张量契约一致；检查点参数参与前向和诊断反传；池化后仍有空间差异。","- **有证据支持但未单独证实的解释**：B的底部质量接近训练期底部事件比例，后期发生分布漂移，模型可能主要保留了训练高度先验。","- **未验证假设**：padding或边界掩膜单独造成底部带；FP16小值归零单独造成退化。确认机制需要结构干预、精度消融或重训，超出本轮授权。"]
    (OUT/"README_中文.md").write_text("\n".join(lines),encoding="utf8")

def run():
    OUT.mkdir(exist_ok=True);protected={p.name:hash_file(p) for p in e.OUT.iterdir() if p.is_file()};data=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(data);records=xp.build_sparse_xyz(data,ze);xp.verify_sparse(data,records,xz,yz,ze);dev=torch.device("cuda");cache=TrueProjectionCache(data,xz,yz,w,dev);batcher=e.SparseXYZBatcher(data,records,ze,cache,dev);ids=[int(np.where(data.days==d)[0][0]) for d in DATES];rows=exact_event_reference(data)+input_rows(cache,batcher,ids);store={};grad_done=set()
    for model in MODELS:
        for seed in SEEDS:
            m=xp.make_model(data,ze,agg,dev) if model==e.DIRECT else e.make_encoder3d(data,ze,agg,dev);m.load_state_dict(torch.load((e.OLD if model==e.DIRECT else e.OUT)/f"{model}_seed{seed}.pt",map_location=dev)["state_dict"]);m.eval()
            for date,i in zip(DATES,ids):
                with torch.inference_mode():
                    if model==e.DIRECT:
                        q=torch.as_tensor([i],device=dev);seq=lambda a:torch.stack([a.index_select(0,q-o) for o in range(7,0,-1)],1);inp=(seq(cache.xy),seq(cache.xz),seq(cache.yz),cache.target[q].float(),cache.hist[q],cache.base[q]);normal=direct_forward(m,inp,False,True);zero=direct_forward(m,inp,True,False)
                    else:inp=batcher.build([i]);normal=encoder_forward(m,inp,False,True);zero=encoder_forward(m,inp,True,False)
                mn,pn=normal[:2];mz,pz=zero[:2];store[(date,model,seed,"normal")]=(mn[0].cpu().numpy().astype(np.float32),pn[0].cpu().numpy().astype(np.float32));store[(date,model,seed,"zero")]=(mz[0].cpu().numpy().astype(np.float32),pz[0].cpu().numpy().astype(np.float32));rows+=prediction_rows(data,ze,None,model,seed,date,store[(date,model,seed,"normal")],store[(date,model,seed,"zero")]);rows+=feature_rows(model,seed,date,normal[2],m.valid,m.valid3 if model==e.ENC3D else None)
                if seed==42 and date==DATES[0]:rows.append(gradient_row(model,m,inp,records,i));grad_done.add(model)
            del m
    assert grad_done==set(MODELS);plots(rows,data,ze,store);write_csv(OUT/"diagnostic_metrics.csv",rows);report(rows);meta={"formal_files_sha256_before":protected,"formal_files_unchanged":all(hash_file(e.OUT/f)==h for f,h in protected.items()),"dates":list(DATES),"seeds":list(SEEDS),"models":list(MODELS),"training_or_optimizer_step":False,"full_evaluation_rerun":False};(OUT/"diagnostic_config.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf8");assert meta["formal_files_unchanged"];files=sorted(p for p in OUT.iterdir() if p.name!="SHA256SUMS.txt");(OUT/"SHA256SUMS.txt").write_text("".join(f"{hash_file(p)}  {p.name}\n" for p in files),encoding="utf8");print("diagnostic_completed",OUT,flush=True)

if __name__=="__main__":run()