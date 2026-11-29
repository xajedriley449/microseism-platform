"""暂停训练后的静态域/掩膜/实际模型输入输出核查。"""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei","DejaVu Sans"];plt.rcParams["axes.unicode_minus"]=False
from shapely.geometry import Point,shape,box
from shapely.ops import unary_union
from domain_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
import run_fouryear_xyz_projection as xp
from checkpoint_io import protocol,load
import run_fouryear_encoder3d_comparison as e3
from fouryear_data import count_history_features,prior_recent_rate,LEVELS

OUT=ROOT/"results/rect5m_xyz_main/mask_audit";OUT.mkdir(parents=True,exist_ok=True)
def polygons():
    q=json.loads((ROOT/"data/reference/engineering_polygons.geojson").read_text(encoding="utf8"));fs=[f for f in q["features"] if f.get("properties",{}).get("id") in {"6306_reference","6305_mined_reference"}];return fs,unary_union([shape(f["geometry"]) for f in fs])
def line_refs(ax,fs,xy=True):
    if not xy:return
    for f in fs:
        a=np.asarray(f["geometry"]["coordinates"][0]);ax.plot(a[:,0],a[:,1],color="deepskyblue",lw=.55,alpha=.9,label="工程轮廓参考（不参与模型）")
def labels(ax,x,y):ax.set_xlabel(x);ax.set_ylabel(y);ax.grid(alpha=.12)
def main():
    data=build_data();fs,old=polygons();ev=[q for day in data.events for q in day];rest=[q for q in ev if not old.covers(Point(q[6],q[7]))];assert len(ev)==13332 and len(rest)==554,(len(ev),len(rest))
    # 1) 三投影展示完整事件与恢复事件。
    fig,axs=plt.subplots(1,3,figsize=(18,5.4),layout="constrained");allx=np.array([[q[6],q[7],q[8]] for q in ev]);rr=np.array([[q[6],q[7],q[8]] for q in rest])
    for ax,(i,j),xl,yl,title in zip(axs,((0,1),(0,2),(1,2)),("X坐标（m）","X坐标（m）","Y坐标（m）"),("Y坐标（m）","Z目录坐标（m）","Z目录坐标（m）"),("XY","XZ","YZ")):
        ax.scatter(allx[:,i],allx[:,j],s=2,c="0.55",alpha=.28,rasterized=True,label="全部域内事件 13332");ax.scatter(rr[:,i],rr[:,j],s=8,c="crimson",alpha=.72,rasterized=True,label="恢复事件 554");labels(ax,xl,yl);ax.set_title(f"{title}投影")
    line_refs(axs[0],fs);axs[0].set_xlim(data.x_edges[[0,-1]]);axs[0].set_ylim(data.y_edges[[0,-1]]);axs[1].set_xlim(data.x_edges[[0,-1]]);axs[1].set_ylim(data.z_edges[[0,-1]]);axs[2].set_xlim(data.y_edges[[0,-1]]);axs[2].set_ylim(data.z_edges[[0,-1]]);axs[0].legend(fontsize=8);fig.suptitle("完整矩形研究域与全部原始事件｜红色为旧工作面多边形错误排除、现已恢复的554条\n蓝色细线仅为工程参考，不参与筛选、归一或遮挡");fig.savefig(OUT/"01_完整矩形域与恢复554事件.png",dpi=190);plt.close(fig)
    # 先强协议加载全部已完成检查点，并逐项核对实际几何buffer。
    xz,yz,ze,th,w,cuts,agg,_=build_projections(data);rec=xp.build_sparse_xyz(data,ze);dev=torch.device("cuda");cache=TrueProjectionCache(data,xz,yz,w,dev);geometry=[];models={}
    for name,seeds in (("direct_xyz",(42,43,44)),("encoder3d_xyz",(42,))):
        for seed in seeds:
            m=xp.make_model(data,ze,agg,dev) if name=="direct_xyz" else e3.make_encoder3d(data,ze,agg,dev,seed);cp=ROOT/f"results/rect5m_xyz_main/{name}_seed{seed}.pt";q=load(cp,m,protocol(data,name,seed),dev);valid=m.valid.detach().cpu().numpy();r={"checkpoint":cp.name,"model":name,"seed":seed,"selected_epoch":q["selected_epoch"],"xy_valid_cells":int(valid.sum()),"xy_total_cells":int(valid.size),"xy_all_valid":bool(valid.all()),"log_area_matches_25m2":bool(np.allclose(m.log_area.detach().cpu().numpy(),np.log(25.))),"log_thickness_matches_edges":bool(np.allclose(m.log_thickness.detach().cpu().numpy(),np.log(np.diff(ze))))}
            if name=="direct_xyz":r.update({"xz_axis_all_valid":bool(m.xz.valid.detach().cpu().numpy().all()),"yz_axis_all_valid":bool(m.yz.valid.detach().cpu().numpy().all())})
            else:r.update({"valid3_all_valid":bool(m.valid3.detach().cpu().numpy().all()),"valid3_cells":int(m.valid3.sum()),"valid3_total_cells":int(m.valid3.numel())})
            assert all(v for k,v in r.items() if k.endswith("valid") or k.endswith("25m2") or k.endswith("edges"));geometry.append(r);models[(name,seed)]=m
    (OUT/"checkpoint_geometry_buffers.json").write_text(json.dumps(geometry,ensure_ascii=False,indent=2),encoding="utf8")
    # 2) 旧多边形与每格精确相交面积比例 vs 加载后direct seed42实际buffer。
    xc=(data.x_edges[:-1]+data.x_edges[1:])/2;yc=(data.y_edges[:-1]+data.y_edges[1:])/2;zc=(data.z_edges[:-1]+data.z_edges[1:])/2
    oldxy=np.array([[old.intersection(box(data.x_edges[ix],data.y_edges[iy],data.x_edges[ix+1],data.y_edges[iy+1])).area/25. for ix in range(len(xc))] for iy in range(len(yc))]);loaded=models[("direct_xyz",42)];newxy=loaded.valid.detach().cpu().numpy().astype(float);oldx=(oldxy>0).any(0);oldy=(oldxy>0).any(1);newx=loaded.xz.valid.detach().cpu().numpy().astype(float);newy=loaded.yz.valid.detach().cpu().numpy().astype(float)
    mats=((oldxy,newxy),(np.broadcast_to(oldx,(len(zc),len(xc))),np.broadcast_to(newx,(len(zc),len(xc)))),(np.broadcast_to(oldy,(len(zc),len(yc))),np.broadcast_to(newy,(len(zc),len(yc)))))
    fig,axs=plt.subplots(2,3,figsize=(18,9),layout="constrained")
    for c,(pair,xe,ye,title) in enumerate(zip(mats,(data.x_edges,data.x_edges,data.y_edges),(data.y_edges,data.z_edges,data.z_edges),("XY有效域","XZ有效域","YZ有效域"))):
        for r,m in enumerate(pair):im=axs[r,c].pcolormesh(xe,ye,m,cmap="gray",vmin=0,vmax=1,shading="flat");labels(axs[r,c],"X坐标（m）" if c<2 else "Y坐标（m）","Y坐标（m）" if c==0 else "Z目录坐标（m）");axs[r,c].set_title(("原旧域｜" if r==0 else "加载后模型buffer｜")+title);fig.colorbar(im,ax=axs[r,c],label="有效比例：黑=0，白=1")
        if c==0:
            line_refs(axs[0,c],fs);line_refs(axs[1,c],fs);axs[0,c].axhspan(265,275,color="red",alpha=.25,label="原Y=265–275m空白带");axs[1,c].axhspan(265,275,facecolor="none",edgecolor="red",hatch="///",lw=.7,label="该带现为有效域");axs[0,c].legend(fontsize=7);axs[1,c].legend(fontsize=7)
        if c==2:
            axs[0,c].axvspan(265,275,color="red",alpha=.25);axs[1,c].axvspan(265,275,facecolor="none",edgecolor="red",hatch="///",lw=.7)
    fig.suptitle("旧工程多边形域 vs 强协议加载后direct_xyz seed42实际几何buffer\n旧XY为每个5m格与旧多边形并集的精确相交面积比例；XZ/YZ为其轴向投影；黑=0、白=1");fig.savefig(OUT/"02_旧掩膜与实际模型三投影有效域.png",dpi=190);plt.close(fig)
    # 3) 实际网络输入、标签和预测。第一排仅为可读的前9日原始累计概览。
    model=models[("direct_xyz",42)];q=load(ROOT/"results/rect5m_xyz_main/direct_xyz_seed42.pt",model,protocol(data,"direct_xyz",42),dev);model.eval();day="2023-06-09";i=int(np.where(data.days==day)[0][0]);ids=[i]
    with torch.inference_mode(),torch.cuda.amp.autocast(True):xx,aa,zz,target,hist,base=xp.sequences(cache,ids);mu,lxy,lrz=model(xx,aa,zz,hist,base);mu,p=xp.dense_prob(mu,lxy,lrz)
    pred=(mu.double()[:,:,None,None,None]*p).sum(1)[0].cpu().numpy();inp3=np.zeros_like(pred)
    for j in range(i-9,i):
        for g,z,y,x,n,src in rec[j]:inp3[z,y,x]+=n
    # 最新实际送入网络的代表帧：t-3..t-1、C级、原始计数通道；XY/XZ/YZ均为log1p变换后张量。
    frame=np.zeros_like(pred)
    for j in range(i-3,i):
        for g,z,y,x,n,src in rec[j]:
            if g==2:frame[z,y,x]+=n
    frame=np.log1p(frame);lab=xp.dense_day(rec,i,(4,len(ze)-1,len(data.y_edges)-1,len(data.x_edges)-1)).sum(0);sets=(inp3,frame,lab);names=(f"前9日原始累计概览（{data.days[i-9]}至{data.days[i-1]}）",f"实际输入代表帧：C级、{data.days[i-3]}至{data.days[i-1]}三日累计log1p",f"目标日{day}原始标签计数")
    vmax=[max(float(s.sum(0).max()) for s in sets),max(float(s.sum(1).max()) for s in sets),max(float(s.sum(2).max()) for s in sets)]
    fig,axs=plt.subplots(3,3,figsize=(18,13),layout="constrained")
    for r,(s,nm) in enumerate(zip(sets,names)):
        pro=(s.sum(0),s.sum(1),s.sum(2))
        for c,(m,xe,ye,title) in enumerate(zip(pro,(data.x_edges,data.x_edges,data.y_edges),(data.y_edges,ze,ze),("XY","XZ","YZ"))):
            im=axs[r,c].pcolormesh(xe,ye,m,cmap="magma",vmin=0,vmax=vmax[c],shading="flat");labels(axs[r,c],"X坐标（m）" if c<2 else "Y坐标（m）","Y坐标（m）" if c==0 else "Z目录坐标（m）");axs[r,c].set_title(f"{nm}｜{title}");fig.colorbar(im,ax=axs[r,c],label="log1p(计数)" if r==1 else "事件计数")
            if c==0:line_refs(axs[r,c],fs);axs[r,c].axhspan(265,275,facecolor="none",edgecolor="cyan",hatch="///",lw=.6)
    assert newxy.all() and newxy.shape==data.areas.shape
    fig.suptitle(f"direct_xyz seed42实际数据链｜青色斜线仅标原空白带位置\n第一排是原始累计概览，不等同网络单帧；第二排明确展示实际输入的代表性三日原始计数log1p通道");fig.savefig(OUT/"03_实际输入帧与原始标签三投影.png",dpi=190);plt.close(fig)
    # 4) 预测使用自身数值范围的独立色标，不改变、不插值、不平滑。
    fig,axs=plt.subplots(1,3,figsize=(18,5.2),layout="constrained");pro=(pred.sum(0),pred.sum(1),pred.sum(2))
    for c,(m,xe,ye,title) in enumerate(zip(pro,(data.x_edges,data.x_edges,data.y_edges),(data.y_edges,ze,ze),("XY","XZ","YZ"))):
        im=axs[c].pcolormesh(xe,ye,m,cmap="magma",vmin=0,vmax=float(m.max()),shading="flat");labels(axs[c],"X坐标（m）" if c<2 else "Y坐标（m）","Y坐标（m）" if c==0 else "Z目录坐标（m）");axs[c].set_title(f"预测λ｜{title}｜范围0–{m.max():.3g}");fig.colorbar(im,ax=axs[c],label="期望次数/投影格（各投影独立色标）");
        if c==0:line_refs(axs[c],fs);axs[c].axhspan(265,275,facecolor="none",edgecolor="cyan",hatch="///",lw=.6)
    fig.suptitle(f"direct_xyz seed42｜{day}｜未经额外平滑的预测三投影\n本图使用适合预测数值范围的独立色标；与计数图色标不同，不作跨行颜色数值比较");fig.savefig(OUT/"04_预测独立色标_不平滑.png",dpi=190);plt.close(fig)
    # 5) 逐能级总量诊断。
    hist_raw=count_history_features(data.counts)[i];base_raw=prior_recent_rate(data.counts,data.splits["train"])[0][i];actual=data.counts[i].sum((1,2));mun=mu[0].cpu().numpy();ratio=mun/base_raw;rows=[]
    for g,l in enumerate(LEVELS):rows.append({"level":l,"actual":int(actual[g]),"r1":float(hist_raw[g]),"r3":float(hist_raw[4+g]),"r7":float(hist_raw[8+g]),"base_b_g":float(base_raw[g]),"model_mu":float(mun[g]),"mu_over_b_g":float(ratio[g])})
    (OUT/"2023-06-09_逐能级总量诊断.json").write_text(json.dumps({"date":day,"rows":rows,"actual_sum":int(actual.sum()),"base_sum":float(base_raw.sum()),"mu_sum":float(mun.sum()),"interpretation":"mu/b<1表示模型修正进一步压低基线；实际93与mu 8.1621的差异需同时比较base_sum和mu/base。"},ensure_ascii=False,indent=2),encoding="utf8")
    fig,axs=plt.subplots(1,2,figsize=(13,4.8),layout="constrained");x=np.arange(4);bw=.25;axs[0].bar(x-bw,actual,bw,label="真实次数");axs[0].bar(x,base_raw,bw,label="基线b_g");axs[0].bar(x+bw,mun,bw,label="模型mu");axs[0].set_xticks(x,LEVELS);axs[0].set_ylabel("全区次数/期望次数");axs[0].legend();axs[0].grid(axis="y",alpha=.2);axs[1].bar(x,ratio);axs[1].axhline(1,color="black",lw=.8);axs[1].set_xticks(x,LEVELS);axs[1].set_ylabel("mu / b_g");axs[1].grid(axis="y",alpha=.2);axs[0].set_title(f"总和：真实={actual.sum()}，基线={base_raw.sum():.4f}，mu={mun.sum():.4f}");axs[1].set_title("模型相对近期率基线的乘性修正");fig.suptitle(f"{day}逐能级总量诊断｜r1/r3/r7与精确数值见JSON");fig.savefig(OUT/"05_逐能级基线与模型修正诊断.png",dpi=190);plt.close(fig)
    audit={"training_paused":True,"completed_checkpoints":["direct_xyz_seed42.pt","direct_xyz_seed43.pt","direct_xyz_seed44.pt","encoder3d_xyz_seed42.pt"],"checkpoint_used":"direct_xyz_seed42.pt","checkpoint_selected_epoch":q["selected_epoch"],"date":day,"domain_events":len(ev),"restored_events":len(rest),"old_domain_cell_definition":"每个5m格与旧多边形并集的精确相交面积/25m2；XZ/YZ为相交面积>0的轴向投影","old_gap_events":sum(q[4] for d in rec for q in d if 53<=q[2]<55),"loaded_valid_xy_cells":int(newxy.sum()),"expected_xy_cells":int(newxy.size),"all_completed_checkpoint_geometry_passed":True,"checkpoint_geometry_file":"checkpoint_geometry_buffers.json","input_history_events":int(inp3.sum()),"label_events":int(lab.sum()),"predicted_total":float(mu.sum()),"prediction_extra_smoothing":False,"engineering_polygons_used_for_model":False}
    (OUT/"audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf8");cause="模型修正进一步压低基线" if mun.sum()<base_raw.sum() else "模型修正抬高基线，但近期率基线本身远低于当日突发总量";(OUT/"README_中文.md").write_text(f"# 研究域与实际模型掩膜静态核查\n\n- 正式运行继续暂停；保留4个完整checkpoint，未开始全期评价。\n- 完整矩形域内13332条事件；相对旧工作面多边形错误筛选恢复554条。\n- 旧域按格与多边形精确相交面积重建；第②图下排直接来自加载后的模型buffer，黑=0、白=1。\n- 四个已完成checkpoint逐项核查均通过，详见checkpoint_geometry_buffers.json。\n- 第③图区分前9日原始累计概览与实际三日C级log1p输入帧；第④图为预测独立色标，未平滑。\n- {day}真实总和{actual.sum()}，基线总和{base_raw.sum():.4f}，模型mu总和{mun.sum():.4f}：**{cause}**；逐能级r1/r3/r7、b_g、mu和mu/b_g见诊断JSON。\n",encoding="utf8")
if __name__=="__main__":main()