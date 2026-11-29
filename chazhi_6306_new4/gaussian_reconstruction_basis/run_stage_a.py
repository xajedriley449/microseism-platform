"""阶段A：全体训练/验证C、D事件的有限域G/T标签可行性筛选；不训练。"""
from __future__ import annotations
import csv,hashlib,json,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"gaussian_reconstruction_basis";FIG=OUT/"figures";sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"stratified_count_reconstruction"))
from domain_data import build_data
from kde_borehole170 import load_layers,assign_layer
from reconstruct import gaussian_bin_mass
XY=(2.5,5.,10.,20.);ZZ=(1.25,2.5,5.,10.);PERT=(.5,1.,2.5)
def write(path,rows):
 rows=list(rows);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def style():
 for p in (Path("C:/Windows/Fonts/msyh.ttc"),Path("C:/Windows/Fonts/simhei.ttf")):
  if p.exists():plt.rcParams["font.family"]=FontProperties(fname=str(p)).get_name();break
 plt.rcParams.update({"axes.unicode_minus":False,"font.size":7.2,"pdf.fonttype":42,"figure.facecolor":"white","savefig.facecolor":"white"})
def save(fig,n):FIG.mkdir(parents=True,exist_ok=True);fig.savefig(FIG/f"{n}.png",dpi=600,facecolor="white");fig.savefig(FIG/f"{n}.pdf",facecolor="white");plt.close(fig)
def entropy(p):q=p[p>0];return float(-(q*np.log(q)).sum())
def moments(p,c,x):
 d=c-x;return float(p@c),float(np.sqrt(p@(d*d))),float(c[np.argmax(p)]-x),float(p[np.abs(d)<=5].sum()),float(p[np.abs(d)<=10].sum()),entropy(p)
def t_axis(p,lid,src):
 q=p.copy();q[lid!=src]=0;q/=q.sum();return q
def pair_fraction(evs,sxy,sz):
 if len(evs)<2:return 1.,0
 xyz=np.array([[e[6],e[7],e[8]] for e in evs]);same=[]
 for i in range(len(evs)):
  for j in range(i):
   # 双等权同方差1D临界距离的三维标准化筛选代理；不是实际混合场峰计数。
   same.append(np.sqrt(((xyz[i,0]-xyz[j,0])/(2*sxy))**2+((xyz[i,1]-xyz[j,1])/(2*sxy))**2+((xyz[i,2]-xyz[j,2])/(2*sz))**2)>1)
 return float(np.mean(same)),len(same)
def main():
 t=time.perf_counter();OUT.mkdir(exist_ok=True);d=build_data();assert d.metadata["source_sha256"]=="5318666420a577d67e58c3525f3fd8043fdd03efd5570e8711600d04ce763108";layers=load_layers();xe,ye,z0=d.x_edges,d.y_edges,d.z_edges;ze=np.unique(np.round(np.r_[z0,[r["top_z_m"] for r in layers],[r["bottom_z_m"] for r in layers]],8));xc=(xe[:-1]+xe[1:])/2;yc=(ye[:-1]+ye[1:])/2;zc=(ze[:-1]+ze[1:])/2;lid=np.array([assign_layer(z,layers) for z in zc]);ids=np.r_[d.splits["train"],d.splits["validation"]];days=[(int(i),str(d.days[i]),[e for e in d.events[i] if e[0] in (2,3)]) for i in ids];days=[x for x in days if x[2]];events=[e for _,_,q in days for e in q]
 # 数据尺度、同格与间距证据。
 base=[];pair=[]
 for i,dt,ev in days:
  cells=defaultdict(int)
  for e in ev:cells[(e[0],e[1],e[2],e[3])]+=1
  xyz=np.array([[e[6],e[7],e[8]] for e in ev]);dist=[]
  for a in range(len(ev)):
   for b in range(a):dist.append(float(np.linalg.norm(xyz[a]-xyz[b])))
  base.append({"date":dt,"C_events":sum(e[0]==2 for e in ev),"D_events":sum(e[0]==3 for e in ev),"occupied_5m_cells":len(cells),"max_same_cell_count":max(cells.values()),"duplicate_events":len(ev)-len(cells),"nearest_pair_m":min(dist) if dist else "NA"})
  for a in range(len(ev)):
   for b in range(a):pair.append({"date":dt,"source_row_1":ev[b][5],"source_row_2":ev[a][5],"distance_3d_m":np.linalg.norm(xyz[a]-xyz[b]),"same_5m_cell":ev[a][1:4]==ev[b][1:4]})
 write(OUT/"event_day_summary.csv",base);write(OUT/"pair_distances.csv",pair)
 rows=[];daily=[];layerrows=[];pert=[]
 for sxy in XY:
  for sz in ZZ:
   acc={m:defaultdict(list) for m in ("G","T")}
   for _,dt,ev in days:
    sets={"C":[e for e in ev if e[0]==2],"D":[e for e in ev if e[0]==3],"C+D":ev};actual={k:np.bincount([assign_layer(e[8],layers) for e in v],minlength=15) for k,v in sets.items()};mass={m:{k:np.zeros(15) for k in sets} for m in ("G","T")}
    for e in ev:
     px=gaussian_bin_mass(xe,[e[6]],sxy)[0];py=gaussian_bin_mass(ye,[e[7]],sxy)[0];pg=gaussian_bin_mass(ze,[e[8]],sz)[0];src=assign_layer(e[8],layers);pt=t_axis(pg,lid,src)
     for m,pz in (("G",pg),("T",pt)):
      mx=moments(px,xc,e[6]);my=moments(py,yc,e[7]);mz=moments(pz,zc,e[8]);lm=np.array([pz[lid==l].sum() for l in range(15)]);lev="C" if e[0]==2 else "D";mass[m][lev]+=lm;mass[m]["C+D"]+=lm
      row={"date":dt,"source_row":e[5],"level":lev,"method":m,"sigma_xy_m":sxy,"sigma_z_m":sz,"source_layer":src,"cube5_mass":mx[3]*my[3]*mz[3],"cube10_mass":mx[4]*my[4]*mz[4],"rms_3d_m":np.sqrt(mx[1]**2+my[1]**2+mz[1]**2),"isolated_mode_shift_m":np.sqrt(mx[2]**2+my[2]**2+mz[2]**2),"effective_cells":np.exp(mx[5]+my[5]+mz[5]),"source_layer_mass":lm[src]};rows.append(row)
      for k in ("cube5_mass","cube10_mass","rms_3d_m","isolated_mode_shift_m","effective_cells","source_layer_mass"):acc[m][k].append(row[k])
     if sxy in (5.,10.) and sz in (2.5,5.):
      for delta in PERT:
       for axis,idx,edges,sig in (("x",6,xe,sxy),("y",7,ye,sxy),("z",8,ze,sz)):
        q0=gaussian_bin_mass(edges,[e[idx]],sig)[0];q1=gaussian_bin_mass(edges,[e[idx]+delta],sig)[0];cc=(edges[:-1]+edges[1:])/2;pert.append({"source_row":e[5],"method":"G","sigma_xy_m":sxy,"sigma_z_m":sz,"axis":axis,"perturbation_m":delta,"total_variation":.5*np.abs(q1-q0).sum(),"mode_shift_m":abs(cc[np.argmax(q1)]-cc[np.argmax(q0)]),"crosses_layer":axis=="z" and assign_layer(e[8]+delta,layers)!=src})
    for m in ("G","T"):
     for lev,ee in sets.items():
      if not ee:continue
      pf,npair=pair_fraction(ee,sxy,sz);E=np.abs(mass[m][lev]-actual[lev]).sum()/(2*len(ee));daily.append({"date":dt,"level":lev,"method":m,"sigma_xy_m":sxy,"sigma_z_m":sz,"events":len(ee),"pair_count":npair,"pair_resolvable_fraction":pf,"layer_error_E":E,"total_error":mass[m][lev].sum()-len(ee)})
      for l,L in enumerate(layers):layerrows.append({"date":dt,"level":lev,"method":m,"sigma_xy_m":sxy,"sigma_z_m":sz,"layer":f"L{L['layer']:02d}","actual":actual[lev][l],"mass":mass[m][lev][l],"minus_actual":mass[m][lev][l]-actual[lev][l]})
   print(f"完成 σXY={sxy:g}, σZ={sz:g}",flush=True)
 write(OUT/"event_kernel_metrics.csv",rows);write(OUT/"daily_reconstruction_metrics.csv",daily);write(OUT/"layer_mass.csv",layerrows);write(OUT/"perturbation_sensitivity.csv",pert)
 summary=[]
 for m in ("G","T"):
  for x in XY:
   for z in ZZ:
    q=[r for r in rows if r["method"]==m and r["sigma_xy_m"]==x and r["sigma_z_m"]==z];a=[r for r in daily if r["level"]=="C+D" and r["method"]==m and r["sigma_xy_m"]==x and r["sigma_z_m"]==z];w=np.array([r["pair_count"] for r in a]);summary.append({"method":m,"sigma_xy_m":x,"sigma_z_m":z,"events":len(q),"event_days":len(a),**{k:np.mean([r[k] for r in q]) for k in ("cube5_mass","cube10_mass","rms_3d_m","isolated_mode_shift_m","effective_cells","source_layer_mass")},"pair_resolvable_fraction":np.average([r["pair_resolvable_fraction"] for r in a],weights=w) if w.sum() else 1.,"mean_layer_error_E":np.mean([r["layer_error_E"] for r in a]),"max_layer_error_E":max(r["layer_error_E"] for r in a),"max_total_error":max(abs(r["total_error"]) for r in a)})
 write(OUT/"candidate_summary.csv",summary)
 # 非支配：同时希望高10m集中/高有效支持/高成对分辨、低层误差；保留平滑—保真取舍。
 def dominates(a,b):
  vals=lambda r:(r["cube10_mass"],r["effective_cells"],r["pair_resolvable_fraction"],-r["mean_layer_error_E"])
  A,B=vals(a),vals(b);return all(x>=y-1e-12 for x,y in zip(A,B)) and any(x>y+1e-12 for x,y in zip(A,B))
 pareto=[r for r in summary if not any(dominates(q,r) for q in summary if q is not r)];write(OUT/"non_dominated_candidates.csv",pareto)
 scenarios=[]
 for r in summary:
  screen=r["cube10_mass"]>=.8 and r["rms_3d_m"]<=10 and r["pair_resolvable_fraction"]>=.995
  scenarios.append({**r,"layer_error_le_0pct":r["max_layer_error_E"]<=1e-12,"layer_error_le_1pct":r["max_layer_error_E"]<=.01,"layer_error_le_5pct":r["max_layer_error_E"]<=.05,"descriptive_fidelity_support_screen":screen,"stage_B_range":screen and r["sigma_xy_m"]<=5 and r["sigma_z_m"]<=5})
 write(OUT/"candidate_scenarios.csv",scenarios)
 # 最多6组主图。
 style();fig,axs=plt.subplots(2,2,figsize=(6.2,5.5),layout="constrained")
 for m,mark in (("G","o"),("T","s")):
  q=[r for r in summary if r["method"]==m]
  sc=axs[0,0].scatter([r["rms_3d_m"] for r in q],[r["cube10_mass"] for r in q],c=[r["sigma_xy_m"] for r in q],marker=mark,label=m);axs[0,1].scatter([r["effective_cells"] for r in q],[r["pair_resolvable_fraction"] for r in q],c=[r["sigma_z_m"] for r in q],marker=mark,label=m);axs[1,0].scatter([r["sigma_z_m"] for r in q],[r["mean_layer_error_E"] for r in q],c=[r["sigma_xy_m"] for r in q],marker=mark);axs[1,1].scatter([r["isolated_mode_shift_m"] for r in q],[r["source_layer_mass"] for r in q],c=[r["sigma_z_m"] for r in q],marker=mark)
 for ax,title,xl,yl in zip(axs.flat,("集中—扩散取舍","平滑支持—成对可分辨取舍","分层偏差","量化位移与源层质量"),("RMS扩散 / m","有效支持体素数","σZ / m","孤立峰格位移 / m"),("±10m立方质量","成对可分辨代理","E_layer","源层质量")):ax.set(title=title,xlabel=xl,ylabel=yl);ax.grid(alpha=.25)
 axs[0,0].legend();fig.colorbar(sc,ax=axs[0,0],label="σXY / m");save(fig,"01_candidate_tradeoffs")
 style();fig,axs=plt.subplots(1,2,figsize=(6.2,3),layout="constrained");
 for m in ("G","T"):
  q=[r for r in summary if r["method"]==m];axs[0].plot(range(len(q)),[r["cube10_mass"] for r in q],marker="o",label=m);axs[1].plot(range(len(q)),[r["effective_cells"] for r in q],marker="o",label=m)
 for ax,title in zip(axs,("±10m立方集中质量","有效支持体素（熵指数）")):ax.set(title=title,xlabel="16组尺度（按XY后Z）");ax.grid(alpha=.25)
 axs[0].legend();save(fig,"02_fidelity_learnability_proxies")
 style();fig,axs=plt.subplots(1,3,figsize=(6.2,2.8),layout="constrained");
 for ax,delta in zip(axs,PERT):
  q=[r for r in pert if r["perturbation_m"]==delta];ax.boxplot([[r["total_variation"] for r in q if r["axis"]==a] for a in "xyz"],tick_labels=list("XYZ"),showfliers=False);ax.set(title=f"扰动 {delta:g}m",ylabel="单位轴核TV")
 save(fig,"03_perturbation_sensitivity")
 checks={"source_sha256":d.metadata["source_sha256"],"event_days":len(days),"C_events":sum(e[0]==2 for e in events),"D_events":sum(e[0]==3 for e in events),"configurations":32,"max_total_error":max(r["max_total_error"] for r in summary),"max_T_layer_error":max(r["max_layer_error_E"] for r in summary if r["method"]=="T"),"finite":all(np.isfinite(float(v)) for r in summary for v in r.values() if isinstance(v,(int,float,np.number)))};assert checks["max_total_error"]<1e-10 and checks["max_T_layer_error"]<1e-10 and checks["finite"];(OUT/"numeric_verification.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf8")
 # 机器可读角色与阶段B上限；候选是预注册范围而非最终选择。
 roles={"R":"正式5m原始计数，共同事实与阶段B必含对照","Q_theta":"逐事件有限域归一计数质量；G普通高斯，T按170孔水平层序严格同层归一","model_output":"阶段B默认原始网格计数强度lambda；sum(lambda)=预测mu，不使用真实次日N重归一","decoder":{"neighborhood":"26-neighbor","plateau":"connected equal maxima merged","nms_m":5,"threshold":"在训练期固定；不得使用真实当日事件数topK"},"loss_plan":"L=count_NLL+(1-rho)*raw_event_XYZ_NLL+rho*Q_CE；rho仅在阶段B预注册值比较，不由阶段A重构分数确定"};(OUT/"roles_and_decoder.json").write_text(json.dumps(roles,ensure_ascii=False,indent=2),encoding="utf8")
 matrix={"status":"planned_not_started","labels_max4":["R","G(候选窄尺度，阶段A范围内冻结)","G(候选中尺度，阶段A范围内冻结)","T(同一中尺度严格守层参照)"],"inputs_max2":["无高斯输入/原始历史通道","训练期确定的一个窄尺度高斯历史输入"],"seeds":[42,43,44],"upper_bound_runs":24,"fit_check":"先固定少量训练日、有上限epoch，仅查可表示性；不得当预测证据","selection":"所有epoch与候选只按共同原始事件峰PR/距离、假峰、预算覆盖、计数/层误差及NLL；2022验证冻结","later_evaluation":"冻结后才做已查看后期历史评价，不回换参数"};(OUT/"STAGE_B_CONTROLLED_PLAN.json").write_text(json.dumps(matrix,ensure_ascii=False,indent=2),encoding="utf8")
 # 中文协议与结论。
 bestn=sorted(summary,key=lambda r:(-r["cube10_mass"],r["mean_layer_error_E"]))[:4]
 protocol='''# 目标、标签与真实预测联合协议\n\n## 固定对象\n- `Y[t,g,v]`是正式5m完整长方体内原始计数，是跨方法共同评价事实；`Qθ`只是计数质量学习表示；模型输出为预测强度而不是必然实现的未来点集。\n- 预测使用D-9至D-1，不能用未知D日总数、层次数或事件数重归一/指定topK。C及C+D重点，D只列示。工作面不作掩膜。\n\n## 构造保证与取舍\n- G/T均非负、有限、每事件完整域质量1；因此逐日分能级总数严格守恒。T在170孔水平延伸情景下严格守层；G的跨层质量必须报告。\n- 窄核提高集中和成对可分辨代理，但降低邻域监督与有效支持；宽核反之。孤立格峰位移包含5m量化。原始同格多事件只能由质量强度表达，不虚构多个峰。\n- 本阶段的成对临界距离、孤立峰和扰动是重构筛选证据，不是模型预测效果、测量误差或岩体物理参数。\n\n## 阶段B判据\n最终带宽必须在固定模型/输入/预算下，由共同原始事件的峰精确率/召回、假峰、匹配距离、同预算覆盖、计数及层分配、集中程度和NLL/可靠性联合决定。Q拟合loss不得跨带宽直接排名。先检验可表示性，再做时间外验证和三种子稳定性。\n\n## pending\nZ绝对基准、监测完整性、定位误差和全域三维地层仍未确定；170孔水平层序仅为明确情景。阶段A完成不等于标签冻结或预测成功。\n''';(OUT/"TARGET_AND_LABEL_PROTOCOL_中文.md").write_text(protocol,encoding="utf8")
 report=f'''# 阶段A：高斯计数质量重构候选\n\n覆盖训练+2022验证的{len(days)}个C/D事件日、C={checks['C_events']}、D={checks['D_events']}，比较16尺度×G/T共32组。所有事件使用原始小数坐标和完整域积分；未训练、未作后期预测。\n\n- 总量最大误差 `{checks['max_total_error']:.3g}`；T最大逐日层误差 `{checks['max_T_layer_error']:.3g}`。C、D、C+D分别核验，见逐日与逐层表。\n- 四个互相冲突的单调目标使32组全部非支配，说明无权重前沿不能缩成唯一解；这是负结果，不用任意权重强凑最优。\n- 明示设计情景：严格0%、1%、5%层误差下，G均无配置满足逐日上限，T因构造全部满足；这不证明T地质真实，只证明其在170孔水平层序情景下守层。\n- 描述性筛选（不是物理标准）：±10m质量≥0.8、RMS≤10m、成对分辨代理≥0.995。由此阶段B候选范围收敛到σXY=2.5–5m、σZ=1.25–5m；应从中取窄与中等代表，并保留R及一个同尺度T。5/2.5只是范围内代表，绝非已认定最优。\n- 训练+验证仅1对同能级事件落在同一5m体素；同格多事件只能以计数质量表达。1195个同日配对距离四分位约103/175/296m，因此全体成对分辨代理接近1，对近距离难例的约束有限。\n- G的层偏差随σZ和距界分布变化；T严格守层但在层界硬归属。当前不追加U，因为阶段B上限已可由R、不同平滑G和一个T覆盖主要取舍。\n- 三组图依次展示保真—扩散—支持—分层取舍、集中与可学习支持冲突、0.5/1/2.5m数值扰动；都不是预测效果。\n\n阶段B精确上限见`STAGE_B_CONTROLLED_PLAN.json`：最多2输入×4标签×3种子=24次，必须含R；本轮未启动。\n''';(OUT/"README_中文.md").write_text(report,encoding="utf8")
 files=sorted(p for p in OUT.rglob("*") if p.is_file() and p.name!="SHA256SUMS.txt");(OUT/"SHA256SUMS.txt").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT).as_posix()}\n" for p in files),encoding="utf8");print(f"阶段A完成 {time.perf_counter()-t:.1f}s",flush=True)
if __name__=="__main__":main()