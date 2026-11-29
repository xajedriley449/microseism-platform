"""论文图规范静态样图：只加载既有权重做固定单日推理，不训练、不评价全期。"""
import sys, csv, json, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shapely.geometry import Point, shape
from shapely.ops import unary_union

from domain_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
import run_fouryear_xyz_projection as xp
import run_fouryear_encoder3d_comparison as e3
from checkpoint_io import protocol, load
from thesis_plot_style import (CM, FULL_WIDTH_CM, MODEL_COLORS, configure_thesis_style,
                               draw_engineering_reference, panel_label,
                               projection_pair_figure, save_figure)

OUT = ROOT / "results/rect5m_xyz_main/thesis_preview"
DATE = "2023-06-09"
METHODS = ("direct_xyz", "encoder3d_xyz")
METHOD_NAMES = {"direct_xyz": "二维多投影编码", "encoder3d_xyz": "三维体素编码"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_hashes(path):
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(Path(path).rglob("*")) if p.is_file()}


def write_csv(path, rows):
    rows = list(rows); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def engineering():
    q = json.loads((ROOT / "data/reference/engineering_polygons.geojson").read_text(encoding="utf8"))
    fs = [f for f in q["features"] if f.get("properties", {}).get("id") in
          {"6306_reference", "6305_mined_reference"}]
    return fs, unary_union([shape(f["geometry"]) for f in fs])


def figure_a(data, features, old_union):
    rows=[]; restored=[]
    for day, events in zip(data.days, data.events):
        for g,z,y,x,n,source_row,rx,ry,rz,energy,event_id in events:
            r = not old_union.covers(Point(rx, ry))
            rows.append({"date":day,"source_row":source_row,"event_id":event_id,"level":"ABCD"[g],
                         "x_m":rx,"y_m":ry,"z_catalog_m":rz,"energy_j":energy,
                         "restored_from_old_polygon_filter":r})
            if r: restored.append((rx,ry))
    assert len(rows)==13332 and len(restored)==554
    write_csv(OUT/"figure_A_domain_events.csv",rows)
    configure_thesis_style();fig,ax=plt.subplots(figsize=(FULL_WIDTH_CM*CM,6.8*CM),layout="constrained")
    ax.scatter([r["x_m"] for r in rows],[r["y_m"] for r in rows],s=1.7,c="#8c8c8c",alpha=.42,
               rasterized=True,label="完整矩形域内原始事件（13,332条）")
    ax.scatter([q[0] for q in restored],[q[1] for q in restored],s=8,marker="o",facecolors="none",
               edgecolors="#c43c39",linewidths=.55,rasterized=True,label="相对旧多边形筛选恢复（554条）")
    draw_engineering_reference(ax,features);ax.set_xlim(data.x_edges[[0,-1]]);ax.set_ylim(data.y_edges[[0,-1]])
    ax.set_aspect("equal",adjustable="box");ax.set_xlabel("X坐标（m）");ax.set_ylabel("Y坐标（m）")
    ax.set_title("完整矩形研究域与原始事件");panel_label(ax,"(a)")
    handles=[Line2D([],[],marker=".",ls="",c="#777777",label="域内原始事件（13,332条）"),
             Line2D([],[],marker="o",ls="",mfc="none",mec="#c43c39",label="恢复事件（554条）"),
             Line2D([],[],color="#555555",lw=.7,ls=(0,(3,2)),label="工程轮廓参考（非研究边界）")]
    ax.legend(handles=handles,loc="lower right",frameon=True,framealpha=.92)
    files=save_figure(fig,OUT/"figure_A_完整域与恢复事件");plt.close(fig);return files


def predict_one(data, records, ze, agg, xz, yz, w, index):
    if not torch.cuda.is_available(): raise RuntimeError("单日样图推理需要现有CUDA环境；禁止静默退回CPU")
    dev=torch.device("cuda");cache=TrueProjectionCache(data,xz,yz,w,dev);batcher=e3.SparseXYZBatcher(data,records,ze,cache,dev)
    result={};selected={}
    m=xp.make_model(data,ze,agg,dev);q=load(ROOT/"results/rect5m_xyz_main/direct_xyz_seed42.pt",m,protocol(data,"direct_xyz",42),dev);selected["direct_xyz"]=q["selected_epoch"]
    result["direct_xyz"]=xp.neural_predictor(m,cache,records,dev)(index)
    del m
    m=e3.make_encoder3d(data,ze,agg,dev,42);q=load(ROOT/"results/rect5m_xyz_main/encoder3d_xyz_seed42.pt",m,protocol(data,"encoder3d_xyz",42),dev);selected["encoder3d_xyz"]=q["selected_epoch"]
    result["encoder3d_xyz"]=e3.encoder_predictor(m,batcher,1)(index);del m
    return result,selected


def projected_fields(pred):
    fields={};mus={};level_mu={}
    for method,(mu,p) in pred.items():
        np.testing.assert_allclose(p.sum((1,2,3)),1,rtol=0,atol=1e-10)
        lam=mu[:,None,None,None]*p;cd=lam[2]+lam[3]
        fields[method]={"XY":cd.sum(0),"XZ":cd.sum(1),"YZ":cd.sum(2)}
        mus[method]=float(mu[2]+mu[3]);level_mu[method]=np.asarray(mu,float)
        for projection in ("XY","XZ","YZ"):
            np.testing.assert_allclose(fields[method][projection].sum(),mus[method],rtol=1e-8,atol=1e-10)
    return fields,mus,level_mu


def figure_b(data,ze,index,fields,mus,features):
    rows=[];files=[];limits={};events=data.events[index]
    for projection in ("XY","XZ","YZ"):
        if projection=="XY":c1=(data.y_edges[:-1]+data.y_edges[1:])/2;c2=(data.x_edges[:-1]+data.x_edges[1:])/2;names=("Y坐标（m）","X坐标（m）")
        elif projection=="XZ":c1=(ze[:-1]+ze[1:])/2;c2=(data.x_edges[:-1]+data.x_edges[1:])/2;names=("Z坐标（m，基准待核实）","X坐标（m）")
        else:c1=(ze[:-1]+ze[1:])/2;c2=(data.y_edges[:-1]+data.y_edges[1:])/2;names=("Z坐标（m，基准待核实）","Y坐标（m）")
        for method in METHODS:
            a=fields[method][projection]
            for i,u in enumerate(c1):
                for j,v in enumerate(c2):rows.append({"date":DATE,"level_group":"C+D","projection":projection,"method":method,"seed":42,"horizontal_axis_name":names[1],"horizontal_coordinate_m":v,"vertical_axis_name":names[0],"vertical_coordinate_m":u,"expected_count_per_projection_cell":float(a[i,j])})
        out=projection_pair_figure(data,ze,projection,{m:fields[m][projection] for m in METHODS},METHODS,METHOD_NAMES,mus,int(data.counts[index,2:].sum()),events,OUT/f"figure_B_{projection}_两模型_CplusD",DATE,features if projection=="XY" else ())
        files.extend(out[:2]);limits[projection]=(0.,out[2]);plt.close("all")
    write_csv(OUT/"figure_B_CplusD_projection_cells.csv",rows);return files,limits


def figure_c(diag):
    rows=diag["rows"];write_csv(OUT/"figure_C_level_count_diagnostic.csv",rows)
    configure_thesis_style();fig,axs=plt.subplots(1,2,figsize=(FULL_WIDTH_CM*CM,6.6*CM),layout="constrained")
    specs=((rows[:2],"A/B能级"),(rows[2:],"C/D能级"));colors=("#4a4a4a","#a0aec0",MODEL_COLORS["direct_xyz"])
    for k,(ax,(group,title)) in enumerate(zip(axs,specs)):
        x=np.arange(len(group));w=.23
        ax.bar(x-w,[r["actual"] for r in group],w,color=colors[0],label="真实次数")
        ax.bar(x,[r["base_b_g"] for r in group],w,color=colors[1],edgecolor="#555555",linewidth=.4,label="基线 $b_g$")
        ax.bar(x+w,[r["model_mu"] for r in group],w,color=colors[2],label="模型 $\mu_g$")
        ax.set_xticks(x,[r["level"] for r in group]);ax.set_ylabel("次数 / 期望次数（次/日）");ax.set_title(title);ax.grid(axis="y",color="#dddddd",lw=.6);panel_label(ax,f"({chr(97+k)})")
    axs[0].legend(frameon=False,ncol=1);fig.suptitle(f"{DATE} 分能级总量诊断（真实合计93；基线9.7464；模型8.1621）",fontsize=10.5)
    files=save_figure(fig,OUT/"figure_C_真实_基线_模型总量诊断");plt.close(fig);return files


def main():
    cfg=json.loads((ROOT/"config/methods.json").read_text(encoding="utf8"))
    if cfg.get("status")!="paused_by_user_after_safe_checkpoint" or cfg.get("evaluation_status")!="not_started":raise RuntimeError("本入口仅允许在训练暂停且全期评价未开始时运行")
    protected=tree_hashes(ROOT/"results/rect5m_xyz_main");protected={k:v for k,v in protected.items() if "/thesis_preview/" not in k.replace("\\","/")}
    OUT.mkdir(parents=True,exist_ok=True);data=build_data();features,old_union=engineering();a_files=figure_a(data,features,old_union)
    xz,yz,ze,th,w,cuts,agg,_=build_projections(data);records=xp.build_sparse_xyz(data,ze);xp.verify_sparse(data,records,xz,yz,ze);i=int(np.where(data.days==DATE)[0][0]);pred,selected=predict_one(data,records,ze,agg,xz,yz,w,i);fields,mus,level_mu=projected_fields(pred);b_files,limits=figure_b(data,ze,i,fields,mus,features)
    diag=json.loads((ROOT/"results/rect5m_xyz_main/mask_audit/2023-06-09_逐能级总量诊断.json").read_text(encoding="utf8"));np.testing.assert_allclose(level_mu["direct_xyz"],[r["model_mu"] for r in diag["rows"]],rtol=1e-6,atol=1e-7);assert int(data.counts[i].sum())==diag["actual_sum"]==93;np.testing.assert_allclose(level_mu["direct_xyz"].sum(),diag["mu_sum"],rtol=1e-6,atol=1e-7);c_files=figure_c(diag)
    cp={m:ROOT/f"results/rect5m_xyz_main/{m}_seed42.pt" for m in METHODS};source=data.metadata["source_sha256"]
    manifest=[]
    def add(fid,files,date,levels,seeds,weights,quantity,unit,cmap,vmin,vmax,source_csv,recommendation):
        for f in files:manifest.append({"figure_id":fid,"file":f.name,"format":f.suffix[1:].upper(),"entry_command":f"{sys.executable} scripts/render_thesis_preview.py","date":date,"levels":levels,"seed":seeds,"checkpoints":weights,"checkpoint_sha256":";".join(sha(cp[m]) for m in weights.split(";") if m in cp),"data_sha256":source,"quantity":quantity,"unit":unit,"color_scale":cmap,"color_min":vmin,"color_max":vmax,"truncated":"false","source_csv":source_csv,"suggested_placement":recommendation})
    add("A",a_files,"全期","A/B/C/D","NA","NA","原始事件坐标与恢复标识","m；事件类别","categorical","NA","NA","figure_A_domain_events.csv","附录或数据章节")
    for projection,pair in zip(("XY","XZ","YZ"),(b_files[0:2],b_files[2:4],b_files[4:6])):add(f"B-{projection}",pair,DATE,"C+D","42","direct_xyz;encoder3d_xyz",f"C+D lambda的{projection}投影","期望次数（次/投影网格；预测期1日）","Blues-linear",limits[projection][0],limits[projection][1],"figure_B_CplusD_projection_cells.csv","主文候选")
    add("C",c_files,DATE,"A/B/C/D","42","direct_xyz","真实次数、近期率基线与模型总量","次/日","categorical bars",0,max(r["actual"] for r in diag["rows"]),"figure_C_level_count_diagnostic.csv","主文或误差分析")
    write_csv(OUT/"figure_manifest.csv",manifest)
    (OUT/"captions_中文.md").write_text("# 样图图注\n\n- **图A** 完整矩形研究域内13,332条原始目录事件及相对旧工程多边形筛选恢复的554条事件。灰色虚线为工程轮廓参考，不是研究域边界，也未参与筛选。\n- **图B-XY/XZ/YZ** 2023-06-09两种已完成seed42模型的次日C+D期望次数投影。每一投影内两模型共用线性色标；不同投影色标范围不同，亮度不可跨投影直接比较。圆圈为C级、三角为D级原始事件坐标。预测未校准、未平滑、未截断；Z坐标基准待核实。\n- **图C** 2023-06-09真实次数、近期率基线$b_g$和二维多投影模型$\\mu_g$。A/B与C/D分面使用独立纵轴范围；真实合计93、基线9.7464、模型8.1621。该图只作固定日差值分解，不能外推全期性能或作因果归责。\n",encoding="utf8")
    (OUT/"README_中文.md").write_text(f"# 论文样图预览（训练保持暂停）\n\n- 本目录只使用new3规范数据和现有checkpoint；未训练、未选择KDE带宽、未执行全期评价、未生成HTML。\n- 暂定版式宽度{FULL_WIDTH_CM} cm，正文图字号约8.5–10.5 pt；学校模板尚未提供，不能声称已符合具体学校格式。\n- 中文字体优先Microsoft YaHei，PDF使用Type 42嵌入；白底、不透明；预测场用Blues线性色图，零值为最浅色，完整矩形域无缺测掩膜。\n- 图B只含两种已有seed42模型；KDE尚未运行，未制作占位结果。各投影内共享色标，跨投影不共享。\n- `figure_manifest.csv`记录图文件、数据与权重哈希、量纲、色标范围和源CSV；`captions_中文.md`提供图注。\n- pending-data：监测完整性、定位精度和Z绝对基准未知；5m网格不等于5m定位精度。没有全期结果，不下整体性能结论。\n",encoding="utf8")
    after=tree_hashes(ROOT/"results/rect5m_xyz_main");after={k:v for k,v in after.items() if "/thesis_preview/" not in k.replace("\\","/")};assert protected==after,"论文样图入口改写了既有结果或权重"
    audit={"training_status":cfg["status"],"evaluation_status":cfg["evaluation_status"],"protected_existing_files_unchanged":True,"checkpoint_selected_epochs":selected,"date":DATE,"actual_total":int(data.counts[i].sum()),"actual_CplusD":int(data.counts[i,2:].sum()),"predicted_mu_CplusD":mus,"direct_mu_all_levels":float(level_mu["direct_xyz"].sum()),"direct_existing_diagnostic_mu":diag["mu_sum"],"numeric_tolerance":{"rtol":1e-6,"atol":1e-7},"prediction_smoothing":False,"prediction_truncation":False,"kde_run":False,"full_evaluation_run":False}
    (OUT/"numeric_audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf8")
    print("thesis_preview_completed",OUT,flush=True)


if __name__=="__main__":main()