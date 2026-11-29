"""单行入口：实现既定原始计数带宽选择协议并在完成后停止。"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))

import argparse,csv,hashlib,json,time,traceback
import numpy as np,torch
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt

import input_bandwidth_selection as b
from checkpoint_io import load as old_load,protocol as old_protocol
from run_fouryear_threeview import build_projections
from run_fouryear_xyz_projection import build_sparse_xyz,make_model,train_one

EXPECTED_EVALUATION_SHA="0f30b32479033709fd2cb6e9e1cbc2bceb0e9e1d3467cd6f9b015038dced20f8"
NEURAL_CACHE_SPECS=(("raw",42),("gaussian_5m",42),("gaussian_10m",42),("gaussian_20m",42),("gaussian_40m",42),("gaussian_80m",42),("gaussian_40m",43),("gaussian_40m",44),("gaussian_80m",43),("gaussian_80m",44))
KDE_CACHE_SPECS=tuple((f"kde_{h}m","baseline") for h in b.KDE_BANDS)

def write_summary_csv(path,rows):
    """异构行采用有序字段并集；缺项写NA，绝不丢弃C+D峰值字段。"""
    rows=list(rows)
    if not rows:raise ValueError(f"不能写空汇总表: {path}")
    fields=list(dict.fromkeys(k for row in rows for k in row));path=Path(path);tmp=Path(str(path)+".finalize.tmp")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,restval="NA");w.writeheader();w.writerows(rows)
    tmp.replace(path)

def read_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def load_finalize_cache(name,seed,source_sha,case_dates,is_kde=False):
    suffix=f"{name}_seed{seed}";jp=b.OUT/f"evaluation_{suffix}.json";npz=b.OUT/f"cases_{suffix}.npz"
    if not jp.exists() or not npz.exists():raise RuntimeError(f"finalize-only缓存缺失: {jp.name} / {npz.name}")
    q=json.loads(jp.read_text(encoding="utf8"));key=q.get("key",{})
    if q.get("complete") is not True or q.get("validation_days")!=365:raise RuntimeError(f"评价缓存不完整: {jp.name}")
    if key.get("evaluation_version")!="streaming_v1" or key.get("implementation_sha256")!=EXPECTED_EVALUATION_SHA:raise RuntimeError(f"评价版本或实现SHA不匹配: {jp.name}")
    if (key.get("source") if is_kde else key.get("source_sha256"))!=source_sha:raise RuntimeError(f"数据源SHA不匹配: {jp.name}")
    expect_candidate=name if is_kde else name
    if is_kde:
        if int(key.get("sigma_xy_m"))!=int(name.split("_")[1][:-1]) or key.get("sigma_z_m")!=10:raise RuntimeError(f"KDE参数不匹配: {jp.name}")
    elif key.get("candidate")!=expect_candidate or str(key.get("seed"))!=str(seed):raise RuntimeError(f"候选/种子不匹配: {jp.name}")
    metrics=q.get("metrics",[]);daily=q.get("daily",[])
    if [r.get("level") for r in metrics] != ["A","B","C","D","C+D"] or any(r.get("validation_days")!=365 for r in metrics):raise RuntimeError(f"能级指标不完整: {jp.name}")
    if len(daily)!=365*5:raise RuntimeError(f"日级短表行数错误: {jp.name}")
    for level in ("A","B","C","D","C+D"):
        dates=[r["date"] for r in daily if r.get("level")==level]
        if len(dates)!=365 or len(set(dates))!=365:raise RuntimeError(f"日级日期缺失或重复: {jp.name} {level}")
    cases=b.load_cases(npz)
    if set(cases)!=set(case_dates):raise RuntimeError(f"案例日期不匹配: {npz.name}")
    return metrics,daily,cases,q

def validate_existing_input_metrics(rows):
    path=b.OUT/"input_metrics_by_seed_and_level.csv"
    existing=read_csv(path)
    if len(existing)!=len(rows):raise RuntimeError(f"既有逐种子表行数不一致: {len(existing)} != {len(rows)}")
    old={(r["candidate"],str(r["seed"]),r["level"]):r for r in existing}
    for row in rows:
        key=(row["candidate"],str(row["seed"]),row["level"]);prior=old.get(key)
        if prior is None:raise RuntimeError(f"既有逐种子表缺行: {key}")
        for k,v in row.items():
            x=prior.get(k)
            if isinstance(v,(int,float)) and not isinstance(v,bool):
                if not np.isclose(float(x),float(v),rtol=1e-12,atol=1e-12):raise RuntimeError(f"既有逐种子表数值不一致: {key} {k}")
            elif str(x)!=str(v):raise RuntimeError(f"既有逐种子表字段不一致: {key} {k}")

def failure_names(checks):
    return [k for k,v in checks.items() if k not in ("candidate","stage","passed") and v is False]

def finalize_only():
    """严格缓存收尾：不调用setup、模型、forward、KDE生成或评价器。"""
    start=time.perf_counter();log=b.OUT/"finalize_only.log";events=[]
    def note(event,**details):
        item={"time":time.strftime("%Y-%m-%dT%H:%M:%S%z"),"event":event,**details};events.append(item);print(event,details,flush=True)
    try:
        protocol=json.loads((b.OUT/"streaming_resume_protocol.json").read_text(encoding="utf8"));tol=protocol["tolerances"]
        if tol!=b.TOLERANCES:raise RuntimeError("收尾协议容差与预定选择函数不一致")
        case_rows=read_csv(b.OUT/"validation_case_dates.csv");case_dates=[r["date"] for r in case_rows];unique_case_dates=list(dict.fromkeys(case_dates))
        data=b.build_data();source_sha=data.metadata["source_sha256"];date_index={str(d):i for i,d in enumerate(data.days)}
        if any(d not in date_index for d in case_dates):raise RuntimeError("固定案例日期不在原数据日期轴")
        case_defs=[(r["case_type"],date_index[r["date"]]) for r in case_rows]
        allrows=[];cases42={};cache_meta={}
        for name,seed in NEURAL_CACHE_SPECS:
            rows,daily,cases,q=load_finalize_cache(name,seed,source_sha,unique_case_dates);allrows+=rows;cache_meta[f"{name}_seed{seed}"]={"evaluation_file":f"evaluation_{name}_seed{seed}.json","validation_days":365}
            if seed==42:cases42[name]=cases
        kderows=[];kdecases={}
        for name,seed in KDE_CACHE_SPECS:
            rows,daily,cases,q=load_finalize_cache(name,seed,source_sha,unique_case_dates,True);kderows+=rows;kdecases[name]=cases;cache_meta[f"{name}_seed{seed}"]={"evaluation_file":f"evaluation_{name}_seed{seed}.json","validation_days":365}
        validate_existing_input_metrics(allrows);note("cache_contract_verified",evaluation_groups=16,validation_days_per_group=365)
        means=b.mean_rows(allrows)
        for row in means:row["actual_seed_count"]=len(row["seeds"].split(","))
        ref=next(r for r in allrows if r["candidate"]=="gaussian_80m" and r["seed"]==42 and r["level"]=="C+D");screen=[];eligible=[]
        for name in ("raw","gaussian_5m","gaussian_10m","gaussian_20m","gaussian_40m"):
            row=next(r for r in allrows if r["candidate"]==name and r["seed"]==42 and r["level"]=="C+D");ok,checks=b.candidate_pass(row,ref);entry={"candidate":name,"stage":"seed42","passed":ok,**checks};entry["failed_criteria"]=",".join(failure_names(entry)) or "NA";screen.append(entry)
            if ok:eligible.append(name)
        finalists=eligible[:2]
        if finalists!=["gaussian_40m"]:raise RuntimeError(f"缓存初筛结果与已执行补种子合同不一致: {finalists}")
        def compact(q):return {k[:-5]:v for k,v in q.items() if k.endswith("_mean")}|{"candidate":q["candidate"]}
        refm=next(r for r in means if r["candidate"]=="gaussian_80m" and r["level"]=="C+D");qualified=[]
        for name in finalists:
            q=next(r for r in means if r["candidate"]==name and r["level"]=="C+D");ok,checks=b.candidate_pass(compact(q),compact(refm));entry={"candidate":name,"stage":"three_seed_mean","passed":ok,**checks};entry["failed_criteria"]=",".join(failure_names(entry)) or "NA";screen.append(entry)
            if ok:qualified.append(name)
        chosen_input=qualified[0] if qualified else "gaussian_80m"
        kderef=next(r for r in kderows if r["candidate"]=="kde_80m" and r["level"]=="C+D");kdescreen=[];chosen_kde=80
        for h in b.KDE_BANDS[:-1]:
            q=next(r for r in kderows if r["candidate"]==f"kde_{h}m" and r["level"]=="C+D");ok,checks=b.kde_candidate_pass(q,kderef);entry={"candidate":f"kde_{h}m","passed":ok,**checks};entry["failed_criteria"]=",".join(failure_names(entry)) or "NA";kdescreen.append(entry)
            if ok and chosen_kde==80:chosen_kde=h
        write_summary_csv(b.OUT/"input_seed_summary.csv",means);write_summary_csv(b.OUT/"input_selection_checks.csv",screen);write_summary_csv(b.OUT/"kde_metrics_by_level.csv",kderows);write_summary_csv(b.OUT/"kde_selection_checks.csv",kdescreen)
        sigma_input=None if chosen_input=="raw" else int(chosen_input.split("_")[1][:-1]);selection={"status":"numeric_complete_plot_pending","task_id":"input_bandwidth_finalize_only_v1","input_mode":"raw_duplicate" if chosen_input=="raw" else "gaussian_count","sigma_input_xy_m":sigma_input,"sigma_kde_xy_m":chosen_kde,"sigma_kde_z_m":10,"selected_input_candidate":chosen_input,"selected_kde_candidate":f"kde_{chosen_kde}m","supervision":"raw_four_level_counts","background_rule":"positive-band input and all KDE candidates retain 1% background; KDE 0m only disables XY convolution","selection_split":"2022 validation only","seed42_finalists":finalists,"input_checks":screen,"kde_checks":kdescreen,"tolerances":tol,"input_small_band_replacement_found":bool(qualified),"kde_small_band_replacement_found":chosen_kde!=80,"new_training_runs_this_finalize":0,"optimizer_steps":0,"forward_calls":0,"kde_field_generations":0,"cumulative_new_2d_training_runs":7,"evaluation_groups_reused":16,"old_80m_retrained":False,"evaluation_2023_2024_performed":False,"cache_contract":cache_meta};b.atomic_json(b.OUT/"bandwidth_selection.json",selection);b.atomic_json(b.OUT/"progress.json",{"status":"numeric_complete_plot_pending","task_id":"input_bandwidth_finalize_only_v1"});note("numeric_outputs_saved",input=chosen_input,kde=f"kde_{chosen_kde}m")
        compare=list(cases42)+[f"kde_{h}m" for h in b.KDE_BANDS];plots(data,case_defs,{**cases42,**kdecases},compare)
        figures=[b.OUT/f"validation_{label}_{data.days[i]}.png" for label,i in case_defs]
        for p in figures:
            if not p.exists() or np.asarray(plt.imread(p)).size==0:raise RuntimeError(f"静态图无法读取: {p.name}")
        m40=next(r for r in means if r["candidate"]=="gaussian_40m" and r["level"]=="C+D");m80=refm
        failed40=next(r["failed_criteria"] for r in screen if r["candidate"]=="gaussian_40m" and r["stage"]=="three_seed_mean");kfail="；".join(f"{r['candidate']}:{r['failed_criteria']}" for r in kdescreen)
        report=f"""# 原始计数监督带宽选择结论

## 最终冻结

- 神经输入：**80m高斯计数输入**（`input_mode=gaussian_count`, `sigma_input_xy_m=80`）。
- KDE：**XY 80m，Z 10m**。
- 选择仅使用2022验证期；未进行2023–2024后期历史评价。

## 输入三种子C+D复核

|候选|XYZ NLL/事件|每日MAE|5%覆盖|10%覆盖|20m球并集质量|
|---|---:|---:|---:|---:|---:|
|40m|{m40['xyz_nll_per_event_mean']:.10f}|{m40['daily_mae_mean']:.10f}|{m40['volume_coverage_5pct_mean']:.10f}|{m40['volume_coverage_10pct_mean']:.10f}|{m40['ball20_probability_mass_mean']:.12f}|
|80m|{m80['xyz_nll_per_event_mean']:.10f}|{m80['daily_mae_mean']:.10f}|{m80['volume_coverage_5pct_mean']:.10f}|{m80['volume_coverage_10pct_mean']:.10f}|{m80['ball20_probability_mass_mean']:.12f}|

40m在三种子均值复核中未通过：**{failed40}**。因此本轮未找到满足全部预设容差的小输入带宽替代，保留80m参考；这不表示80m是普适最优。

KDE 0–40m均未同时通过空间规则。失败项为：{kfail}。因此KDE同样保留XY 80m，垂向固定10m。

## 范围与图件

比较表见 `input_seed_summary.csv`、`input_selection_checks.csv`、`kde_metrics_by_level.csv`、`kde_selection_checks.csv`。五类固定案例图为本目录下 `validation_*.png`，仅展示已有C+D XY投影，采用候选间统一线性色标、原始真实点且未额外平滑。`Z网格边界附近`与`z_bin_mass_l1`仅是Z网格诊断，不是岩层验证。峰F1和假峰数完整保留在表中；相对容差与云图均不能证明逐点清晰预测。Z绝对基准、监测完整性和未知地质仍为pending。

本次仅缓存收尾：新增训练0、优化器步数0、模型forward 0、KDE场生成0；累计新增二维训练7次，复用16组完整评价缓存。
""";(b.OUT/"README_中文.md").write_text(report,encoding="utf8")
        selection["status"]="completed_and_stopped";selection["static_figures_complete"]=True;selection["figure_files"]=[p.name for p in figures];b.atomic_json(b.OUT/"bandwidth_selection.json",selection)
        summary={"status":"completed_and_stopped","task_id":"input_bandwidth_finalize_only_v1","elapsed_seconds":time.perf_counter()-start,"new_training_runs_this_finalize":0,"optimizer_steps":0,"forward_calls":0,"kde_field_generations":0,"cumulative_new_2d_training_runs":7,"evaluation_groups_reused":16,"selected_input_candidate":chosen_input,"selected_kde_candidate":f"kde_{chosen_kde}m","outputs":{"figures":[p.name for p in figures],"selection":"bandwidth_selection.json","report":"README_中文.md"}};b.atomic_json(b.OUT/"finalize_summary.json",summary);b.atomic_json(b.OUT/"progress.json",summary);note("completed_and_stopped",elapsed_seconds=summary["elapsed_seconds"])
        log.write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in events)+"\n",encoding="utf8")
    except Exception:
        err={"status":"finalize_only_failed_and_stopped_without_restart","task_id":"input_bandwidth_finalize_only_v1","elapsed_seconds":time.perf_counter()-start,"new_training_runs_this_finalize":0,"optimizer_steps":0,"forward_calls":0,"kde_field_generations":0,"traceback":traceback.format_exc()};b.atomic_json(b.OUT/"finalize_failure.json",err);b.atomic_json(b.OUT/"progress.json",err);events.append(err);log.write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in events)+"\n",encoding="utf8");raise

def setup():
    if not torch.cuda.is_available() or "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):raise RuntimeError("带宽训练要求RTX 4080 SUPER CUDA环境")
    data=b.build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(data);rec=build_sparse_xyz(data,ze);vol=np.diff(ze)[:,None,None]*data.areas[None];return data,xz,yz,ze,w,agg,rec,vol,torch.device("cuda")

def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def evaluation_impl_hash():return hashlib.sha256((b.ROOT/"src/input_bandwidth_selection.py").read_bytes()).hexdigest()

def evaluate_group(state,model,cache,name,seed,cp,spec_sha,case_ids):
    data,xz,yz,ze,w,agg,rec,vol,dev=state;ep=b.OUT/f"evaluation_{name}_seed{seed}.json";casep=b.OUT/f"cases_{name}_seed{seed}.npz";key=b.evaluation_key(data,file_hash(cp),spec_sha,name,seed,case_ids,evaluation_impl_hash())
    if ep.exists() and casep.exists():
        q=json.loads(ep.read_text(encoding="utf8"))
        if q.get("complete") and q.get("key")==key:
            print("evaluation_cache_reused",name,seed,flush=True);return q["metrics"],q["daily"],b.load_cases(casep),True
    t=time.perf_counter();rows,daily,cases=b.evaluate_predictions(data,rec,ze,vol,b.predict_model(model,cache,data),name,seed,case_ids);b.save_cases(casep,cases);b.atomic_json(ep,{"complete":True,"key":key,"validation_days":len(data.splits["validation"]),"elapsed_seconds":time.perf_counter()-t,"metrics":rows,"daily":daily,"cases_file":casep.name});return rows,daily,cases,False

def load_or_train(state,mode,sigma,seed,case_ids):
    data,xz,yz,ze,w,agg,rec,vol,dev=state;name=b.input_name(mode,sigma);cache=b.BandwidthCache(data,xz,yz,w,dev,mode,sigma);m=make_model(data,ze,agg,dev)
    if sigma==80:
        cp=b.OLD/f"direct_xyz_seed{seed}.pt";oldspec=old_protocol(data,"direct_xyz",seed);old_load(cp,m,oldspec,dev);meta={"checkpoint_reused_this_run":True,"trained_this_run":False,"checkpoint":str(cp.relative_to(b.ROOT)),"checkpoint_sha256":b.sha256(cp),"elapsed_seconds":0.};spec_sha=oldspec["protocol_sha256"]
    else:
        cp=b.OUT/f"{name}_seed{seed}.pt";spec=b.selection_protocol(data,mode,sigma,seed)
        if cp.exists():
            q=b.load_checkpoint(cp,m,spec,dev);meta={k:v for k,v in q.items() if k not in ("state_dict","protocol")};meta.update({"checkpoint_reused_this_run":True,"trained_this_run":False});print("group_reused",name,seed,flush=True)
        else:
            started=time.time();print("group_start",name,seed,time.strftime("%Y-%m-%dT%H:%M:%S%z"),flush=True)
            m,h,ep,sec,peak=train_one(data,cache,rec,ze,agg,"direct_xyz",seed,50,8,32,4,.001);meta={"candidate":name,"seed":seed,"selected_epoch":ep,"elapsed_seconds":sec,"peak_gpu_MiB":peak,"history":h,"reused":False,"started_unix":started,"finished_unix":time.time(),"checkpoint_reused_this_run":False,"trained_this_run":True};b.save_checkpoint(cp,m,meta,spec);print("group_end",name,seed,"seconds",sec,"selected_epoch",ep,flush=True)
        spec_sha=spec["protocol_sha256"]
    rows,daily,cases,eval_reused=evaluate_group(state,m,cache,name,seed,cp,spec_sha,case_ids);meta["evaluation_cache_reused_this_run"]=eval_reused;del m,cache;torch.cuda.empty_cache();return rows,daily,cases,meta

def select_dates(data,ze):
    ids=list(map(int,data.splits["validation"]));cd=lambda i:[e for e in data.events[i] if e[0] in (2,3)];counts={i:sum(e[4] for e in cd(i)) for i in ids};positive=[i for i in ids if counts[i]]
    zero=next(i for i in ids if not counts[i]);few=min(positive,key=lambda i:(counts[i],i));many=max(positive,key=lambda i:(counts[i],-i))
    near=min((i for i in positive if len(cd(i))>1),key=lambda i:min(np.linalg.norm(np.asarray(a[6:9])-np.asarray(c[6:9])) for j,a in enumerate(cd(i)) for c in cd(i)[j+1:]),default=few)
    edges=np.asarray(ze[1:-1]);boundary=min(positive,key=lambda i:min(abs(e[8]-edges).min() for e in cd(i)))
    return [("少事件",few),("多事件",many),("近邻",near),("Z网格边界附近",boundary),("零事件",zero)]

def plots(data,case_defs,cases_by_candidate,selected_candidates):
    for label,i in case_defs:
        day=str(data.days[i]);fields={name:cases_by_candidate[name][day]["xy"] for name in selected_candidates};vmax=max(float(x.max()) for x in fields.values());ncol=3;nrow=int(np.ceil(len(fields)/ncol))
        fig,axs=plt.subplots(nrow,ncol,figsize=(12,3.6*nrow),layout="constrained",squeeze=False)
        ev=[e for e in data.events[i] if e[0] in (2,3)]
        for ax,(name,f) in zip(axs.flat,fields.items()):
            im=ax.pcolormesh(data.x_edges,data.y_edges,f,vmin=0,vmax=vmax,cmap="viridis",shading="flat");ax.scatter([e[6] for e in ev],[e[7] for e in ev],facecolors="none",edgecolors="r",s=24);ax.set_title(name)
        for ax in list(axs.flat)[len(fields):]:ax.set_visible(False)
        fig.colorbar(im,ax=axs,label="C+D预测期望次数/XY格");fig.suptitle(f"2022验证期 {label} {day}（统一线性色标）");fig.savefig(b.OUT/f"validation_{label}_{day}.png",dpi=160,facecolor="white");plt.close(fig)

def evaluate_kde_group(state,h,case_ids,constants):
    data,xz,yz,ze,w,agg,rec,vol,dev=state;name=f"kde_{h}m";ep=b.OUT/f"evaluation_{name}_seedbaseline.json";casep=b.OUT/f"cases_{name}_seedbaseline.npz";formula={"sigma_xy_m":h,"sigma_z_m":10,"background":.01,"history_days":9,"source":data.metadata["source_sha256"],"evaluation_version":b.EVALUATION_VERSION,"implementation_sha256":evaluation_impl_hash()};key={**formula,"formula_sha256":hashlib.sha256(json.dumps(formula,sort_keys=True).encode()).hexdigest(),"case_indices":list(map(int,case_ids))}
    if ep.exists() and casep.exists():
        q=json.loads(ep.read_text(encoding="utf8"))
        if q.get("complete") and q.get("key")==key:print("evaluation_cache_reused",name,"baseline",flush=True);return q["metrics"],q["daily"],b.load_cases(casep)
    print("group_start",name,"baseline",time.strftime("%Y-%m-%dT%H:%M:%S%z"),flush=True);t=time.perf_counter();rows,daily,cases=b.evaluate_predictions(data,rec,ze,vol,b.kde_predictions(data,rec,vol,h,10,constants),name,"baseline",case_ids);b.save_cases(casep,cases);b.atomic_json(ep,{"complete":True,"key":key,"validation_days":len(data.splits["validation"]),"elapsed_seconds":time.perf_counter()-t,"metrics":rows,"daily":daily,"cases_file":casep.name});print("group_end",name,"seconds",time.perf_counter()-t,flush=True);return rows,daily,cases

def main():
    b.OUT.mkdir(parents=True,exist_ok=True);start=time.perf_counter();state=setup();data,xz,yz,ze,w,agg,rec,vol,dev=state;case_defs=select_dates(data,ze);case_ids=[i for _,i in case_defs];b.write_csv(b.OUT/"validation_case_dates.csv",[{"case_type":label,"date":str(data.days[i]),"observed_CD":sum(e[4] for e in data.events[i] if e[0] in (2,3)),"selection_used_predictions":False,"boundary_meaning":"Z网格边界" if label=="Z网格边界附近" else "NA"} for label,i in case_defs])
    protocol={"task_id":"input_bandwidth_streaming_resume_v1","original_task_id":"new4_original_count_bandwidth_plan_v1","status":"streaming_resume_running","evaluation_version":b.EVALUATION_VERSION,"source_sha256":data.metadata["source_sha256"],"input_candidates":["RAW",5,10,20,40,80],"kde_xy_candidates_m":list(b.KDE_BANDS),"kde_z_m":10,"selection_split":"2022 validation only","validation_days":len(data.splits["validation"]),"case_indices":case_ids,"tolerances":b.TOLERANCES,"training":{"max_epochs":50,"patience":8,"Adam_lr":.001,"effective_batch":32,"microbatch":4,"clip":5,"AMP":True},"failure_policy":"stop_without_restart","max_new_training_runs_this_resume":8,"output":str(b.OUT.relative_to(b.ROOT))};b.atomic_json(b.OUT/"streaming_resume_protocol.json",protocol)
    allrows=[];alldaily=[];cases42={};runs={}
    try:
        # seed42全候选；80m只读。
        for mode,sigma in b.INPUTS:
            rows,daily,cases,meta=load_or_train(state,mode,sigma,42,case_ids);allrows+=rows;alldaily+=daily;cases42[b.input_name(mode,sigma)]=cases;runs[f"{b.input_name(mode,sigma)}_seed42"]=meta
        ref=next(r for r in allrows if r["candidate"]=="gaussian_80m" and r["seed"]==42 and r["level"]=="C+D");eligible=[];screen=[]
        for mode,sigma in b.INPUTS[:-1]:
            name=b.input_name(mode,sigma);row=next(r for r in allrows if r["candidate"]==name and r["seed"]==42 and r["level"]=="C+D");ok,checks=b.candidate_pass(row,ref);screen.append({"candidate":name,"stage":"seed42","passed":ok,**checks});
            if ok:eligible.append((mode,sigma))
        finalists=eligible[:2]
        # 80m三种子只读共同参照；只给最多两个候选补种子。
        for seed in (43,44):
            rows,daily,cases,meta=load_or_train(state,"gaussian",80,seed,case_ids);allrows+=rows;alldaily+=daily;runs[f"gaussian_80m_seed{seed}"]=meta
            for mode,sigma in finalists:
                rows,daily,cases,meta=load_or_train(state,mode,sigma,seed,case_ids);allrows+=rows;alldaily+=daily;runs[f"{b.input_name(mode,sigma)}_seed{seed}"]=meta
                if sum(x.get("trained_this_run",False) for x in runs.values())>8:raise RuntimeError("恢复运行新增训练超过8次上限")
        means=b.mean_rows(allrows);refm=next(r for r in means if r["candidate"]=="gaussian_80m" and r["level"]=="C+D")
        qualified=[]
        def compact(q):return {k[:-5]:v for k,v in q.items() if k.endswith("_mean")}|{"candidate":q["candidate"]}
        for mode,sigma in finalists:
            name=b.input_name(mode,sigma);q=next(r for r in means if r["candidate"]==name and r["level"]=="C+D");ok,checks=b.candidate_pass(compact(q),compact(refm));screen.append({"candidate":name,"stage":"three_seed_mean","passed":ok,**checks});
            if ok:qualified.append((mode,sigma))
        chosen_input=qualified[0] if qualified else ("gaussian",80);chosen_input_name=b.input_name(*chosen_input)
        # KDE六候选，验证期一次性评价。
        kderows=[];kdecases={};constants=b.kde_constants(data,rec,vol)
        for h in b.KDE_BANDS:
            r,d,c=evaluate_kde_group(state,h,case_ids,constants);kderows+=r;kdecases[f"kde_{h}m"]=c
        kderef=next(r for r in kderows if r["candidate"]=="kde_80m" and r["level"]=="C+D");kdescreen=[];chosen_kde=80
        for h in b.KDE_BANDS[:-1]:
            q=next(r for r in kderows if r["candidate"]==f"kde_{h}m" and r["level"]=="C+D");ok,checks=b.kde_candidate_pass(q,kderef);kdescreen.append({"candidate":f"kde_{h}m","passed":ok,**checks});
            if ok and chosen_kde==80:chosen_kde=h
        b.write_csv(b.OUT/"input_metrics_by_seed_and_level.csv",allrows);b.write_csv(b.OUT/"input_seed_summary.csv",means);b.write_csv(b.OUT/"input_selection_checks.csv",screen);b.write_csv(b.OUT/"kde_metrics_by_level.csv",kderows);b.write_csv(b.OUT/"kde_selection_checks.csv",kdescreen)
        new_train=sum(x.get("trained_this_run",False) for x in runs.values());selection={"status":"numeric_complete_plot_pending","input_mode":"raw_duplicate" if chosen_input[0]=="raw" else "gaussian_count","sigma_input_xy_m":chosen_input[1],"sigma_kde_xy_m":chosen_kde,"sigma_kde_z_m":10,"supervision":"raw_count","background_rule":"positive input and all KDE candidates retain 1% area/volume background; KDE 0m only disables XY convolution","seeds":[42,43,44],"tolerances":b.TOLERANCES,"selected_input_candidate":chosen_input_name,"selected_kde_candidate":f"kde_{chosen_kde}m","seed42_finalists":[b.input_name(*x) for x in finalists],"input_checks":screen,"kde_checks":kdescreen,"new_training_runs_this_resume":new_train,"cumulative_new_2d_training_runs":1+new_train,"checkpoint_reused_this_run":[k for k,v in runs.items() if v.get("checkpoint_reused_this_run")],"old_80m_retrained":False,"validation_days_per_complete_group":len(data.splits["validation"]),"evaluation_version":b.EVALUATION_VERSION,"evaluation_2023_2024_performed":False,"runs":runs};b.atomic_json(b.OUT/"bandwidth_selection.json",selection);b.atomic_json(b.OUT/"progress.json",{"status":"numeric_complete_plot_pending","new_training_runs_this_resume":new_train,"cumulative_new_2d_training_runs":1+new_train})
        compare=list(cases42)+[f"kde_{h}m" for h in b.KDE_BANDS];plots(data,case_defs,{**cases42,**kdecases},compare);selection["status"]="completed_and_stopped";selection["static_figures_complete"]=True;b.atomic_json(b.OUT/"bandwidth_selection.json",selection)
        failed=[x["candidate"] for x in screen if not x["passed"]];kfailed=[x["candidate"] for x in kdescreen if not x["passed"]]
        text=f"# 原始计数监督带宽选择结论\n\n仅使用2022验证期。输入最终冻结为 **{chosen_input_name}**，KDE水平带宽冻结为 **{chosen_kde}m**，KDE垂向固定10m。输入选择依据为C+D的XYZ NLL、日总量MAE、5%/10%体积覆盖及20m真实点球并集概率质量相对80m同时满足预设容差；KDE按对应空间规则选择。\n\nseed42后补种子候选：{', '.join(b.input_name(*x) for x in finalists) or '无'}。未达标输入检查：{', '.join(failed) or '无'}；未达标KDE：{', '.join(kfailed) or '无'}。实际新增二维训练 **{new_train}** 次，80m权重只读复用且未重训。未进行2023–2024后期历史评价。Z绝对基准、监测完整性和未知地质仍为pending；通过相对容差不代表逐点精准预测。\n"; (b.OUT/"README_中文.md").write_text(text,encoding="utf8")
        protocol["status"]="completed_and_stopped";protocol["elapsed_seconds"]=time.perf_counter()-start;b.atomic_json(b.OUT/"streaming_resume_protocol.json",protocol);b.atomic_json(b.OUT/"progress.json",{"status":"completed_and_stopped","new_training_runs_this_resume":new_train,"cumulative_new_2d_training_runs":1+new_train,"elapsed_seconds":time.perf_counter()-start});print("completed_and_stopped",b.OUT,flush=True)
    except Exception:
        err={"status":"streaming_resume_failed_and_stopped_without_restart","elapsed_seconds":time.perf_counter()-start,"traceback":traceback.format_exc()};b.atomic_json(b.OUT/"streaming_resume_failure.json",err);b.atomic_json(b.OUT/"progress.json",err);print(err["traceback"],flush=True);raise

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--finalize-only",action="store_true");args=parser.parse_args()
    finalize_only() if args.finalize_only else main()