"""One-pass, gradient-free error attribution for the fixed G_5_2p5 checkpoint."""
from __future__ import annotations
import csv, hashlib, json, math, os, time, traceback
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fouryear_data import build_data
from run_fouryear_threeview import z_geometry
from run_fouryear_xyz_projection import dense_prob
from label_bandwidth_stage_b import peaks, match_points, lock_gpu
from label_bandwidth_decoder_v2 import LabelBandwidthDecoderV2
from label_bandwidth_decoder_fit_once import Cache, state_hash, truth_counts
from label_bandwidth_mid_comparison import GaussianTargets, model_for, ball_mask
from mining_features import build as mining_build

ROOT=Path(__file__).resolve().parents[1]
MID=ROOT/"results/label_bandwidth_stage_b/mid_bandwidth_comparison_v1"
NARROW=ROOT/"results/label_bandwidth_stage_b/decoder_nine_day_fit_once/hash_fixed_attempt"
OUT=ROOT/"results/label_bandwidth_stage_b/decoder_5m_error_attribution_v1"
TASK="decoder_5m_error_attribution_once"

def atomic(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8");tmp.replace(path)
def write_csv(path,rows):
    if not rows:return
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ent(a):
    a=np.asarray(a,dtype=np.float64);v=a[a>0]
    return float(-(v*np.log(v)).sum())
def run():
    OUT.mkdir(parents=True,exist_ok=True);t0=time.perf_counter();soft=float(os.environ.get("RUN_BUDGET_SECONDS","160"));forward=0
    try:
        gpu=lock_gpu()
        if not torch.cuda.is_available() or "RTX 4080 SUPER" not in torch.cuda.get_device_name(0):raise RuntimeError("target GPU unavailable")
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision("highest")
        proto=json.loads((MID/"protocol.json").read_text(encoding="utf8"));oldres=json.loads((MID/"result_G_5_2p5.json").read_text(encoding="utf8"));narrow=json.loads((NARROW/"protocol.json").read_text(encoding="utf8"))
        data=build_data();ze,thick,w,cuts,agg=z_geometry(data);days=np.asarray(data.days,dtype=str);ids=[]
        for d in proto["dates"]:
            ix=np.flatnonzero(days==d)
            if len(ix)!=1:raise RuntimeError(f"date mismatch: {d}")
            ids.append(int(ix[0]))
        dev=torch.device("cuda");cache=Cache(data,ids,ze,dev)
        if cache.input_sha!=proto["input_sha256"] or data.metadata["source_sha256"]!=proto["source_sha256"]:raise RuntimeError("frozen source/input identity mismatch")
        mf,_,_=mining_build(data.days,data.splits["train"]);mining_np=mf[ids].astype(np.float32)
        mining_sha=hashlib.sha256(mining_np.tobytes()).hexdigest()
        if mining_sha!=proto["mining_sha256"]:raise RuntimeError("frozen mining identity mismatch")
        mining=torch.from_numpy(mining_np).to(dev)
        means=data.counts.sum((2,3),dtype=np.float64)[np.asarray(data.splits["train"],int)].mean(0)
        ckpt=torch.load(MID/"diagnostic_G_5_2p5.pt",map_location="cpu",weights_only=False)
        if ckpt.get("successful_updates")!=1000 or 1000 not in ckpt.get("states",{}):raise RuntimeError("checkpoint is not the required successful 1000-step state")
        model=model_for(data,ze,thick,agg,means,dev);model.load_state_dict(ckpt["states"][1000],strict=True)
        model.eval();target=GaussianTargets(data,ze,5.,2.5)
        source_rows=[]
        for ev in data.events:
            for e in ev:
                if e[0] in (2,3):source_rows.append(str(e[5]))
        daily=[];parts=[];peak_rows=[];fp_strength=[];tot={"xy_ce":0.,"xy_h":0.,"z_ce":0.,"z_h":0.,"n":0.,"nll_xy":0.,"nll_z":0.,"nll_n":0.};ball={g:{r:{"q":0.,"p":0.,"mu":0.,"days":0} for r in (10,20)} for g in (2,3)};tp=fp=fn=0
        with torch.inference_mode():
            for i in ids:
                if time.perf_counter()-t0>soft:raise TimeoutError("160-second attribution budget exceeded")
                mu,lxy,lrz=model(*cache.batch([i],mining));forward+=1;mu,p=dense_prob(mu,lxy,lrz)
                m=mu[0].float().cpu().numpy();pp=p[0].float().cpu().numpy()
                ev=[e for e in data.events[i] if e[0] in (2,3)];Ns={g:sum(float(e[4]) for e in ev if e[0]==g) for g in (2,3)}
                pred=peaks(m[2]*pp[2]+m[3]*pp[3],data.x_edges,data.y_edges,ze);matches=match_points(ev,pred,10.);tp+=len(matches);fp+=len(pred)-len(matches);fn+=len(ev)-len(matches)
                mi_to_event={j:k for k,j,_ in matches}; maxden=max((x[3] for x in pred),default=0.)
                for j,x in enumerate(pred):
                    nearest=min((float(np.linalg.norm(np.asarray(x[:3])-np.asarray(e[6:9]))) for e in ev),default=None)
                    peak_rows.append({"date":str(days[i]),"x_m":x[0],"y_m":x[1],"z_m":x[2],"density_height":x[3],"relative_height":x[3]/maxden if maxden else None,"matched_source_row":str(ev[mi_to_event[j]][5]) if j in mi_to_event else "","nearest_truth_distance_m":nearest,"is_false_positive":j not in mi_to_event,"zero_event_day":not ev})
                    if j not in mi_to_event:fp_strength.append((x[3]/maxden if maxden else 0.,not ev))
                row={"date":str(days[i]),"N_C":Ns[2],"N_D":Ns[3],"N_CD":Ns[2]+Ns[3],"mu_C":float(m[2]),"mu_D":float(m[3]),"mu_CD":float(m[2]+m[3]),"abs_error_C":abs(float(m[2])-Ns[2]),"abs_error_D":abs(float(m[3])-Ns[3]),"abs_error_CD":abs(float(m[2]+m[3])-Ns[2]-Ns[3]),"zero_CD_day":not ev,"peak_count":len(pred),"peak_tp":len(matches),"peak_fp":len(pred)-len(matches),"peak_fn":len(ev)-len(matches),"matched_distances_m":";".join(str(z[2]) for z in matches)}
                for g in (2,3):
                    if Ns[g]<=0:continue
                    q=target.aggregate([i])[(i,g)]/Ns[g];qxy=q.sum(0);cexy=float(-(qxy*lxy[0,g].float().cpu().numpy()).sum());hxy=ent(qxy);cez=float(-(q*lrz[0,g].float().cpu().numpy()).sum());hz=ent(q)-hxy
                    raw=[e for e in ev if e[0]==g]
                    nlxy=sum(-float(e[4])*float(lxy[0,g,e[2],e[3]]) for e in raw);nlz=sum(-float(e[4])*float(lrz[0,g,e[1],e[2],e[3]]) for e in raw)
                    parts.append({"date":str(days[i]),"level":"C" if g==2 else "D","N_g":Ns[g],"CE_XY":cexy,"H_XY":hxy,"KL_XY":cexy-hxy,"CE_Z_given_XY":cez,"H_Z_given_XY":hz,"KL_Z_given_XY":cez-hz,"NLL_XY":nlxy,"NLL_Z_given_XY":nlz})
                    for key,val in (("xy_ce",cexy),("xy_h",hxy),("z_ce",cez),("z_h",hz)):tot[key]+=Ns[g]*val
                    tot["n"]+=Ns[g];tot["nll_xy"]+=nlxy;tot["nll_z"]+=nlz;tot["nll_n"]+=Ns[g]
                    for r in (10,20):
                        mask=ball_mask(data,ze,raw,r);ball[g][r]["q"]+=float(q[mask].sum());ball[g][r]["p"]+=float(pp[g][mask].sum());ball[g][r]["mu"]+=float(m[g])*float(pp[g][mask].sum());ball[g][r]["days"]+=1
                daily.append(row)
                del mu,lxy,lrz,p,m,pp
        # Compare complete nine-day aggregates to the already-recorded metrics.
        oldbasic=oldres.get("basic",{});oldcommon=oldres.get("common",{});oldcd=oldcommon.get("CD",{})
        comparisons={"peak_tp":{"actual":tp,"expected":oldcommon.get("peak_tp")},"peak_fp":{"actual":fp,"expected":oldcommon.get("peak_fp")},"peak_fn":{"actual":fn,"expected":oldcommon.get("peak_fn")},"count_mae_CD":{"actual":float(np.mean([r["abs_error_CD"] for r in daily])),"expected":oldbasic.get("count_mae_CD")},"raw_event_nll":{"actual":(tot["nll_xy"]+tot["nll_z"])/max(1,tot["nll_n"]),"expected":oldcd.get("raw_event_nll")}}
        def same(v):return v["expected"] is not None and abs(float(v["actual"])-float(v["expected"]))<=1e-4
        for v in comparisons.values():v["match_tolerance_1e-4"]=same(v)
        match=all(v["match_tolerance_1e-4"] for v in comparisons.values())
        klxy=(tot["xy_ce"]-tot["xy_h"])/max(1,tot["n"]);klz=(tot["z_ce"]-tot["z_h"])/max(1,tot["n"])
        spatial_expected=oldbasic.get("true_KL_CE_minus_H")
        comparisons["spatial_KL_sum"]={"actual":klxy+klz,"expected":spatial_expected,"match_tolerance_1e-4":spatial_expected is not None and abs(klxy+klz-float(spatial_expected))<=1e-4}
        fp_bins=[]
        for lo,hi in ((.01,.05),(.05,.10),(.10,.50),(.50,1.0000001)):
            vals=[z for z in fp_strength if lo<=z[0]<hi]
            fp_bins.append({"relative_height_interval":f"[{lo:.0%},{min(hi,1):.0%}{']' if hi>1 else ')'}","count":len(vals),"nonzero_day":sum(not z[1] for z in vals),"zero_day":sum(z[1] for z in vals),"fraction_of_false_positives":len(vals)/max(1,fp)})
        ball_out={}
        for g in (2,3):
            ball_out["C" if g==2 else "D"]={str(r):{"label_conditional_mass_per_event_day":ball[g][r]["q"]/max(1,ball[g][r]["days"]),"prediction_conditional_mass_per_event_day":ball[g][r]["p"]/max(1,ball[g][r]["days"]),"prediction_absolute_count_mass_per_event_day":ball[g][r]["mu"]/max(1,ball[g][r]["days"]),"event_days":ball[g][r]["days"]} for r in (10,20)}
        write_csv(OUT/"daily_errors.csv",daily);write_csv(OUT/"spatial_parts.csv",parts);write_csv(OUT/"actual_peaks.csv",peak_rows)
        summary={"task_id":TASK,"status":"completed_and_stopped" if match else "completed_reproduction_mismatch_stopped","stage":"single_nine_day_inference","dates":[str(days[i]) for i in ids],"checkpoint":"diagnostic_G_5_2p5.pt states[1000]","successful_updates_in_checkpoint":ckpt["successful_updates"],"forward_calls":forward,"optimizer_steps":0,"formal_B1_started":False,"reproduction_match":match,"reproduction_differences":comparisons,"peak_tp_fp_fn":[tp,fp,fn],"spatial_KL_XY":klxy,"spatial_KL_Z_given_XY":klz,"spatial_KL_sum":klxy+klz,"raw_event_NLL_XY":tot["nll_xy"]/max(1,tot["nll_n"]),"raw_event_NLL_Z_given_XY":tot["nll_z"]/max(1,tot["nll_n"]),"raw_event_NLL_sum":(tot["nll_xy"]+tot["nll_z"])/max(1,tot["nll_n"]),"weak_false_peaks":fp_bins,"ball_mass":ball_out,"gpu":gpu,"elapsed_seconds":time.perf_counter()-t0}
        atomic(OUT/"summary.json",summary)
        # Single static diagnostic figure.
        fig,ax=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
        x=np.arange(len(daily));ax[0].plot(x,[r["N_CD"] for r in daily],"o-",label="Observed C+D");ax[0].plot(x,[r["mu_CD"] for r in daily],"s-",label="Predicted μ C+D");ax[0].set_xticks(x,[r["date"][5:] for r in daily],rotation=45);ax[0].legend();ax[0].set_title("Daily event totals")
        weights=np.array([r["N_g"] for r in parts]);ax[1].bar(["XY","Z|XY"],[(sum(r["N_g"]*r["KL_XY"] for r in parts)/max(1,weights.sum())),(sum(r["N_g"]*r["KL_Z_given_XY"] for r in parts)/max(1,weights.sum()))]);ax[1].set_title("Event-weighted spatial KL")
        ax[2].bar([r["relative_height_interval"] for r in fp_bins],[r["count"] for r in fp_bins]);ax[2].set_title("False peaks by relative height");ax[2].tick_params(axis="x",rotation=30)
        fig.savefig(OUT/"error_breakdown.png",dpi=160,facecolor="white");plt.close(fig)
        with (MID/"training_curves.csv").open(encoding="utf-8-sig",newline="") as f:curves=list(csv.DictReader(f))
        text=("# 5/2.5m九日误差归因\n\n"+f"重现核验：{'一致' if match else '重现不一致，归因暂不可确认'}；C+D峰TP/FP/FN={tp}/{fp}/{fn}。空间KL分解为XY {klxy:.6f}、Z|XY {klz:.6f}；事件位置NLL XY {summary['raw_event_NLL_XY']:.6f}、Z|XY {summary['raw_event_NLL_Z_given_XY']:.6f}。误峰弱峰区间统计见summary.json。\n\n"+f"按逐日次数绝对误差最大定位：{max(daily,key=lambda r:r['abs_error_CD'])['date']}；分级最大误差分别为C {max(daily,key=lambda r:r['abs_error_C'])['date']}、D {max(daily,key=lambda r:r['abs_error_D'])['date']}。既有5/2.5m标签自解码F1=1、oracle总数峰6/535/3属于已有诊断证据；训练曲线末端共{len(curves)}条记录。当前诊断只描述误差，不证明优化、容量或输入信息不足为原因。参数更新为0，正式B1未启动。\n")
        (OUT/"结论_中文.md").write_text(text,encoding="utf8")
        return summary
    except Exception:
        atomic(OUT/"summary.json",{"task_id":TASK,"status":"failed_and_stopped","stage":"single_nine_day_inference","forward_calls":forward,"optimizer_steps":0,"formal_B1_started":False,"elapsed_seconds":time.perf_counter()-t0,"traceback":traceback.format_exc()});raise