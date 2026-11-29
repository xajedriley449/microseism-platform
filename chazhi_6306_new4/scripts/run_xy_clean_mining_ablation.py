"""纯XY N/P配对训练入口；支持预检、原子恢复与只读收尾分派。"""
from __future__ import annotations

import argparse, csv, hashlib, json, os, random, sys, time, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import numpy as np
import torch

from run_xy_hotspot_decoder import setup
from xy_clean_mining_ablation import event_sum_loss, paired_models, parameter_count, shared_parameters_equal

TITLE = "纯XY干净起点：无采动与目标日采动匹配对照"
TASK_ID = "xy_clean_mining_ablation_v1"
PLAN_HASH = "30159b33847d15e98ccce3a2862859e8da917fd610c2731e2c7b35c34f86116d"
OUT = ROOT / "results/xy_clean_mining_ablation_v1"
CK = OUT / "checkpoints"
SEEDS = (42, 43, 44)
MODELS = ("N", "P")
GPU = {}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path, obj): Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
def write_csv(path, rows):
    rows = list(rows); fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)


def valid_days(data, split):
    return [int(i) for i in data.splits[split] if i >= 9 and data.counts[i, 2:4].sum() > 0]


def get_batch(data, ids):
    ii = torch.as_tensor(ids, device="cuda")
    offsets = torch.arange(-9, 0, device="cuda")
    return GPU["frames"][ii[:, None] + offsets], GPU["mining"][ii], GPU["target"][ii]


def forward(model_name, model, x, mining, log_area):
    return model(x, log_area) if model_name == "N" else model(x, mining, log_area)


def validation(model_name, model, data, ids, micro):
    model.eval(); numerator = denominator = 0.0
    log_area = GPU["log_area"]
    with torch.inference_mode():
        for a in range(0, len(ids), micro):
            x, mining, target = get_batch(data, ids[a:a + micro])
            with torch.autocast("cuda", dtype=torch.float16):
                num, den = event_sum_loss(forward(model_name, model, x, mining, log_area), target)
            numerator += float(num); denominator += float(den)
    return numerator / denominator


def checkpoint_payload(model_name, seed, model, optimizer, scaler, epoch, next_batch,
                       steps, best_val, best_epoch, bad_epochs, history,
                       epoch_num=0.0, epoch_den=0.0, training_complete=False):
    return {
        "title": TITLE, "task_id": TASK_ID, "plan_hash": PLAN_HASH,
        "model_id": model_name, "seed": seed, "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
        "epoch": epoch, "next_batch": next_batch, "optimizer_steps": steps,
        "best_val": best_val, "best_epoch": best_epoch, "bad_epochs": bad_epochs,
        "history": history, "epoch_numerator": epoch_num, "epoch_denominator": epoch_den,
        "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all(),
        "rng_numpy": np.random.get_state(), "rng_python": random.getstate(),
        "training_complete": training_complete,
    }


def atomic_save(payload, path):
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    torch.save(payload, tmp)
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 19: raise
            time.sleep(.1 * (attempt + 1))


def initialize(data, frames, mining, trace, mining_meta):
    OUT.mkdir(parents=True, exist_ok=True); CK.mkdir(exist_ok=True)
    protected = [
        ROOT / ".ai-bridge/current-plan.md", ROOT / "data/source/events_local.csv",
        ROOT / "config/domain.json", ROOT / "results/xy_hotspot_decoder_v1/checkpoints/grid_best.pt",
        ROOT / "results/xy_hotspot_decoder_v1/prediction_cache/new_fields.npz",
    ]
    protected = [p for p in protected if p.exists()]
    manifest = {str(p.relative_to(ROOT)): sha(p) for p in protected}
    protocol = {
        "title": TITLE, "task_id": TASK_ID, "plan_hash": PLAN_HASH,
        "models": {"N": "structural no-mining: fusion 8->16", "P": "full existing 20-channel mining package: fusion 28->16"},
        "seeds": list(SEEDS), "history": "D-9..D-1 log1p raw AB/CD, train-only normalization",
        "target": "raw target-day CD counts; event-weighted spatial NLL",
        "optimizer": {"name": "Adam", "lr": .001, "weight_decay": 0, "clip": 5},
        "effective_batch_days": 16, "max_epochs": 50, "patience": 8, "min_delta": 1e-7,
        "mining_P": "existing complete 20-channel package; includes D actual_as_plan proxy",
        "mining_N": "absent from constructor, forward signature, parameters and data dependency",
        "forbidden": ["Z", "geology", "hotspot decoder", "history residual", "new loss", "bandwidth search", "moving crop", "hard mining mask"],
        "mining_metadata": mining_meta,
    }
    if (OUT / "protocol.json").exists():
        old = json.loads((OUT / "protocol.json").read_text(encoding="utf8"))
        if old["plan_hash"] != PLAN_HASH: raise RuntimeError("已有目录计划哈希不符")
    else:
        dump(OUT / "protocol.json", protocol)
        dump(OUT / "source_protection_manifest.json", {"before": manifest})
        write_csv(OUT / "feature_time_audit.csv", trace)
        train = valid_days(data, "train")
        write_csv(OUT / "train_event_manifest.csv", [
            {"date": str(data.days[i]), "source_row": str(e[5]), "level": "ABCD"[e[0]]}
            for i in train for e in data.events[i] if e[0] >= 2
        ])
    for seed in SEEDS:
        initial = CK / f"paired_seed{seed}_initial.pt"
        if not initial.exists():
            n, p = paired_models(seed)
            x = torch.as_tensor(np.stack([frames[0:9], frames[1:10]]), dtype=torch.float32)
            c = torch.as_tensor(mining[9:11], dtype=torch.float32)
            la = torch.zeros(data.areas.shape)
            with torch.inference_mode(): diff = float((n(x, la) - p(x, c, la)).abs().max())
            atomic_save({"title": TITLE, "task_id": TASK_ID, "plan_hash": PLAN_HASH, "seed": seed,
                         "N": n.state_dict(), "P": p.state_dict(), "shared_equal": shared_parameters_equal(n, p),
                         "initial_output_max_abs_diff": diff, "parameters_N": parameter_count(n), "parameters_P": parameter_count(p)}, initial)


def preflight(data, frames, mining):
    rows=[]; log_area=torch.zeros(data.areas.shape, device="cuda")
    ids=valid_days(data,"train")[:16]
    for seed in SEEDS:
        init=torch.load(CK/f"paired_seed{seed}_initial.pt", map_location="cpu", weights_only=False)
        for name in MODELS:
            n,p=paired_models(seed); model=(n if name=="N" else p); model.load_state_dict(init[name]); model.cuda().train()
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t0=time.perf_counter()
            x,c,y=get_batch(data,ids)
            with torch.autocast("cuda",dtype=torch.float16): num,den=event_sum_loss(forward(name,model,x,c,log_area),y); loss=num/den
            loss.backward(); torch.cuda.synchronize()
            grads={k:float(v.grad.abs().sum()) if v.grad is not None else 0.0 for k,v in model.named_parameters()}
            if not all(np.isfinite(list(grads.values()))) or not all(v>0 for v in grads.values()): raise RuntimeError(f"{name}{seed} 梯度路径失败")
            rows.append({"model":name,"seed":seed,"microbatch":16,"seconds":time.perf_counter()-t0,"peak_MiB":torch.cuda.max_memory_allocated()/2**20,"optimizer_steps":0,"all_parameter_gradients_positive":1})
    write_csv(OUT/"preflight.csv",rows)
    dump(OUT/"preflight.json",{"status":"passed","formal_training_runs":0,"optimizer_steps":0,"microbatch":16,"rows":len(rows),"gpu":torch.cuda.get_device_name(0)})


def train_one(model_name, seed, data, micro=16):
    last_path=CK/f"{model_name}_seed{seed}_last.pt"; best_path=CK/f"{model_name}_seed{seed}_best.pt"
    if last_path.exists():
        state=torch.load(last_path,map_location="cpu",weights_only=False)
        if state.get("plan_hash") != PLAN_HASH: raise RuntimeError("checkpoint计划不符")
        if state.get("training_complete"): return state
    init=torch.load(CK/f"paired_seed{seed}_initial.pt",map_location="cpu",weights_only=False)
    n,p=paired_models(seed); model=(n if model_name=="N" else p); model.load_state_dict(init[model_name]); model.cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3); scaler=torch.cuda.amp.GradScaler()
    td=valid_days(data,"train"); vd=valid_days(data,"validation")
    if last_path.exists():
        q=torch.load(last_path,map_location="cpu",weights_only=False); model.load_state_dict(q["state_dict"]);optimizer.load_state_dict(q["optimizer"]);scaler.load_state_dict(q["scaler"])
        epoch=q["epoch"];next_batch=q["next_batch"];steps=q["optimizer_steps"];best=q["best_val"];best_epoch=q["best_epoch"];bad=q["bad_epochs"];history=q["history"];enum=q["epoch_numerator"];eden=q["epoch_denominator"]
    else:
        best=validation(model_name,model,data,vd,micro);best_epoch=0;bad=steps=0;history=[{"model":model_name,"seed":seed,"epoch":0,"train_nll":"NA","validation_nll":best,"optimizer_steps":0}];epoch=1;next_batch=0;enum=eden=0.0
        atomic_save({"title":TITLE,"task_id":TASK_ID,"plan_hash":PLAN_HASH,"model_id":model_name,"seed":seed,"state_dict":model.state_dict(),"epoch":0,"validation_nll":best},best_path)
    started=time.perf_counter()
    while epoch<=50 and bad<8:
        model.train(); order=np.random.default_rng(seed*1000+epoch).permutation(td)
        batches=[list(map(int,order[a:a+16])) for a in range(0,len(order),16)]
        for bi in range(next_batch,len(batches)):
            ids=batches[bi]; denominator=sum(int(data.counts[i,2:4].sum()) for i in ids);optimizer.zero_grad(set_to_none=True);batch_num=0.0
            for a in range(0,len(ids),micro):
                x,c,y=get_batch(data,ids[a:a+micro])
                with torch.autocast("cuda",dtype=torch.float16): num,_=event_sum_loss(forward(model_name,model,x,c,GPU["log_area"]),y); loss=num/denominator
                scaler.scale(loss).backward();batch_num+=float(num.detach())
            scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(optimizer);scaler.update();steps+=1;enum+=batch_num;eden+=denominator
            payload=checkpoint_payload(model_name,seed,model,optimizer,scaler,epoch,bi+1,steps,best,best_epoch,bad,history,enum,eden,False);atomic_save(payload,last_path)
        val=validation(model_name,model,data,vd,micro)
        if val<best-1e-7:
            best=val;best_epoch=epoch;bad=0;atomic_save({"title":TITLE,"task_id":TASK_ID,"plan_hash":PLAN_HASH,"model_id":model_name,"seed":seed,"state_dict":model.state_dict(),"epoch":epoch,"validation_nll":val},best_path)
        else: bad+=1
        history.append({"model":model_name,"seed":seed,"epoch":epoch,"train_nll":enum/eden,"validation_nll":val,"optimizer_steps":steps})
        write_csv(OUT/f"{model_name}_seed{seed}_training_history.csv",history)
        complete=bad>=8 or epoch==50; payload=checkpoint_payload(model_name,seed,model,optimizer,scaler,epoch+1,0,steps,best,best_epoch,bad,history,0,0,complete);payload["selected_epoch"]=best_epoch;payload["elapsed_seconds_this_process"]=time.perf_counter()-started;atomic_save(payload,last_path)
        print(json.dumps({"model":model_name,"seed":seed,"epoch":epoch,"best_epoch":best_epoch,"validation_nll":val,"best":best,"bad":bad,"steps":steps}),flush=True)
        epoch+=1;next_batch=0;enum=eden=0.0
    return torch.load(last_path,map_location="cpu",weights_only=False)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--preflight",action="store_true");ap.add_argument("--resume",action="store_true");ap.add_argument("--finalize-only",action="store_true");args=ap.parse_args()
    if args.finalize_only:
        from finalize_xy_clean_mining_ablation import main as finalize
        return finalize()
    data,frames,mining,trace,mining_meta=setup();initialize(data,frames,mining,trace,mining_meta)
    GPU.update(frames=torch.as_tensor(frames,device="cuda"),mining=torch.as_tensor(mining,device="cuda"),target=torch.as_tensor(data.counts[:,2:4].sum(1),device="cuda",dtype=torch.float32),log_area=torch.zeros(data.areas.shape,device="cuda"))
    assert len(valid_days(data,"train"))==164 and sum(int(data.counts[i,2:4].sum()) for i in valid_days(data,"train"))==515
    preflight(data,frames,mining)
    if args.preflight: print(json.dumps({"status":"preflight_passed","microbatch":16}));return
    runs=[]
    for seed in SEEDS:
        for name in MODELS:
            state=train_one(name,seed,data);runs.append({"model":name,"seed":seed,"selected_epoch":state["best_epoch"],"last_epoch":state["epoch"]-1,"optimizer_steps":state["optimizer_steps"],"training_complete":state["training_complete"]})
    write_csv(OUT/"training_runs.csv",runs);dump(OUT/"training_complete.json",{"status":"trained_waiting_for_finalize","formal_training_runs":6,"runs":runs})
    print(json.dumps({"status":"trained_waiting_for_finalize","runs":runs}),flush=True)


if __name__=="__main__": main()