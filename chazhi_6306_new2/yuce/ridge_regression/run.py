"""用历史目录统计量回归 6306 次日最大能量事件。"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
START = date(2022, 1, 1)
END = date(2022, 7, 1)
HISTORY_WINDOWS = (1, 3, 7)
ALPHAS = (.1, 1., 10., 100.)
DAY = timedelta(days=1)
HIGH = 100_000
PRED_COLUMNS = ("x_m", "y_m", "z_m", "hour", "log10_energy_j")
FEATURES = ("log1p_count", "log1p_sum_j", "log10_max_j", "count_ge_1e4_j",
            "mean_x_m", "mean_y_m", "mean_z_m", "sd_x_m", "sd_y_m", "sd_z_m",
            "peak_x_m", "peak_y_m", "peak_z_m", "peak_hour_sin", "peak_hour_cos",
            "catalog_empty", "spread_missing")


@dataclass(frozen=True)
class Event:
    day: date
    row: int
    xyz: tuple
    hour: float
    energy: float

    def target(self):
        return np.array((*self.xyz, self.hour, np.log10(self.energy)))


def read_catalog(path):
    groups = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            day = date.fromisoformat(row["source_day"])
            if not START <= day < END:
                raise ValueError(f"目录含有 2022 上半年以外的日期 {day}")
            if row["inside"] == "0":
                continue
            if row["inside"] != "1":
                raise ValueError("inside 只能为 0 或 1")
            xyz = tuple(float(row[a+"_m"]) for a in "xyz")
            hour, energy = float(row["time_hours"]), float(row["energy_j"])
            event = Event(day, int(row["source_index"]), xyz, hour, energy)
            key = (day, event.row)
            if (key in seen or not np.isfinite((*xyz, hour, energy)).all()
                    or not 0 <= hour < 24 or energy <= 0):
                raise ValueError(f"重复或无效目录记录 {key}")
            seen.add(key)
            groups[day].append(event)
    return groups


def peak(events):
    # 并列时先取较早的事件，再取 HTML 内的较早行。
    return min(events, key=lambda e: (-e.energy, e.day, e.hour, e.row), default=None)


def angles(hour):
    theta = np.asarray(hour) * (2*np.pi/24)
    return np.sin(theta), np.cos(theta)


def window_features(events):
    if not events:
        return np.array([0, 0, np.nan, 0, *([np.nan]*11), 1, 1])
    xyz = np.array([e.xyz for e in events])
    energies = np.array([e.energy for e in events])
    p = peak(events)
    spread = xyz.std(axis=0) if len(events) > 1 else np.full(3, np.nan)
    return np.array([np.log1p(len(events)), np.log1p(energies.sum()), np.log10(p.energy),
                     (energies >= 1e4).sum(), *xyz.mean(axis=0), *spread,
                     *p.xyz, *angles(p.hour), 0, int(len(events) < 2)])


def sample(groups, day, k):
    # 由远到近，最后一个窗口 [D-3,D)。相邻窗口相差一天。
    windows = []
    for lag in range(k-1, -1, -1):
        end = day - lag*DAY
        events = [e for offset in (3, 2, 1) for e in groups.get(end-offset*DAY, ())]
        windows.append(window_features(events))
    history = [e for lag in range(k+2, 0, -1) for e in groups.get(day-lag*DAY, ())]
    recency = 24*(day-history[-1].day).days-max(e.hour for e in groups[history[-1].day]) if history else np.nan
    return np.r_[np.concatenate(windows), np.log1p(recency), int(not history)]


def calendar():
    span = (END-START).days
    validation = START + int(.70*span)*DAY
    test = START + int(.85*span)*DAY
    dates = [START+i*DAY for i in range(span)]
    split = ["train" if d<validation else "validation" if d<test else "test" for d in dates]
    return dates, split


def clock(sine, cosine, fallback):
    h = np.mod(np.arctan2(sine,cosine)*24/(2*np.pi),24)
    return np.where(np.hypot(sine,cosine) < 1e-8,fallback,h)


def static_prediction(y):
    result = np.median(y,axis=0)
    s,c = angles(y[:,3])
    result[3] = clock(s.mean(),c.mean(),12.)
    return result


def fit_predict(x_train, y_train, x_query, alpha, clock_fallback):
    # 全空特征用 0，其余用训练段中位数。
    fill = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.
                     for col in x_train.T])
    def impute(x):
        return np.where(np.isfinite(x),x,fill)
    scaler = StandardScaler().fit(impute(x_train))
    s,c = angles(y_train[:,3])
    train_target = np.column_stack((y_train[:,:3],y_train[:,4],s,c))
    model = Ridge(alpha=alpha).fit(scaler.transform(impute(x_train)),train_target)
    p = model.predict(scaler.transform(impute(x_query)))
    return np.column_stack((p[:,:3],clock(p[:,4],p[:,5],clock_fallback),p[:,3]))


def errors(y, prediction):
    delta = np.abs(y-prediction)
    return np.column_stack((np.linalg.norm(delta[:,:3],axis=1),
                            np.minimum(delta[:,3],24-delta[:,3]),delta[:,4],
                            delta[:,:3],delta[:,3]))


def metrics(y, prediction):
    if not len(y):
        return {"n":0,"xyz_mae_m":None,"xyz_median_m":None,"x_mae_m":None,
                "y_mae_m":None,"z_mae_m":None,"clock_mae_h":None,
                "elapsed_hour_mae_h":None,"log_energy_mae":None}
    d = errors(y,prediction)
    return {"n":len(y),"xyz_mae_m":float(d[:,0].mean()),"xyz_median_m":float(np.median(d[:,0])),
            "x_mae_m":float(d[:,3].mean()),"y_mae_m":float(d[:,4].mean()),"z_mae_m":float(d[:,5].mean()),
            "clock_mae_h":float(d[:,1].mean()),"elapsed_hour_mae_h":float(d[:,6].mean()),
            "log_energy_mae":float(d[:,2].mean())}


def persistence(groups, day, k, fallback):
    for lag in range(1,k+3):
        p = peak(groups.get(day-lag*DAY,()))
        if p is not None:
            return p.target(), False
    return fallback, True


def write_csv(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out):
    source = ROOT/"data/events_2022H1.csv"
    groups = read_catalog(source)
    dates, splits = calendar()
    warmup = max(HISTORY_WINDOWS)+2
    labels = [peak(groups.get(day,())) for day in dates]
    y = np.array([p.target() if p else np.full(5,np.nan) for p in labels])
    eligible = np.arange(len(dates))>=warmup
    has_target = np.isfinite(y[:,0])
    masks = {s:eligible & (np.array(splits)==s) for s in ("train","validation","test")}
    train, val = (masks[s]&has_target for s in ("train","validation"))
    if min(train.sum(),val.sum(),(masks["test"]&has_target).sum()) == 0:
        raise ValueError("分段后至少一段没有可评分标签")
    static = static_prediction(y[train])
    features = {k:np.array([sample(groups,d,k) for d in dates]) for k in HISTORY_WINDOWS}

    # 位置、钟点和对数能量各占同等权重，以预先声明的单位尺度归一化。
    scales = np.array([100.,6.,1.])
    candidates = []
    for k,x in features.items():
        for alpha in ALPHAS:
            predicted = fit_predict(x[train],y[train],x[val],alpha,static[3])
            score = float((errors(y[val],predicted)[:,:3]/scales).mean())
            candidates.append(dict(history_windows=k,history_days=k+2,alpha=alpha,selection_score=score,
                                   **metrics(y[val],predicted)))
    selected = min(candidates,key=lambda r:(r["selection_score"],r["history_windows"],-r["alpha"]))
    k, alpha = selected["history_windows"],selected["alpha"]
    x = features[k]
    ridge = fit_predict(x[train],y[train],x,alpha,static[3])
    recent, used_fallback = zip(*(persistence(groups,d,k,static) for d in dates))
    predictions = {"train_static":np.tile(static,(len(dates),1)),
                   "recent_daily_peak":np.array(recent),"ridge_regression":ridge}
    summaries, by_day, audit = [], [], []
    for i, (day, split, target) in enumerate(zip(dates,splits,labels)):
        audit.append(dict(day=day.isoformat(),split=split,eligible_history=bool(eligible[i]),
                          catalog_events=len(groups.get(day,())),target_available=bool(target),
                          target_source_index=target.row if target else "",
                          target_energy_j=target.energy if target else ""))
        if split == "train" or not eligible[i]:
            continue
        for name, p in predictions.items():
            row = dict(day=day.isoformat(),split=split,model=name,target_available=bool(target),
                       persistence_fallback=name=="recent_daily_peak" and used_fallback[i],
                       target_source_index=target.row if target else "",
                       actual_energy_j=target.energy if target else "",pred_energy_j=float(10**p[i,4]))
            for j,col in enumerate(PRED_COLUMNS):
                row[f"true_{col}"] = y[i,j] if target else ""
                row[f"pred_{col}"] = p[i,j]
            row["xyz_error_m"],row["clock_error_h"],row["log_energy_abs_error"] = (
                errors(y[i:i+1],p[i:i+1])[0,:3] if target else ("","",""))
            by_day.append(row)
    for split in ("validation","test"):
        for name,p in predictions.items():
            for group,mask in (("all_labeled",has_target),("energy_ge_1e5_j",has_target&(y[:,4]>=5))):
                take = masks[split]&mask
                summaries.append(dict(split=split,model=name,group=group,**metrics(y[take],p[take])))

    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"calendar_audit.csv",audit)
    write_csv(out/"validation_candidates.csv",candidates)
    write_csv(out/"predictions.csv",by_day)
    write_csv(out/"metrics.csv",summaries)
    info = dict(catalog_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                provenance=json.loads((ROOT/"data/provenance.json").read_text(encoding="utf-8")),
                events=sum(map(len,groups.values())),calendar_days=len(dates),recorded_days=int(has_target.sum()),
                highest_catalog_energy_j=max(e.energy for g in groups.values() for e in g),
                split={s:dict(start=dates[np.flatnonzero(np.array(splits)==s)[0]].isoformat(),
                              end_exclusive=(dates[np.flatnonzero(np.array(splits)==s)[-1]]+DAY).isoformat(),
                              eligible_days=int(m.sum()),labels=int((m&has_target).sum()),
                              eligible_unlabeled_days=int((m&~has_target).sum()))
                       for s,m in masks.items()},
                selected=selected,validation_scales={"xyz_m":100,"clock_h":6,"log10_energy":1},
                feature_order=list(FEATURES),final_columns=["log1p_hours_since_last_event","history_empty"],
                test_labeled=[r for r in summaries if r["split"]=="test" and r["group"]=="all_labeled"])
    (out/"run.json").write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({k:info[k] for k in ("events","recorded_days","split","selected","test_labeled")},
                     ensure_ascii=False,indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"results")
    run(p.parse_args().out)


if __name__=="__main__":
    main()
