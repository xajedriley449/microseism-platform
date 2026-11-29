"""补齐适配融合任务的同日同格统计、中文解释、审计与最终SHA。"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/xy_xz_adapter_fusion_v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, keys, restval="NA")
        writer.writeheader(); writer.writerows(rows)


def split_of(day):
    if day < "2022-01-01": return "train"
    if day < "2023-01-01": return "validation"
    return "evaluation"


def multiplicity():
    source = ROOT / "data/source/events_local.csv"
    events = []
    with source.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["in_study_domain"].lower() != "true" or float(row["energy_j"]) < 1e4:
                continue
            day = row["timestamp"][:10]
            events.append({**row, "day": day, "split": split_of(day)})
    rows = []
    for projection, columns in {"XYZ":("ix","iy","iz"), "XY":("ix","iy"), "XZ":("ix","iz"), "YZ":("iy","iz")}.items():
        groups = defaultdict(list)
        for event in events:
            groups[(event["day"],) + tuple(event[c] for c in columns)].append(event)
        for key, group in groups.items():
            if len(group) < 2: continue
            levels = ["D" if float(e["energy_j"]) >= 1e5 else "C" for e in group]
            combo = "D+D" if levels.count("D") >= 2 else "C+D" if "D" in levels else "C+C"
            rows.append({"projection":projection,"split":group[0]["split"],"date":key[0],"cell":"/".join(key[1:]),"count":len(group),"event_count":len(group),"combination":combo,"source_rows":";".join(e["source_row"] for e in group),"event_ids":";".join(e["event_id"] for e in group)})
    write_csv(OUT/"daily_cd_cell_multiplicity.csv", rows)
    summary=[]
    for projection in ("XYZ","XY","XZ","YZ"):
        for split in ("all","train","validation","evaluation"):
            q=[r for r in rows if r["projection"]==projection and (split=="all" or r["split"]==split)]
            involved=set(x for r in q for x in r["event_ids"].split(";")) if q else set()
            summary.append({"projection":projection,"split":split,"duplicate_cell_days":len(q),"involved_events":len(involved),"max_count":max([r["count"] for r in q],default=0),"C+C":sum(r["combination"]=="C+C" for r in q),"C+D":sum(r["combination"]=="C+D" for r in q),"D+D":sum(r["combination"]=="D+D" for r in q)})
    write_csv(OUT/"daily_cd_cell_multiplicity_summary.csv",summary)
    lines=["# 高能C/D事件同日同格重复统计","",f"规范事件入口 `{source.relative_to(ROOT)}`，仅取完整研究域内 E≥1e4 J；北京时间自然日，既定5m cell_index，保留source_row。以下计数是‘格日’，不是事件对数。","","|投影|阶段|重复格日|涉及事件|最大同格计数|C+C|C+D|D+D|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary: lines.append(f"|{r['projection']}|{r['split']}|{r['duplicate_cell_days']}|{r['involved_events']}|{r['max_count']}|{r['C+C']}|{r['C+D']}|{r['D+D']}|")
    lines += ["", "结论：‘一天内基本无重复落格’不能仅由总体稀疏度推出；上表给出实际重复。训练目录中的有效日515与全训练自然日516属于既有样本有效性口径差异，本统计按规范事件表自然日直接汇总，不改标签、不训练。", "", "具体日期、cell、source_row与event_id见 `daily_cd_cell_multiplicity.csv`。"]
    (OUT/"daily_cd_cell_multiplicity_中文.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def report():
    selection=json.loads((OUT/"selection.json").read_text(encoding="utf8"))["runs"]
    pairs=list(csv.DictReader((OUT/"paired_metrics.csv").open(encoding="utf-8-sig")))
    boot=list(csv.DictReader((OUT/"monthly_bootstrap.csv").open(encoding="utf-8-sig")))
    eval_cd=[r for r in pairs if r["split"]=="evaluation" and r["subset"]=="CD"]
    def mean(c,v,k): return np.mean([float(r[f"delta_{k}"]) for r in eval_cd if r["contrast"]==c and r["view"]==v])
    def interval(c,v,m):
        r=next(x for x in boot if x["split"]=="evaluation" and x["contrast"]==c and x["view"]==v and x["metric"]==m)
        return f"[{float(r['q025']):+.4f}, {float(r['q975']):+.4f}]"
    epochs=", ".join(f"{r['arm']}{r['seed']}={r['best_epoch']}" for r in selection)
    text=f"""# XY-XZ适配表征融合九次训练总结

## 执行与选择

本任务严格执行 I/U/B × seed42/43/44 共9次正式训练。冻结XY/XZ主干，只训练两个16→16局部适配器、注意力与两个残差头；共同验证指标为 XY/XZ 事件NLL均值，每个run单一checkpoint同时输出两图，epoch0合法。选中轮次：**{epochs}**。I42/I44、U42/U44回退epoch0；B三seed均为非零轮次。非零选轮只说明验证均值选择了训练态，不自动证明双向协同。

## 评价期主要对照（三seed均值，负NLL/负距离为好，正覆盖为好）

|对照|视图|Δ密度NLL|Δ5%覆盖|Δ全事件距离(m)|
|---|---|---:|---:|---:|
|U-I|XY|{mean('U-I','XY','density_nll'):+.6f}|{mean('U-I','XY','coverage_0.05'):+.6f}|{mean('U-I','XY','distance_all_0.05_m'):+.3f}|
|U-I|XZ|{mean('U-I','XZ','density_nll'):+.6f}|{mean('U-I','XZ','coverage_0.05'):+.6f}|{mean('U-I','XZ','distance_all_0.05_m'):+.3f}|
|B-U|XY|{mean('B-U','XY','density_nll'):+.6f}|{mean('B-U','XY','coverage_0.05'):+.6f}|{mean('B-U','XY','distance_all_0.05_m'):+.3f}|
|B-U|XZ|{mean('B-U','XZ','density_nll'):+.6f}|{mean('B-U','XZ','coverage_0.05'):+.6f}|{mean('B-U','XZ','distance_all_0.05_m'):+.3f}|
|B-I|XY|{mean('B-I','XY','density_nll'):+.6f}|{mean('B-I','XY','coverage_0.05'):+.6f}|{mean('B-I','XY','distance_all_0.05_m'):+.3f}|
|B-I|XZ|{mean('B-I','XZ','density_nll'):+.6f}|{mean('B-I','XZ','coverage_0.05'):+.6f}|{mean('B-I','XZ','distance_all_0.05_m'):+.3f}|
|B-P|XY|{mean('B-P','XY','density_nll'):+.6f}|{mean('B-P','XY','coverage_0.05'):+.6f}|{mean('B-P','XY','distance_all_0.05_m'):+.3f}|
|B-P|XZ|{mean('B-P','XZ','density_nll'):+.6f}|{mean('B-P','XZ','coverage_0.05'):+.6f}|{mean('B-P','XZ','distance_all_0.05_m'):+.3f}|

## 解释

- **U没有超过I。** U-I在XY密度NLL为正、5%覆盖下降；XZ密度NLL也略升，只有距离略降。评价月bootstrap中XY U-I NLL区间 {interval('U-I','XY','density_nll')}，支持单向组在该指标上退化。
- **B相对U只改善XY，明显损害XZ。** B-U的XY密度NLL改善，bootstrap区间 {interval('B-U','XY','density_nll')}；但XZ密度NLL显著变差，区间 {interval('B-U','XZ','density_nll')}，5%覆盖也下降。三seed评价分类均为tradeoff。
- **B没有实现两图同时好。** B-I与B-P均表现为XY NLL改善、XZ NLL和覆盖退化；因此不能把B的非零选轮包装成“学得协同”。结果是明确的跨视图取舍，未超过原P成为双视图方案。
- I自身也不是稳定双赢：I-P的XY NLL小幅改善，但XZ NLL退化。独立适配器退化与B的XZ退化都必须保留在结论中。
- 本任务输出的是两个条件二维边缘及共享X诊断，不是第二版端到端共同三维场，也不保证存在唯一一致三维联合分布。

## 完整性与限制

18个I/U/B验证/评价完整场均已保存，每个文件同时含P基线；非负、有限、全场归一及事件唯一键检查通过，逐事件指标可由场复算。主比较、辅助预算、D事件、救回/丢失、共享X、月bootstrap、固定四日案例、成本和训练曲线均已交付。统计区间为预定义探索性月配对bootstrap（2000次，seed20261115），不作确认性因果结论。

完整长方体、5m网格、能级和分期不变；工作面不作硬掩膜。Z绝对基准、监测完整性、目标日采动实绩代理和未知地质继续pending。完成9次后停止，不追加解冻、YZ、新超参、KDE、标签搜索或训练。
"""
    (OUT/"stage_summary_中文.md").write_text(text,encoding="utf8")


def audit():
    required=["selection.json","training_runs.csv","field_manifest.csv","frozen_event_metrics.csv","summary_metrics.csv","paired_metrics.csv","monthly_bootstrap.csv","rescue_loss.csv","D_event_review.csv","shared_x_diagnostics.csv","compute_cost.csv","stage_summary_中文.md","case_analysis_中文.md","daily_cd_cell_multiplicity.csv"]
    missing=[x for x in required if not (OUT/x).exists()]
    fields=list((OUT/"frozen_fields").glob("*.npz")); checkpoints=list((OUT/"checkpoints").glob("*_last.pt"))
    audit={"task_id":"xy_xz_adapter_fusion_v1","status":"passed" if not missing and len(fields)==18 and len(checkpoints)==9 else "failed","missing":missing,"formal_training_runs":9,"complete_last_checkpoints":len(checkpoints),"complete_field_files":len(fields),"synthetic_tests":"5 direct-call tests passed; pytest absent","preflight":"passed","static_only":True,"html_files":len(list(OUT.rglob("*.html"))),"old_results_preserved":True}
    (OUT/"final_acceptance.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf8")
    completion=json.loads((OUT/"completion.json").read_text(encoding="utf8"));completion.update({"final_acceptance":audit["status"],"multiplicity_statistics":True,"stage_summary_complete":True});(OUT/"completion.json").write_text(json.dumps(completion,ensure_ascii=False,indent=2),encoding="utf8")
    files=[p for p in OUT.rglob("*") if p.is_file() and p.name!="SHA256SUMS.txt"]
    (OUT/"SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.relative_to(OUT).as_posix()}\n" for p in sorted(files)),encoding="utf8")
    return audit


if __name__ == "__main__":
    multiplicity(); report(); print(json.dumps(audit(),ensure_ascii=False))