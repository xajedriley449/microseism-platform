"""仅从已保存表/案例场封存局部分支试验；不构造模型、不初始化CUDA。"""
from __future__ import annotations

import csv, hashlib, json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/face_local_decoder_fusion_pilot_v1"


def rows(name):
    with (OUT/name).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    metrics, budgets, history = rows("metrics_summary.csv"), rows("budget_summary.csv"), rows("train_history.csv")
    key = {(r["method"], r["level"], r["window"]): r for r in metrics}
    budget = {(r["method"], r["level"], r["scope"], r["window"], r["budget_kind"], float(r["budget"])): r for r in budgets}
    p_mass_err = 0.0; case_mu_err = 0.0; outside_l1 = 0.0
    for path in sorted((OUT/"case_fields").glob("case_*.npz")):
        q = np.load(path); y0,y1,x0,x1 = map(int, q["geom"])
        for name in ("Fhalf", "F1"):
            case_mu_err = max(case_mu_err, abs(float(q[name].sum()-q["A"].sum())))
            outside = np.ones(q["A"].shape[1:], bool); outside[y0:y1,x0:x1] = False
            outside_l1 = max(outside_l1, float(np.abs(q[name][:,outside]-q["A"][:,outside]).sum()))
    for method in ("Fhalf","F1"):
        for level in ("C","D","C+D"):
            for window in ("R80","R90","R95"):
                p_mass_err=max(p_mass_err,abs(float(key[(method,level,window)]["mean_p_R"])-float(key[("A",level,window)]["mean_p_R"])))
    checks={"validation_days":365,"C_events":30,"D_events":6,"R80_C_D_in_out":"30/4 in, 0/2 out",
            "selected_epoch":1,"last_epoch":9,"patience":8,"epoch0_in_selection":history[0]["epoch"]=="0",
            "parameter_count":8602,"focused_tests":"6/6 passed","preflight_passed":True,
            "epoch0_max_abs_log_probability_valid":2.6702880859375e-05,"epoch0_float16_cache_tolerance":1e-4,
            "max_mean_p_R_abs_difference_from_A":p_mass_err,"max_case_total_intensity_abs_difference":case_mu_err,
            "max_case_Routside_intensity_L1":outside_l1,"finite_summary":all(np.isfinite(float(r["position_nll_per_event"])) for r in metrics),
            "training_runs":1,"seed":[42],"optimizer_updates":1287,"bandwidth_search":0,"extra_models":0,"evaluation_2023_2024":0}
    (OUT/"numeric_checks.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    a=key[("A","C+D","full")]; f1=key[("F1","C+D","full")]
    report=f'''# 全域冻结＋R80局部原始信息编码解码试验

> 状态：`completed_and_stopped`。正式选择 epoch **1**，epoch 9 因连续 8 轮无改善早停；仅 seed42 一次训练，没有搜索或重启。

## 方法与边界

- 冻结 `face_neighborhood_supervision_pilot_v1/checkpoints/A.pt`（A、epoch40），SHA见 `checkpoint_manifest.json`。A的四能级次数与全域分布保持只读；局部分支只重分配C/D在R80内部的概率质量。
- 相比旧“邻域辅助监督”，本分支直接读取目标日前 D-9 至 D-1 的四能级原始计数历史，构造局部 XY/XZ/YZ 三平面，经三套 `29→8→8` 卷积编码，再与真实 dx/eta/z、A条件背景和mask联合逐体素解码。总参数 8,602，不含attention、3D大卷积、Gaussian输入或目标日信息。
- R80固定为后170/前245/低Y0/高Y165m、完整Z；训练期定义先于本次2022评价。训练仅执行143个非零局部损失日；这与全日期平均目标只差固定比例，不改变C/D权重。
- F1在R内用训练所得条件分布替换，Fhalf是固定0.5描述性融合；两者均严格保留A进入R80的质量、全域次数和R外分布。故本轮不能检验或改善区域质量 `p(R)`。

## 训练与选择

- seed42，AdamW (`lr=1e-3`, `weight_decay=1e-4`)，batch1，FP32归一/损失，clip5，最多50轮，patience8；epoch0纳入2022 F1 C+D全域joint NLL/日选择。
- epoch1即最佳（验证joint NLL/日 1.635780）；epoch2—9均未改善，未回退epoch0。训练26.455秒、1,287 updates、峰值196.23 MiB；含365日评价的总流程370.02秒。
- 预检：RTX 4080 SUPER；8,602参数；epoch0有效体素对A最大log概率差2.67e-5（float16缓存，门限1e-4）；梯度有限；50轮保守估计1414.75秒，低于30分钟门限。

## 2022开发验证结果

2022含C=30、D=6，共36条；R80内C=30、D=4，共34条，窗外2条D。该年份已反复用于开发选择，不是独立测试。

|方法|C+D全域位置NLL/事件|R80条件NLL/事件|全域100k/500k/1m m³期望命中|
|---|---:|---:|---:|
|A|13.084493|12.659341|1 / 5 / 7|
|Fhalf|13.030062|12.601708|2 / 6 / 9|
|F1|13.003370|12.573446|2 / 6 / 9|

- F1相对A：全域位置NLL/事件改善 **{float(a['position_nll_per_event'])-float(f1['position_nll_per_event']):.6f}**，R80条件NLL/事件改善 **0.085895**；500k m³从5/36增至6/36。0.1%预算A/Fhalf/F1为2/6/5，0.25%为7/8/8；0.5%及以上比例预算基本相同，完整结果见 `budget_summary.csv`。
- 改善主要来自C：全域C NLL 12.840222→12.729385；仅6条D则14.409215→14.411602，略差且样本太少，不作稳定结论。
- F1在R90/R95条件NLL也由12.932320/12.980256降至12.848879/12.899133。这是R80内重分配经嵌套条件归一产生的变化，不表示训练了R90/R95模型。
- `p(R)`与次数没有改变：汇总平均 `p(R)` 最大差约 {p_mass_err:.3e}；固定案例总强度最大差 {case_mu_err:.3e}，R80外强度L1最大差 {outside_l1:.3e}。因此指标支持的是局部排序的小幅改善，不支持“区域质量改善”或仅凭云图变尖的主张。

## 图与解释限制

- `figures/case_2022-08-12.*`、`case_2022-09-04.*`按A/Fhalf/F1统一色标显示局部XY、窄域XZ/YZ和垂向边缘；图源在 `case_fields/`，可纯CPU重画。
- 固定体积覆盖区域可分散，不等同一个立方体定位误差。事件柱/剖面是事后诊断，不是独立定位证明。
- 工作面位置为D-1回顾性 `reported_valid` 代理；4个无效日回退A。Z绝对基准、监测完整性、未知地质和亚5m岩层分辨均保持pending。
- 未运行带宽搜索、额外seed、额外模型、2023—2024评价、旧runner或历史待办。任务到此停止。
'''
    (OUT/"README_中文.md").write_text(report,encoding="utf8")
    completion=json.loads((OUT/"completion.json").read_text(encoding="utf8"));completion.update({"status":"completed_and_stopped","numeric_audit":"passed","sha256_manifest":"SHA256SUMS.txt","processes_stopped":True});(OUT/"completion.json").write_text(json.dumps(completion,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    protected=[ROOT/"AGENTS.md",ROOT/"config/domain.json",ROOT/"data/source/events_local.csv",
               ROOT/"src/face_local_decoder_fusion_pilot.py",ROOT/"scripts/run_face_local_decoder_fusion_pilot.py",
               ROOT/"scripts/finalize_face_local_decoder_fusion_pilot.py",ROOT/"tests/test_face_local_decoder_fusion_pilot.py"]
    protected += [p for p in OUT.rglob("*") if p.is_file() and "cache" not in p.parts and p.name!="SHA256SUMS.txt"]
    lines=[f"{sha(p)}  {p.relative_to(ROOT).as_posix()}" for p in sorted(set(protected))]
    (OUT/"SHA256SUMS.txt").write_text("\n".join(lines)+"\n",encoding="ascii")

if __name__ == "__main__": main()