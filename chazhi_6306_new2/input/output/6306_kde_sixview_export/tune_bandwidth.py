"""仅用校准段搜索高斯带宽及保留在原始格的质量比例。"""
import json

import numpy as np

import gaussian_reference as g
from common import cli, csv_write, load, spans
from slice_and_smooth import LEGACY_SIGMA as LEGACY, mixed_fields

DEFAULT_CANDIDATES = (
    (0, 0, 0, 0), (5, 5, 5, 0), (10, 10, 10, 0), (20, 20, 20, 0),
    (15, 10, 5, 0), (30, 20, 10, 0), LEGACY,
    (60, 40, 30, 0), (30, 20, 10, 1), (*LEGACY[:3], 1),
)
SPATIAL = ("XY", "XZ", "YZ")


def evaluate(fields, pair, edges):
    raw, smooth, _ = fields
    l1 = [np.abs(raw[v][k] - smooth[v][k]).sum() / raw[v][k].sum()
          for v in g.VIEWS for k in range(2) if raw[v][k].sum() > 0]
    result = np.zeros((3, 2))
    if len(pair) > 1:
        for view in SPATIAL:
            for k in range(2):
                score = g.future_scores(pair, [fields], edges, view, k)
                weight = score["targetWeight"] or 0
                result[k] += ((score["gain"] or 0) * weight, weight)
                if k == 0:
                    high = score["highEvents"]
                    result[2] += ((score["highEventGain"] or 0) * high, high)
    return np.mean(l1) if l1 else None, result


def main():
    p = cli(__doc__)
    p.add_argument("--time-bin", type=float, default=1)
    p.add_argument("--candidate", type=float, nargs=4, action="append",
                   metavar=("X", "Y", "Z", "T"), help="重复传入可自定义搜索范围")
    p.add_argument("--mixes", type=float, nargs="+", default=(.25, .5, .75, 1))
    p.add_argument("--objective", choices=("count_gain", "high_gain", "energy_gain"), default="count_gain")
    p.add_argument("--max-l1", type=float, help="限制平均相对 L1。默认用旧版配置的校准段 L1")
    args = p.parse_args()
    out = args.out
    window = json.loads((out / "window_choice.json").read_text())
    stride = json.loads((out / "step_choice.json").read_text())
    horizon, step = window["hours"], stride["hours"]
    if not horizon or not step or stride["horizon"] != horizon or window["cell"] != args.cell or stride["cell"] != args.cell:
        p.error("先生成匹配的时窗和步长选择文件")
    if not np.isfinite(args.time_bin) or args.time_bin <= 0:
        p.error("时间格长须为有限正数")
    if args.max_l1 is not None and not 0 <= args.max_l1 <= 2:
        p.error("max-l1 须在 0–2 内")
    sigmas = [tuple(s) for s in (args.candidate or DEFAULT_CANDIDATES)]
    if any(not np.isfinite(s).all() or min(s) < 0 for s in sigmas):
        p.error("带宽须非负且有限")
    if any(not 0 <= a <= 1 for a in args.mixes):
        p.error("mixes 须在 0–1 内")
    candidates = dict.fromkeys([((0, 0, 0, 0), 0), (LEGACY, 1)] +
                              [(s, a) for s in sigmas if any(s) for a in args.mixes if a > 0])

    _, events, edges, _, splits, polygons = load(args.archive, args.cell)
    edges["T"] = np.r_[np.arange(0, horizon, args.time_bin), horizon]
    mask = g.domain_mask(edges, polygons)
    a, b = splits["calibration"]
    # 使用原起报网格，抽取彼此不重叠的目标窗。
    jump = ((horizon + step - 1) // step) * step
    starts = np.arange(a, b - horizon + 1, jump)
    if len(starts) < 2:
        p.error("校准段至少要有两个不重叠的完整窗口")
    lo, hi = spans(events, starts, horizon)
    samples = [
        dict(start=int(start)*60, end=(int(start)+horizon)*60, complete=True,
             points=[(t-start, x, y, z, None if np.isnan(e) else e) for t,x,y,z,e in events[i:j]])
        for start,i,j in zip(starts,lo,hi)
    ]
    rows = []
    for sigma, mix in candidates:
        g.SIGMA = dict(zip("XYZT", sigma))
        l1s = []
        gains = np.zeros((3, 2))
        for i, source in enumerate(samples):
            fields = mixed_fields(source, edges, mask, mix)
            l1, gain = evaluate(fields, samples[i:i+2], edges)
            if l1 is not None:
                l1s.append(l1)
            gains += gain
        means = [total / weight if weight else None for total, weight in gains]
        rows.append(dict(sigma_x=sigma[0], sigma_y=sigma[1], sigma_z=sigma[2], sigma_t=sigma[3],
                         mix=mix, mean_l1=float(np.mean(l1s)) if l1s else None,
                         count_gain=means[0], energy_gain=means[1], high_gain=means[2],
                         target_events=int(gains[0,1]/3), target_high_events=int(gains[2,1]/3),
                         source_windows_with_mass=len(l1s)))
        print(rows[-1], flush=True)

    legacy = rows[1]
    limit = legacy["mean_l1"] if args.max_l1 is None else args.max_l1
    eligible = [r for r in rows if r["mean_l1"] is not None and r["mean_l1"] <= limit
                and r[args.objective] is not None]
    if not eligible:
        p.error("所选指标在校准段没有可评分的候选")
    best = max(eligible, key=lambda r: (r[args.objective], -r["mean_l1"]))
    for r in rows:
        r["eligible"] = r in eligible
        r["selected"] = r is best
    csv_write(out / "bandwidth_candidates.csv", rows)
    report = dict(sigma=[best["sigma_"+a] for a in "xyzt"], mix=best["mix"],
                  protocol=[args.cell,horizon,step,args.time_bin], objective=args.objective,
                  max_l1=limit, selected=best, legacy=legacy,
                  improves_both_vs_legacy=(best["mean_l1"] < legacy["mean_l1"]
                                           and best[args.objective] > legacy[args.objective]),
                  calibration_target_windows=len(samples)-1)
    (out / "bandwidth_choice.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Selected:", report["sigma"], "mix:", best["mix"],
          "Improves both calibration averages vs legacy:", report["improves_both_vs_legacy"])


if __name__ == "__main__":
    main()
