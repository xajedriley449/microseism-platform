"""Local 6306 report normalization and strict D−2 language-model count forecast."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
import pandas as pd
from scipy.special import gammaln


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "chazhi_6306_new6"
REFERENCE = ROOT / "data/reference"
RAW = REFERENCE / "production_reports_raw.csv"
CHECKED = REFERENCE / "production_daily.csv"
CATALOGUE = ROOT / "data/source/events_local.csv"
DOMAIN = ROOT / "config/domain.json"
MAIN = ROOT / "results/dongtan_engineering_prior_v3"
EXTENSION = ROOT / "results/6306_frozen_temporal_extension_v1"
MODEL = "qwen2.5:7b"
OLLAMA = "http://127.0.0.1:11434"
SEED = 6306
THRESHOLD = 10_000
CONTEXT = 2048
PANEL_LENGTH = 1456.30
PHYSICAL_TOLERANCE = 0.02
OUTPUT_RECENT_WINDOWS = (7, 28, 60)
ALPHAS = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)
STATUSES = {
    "正常生产": "production",
    "停止生产": "stop",
    "未生产": "stop",
    "停产检修": "stop",
    "矿井检修": "stop",
    "放假停产": "stop",
    "停采": "stop",
    "其他": "unknown",
}
REPORT_INSTRUCTIONS = (
    "你处理矿井日报摘录。只抽取目标日期的6306工作面，上一日资料只作核对。"
    "日期通常采用六位YYMMDD，恢复为YYYY-MM-DD。20009DD表示2020年9月DD日，21030DD表示2021年3月DD日。"
    "将生产意见按明确正常生产、明确停止或未生产（含检修、放假）、"
    "其他映射为production、stop、unknown。advance_m是当日进尺，cumulative_m是累计进尺。"
    "即使数值相同，同日重复原表行按冲突处理，进尺、累计进尺、状态取null。"
    "累计进尺与剩余进尺之和偏离1456.30米超过0.02米则累计进尺无效，填null。"
    "如果存在唯一上一日报且其累计与剩余数值核对通过，核对今日原始累计进尺减上一日累计进尺与今日进尺，"
    "相差大于0.02米则今日进尺填null。生产意见直接按文字独立抽取。没有证据填null。"
    "source_rows必须是所有相关目标日期的原表行号，opinion_quote复制实际生产意见，重复冲突时填null。"
    "只返回JSON。"
)
FORECAST_INSTRUCTIONS = (
    "你是数值时间序列预测器。预测目标是矿山同一个工作面第二个未来日的非负微震日计数的期望，"
    "单位为起/日，不是整数观察值。输入记录仅到截止日，永远用第二步。"
    "recent按时间从早到晚，给出截止日之前含截止日最近14个观测；sum7、sum28、sum60为相应历史窗计数合计。"
    "prior给出更早训练时段的平均日计数，可以作为参考。用这些数值给出审慎的连续非负期望，只返回JSON。"
)
REPORT_FORMAT = {
    "type": "object",
    "properties": {
        "day": {"type": "string"},
        "advance_m": {"type": ["number", "null"]},
        "cumulative_m": {"type": ["number", "null"]},
        "status": {"enum": ["production", "stop", "unknown", None]},
        "source_rows": {"type": "array", "items": {"type": "integer"}},
        "opinion_quote": {"type": ["string", "null"]},
    },
    "required": ["day", "advance_m", "cumulative_m", "status", "source_rows", "opinion_quote"],
    "additionalProperties": False,
}
FORECAST_FORMAT = {
    "type": "object",
    "properties": {"mean_count": {"type": "number"}},
    "required": ["mean_count"],
    "additionalProperties": False,
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Qwen:
    def __init__(self, raw_path):
        self.opener = build_opener(ProxyHandler({}))
        self.raw_path = raw_path
        self.receipt = self.get_identity()
        self.cached = {}
        if raw_path.exists():
            with raw_path.open(encoding="utf-8") as stream:
                self.cached = {record["key"]: record for line in stream if (record := json.loads(line))}

    def request(self, endpoint, payload=None):
        data = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
        request = Request(OLLAMA + endpoint, data, {"Content-Type": "application/json"})
        with self.opener.open(request, timeout=120) as response:
            return json.load(response)

    def get_identity(self):
        models = self.request("/api/tags")["models"]
        model, = (value for value in models if value["name"] == MODEL)
        version = self.request("/api/version")["version"]
        return {"model": MODEL, "digest": model["digest"], "size": model["size"],
                "quantization": model["details"]["quantization_level"], "ollama_version": version,
                "endpoint": OLLAMA}

    def complete(self, instructions, data, schema, max_tokens):
        request = {
            "model": MODEL, "messages": [{"role": "system", "content": instructions},
                                          {"role": "user", "content": data}],
            "format": schema, "stream": False, "keep_alive": "90s",
            "options": {"temperature": 0, "seed": SEED, "num_ctx": CONTEXT, "num_predict": max_tokens},
        }
        key = sha256((self.receipt["digest"] + json.dumps(request, ensure_ascii=False, sort_keys=True)).encode()).hexdigest()
        if key in self.cached:
            return self.cached[key]["parsed"]
        for retry in range(3):
            try:
                response = self.request("/api/chat", request)
                break
            except (HTTPError, URLError, TimeoutError):
                if retry == 2:
                    raise
                time.sleep(2 ** retry)
        raw = response["message"]["content"]
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        record = {"key": key, "raw": raw, "parsed": parsed, "eval_count": response.get("eval_count"),
                  "total_duration": response.get("total_duration"), "done_reason": response.get("done_reason")}
        with self.raw_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.cached[key] = record
        return parsed

    def unload(self):
        self.request("/api/chat", {"model": MODEL, "messages": [], "keep_alive": 0, "stream": False})


def source_day(value):
    token = str(value)
    if re.fullmatch(r"20009\d{2}", token):
        token = "2009" + token[-2:]
    if re.fullmatch(r"21030\d{2}", token):
        token = "2103" + token[-2:]
    if not re.fullmatch(r"\d{6}", token):
        raise ValueError(f"Unexpected raw YYMMDD {token!r}")
    return date(int("20" + token[:2]), int(token[2:4]), int(token[4:6]))


def report_inputs():
    raw = pd.read_csv(RAW, dtype={"date_raw": str, "production_opinion": str})
    raw["day"] = raw["date_raw"].map(source_day)
    checked = pd.read_csv(CHECKED, keep_default_na=False)
    checked["day"] = checked["source_day"].map(date.fromisoformat)
    assert raw["source_row"].is_unique and checked["day"].is_unique
    records = {day: tab.to_dict("records") for day, tab in raw.groupby("day")}
    assert set(records) == set(checked["day"])
    for row in checked.itertuples():
        assert set(map(int, row.source_rows.split(";"))) == {r["source_row"] for r in records[row.day]}
    rng = np.random.default_rng(SEED)
    selected = set(checked.loc[checked["issues"].ne(""), "day"])
    # Fixed stratification improves coverage of rare real status phrases.
    post2021 = checked.loc[checked["day"].ge(date(2022, 1, 1)) & checked["issues"].eq("")]
    for _, stratum in post2021.groupby("production_opinion"):
        selected.update(rng.choice(stratum["day"].to_numpy(), size=min(18, len(stratum)), replace=False))
    corrected = raw.loc[raw["date_raw"].str.len().gt(6)].copy()
    for _, stratum in corrected.groupby(corrected["date_raw"].str[:5]):
        selected.update(rng.choice(stratum["day"].to_numpy(), size=3, replace=False))
    return records, checked.set_index("day"), sorted(selected)


def source_text(row):
    return (
        f"原表第{row['source_row']}行 {row['date_raw']} {row['workface']}。"
        f"当日进尺{row['advance_m']:g}米，累计进尺{row['cumulative_m']:g}米，剩余进尺{row['remaining_m']:g}米。"
        f"生产意见：{row['production_opinion']}。"
    )


def report_rule(day, current, previous):
    expected = {"day": day.isoformat(), "source_rows": [r["source_row"] for r in current],
                "advance_m": None, "cumulative_m": None, "status": None, "opinion_quote": None}
    if len(current) != 1:
        return expected
    row = current[0]
    valid_chainage = abs(row["remaining_m"] + row["cumulative_m"] - PANEL_LENGTH) <= PHYSICAL_TOLERANCE
    valid_advance = True
    if len(previous) == 1:
        prior = previous[0]
        if abs(prior["remaining_m"] + prior["cumulative_m"] - PANEL_LENGTH) <= PHYSICAL_TOLERANCE:
            valid_advance = abs(row["cumulative_m"] - prior["cumulative_m"] - row["advance_m"]) <= PHYSICAL_TOLERANCE
    return dict(expected, advance_m=row["advance_m"] if valid_advance else None,
                cumulative_m=row["cumulative_m"] if valid_chainage else None,
                status=STATUSES[row["production_opinion"]], opinion_quote=row["production_opinion"])


def report_reference(day, row):
    return {"day": day.isoformat(), "source_rows": [int(x) for x in row["source_rows"].split(";")],
            "advance_m": float(row["advance_m"]) if row["advance_valid"] else None,
            "cumulative_m": float(row["cumulative_m"]) if row["chainage_valid"] else None,
            "status": STATUSES[row["production_opinion"]] if row["opinion_valid"] else None,
            "opinion_quote": row["production_opinion"] if row["opinion_valid"] else None}


def equal_field(key, a, b):
    if key == "source_rows" and isinstance(a, list):
        return all(type(x) is int for x in a) and sorted(a) == sorted(b)
    if key in ("advance_m", "cumulative_m") and isinstance(a, (float, int)) and b is not None:
        return type(a) is not bool and math.isclose(a, b, rel_tol=0, abs_tol=0.005)
    return a == b


def report_trial(out, model):
    records, checked, days = report_inputs()
    rows = []
    for i, day in enumerate(days, start=1):
        current, previous = records[day], records.get(day - timedelta(days=1), [])
        reference = report_reference(day, checked.loc[day])
        request = (f"目标日期{current[0]['date_raw']}\n目标日报摘录\n" + "\n".join(map(source_text, current)) +
                   "\n上一日摘录\n" + ("\n".join(map(source_text, previous)) or "缺失"))
        llm = model.complete(REPORT_INSTRUCTIONS, request, REPORT_FORMAT, 160)
        guesses = {"structured_rule": report_rule(day, current, previous), "qwen_report": llm}
        for method, prediction in guesses.items():
            result = {"method": method, "day": day.isoformat(), "status_raw": checked.at[day, "production_opinion"],
                      "issue": checked.at[day, "issues"], "date_format_challenge": any(len(x["date_raw"]) > 6 for x in current),
                      "parse_ok": isinstance(prediction, dict)}
            for field, known in reference.items():
                provided = prediction.get(field) if isinstance(prediction, dict) else None
                result[f"correct_{field}"] = (isinstance(prediction, dict) and field in prediction
                                              and equal_field(field, provided, known))
                result[f"reference_{field}"] = json.dumps(known, ensure_ascii=False)
                result[f"prediction_{field}"] = json.dumps(provided, ensure_ascii=False)
            result["correct_all"] = all(result[f"correct_{field}"] for field in reference)
            rows.append(result)
        if i % 20 == 0:
            print(f"Report cases {i}/{len(days)}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "report_case_scores.csv", index=False, encoding="utf-8-sig")
    correct = table.filter(regex=r"^correct_|^parse_ok$").columns
    summaries = []
    for name, subset in (("all", table), ("clean", table.loc[table["issue"].eq("") & ~table["date_format_challenge"]]),
                         ("redundant_zero_in_date", table.loc[table["date_format_challenge"]]),
                         ("flagged_in_archive", table.loc[table["issue"].ne("")])):
        for method, part in subset.groupby("method"):
            summaries.append({"scope": name, "method": method, "cases": len(part),
                              **{col: int(part[col].sum()) for col in correct}})
    pd.DataFrame(summaries).to_csv(out / "report_summary.csv", index=False, encoding="utf-8-sig")
    print(f"Report experiment complete, {len(days)} days", flush=True)


def load_forecast_cohort():
    sources = [CATALOGUE, EXTENSION / "extension_events_local.csv"]
    fields = {"x": "local_x_m", "y": "local_y_m", "z": "z_m"}
    events = pd.concat([pd.read_csv(path, usecols=["timestamp", "energy_j", *fields.values()]) for path in sources])
    domain = json.loads(DOMAIN.read_text("utf-8"))
    days = pd.to_datetime(events["timestamp"], utc=True).dt.tz_convert(domain["timezone"]).dt.tz_localize(None).dt.normalize()
    keep = events["energy_j"].ge(THRESHOLD)
    for axis, field in fields.items():
        keep &= events[field].between(domain[f"{axis}_min_m"], domain[f"{axis}_max_m"])
    count_days = pd.date_range("2020-02-14", "2024-04-20")
    counts = days[keep].value_counts().reindex(count_days, fill_value=0).astype(int)
    historical = pd.read_csv(MAIN / "temporal_forecasts.csv", parse_dates=["day", "asof_day"])
    historical = historical.loc[historical["model"].eq("recent_rate") & historical["threshold_j"].eq(THRESHOLD)]
    historical = historical[["day", "asof_day", "split", "n_obs", "mu"]].rename(columns={"n_obs": "observed"})
    extension = pd.read_csv(EXTENSION / "daily_forecasts.csv", parse_dates=["day", "asof_day"])
    extension = extension.loc[extension["model"].eq("cd_recent_rate"), ["day", "asof_day", "observed", "mu"]]
    reference = pd.concat([historical, extension.assign(split="extension")], ignore_index=True).sort_values("day")
    assert reference["day"].is_unique and Counter(reference["split"]) == {"validation": 365, "evaluation": 383, "extension": 93}
    np.testing.assert_array_equal(reference["asof_day"], reference["day"] - pd.Timedelta(days=2))
    np.testing.assert_array_equal(reference["observed"], counts.loc[reference["day"]])
    protocol = json.loads((MAIN / "temporal_summary.json").read_text("utf-8"))["protocol"]
    prior = protocol["selected"][str(THRESHOLD)]["constant_rate"]["train_daily_rate"]
    manual_rate = (counts.shift(2).rolling(60).sum().loc[reference["day"]].to_numpy() + 7 * prior) / 67
    np.testing.assert_allclose(reference["mu"], manual_rate, atol=1e-13, rtol=0)
    return counts, reference.rename(columns={"mu": "recent_rate"}), prior


def numeric_payload(counts, asof_day, prior):
    values = counts.loc[:asof_day].iloc[-60:]
    assert len(values) == 60 and values.index[-1] == asof_day
    return {"horizon": 2, "recent": values.iloc[-14:].tolist(),
            **{f"sum{window}": int(values.iloc[-window:].sum()) for window in OUTPUT_RECENT_WINDOWS},
            "prior": round(prior, 8)}


@dataclass
class Scores:
    poisson_nll: np.ndarray
    brier: np.ndarray
    logloss: np.ndarray


def forecast_scores(observed, rate):
    rate = np.maximum(1e-9, np.asarray(rate))
    probability = np.clip(-np.expm1(-rate), 1e-9, 1 - 1e-9)
    positive = observed > 0
    return Scores(poisson_nll=rate - observed * np.log(rate) + gammaln(observed + 1),
                  brier=(probability - positive) ** 2,
                  logloss=-np.where(positive, np.log(probability), np.log1p(-probability)))


def numeric_trial(out, model):
    counts, cohort, prior = load_forecast_cohort()
    rows = []
    for i, row in enumerate(cohort.itertuples(), start=1):
        payload = numeric_payload(counts, row.asof_day, prior)
        raw = model.complete(FORECAST_INSTRUCTIONS, json.dumps(payload, separators=(",", ":")), FORECAST_FORMAT, 32)
        mean = raw.get("mean_count") if isinstance(raw, dict) else None
        valid = type(mean) in (int, float) and math.isfinite(mean) and mean >= 0
        rows.append({"day": row.day, "asof_day": row.asof_day, "split": row.split, "observed": row.observed,
                     "recent_rate": row.recent_rate, "qwen_rate": mean if valid else row.recent_rate,
                     "qwen_fallback": not valid, "cutoff_count": payload["recent"][-1],
                     **{f"sum{window}": payload[f"sum{window}"] for window in OUTPUT_RECENT_WINDOWS}})
        if i % 50 == 0:
            print(f"Numeric prompt cases {i}/{len(cohort)}", flush=True)
    table = pd.DataFrame(rows)
    validation = validation_before_holdout(table)
    trial = {value: forecast_scores(validation["observed"],
                                   (1 - value) * validation["recent_rate"] + value * validation["qwen_rate"])
             .poisson_nll.mean() for value in ALPHAS}
    alpha = min(trial, key=lambda value: (trial[value], value))
    write_json(out / "forecast_selection.json", {"calibration_year": 2022, "alpha": alpha, "poisson_nll": trial,
               "selection_days": len(validation), "selection_last_day": str(validation.day.max().date())})
    table["frozen_blend"] = (1 - alpha) * table["recent_rate"] + alpha * table["qwen_rate"]
    table.to_csv(out / "forecast_daily.csv", index=False, encoding="utf-8-sig")
    summaries, intervals = [], []
    for split, part in table.groupby("split", sort=False):
        control = forecast_scores(part["observed"], part["recent_rate"])
        for arm in ("recent_rate", "qwen_rate", "frozen_blend"):
            score = forecast_scores(part["observed"], part[arm])
            summaries.append({"split": split, "method": arm, "days": len(part), "observed": int(part["observed"].sum()),
                              "positive_days": int(part["observed"].gt(0).sum()), "expected_events": part[arm].sum(),
                              "qwen_fallbacks": int(part["qwen_fallback"].sum()),
                              "poisson_nll": score.poisson_nll.mean(), "brier": score.brier.mean(),
                              "occurrence_logloss": score.logloss.mean()})
            if arm == "recent_rate":
                continue
            random = np.random.default_rng(SEED)
            starts = random.integers(0, len(part), size=(4000, math.ceil(len(part) / 14)))
            indices = (starts[:, :, None] + np.arange(14)).reshape(4000, -1)[:, :len(part)] % len(part)
            for metric in ("poisson_nll", "brier", "logloss"):
                difference = np.asarray(getattr(score, metric) - getattr(control, metric))
                lower, upper = np.quantile(difference[indices].mean(axis=1), (0.025, 0.975))
                intervals.append({"split": split, "method": arm, "metric": metric, "delta": difference.mean(),
                                  "ci14_lower": lower, "ci14_upper": upper})
    pd.DataFrame(summaries).to_csv(out / "forecast_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(intervals).to_csv(out / "forecast_intervals.csv", index=False, encoding="utf-8-sig")
    print(f"Numeric experiment complete, {len(rows)} days, selected alpha {alpha:g}", flush=True)


def validation_before_holdout(table):
    first_cutoff = table.loc[table["split"].eq("evaluation"), "asof_day"].min()
    return table.loc[table["split"].eq("validation") & table["day"].le(first_cutoff)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage", choices=("reports", "numeric", "both"), default="both")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model = Qwen(args.out / "raw_generation.jsonl")
    files = (RAW, CHECKED, REFERENCE / "production_source.json", CATALOGUE, DOMAIN, MAIN / "temporal_forecasts.csv",
             MAIN / "temporal_summary.json", EXTENSION / "daily_forecasts.csv", EXTENSION / "extension_events_local.csv")
    write_json(args.out / "protocol.json", {**model.receipt, "seed": SEED, "context_length": CONTEXT,
               "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in files},
               "report_source": "真实日报表列值的带行号中文摘录，任务为字段抽取和约束核验",
               "numeric_features": "14 daily values ending D-2, 7/28/60 retrospective sums, 2020-2021 prior",
               "report_instructions": REPORT_INSTRUCTIONS, "forecast_instructions": FORECAST_INSTRUCTIONS,
               "generator_sha256": digest(Path(__file__))})
    try:
        if args.stage in ("reports", "both"):
            report_trial(args.out, model)
        if args.stage in ("numeric", "both"):
            numeric_trial(args.out, model)
    finally:
        model.unload()


if __name__ == "__main__":
    main()
