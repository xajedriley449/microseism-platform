"""Describe the time since the latest documented restart without changing any forecast."""

from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent / "results"


def main():
    state = pd.read_csv(HERE / "operation_state.csv", parse_dates=["day", "report_source_day"])
    state["last_restart_issue"] = state["day"].where(state["restart_known"]).ffill()
    state["elapsed_calendar_days"] = (state["day"]-state["last_restart_issue"]).dt.days
    observed = pd.read_csv(HERE / "daily_scores.csv", parse_dates=["day"]).query("method == 'production_update' and budget == 5")
    columns = ["day", "report_source_day", "last_restart_issue", "elapsed_calendar_days"]
    subset = observed.drop(columns="report_source_day").merge(state[columns], on="day", validate="one_to_one")
    subset = subset.loc[subset["operation"].eq("advancing")]
    assert (subset["report_source_day"] <= subset["day"]-pd.Timedelta(days=2)).all()
    assert subset["elapsed_calendar_days"].dropna().ge(0).all()
    rows = []
    # These are descriptive elapsed-time windows, not competing fitted alerts.
    for split, period in subset.groupby("split"):
        for width in (3, 7, 10, 14):
            use = period.loc[period["elapsed_calendar_days"].lt(width)]
            rows.append({"split":split,"calendar_window":width,"covered_advancing_days":len(use),
                         "distinct_restart_episodes":use["last_restart_issue"].nunique(),
                         "positive_5pct_days":int(use["observed"].sum()),"sum_calibrated_risk":use["risk"].sum(),
                         "sum_uncalibrated_risk":use["raw_risk"].sum()})
    pd.DataFrame(rows).to_csv(HERE / "descriptive_restart_widths.csv", index=False)
    subset.loc[subset["split"].eq("extension"),columns+["recent_cd","count","observed","risk","raw_risk"]].to_csv(
        HERE / "extension_advancing_trace.csv", index=False)


if __name__ == "__main__":
    main()
