"""Check whether the frozen gain depends on a single concentrated month."""

from pathlib import Path

import pandas as pd


OUT = Path(__file__).with_name("results")


def main():
    events = pd.read_csv(OUT / "event_scores.csv", parse_dates=["day"])
    outcomes = events.query("split == 'evaluation'").pivot(index=["day", "event_id"], columns="arm", values="xyz_nll")
    delta = outcomes.subtract(outcomes["baseline"], axis=0).drop(columns="baseline")
    delta = delta.reset_index().assign(month=lambda x:x["day"].dt.to_period("M"))
    rows = []
    for month, current in delta.groupby("month"):
        other = delta.loc[~delta["month"].eq(month)]
        for arm in outcomes.columns.drop("baseline"):
            rows.append({"month":month,"arm":arm,"n_events":len(current),"n_outside":len(other),
                         "within_month_delta":current[arm].mean(),"excluding_month_delta":other[arm].mean()})
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "month_influence.csv", index=False)
    print(result.groupby("arm")["excluding_month_delta"].agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main()
