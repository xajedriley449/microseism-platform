"""Join replacement and feedback arms to the exact frozen scoring keys."""

from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
KEYS = ["date", "event_id", "source_row", "ix", "iy", "iz"]
METRICS = ["mass_nll", "hit_1", "hit_2p5"]
SEED = 63061126


def normalize(frame, method):
    result = frame[KEYS + METRICS].copy().sort_values(KEYS, ignore_index=True)
    if result.duplicated(KEYS).any():
        raise ValueError(f"Duplicate event keys for {method}")
    return result.assign(arm=method)


def score_table(arms, reference, label):
    rows, comparisons = [], []
    for name, frame in arms.items():
        pd.testing.assert_frame_equal(frame[KEYS], reference[KEYS])
        rows.append({"cohort": label, "arm": name, "events": len(frame), "positive_days": frame.date.nunique(),
                     "mass_nll": frame.mass_nll.mean(), "hit_1": int(frame.hit_1.sum()),
                     "hit_2p5": int(frame.hit_2p5.sum())})
        if name == "observed":
            continue
        lag = (pd.to_datetime(reference.date) - pd.Timestamp("2023-04-10")).dt.days
        blocks = lag // 14
        for metric in METRICS:
            delta = frame[metric].astype(float) - reference[metric].astype(float)
            sums = delta.groupby(blocks).agg(["sum", "size"]).to_numpy()
            sample = np.random.default_rng(SEED).integers(len(sums), size=(5000, len(sums)))
            delta_sum, size = sums[sample].sum(axis=1).T
            low, high = np.quantile(delta_sum / size, [0.025, 0.975])
            comparisons.append({"cohort": label, "arm": name, "metric": metric, "delta": delta.mean(),
                                "q025": low, "q975": high, "blocks": len(sums)})
    return rows, comparisons


def main():
    replay = pd.read_csv(HERE / "replay/events.csv", dtype={"event_id": str, "seed": str})
    controls = pd.read_csv(HERE / "controls/event_scores.csv", dtype={"event_id": str})
    feedback = pd.read_csv(HERE / "feedback/events.csv", dtype={"event_id": str, "seed": str})
    arms = {
        "observed": normalize(replay.query("method == 'observed' and seed == 'archive'"), "observed"),
        "empty": normalize(replay.query("method == 'empty' and seed == 'none'"), "empty"),
        "uniform": normalize(replay.query("method == 'uniform' and seed == 'mean_field'"), "uniform"),
        "gaussian": normalize(replay.query("method == 'gaussian' and seed == 'mean_field'"), "gaussian"),
        "direct_front": normalize(controls.query("arm == 'direct_train_front_gaussian'"), "direct_front"),
    }
    all_events = arms["observed"]
    assert (len(all_events), all_events.date.nunique()) == (137, 105)
    rows, pairs = score_table(arms, all_events, "full")
    active_feedback = normalize(feedback.loc[feedback.seed.eq("mean_field")], "feedback")
    for label, in_scope in (
        ("feedback_1_90", active_feedback[KEYS]),
        ("feedback_1_30", active_feedback.query("date <= '2023-05-09'")[KEYS]),
        ("feedback_31_90", active_feedback.query("date > '2023-05-09'")[KEYS]),
        ("full_91_plus", all_events.query("date >= '2023-07-09'")[KEYS]),
    ):
        paired = {name: frame.merge(in_scope, on=KEYS, validate="one_to_one") for name, frame in arms.items()}
        if label.startswith("feedback"):
            paired["feedback"] = active_feedback.merge(in_scope, on=KEYS, validate="one_to_one")
        new_rows, new_pairs = score_table(paired, paired["observed"], label)
        rows.extend(new_rows)
        pairs.extend(new_pairs)

    result = pd.DataFrame(rows)
    result.to_csv(HERE / "space_comparison.csv", index=False)
    pd.DataFrame(pairs).to_csv(HERE / "space_paired_14d.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
