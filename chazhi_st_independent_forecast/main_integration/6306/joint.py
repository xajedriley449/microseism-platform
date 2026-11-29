"""Combine the frozen space and count experiments on identical dates."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent / "fusion_check"))
from summarize_space import paired_interval


ARMS = (("main", "main"), ("selected_fusion", "main"), ("main", "local_selected"),
        ("selected_fusion", "local_selected"), ("statistical", "local_prior"))


def main():
    counts = pd.read_csv(ROOT / "count/daily.csv", dtype={"site": str})
    counts = counts.loc[counts.site.eq("6306")]
    scores = pd.read_csv(HERE / "events.csv")
    base = pd.read_csv(ROOT / "count/summary.csv", dtype={"site": str})
    base = base.loc[base.site.eq("6306") & base.space.eq("T_D2_refit") & base.method.eq("main")]
    records = []
    for window in ("common", "report_assisted"):
        daily = counts.loc[counts.window.eq(window)].pivot(index=["date", "n_cd"], columns="method", values="count_nll")
        daily = daily.reset_index().set_index("date")
        spatial = scores.loc[scores.in_strict.eq(1)] if window == "common" else scores
        actual = spatial.loc[spatial.arm.eq("main")].groupby("date").size().reindex(daily.index, fill_value=0)
        np.testing.assert_array_equal(actual, daily.n_cd)
        losses = spatial.groupby(["date", "arm"]).density_nll.sum().unstack().reindex(daily.index, fill_value=0)
        reference = base.loc[base.window.eq(window), "joint_nll"].item()
        for count, space in ARMS:
            # The voxel-volume terms and factorial correction cancel between arms.
            delta = daily[count] - daily["main"] + losses[space] - losses["main"]
            stats = paired_interval(delta, "month")
            records.append({"window": window, "days": len(daily), "events": daily.n_cd.sum(), "count": count,
                            "space": space, "joint_nll": reference + stats["delta"], **stats})
    pd.DataFrame(records).to_csv(HERE / "joint_integration.csv", index=False)


if __name__ == "__main__":
    main()
