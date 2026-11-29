"""Verify direct inference excludes seismic and Gaussian inputs, and check held-out folds."""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from faces import HERE, adapted
from field_net import FieldNet, SiteGrid, fit_priors, standardization


def verify_independence():
    torch.set_num_threads(1)
    old, new = adapted("6306"), adapted("1208")
    train = [(old, old.eligible & (old.dates <= "2021-12-31"))]
    location, scale = standardization(train)
    baseline = SiteGrid(new, fit_priors(train, 10000), location, scale, 10000, "cpu")
    removed = SimpleNamespace(**{**vars(new), "event_day": new.event_day[:0], "event_energy": new.event_energy[:0]})
    blank = SiteGrid(removed, (None,None), location, scale, 10000, "cpu")
    torch.manual_seed(1)
    direct = FieldNet("direct_nn").eval()
    with torch.no_grad():
        direct.logits[-1].weight.normal_(std=.6)
    index = int(np.flatnonzero(new.dates == "2023-04-01")[0])
    before, rate_a = baseline.predict(index, direct)
    after, rate_b = blank.predict(index, direct)
    np.testing.assert_array_equal(before, after)
    assert rate_a == rate_b
    np.testing.assert_allclose(before.sum(), 1.0, rtol=0, atol=1e-10)


def verify_folds(base):
    for folder in sorted(base.iterdir()):
        if not (folder / "summary.csv").exists():
            continue
        events = pd.read_csv(folder / "event_scores.csv", dtype={"site": str, "event_id": str})
        for test in ("6306", "1208", "7303", "7304"):
            packet = json.loads((folder / test / "frozen_source.json").read_text(encoding="utf-8"))
            assert packet["target_excluded"] == test and test not in packet["source_faces"] and len(packet["source_faces"]) == 3
            path = folder / test / "example.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as case:
                    np.testing.assert_allclose(case["direct_nn_xy"].sum(), 1.0, rtol=0, atol=1e-10)
                    expected = -np.expm1(-case["direct_nn_xy"]*case["direct_nn_expected_count"])
                    np.testing.assert_allclose(case["direct_nn_prob_any_xy"],expected,rtol=0,atol=1e-14)
            for _,group in events.loc[events.site.eq(test)].groupby("cohort"):
                keys = ["date", "event_id"]
                common = group.loc[group.model.eq("gaussian"), keys].sort_values(keys, ignore_index=True)
                for arm in ("direct_nn", "gaussian_nn"):
                    matched = group.loc[group.model.eq(arm), keys].sort_values(keys, ignore_index=True)
                    pd.testing.assert_frame_equal(common, matched)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE/"results")
    args = parser.parse_args()
    verify_independence()
    verify_folds(args.results)
    print("Direct map and rate reproduce exactly without a Gaussian packet or target catalogue; scored folds exclude the target face.")
