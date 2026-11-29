"""Synthetic tests only; temporary files are never used as 6306 research data."""
import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from common import digest, fit_scales, save_json, metrics
from prepare_6306_levels import render
from run_6306_levels import identity, code_identity, select_period
from finish_6306 import audit_data, lock_session, verify_run, run_name, SETTINGS, immutable_files
from finish_6306_report import rank_map, case_indices, same_metric, build_report


def fixture(root):
    root = Path(root)
    data, source, runs, session = [root/name for name in ("data", "source", "runs", "session")]
    for p in (data, source, runs): p.mkdir()
    dates = pd.date_range("2022-12-15", "2023-07-05").strftime("%Y-%m-%d").to_numpy()
    xe, ye = np.array([0., 100., 200.]), np.array([0., 100., 200.])
    events = []
    for i, date in enumerate(dates):
        events.append(dict(event_id=f"small_{i}", date=date, x=25.+i % 2*100, y=40., energy_J=100.+i))
        if date in ("2022-12-27", "2023-01-05", "2023-04-12", "2023-07-03"):
            events.append(dict(event_id=f"large_{i}", date=date, x=200., y=200., energy_J=1e5))
    events = pd.DataFrame(events)
    inputs, counts, daily, samples = [], [], [], []
    for i, date in enumerate(dates):
        g = events[events.date.eq(date)]
        x, n = render(g, xe, ye, 50., 1e5)
        inputs.append(x.astype(np.float32)); counts.append(n)
        daily.append(dict(date=date, monitoring_status="normal", n_events=len(g), n_outside_grid=0,
                          n_high=int((g.energy_J >= 1e5).sum()), catalog_edge_day=False))
        samples.append(dict(target_index=i, target_date=date, input_start=dates[i-10] if i >= 10 else "",
            input_end=dates[i-1] if i else "", split="train" if date < "2023-01-01" else "test",
            usable=i >= 10, reason="" if i >= 10 else "insufficient_history"))
    n = np.stack(counts)
    np.savez_compressed(data/"dataset.npz", inputs=np.stack(inputs), target=(n > 0).astype(np.uint8),
                        event_counts=n, dates=dates.astype("U10"), x_edges=xe, y_edges=ye)
    pd.DataFrame(samples).to_csv(data/"sample_manifest.csv", index=False)
    pd.DataFrame(daily).to_csv(data/"daily_audit.csv", index=False)
    pd.DataFrame(daily).to_csv(source/"daily_manifest.csv", index=False)
    events.to_csv(source/"events_selected.csv", index=False)
    save_json(source/"dataset_config.json", {"fixture": "SYNTHETIC TEST ONLY"})
    cfg = dict(thresholds_J=[1e4, 1e5], threshold_J=1e5, seq_len=10, sigma_m=50., coverage="strict",
        channels=["all_event_count_per_ha", "low_energy_J_per_ha", "high_energy_J_per_ha"],
        source_hashes={name: digest(source/name) for name in ("events_selected.csv", "daily_manifest.csv", "dataset_config.json")},
        dataset_sha256=digest(data/"dataset.npz"), samples_sha256=digest(data/"sample_manifest.csv"),
        daily_audit_sha256=digest(data/"daily_audit.csv"))
    save_json(data/"config.json", cfg)
    return data, source, runs, session


def fake_run(folder, period, mode, seed, ctx):
    """Known predictions for validation tests; checkpoint is clearly not a model."""
    folder.mkdir(parents=True)
    (folder/"evaluation").mkdir()
    ti, ei = select_period(ctx["samples"], period)
    arr = ctx["arr"]
    c = dict(SETTINGS, action="train", period=period, task="high", input_mode=mode, seed=seed,
        checkpoint=None, identity=ctx["identity"], code_identity=ctx["code_identity"],
        train_target_start=str(arr["dates"][ti[0]]), train_target_end=str(arr["dates"][ti[-1]]),
        evaluation_start=str(arr["dates"][ei[0]]), evaluation_end=str(arr["dates"][ei[-1]]))
    save_json(folder/"run_config.json", c)
    save_json(folder/"training_summary.json", dict(c, train_ids=ti.tolist(), eval_ids=ei.tolist(),
        scales=fit_scales(arr["inputs"], ti, 10).tolist()))
    save_json(folder/"completed.json", {"action": "train", "period": period})
    pd.DataFrame(dict(epoch=np.arange(1, 16), train_bce=np.full(15, .1))).to_csv(folder/"loss_log.csv", index=False)
    (folder/"last_model.pth").write_text("SYNTHETIC VALIDATION PLACEHOLDER; NOT A MODEL")
    p = np.broadcast_to(np.array([[.001, .002], [.003, .004]], dtype=np.float32), (len(ei), 1, 2, 2)).copy()
    np.savez_compressed(folder/"evaluation/predictions.npz", scores=p,
        targets=arr["target"][ei, 1:2], event_counts=arr["event_counts"][ei, 1:2],
        dates=arr["dates"][ei], level_names=np.array(["ge1e5"]), x_edges=arr["x_edges"], y_edges=arr["y_edges"])
    m = metrics(p[:, 0], arr["target"][ei, 1], arr["event_counts"][ei, 1], True)
    save_json(folder/"evaluation/summary.json", {"ge1e5": {"convlstm": m}})
    (folder/"evaluation/daily_metrics.csv").write_text("synthetic_placeholder\n")
    return p


class FinishTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data, self.source, self.runs, self.session = fixture(self.tmp.name)
        self.ctx, self.summary = audit_data(self.data, self.source)

    def tearDown(self):
        self.tmp.cleanup()

    def test_daily_rebuild_boundary_and_periods(self):
        self.assertEqual(self.summary["periods"]["A"]["high_events"], 2)
        self.assertEqual(self.summary["periods"]["B"]["high_events"], 1)
        self.assertEqual(int(self.ctx["arr"]["event_counts"][:, 1, -1, -1].sum()), 4)

    def test_future_input_guard(self):
        samples = pd.read_csv(self.data/"sample_manifest.csv", keep_default_na=False)
        samples.loc[10, "input_end"] = samples.loc[10, "target_date"]
        samples.to_csv(self.data/"sample_manifest.csv", index=False)
        cfg = self.ctx["cfg"].copy(); cfg["samples_sha256"] = digest(self.data/"sample_manifest.csv")
        save_json(self.data/"config.json", cfg)
        with self.assertRaisesRegex(ValueError, "history"):
            audit_data(self.data, self.source)

    def test_duplicate_source_guard(self):
        e = pd.read_csv(self.source/"events_selected.csv")
        pd.concat([e, e.iloc[:1]]).to_csv(self.source/"events_selected.csv", index=False)
        cfg = copy.deepcopy(self.ctx["cfg"])
        cfg["source_hashes"]["events_selected.csv"] = digest(self.source/"events_selected.csv")
        save_json(self.data/"config.json", cfg)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit_data(self.data, self.source)

    def test_carryover_input_guard(self):
        arr = {k: v.copy() for k, v in self.ctx["arr"].items()}
        arr["inputs"][11] += arr["inputs"][10]
        np.savez_compressed(self.data/"dataset.npz", **arr)
        cfg = self.ctx["cfg"].copy(); cfg["dataset_sha256"] = digest(self.data/"dataset.npz")
        save_json(self.data/"config.json", cfg)
        with self.assertRaises(AssertionError):
            audit_data(self.data, self.source)

    def test_missing_monitoring_guard(self):
        d = pd.read_csv(self.data/"daily_audit.csv")
        d.loc[10, "monitoring_status"] = "missing"
        d.to_csv(self.data/"daily_audit.csv", index=False)
        cfg = self.ctx["cfg"].copy(); cfg["daily_audit_sha256"] = digest(self.data/"daily_audit.csv")
        save_json(self.data/"config.json", cfg)
        with self.assertRaisesRegex(ValueError, "monitoring policy"):
            audit_data(self.data, self.source)

    def test_lock_refuses_drift_and_overwrite(self):
        lock_session(self.session, self.ctx)
        lock_session(self.session, self.ctx)
        changed = dict(self.ctx, code_identity={"changed": "yes"})
        with self.assertRaisesRegex(ValueError, "Frozen protocol"):
            lock_session(self.session, changed)
        other = self.session/"occupied"; other.mkdir(); (other/"keep.txt").write_text("keep")
        with self.assertRaises(ValueError): lock_session(other, self.ctx)
        self.assertEqual((other/"keep.txt").read_text(), "keep")

    def test_prediction_date_and_scale_guards(self):
        folder = self.runs/run_name("A", "all", 42)
        fake_run(folder, "A", "all", 42, self.ctx)
        verify_run(folder, "A", "all", 42, self.ctx)
        with np.load(folder/"evaluation/predictions.npz", allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        a["dates"] = a["dates"][::-1]
        np.savez_compressed(folder/"evaluation/predictions.npz", **a)
        with self.assertRaises(AssertionError): verify_run(folder, "A", "all", 42, self.ctx)

    def test_incomplete_run_rejected(self):
        folder = self.runs/"partial"; folder.mkdir()
        (folder/"loss_log.csv").write_text("epoch,train_bce\n1,0.1\n")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            verify_run(folder, "A", "all", 42, self.ctx)

    def test_rank_ties_and_case_selection(self):
        np.testing.assert_allclose(rank_map(np.ones((2, 2))), .5)
        np.testing.assert_allclose(rank_map(np.array([[0, 1], [1, 2]])), [[0, .5], [.5, 1]])
        y = np.zeros((8, 2, 2)); y[[2, 6], 0, 0] = 1
        chosen = dict(case_indices(y))
        self.assertEqual(set(chosen), {0, 2, 4, 6, 7})

    def test_no_positive_metrics_match(self):
        y = np.zeros((2, 2, 2), dtype=np.uint8)
        m = metrics(y.astype(float), y, y, True)
        same_metric(m, m, "no-positive test")
        self.assertIsNone(m["cell_average_precision"])

    def test_report_alignment_and_real_artifacts(self):
        lock_session(self.session, self.ctx)
        before = {p.name: digest(p) for p in self.data.iterdir() if p.is_file()}
        for period in ("A", "B"):
            for mode in ("all", "count", "energy"):
                folder = (self.runs if mode == "all" else self.session)/run_name(period, mode, 42)
                fake_run(folder, period, mode, 42, self.ctx)
        out = self.session/"report"
        build_report(self.runs, self.session, out, self.ctx)
        f = pd.read_csv(out/"metrics.csv")
        self.assertEqual(len(f), 15)
        self.assertTrue(f.loc[f.period.eq("A+B"), "AP"].isna().all())
        self.assertEqual(int(f.loc[f.period.eq("A+B") & f.method.eq("all"), "events"].iloc[0]), 3)
        index = pd.read_csv(out/"case_index.csv")
        self.assertEqual(int(index.high_events.sum()), 3)
        self.assertEqual(len(list((out/"cases").glob("*.pdf"))), len(index))
        self.assertTrue((out/"completed.json").exists())
        self.assertEqual(before, {p.name: digest(p) for p in self.data.iterdir() if p.is_file()})
        with self.assertRaises(ValueError): build_report(self.runs, self.session, out, self.ctx)


if __name__ == "__main__":
    unittest.main(verbosity=2)
