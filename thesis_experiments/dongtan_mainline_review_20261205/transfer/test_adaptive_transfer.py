"""Regression tests for the transfer inputs and 6307 archive cutoff."""
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from run_adaptive_transfer import FAMILIES, MINING_ORDER, POLICIES, THRESHOLDS, scenario_inputs, select
from intake import biff_catalogue


class ScenarioInputsTest(unittest.TestCase):
    def test_tuning_and_donors_exclude_snapshot_day_and_later(self):
        snapshot = "2024-03-28 04:26:51+08:00"
        before = pd.date_range("2024-03-25", periods=3)
        after = pd.date_range("2024-03-28", periods=3)
        dates = before.append(after)
        events = {face: pd.DataFrame({"day": dates}) for face in MINING_ORDER}
        scores = pd.DataFrame([
            {"face": "6306", "stage": "few", "threshold": threshold, "family": family,
             "policy": policy, "alpha": alpha, "half": 20 if policy == "fading" else 0, "day": day}
            for threshold in THRESHOLDS for family in FAMILIES for policy in POLICIES
            for alpha in ((0.0,) if policy == "baseline" else (0.5, 1.0)) for day in dates
        ])
        earlier = scores["day"].isin(before)
        scores["nll"] = 10.0
        scores.loc[earlier, "nll"] = 2.0
        scores.loc[(earlier & scores["alpha"].eq(0.5)) | (~earlier & scores["alpha"].eq(1.0)), "nll"] = 1.0
        key = ("cd", "lagged_front", "fading")
        self.assertEqual(select(scores)[0][key], (1.0, 20))
        cutoff, archives, partition, tuning = scenario_inputs(snapshot, events, scores)
        self.assertEqual(cutoff, pd.Timestamp("2024-03-28"))
        self.assertTrue(partition["day"].lt(cutoff).all())
        self.assertEqual(tuning[key], (0.5, 20))
        for rows in archives.values():
            self.assertListEqual(rows["day"].tolist(), before.tolist())

        with self.assertRaisesRegex(ValueError, "insufficient pre-snapshot tuning outcomes"):
            scenario_inputs(snapshot, events, scores.loc[scores["day"].ge(cutoff)])


class CatalogueIntakeTest(unittest.TestCase):
    def test_biff_payload_cannot_spill_into_the_next_record(self):
        malformed = {
            "Truncated BIFF record header": b"\x04\x02",
            "Truncated BIFF record": pack("<HH", 0x0204, 8) + b"\0",
            "BIFF label crosses its record boundary": pack("<HHHHHH", 0x0204, 8, 0, 0, 0, 2) + pack("<HH", 0x000A, 0),
            "Invalid BIFF number length": pack("<HH", 0x0203, 6) + bytes(6) + pack("<HH", 0x000A, 0),
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "damaged.xls"
            for message, content in malformed.items():
                with self.subTest(message=message):
                    path.write_bytes(content)
                    with self.assertRaisesRegex(ValueError, message):
                        biff_catalogue(path)


if __name__ == "__main__":
    unittest.main()
