"""Retrieve the publisher's XLSX and audit the Jinjia R3 historical replay in memory."""

import argparse
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile


SOURCE_URL = (
    "https://journals.plos.org/plosone/article/file?"
    "type=supplementary&id=info:doi/10.1371/journal.pone.0216464.s001"
)
SOURCE_SHA256 = "7df4f04bcebfc2ad24529ff635a61613a053d46781408928c1edb732f1996052"
XML = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
EXCEL_EPOCH = date(1899, 12, 30)
ENERGY_THRESHOLD = 10_000
DAILY_ENERGY_TOLERANCE = Decimal("0.001")
HISTORY_DAYS = 9


def load_source():
    with urlopen(SOURCE_URL, timeout=30) as response:
        data = response.read()
    if sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("Publisher bytes differ from the audited XLSX")
    return data


def numeric_rows(workbook, member):
    sheet = ElementTree.fromstring(workbook.read(member))
    for row in sheet.findall("./x:sheetData/x:row", XML):
        cells = row.findall("./x:c", XML)
        if cells and all(cell.get("t", "n") == "n" for cell in cells):
            yield int(row.attrib["r"]), [
                Decimal(cell.findtext("x:v", namespaces=XML)) for cell in cells
            ]


def read_sheets(data):
    events = defaultdict(list)
    daily = {}
    with ZipFile(BytesIO(data)) as workbook:
        for row, values in numeric_rows(workbook, "xl/worksheets/sheet1.xml"):
            serial, day_fraction, x, y, z, energy = values
            day = EXCEL_EPOCH + timedelta(days=int(serial))
            seconds = round(day_fraction * 86_400)
            stamp = str(timedelta(seconds=seconds)).zfill(8)
            events[day].append((row, stamp, (x, y, z), energy))
        for _, values in numeric_rows(workbook, "xl/worksheets/sheet2.xml"):
            serial, energy, count = values
            day = EXCEL_EPOCH + timedelta(days=int(serial))
            if day in daily:
                raise ValueError(f"Duplicate daily aggregate for {day}")
            daily[day] = (energy, int(count))
    ordered_days = sorted(daily)
    if len(ordered_days) != (ordered_days[-1] - ordered_days[0]).days + 1:
        raise ValueError("R3 daily aggregates are not contiguous")
    if events.keys() - daily.keys():
        raise ValueError("Event rows exist outside the R3 daily series")
    return events, daily, ordered_days


def audit(data):
    events, daily, days = read_sheets(data)
    differences = {}
    positives = {}
    for day, (reported_energy, reported_count) in daily.items():
        rows = events.get(day, [])
        if len(rows) != reported_count:
            raise ValueError(f"R3 count mismatch on {day}")
        event_energy = sum(row[-1] for row in rows)
        difference = reported_energy - event_energy
        if abs(difference) > DAILY_ENERGY_TOLERANCE:
            differences[day] = {
                "date": str(day),
                "daily_total_j": float(reported_energy),
                "event_sum_j": float(event_energy),
                "daily_minus_event_j": float(difference),
            }
        for row, stamp, location, energy in rows:
            if energy >= ENERGY_THRESHOLD:
                positives.setdefault(day, []).append({
                    "spreadsheet_event_row": row,
                    "time_as_recorded": stamp,
                    "xyz_as_recorded": [float(value) for value in location],
                    "energy_j": float(energy),
                })
    eligible = days[HISTORY_DAYS:]
    histories = {
        day: days[i - HISTORY_DAYS:i] for i, day in enumerate(days) if i >= HISTORY_DAYS
    }
    dense = [day for day in eligible if all(prior in events for prior in [*histories[day], day])]
    without_discrepancies = [
        day for day in eligible if differences.keys().isdisjoint([day, *histories[day]])
    ]
    return {
        "source": {
            "article": "https://doi.org/10.1371/journal.pone.0216464",
            "supplement": "https://doi.org/10.1371/journal.pone.0216464.s001",
            "download_url": SOURCE_URL,
            "sha256": SOURCE_SHA256,
            "size_bytes": len(data),
            "scope": "Jinjia mine 11224 working face, R3 roadway heading area",
            "event_sheet": "Partial data",
            "independent_check_sheet": "Region R3 data",
        },
        "days": {
            "start_inclusive": str(days[0]),
            "end_inclusive": str(days[-1]),
            "contiguous_aggregate_days": len(days),
            "event_count": sum(map(len, events.values())),
            "days_with_any_event": len(events),
            "days_with_zero_recorded_events": len(days) - len(events),
            "days_with_count_reconciled": len(days),
            "days_with_energy_reconciled_within_0_001_j": len(days) - len(differences),
            "energy_discrepancies": list(differences.values()),
            "threshold_j_inclusive": ENERGY_THRESHOLD,
            "positive_days": len(positives),
            "positive_events": sum(map(len, positives.values())),
            "negative_days": len(days) - len(positives),
        },
        "replay": {
            "history_days": HISTORY_DAYS,
            "forecast_days": 1,
            "all_nine_history_dates_have_aggregates_days": len(eligible),
            "eligible_incidence_negative_days": len(eligible) - sum(day in positives for day in eligible),
            "eligible_zero_recorded_events_days": sum(day not in events for day in eligible),
            "requires_any_event_on_each_of_nine_history_dates_and_target_days": len(dense),
            "dense_positive_days": sum(day in positives for day in dense),
            "drop_any_energy_discrepancy_in_target_or_history_days": len(without_discrepancies),
            "drop_any_energy_discrepancy_in_target_or_history_positive_days": sum(
                day in positives for day in without_discrepancies
            ),
            "positive_dates": [
                {
                    "date": str(day),
                    "events": rows,
                    "prior_nine_day_activity_days": sum(prior in events for prior in histories[day]),
                    "prior_nine_day_catalog_events": sum(len(events.get(prior, [])) for prior in histories[day]),
                }
                for day, rows in positives.items() if day in histories
            ],
        },
        "interpretation": [
            "The 868 events described in the article are from the broader test area. Exact per-date count agreement supports the records for R3 alone. Daily aggregates cannot identify unrecorded events or independently verify monitoring uptime.",
            "Forecast windows use recorded calendar dates. Event receipt times, timezone provenance, coordinate datum, blast classification and earlier source versions are unavailable in the XLSX. The D-2 mining-report information protocol cannot be reproduced here. Other mines' grids and reporting latency are site-specific.",
            "Both high positives are eligible with nine calendar dates of history. The July 4 event is about 1822 J above threshold and July 4 daily energy differs by about 19 J between sheets. Excluding both days with energy mismatches and their affected windows leaves only the September 20 positive.",
            "An independent chronological fit with at least one high day and a subsequent positive test can test at most one high day. Locking parameters elsewhere can test both, but the exact two-sided paired sign test on the two location cases has minimum p=0.5. The R3 record supports a small external archive check and cannot independently establish a repeatable positive-day 3D advantage. No model was trained or scored for this audit.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the report to this JSON file")
    args = parser.parse_args()
    report = json.dumps(audit(load_source()), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
