"""Audit the published Gaojiapu and Cuimu event supplements without imputing coverage."""

import csv
import hashlib
import json
import math
import re
from datetime import date, datetime, time, timedelta
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from openpyxl import load_workbook


HERE = Path(__file__).resolve().parent
SOURCE = "https://ndownloader.figshare.com/files/49659672"
SHA256 = "8dbc3e64d6714fe6892a35497e81726373a41777ff1d55706dc31ce9e27249de"
MD5 = "ee60a4c4bf561aa83e9e2e77a8134338"
THRESHOLD = 10_000
HISTORY_DAYS = 9
EVENT_COLUMNS = ("Data", "CZAS", "X", "Y", "Z", "ENERGIA")


def read_member(archive, member):
    # The published .xls filenames actually contain OOXML workbooks.
    workbook = load_workbook(BytesIO(archive.read(member)), read_only=True, data_only=True)
    try:
        if len(workbook.sheetnames) != 1:
            raise ValueError(f"Expected one sheet in the published workbook {member}")
        return list(workbook.active.values)
    finally:
        workbook.close()


def audit_member(archive, member):
    rows = read_member(archive, member)
    header = rows[0]
    if tuple(column for column in header if column != "neng") != EVENT_COLUMNS:
        raise ValueError(f"Unexpected column names in {member}: {rows[0]}")
    index = tuple(header.index(column) for column in EVENT_COLUMNS)
    log_column = header.index("neng") if "neng" in header else None
    records = []
    for row_number, row in enumerate(rows[1:], start=2):
        if all(value is None for value in row):
            continue
        day, clock, x, y, z, energy = (row[k] for k in index)
        if not isinstance(day, date) or not isinstance(clock, time):
            raise ValueError(f"Unrecognized date/time in {member}:{row_number}")
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in (x, y, z, energy)):
            raise ValueError(f"Non-numeric coordinate or energy in {member}:{row_number}")
        if log_column is not None and not math.isclose(row[log_column], math.log10(energy), abs_tol=1e-10):
            raise ValueError(f"Published log energy does not match ENERGIA in {member}:{row_number}")
        records.append((datetime.combine(day, clock), x, y, z, energy))
    if not records:
        raise ValueError(f"No event-shaped rows in {member}")

    first, last = (transform(record[0] for record in records).date() for transform in (min, max))
    named_start, named_end = map(date.fromisoformat, re.findall(r"\d{4}-\d{2}-\d{2}", member))
    pool = set(records)
    observed_days = {record[0].date() for record in pool}
    # These count what is present in the supplement. Neither establishes mine monitoring coverage.
    warm_end = max(first, named_start) + timedelta(days=HISTORY_DAYS)
    in_named_range = {record for record in pool if named_start <= record[0].date() <= named_end}
    high = {record for record in in_named_range if record[-1] >= THRESHOLD}
    after_warmup = {record for record in high if record[0].date() >= warm_end}
    eligible = {record for record in after_warmup if all(record[0].date() - timedelta(days=lag) in observed_days
                                                         for lag in range(1, HISTORY_DAYS + 1))}
    return {
        "mine": member.split(" ", 1)[0],
        "archive_member": member,
        "columns": "|".join(header),
        "named_start": named_start.isoformat(),
        "named_end": named_end.isoformat(),
        "first_event_day": first.isoformat(),
        "last_event_day": last.isoformat(),
        "event_days_in_observed_span": len(observed_days),
        "calendar_days_in_observed_span": (last - first).days + 1,
        "event_rows": len(records),
        "exact_duplicates_within_sheet": len(records) - len(pool),
        "unique_events_outside_named_range": len(pool - in_named_range),
        "energy_numeric_min": min(record[-1] for record in records),
        "energy_numeric_max": max(record[-1] for record in records),
        "energy_numeric_sum_all_rows": math.fsum(record[-1] for record in records),
        "high_numeric_unique_in_named_range": len(high),
        "high_numeric_unique_after_9_day_warmup": len(after_warmup),
        "high_numeric_unique_after_9_dates_with_records": len(eligible),
        "prior9_high_target_dates": "|".join(sorted({record[0].date().isoformat() for record in eligible})),
    }


def main():
    with urlopen(SOURCE, timeout=25) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Published archive SHA-256 mismatch")
    with ZipFile(BytesIO(payload)) as archive:
        audit = [audit_member(archive, member) for member in sorted(archive.namelist()) if member.endswith(".xls")]
        cuimu_monthly = read_member(archive, "Cuimu data/Time series diagram of tremors.xlsx")
        aggregate = next(row for row in cuimu_monthly[1:] if str(row[0]) == "2021.03")
        gaojiapu_monthly = read_member(archive, "Gaojiapu data/Time series diagram of tremors.xlsx")
        gaojiapu_first_quarter = [{"period": str(row[0]), "frequency": row[1], "energy": row[2]}
                                 for row in gaojiapu_monthly[1:] if str(row[0]) in {"2018.01", "2018.02", "2018.03"}]
    march = next(row for row in audit if row["mine"] == "Cuimu" and row["named_start"] == "2021-03-01")
    first_quarter_member = next(row for row in audit if row["mine"] == "Gaojiapu" and row["named_start"] == "2018-01-01")
    with (HERE / "source_windows.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)

    summary = {
        "article_doi": "10.3390/app142210172",
        "dataset_doi": "10.6084/m9.figshare.27186771.v1",
        "dataset_metadata": "https://api.figshare.com/v2/articles/27186771",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "creator": "Yinfeng Zhang",
        "archive_url": SOURCE,
        "bytes": len(payload),
        "sha256": SHA256,
        "publisher_md5": MD5,
        "event_workbooks": len(audit),
        "numeric_energy_threshold": THRESHOLD,
        "cuimu_march": {**march, "figure_20_monthly_frequency": aggregate[1], "figure_20_monthly_energy": aggregate[2]},
        "gaojiapu_first_quarter": {"event_member": first_quarter_member, "figure_5_monthly": gaojiapu_first_quarter},
        "time_zone_in_workbooks": "unspecified",
        "status": "source audit only, no prediction scores from these supplements",
    }
    (HERE / "audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
