"""Check the scored cohorts and the values transcribed into the Word release."""
import csv
import hashlib
import json
import re
from pathlib import Path
from docx import Document

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent / "lunwen/6306论文修订"
NAME = "基于多视图融合的高能矿震时空概率预测研究_东滩六采区学术复核稿"
word = WORK / (NAME + ".docx")
pdf = WORK / (NAME + ".pdf")
doc = Document(word)
rows = [[tuple(cell.text.strip() for cell in row.cells) for row in t.rows] for t in doc.tables]
text = "\n".join(p.text for p in doc.paragraphs)


def records(rel):
    with (ROOT / rel).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


spatial = next(t for t in rows if ("近期KDE（59日）", "15.9679", "102", "124") in t)
models = {"recent_only":"近期KDE（59日）", "selected":"前缘背景与近期KDE混合"}
for r in records("baselines/summary.csv"):
    if r["split"] == "evaluation" and r["model"] in models:
        assert (models[r["model"]], f"{float(r['nll']):.4f}", r["hit1"], r["hit5"]) in spatial

regional = next(t for t in rows if any("0.41956→0.39045" in r for r in t))
for r in records("regional/simplified_region_summary.csv"):
    assert any((f"{r['observed_days']}/{r['days']}",
                f"{float(r['brier_raw']):.5f}→{float(r['brier_gamma']):.5f}",
                f"{float(r['logloss_raw']):.5f}→{float(r['logloss_gamma']):.5f}") == line[1:]
               for line in regional)
event_scores = records("regional/replayed_event_identity.csv")
identities = {(r["split"],r["event_id"],r["source_row"],r["day"]) for r in event_scores}
assert len(event_scores) == len(identities) == 149
maxdiff = max(abs(float(r["xyz_nll_replayed"])-float(r["xyz_nll_archive"])) for r in event_scores)
assert maxdiff < 3e-5
for r in records("baselines/component_comparison.csv"):
    if r["split"] == "evaluation" and r["model"] in models:
        assert f"{-float(r['network_minus_reference']):.4f}" in text
for term in ("第一章","第六章","2024年6月17日","2025年10月20日","0.2173","691起",
             "0.2305","0.0254","0.1021","643起","0.39045","0.44578","2024年3月28日"):
    assert term in text, term
assert "使研究中的每个预测日期都能回到具体的工作面条件下查验" not in text
base_audit = WORK / "东滩六采区整合工作稿/学术复核写作/版面核验/正式稿最终核验.json"
base = json.loads(base_audit.read_text(encoding="utf-8"))
report = {k:base[k] for k in ["pages","chapters","references","figures","tables","display_equations"]}
report["regional_paired_earthquakes"] = len(identities)
report["maximum_event_nll_replay_discrepancy"] = maxdiff
report["sha256"] = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [word, pdf]}
local_links = re.findall(r"\]\(([^)]+)\)", (ROOT / "实验复核报告.md").read_text(encoding="utf-8"))
assert all((ROOT / path).is_file() for path in local_links)
report["verified_report_links"] = len(local_links)
(ROOT / "交付核验.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
