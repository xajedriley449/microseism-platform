"""Export and inspect the native GNSS drawing without modifying the archive."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import xml.etree.ElementTree as etree

import ezdxf


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
ARCHIVE = Path("D:/Backup/xwechat_files/wxid_6ulvwxffy86j22_a347/msg/file/2026-12/数据.rar")
sys.path.insert(0, str(WORKSPACE / "chazhi_st_geology_graph/v2_dated_geometry"))
from cad_native_extract import julian_dates, native_read


def main():
    with TemporaryDirectory(prefix="dongtan-gnss-cad-") as scratch:
        directory = Path(scratch)
        subprocess.run(["tar.exe", "-xf", str(ARCHIVE), "-C", scratch], check=True, timeout=60)
        drawing, = directory.rglob("*GNSS*.dwg")
        documents = list(directory.rglob("*地表*.docx"))
        datetime_info, _, _ = native_read(drawing, directory, ROOT / "station_layout.dxf")
        doc = ezdxf.readfile(ROOT / "station_layout.dxf")
        labels = []
        for layout in doc.layouts:
            for entity in layout.query("TEXT MTEXT ATTRIB ATTDEF"):
                pos = entity.dxf.insert
                value = entity.plain_text() if entity.dxftype() == "MTEXT" else entity.dxf.text
                labels.append({"space": layout.name, "layer": entity.dxf.layer, "handle": entity.dxf.handle,
                               "xy": [pos.x, pos.y], "text": value})
        notes = []
        for report in documents:
            with ZipFile(report) as zipped:
                parsed = etree.fromstring(zipped.read("word/document.xml"))
            ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
            for para in parsed.iter(ns + "p"):
                line = "".join(word.text or "" for word in para.iter(ns + "t"))
                if re.search("GNSS|测站|测点|沉降|坐标|监测点", line, flags=re.I):
                    notes.append(line)
        counts = Counter((e.dxf.layer, e.dxftype()) for e in doc.modelspace())
        audit = {"drawing": drawing.name, "archive_sha256": sha256(ARCHIVE.read_bytes()).hexdigest(),
                 "drawing_sha256": sha256(drawing.read_bytes()).hexdigest(),
                 "native_archive_times": julian_dates(datetime_info), "header_units": doc.header.get("$INSUNITS"),
                 "header_limits": [list(doc.header.get(key)) for key in ("$EXTMIN", "$EXTMAX")],
                 "layers": [{"layer": layer, "type": kind, "n": count} for (layer, kind), count in counts.items()],
                 "labels": labels, "report_paragraphs": notes}
    (ROOT / "drawing_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(labels)} labels and {len(notes)} report paragraphs annotated in drawing_audit.json")


if __name__ == "__main__":
    main()
