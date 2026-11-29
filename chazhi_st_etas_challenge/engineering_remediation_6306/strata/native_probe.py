"""Inspect the original 6D2 geological borehole without converting originals in place."""

from pathlib import Path
import hashlib
import json
import re
import sys
from tempfile import TemporaryDirectory

import ezdxf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "chazhi_st_geology_graph/v2_dated_geometry"))
from cad_native_extract import native_read, julian_dates

archive = ROOT / "all_data/东滩/4.23东滩"
source, = archive.rglob("6D2柱状图.dwg")
output = HERE / "6D2.native.dxf"
with TemporaryDirectory(dir=HERE, prefix="native_") as temp:
    dates, _, log = native_read(source, Path(temp), output)
doc = ezdxf.readfile(output)
entries = []
for entity in doc.modelspace().query("TEXT MTEXT"):
    label = entity.plain_text() if entity.dxftype() == "MTEXT" else entity.dxf.text
    point = entity.dxf.insert
    entries.append({"layer": entity.dxf.layer, "handle": entity.dxf.handle, "x": point.x, "y": point.y,
                    "text": label})
result = {"source": source.as_posix(), "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
          "native_dates": julian_dates(dates), "entries": entries}
(HERE / "6D2.native.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
for item in entries:
    if re.search(r"6D2|竣工|地面|标高|坐标|孔深|3上|3煤|钻孔|392\d{3}|204\d{5}", item["text"]):
        print(json.dumps(item, ensure_ascii=False))
