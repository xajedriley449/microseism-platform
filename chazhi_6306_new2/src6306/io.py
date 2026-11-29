import hashlib
import json
from pathlib import Path

import pandas as pd


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_table(path, sheet=0):
    """Detect Excel by bytes: the historical catalog has an incorrect .csv suffix."""
    path = Path(path)
    with path.open("rb") as f:
        magic = f.read(8)
    if magic.startswith(b"PK\x03\x04"):
        with path.open("rb") as f:
            return pd.read_excel(f, sheet_name=sheet, engine="openpyxl"), "xlsx_by_signature"
    if magic.startswith(bytes.fromhex("d0cf11e0a1b11ae1")):
        with path.open("rb") as f:
            return pd.read_excel(f, sheet_name=sheet, engine="xlrd"), "xls_by_signature"
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding), "csv_" + encoding
        except UnicodeDecodeError:
            pass
    raise ValueError(f"无法识别文本编码：{path}")


def template_table(root, relative, columns):
    path = Path(root) / relative
    if not path.exists():
        raise FileNotFoundError(f"模板缺失，请恢复文件：{relative}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    absent = set(columns) - set(df.columns)
    if absent:
        raise ValueError(f"{relative} 缺少字段：{sorted(absent)}")
    return df
