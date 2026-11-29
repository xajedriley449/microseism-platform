"""Copy selected evidence from the old project; never write into its directory."""
import argparse
import datetime as dt
import os
from pathlib import Path
import shutil
import tempfile

from .io import sha256, write_json


CORE_MATERIALS = [
    "1.地质和开采技术资料/1.地质和开采技术资料/1.矿井基本情况、采掘工程平面图",
    "1.地质和开采技术资料/1.地质和开采技术资料/4.地质资料",
    "2.矿井开展的研究报告/2.矿井开展的研究报告/1.地应力测试报告",
    "2.矿井开展的研究报告/2.矿井开展的研究报告/4.矿井地质报告（含水文）",
    "2.矿井开展的研究报告/2.矿井开展的研究报告/5.结合钻孔柱状的岩体力学测试报告和煤层顶底板物理力学参数测试报告",
    "2.矿井开展的研究报告/2.矿井开展的研究报告/6.地震勘探及精细解释报告",
    "3.防冲设计/3.防冲设计/1.冲击倾向性测试报告",
    "3.防冲设计/3.防冲设计/2.煤层、采区和工作面冲击危险性评价报告/东滩煤矿评价报告（原）/东滩煤矿评价报告/4工作面冲击危险性评价报告/东滩煤矿63上06工作面冲击危险性评价及防冲设计.doc",
]

FILES = [
    ("data/6306_all.csv", "data/raw/6306_all.csv", True),
    ("data/6306_xyzet_rotated.csv", "data/reference/6306_xyzet_rotated.csv", False),
    ("data/img/GongZuoMian6306.png", "data/reference/GongZuoMian6306.png", False),
    ("data/data_trans copy-6306.py", "data/reference/legacy_rotation_source.py.txt", False),
    ("data/all2in2xyzet-6306.py", "data/reference/legacy_conversion_source.py.txt", False),
    ("risk_6306_mining/source/reports_raw.csv", "data/raw/production/reports_raw.csv", False),
    ("risk_6306_mining/source/source.json", "data/raw/production/source.json", False),
]


def copy_verified(source, target):
    source, target = Path(source), Path(target)
    digest = sha256(source)
    if target.exists():
        if sha256(target) != digest:
            raise FileExistsError(f"目标已有不同内容，拒绝覆盖：{target}")
        return "same_hash_skipped", digest
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tempname = tempfile.mkstemp(prefix=".copy_", dir=target.parent)
    os.close(fd)
    temporary = Path(tempname)
    try:
        shutil.copy2(source, temporary)
        if sha256(temporary) != digest:
            raise IOError(f"复制校验失败：{source}")
        if target.exists():
            raise FileExistsError(f"复制期间目标文件出现，拒绝覆盖：{target}")
        temporary.rename(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return "copied_verified", digest


def migrate(old, new, materials="core", dry_run=False):
    old, new = Path(old).resolve(), Path(new).resolve()
    if old == new or old in new.parents or new in old.parents:
        raise ValueError("新旧项目必须是相互独立的目录，推荐同级目录；禁止互相嵌套")
    if not (old / "data/6306_all.csv").is_file():
        raise FileNotFoundError(f"旧项目缺少 data/6306_all.csv：{old}")
    pairs, missing = [], []
    for src, dest, required in FILES:
        if (old / src).is_file():
            pairs.append((old / src, new / dest))
        else:
            missing.append({"path": src, "required": required})
    base = old / "data/4.23东滩"
    folders = [""] if materials == "all" else CORE_MATERIALS if materials == "core" else []
    for rel in folders:
        candidate = base / rel
        if not candidate.exists():
            missing.append({"path": str(candidate.relative_to(old)), "required": False})
            continue
        items = [candidate] if candidate.is_file() else sorted(candidate.rglob("*"))
        for src in items:
            if src.is_file():
                pairs.append((src, new / "data/raw/materials" / src.relative_to(base)))
    unique = {}
    for src, dest in pairs:
        if src.is_symlink() or not src.resolve().is_relative_to(old):
            raise ValueError(f"不复制软链接或旧目录外文件：{src}")
        if not dest.resolve().is_relative_to(new):
            raise ValueError(f"目标目录含外部链接：{dest}")
        unique[str(dest)] = (src, dest)
    pairs = list(unique.values())
    # Preflight conflicts before copying any files.
    for src, dest in pairs:
        if dest.exists() and sha256(src) != sha256(dest):
            raise FileExistsError(f"目标文件与来源不同，未开始复制：{dest}")
    records = []
    for number, (src, dest) in enumerate(pairs, 1):
        if dry_run:
            status, digest = "planned", None
        else:
            status, digest = copy_verified(src, dest)
        records.append({"source": str(src.relative_to(old)), "destination": str(dest.relative_to(new)),
                        "size_bytes": src.stat().st_size, "sha256": digest, "status": status})
        print(f"[{number}/{len(pairs)}] {status}: {src.name}", flush=True)
    result = {"old_project": str(old), "new_project": str(new), "mode": materials, "dry_run": dry_run,
              "total_bytes": sum(r["size_bytes"] for r in records), "files": records, "missing": missing}
    if not dry_run:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        write_json(new / "outputs" / "migration" / f"migration_{stamp}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="复制原始资料到新项目；旧项目只读")
    parser.add_argument("--old", required=True)
    parser.add_argument("--project", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--materials", choices=["core", "all", "none"], default="core")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = migrate(args.old, args.project, args.materials, args.dry_run)
    print(f"files={len(result['files'])}, bytes={result['total_bytes']}, optional_missing={len(result['missing'])}")
    for item in result["missing"]:
        print("MISSING:", item["path"])


if __name__ == "__main__":
    main()
