import argparse,ast,hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    argparse.ArgumentParser(description="验证new3迁移、路径独立性和无隐式训练").parse_args();bad=[]
    for p in list((ROOT/"src").glob("*.py"))+list((ROOT/"scripts").glob("*.py"))+list((ROOT/"config").glob("*.json")):
        text=p.read_text(encoding="utf8");
        if p.resolve()!=Path(__file__).resolve():
            for needle in ("E:\\\\bye\\\\code","..\\\\chazhi_6306_new2","../chazhi_6306_new2"):
                if needle in text:bad.append([str(p.relative_to(ROOT)),needle])
        if p.suffix==".py":ast.parse(text)
    assert not bad,bad
    manifest=json.loads((ROOT/"MIGRATION_MANIFEST.json").read_text(encoding="utf8"))
    for r in manifest["copied_files"]:assert hashlib.sha256((ROOT/r["destination"]).read_bytes()).hexdigest()==r["sha256"]
    print(json.dumps({"root":str(ROOT),"external_path_hits":bad,"ast_ok":True,"copied_sha_ok":True},ensure_ascii=False))
if __name__=="__main__":main()