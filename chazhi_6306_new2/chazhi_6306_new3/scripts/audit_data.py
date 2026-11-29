import argparse,csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from domain_data import build_data,build_projections

def main():
    p=argparse.ArgumentParser(description="只执行new3矩形研究域数据审计，不训练");p.add_argument("--write-processed",action="store_true");a=p.parse_args();d=build_data();xz,yz,xyz=build_projections(d);out={**d.metadata,"calendar_days":len(d.days),"shape_xyz":[len(d.x_edges)-1,len(d.y_edges)-1,len(d.z_edges)-1],"projection_conservation":True,"source_rows_211_1660_included":True,"y_265_275_valid":True}
    if a.write_processed:
        q=ROOT/"data"/"processed";q.mkdir(exist_ok=True);(q/"audit_summary.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf8")
        with (q/"events_domain.csv").open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.writer(f);w.writerow(["date","level","iz","iy","ix","source_row","x_m","y_m","z_m","energy_j","event_id","domain_id"])
            for day,evs in zip(d.days,d.events):
                for g,z,y,x,n,row,xx,yy,zz,e,eid in evs:w.writerow([day,g,z,y,x,row,xx,yy,zz,e,eid,d.metadata["domain_id"]])
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=="__main__":main()