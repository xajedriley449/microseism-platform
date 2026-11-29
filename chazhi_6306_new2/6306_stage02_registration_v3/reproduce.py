"""Reproduce registration from the actual returned CAD grid, never from seismic fitting."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

DXF_SHA = "1bd6503dcc3d6c621c73c38d4ec0977840b561a34c37d25586bf403971430fa8"
# Column-vector map: world_xy = CAD_TO_WORLD @ cad_xy + WORLD_OFFSET.
CAD_TO_WORLD = np.array([[.5, -np.sqrt(3)/2], [np.sqrt(3)/2, .5]])
WORLD_OFFSET = np.array([19000000., 0.])


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save_json(p, v): Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
def cad_world(p): return np.asarray(p, float)[..., :2] @ CAD_TO_WORLD.T + WORLD_OFFSET
def world_local(p, transform):
    a = np.radians(transform["clockwise_degrees"])
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (np.asarray(p, float) - transform["origin_world_xy_m"]) @ r


def read_feedback(p):
    with ZipFile(p) as z:
        summary = json.loads(z.read("summary.json"))
        if summary["source_sha256_before"] != DXF_SHA or summary["source_sha256_after"] != DXF_SHA:
            raise ValueError("This registered map is tied to a different original DXF hash; reverify the grid")
        def records(prefix):
            return [json.loads(line) for n in sorted(z.namelist()) if n.startswith(prefix) and n.endswith(".jsonl")
                    for line in z.read(n).decode("utf-8").splitlines()]
        return summary, records("all_text_"), records("coordinate_grid_"), records("native_region_")


def verify_grid(labels, grid):
    """Pair text values with the corresponding parallel grid line, not its text anchor."""
    segments = []
    for r in grid:
        p = np.asarray(r["cad_wcs_xyz"], float)[:, :2]
        for i, (a, b) in enumerate(zip(p[:-1], p[1:])):
            delta = b-a; length = np.linalg.norm(delta)
            if length > 100:
                segments.append({"handle": r["top_handle"], "segment": i, "a": a, "b": b,
                                 "angle": np.degrees(np.arctan2(delta[1], delta[0])) % 180})
    evidence, grouped, diagnostics = [], [], {}
    for axis, expected in ((0, 30.), (1, 120.)):
        ss = [r for r in segments if abs(r["angle"]-expected) < .1]
        theta = float(np.median([r["angle"] for r in ss]))
        normal = np.array([np.sin(np.radians(theta)), -np.cos(np.radians(theta))])
        qs = np.array([((r["a"]+r["b"])/2)@normal for r in ss])
        groups = []
        for i in np.argsort(qs):
            if not groups or abs(qs[i]-np.mean(qs[groups[-1]])) > 1:
                groups.append([int(i)])
            else: groups[-1].append(int(i))
        lines = [{"q": float(np.mean(qs[indices])), "segments": [ss[i] for i in indices]} for indices in groups]
        matches = []
        for lab in labels:
            s = lab["text"]
            if lab["layer"] != "经纬网" or not s.isdigit(): continue
            value = int(s)
            if (axis == 0) != (value > 10000000): continue
            q = np.array(lab["cad_wcs_xyz"][:2])@normal
            j = int(np.argmin([abs(l["q"]-q) for l in lines]))
            line = lines[j]
            matches.append({"axis": "X" if axis == 0 else "Y", "label_handle": lab["top_handle"],
                            "original_text": s, "value": value, "group": j, "line_q": line["q"],
                            "text_to_line_perpendicular_distance_cad": abs(float(q-line["q"])),
                            "line_handles": sorted(set(s["handle"] for s in line["segments"])),
                            "offset_candidate": value-line["q"]})
        bias = float(np.median([r["offset_candidate"] for r in matches]))
        for r in matches:
            if r["text_to_line_perpendicular_distance_cad"] > 200:
                r.update(accepted=False, reason="no_nearby_line_in_exported_long_grid_segments")
            elif abs(r["offset_candidate"]-bias) > 1:
                r.update(accepted=False, reason="numeric_annotation_inconsistent_with_grid_sequence")
            else:
                r.update(accepted=True, reason="matched_line_with_consistent_grid_sequence")
        evidence.extend(matches)
        for j, line in enumerate(lines):
            values = {r["value"] for r in matches if r["group"]==j and r["accepted"]}
            if len(values) != 1: continue
            grouped.append({"axis_index": axis, "group": j, "world_value": float(next(iter(values))),
                            "role": "holdout" if j % 3 == 0 else "fit", "segments": line["segments"]})
        diagnostics["XY"[axis]] = {"line_angle_degrees": theta, "accepted_texts": sum(r["accepted"] for r in matches),
                                  "distinct_grid_lines": len(lines), "median_grid_spacing_cad_units": float(np.median(np.diff([l["q"] for l in lines])))}
    # Estimate each affine row only with two thirds of distinct lines; reserve the rest.
    center = np.mean([s["a"] for g in grouped for s in g["segments"]], axis=0)
    checks, fitted = [], []
    for axis in (0, 1):
        train = [(p, g["world_value"]) for g in grouped if g["axis_index"]==axis and g["role"]=="fit"
                 for s in g["segments"] for p in (s["a"], s["b"])]
        target_ref = float(np.mean([v for _,v in train]))
        x = np.array([p for p,_ in train])-center
        coef = np.linalg.lstsq(np.column_stack([x, np.ones(len(x))]), np.array([v for _,v in train])-target_ref, rcond=None)[0]
        fitted.append({"axis": "XY"[axis], "coefficients": coef[:2].tolist(),
                       "offset": float(target_ref+coef[2]-coef[:2]@center)})
        for g in grouped:
            if g["axis_index"] != axis: continue
            for s in g["segments"]:
                for endpoint, p in enumerate((s["a"],s["b"])):
                    pred = (p-center)@coef[:2]+coef[2]+target_ref
                    closed = cad_world(p)[axis]
                    checks.append({"axis": "XY"[axis], "role": g["role"], "line_group": g["group"],
                                   "source_handle": s["handle"], "segment": s["segment"], "endpoint": endpoint,
                                   "cad_x": p[0], "cad_y": p[1], "grid_value": g["world_value"],
                                   "fit_error_m": float(pred-g["world_value"]), "closed_form_error_m": float(closed-g["world_value"])})
    max_error = max(abs(r["closed_form_error_m"]) for r in checks)
    if max_error > .01: raise ValueError(f"Grid verification failed: max error {max_error} m")
    unique = {(g["axis_index"],g["group"],g["role"]) for g in grouped}
    diagnostics.update(accepted_label_count=sum(r["accepted"] for r in evidence),
                       excluded_label_count=sum(not r["accepted"] for r in evidence),
                       unique_fit_lines=sum(r[2]=="fit" for r in unique), unique_holdout_lines=sum(r[2]=="holdout" for r in unique),
                       holdout_max_abs_error_m=max(abs(r["fit_error_m"]) for r in checks if r["role"]=="holdout"),
                       closed_form_max_abs_error_m=max_error, fitted_affine_rows=fitted,
                       interpretation="Numerical consistency inside this CAD drawing, not field-survey or seismic-location accuracy")
    return diagnostics, evidence, checks


def plotting(out, labels, geo, events, transform, font_path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.collections import LineCollection
    if font_path:
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()
    else:
        available={f.name for f in font_manager.fontManager.ttflist}
        for n in ("Microsoft YaHei","SimHei","Noto Sans CJK SC"):
            if n in available:plt.rcParams["font.family"]=n;break
    plt.rcParams["axes.unicode_minus"] = False
    extent = [-300,1950,-450,1150]
    palette={"煤巷":"#344957","岩巷":"#8a979f","工作面回采记录":"#c3cdd3","回采记录":"#c3cdd3",
             "断层":"#cc7979","物探断层":"#dcb3b3","精细解释断层":"#dcb3b3","钻孔":"#45639b","煤层露头线":"#b5bf9c"}
    def draw_background(ax):
        for layer,color in palette.items():
            lines=[]
            for r in geo:
                if r['layer']!=layer: continue
                a=world_local(cad_world(r['cad_wcs_xyz']),transform)
                if len(a)>1 and a[:,0].max()>=extent[0] and a[:,0].min()<=extent[1] and a[:,1].max()>=extent[2] and a[:,1].min()<=extent[3]:lines.append(a)
            ax.add_collection(LineCollection(lines,colors=color,linewidths=.65 if layer in ('煤巷','岩巷') else .32,alpha=.82))
        ax.set(xlim=extent[:2],ylim=extent[2:]);ax.set_aspect('equal')
    fig,ax=plt.subplots(figsize=(15.5,10.7));draw_background(ax)
    low=events[events.energy_j<1e5]; high=events[events.energy_j>=1e5]
    ax.scatter(low.local_x_m,low.local_y_m,s=4,c='#12898e',alpha=.16,label=f'其他事件（{len(low):,}次）',zorder=2)
    ax.scatter(high.local_x_m,high.local_y_m,s=48,c='#d63825',edgecolors='white',linewidths=.7,label=f'高能事件 E≥100000 J（{len(high)}次）',zorder=4)
    for name in ('补37','补30','170','东30'):
        r=next(r for r in labels if r['text']==name)
        u,v=world_local(cad_world([r['cad_wcs_xyz']]),transform)[0]
        ax.text(u,v,name,fontsize=10,color='#233f80',bbox=dict(facecolor='white',edgecolor='none',alpha=.75,pad=1),zorder=6)
    # Face names are displayed within the CAD roadways; not polygon boundaries.
    for x,y,name in [(1110,140,'63上06'),(1150,425,'63上05'),(1150,690,'63上04'),(1100,970,'63上03')]:
        ax.text(x,y,name,fontsize=12,color='#334a60',bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=2),zorder=7)
    ax.set(xlabel='工作面轴向 u / m',ylabel='工作面横向 v / m',title='6306工作面、邻面与真实微震分布\n原始CAD坐标网配准 → 矿区坐标 → 工作面轴向')
    ax.grid(alpha=.12);ax.legend(loc='upper right',framealpha=.96)
    fig.text(.07,.012,'2020-02-14—2024-01-18；红点为高能事件。钻孔名称仅表示文字标注位置，孔口位置待核。',fontsize=10,color='#536373')
    fig.tight_layout(rect=(0,.035,1,1));fig.savefig(out/'6306_registered_overlay.png',dpi=200);plt.close(fig)
    # Integer pixel dimensions at 100 dpi: exactly one metre per pixel here.
    fig=plt.figure(figsize=((extent[1]-extent[0])/100,(extent[3]-extent[2])/100),dpi=100)
    ax=fig.add_axes([0,0,1,1]);draw_background(ax);ax.set_axis_off()
    fig.savefig(out/'6306_registered_background.png',dpi=100,facecolor='white');plt.close(fig)
    from PIL import Image
    width,height=Image.open(out/'6306_registered_background.png').size
    save_json(out/'background_extent.json',{'coordinate_frame':'local_uv_m','extent_uv_m':extent,'origin':'upper',
        'image_size_pixels':[width,height],'pixel_center_to_u':f'u={extent[0]}+(column+0.5)*{extent[1]-extent[0]}/{width}',
        'pixel_center_to_v':f'v={extent[3]}-(row+0.5)*{extent[3]-extent[2]}/{height}',
        'purpose':'visual background only; not study domain or face mask'})


def main():
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--feedback',type=Path,default=root/'inputs/native_feedback.zip')
    p.add_argument('--events',type=Path,default=root/'inputs/events_local.csv')
    p.add_argument('--config',type=Path,default=root/'inputs/project_snapshot.json')
    p.add_argument('--output',type=Path,default=root/'results')
    p.add_argument('--font',type=Path)
    a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=True)
    if list(out.iterdir()):raise FileExistsError('Use an empty output directory; previous results are not overwritten')
    summary,labels,grid,geo=read_feedback(a.feedback)
    diag,evidence,checks=verify_grid(labels,grid)
    cfg=json.loads(a.config.read_text(encoding='utf-8-sig'));transform=cfg['transform']
    events=pd.read_csv(a.events)
    uv=world_local(events[['world_x_m','world_y_m']].to_numpy(),transform)
    prior=events[['local_x_m','local_y_m']].to_numpy()
    diff=float(np.max(abs(uv-prior)))
    if diff>1e-5:raise ValueError('Event coordinates do not match the supplied local transform')
    events['local_x_m'],events['local_y_m']=uv[:,0],uv[:,1]
    registration={'status':'CAD_GRID_REGISTRATION_VERIFIED','original_dxf_sha256':DXF_SHA,
        'input_feedback_sha256':sha(a.feedback),'event_csv_sha256':sha(a.events),'config_sha256':sha(a.config),
        'cad_to_world_column_vector_matrix':CAD_TO_WORLD.tolist(),'cad_to_world_translation_m':WORLD_OFFSET.tolist(),
        'forward_formula':'X=0.5*C_x-sqrt(3)/2*C_y+19000000; Y=sqrt(3)/2*C_x+0.5*C_y',
        'world_to_face_local':transform,'grid_validation':diag,'event_coordinate_recompute_max_error_m':diff,
        'event_count':len(events),'high_energy_threshold_j':100000,'high_energy_count':int((events.energy_j>=1e5).sum()),
        'cad_grid_verified':True,'field_survey_verified':False,'face_polygon_verified':False,'study_domain_finalized':False,
        'z_datum_verified':False,'z_policy':'Seismic Z unchanged. CAD Z not used as geological elevation.',
        'notes':['INSUNITS=4 is not used for scale conversion; 500-unit spacing matches 500 m numeric coordinate labels.',
                 'Only original DXF geometry passes through this CAD-to-world map. The already rotated PDF is not transformed.',
                 'Full event catalog overlay is descriptive; it does not choose a predictive study domain.']}
    save_json(out/'cad_registration.json',registration);save_json(out/'grid_label_associations.json',evidence)
    pd.DataFrame(checks).to_csv(out/'grid_validation.csv',index=False,encoding='utf-8-sig')
    rows=[]
    for r in labels:
        w=cad_world(r['cad_wcs_xyz']);u,v=world_local(w,transform)
        if -500<=u<=2200 and -650<=v<=1400:
            rows.append({'text':r['text'],'layer':r['layer'],'source_handle':r['top_handle'],'cad_x':r['cad_wcs_xyz'][0],
                         'cad_y':r['cad_wcs_xyz'][1],'world_x_m':w[0],'world_y_m':w[1],'local_u_m':u,'local_v_m':v,
                         'position_kind':'text_anchor_not_surveyed_object_position'})
    pd.DataFrame(rows).to_csv(out/'registered_labels.csv',index=False,encoding='utf-8-sig')
    selected={'煤巷','岩巷','断层','物探断层','精细解释断层','钻孔','煤层露头线','工作面回采记录','回采记录','3上煤底板标高','经纬网'}
    with (out/'registered_geometry.jsonl').open('w',encoding='utf-8') as f:
        for r in geo:
            if r['layer'] not in selected:continue
            w=cad_world(r['cad_wcs_xyz']);local=world_local(w,transform)
            f.write(json.dumps({**r,'world_xy_m':w.tolist(),'face_local_uv_m':local.tolist()},ensure_ascii=False)+'\n')
    plotting(out,labels,geo,events,transform,a.font)
    print(json.dumps({'status':registration['status'],'validation':diag,'event_count':len(events),'high_count':registration['high_energy_count']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
