"""170孔水平层序情景下的KDE分层积分与来源拆分工具。"""
from pathlib import Path
import csv
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT=Path(__file__).resolve().parents[1]

def load_layers(path=ROOT/"data/reference/canonical_profiles.csv"):
    rows=[]
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            if r["borehole_id"]=="170" and r["bank"]=="drilling":
                top,bottom=float(r["conditional_top_z_m"]),float(r["conditional_bottom_z_m"])
                if top<=-288.68+1e-8 and bottom>=-659.61-1e-8:
                    rows.append({"layer":len(rows)+6,"interval_id":r["interval_id"],"lithology":r["raw_lithology"],"top_z_m":top,"bottom_z_m":bottom,"thickness_m":top-bottom,"source_dxf":r["source_dxf"],"source_sha256":r["source_sha256"],"handle":r["interval_id"].split(":")[-1]})
    assert len(rows)==15 and len({r["lithology"] for r in rows})==8
    return rows

def assign_layer(z,layers,tol=1e-9):
    """上闭下开；研究域最底界纳入最后层。"""
    for j,r in enumerate(layers):
        if z<=r["top_z_m"]+tol and (z>r["bottom_z_m"]+tol or j==len(layers)-1 and z>=r["bottom_z_m"]-tol):return j
    return -1

def layer_fractions(z_edges,layers):
    """体素与层段真实相交厚度/体素真实厚度。"""
    ze=np.asarray(z_edges,float);out=np.zeros((len(layers),len(ze)-1))
    for l,r in enumerate(layers):
        for k,(a,b) in enumerate(zip(ze[:-1],ze[1:])):
            out[l,k]=max(0.,min(b,r["top_z_m"])-max(a,r["bottom_z_m"]))/(b-a)
    return out

def axis_kernel(n,sigma):
    if sigma==0:return np.eye(n)
    return gaussian_filter1d(np.eye(n),sigma=sigma,axis=0,mode="constant",cval=0.,truncate=4.)

def precompute(data,layers):
    ze=data.z_edges;frac=layer_fractions(ze,layers);th=np.diff(ze);kx=axis_kernel(len(data.x_edges)-1,16);ky=axis_kernel(len(data.y_edges)-1,16);kz=axis_kernel(len(ze)-1,2)
    wx=kx.sum(0);wy=ky.sum(0);overlap=frac*th[None]
    # [variant, source_z, target_layer]，含输出体素真实厚度/5及层内相交比例。
    transfer=np.stack([(kz.T@(overlap.T/5.)),(np.eye(len(th)).T@(overlap.T/5.))])
    return {"fractions":frac,"overlap":overlap,"kx":kx,"ky":ky,"kz":kz,"wx":wx,"wy":wy,"transfer":transfer}

def event_table(data,layers,pre):
    out=[]
    for i,evs in enumerate(data.events):
        for g,iz,iy,ix,n,row,x,y,z,e,eid in evs:
            l=assign_layer(z,layers);assert l>=0
            near=min(abs(z-layers[l]["top_z_m"]),abs(z-layers[l]["bottom_z_m"]))
            unit=pre["transfer"][:,iz,:]*pre["wx"][ix]*pre["wy"][iy]
            out.append({"day_index":i,"date":str(data.days[i]),"level_index":g,"source_row":str(row),"event_id":eid,"x_m":x,"y_m":y,"z_m":z,"energy_j":e,"z_index":iz,"y_index":iy,"x_index":ix,"layer_index":l,"distance_to_nearest_boundary_m":near,"unit":unit})
    return out

def dense_variant(data,records,i,mean,volume,zsmooth=True):
    from scipy.ndimage import gaussian_filter,gaussian_filter1d
    v=mean.copy()
    for j in range(max(0,int(i)-9),int(i)):
        for g,z,y,x,n,src in records[j]:v[g,z,y,x]+=n
    s=gaussian_filter(v,sigma=(0,0,16,16),mode="constant",cval=0.,truncate=4.)
    if zsmooth:s=gaussian_filter1d(s,sigma=2,axis=1,mode="constant",cval=0.,truncate=4.)
    mass=s*(volume[None]/125.);vp=volume/volume.sum();out=np.empty_like(mass,dtype=np.float64)
    for g in range(4):
        den=mass[g].sum(dtype=np.float64);q=mass[g]/den if den>0 else vp;out[g]=.99*q+.01*vp;out[g]/=out[g].sum(dtype=np.float64)
    return out