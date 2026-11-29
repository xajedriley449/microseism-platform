"""CAD工程参照区与固定观测域；所有分类仅描述XY投影，不推断震源成因。"""
import numpy as np
from matplotlib.path import Path as MplPath

def transform_cad(xyz, reg):
    a=np.asarray(xyz,dtype=float)[:,:2]
    w=a@np.asarray(reg['cad_to_world_column_vector_matrix']).T+reg['cad_to_world_translation_m']
    t=reg['world_to_face_local'];theta=np.deg2rad(t['clockwise_degrees'])
    R=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
    return (w-np.asarray(t['origin_world_xy_m']))@R.T

def to_world(uv,reg):
    t=reg['world_to_face_local'];theta=np.deg2rad(t['clockwise_degrees'])
    R=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
    return np.asarray(uv)@R+np.asarray(t['origin_world_xy_m'])

def closed(poly):
    a=np.asarray(poly,dtype=float)
    return a if np.allclose(a[0],a[-1],atol=1e-10,rtol=0) else np.vstack([a,a[0]])

def area(poly):
    a=closed(poly)
    return abs(np.sum(a[:-1,0]*a[1:,1]-a[1:,0]*a[:-1,1]))/2

def boundary_distance(points,poly):
    p=np.asarray(points,float);a=closed(poly);best=np.full(len(p),np.inf)
    for x,y in zip(a[:-1],a[1:]):
        vec=y-x;den=vec@vec
        if den==0:continue
        t=np.clip((p-x)@vec/den,0,1)
        best=np.minimum(best,np.linalg.norm(p-(x+t[:,None]*vec),axis=1))
    return best

def contains(points,poly):
    p=np.asarray(points,float)
    return MplPath(closed(poly)).contains_points(p)|(boundary_distance(p,poly)<1e-7)

def proper_crossing_count(poly):
    a=closed(poly);n=len(a)-1;count=0
    def cross(p,q,r):
        u=q-p;v=r-p
        return float(u[0]*v[1]-u[1]*v[0])
    for i in range(n):
        for j in range(i+2,n):
            if i==0 and j==n-1:continue
            p,q=a[i:i+2];r,s=a[j:j+2]
            if cross(p,q,r)*cross(p,q,s)<-1e-12 and cross(r,s,p)*cross(r,s,q)<-1e-12:count+=1
    return count

def hull(points):
    pts=sorted(set(map(tuple,np.asarray(points))))
    def turn(o,a,b):return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    lo=[];hi=[]
    for p in pts:
        while len(lo)>=2 and turn(lo[-2],lo[-1],p)<=0:lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi)>=2 and turn(hi[-2],hi[-1],p)<=0:hi.pop()
        hi.append(p)
    return closed(lo[:-1]+hi[:-1])

def build_references(records,reg):
    d={r['top_handle']:transform_cad(r['cad_wcs_xyz'],reg) for r in records}
    # 2020年度色带外沿的切眼一侧，接南、北顺槽内缘。
    west=d['1EF2B'][1:8]
    south=np.vstack([d[h] for h in ['2E560','2E528','2E527','2E525','2EEBE']])
    south=south[np.argsort(south[:,0])]
    north=np.vstack([d[h] for h in ['2E6A0','2E69F','2E69E']])
    # 东端仅将两条主要直线顺槽端点连接；该连接不是已核实停采线。
    p06=closed(np.vstack([west,south,north[::-1]]))
    r17=d['1820F'];r18=d['18499'];stop=d['18EF9']
    p05=closed(np.vstack([r17[12:23],r18[6:12],stop[::-1],r18[:6],r17[12]]))
    p04=hull(d['1725C'])
    return {'6306_reference':p06,'6305_mined_reference':p05,'6304_mined_envelope':p04},d

REGION_NAMES={
 '6306_reference':'6306巷道围限参照区',
 '6305_mined_reference':'6305已采范围参照区',
 '6304_mined_envelope':'6304已采外包络参照区',
 'south_periphery':'南侧外围（含6307巷道附近）',
 'west_periphery':'西侧外围',
 'east_periphery':'东侧外围',
 'other_periphery':'其他外围'}

def classify(points,refs):
    p=np.asarray(points,float);labels=np.full(len(p),'other_periphery',dtype=object)
    core=refs['6306_reference'];lo=core.min(0);hi=core.max(0)
    labels[p[:,0]<lo[0]]='west_periphery';labels[p[:,0]>hi[0]]='east_periphery'
    # 南侧仅是宽泛方位区，不能称为6307闭合工作面范围。
    lower=3.0647+(2.257-3.0647)/(1465.34-10.762)*(p[:,0]-10.762)
    labels[p[:,1]<lower]='south_periphery'
    for name in ['6304_mined_envelope','6305_mined_reference','6306_reference']:
        labels[contains(p,refs[name])]=name
    return labels

def in_box(xyz,domain):
    a=np.asarray(xyz,float)
    return ((a>=domain['min_xyz_m'])&(a<=domain['max_xyz_m'])).all(1)

def propose_history_domain(events,cutoff):
    h=events[events.timestamp<cutoff]
    a=h[['local_x_m','local_y_m','z_m']].to_numpy()
    buffer=np.array([150,150,50]);snap=np.array([100,100,50])
    return {'min_xyz_m':(np.floor((a.min(0)-buffer)/snap)*snap).tolist(),
            'max_xyz_m':(np.ceil((a.max(0)+buffer)/snap)*snap).tolist(),
            'history_events_used':len(h)}
