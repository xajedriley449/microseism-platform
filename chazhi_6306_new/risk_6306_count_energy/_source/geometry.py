"""Face-aligned geometry with exact physical-domain clipping; no image coordinates."""
import numpy as np
from scipy.special import ndtr

ORIGIN=np.array([39489249.8160,3921105.0496])
ANGLE_DEG=10.28178


def to_local(x,y):
    a=np.deg2rad(ANGLE_DEG);dx=np.asarray(x)-ORIGIN[0];dy=np.asarray(y)-ORIGIN[1]
    return dx*np.cos(a)+dy*np.sin(a),-dx*np.sin(a)+dy*np.cos(a)


def to_cad(x,y):
    a=np.deg2rad(ANGLE_DEG)
    return ORIGIN[0]+np.asarray(x)*np.cos(a)-np.asarray(y)*np.sin(a),ORIGIN[1]+np.asarray(x)*np.sin(a)+np.asarray(y)*np.cos(a)


def polygon_area(p):
    if len(p)<3:return 0.
    p=np.asarray(p,float)
    return abs(float(np.dot(p[:,0],np.roll(p[:,1],-1))-np.dot(p[:,1],np.roll(p[:,0],-1))))/2


def clip_axis(poly,axis,bound,lower):
    if len(poly)==0:return np.empty((0,2))
    out=[];prev=np.asarray(poly[-1]);pin=prev[axis]>=bound if lower else prev[axis]<=bound
    for cur in poly:
        cin=cur[axis]>=bound if lower else cur[axis]<=bound
        if cin != pin:
            alpha=(bound-prev[axis])/(cur[axis]-prev[axis])
            cross=prev+alpha*(cur-prev);cross[axis]=bound;out.append(cross)
        if cin:out.append(np.asarray(cur))
        prev=cur;pin=cin
    return np.array(out,float).reshape(-1,2)


def clip_cell(poly,x0,x1,y0,y1):
    for axis,bound,lower in [(0,x0,True),(0,x1,False),(1,y0,True),(1,y1,False)]:
        poly=clip_axis(poly,axis,bound,lower)
    return poly


def triangle_quadrature(poly,order=5):
    """Tensor Gauss-Legendre on a triangle via Duffy mapping; positive area weights."""
    if len(poly)<3:return np.empty((0,2)),np.empty(0)
    q,w=np.polynomial.legendre.leggauss(order);q=(q+1)/2;w=w/2
    u,v=np.meshgrid(q,q);ww=np.outer(w,w)*(1-u)
    points=[];weights=[];a=poly[0]
    for j in range(1,len(poly)-1):
        b,c=poly[j],poly[j+1]
        det=abs(float((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])))
        if det<=1e-12:continue
        points.append((a+u[...,None]*(b-a)+((1-u)*v)[...,None]*(c-a)).reshape(-1,2))
        weights.append((ww*det).ravel())
    return (np.concatenate(points),np.concatenate(weights)) if points else (np.empty((0,2)),np.empty(0))


def make_grid(cad_x_edges,cad_y_edges,max_cell_m=100.,quad_order=5):
    corners=np.array([[cad_x_edges[0],cad_y_edges[0]],[cad_x_edges[-1],cad_y_edges[0]],
                      [cad_x_edges[-1],cad_y_edges[-1]],[cad_x_edges[0],cad_y_edges[-1]]])
    xx,yy=to_local(corners[:,0],corners[:,1]);poly=np.c_[xx,yy]
    nx=int(np.ceil(np.ptp(xx)/max_cell_m));ny=int(np.ceil(np.ptp(yy)/max_cell_m))
    xe=np.linspace(xx.min(),xx.max(),nx+1);ye=np.linspace(yy.min(),yy.max(),ny+1)
    area=np.zeros((ny,nx));points=[];weights=[];owners=[];polygons=[]
    full_area=np.outer(np.diff(ye),np.diff(xe));boundary=np.zeros((ny,nx),bool)
    for iy in range(ny):
        for ix in range(nx):
            clipped=clip_cell(poly,xe[ix],xe[ix+1],ye[iy],ye[iy+1]);a=polygon_area(clipped)
            if a<1e-8:a=0.
            area[iy,ix]=a;polygons.append(clipped)
            if a>0 and not np.isclose(a,full_area[iy,ix],rtol=1e-10,atol=1e-7):
                boundary[iy,ix]=True;p,w=triangle_quadrature(clipped,quad_order)
                np.testing.assert_allclose(w.sum(),a,rtol=1e-10,atol=1e-7)
                points.append(p);weights.append(w);owners.append(np.full(len(w),iy*nx+ix,int))
    original_area=float((cad_x_edges[-1]-cad_x_edges[0])*(cad_y_edges[-1]-cad_y_edges[0]))
    np.testing.assert_allclose(area.sum(),original_area,rtol=1e-10,atol=1e-5)
    return dict(x_edges=xe,y_edges=ye,domain_polygon=poly,cell_area_m2=area,
        boundary=boundary,polygons=polygons,quad_points=np.concatenate(points) if points else np.empty((0,2)),
        quad_weights=np.concatenate(weights) if weights else np.empty(0),
        quad_owners=np.concatenate(owners) if owners else np.empty(0,int),quad_order=quad_order)


def event_kernel(grid,x,y,sigma):
    xe,ye=grid['x_edges'],grid['y_edges'];area=grid['cell_area_m2']
    k=np.outer(np.diff(ndtr((ye-y)/sigma)),np.diff(ndtr((xe-x)/sigma)))
    k[area==0]=0
    if len(grid['quad_weights']):
        delta=grid['quad_points']-np.array([x,y])
        density=np.exp(-np.sum(delta*delta,axis=1)/(2*sigma*sigma))/(2*np.pi*sigma*sigma)
        mass=np.bincount(grid['quad_owners'],weights=density*grid['quad_weights'],minlength=k.size).reshape(k.shape)
        k[grid['boundary']]=mass[grid['boundary']]
    if not np.isfinite(k).all() or k.sum()<=0:raise ValueError('Invalid rotated-domain Gaussian mass')
    return k/k.sum()


def alarm_weights(score,area,fraction):
    """Exact physical area budget, fractional boundary/ties = expected random coverage."""
    if score.shape!=area.shape or not np.isfinite(score).all() or not 0<=fraction<=1:
        raise ValueError('Invalid alarm input')
    active=area.ravel()>0;ids=np.flatnonzero(active);s=score.ravel()[ids];a=area.ravel()[ids]
    order=np.argsort(-s,kind='stable');out=np.zeros(score.size);remaining=float(area.sum()*fraction)
    j=0
    while j<len(order) and remaining>1e-9:
        end=j+1
        while end<len(order) and s[order[end]]==s[order[j]]:end+=1
        group=order[j:end];total=float(a[group].sum());take=min(1.,remaining/total)
        out[ids[group]]=take;remaining=max(0.,remaining-take*total);j=end
    return out.reshape(score.shape)



