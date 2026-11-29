"""Stratigraphy-aware reconstruction of observed events, not a forecast.

Run: python reconstruct.py
Dependencies: numpy scipy matplotlib
The included demonstration uses 10 real catalog events read from the existing
new3 diagnostic export; it does not train or access the user's working project.
"""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np
from scipy.linalg import expm
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager

ROOT = Path(__file__).resolve().parent
# Exact coordinates, source rows and dates from the existing diagnostic CSV.
EVENTS = [
 (6113,'2023-04-18',108711.1,862.8340514346265,148.3255613915901,-545.7),
 (6985,'2023-05-15',468520.0375,854.3684180311149,139.13906853296783,-542.03),
 (7640,'2023-06-05',328958.265625,871.7962692756402,210.39258283898556,-571.55),
 (7993,'2023-06-12',295373.4125,841.883029401845,197.09829532971762,-562.61),
 (9850,'2023-07-29',654721.25,820.3442614741771,166.15585721930594,-548.83),
 (11009,'2023-08-21',245498.375,928.9174320998003,125.08721807487764,-530.9),
 (11398,'2023-08-28',148923.365234375,938.7882312209608,229.7561758641301,-551.0),
 (11789,'2023-09-10',714177.625,995.9358616369761,194.2355376678391,-426.02),
 (12933,'2023-10-22',280557.581054687,928.0538044030417,199.6588490565916,-544.22),
 (13219,'2023-10-31',131704.4015625,1011.5209146956014,70.6695301224238,-492.99),
]

def gaussian_bin_mass(edges, centers, bandwidth):
    """Finite-domain normalized integrated Gaussian; stable in both tails."""
    if bandwidth <= 0: raise ValueError('bandwidth must be positive')
    lo = (np.asarray(edges[:-1])[None,:]-np.asarray(centers)[:,None])/bandwidth
    hi = (np.asarray(edges[1:])[None,:]-np.asarray(centers)[:,None])/bandwidth
    p = np.where(lo >= 0, ndtr(-lo)-ndtr(-hi), ndtr(hi)-ndtr(lo))
    if np.any(p < 0) or np.any(p.sum(1) <= 0): raise ValueError('bad Gaussian mass')
    return p / p.sum(1,keepdims=True)

def vertical_transition(edges, layer_index, hz=10., beta=1.):
    """Column-stochastic mass transition on cut cells; s=1, D=hz**2/2.

    Interfacial resistance is beta*hz/D, independent of cell refinement.
    beta=0 is the transparent-interface diffusion control; inf closes interfaces.
    beta is a smoothing parameter, not measured rock permeability.
    """
    dz=np.diff(edges); D=hz**2/2
    if np.any(dz<=0) or beta<0: raise ValueError('bad geometry/parameter')
    Q=np.zeros((len(dz),len(dz)))
    for a in range(len(dz)-1):
        b=a+1
        R=beta*hz/D if layer_index[a]!=layer_index[b] else 0.
        c=0. if np.isinf(R) else 1/(dz[a]/(2*D)+R+dz[b]/(2*D))
        Q[b,a]+=c/dz[a]; Q[a,a]-=c/dz[a]
        Q[a,b]+=c/dz[b]; Q[b,b]-=c/dz[b]
    T=expm(Q)
    assert T.min()>=-1e-13 and np.max(abs(T.sum(0)-1))<1e-10
    return T,Q

def layer_column_projection(q, layer_xy_targets, layer_index):
    """KL projection onto fixed layer-by-XY-column count marginals.

    q: [z,y,x] count mass, not density. Targets: [layer,y,x] count mass.
    Each z cut cell is entirely inside one layer.
    No future-layer counts may be supplied for a forecasting evaluation.
    """
    if np.any(q<0) or np.any(layer_xy_targets<0): raise ValueError('negative mass')
    out=np.zeros_like(q)
    for l in range(len(layer_xy_targets)):
        m=layer_index==l; target=layer_xy_targets[l]; den=q[m].sum(0)
        if np.any((target>0)&(den<=0)): raise ValueError('positive target outside support')
        scale=np.divide(target,den,out=np.zeros_like(den),where=den>0)
        out[m]=q[m]*scale
    return out

def main():
    with (ROOT/'profile_excerpt.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    rows=[r for r in rows if r['borehole_id']=='170'][5:20]
    assert len(rows)==15
    layers=[dict(layer=f'L{i+6:02d}',name=r['raw_lithology'],
        top=round(float(r['conditional_top_z_m']),2),
        bottom=round(float(r['conditional_bottom_z_m']),2)) for i,r in enumerate(rows)]
    ze=np.unique(np.round(np.r_[np.arange(-659.61,-288.68,5),-288.68,
                    [l['top'] for l in layers],[l['bottom'] for l in layers]],8))
    xe=np.arange(-50,1470+1,5.); ye=np.arange(0,535+1,5.)
    dz=np.diff(ze); zc=(ze[1:]+ze[:-1])/2
    def get_layer(z):
        hits=[i for i,l in enumerate(layers) if l['bottom']<=z<l['top'] or
              (i==0 and z==l['top'])]
        if len(hits)!=1: raise ValueError(f'layer ambiguity {z}')
        return hits[0]
    lid=np.array([get_layer(z) for z in zc]); elid=np.array([get_layer(e[5]) for e in EVENTS])
    xyz=np.array([e[3:6] for e in EVENTS]); iz=np.searchsorted(ze,xyz[:,2],side='right')-1
    iz=np.minimum(iz,len(dz)-1)
    px=gaussian_bin_mass(xe,xyz[:,0],80.); py=gaussian_bin_mass(ye,xyz[:,1],80.)
    pz=gaussian_bin_mass(ze,xyz[:,2],10.)
    q_gauss=np.einsum('iz,iy,ix->zyx',pz,py,px,optimize=True)
    target=np.zeros((15,len(ye)-1,len(xe)-1))
    for i,l in enumerate(elid): target[l]+=np.outer(py[i],px[i])
    T0,Q0=vertical_transition(ze,lid,beta=0.)
    T,Q=vertical_transition(ze,lid,beta=1.)
    q0=np.einsum('iz,iy,ix->zyx',T0[:,iz].T,py,px,optimize=True)
    q=np.einsum('iz,iy,ix->zyx',T[:,iz].T,py,px,optimize=True)
    final=layer_column_projection(q,target,lid)
    fields={'Gaussian':q_gauss,'diffusion_beta0':q0,'diffusion_beta1':q,'anchored':final}
    actual=np.bincount(elid,minlength=15)
    layer_mass={name:np.array([a[lid==l].sum() for l in range(15)]) for name,a in fields.items()}
    tests={
      'transition_column_sum_error':float(np.max(abs(T.sum(0)-1))),
      'transition_min':float(T.min()),
      'total_count_error':float(max(abs(a.sum()-len(EVENTS)) for a in fields.values())),
      'layer_count_error':float(np.max(abs(layer_mass['anchored']-actual))),
      'layer_xy_error':float(max(np.max(abs(final[lid==l].sum(0)-target[l])) for l in range(15))),
      'xy_marginal_error':float(np.max(abs(final.sum(0)-q_gauss.sum(0)))),
      'zero_layer_mass':float(final[np.isin(lid,np.where(actual==0))].sum()),
      'smallest_cut_cell_m':float(dz.min()),
      'L19_retained_thickness_m':float(dz[lid==13].sum()),
    }
    assert tests['total_count_error']<1e-10
    assert tests['layer_count_error']<1e-10
    assert tests['xy_marginal_error']<1e-12
    assert tests['zero_layer_mass']==0
    assert abs(tests['L19_retained_thickness_m']-.61)<1e-10
    assert not np.any(layer_column_projection(q,np.zeros_like(target),lid))
    assert np.max(abs(layer_column_projection(q,2*target,lid)-2*final))<1e-12
    Tclosed,_=vertical_transition(ze,lid,beta=np.inf)
    cross=lid[:,None]!=lid[None,:]
    tests['closed_boundary_cross_mass']=float(Tclosed[cross].max())
    assert tests['closed_boundary_cross_mass']==0
    # Check the KL projection against a feasible within-column mass perturbation.
    def div(a,b):
        m=a>0
        return float(np.sum(a[m]*np.log(a[m]/b[m]))-a.sum()+b.sum())
    alt=final.copy(); a,b=np.flatnonzero(lid==0)[:2]
    shift=0.1*alt[a]; alt[a]-=shift; alt[b]+=shift
    tests['KL_optimum']=div(final,q); tests['KL_feasible_perturbation']=div(alt,q)
    assert tests['KL_feasible_perturbation']>=tests['KL_optimum']-1e-10
    rowsout=[]
    for l,L in enumerate(layers):
        rowsout.append({**L,'observed':int(actual[l]),**{k:float(v[l]) for k,v in layer_mass.items()}})
    with (ROOT/'layer_counts.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rowsout[0].keys());w.writeheader();w.writerows(rowsout)
    with (ROOT/'observed_D_events.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['source_row','date','energy_j','x_m','y_m','z_m']);w.writerows(EVENTS)
    metadata={'purpose':'observed-event reconstruction, not next-day forecast',
      'event_source':'new3/results/kde_borehole170_diagnostic/D_events.csv',
      'event_source_sha256':'6b56bd53bd2360f06212ad44e37c4b831d80d2ee3a98b784bf6e76564b4d7758',
      'profile_source':'new3/data/reference/canonical_profiles.csv',
      'profile_source_sha256':'63b5a0b974a2421cec84d98727ee924888b6be2310309b3172e307cfa7601833',
      'selection':'all 10 unique D events in the existing later historical evaluation export',
      'scope':'whole-period aggregated catalog reconstruction; no forecast metrics',
      'hxy_m':80,'hz_m':10,'beta':1,'parameter_selection':'fixed mathematical demonstration; not fitted',
      'n_events':len(EVENTS),'z_cut_cells':len(dz),'tests':tests}
    (ROOT/'math_check.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    np.savez_compressed(ROOT/'projection_fields.npz',x_edges=xe,y_edges=ye,z_edges=ze,
      gaussian_XZ=q_gauss.sum(1),anchored_XZ=final.sum(1),
      gaussian_YZ=q_gauss.sum(2),anchored_YZ=final.sum(2),layer_xy=target)
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        plt.rcParams['font.family']=FontProperties(fname=str(font)).get_name()
    else:
        installed={f.name for f in fontManager.ttflist}
        for candidate in ['Microsoft YaHei','SimHei','Noto Sans CJK SC','Noto Sans CJK JP']:
            if candidate in installed:
                plt.rcParams['font.family']=candidate
                break
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':9,'pdf.fonttype':42})
    fig,ax=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    images=[q_gauss.sum(1)/dz[:,None]/5,final.sum(1)/dz[:,None]/5]
    vmax=max(a.max() for a in images)
    for k,(a,title) in enumerate(zip(images,['普通高斯核重构','层界扩散＋逐层逐列守恒重构'])):
        im=ax[k].pcolormesh(xe,ze,a,cmap='Blues',vmin=0,vmax=vmax,shading='flat')
        ax[k].scatter(xyz[:,0],xyz[:,2],s=13,facecolors='none',edgecolors='#c95131',lw=.9,label='真实D级事件')
        for l in layers: ax[k].axhline(l['bottom'],color='#888888',lw=.35,alpha=.65)
        ax[k].set(xlim=(-50,1470),ylim=(-659.61,-288.68),xlabel='X / m',ylabel='Z / m',title=title)
        ax[k].legend(loc='upper left',fontsize=8,frameon=False)
    fig.colorbar(im,ax=ax,label='XZ投影计数密度 / (次/m²)',shrink=.82)
    fig.suptitle('真实10条D级事件的历史重构示例：使用已知事件，不是次日预测',fontsize=11)
    fig.savefig(ROOT/'real_D_reconstruction.png',dpi=300,facecolor='white')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(9.6,3.9),layout='constrained')
    xx=np.arange(15); bw=.25
    ax.bar(xx-bw,actual,bw,label='原始目录计数',color='#242c35')
    ax.bar(xx,layer_mass['Gaussian'],bw,label='普通高斯重构',color='#80afd5')
    ax.bar(xx+bw,layer_mass['anchored'],bw,label='层段守恒重构',color='#1d648e')
    ax.set_xticks(xx,[l['layer'] for l in layers]);ax.set(ylabel='整个示例时段的事件次数',xlabel='170孔层段（保持原始细分）',title='逐层总数由观测约束精确保留；这是构造性质，不是预测准确率')
    ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
    fig.savefig(ROOT/'layer_conservation.png',dpi=300,facecolor='white');plt.close(fig)
    print(json.dumps({'checks':tests,'layers':rowsout},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
