import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Polygon, Patch
from matplotlib.lines import Line2D
OUTSIDE = '#dce1e6'

def project_field(values):
    # Input [Z,Y,X]; output rows/columns [Y,X], [Z,X], [Z,Y].
    return [values.sum(axis=0),values.sum(axis=1),values.sum(axis=2)]

def shared_norm(arrays):
    positive = np.concatenate([a[a>0] for a in arrays])
    if not len(positive):
        return Normalize(0,1),None,None
    lo,hi = float(positive.min()),float(positive.max())
    if lo==hi:
        lo,hi = lo/10,hi*10
    return LogNorm(lo,hi),lo,hi

def save_case(folder, geometry, ze, events, maps, field, band, period, date, seed, dpi, formats):
    xe,ye = geometry['x_edges'],geometry['y_edges']
    poly = geometry['domain_polygon']
    descriptors = [('XY',xe,ye,'X / advance (m)','Y / transverse (m)',poly,('x','y')),
                   ('XZ',xe,ze,'X / advance (m)','Z / catalogue coordinate (m)',None,('x','z')),
                   ('YZ',ye,ze,'Y / transverse (m)','Z / catalogue coordinate (m)',None,('y','z'))]
    # Equal physical units along both axes; each row gets its physical height ratio.
    ratios = [np.ptp(ye)/np.ptp(xe),np.ptp(ze)/np.ptp(xe),np.ptp(ze)/np.ptp(ye)]
    ncols = len(maps)
    fig = plt.figure(figsize=(4.1*ncols+1.0,4.0*sum(ratios)+2.4))
    gs = fig.add_gridspec(3,ncols+1,width_ratios=[1]*ncols+[.045],height_ratios=ratios,
                         left=.065,right=.94,bottom=.13,top=.88,wspace=.24,hspace=.43)
    projections = [(name,project_field(a)) for name,a in maps]
    scales = []
    cmap = plt.get_cmap('magma').copy()
    cmap.set_bad((0,0,0,0))
    for row,(view,xx,yy,xlabel,ylabel,outline,coords) in enumerate(descriptors):
        arrays = [v[row] for _,v in projections]
        norm,lo,hi = shared_norm(arrays)
        scales.append({'view':view,'vmin':lo,'vmax':hi,'norm':'log_positive' if lo else 'all_zero'})
        for col,((name,_),a) in enumerate(zip(maps,arrays)):
            ax = fig.add_subplot(gs[row,col])
            ax.set_facecolor(OUTSIDE)
            if outline is None:
                outline_here = np.array([[xx[0],yy[0]],[xx[-1],yy[0]],[xx[-1],yy[-1]],[xx[0],yy[-1]]])
            else:
                outline_here = outline
            # White = valid zero; gray = excluded physical area. Partial cells are geometrically clipped.
            patch = Polygon(outline_here,facecolor='white',edgecolor='none',zorder=1)
            ax.add_patch(patch)
            mesh = ax.pcolormesh(xx,yy,np.ma.masked_where(a<=0,a),shading='flat',cmap=cmap,norm=norm,zorder=2,rasterized=True)
            mesh.set_clip_path(patch)
            ax.add_patch(Polygon(outline_here,fill=False,edgecolor='#138b9a',linewidth=1.15,zorder=4))
            ax.scatter(events[coords[0]],events[coords[1]],s=48,facecolors='none',edgecolors='#18dbed',linewidths=1.3,zorder=5)
            ax.set(xlim=(xx[0],xx[-1]),ylim=(yy[0],yy[-1]),xlabel=xlabel)
            ax.set_aspect('equal',adjustable='box')
            ax.tick_params(labelsize=8)
            ax.ticklabel_format(style='plain',useOffset=False)
            if col==0:
                ax.set_ylabel(view+' | '+ylabel,fontsize=9)
            if row==0:
                total=float(maps[col][1].sum())
                ax.set_title(name+'\nTotal = '+format(total,'.4g')+(' J' if field=='energy' else ' events'),fontsize=10,pad=10)
        cax=fig.add_subplot(gs[row,-1])
        cb=fig.colorbar(mesh,cax=cax)
        cb.set_label('J / projected cell' if field=='energy' else 'Events / projected cell',fontsize=9)
        cb.ax.tick_params(labelsize=8)
    title_band = {0:'E >= 1e3 J',1:'1e3 <= E < 1e4 J',2:'1e4 <= E < 1e5 J',3:'E >= 1e5 J'}[band]
    fig.suptitle(f'{period} | {date} | {title_band} | {field.capitalize()} projections | seed {seed}',fontsize=13,y=.965)
    handles=[Patch(facecolor=OUTSIDE,label='Outside research domain'),Patch(facecolor='white',edgecolor='#888',label='Valid zero'),
             Line2D([],[],color='#138b9a',label='Research-domain boundary'),
             Line2D([],[],linestyle='none',marker='o',markerfacecolor='none',markeredgecolor='#18dbed',label='Observed event (retrospective)')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.053),ncol=2,frameon=False,fontsize=9)
    fig.text(.5,.027,'Shared color scale within each row; totals unchanged. Boundary is not a working-face outline.',ha='center',fontsize=9,color='#52616b')
    paths=[]
    stem=f'case_{period}_{date}_band{band}_{field}_seed{seed}'
    for ext in formats:
        path=folder/(stem+'.'+ext)
        fig.savefig(path,dpi=dpi,facecolor='white')
        paths.append(path.name)
    plt.close(fig)
    return paths,scales
