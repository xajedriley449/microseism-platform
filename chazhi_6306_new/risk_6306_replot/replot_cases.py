"""Redraw cached 6306 predictions in physical coordinates; no training or inference."""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import re
import sys
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Polygon, Patch
from matplotlib.lines import Line2D

VERSION = '1.0'
LABELS = {'coupled_base': 'Coupled baseline', 'coupled_total': '+ total-energy loss',
          'coupled_grade': '+ max-grade loss'}
OUTSIDE = '#dce1e6'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def resolve_input(project, original, override=None):
    if override is not None:
        return Path(override).resolve() / Path(original.replace('\\', '/')).name
    exact = Path(original)
    if exact.is_file():
        return exact.resolve()
    parts = original.replace('\\', '/').split('/')
    require('output_6306_rotated_v1' in parts,
            'Cannot relocate frozen source. Use --source-run PATH: '+original)
    return project.joinpath(*parts[parts.index('output_6306_rotated_v1'):]).resolve()


def frozen_input(project, protocol, basename, hashes, override=None):
    matches = [(k,v) for k,v in protocol['inputs'].items()
               if k.replace('\\','/').split('/')[-1] == basename]
    require(len(matches)==1, 'Expected exactly one frozen source: '+basename)
    original, expected = matches[0]
    path = resolve_input(project, original, override)
    require(path.is_file(), 'Missing frozen input: '+str(path))
    actual = sha(path)
    require(actual==expected, 'Frozen source hash mismatch: '+str(path))
    hashes[str(path)] = actual
    return path


def checked_file(run, relative, manifest, hashes):
    path = run / relative
    require(path.is_file(), 'Missing result file: '+str(path))
    require(relative in manifest, 'Missing original archive hash: '+relative)
    actual = sha(path)
    require(actual==manifest[relative], 'Original result file changed: '+relative)
    hashes[str(path)] = actual
    return path


def load_geometry(project, protocol, hashes, source_run=None):
    source = frozen_input(project, protocol, 'prepared_dataset.npz', hashes, source_run)
    audit_path = frozen_input(project, protocol, 'coordinate_audit.json', hashes, source_run)
    with np.load(source, allow_pickle=False) as f:
        g = {k:f[k].copy() for k in ('x_edges','y_edges','cell_area_m2','domain_polygon','dates')}
    g['dates'] = g['dates'].astype(str)
    g['audit'] = read_json(audit_path)
    xe,ye,area,poly = (g[k] for k in ('x_edges','y_edges','cell_area_m2','domain_polygon'))
    require(np.all(np.diff(xe)>0) and np.all(np.diff(ye)>0), 'Non-increasing grid edges')
    require(area.shape==(len(ye)-1,len(xe)-1), 'Area/grid dimensions disagree')
    require(np.isfinite(area).all() and (area>=0).all() and area.sum()>0, 'Invalid cell areas')
    require(poly.ndim==2 and poly.shape[1]==2 and np.isfinite(poly).all(), 'Invalid domain polygon')
    ga = g['audit']['grid_audit']
    np.testing.assert_allclose(area.sum(),ga['effective_domain_area_m2'],rtol=1e-10,atol=1e-5)
    require(int((area>0).sum())==ga['active_cells'], 'Active-mask audit disagrees')
    np.testing.assert_allclose([poly[:,0].min(),poly[:,0].max(),poly[:,1].min(),poly[:,1].max()],
                               [xe[0],xe[-1],ye[0],ye[-1]],rtol=0,atol=1e-6)
    return g


def validate_events(events, geometry, ze):
    require(not events.event_id.duplicated().any(), 'Duplicate observed events')
    require(np.isfinite(events[['x','y','z','energy_J']]).all().all(), 'Non-finite observed data')
    require((events.energy_J>0).all(), 'Non-positive event energy')
    ids = events.day_index.to_numpy(int)
    require(((ids>=0)&(ids<len(geometry['dates']))).all(), 'Event day index outside calendar')
    np.testing.assert_array_equal(events.date.astype(str),geometry['dates'][ids])
    band = np.searchsorted([1e3,1e4,1e5],events.energy_J.to_numpy(float),side='right')-1
    np.testing.assert_array_equal(band,events.band.to_numpy(int))
    for axis, edges in [('x',geometry['x_edges']),('y',geometry['y_edges']),('z',ze)]:
        values = events[axis].to_numpy(float)
        require(((values>=edges[0]-1e-6)&(values<=edges[-1]+1e-6)).all(), 'Event outside '+axis+' bounds')
        idx = np.clip(np.searchsorted(edges,values,side='right')-1,0,len(edges)-2)
        np.testing.assert_array_equal(idx,events[axis+'_index'].to_numpy(int))
    require((geometry['cell_area_m2'][events.y_index.to_numpy(int),events.x_index.to_numpy(int)]>0).all(),
            'Event in inactive XY cell')


def observed_field(events, shape, field):
    values = np.zeros(shape,dtype=np.float64)
    indices = tuple(events[a+'_index'].to_numpy(int) for a in ('z','y','x'))
    np.add.at(values,indices,events.energy_J.to_numpy(float) if field=='energy' else 1.)
    expected = float(events.energy_J.sum()) if field=='energy' else float(len(events))
    np.testing.assert_allclose(values.sum(),expected,rtol=1e-12,atol=1e-7)
    return values


def project_field(values):
    # Input [Z,Y,X]; output rows/columns [Y,X], [Z,X], [Z,Y].
    return [values.sum(axis=0),values.sum(axis=1),values.sum(axis=2)]


def load_prediction(path, ids, dates, shape, protocol, hashes, fields):
    require(path.is_file(), 'Missing cached prediction: '+str(path)+'; use the original full run folder, not the results ZIP.')
    meta_path = path.with_suffix('.json')
    require(meta_path.is_file(), 'Missing prediction metadata: '+str(meta_path))
    meta = read_json(meta_path)
    actual = sha(path)
    require(actual==meta['sha256'], 'Prediction hash mismatch: '+str(path))
    hashes[str(path)] = actual
    hashes[str(meta_path)] = sha(meta_path)
    protocol_id = hashlib.sha256(json.dumps(protocol,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    require(meta['identity']['protocol_id']==protocol_id, 'Prediction belongs to another protocol')
    np.testing.assert_array_equal(meta['identity']['ids'],ids)
    with np.load(path,allow_pickle=False) as f:
        np.testing.assert_array_equal(f['ids'],ids)
        np.testing.assert_array_equal(f['dates'].astype(str),dates)
        result = {}
        for field in fields:
            require(field in f, 'Prediction does not contain '+field)
            a = f[field]
            require(a.shape==(len(ids),3,*shape), 'Prediction field shape mismatch: '+field)
            require(np.isfinite(a).all() and (a>=0).all(), 'Invalid prediction values')
            result[field] = a
    return result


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
    title_band = {1:'1e3 <= E < 1e4 J',2:'1e4 <= E < 1e5 J',3:'E >= 1e5 J'}[band]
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


def execute(args):
    project=args.project.resolve()
    run=(args.run or project/'output_6306_total_energy_v1/full').resolve()
    require(run.is_dir(), 'Run folder missing: '+str(run))
    manifest_path=run/'ARCHIVE_MANIFEST.json'
    require(manifest_path.is_file(), 'Use a completed experiment folder with ARCHIVE_MANIFEST.json')
    manifest=read_json(manifest_path)
    hashes={str(manifest_path):sha(manifest_path)}
    protocol=read_json(checked_file(run,'protocol.json',manifest,hashes))
    require(protocol.get('experiment') in ('daily_xyz_coupled_total_energy','daily_xyz_coupled_derived_grade'),
            'This redraw package supports total-energy and derived-grade experiments only.')
    require(args.seed in protocol['seeds'], 'Requested seed was not run')
    geometry=load_geometry(project,protocol,hashes,args.source_run)
    samples=pd.read_csv(checked_file(run,'audit/sample_manifest.csv',manifest,hashes))
    periods=[p for p in ['A','B'] if p in set(samples.period)]
    require(bool(periods), 'No A/B evaluation periods')
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out=(args.output or project/'output_6306_replot_v1'/f'{run.parent.name}_{run.name}_seed{args.seed}_{stamp}').resolve()
    require(out!=run and run not in out.parents and out not in run.parents,
            'Use a new output folder outside the original experiment folder.')
    require(not out.exists(), 'Output already exists; choose a new folder to preserve the previous redraw.')
    requested=set(args.dates or [])
    seen=set()
    jobs=[]
    for period in periods:
        sub=samples[(samples.period==period)&(samples.partition=='evaluation')].sort_values('index')
        ids=sub['index'].to_numpy(int);dates=sub.date.astype(str).to_numpy()
        require(len(ids)>0 and len(np.unique(ids))==len(ids), 'Empty/duplicate evaluation dates')
        np.testing.assert_array_equal(dates,geometry['dates'][ids])
        prep=read_json(checked_file(run,f'audit/{period}_preprocessing.json',manifest,hashes))
        ze=np.asarray(prep['z_edges'],float)
        require(np.isfinite(ze).all() and (np.diff(ze)>0).all(),'Invalid Z edges')
        events=pd.read_csv(checked_file(run,f'audit/{period}_event_targets.csv',manifest,hashes),float_precision='round_trip')
        validate_events(events,geometry,ze)
        selected=events[(events.band==args.band-1)&events.day_index.isin(ids)]
        targets=sorted(set(selected.date.astype(str))) if not requested else [d for d in dates if d in requested]
        seen.update(targets)
        arms=args.arms or [a for a in LABELS if (run/'predictions'/f'{period}_{a}_seed{args.seed}.npz').exists()]
        require(arms and all(a in LABELS for a in arms), 'No supported prediction arms')
        require('coupled_base' in arms, 'Include coupled_base to retain the original comparator')
        shape=(len(ze)-1,*geometry['cell_area_m2'].shape)
        selected_maps={d:[] for d in targets}
        for arm in arms:
            path=run/'predictions'/f'{period}_{arm}_seed{args.seed}.npz'
            pred=load_prediction(path,ids,dates,shape,protocol,hashes,args.fields)
            for field in args.fields:
                require(np.all(pred[field][...,geometry['cell_area_m2']==0]==0), 'Predicted mass outside the valid XY mask')
            for d in targets:
                pos=int(np.flatnonzero(dates==d)[0])
                selected_maps[d].append((LABELS[arm],{f:pred[f][pos,args.band-1].astype(float) for f in args.fields}))
            del pred
        for d in targets:
            ev=selected[selected.date.eq(d)]
            maps=selected_maps[d]
            maps.append(('Observed', {f:observed_field(ev,shape,f) for f in args.fields}))
            jobs.append((period,d,ze,ev,maps))
    require(not requested-seen, 'Requested dates outside evaluation calendar: '+', '.join(sorted(requested-seen)))
    require(bool(jobs), 'No selected-band event days. Use --dates YYYY-MM-DD to draw an explicit evaluation date.')
    if args.check_only:
        print(f'CHECK OK: {len(jobs)} case dates; matching geometry, dates and cached predictions. No output written.')
        return
    out.mkdir(parents=True)
    folder=out/'figures';folder.mkdir()
    records=[];scales=[]
    try:
        for period,d,ze,ev,maps in jobs:
            print('Redrawing',period,d,flush=True)
            for field in args.fields:
                values=[(name,arrays[field]) for name,arrays in maps]
                files,norms=save_case(folder,geometry,ze,ev,values,field,args.band,period,d,args.seed,args.dpi,args.formats)
                scales.append(dict(period=period,date=d,field=field,scales=norms,files=files))
                for name,a in values:
                    totals=[float(p.sum()) for p in project_field(a)]
                    np.testing.assert_allclose(totals,a.sum(),rtol=1e-12,atol=1e-7)
                    records.append(dict(period=period,date=d,band=args.band,field=field,model=name,
                                        total=float(a.sum()),xy_sum=totals[0],xz_sum=totals[1],yz_sum=totals[2],observed_events=len(ev)))
        for path,digest in hashes.items():
            require(sha(path)==digest,'An input changed during redraw: '+path)
        pd.DataFrame(records).to_csv(out/'projection_totals_check.csv',index=False,encoding='utf-8-sig')
        dump(out/'plot_scales.json',scales)
        dump(out/'replot_audit.json',dict(version=VERSION,run=str(run),seed=args.seed,band=args.band,fields=args.fields,
             source_hashes=hashes,geometry_audit=geometry['audit'],cases=len(jobs),training_performed=False,inference_performed=False,
             case_selection='all selected-band event days' if not requested else 'explicit user dates',
             rendering='physical meters; equal aspect; exact XY polygon clipping; raw projected cell totals; shared scale per row',
             overlays='observed selected-band events for retrospective evaluation; no working-face outline inferred',
             metrics='No metrics recalculated or altered. High-event case plots are not full-calendar performance evidence.'))
        (out/'README.txt').write_text('Read replot_audit.json for input identity. Original predictions and training files were read only.\n'
             'PNG/SVG use physical meter axes and equal aspect. Gray is outside-domain; white is a valid zero.\n'
             'The cyan outline is the research domain, NOT the working-face outline. Cyan circles are observed events.\n'
             'Boundary cells are clipped geometrically; colors remain J or expected event count per projected cell.\n'
             'These figures are not density maps. A/B cases and different days may have different color limits; each row shares one scale.\n'
             'No interpolation, smoothing, filling, rotation or retraining is performed. See projection_totals_check.csv.\n',encoding='utf-8')
        with zipfile.ZipFile(out/'replot_results.zip','w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.rglob('*')):
                if p.is_file() and p.suffix!='.zip':
                    z.write(p,p.relative_to(out))
    except BaseException as exc:
        dump(out/'FAILED.json',{'error':repr(exc),'original_run_untouched':True})
        raise
    print('COMPLETE:',out)
    print('RESULT PACKAGE:',out/'replot_results.zip')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--run',type=Path,help='Completed original run folder, containing predictions/')
    parser.add_argument('--source-run',type=Path,help='Only needed if the frozen rotated source was relocated')
    parser.add_argument('--output',type=Path,help='New output folder; default is output_6306_replot_v1/timestamped_run')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--band',type=int,choices=(1,2,3),default=3)
    parser.add_argument('--fields',nargs='+',choices=('count','energy'),default=['count','energy'])
    parser.add_argument('--arms',nargs='+',choices=tuple(LABELS))
    parser.add_argument('--dates',nargs='+',help='Optional ISO dates; default: all selected-band event days')
    parser.add_argument('--formats',nargs='+',choices=('png','svg'),default=['png','svg'])
    parser.add_argument('--dpi',type=int,default=220)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args(argv)
    require(72<=args.dpi<=600, 'DPI must be between 72 and 600')
    for d in args.dates or []:
        require(re.fullmatch(r'\d{4}-\d{2}-\d{2}',d) is not None,'Dates must use YYYY-MM-DD')
        datetime.strptime(d,'%Y-%m-%d')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    execute(args)


if __name__=='__main__':
    try:
        main()
    except (ValueError,FileNotFoundError,KeyError,AssertionError) as exc:
        print('REDRAW STOPPED:',str(exc),file=sys.stderr)
        sys.exit(1)
