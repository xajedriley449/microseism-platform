"""Causal engineering histories on the already rotated (u,v) XY grid."""
from pathlib import Path
import numpy as np
import pandas as pd
from .mining_source import clean_reports, face_distance, AUX_NAMES, ORIGIN, ANGLE_DEG, WIDTH_M
from ._legacy.common import dump, table, require, sha, read_json
from ._legacy._vendor import geometry
from ._legacy._vendor.data import HISTORY


def load_reports(path):
    path = Path(path).resolve()
    provenance = path.parent/'source.json'
    source = read_json(provenance)
    require(sha(path) == source['reports_sha256'], 'Report CSV differs from source.json. Restore the original extract.')
    raw = pd.read_csv(path, keep_default_na=False, dtype={'date_raw': str})
    required = {'source_row','date_raw','advance_m','cumulative_m','remaining_m','production_opinion'}
    require(required <= set(raw), 'Missing report columns: '+str(required-set(raw)))
    require(len(raw) == source['records'], 'Report row count differs from provenance')
    clean, audit = clean_reports(raw)
    require(not clean.empty and not clean.date.duplicated().any(), 'Empty/duplicate cleaned reports')
    return clean, audit, {str(path): sha(path), str(provenance): sha(provenance)}, source


def build_aux(clean, arr):
    """Do NOT call to_local here: arr.x/y_edges are already face-aligned metres."""
    np.testing.assert_array_equal(ORIGIN, geometry.ORIGIN)
    require(ANGLE_DEG == geometry.ANGLE_DEG, 'Mining and prediction coordinate frames differ')
    dates = arr['dates']; area = arr['cell_area_m2']; active = area > 0
    u,v = np.meshgrid((arr['x_edges'][:-1]+arr['x_edges'][1:])/2,
                      (arr['y_edges'][:-1]+arr['y_edges'][1:])/2)
    require(u.shape == area.shape, 'Engineering grid shape mismatch')
    out = np.zeros((len(dates),7,*area.shape), np.float32)
    records = []; by_date = clean.set_index('date')
    for i,date in enumerate(dates):
        report_date = (pd.Timestamp(str(date))-pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        row = dict(frame_date=str(date), report_date=report_date, source_row=None,
                   advance_valid=0, opinion_valid=0, position_valid=0)
        if report_date in by_date.index:
            r = by_date.loc[report_date]
            out[i,0] = r.advance_m; out[i,1] = r.stop_opinion
            out[i,2] = r.advance_valid; out[i,3] = r.opinion_valid
            if r.position_valid:
                distance, ahead = face_distance(u,v,float(r.cumulative_m))
                out[i,4] = distance/1000.; out[i,5] = ahead/1000.; out[i,6] = 1
            row.update(source_row=int(r.source_row), advance_valid=int(r.advance_valid),
                       opinion_valid=int(r.opinion_valid), position_valid=int(r.position_valid))
        out[i,:,~active] = 0
        records.append(row)
    require(np.isfinite(out).all(), 'Nonfinite engineering histories')
    require((out[:,:,~active] == 0).all(), 'Engineering features outside physical domain')
    return out, pd.DataFrame(records)


def attach(stage, aux, train_ids):
    ids = np.asarray(train_ids,int)
    hist = np.unique(np.concatenate([np.arange(i-HISTORY,i) for i in ids]))
    require(hist.min() >= 0, 'Insufficient engineering history')
    scale = max(float(aux[hist,0].max()),1.)
    normalized = aux.copy(); normalized[:,0] /= scale
    # Metres -> km is a fixed physical conversion; no test-fitted distance normalization.
    result = dict(stage)
    result['views'] = dict(stage['views'], aux=normalized)
    result['audit'] = dict(stage['audit'], engineering=dict(channels=AUX_NAMES,
        advance_scale=scale, advance_scale_fit_indices=hist.tolist(),
        report_lag_days=1, latest_report_for_target='D-2', frame='rotated local u,v',
        distance_unit='km', width_m=WIDTH_M, position='approximate straight face from cumulative chainage',
        missing='zero values plus explicit masks; no interpolation or carry-forward'))
    return result


def audit_features(out, ctx, tasks, aux, lineage, clean, report_audit, source):
    out = Path(out); out.mkdir(parents=True,exist_ok=True)
    dump(out/'report_audit.json',report_audit); dump(out/'report_source.json',source)
    table(out,'reports_clean',clean); table(out,'frame_report_lineage',lineage)
    rows=[]; coverage=[]
    for period in ('A','B'):
        task=next(t for t in tasks if t['period']==period)
        for label,ids in [('train',task['train']),('evaluation',task['ev'])]:
            for i in ids:
                last=lineage.iloc[i-1]
                target=str(ctx['arr']['dates'][i]); latest=str(last.report_date)
                require(pd.Timestamp(latest)<=pd.Timestamp(target)-pd.Timedelta(days=2),'Future report leakage')
                masks=aux[i-HISTORY:i,[2,3,6]][:,:,ctx['arr']['active_mask']].max(2)
                rows.append(dict(period=period,partition=label,target_date=target,
                    history_start=str(ctx['arr']['dates'][i-HISTORY]),history_end=str(ctx['arr']['dates'][i-1]),
                    latest_allowed_report=latest,advance_valid_frames=int(masks[:,0].sum()),
                    opinion_valid_frames=int(masks[:,1].sum()),position_valid_frames=int(masks[:,2].sum())))
            hist=np.unique(np.concatenate([np.arange(i-HISTORY,i) for i in ids]))
            coverage.append(dict(period=period,partition=label,days=len(ids),
                valid_position_frame_fraction=float(aux[hist,6][:,ctx['arr']['active_mask']].max(1).mean()),
                events=int(task['stage']['labels']['xy'][ids].sum())))
    table(out,'sample_report_lineage',rows); table(out,'coverage',coverage)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    good=clean[clean.position_valid.eq(1)]
    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot(pd.to_datetime(good.date),good.cumulative_m,linewidth=1)
    ax.set(xlabel='Report date',ylabel='Approximate face chainage (m)',title='Engineering source audit')
    fig.autofmt_xdate();fig.tight_layout();fig.savefig(out/'face_chainage.png',dpi=170);plt.close(fig)
