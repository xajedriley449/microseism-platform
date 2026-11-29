"""生产活动清洗与逐帧因果连接；不构造未经核实的工作面位置。"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from .utils import read_json, sha

FEATURES = ('advance_log', 'advance3_log', 'advance7_log', 'zero_run_capped7',
            'restart_after_zero', 'advance_valid', 'window3_valid', 'window7_valid',
            'zero_run_valid', 'restart_valid')
STOP_OPINIONS = {'停止生产','未生产','停产检修','矿井检修','放假停产','停采'}


def normalize_date(raw):
    text=str(raw).strip()
    if re.fullmatch(r'\d+\.0',text):text=text[:-2]
    note=''
    if re.fullmatch(r'20009\d{2}',text):
        text=text[:2]+text[3:];note='extra_zero_2020_09'
    elif re.fullmatch(r'210301\d',text):
        text=text[:4]+text[5:];note='extra_zero_2021_03_day'
    if not re.fullmatch(r'\d{6}',text):return None,'invalid_date'
    try:day=pd.to_datetime(text,format='%y%m%d').strftime('%Y-%m-%d')
    except ValueError:return None,'invalid_date'
    if not '2020-01-01'<=day<='2024-12-31':return None,'date_out_of_scope'
    return day,note


def clean_reports(raw):
    required=['source_row','date_raw','workface','advance_m','cumulative_m','remaining_m','production_opinion']
    if not set(required)<=set(raw):raise ValueError('日报缺少列：'+str(set(required)-set(raw)))
    frame=raw[required].copy()
    if frame.source_row.duplicated().any() or frame.source_row.isna().any():raise ValueError('日报源行号缺失或重复')
    if not frame.workface.eq('63上06工作面').all():raise ValueError('日报含非63上06工作面记录；不能混合训练')
    parsed=frame.date_raw.map(normalize_date)
    frame['source_day']=[d for d,_ in parsed];frame['date_note']=[n for _,n in parsed]
    for c in ['advance_m','cumulative_m','remaining_m']:frame[c]=pd.to_numeric(frame[c],errors='coerce')
    candidates=frame[frame.source_day.notna()]
    if candidates.empty:raise ValueError('无可解析日报')
    groups={d:g for d,g in candidates.groupby('source_day',sort=True)}
    # 采用首个原始有日期记录的总长作一致性检查；不拟合验证/测试分布。
    first=candidates.iloc[0];total=float(first.cumulative_m+first.remaining_m)
    if not np.isfinite(total) or total<=0:raise ValueError('首条日报无法提供长度一致性参照')
    items=[];previous=None
    for day,g in groups.items():
        r=g.iloc[0];unique=len(g)==1;issues=[]
        if not unique:issues.append('unresolved_duplicate_date')
        av=bool(unique and np.isfinite(r.advance_m) and r.advance_m>=0)
        cv=bool(unique and np.isfinite(r.cumulative_m) and 0<=r.cumulative_m<=total)
        if cv and np.isfinite(r.remaining_m) and abs(r.cumulative_m+r.remaining_m-total)>.1:
            cv=False;issues.append('cumulative_plus_remaining_inconsistent')
        if previous is not None and unique and previous['unique'] and (pd.Timestamp(day)-pd.Timestamp(previous['day'])).days==1:
            delta=r.cumulative_m-previous['cumulative']
            if np.isfinite(delta):
                if delta<-.02:cv=False;issues.append('cumulative_decreased')
                if av and abs(delta-r.advance_m)>.02:
                    av=False;issues.append('advance_differs_from_cumulative_increment')
        opinion=str(r.production_opinion).strip();ov=bool(unique and (opinion in STOP_OPINIONS or opinion=='正常生产'))
        items.append({'source_day':day,'source_rows':';'.join(g.source_row.astype(str)),
                      'advance_m':float(r.advance_m) if av else 0.,'advance_valid':int(av),
                      'cumulative_m':float(r.cumulative_m) if cv else 0.,'chainage_valid':int(cv),
                      'production_opinion':opinion,'opinion_valid':int(ov),'issues':';'.join(issues)})
        previous={'day':day,'unique':unique,'cumulative':r.cumulative_m}
    daily=pd.DataFrame(items)
    audit={'raw_rows':len(frame),'unique_days':len(daily),'date_format_corrections':int(frame.date_note.str.startswith('extra_zero').sum()),
           'invalid_date_rows':frame.loc[frame.source_day.isna(),'source_row'].astype(str).tolist(),
           'duplicate_days':[d for d,g in groups.items() if len(g)>1],
           'invalid_advance_days':int(daily.advance_valid.eq(0).sum()),'invalid_chainage_days':int(daily.chainage_valid.eq(0).sum()),
           'invalid_opinion_days':int(daily.opinion_valid.eq(0).sum()),'length_check_m':total,
           'missing_days':pd.date_range(daily.source_day.min(),daily.source_day.max()).difference(pd.to_datetime(daily.source_day)).strftime('%Y-%m-%d').tolist()}
    # 原始值另存，绝不把零填充值冒充原始记录。
    audit_rows=raw.copy();audit_rows['normalized_day']=frame.source_day;audit_rows['date_note']=frame.date_note
    audit_rows['duplicate_date']=frame.source_day.isin(audit['duplicate_days'])
    return daily,audit_rows,audit


def load_releases(path):
    if path is None:return {}
    table=pd.read_csv(path,dtype=str)
    if not {'source_day','available_at','source'}<=set(table):raise ValueError('报送表需source_day,available_at,source')
    result={}
    for r in table.to_dict('records'):
        day=pd.Timestamp(r['source_day']);at=pd.Timestamp(r['available_at'])
        if pd.isna(day) or day.tzinfo is not None or day!=day.normalize():raise ValueError('报送表source_day必须是日期')
        if pd.isna(at) or at.tzinfo is None:raise ValueError('真实available_at必须带时区，不能以日期补造时间')
        if not isinstance(r['source'],str) or not r['source'].strip():raise ValueError('报送时间需来源')
        key=day.strftime('%Y-%m-%d')
        if key in result:raise ValueError('报送表日期重复')
        if at<day.tz_localize('Asia/Shanghai'):raise ValueError('日报可用时间早于报告日；请核对')
        result[key]=(at,r['source'])
    return result


def join_frames(daily,calendar,lag,policy,releases=None):
    if lag not in (1,2,3):raise ValueError('生产额外滞后支持1/2/3日，分别使预测D最多用D-2/D-3/D-4')
    if policy not in ('lag_assumption','verified_only'):raise ValueError('未知生产资料可用时间策略')
    releases=releases or {};table=daily.set_index('source_day');values=np.zeros((len(calendar),2),np.float32);trace=[]
    for i,frame in enumerate(calendar):
        day=pd.Timestamp(frame);source=(day-pd.Timedelta(days=lag)).strftime('%Y-%m-%d')
        cutoff=(day+pd.Timedelta(days=1)).tz_localize('Asia/Shanghai')
        record=table.loc[source] if source in table.index else None
        actual=releases.get(source);verified=actual is not None;status='missing_record'
        if record is not None:
            if not record.advance_valid:status='invalid_advance'
            elif actual is not None:status='verified_available' if actual[0]<=cutoff else 'not_yet_available'
            else:status='assumed_available' if policy=='lag_assumption' else 'unknown_release_time'
        valid=status in ('verified_available','assumed_available')
        if valid:values[i]=[record.advance_m,1]
        trace.append({'history_frame_day':day.strftime('%Y-%m-%d'),'source_day':source,
                      'frame_cutoff':cutoff.isoformat(),'source_rows':'' if record is None else record.source_rows,
                      'advance_m':float(record.advance_m) if valid else None,'advance_used':valid,
                      'actual_available_at':actual[0].isoformat() if verified else '',
                      'release_source':actual[1] if verified else '', 'availability_status':status})
    return values,trace


def fit_activity_scale(frames,train_ids):
    used=np.unique(np.asarray(train_ids)[:,None]-np.arange(7,0,-1)[None,:])
    if used.min()<0:raise ValueError('采动训练历史不足')
    valid=frames[used,1]>0;adv=frames[used,0][valid]
    if not len(adv):raise ValueError('训练期没有可用日进尺')
    q=max(float(np.quantile(adv,.95)),1.)
    return {'daily_q95_m':q,'sum3_scale_m':3*q,'sum7_scale_m':7*q,
            'fit_frame_min_index':int(used.min()),'fit_frame_max_index':int(used.max()),
            'fit_unique_frames':int(len(used)),'fit_valid_frames':int(valid.sum()),'fit_uses_validation_or_test':False}


def sequence_features(frames,scale):
    """每个目标仅取7条滞后日报；滚动量不向这7条以外延伸。"""
    output=np.zeros((len(frames),7,len(FEATURES)),np.float32)
    denominators=np.log1p([scale['daily_q95_m'],scale['sum3_scale_m'],scale['sum7_scale_m']])
    for target in range(7,len(frames)):
        a=frames[target-7:target,0];valid=frames[target-7:target,1]>0
        for t in range(7):
            f=output[target,t]
            if valid[t]:f[0]=np.log1p(a[t])/denominators[0];f[5]=1
            for w,k in [(3,1),(7,2)]:
                ok=t>=w-1 and valid[t-w+1:t+1].all()
                if ok:f[k]=np.log1p(a[t-w+1:t+1].sum())/denominators[k];f[k+5]=1
            # 一段零进尺若碰到窗口起点或未知记录，其长度仅为下界，不冒充完整停采时长。
            if valid[t]:
                if a[t]>0:f[8]=1
                else:
                    run=0;j=t
                    while j>=0 and valid[j] and a[j]==0:run+=1;j-=1
                    known=run==7 or (j>=0 and valid[j] and a[j]>0)
                    if known:f[3]=run/7;f[8]=1
            if t>=1 and valid[t] and valid[t-1]:
                f[4]=float(a[t]>0 and a[t-1]==0);f[9]=1
    return output


def prepare_production(ctx):
    cfg=ctx.cfg;path=ctx.root/cfg['production_file'];meta_path=ctx.root/cfg['production_source_file']
    if not path.is_file() or not meta_path.is_file():raise FileNotFoundError('缺少data/raw/production的日报及source.json；请保留已迁移原件')
    metadata=read_json(meta_path);fingerprint=sha(path)
    if metadata.get('reports_sha256')!=fingerprint:raise ValueError('日报与source.json的SHA256不同；不能无记录修改原始日报')
    raw=pd.read_csv(path,dtype=str)
    if metadata.get('records')!=len(raw):raise ValueError('日报行数与来源记录不符')
    daily,rows,audit=clean_reports(raw)
    release_path=ctx.root/cfg['production_release_file'] if cfg.get('production_release_file') else None
    releases=load_releases(release_path)
    frames,trace=join_frames(daily,ctx.calendar,cfg['production_lag_days_from_frame'],cfg['production_availability_policy'],releases)
    scale=fit_activity_scale(frames,ctx.indices['train']);features=sequence_features(frames,scale)
    coverage={}
    for split,ids in ctx.indices.items():
        values=frames[ids[:,None]-np.arange(7,0,-1),1]>0
        coverage[split]={'target_days':len(ids),'last_frame_fraction':float(values[:,-1].mean()),
                         'all_seven_fraction':float(values.all(1).mean()),'all_frames_fraction':float(values.mean()),
                         'verified_last_frame_fraction':float(np.mean([trace[i-1]['availability_status']=='verified_available' for i in ids]))}
    if any(v['last_frame_fraction']<cfg['minimum_activity_last_frame_fraction'] for v in coverage.values()):
        raise ValueError('生产活动覆盖不足，不会只训练空对照。检查报送时间策略/源表；详情：'+str(coverage))
    train_frames=np.unique(ctx.indices['train'][:,None]-np.arange(7,0,-1)[None,:])
    scale.update(fit_latest_source_day=trace[int(train_frames.max())]['source_day'],fit_earliest_source_day=trace[int(train_frames.min())]['source_day'])
    audit.update(coverage=coverage,scaler=scale,features=list(FEATURES),
                 availability_policy=cfg['production_availability_policy'],
                 status='LAG_ASSUMPTION_EXPLORATORY' if cfg['production_availability_policy']=='lag_assumption' else 'RELEASE_VERIFIED_SUBSET',
                 source_workbook_sha256=metadata.get('source_sha256'),source_sheet=metadata.get('sheet'),
                 numerical_features_only=True,production_opinions_used_for_training=False,geometry_used=False,
                 history=f"7条日报；默认D-8…D-2；本次source_lag_from_frame={cfg['production_lag_days_from_frame']}。窗口统计不向前扩张。",
                 time_note='缺真实报送时间时不填写actual_available_at；lag_assumption是显式假设，最终版档案亦不等同历史版本档案。')
    groups=[{'variant':v,'enabled':True,'information':'微震+生产活动' if v.endswith('_ACT') else '微震',
             'reason':'available_under_declared_time_policy' if v.endswith('_ACT') else 'matched_control'} for v in cfg['variants']]
    lineage=[]
    for split,ids in ctx.indices.items():
        for i in ids:
            for k in range(7,0,-1):lineage.append({'split':split,'target_day':str(ctx.calendar[i].date()),**trace[i-k]})
    hashes={cfg['production_file']:fingerprint,cfg['production_source_file']:sha(meta_path)}
    if release_path is not None:hashes[cfg['production_release_file']]=sha(release_path)
    tables={'production_daily':daily,'production_row_audit':rows,'production_frame_availability':pd.DataFrame(trace),
            'production_join_audit':pd.DataFrame(lineage),
            'production_issues':daily[daily.issues.ne('') | daily.opinion_valid.eq(0)]}
    return features,{'production':audit,'groups':groups},hashes,tables
