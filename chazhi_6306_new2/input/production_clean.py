"""生产活动清洗与逐帧因果连接；不构造未经核实的工作面位置。"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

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
