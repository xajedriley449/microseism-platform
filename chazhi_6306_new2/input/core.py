"""真实事件的六个二维投影；无插值、无能量加权、无训练。"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

VIEWS = {'XY': ('X','Y'), 'XZ': ('X','Z'), 'YZ': ('Y','Z'),
         'TX': ('T','X'), 'TY': ('T','Y'), 'TZ': ('T','Z')}

def dump(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def readj(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def edges_for(domain,time_step=1.):
    if time_step<=0 or not np.isclose(24/time_step,round(24/time_step)):
        raise ValueError('time_step必须整除24小时')
    edges={}
    for axis,lo,hi,step in zip('XYZ',domain['min_xyz_m'],domain['max_xyz_m'],domain['cell_xyz_m']):
        if not np.isclose((hi-lo)/step,round((hi-lo)/step)) or step<=0:raise ValueError('网格范围不整除')
        edges[axis]=np.linspace(lo,hi,int(round((hi-lo)/step))+1)
    edges['T']=np.linspace(0,24,int(round(24/time_step))+1)
    return edges

def local_times(stamps):
    t=pd.to_datetime(stamps,errors='raise')
    if t.dt.tz is None:t=t.dt.tz_localize('Asia/Shanghai')
    else:t=t.dt.tz_convert('Asia/Shanghai')
    return t

def prepare_events(events,edges):
    e=events.copy()
    e['timestamp']=local_times(e.timestamp)
    for c in ['local_x_m','local_y_m','z_m']:
        if not np.isfinite(e[c].to_numpy(float)).all():raise ValueError('坐标含非有限数，请先审查原始行')
    e=e.sort_values(['timestamp','source_row']).reset_index(drop=True)
    e['day']=e.timestamp.dt.strftime('%Y-%m-%d')
    e['T']=(e.timestamp-e.timestamp.dt.normalize()).dt.total_seconds()/3600
    for k,c in zip('XYZ',['local_x_m','local_y_m','z_m']):e[k]=e[c].to_numpy(float)
    valid=np.ones(len(e),bool)
    for axis in 'TXYZ':
        v=e[axis].to_numpy();ed=edges[axis]
        ok=(v>=ed[0])&(v<=ed[-1])
        if axis=='T':ok &= v<24
        indices=np.searchsorted(ed,v,side='right')-1
        indices[v==ed[-1]]=len(ed)-2
        indices[~ok]=-1;e['i'+axis]=indices
        valid &= ok
    e['inside_label_domain']=valid
    return e

def six_counts(e,edges):
    inside=e.loc[e.inside_label_domain]
    arrays={}
    for name,(hor,ver) in VIEWS.items():
        a=np.zeros((len(edges[ver])-1,len(edges[hor])-1),np.int32)
        np.add.at(a,(inside['i'+ver].to_numpy(int),inside['i'+hor].to_numpy(int)),1)
        arrays[name]=a
    sparse=inside[['iT','iZ','iY','iX']].to_numpy(np.int32)
    if len(sparse):index,count=np.unique(sparse,axis=0,return_counts=True)
    else:index,count=np.empty((0,4),np.int32),np.empty(0,np.int32)
    assert_consistent(arrays,len(inside))
    return arrays,index,count.astype(np.int32)

def assert_consistent(arrays,n):
    marg={}
    for name,(hor,ver) in VIEWS.items():
        a=arrays[name]
        if a.sum()!=n:raise AssertionError('总计数不守恒：'+name)
        for axis,v in [(hor,a.sum(0)),(ver,a.sum(1))]:
            if axis in marg and not np.array_equal(marg[axis],v):raise AssertionError('边缘不一致：'+axis)
            marg[axis]=v

def projection_mean_density(counts,edges,view):
    """投影计数除以二维格面积；时间投影的单位为 次/(h·m)。"""
    h,v=VIEWS[view]
    return counts/(np.diff(edges[v])[:,None]*np.diff(edges[h])[None,:])

def make_sequence_index(calendar,history=7):
    out=[]
    for i in range(history,len(calendar)):
        days=calendar[i-history:i]
        out.append({'sample_id':i-history,'target_day':calendar[i],
                    'history_start':days[0],'history_end':days[-1],
                    'history_files':';'.join('labels/daily/'+d+'.npz' for d in days),
                    'target_file':'labels/daily/'+calendar[i]+'.npz',
                    'split':'unassigned','monitoring_completeness':'unknown'})
    return pd.DataFrame(out)
