"""只组织历史输入，不创建标签或运行神经网络。"""
from pathlib import Path
import numpy as np
import pandas as pd
from core import load


DYNAMIC_CHANNELS = ['count_E_lt_1e3','count_E_1e3_1e4','count_E_1e4_1e5','count_E_ge_1e5',
                    'energy_sum_E_lt_1e3','energy_sum_E_1e3_1e4','energy_sum_E_1e4_1e5','energy_sum_E_ge_1e5']


def dense_history(sparse, shape_zyx, forecast_day, history_days=7, log1p=True):
    if history_days<1:raise ValueError('history_days must be positive')
    end=pd.Timestamp(forecast_day).normalize()
    if end.tzinfo is not None:raise ValueError('forecast_day应为当地日期，例如2022-01-01')
    start=end-pd.Timedelta(days=history_days);dates=pd.date_range(start,end-pd.Timedelta(days=1))
    data=np.zeros((history_days,8,*shape_zyx),np.float32)
    d=sparse.copy();d['_date']=pd.to_datetime(d.day)
    d=d.loc[(d._date>=start)&(d._date<end)]
    nvox=int(np.prod(shape_zyx))
    if ((d.voxel_id<0)|(d.voxel_id>=nvox)|(d.energy_band<0)|(d.energy_band>3)).any():raise ValueError('网格或能级索引越界')
    t=(d._date-start).dt.days.to_numpy();band=d.energy_band.to_numpy(int);vid=d.voxel_id.to_numpy(int)
    a=data.reshape(history_days,8,nvox)
    np.add.at(a,(t,band,vid),d['count'].to_numpy(np.float32))
    np.add.at(a,(t,band+4,vid),d.energy_sum_j.to_numpy(np.float32))
    if log1p:np.log1p(data,out=data)
    return data,[d.strftime('%Y-%m-%d') for d in dates]


def load_inputs_for_day(output_dir,forecast_day,history_days=7,log1p=True):
    out=Path(output_dir);summary=load(out/'summary.json');spec=summary['default_grid']
    sparse=pd.read_csv(out/'daily_band_fields.csv');history,days=dense_history(sparse,spec['shape_zyx'],forecast_day,history_days,log1p)
    with np.load(out/'static_geology_conditional.npz',allow_pickle=False) as z:
        if str(z['grid_id'])!=spec['grid_id']:raise ValueError('静态和动态网格ID不同')
        static=z['static_features'].copy();static_channels=z['channel_names'].tolist()
    return {'history':history,'static_conditional':static,'days':days,'dynamic_channels':DYNAMIC_CHANNELS,
            'static_channels':static_channels,'grid_id':spec['grid_id'],'log1p_history':log1p,
            'monitoring_status':'not_verified; catalog-zero days are not confirmed monitoring-valid negatives',
            'geology_status':'conditional vertical-hole same-datum zero-offset approximation, not verified 3D truth'}
