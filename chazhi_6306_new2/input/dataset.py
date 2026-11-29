"""可直接对接后续模型；不读取带文字的PNG。各视图独立保留物理网格尺寸。"""
from pathlib import Path
import numpy as np
import pandas as pd

class SixViewDataset:
    def __init__(self,output_dir,history_days=7,target='occupancy'):
        self.root=Path(output_dir)
        self.calendar=pd.read_csv(self.root/'calendar.csv').day.tolist()
        self.history=history_days
        if target not in ('occupancy','count'):raise ValueError('target只支持occupancy或count')
        self.target=target
        if history_days<1:raise ValueError('history_days必须为正')
    def __len__(self):return max(0,len(self.calendar)-self.history)
    def __getitem__(self,index):
        if index<0:index+=len(self)
        if index<0 or index>=len(self):raise IndexError(index)
        seq=self.calendar[index:index+self.history+1]
        frames=[]
        for day in seq:
            with np.load(self.root/'labels/daily'/f'{day}.npz',allow_pickle=False) as f:
                frames.append({v:f['count_'+v].copy() for v in ('XY','XZ','YZ','TX','TY','TZ')})
        x={v:np.stack([a[v] for a in frames[:-1]])[:,None].astype(np.float32) for v in frames[0]}
        y={v:((frames[-1][v]>0) if self.target=='occupancy' else frames[-1][v])[None].astype(np.float32) for v in frames[0]}
        return {'inputs':x,'targets':y,'history_days':seq[:-1],'target_day':seq[-1],
                'target_kind':self.target,'monitoring_completeness':'unknown'}
