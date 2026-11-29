"""C/D空窗与二元持久性统计的纯函数。"""
from __future__ import annotations
import numpy as np

def period_labels(days):
 d=np.asarray(days);return np.where(d<='2021-12-31','train',np.where(d<='2022-12-31','validation','evaluation'))

def complete_windows(n,width,indices=None):
 ids=np.arange(width-1,n) if indices is None else np.asarray(indices,int)
 return np.asarray([i for i in ids if i-width+1>=0],int)

def window_sums(x,width,ends):
 a=np.asarray(x);return np.asarray([a[i-width+1:i+1].sum(0) for i in ends])

def count_bins(x):
 a=np.asarray(x);return {'zero':int((a==0).sum()),'one':int((a==1).sum()),'two':int((a==2).sum()),'three_to_five':int(((a>=3)&(a<=5)).sum()),'six_plus':int((a>=6).sum())}

def binary_scores(history,target):
 h=np.asarray(history,bool);y=np.asarray(target,bool);tn=int((~h&~y).sum());fp=int((h&~y).sum());fn=int((~h&y).sum());tp=int((h&y).sum());n=len(y)
 precision=tp/(tp+fp) if tp+fp else np.nan;recall=tp/(tp+fn) if tp+fn else np.nan
 return {'n':n,'tn':tn,'fp':fp,'fn':fn,'tp':tp,'zero_baseline_accuracy':(tn+fp)/n if n else np.nan,'zero_baseline_recall':0.,'persistence_accuracy':(tn+tp)/n if n else np.nan,'persistence_precision':precision,'persistence_recall':recall,'persistence_f1':2*precision*recall/(precision+recall) if precision+recall else np.nan}

def longest_zero_run(x,days):
 a=np.asarray(x)==0;best=(-1,-1,0);start=None
 for i,v in enumerate(np.r_[a,False]):
  if v and start is None:start=i
  elif not v and start is not None:
   if i-start>best[2]:best=(start,i-1,i-start)
   start=None
 return {'length_days':best[2],'start':str(days[best[0]]) if best[2] else 'NA','end':str(days[best[1]]) if best[2] else 'NA'}