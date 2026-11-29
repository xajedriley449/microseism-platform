"""冻结概率场的固定等权算术混合。"""
import numpy as np
def equal_mix(b0,s):
 b=np.asarray(b0,float);q=np.asarray(s,float)
 if b.shape!=q.shape:raise ValueError('shape mismatch')
 m=.5*b+.5*q
 if not np.isfinite(m).all() or m.sum()<=0:raise ValueError('invalid probability')
 return m/m.sum()
def hit_pattern(b,s):return ('both' if b and s else 'B0_only' if b else 'S_only' if s else 'neither')