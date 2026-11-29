import numpy as np
from .utils import VIEWS

def six_targets(g,shape,bins=4):
    Z,Y,X=shape
    result={k:np.zeros((4,*s),np.float32) for k,s in
            zip(VIEWS,[(Y,X),(Z,X),(Z,Y),(bins,X),(bins,Y),(bins,Z)])}
    if not len(g):return result
    stamp=g.timestamp
    seconds=stamp.dt.hour*3600+stamp.dt.minute*60+stamp.dt.second+stamp.dt.microsecond/1e6
    t=np.floor(seconds.to_numpy()/(86400/bins)).astype(np.int64)
    if np.any((t<0)|(t>=bins)):raise ValueError('非法日内时间')
    c=g.band.to_numpy(int);x=g.ix_new.to_numpy(int);y=g.iy_new.to_numpy(int);z=g.iz_new.to_numpy(int)
    for k,(a,b) in zip(VIEWS,[(y,x),(z,x),(z,y),(t,x),(t,y),(t,z)]):np.add.at(result[k],(c,a,b),1)
    return result

