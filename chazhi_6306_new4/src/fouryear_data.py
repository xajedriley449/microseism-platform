"""兼容论文主线脚本的数据接口；事件来源已切换为完整规范CSV。"""
from domain_data import *

def count_history_features(counts):
    out=np.zeros((len(counts),12),np.float32)
    for i in range(len(counts)):
        for k,w in enumerate((1,3,7)):out[i,k*4:(k+1)*4]=counts[max(0,i-w):i].sum((0,2,3),dtype=np.float64)/w
    return out
def prior_recent_rate(counts,train,tau=1.0):
    mean=counts[train].sum((0,2,3),dtype=np.float64)/len(train);daily=counts.sum((2,3),dtype=np.float64);base=np.empty((len(counts),4),np.float64)
    for i in range(len(counts)):base[i]=(daily[max(0,i-3):i].sum(0)+tau*mean)/(3+tau)
    return base,mean