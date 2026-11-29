"""兼容论文主线脚本的数据接口；事件来源已切换为完整规范CSV。"""
from domain_data import *

def count_history_features(counts):
    out=np.zeros((len(counts),12),np.float32)
    for i in range(len(counts)):
        for k,w in enumerate((1,3,7)):out[i,k*4:(k+1)*4]=counts[max(0,i-w):i].sum((0,2,3),dtype=np.int64)
    return out
def prior_recent_rate(counts,train):
    mean=counts[train].sum((0,2,3),dtype=np.float64)/len(train);h=count_history_features(counts);return np.maximum(mean[None],h[:,-4:]/7),mean