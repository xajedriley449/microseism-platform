"""不重训，使用Stage07冻结计数公式重算高能日通用指标。
运行 python stage08_selection/review_stage07.py；仅输出独立复核目录。
"""
from pathlib import Path
import argparse,html
import numpy as np
import pandas as pd
from bootstrap08 import setup

def run(root,source,out):
    from common import load_json,atomic_json,sha,source_hashes
    from data import Catalog
    from rate_models import HistoryFeatures,predict_rates
    from operating08 import select_threshold,daily_metrics
    parent=load_json(source/'protocol.json');pack=load_json(source/'rate_selection.json')
    freeze=load_json(source/'selection_frozen_before_test.json')
    if freeze['identity']!=parent['identity'] or freeze['rate_sha256']!=sha(source/'rate_selection.json'):raise ValueError('冻结计数选择身份或文件不一致')
    if parent['smoke']:raise ValueError('本脚本只复核正式Stage07结果')
    # Stage07包包含上游协议的身份但不含原始输入hash，需核对本地Stage06协议。
    s6=root/'outputs/stage06_abc_v1';s6proto=load_json(s6/'protocol.json')
    if s6proto['identity']!=parent['parent_identity'] or sha(s6/'protocol.json')!=parent['source_protocol_sha256']:raise ValueError('Stage06协议与Stage07来源不符')
    if parent['target_dates']!=s6proto['target_dates']:raise ValueError('Stage07日期与上游协议不同')
    if s6proto['code_sha256']!=source_hashes():raise ValueError('Stage06源码变动')
    if parent['stage07_code']['rate_models.py']!=sha(root/'stage07_refinement/rate_models.py'):raise ValueError('Stage07计数公式代码变动')
    cat=Catalog(root,parent['parent_config'])
    if cat.hashes!=s6proto['input_sha256']:raise ValueError('原始输入已改变')
    if pack['bands'][3]['selected']=='neural':raise ValueError('本来源高能日使用神经头，需要从权重读取原始mu；本公式复核入口不适用')
    ds={k:[pd.Timestamp(d) for d in v] for k,v in parent['target_dates'].items()}
    feat=HistoryFeatures(cat);train=feat.labels(ds['train']);mean=train.mean(0)
    truth={k:feat.labels(ds[k])[:,3] for k in ['validation','test']}
    scores={}
    for k in ['validation','test']:
        _,recent=feat.matrix(ds[k]);selected=predict_rates(pack,feat,ds[k],np.zeros((len(ds[k]),4)))[:,3]
        scores[k]={'B_rate':selected,'recent7_high_count':np.maximum((recent[:,3]+mean[3])/8,1e-9),'train_mean':np.repeat(max(mean[3],1e-9),len(ds[k]))}
    rows=[];frozen={};out.mkdir(parents=True,exist_ok=True)
    for name in scores['validation']:frozen[name]=select_threshold(truth['validation'],scores['validation'][name])
    atomic_json(out/'validation_thresholds.json',frozen)
    for name in scores['validation']:
        for split in ['validation','test']:
            mu=scores[split][name];s=frozen[name];r=daily_metrics(truth[split],mu,s['threshold_mu'])
            rows.append({'model':name,'split':split,'days':len(mu),'positive_days':int((truth[split]>0).sum()),**r})
            pd.DataFrame({'day':[str(d.date()) for d in ds[split]],'actual_count':truth[split],'mu':mu,'p_any':-np.expm1(-mu),'alarm':mu>=s['threshold_mu']}).to_csv(out/f'{name}_{split}_daily.csv',index=False,encoding='utf-8-sig')
    atomic_json(out/'metrics.json',rows);table=pd.DataFrame(rows);table.to_csv(out/'metrics.csv',index=False,encoding='utf-8-sig')
    atomic_json(out/'protocol.json',{'source_identity':parent['identity'],'source_rate_pack_sha256':sha(source/'rate_selection.json'),
      'label':'E >= 1e5 J within fixed domain; catalog proxy','test_used_to_fit_threshold':False,
      'status':'原测试期已看过，本次是追溯补充评价；不能当作新盲测。','training_rerun':False,
      'rate_ranking':'原始冻结公式float64计算，保留真实同分，不对float32体素求和做排序。'})
    cols=['model','split','days','positive_days','TP','FP','FN','Precision','Recall','F1','Warning_day_fraction','day_AP','day_ROC_AUC']
    text='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>Stage07通用指标复核</title><style>body{font:16px system-ui;margin:30px;line-height:1.8;color:#24334a}table{border-collapse:collapse;font-size:14px}td,th{border:1px solid #ccc;padding:8px;text-align:right}section{overflow:auto}</style><h1>Stage07高能日通用指标复核</h1><p>使用冻结的计数回归公式，无需重新训练。每种方法仅在验证集选择最大F1阈值，再用于测试；表中B_rate三种子共用同一个高能计数公式，所以只列一次。误报/漏报按天计算，未合并为预警过程。</p><section>'''+table[cols].to_html(index=False,float_format=lambda x:f'{x:.4f}',border=0,na_rep='—')+'''</section><p>AP没有0.5的通用通过门槛。当前B_rate测试命中7/10个高能日，但170个报警日中163个为误报，说明冻结阈值的误报负担偏高；不能仅凭ROC-AUC或空间覆盖率推断日预警已经好用。验证到测试报警比例的变化需要结合活动强度变化解释。</p><p>这不影响继续研究三维分布预测；日预警效果和空间划区效果须分别报告。未知监测日沿用目录标签；本次属于已查看测试期的追溯复核。</p></html>'''
    r=next(x for x in rows if x['model']=='B_rate' and x['split']=='test')
    text=text.replace('命中7/10个高能日，但170个报警日中163个为误报',f"命中{r['TP']}/{r['TP']+r['FN']}个高能日，{r['TP']+r['FP']}个报警日中{r['FP']}个为误报")
    (out/'report.html').write_text(text,encoding='utf-8');return out/'report.html'

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path);p.add_argument('--source',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args();root=setup(a.root)
    print(run(root,(a.source or root/'outputs/stage07_refinement_v1').resolve(),(a.output or root/'outputs/stage08_metric_review').resolve()))
