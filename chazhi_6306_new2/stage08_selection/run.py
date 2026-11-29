"""在项目根目录运行：python stage08_selection/run.py all"""
from pathlib import Path
import argparse,os,sys,subprocess,traceback
from bootstrap08 import setup

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['all','doctor','smoke','test','report','pack'])
    p.add_argument('--root',type=Path);p.add_argument('--source',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--config',type=Path,default=Path(__file__).with_name('config.json'));p.add_argument('--device')
    a=p.parse_args();root=setup(a.root)
    from common import load_json
    from workflow import lock_run
    from workflow08 import Context
    from report08 import make_report,pack
    cfg=load_json(a.config)
    if a.device:cfg['device']=a.device
    if a.action=='smoke':cfg.update(device='cpu',figure_dpi=70,regular_case_days=1,kde_sigma_m_candidates=[100,150])
    for k in ['epochs','min_epochs','patience','cpu_threads','figure_dpi','regular_case_days']:
        if not isinstance(cfg[k],int) or cfg[k]<1:raise ValueError(k+'应为正整数')
    if cfg['epochs']<cfg['min_epochs'] or cfg['min_delta']<0:raise ValueError('早停配置非法')
    if cfg['models']!=['A','B','C'] or len(cfg['seeds'])!=len(set(cfg['seeds'])) or not cfg['seeds']:raise ValueError('本轮需要A/B/C和无重复种子')
    if not cfg['kde_sigma_m_candidates'] or min(cfg['kde_sigma_m_candidates'])<=0:raise ValueError('KDE尺度非法')
    if not 0<cfg['voxel_display_budget']<=1:raise ValueError('展示体积比例非法')
    source=(a.source or root/cfg['source_run']).resolve();out=(a.output or root/'outputs'/(cfg['experiment_name']+('_smoke' if a.action=='smoke' else ''))).resolve()
    with lock_run(out):
        try:
            if a.action=='pack':print(pack(out));return
            if a.action=='report':print(make_report(out));print(pack(out));return
            if a.action in ['all','test','smoke']:
                r=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(Path(__file__).parent),'-p','test_stage08.py','-v'],capture_output=True,text=True,encoding='utf-8',errors='replace',env={**os.environ,'STAGE08_PROJECT_ROOT':str(root),'PYTHONIOENCODING':'utf-8'})
                (out/'selftest.log').write_text(r.stdout+'\n'+r.stderr,encoding='utf-8');print(r.stdout+r.stderr,flush=True)
                if r.returncode:raise RuntimeError('自检失败，未开始正式训练；见selftest.log')
                if a.action=='test':return
            ctx=Context(root,source,out,cfg,a.action=='smoke')
            if a.action=='doctor':print('数据、代码、日期、来源与设备检查通过。');return
            ctx.execute();make_report(out);(out/'failure.txt').unlink(missing_ok=True)
            print(f'完成：{out/"report.html"}\n回传：{pack(out)}',flush=True)
        except BaseException:
            (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
            try:print('诊断包：'+str(pack(out)),flush=True)
            except Exception:pass
            raise

if __name__=='__main__':main()
