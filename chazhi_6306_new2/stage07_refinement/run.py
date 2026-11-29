"""python stage07_refinement/run.py all；preview 仅输出已有 Stage06 模型的图。"""
from pathlib import Path
import argparse,json,sys,traceback,subprocess,os
from bootstrap import setup

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['all','preview','doctor','report','pack','test'])
    p.add_argument('--root',type=Path);p.add_argument('--source',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--config',type=Path,default=Path(__file__).with_name('config.json'));p.add_argument('--device')
    p.add_argument('--allow-smoke',action='store_true',help='仅流程测试，允许来源 smoke 模型')
    a=p.parse_args();root=setup(a.root)
    from common import load_json,atomic_json
    cfg=load_json(a.config)
    if a.device:cfg['device']=a.device
    for key in ['max_total_epochs','patience','cpu_threads','regular_case_days','figure_dpi']:
        if not isinstance(cfg[key],int) or cfg[key]<1:raise ValueError(key+'必须为正整数')
    if not 0<cfg['voxel_display_budget']<=1:raise ValueError('体积展示比例须处于(0,1]')
    if not cfg['glm_alphas'] or any(x<0 for x in cfg['glm_alphas']):raise ValueError('回归alpha必须非负且列表非空')
    if not cfg['kde_sigma_m_candidates'] or any(x<=0 for x in cfg['kde_sigma_m_candidates']):raise ValueError('KDE尺度必须正且列表非空')
    source=(a.source or root/cfg['source_run']).resolve()
    out=(a.output or root/'outputs'/('stage07_preview_v1' if a.action=='preview' else cfg['experiment_name'])).resolve()
    from workflow import Context,lock_run
    from summary_report import make_report,feedback_zip
    with lock_run(out):
        try:
            if a.action=='pack':print(feedback_zip(out));return
            if a.action=='report':print(make_report(out));print(feedback_zip(out));return
            if a.action in ['all','test']:
                result=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(Path(__file__).parent),'-p','test_stage07.py','-v'],capture_output=True,text=True,encoding='utf-8',errors='replace',env={**os.environ,'STAGE07_PROJECT_ROOT':str(root),'PYTHONIOENCODING':'utf-8'})
                (out/'selftest.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8');print(result.stdout+result.stderr,flush=True)
                if result.returncode:raise RuntimeError('自检未通过，尚未开始正式训练；见selftest.log')
                if a.action=='test':return
            ctx=Context(root,source,out,cfg,a.action=='preview',a.allow_smoke)
            if a.action=='doctor':print('来源、数据、断点和设备校验通过。');return
            ctx.execute();make_report(out)
            atomic_json(out/'completed.json',{'identity':ctx.identity,'action':a.action,'smoke':ctx.smoke,'success':True})
            (out/'failure.txt').unlink(missing_ok=True);z=feedback_zip(out)
            print(f'\n完成。图集：{out / "gallery.html"}\n汇总：{out / "report.html"}\n回传包：{z}',flush=True)
        except BaseException:
            (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
            try:print('诊断包：'+str(feedback_zip(out)),flush=True)
            except Exception:pass
            raise

if __name__=='__main__':main()
