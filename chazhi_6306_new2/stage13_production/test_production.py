"""合成日报只验证清洗、时间连接和窗口边界，不代表真实预测效果。"""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from .production import *
from .utils import PACKAGE, read_json


def example_raw():
    dates=pd.date_range('2023-01-01',periods=35);a=np.resize([1.,0.,2.,0.,0.,3.,1.],len(dates));c=np.cumsum(a)
    return pd.DataFrame({'source_row':np.arange(5,5+len(a)).astype(str),'date_raw':dates.strftime('%y%m%d'),
                         'workface':'63上06工作面','advance_m':a.astype(str),'cumulative_m':c.astype(str),
                         'remaining_m':(100-c).astype(str),'production_opinion':'正常生产'})


class ProductionTests(unittest.TestCase):
    def test_explicit_date_rules_and_no_arbitrary_repair(self):
        self.assertEqual(normalize_date('2000901'),('2020-09-01','extra_zero_2020_09'))
        self.assertEqual(normalize_date('2103019'),('2021-03-19','extra_zero_2021_03_day'))
        self.assertEqual(normalize_date('220216'),('2022-02-16',''))
        self.assertIsNone(normalize_date('230231')[0])

    def test_duplicate_keeps_all_sources_and_masks_day(self):
        raw=example_raw();raw.loc[1,'date_raw']=raw.loc[0,'date_raw']
        daily,rows,audit=clean_reports(raw);r=daily.iloc[0]
        self.assertEqual(r.source_rows,'5;6');self.assertEqual(r.advance_valid,0)
        self.assertEqual(len(rows),35);self.assertIn('2023-01-02',audit['missing_days'])

    def test_cumulative_conflict_masks_advance_and_position_separately(self):
        raw=example_raw();raw.loc[2,'advance_m']='9'
        daily,_,_=clean_reports(raw);self.assertEqual(daily.iloc[2].advance_valid,0)
        self.assertEqual(daily.iloc[2].chainage_valid,1)
        raw=example_raw();raw.loc[2,'remaining_m']='0'
        daily,_,_=clean_reports(raw);self.assertEqual(daily.iloc[2].advance_valid,1)
        self.assertEqual(daily.iloc[2].chainage_valid,0)

    def test_production_opinion_does_not_change_numeric_features(self):
        raw=example_raw();a,_,_=clean_reports(raw);raw['production_opinion']='其他';b,_,_=clean_reports(raw)
        np.testing.assert_array_equal(a[['advance_m','advance_valid']],b[['advance_m','advance_valid']])
        self.assertEqual(int(b.opinion_valid.sum()),0)

    def test_release_cutoff_overrides_assumed_lag(self):
        daily,_,_=clean_reports(example_raw());days=list(pd.date_range('2023-01-02',periods=3))
        releases={'2023-01-01':(pd.Timestamp('2023-01-03T00:00:00+08:00'),'test'),
                  '2023-01-02':(pd.Timestamp('2023-01-05T00:00:00+08:00'),'test')}
        a,t=join_frames(daily,days,1,'lag_assumption',releases)
        self.assertEqual([x['availability_status'] for x in t],['verified_available','not_yet_available','assumed_available'])
        np.testing.assert_array_equal(a[:,1],[1,0,1]);self.assertEqual(t[2]['actual_available_at'],'')
        a,t=join_frames(daily,days,1,'verified_only');self.assertFalse(a.any())

    def test_release_requires_timezone_and_unique_date(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'release.csv';pd.DataFrame([{'source_day':'2023-01-01','available_at':'2023-01-02','source':'test'}]).to_csv(p,index=False)
            with self.assertRaisesRegex(ValueError,'时区'):load_releases(p)
            pd.DataFrame([{'source_day':'2023-01-01','available_at':'2023-01-02T00:00:00+08:00','source':'test'}]*2).to_csv(p,index=False)
            with self.assertRaisesRegex(ValueError,'重复'):load_releases(p)

    def test_no_target_future_or_extra_history_in_sequence(self):
        frames=np.column_stack([np.arange(30)%4,np.ones(30)]).astype(np.float32)
        scale=fit_activity_scale(frames,np.arange(7,12));a=sequence_features(frames,scale)[15]
        altered=frames.copy();altered[:8,0]=999;altered[15:,0]=777
        b=sequence_features(altered,scale)[15];np.testing.assert_array_equal(a,b)

    def test_scale_does_not_fit_validation_or_test(self):
        frames=np.column_stack([np.arange(30)%4,np.ones(30)]).astype(np.float32)
        a=fit_activity_scale(frames,np.arange(7,12));frames[11:,0]=999999
        self.assertEqual(a,fit_activity_scale(frames,np.arange(7,12)))

    def test_sum_windows_and_missing_not_equal_zero(self):
        frames=np.column_stack([np.ones(20),np.ones(20)]).astype(np.float32)
        scale={'daily_q95_m':1,'sum3_scale_m':3,'sum7_scale_m':7}
        f=sequence_features(frames,scale)[10]
        np.testing.assert_allclose(f[-1,:3],[1,1,1]);self.assertEqual(f[:2,6].sum(),0)
        self.assertEqual(f[:-1,7].sum(),0)
        frames[5]=[0,0];g=sequence_features(frames,scale)[10]
        self.assertEqual(g[-1,2],0);self.assertEqual(g[-1,7],0)
        frames[5]=[0,1];g=sequence_features(frames,scale)[10]
        self.assertGreater(g[-1,2],0);self.assertEqual(g[-1,7],1)

    def test_zero_run_censor_and_restart(self):
        frames=np.column_stack([np.zeros(20),np.ones(20)]).astype(np.float32)
        scale={'daily_q95_m':1,'sum3_scale_m':3,'sum7_scale_m':7}
        f=sequence_features(frames,scale)[10]
        self.assertEqual(f[0,8],0);self.assertEqual(f[-1,3],1);self.assertEqual(f[-1,8],1)
        frames[9,0]=2;f=sequence_features(frames,scale)[10]
        self.assertEqual(f[-1,4],1);self.assertEqual(f[-1,9],1)
        frames[8,1]=0;f=sequence_features(frames,scale)[10];self.assertEqual(f[-1,9],0)

    def test_full_preparation_hash_and_release_policy(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);raw=example_raw();raw.to_csv(root/'raw.csv',index=False,encoding='utf-8-sig')
            (root/'source.json').write_text(json.dumps({'reports_sha256':sha(root/'raw.csv'),'records':len(raw),'sheet':'63上06'}),encoding='utf-8')
            cfg=read_json(PACKAGE/'config.json');cfg.update(production_file='raw.csv',production_source_file='source.json')
            ctx=SimpleNamespace(root=root,cfg=cfg,calendar=list(pd.date_range('2023-01-02',periods=30)),
                                indices={'train':np.arange(7,15),'validation':np.arange(15,20),'test':np.arange(20,30)})
            before=sha(root/'raw.csv');features,audit,hashes,tables=prepare_production(ctx)
            self.assertEqual(features.shape,(30,7,10));self.assertEqual(before,sha(root/'raw.csv'))
            self.assertEqual(audit['production']['coverage']['test']['last_frame_fraction'],1.)
            self.assertEqual(audit['production']['coverage']['test']['verified_last_frame_fraction'],0.)
            self.assertEqual(len(tables['production_join_audit']),23*7)
            ctx.cfg['production_availability_policy']='verified_only'
            with self.assertRaisesRegex(ValueError,'没有可用日进尺'):prepare_production(ctx)
            ctx.cfg['production_availability_policy']='lag_assumption'
            # 此测试只需改变字节触发散列保护，无需依赖Windows默认GBK解码。
            (root/'raw.csv').write_bytes((root/'raw.csv').read_bytes()+b'\n')
            with self.assertRaisesRegex(ValueError,'SHA256'):prepare_production(ctx)

    def test_full_preparation_with_gbk_default_text_encoding(self):
        original_read=Path.read_text;original_write=Path.write_text
        def gbk_read(path,encoding=None,errors=None):
            return original_read(path,encoding=encoding or 'gbk',errors=errors)
        def gbk_write(path,data,encoding=None,errors=None,newline=None):
            return original_write(path,data,encoding=encoding or 'gbk',errors=errors,newline=newline)
        with patch.object(Path,'read_text',gbk_read),patch.object(Path,'write_text',gbk_write):
            self.test_full_preparation_hash_and_release_policy()


if __name__=='__main__':unittest.main(verbosity=2)
