import unittest
import numpy as np
import pandas as pd
from core import edges_for,prepare_events,six_counts,assert_consistent,make_sequence_index,projection_mean_density
from production_clean import normalize_date,clean_reports

class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.ed=edges_for({'min_xyz_m':[0,0,-100],'max_xyz_m':[100,100,0],'cell_xyz_m':[50,50,50]})
    def rows(self,xyz,stamps=None):
        n=len(xyz);a=np.array(xyz)
        return pd.DataFrame({'event_id':[str(i) for i in range(n)],'source_row':range(2,n+2),
            'timestamp':stamps or ['2021-01-01 12:00:00+08:00']*n,
            'local_x_m':a[:,0],'local_y_m':a[:,1],'z_m':a[:,2]})
    def test_known_projection_and_overlap(self):
        e=prepare_events(self.rows([[25,25,-75],[25,25,-25],[75,75,-75]]),self.ed)
        a,ind,n=six_counts(e,self.ed)
        np.testing.assert_array_equal(a['XY'],[[2,0],[0,1]])
        np.testing.assert_array_equal(a['XZ'],[[1,1],[1,0]])
        self.assertEqual(int((a['XY']>0).sum()),2)
        self.assertEqual(a['TX'][0,12],2)
        self.assertEqual(n.sum(),3)
    def test_exact_global_max_in_last_bin(self):
        e=prepare_events(self.rows([[100,100,0]]),self.ed)
        self.assertTrue(e.inside_label_domain.iloc[0]);self.assertEqual(e.iX.iloc[0],1)
    def test_outside_retained_not_clipped(self):
        e=prepare_events(self.rows([[100.001,20,-70],[-.001,20,-70]]),self.ed)
        self.assertEqual(len(e),2);self.assertEqual(e.inside_label_domain.sum(),0)
        a,_,_=six_counts(e,self.ed);self.assertEqual(a['XY'].sum(),0)
    def test_midnight_and_last_second(self):
        stamps=['2021-01-01 23:59:59+08:00','2021-01-02 00:00:00+08:00']
        e=prepare_events(self.rows([[20,20,-20]]*2,stamps),self.ed)
        self.assertEqual(e.iT.tolist(),[23,0]);self.assertEqual(e.day.nunique(),2)
    def test_timezone_conversion(self):
        e=prepare_events(self.rows([[20,20,-20]],['2021-01-01 18:00:00+00:00']),self.ed)
        self.assertEqual(e.day.iloc[0],'2021-01-02');self.assertEqual(e.iT.iloc[0],2)
    def test_empty_day(self):
        e=prepare_events(self.rows([[20,20,-20]]),self.ed).iloc[:0]
        a,i,n=six_counts(e,self.ed);self.assertEqual(i.shape,(0,4));assert_consistent(a,0)
    def test_marginals_detect_incorrect_view(self):
        e=prepare_events(self.rows([[25,25,-75]]),self.ed);a,_,_=six_counts(e,self.ed)
        a['XZ']=np.flip(a['XZ'],axis=1)
        with self.assertRaises(AssertionError):assert_consistent(a,1)
    def test_density_integrates_to_count(self):
        e=prepare_events(self.rows([[25,25,-75]]),self.ed);a,_,_=six_counts(e,self.ed)
        self.assertAlmostEqual(projection_mean_density(a['XY'],self.ed,'XY').sum()*2500,1)
    def test_nonuniform_time_option_rejected(self):
        with self.assertRaises(ValueError):edges_for({'min_xyz_m':[0,0,0],'max_xyz_m':[100]*3,'cell_xyz_m':[50]*3},7)
    def test_history_excludes_label_day(self):
        cal=pd.date_range('2020-01-01',periods=10).strftime('%Y-%m-%d').tolist();t=make_sequence_index(cal)
        self.assertEqual(len(t),3);self.assertEqual(t.iloc[0].target_day,'2020-01-08')
        self.assertNotIn('2020-01-08',t.iloc[0].history_files)
    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):prepare_events(self.rows([[np.nan,0,0]]),self.ed)
    def test_source_rows_preserved(self):
        e=prepare_events(self.rows([[10,10,-10],[10,10,-10]]),self.ed)
        self.assertEqual(e.source_row.tolist(),[2,3]);self.assertEqual(six_counts(e,self.ed)[0]['XY'].sum(),2)
    def test_production_date_correction(self):
        self.assertEqual(normalize_date('2000901'),('2020-09-01','extra_zero_2020_09'))
    def test_conflicting_production_day_invalid(self):
        raw=pd.DataFrame({'source_row':[1,2],'date_raw':['200211','200211'],'workface':['63上06工作面']*2,
            'advance_m':[3,4],'cumulative_m':[3,4],'remaining_m':[97,96],'production_opinion':['正常生产']*2})
        daily,_,audit=clean_reports(raw);self.assertEqual(int(daily.advance_valid.iloc[0]),0)
        self.assertEqual(audit['duplicate_days'],['2020-02-11'])

if __name__=='__main__':unittest.main()
