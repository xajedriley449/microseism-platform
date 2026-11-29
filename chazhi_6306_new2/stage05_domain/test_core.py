import unittest,json
from pathlib import Path
import numpy as np
import pandas as pd
from core import *

BASE=Path(__file__).resolve().parent
class GeometryTests(unittest.TestCase):
    def test_inclusive_boundary_and_outside(self):
        p=[[0,0],[10,0],[10,10],[0,10]]
        pts=[[0,5],[10,10],[5,5],[-1,5],[11,5]]
        np.testing.assert_array_equal(contains(pts,p),[True,True,True,False,False])
        np.testing.assert_allclose(boundary_distance(pts,p),[0,0,5,1,1])
    def test_projection_does_not_define_z_or_cause(self):
        pts=np.array([[5,5,-600],[5,5,-300]])
        np.testing.assert_array_equal(contains(pts[:,:2],[[0,0],[10,0],[10,10],[0,10]]),[True,True])
        self.assertNotEqual(pts[0,2],pts[1,2])
    def test_polygon_crossing_is_detected(self):
        self.assertEqual(proper_crossing_count([[0,0],[10,10],[0,10],[10,0]]),1)
    def test_box_does_not_absorb_outside(self):
        box={'min_xyz_m':[0,0,0],'max_xyz_m':[10,10,10]}
        x=np.array([[10,10,10],[10.0001,5,5],[5,5,-1]])
        before=x.copy();np.testing.assert_array_equal(in_box(x,box),[True,False,False]);np.testing.assert_equal(x,before)
    def test_future_extreme_cannot_change_domain(self):
        cutoff=pd.Timestamp('2022-01-01',tz='Asia/Shanghai')
        e=pd.DataFrame({'timestamp':[pd.Timestamp('2021-01-01',tz='Asia/Shanghai'),cutoff],'local_x_m':[0,1000],'local_y_m':[0,1000],'z_m':[-600,-100]})
        a=propose_history_domain(e,cutoff);e.loc[1,['local_x_m','local_y_m','z_m']]=[1e8,-1e8,1e8]
        self.assertEqual(a,propose_history_domain(e,cutoff));self.assertEqual(a['history_events_used'],1)

class RealEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg=json.loads((BASE/'inputs/registration.json').read_text())
        cls.refs,_=build_references(json.loads((BASE/'inputs/cad_boundary_evidence.json').read_text()),cls.reg)
        cls.events=pd.read_csv(BASE/'inputs/events_local.csv');cls.events.timestamp=pd.to_datetime(cls.events.timestamp)
    def test_real_references_are_simple_and_separate(self):
        for p in self.refs.values():
            self.assertEqual(proper_crossing_count(p),0);self.assertGreater(area(p),300000);self.assertLess(area(p),500000)
        labels=classify([[500,100],[500,400],[500,650],[500,-200]],self.refs)
        self.assertEqual(labels.tolist(),['6306_reference','6305_mined_reference','6304_mined_envelope','south_periphery'])
    def test_domain_matches_preexisting_history_proposal(self):
        old=json.loads((BASE/'inputs/previous_working_domain.json').read_text())
        new=propose_history_domain(self.events,pd.Timestamp('2022-01-01',tz='Asia/Shanghai'))
        for k,v in new.items():self.assertEqual(old[k],v)
    def test_real_event_audit_conserves_coordinates_and_energy(self):
        output=BASE/'outputs/events_domain_audit.csv'
        if not output.exists():self.skipTest('先运行run.py生成真实审计输出')
        a=self.events;b=pd.read_csv(output)
        self.assertEqual(a.event_id.tolist(),b.event_id.tolist())
        for col in ['source_row','world_x_m','world_y_m','local_x_m','local_y_m','z_m','energy_j']:
            np.testing.assert_allclose(a[col],b[col],atol=1e-9,rtol=1e-14)
        self.assertEqual(len(b),14156);self.assertEqual((b.energy_j>=100000).sum(),56)
        self.assertFalse(b.xy_reference_region.isna().any())
    def test_cad_world_local_inverse(self):
        uv=self.refs['6306_reference'];world=to_world(uv,self.reg)
        t=self.reg['world_to_face_local'];theta=np.deg2rad(t['clockwise_degrees'])
        R=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
        np.testing.assert_allclose((world-t['origin_world_xy_m'])@R.T,uv,atol=1e-7)

if __name__=='__main__':unittest.main()
