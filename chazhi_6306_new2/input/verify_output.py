"""校验已落盘的真实数据与工程分数；不进行模型评价。"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from core import VIEWS,assert_consistent,dump
from engineering import average_projections

def verify(root):
    root=Path(root);cal=pd.read_csv(root/'calendar.csv');e=pd.read_csv(root/'events_projected.csv')
    groups={k:v for k,v in e.groupby('day')};checked=0
    for r in cal.itertuples():
        with np.load(root/'labels/daily'/f'{r.day}.npz') as f:
            arr={v:f['count_'+v] for v in VIEWS};assert_consistent(arr,r.inside_events)
            rows=groups.get(r.day,e.iloc[:0]);inside=rows[rows.inside_label_domain]
            for v,(h,w) in VIEWS.items():
                independent=np.histogram2d(inside[w],inside[h],bins=[f[w+'_edges'],f[h+'_edges']])[0]
                np.testing.assert_array_equal(arr[v],independent)
                np.testing.assert_array_equal(f['occupancy_'+v],arr[v]>0);checked+=1
    with np.load(root/'auxiliary/equivalent_geology.npz') as f:
        vol=f['fractions_ZYXC'];assert vol.min()>=0 and vol.max()<=1
        np.testing.assert_allclose(vol.sum(-1),1,atol=1e-6)
        projected=average_projections(vol,len(f['T_edges'])-1)
        for v,a in projected.items():np.testing.assert_allclose(a.transpose(2,0,1),f['fractions_'+v],atol=1e-6)
    pos=pd.read_csv(root/'auxiliary/mining_positions_calibrated.csv')
    m=json.loads((root/'auxiliary/mining_calibration.json').read_text())
    valid=pos.face_u_m.notna()
    np.testing.assert_allclose(pos.loc[valid,'face_u_m'],pos.loc[valid,'cumulative_m']+m['offset_m'])
    assert (pos.loc[valid,'v_max_m']>pos.loc[valid,'v_min_m']).all()
    result={'days':len(cal),'saved_view_arrays_independently_recomputed':checked,
            'raw_event_rows':len(e),'all_daily_count_and_occupancy_correct':True,
            'geology_fraction_sum_and_six_projections_verified':True,
            'mining_formula_and_y_spans_verified':True,'interpolated_position_days':int(pos.chainage_status.eq('interpolated_retrospective').sum()),
            'is_model_performance_evaluation':False}
    dump(root/'real_data_verification.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',nargs='?',type=Path,default=Path(__file__).parent/'output');a=p.parse_args()
    print(json.dumps(verify(a.output),ensure_ascii=False,indent=2))
