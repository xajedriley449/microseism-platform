"""Check whether the published 6306 supplemental hypocentres can anchor local XYZ."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
CATALOGUE = WORKSPACE / 'chazhi_6306_new6/data/source/events_local.csv'
COORDINATES = HERE / 'yan_s1_geographic_support.csv'


def extract():
    import pypdfium2

    doc = pypdfium2.PdfDocument(HERE / 'yan_2024_supplement.pdf')
    lines = '\n'.join(doc[page].get_textpage().get_text_bounded() for page in range(4, 7)).splitlines()
    # Table S1 uses fixed columns; longitude, latitude, and depth come first.
    decimal = r'(-?\d+\.\d+)'
    row = re.compile(rf'^\s*(\d+)\s+{decimal}\s+{decimal}\s+{decimal}\s+')
    coordinates = pd.DataFrame([match.groups() for line in lines if (match := row.match(line))],
                               columns=['table_row', 'longitude_deg', 'latitude_deg', 'depth_km'])
    coordinates = coordinates.astype({'table_row': int, 'longitude_deg': float, 'latitude_deg': float, 'depth_km': float})
    np.testing.assert_array_equal(coordinates.table_row, np.arange(1, 108))
    coordinates.to_csv(COORDINATES, index=False)


def compare():
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    local = pd.read_csv(CATALOGUE)
    dates = local.timestamp.str[:10]
    local = local.loc[dates.between('2023-08-24', '2023-09-07')].copy()
    published = pd.read_csv(COORDINATES)
    transform = Transformer.from_crs('EPSG:4490', 'EPSG:4527', always_xy=True)
    east, north = transform.transform(published.longitude_deg.to_numpy(), published.latitude_deg.to_numpy())
    xy = np.column_stack([east, north])
    provisional_z = -1000. * published.depth_km.to_numpy()
    local_xy = local[['world_x_m', 'world_y_m']].to_numpy()
    distance, pair = cKDTree(local_xy).query(xy)
    local_z = local.z_m.to_numpy()[pair]
    p = np.column_stack([xy, provisional_z])
    distance3d, pair3d = cKDTree(local[['world_x_m', 'world_y_m', 'z_m']]).query(p)
    # These are proximity diagnostics. A nearby record in a dense cloud is not a verified match.
    local_energy = local.energy_j.to_numpy()[pair3d]
    reported = {'supplement_doi': '10.3389/feart.2024.1405154.s001', 'supplement_pages': '5–7, Table S1',
                'date_range_used_from_article': ['2023-08-24', '2023-09-07'],
                'published_count': len(p), 'local_row_count_in_period': len(local),
                'local_high_energy_in_period': int(local.energy_j.ge(10_000.).sum()),
                'provisional_coordinate_interpretation': 'lon/lat as EPSG:4490 to EPSG:4527, provisional Z=-1000*Dep',
                'nearest_xy_m_q10_q50_q90': np.quantile(distance, [.1, .5, .9]).tolist(),
                'nearest_xyz_m_q10_q50_q90': np.quantile(distance3d, [.1, .5, .9]).tolist(),
                'z_m_diff_at_xy_nearest_q10_q50_q90': np.quantile(provisional_z - local_z, [.1, .5, .9]).tolist(),
                'provisional_nearest_xyz_under_20m_count': int((distance3d < 20).sum()),
                'provisional_nearest_xyz_under_20m_unique_catalogue_rows': int(len(np.unique(pair3d[distance3d < 20]))),
                'provisional_nearest_xyz_under_20m_high_energy_count': int(((distance3d < 20) & (local_energy >= 10_000.)).sum()),
                'verified_pair_count': 0,
                'reason': 'Supplement lacks source times, local energy J, common event keys and explicit datum tie.'}
    (HERE / 'published_strata_georef_audit.json').write_text(json.dumps(reported, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(reported, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['extract', 'compare'])
    args = parser.parse_args()
    if args.stage == 'extract':
        extract()
    else:
        compare()
