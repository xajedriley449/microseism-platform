"""Bound how much 6306 region labels can change near the engineering boundaries."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import shapely

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / 'regional_replay_6306'))
from replay_regions import archive, MINING, Regions, ZONES


def count(values):
    return dict(zip(ZONES, np.bincount(values, minlength=len(ZONES)).tolist(), strict=True))


def main():
    days, cat = archive()
    data = np.load(PROJECT / 'engineering_ppt_6306/probability_marginals.npz')
    positions = pd.read_csv(MINING, dtype={'source_day': str}).query('chainage_status == "reported_valid"')
    face = positions.set_index('source_day', verify_integrity=True).face_u_m
    faces_d2 = pd.Series(data['face_x'], index=data['dates'])
    faces_d0 = face.reindex(days.index)
    days_d0_d2 = (faces_d0 - faces_d2).dropna()
    regions = Regions(data['x_edges'], data['y_edges'])
    center = np.array([regions.labels(faces_d2[k])[ix, iy] for k, ix, iy in
                       cat[['date', 'ix', 'iy']].itertuples(index=False, name=None)])
    x, y = cat.local_x_m.to_numpy(), cat.local_y_m.to_numpy()
    wall_d2 = cat.date.map(faces_d2).to_numpy()
    wall_d0 = cat.date.map(faces_d0).to_numpy()
    point = regions.point_labels(x, y, wall_d2)
    known_face = np.isfinite(wall_d0)
    point_d0 = np.full(len(cat), -1)
    point_d0[known_face] = regions.point_labels(x[known_face], y[known_face], wall_d0[known_face])
    points = shapely.points(x, y)
    panel_dist = shapely.distance(points, regions.panel.boundary)
    neighbor_dist = shapely.distance(points, regions.neighbor.boundary)
    wall_dist = np.abs(x - wall_d2)
    potential = np.minimum(panel_dist, neighbor_dist)
    potential[point < 2] = np.minimum(potential[point < 2], wall_dist[point < 2])
    for name, value in [('voxel_zone', center), ('point_zone_d2', point), ('point_zone_d0', point_d0),
                        ('d2_face_x_m', wall_d2), ('d0_face_x_m', wall_d0),
                        ('panel_boundary_distance_m', panel_dist), ('neighbour_boundary_distance_m', neighbor_dist),
                        ('absolute_distance_from_d2_face_on_x_m', wall_dist)]:
        cat[name] = value
    cat[['date', 'event_id', 'energy_j', 'local_x_m', 'local_y_m', 'voxel_zone', 'point_zone_d2',
         'point_zone_d0', 'd2_face_x_m', 'd0_face_x_m', 'panel_boundary_distance_m',
         'neighbour_boundary_distance_m', 'absolute_distance_from_d2_face_on_x_m']].to_csv(
        HERE / 'face_geometry_events.csv', index=False)
    result = {'days': len(days), 'events': len(cat), 'zone_counts_voxel': count(center),
              'zone_counts_point_d2': count(point), 'zone_counts_point_d0_if_known': count(point_d0[known_face]),
              'point_vs_voxel_changes': int((point != center).sum()), 'events_with_known_d0_face': int(known_face.sum()),
              'd2_vs_d0_point_changes_on_known': int((point[known_face] != point_d0[known_face]).sum()),
              'days_with_known_d0_face': len(days_d0_d2), 'absolute_d0_d2_delta_mean_m': float(days_d0_d2.abs().mean()),
              'absolute_d0_d2_delta_max_m': float(days_d0_d2.abs().max()),
              'scenarios': {str(radius): {'possibly_near_a_boundary': int((potential <= radius).sum()),
                                           'front_events_possibly_near_a_boundary': int(((potential <= radius) & (point == 0)).sum()),
                                           'back_events_possibly_near_a_boundary': int(((potential <= radius) & (point == 1)).sum())}
                            for radius in (5, 10, 15, 30)}}
    (HERE / 'face_geometry_audit.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
