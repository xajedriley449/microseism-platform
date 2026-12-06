"""Register the numbered GNSS drawing marks to the frozen 6306 local grid."""

from hashlib import sha256
import json
from pathlib import Path

import ezdxf
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


ROOT = Path(__file__).resolve().parent
CODE = ROOT.parents[1]
REGISTERED = CODE / "chazhi_6306_new2/6306_stage02_registration_v3/results/registered_labels.csv"
FRAME = CODE / "chazhi_6306_new2/input/sources/cad_registration.json"


def complex_xy(array):
    return array[..., 0] + 1j * array[..., 1]


def planar_xy(z):
    return np.stack((z.real, z.imag), axis=-1)


def main():
    dxf = ROOT / "station_layout.dxf"
    source = ezdxf.readfile(dxf).modelspace()
    survey = json.loads((ROOT / "drawing_audit.json").read_text(encoding="utf-8"))
    raw = pd.DataFrame(survey["labels"])
    common = pd.read_csv(REGISTERED)
    raw = raw.loc[raw.text.str.strip().ne("") & ~raw.duplicated(["text", "layer"], keep=False)]
    common = common.loc[common.text.str.strip().ne("") & ~common.duplicated(["text", "layer"], keep=False)]
    ties = raw.merge(common, on=["text", "layer"])
    apparent = complex_xy(np.asarray(ties.xy.to_list()))
    world = complex_xy(ties[["world_x_m", "world_y_m"]].to_numpy())
    named_bores = np.flatnonzero(ties.text.isin(["补37", "补30"]))
    assert len(named_bores) == 2
    i, j = named_bores
    rotation = (world[j] - world[i]) / (apparent[j] - apparent[i])
    residual = np.abs(rotation * (apparent - apparent[i]) + world[i] - world)
    control_use = np.where(ties.text.isin(["补37", "补30"]), "fit", "held_check")
    control_use = np.where(ties.text.eq("南翼辅运巷"), "same_name_different_text_anchor", control_use)
    assert abs(abs(rotation) - 1) < 1e-6
    assert (residual[control_use == "held_check"] < 1e-5).sum() == 5
    ties.assign(use=control_use, distance_residual_m=residual)[
        ["text", "layer", "handle", "source_handle", "world_x_m", "world_y_m", "use", "distance_residual_m"]
    ].to_csv(ROOT / "control_points.csv", index=False, encoding="utf-8-sig")

    marks = source.query('INSERT CIRCLE[layer=="离散点"]')
    mark_xy = np.array([list(e.dxf.insert if e.dxftype() == "INSERT" else e.dxf.center)[:2] for e in marks])
    rings = [e for e in source.query('LWPOLYLINE[layer=="封闭不良钻孔颜色"]')
             if e.dxf.true_color == 16711680 and len(e) == 3]
    assert len(rings) == len(marks) == 8
    ring_xy = np.array([np.asarray(e.get_points("xy"))[:2].mean(axis=0) for e in rings])
    ring_distance = cdist(mark_xy, ring_xy)
    ring_pair = np.argmin(ring_distance, axis=1)
    assert len(set(ring_pair)) == 8 and np.max(ring_distance.min(axis=1)) < 0.5

    # The drawing uses plain digits beside the monitored points and decimal text for levels.
    labels = raw.loc[raw.text.str.fullmatch("[1-8]") & raw.layer.eq("3上煤底板标高")].sort_values("text")
    label_distance = cdist(np.asarray(labels.xy.to_list()), mark_xy)
    pair = np.argmin(label_distance, axis=1)
    assert len(pair) == len(set(pair)) == 8 and label_distance.min(axis=1).max() < 22
    assert np.min(np.diff(np.sort(label_distance, axis=1)[:, :2], axis=1)) > 8
    registered = rotation * (complex_xy(mark_xy[pair]) - apparent[i]) + world[i]
    common_frame = json.loads(FRAME.read_text(encoding="utf-8"))["world_to_face_local"]
    world_origin = complex_xy(np.array(common_frame["origin_world_xy_m"]))
    local = (registered - world_origin) * np.exp(-1j * np.deg2rad(common_frame["clockwise_degrees"]))
    stations = labels[["text", "handle"]].rename(columns={"text": "station", "handle": "label_handle"}).copy()
    stations["station"] += "#"
    stations["label_distance_m"] = label_distance.min(axis=1)
    stations["mark_handle"] = [marks[k].dxf.handle for k in pair]
    stations["ring_handle"] = [rings[ring_pair[k]].dxf.handle for k in pair]
    stations["mark_to_ring_center_m"] = ring_distance.min(axis=1)[pair]
    stations[["dwg_x", "dwg_y"]] = mark_xy[pair]
    stations[["world_x", "world_y"]] = planar_xy(registered)
    stations[["local_x", "local_y"]] = planar_xy(local)
    stations.to_csv(ROOT / "stations_registered.csv", index=False, encoding="utf-8-sig")
    metadata = {"dwg_sha256": survey["drawing_sha256"], "dxf_sha256": sha256(dxf.read_bytes()).hexdigest(),
                "native_archive_times": survey["native_archive_times"], "rotation_dwg_to_world_deg": float(np.angle(rotation, deg=True)),
                "scale": float(abs(rotation)), "max_independent_control_error_m": float(residual[control_use == "held_check"].max()),
                "controls": 2, "independent_checks": 5, "stations": len(stations),
                "status": "Numbered drawing marks mapped to worksheet identifiers; actual deployment and relocations before drawing archive are not established. The map is a retrospective XY proxy, not a survey certificate."}
    (ROOT / "station_registration.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(stations[["station", "local_x", "local_y"]].to_string(index=False))


if __name__ == "__main__":
    main()
