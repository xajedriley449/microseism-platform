"""Diagnostic replays combining frozen planar marginals and three-dimensional conditionals."""

from argparse import ArgumentParser
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from run_cnn import DEVICE, SEEDS, VARIANTS, FieldData, Residual, corrected
from run_expert_mix import KEYS, score_pairs
from run_loo import DIMS, HERE, METRICS, NAMES, ROOT, Face, combine_features, event_values, gate_predict, json_dump, ranked_scores


OUTPUT = HERE / "factorized_experts"
CNN = "triview_cnn"
MODELS = ("cnn_xy__xz_cond_z", "xz_xz__cnn_cond_y")


def predictions(frozen_xz, frozen_cnn):
    xy = frozen_cnn.sum(2, keepdims=True, dtype=float)
    xz = frozen_xz.sum(1, keepdims=True, dtype=float)
    p_z_given_xy = frozen_xz / frozen_xz.sum(2, keepdims=True, dtype=float)
    p_y_given_xz = frozen_cnn / frozen_cnn.sum(1, keepdims=True, dtype=float)
    candidate = {MODELS[0]: xy * p_z_given_xy, MODELS[1]: xz * p_y_given_xz}
    np.testing.assert_allclose(candidate[MODELS[0]].sum(2, keepdims=True), xy, rtol=1e-11, atol=0.)
    np.testing.assert_allclose(candidate[MODELS[1]].sum(1, keepdims=True), xz, rtol=1e-11, atol=0.)
    for field in candidate.values():
        np.testing.assert_allclose(field.sum(dtype=float), 1., rtol=0., atol=2e-6)
    return {key: value.astype(np.float32) for key, value in candidate.items()}


def load_frozen(name):
    stat = json.loads((ROOT / name / "fit.json").read_text(encoding="utf-8"))
    folder = HERE / "cnn_fits" / name
    metadata = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
    expected = set(NAMES) - {name}
    if expected != set(stat["sources"]) or expected != set(metadata["sources"]) or name != metadata["target"]:
        raise ValueError("Invalid frozen branch provenance")
    nets = []
    for seed in SEEDS:
        state = torch.load(folder / f"{CNN}_{seed}.pt", map_location="cpu", weights_only=True)
        model = Residual().to(DEVICE).eval()
        model.load_state_dict(state["state"])
        nets.append((model, state["meta"]["scale"]))
    data = []
    for path, arm in ((ROOT / name, "xz_only"), (folder, CNN)):
        scores = pd.read_csv(path / "event_scores.csv", dtype={"event_id": str})
        data.append(scores[scores.model.eq(arm)].set_index(KEYS).sort_index())
    pd.testing.assert_index_equal(data[0].index, data[1].index)
    return stat, metadata, nets, data


@torch.inference_mode()
def replay(name):
    out = OUTPUT / name
    (out / "cases").mkdir(parents=True, exist_ok=True)
    face = Face(name)
    stat, cnn_meta, nets, (xz_score, cnn_score) = load_frozen(name)
    pooled = gate_predict(stat["models"]["stat_joint"], np.empty(0))[0].astype(np.float32)
    days = set(face.test_days[np.rint((len(face.test_days)-1)*np.array([.15,.50,.85])).astype(int)])
    previous = {"xz_only": xz_score, CNN: cnn_score}
    parts = []
    for day in face.test_days:
        obs = face.labels[day]
        if not len(obs) and day not in days:
            continue
        date = str(face.dates[day])
        history = face.issues[day]
        kern = face.raster_components(day)
        xz_fit = stat["models"]["xz_only"]
        xz_w = gate_predict(xz_fit, combine_features(history.features, "xz_only"))[0].astype(np.float32)
        xz = np.einsum("i,ijkl->jkl", xz_w, kern)
        baseline = np.einsum("i,ijkl->jkl", pooled, kern)
        raw = torch.as_tensor(np.log(baseline)[None], device=DEVICE)
        maps = tuple(torch.as_tensor(FieldData.inputs(SimpleNamespace(face=face), history, baseline, dims)[None], device=DEVICE)
                     for dims in DIMS[1:4])
        cnn = torch.stack([corrected(raw, net(maps, VARIANTS[CNN]), strength) for net, strength in nets]).mean(0)[0].cpu().numpy()
        models = {"xz_only": xz, CNN: cnn, **predictions(xz, cnn)}
        pos = face.cells[obs]
        if len(pos):
            rows = pd.DataFrame({"date": date, "event_id": face.ids[obs], "ix": pos[:,0], "iy": pos[:,1], "iz": pos[:,2]})
            key = rows.set_index(KEYS).index
            for arm, field in models.items():
                evidence = -np.log(event_values(field, pos))
                if arm in previous:
                    np.testing.assert_allclose(evidence, previous[arm].reindex(key)[list(METRICS)], atol=1.6e-5, rtol=0.)
                for method, identity in (
                        (MODELS[0], xz_score.xyz_nll - xz_score.xy_nll + cnn_score.xy_nll),
                        (MODELS[1], cnn_score.xyz_nll - cnn_score.xz_nll + xz_score.xz_nll)):
                    if arm == method:
                        np.testing.assert_allclose(evidence[:,0], identity.reindex(key), atol=2e-5, rtol=0.)
                hit = ranked_scores(field, np.ravel_multi_index(tuple(pos.T), face.shape))
                info = pd.DataFrame(evidence,columns=METRICS).assign(
                    model=arm, hit_1=hit<.01, hit_2p5=hit<.025, hit_5=hit<.05, hit_10=hit<.10)
                parts.append(pd.concat([rows, info],axis=1))
        if day in days:
            np.savez_compressed(out/"cases"/f"{date}.npz", date=date,
                                obs_xyz=face.xyz[obs], obs_id=face.ids[obs], past_xyz=face.xyz[history.rows],
                                **{f"edges_{k}":v for k,v in zip("xyz",face.edges,strict=True)}, **models)
    events = pd.concat(parts,ignore_index=True)
    summary = events.groupby("model")[list(METRICS)+["hit_1","hit_2p5","hit_5","hit_10"]].agg(
        {**dict.fromkeys(METRICS,"mean"), **dict.fromkeys(("hit_1","hit_2p5","hit_5","hit_10"),"sum")})
    events.to_csv(out/"event_scores.csv",index=False)
    summary.to_csv(out/"summary.csv")
    pairs = pd.DataFrame(score_pairs(name,events))
    pairs.to_csv(out/"paired.csv",index=False)
    json_dump(out/"replay.json", {"site":name,"sources":cnn_meta["sources"], "target_parameters_fit":False,
                                "scope":"Exploratory candidate specified after baseline comparisons; score only existing admitted days.",
                                "factorizations":{MODELS[0]:"CNN XY mass multiplied by XZ model Z|XY",
                                                  MODELS[1]:"XZ model XZ mass multiplied by CNN Y|XZ"},
                                "checks":["Same events/cells across both source predictions", "Exact preserved marginal",
                                          "Event XYZ NLL chain identity", "Five replayed original NLLs for both frozen models"]})
    print(pairs.query("metric=='xyz_nll'").round(5).to_string(index=False),flush=True)
    return pairs


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--targets",nargs="+",choices=NAMES,default=NAMES)
    args=parser.parse_args()
    torch.set_num_threads(2)
    pd.concat([replay(site) for site in args.targets],ignore_index=True).to_csv(OUTPUT/"paired.csv",index=False)


if __name__=="__main__":
    main()
