"""Score at native coordinates, using the same ties and calendar blocks as earlier experiments."""

from collections import defaultdict
from math import ceil, lgamma

import numpy as np
import pandas as pd

from pooled_spatial_data import CNN, FUSED, POOL, STAT, TWO
from run_engineering_additive import SpatialGrid  # installs the research project import paths
from evaluate import (AREA_BUDGETS, BLOCK_LENGTH, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED,
                      area_before_each_event, compare, poisson_row)
from fixed_protocol import primary_event_mask
from report_plots import morphology


class Observations:
    """Holdout-only targets; constructed by scoring, never passed to blind inference."""
    def __init__(self, site):
        keep = primary_event_mask(site)
        self.days = site.event_day[keep]
        self.cells = site.event_cells[keep, :2]
        self.xy = site.event_xy[keep]
        self.ids = site.event_id[keep]

    def at(self, day):
        pick = self.days == day
        return self.cells[pick], self.ids[pick]


class ScoreBook:
    def __init__(self, name, edges, out):
        self.name, self.edges, self.out = name, edges[:2], out
        self.area = np.multiply.outer(*(np.diff(v) for v in self.edges))
        self.flat_area = self.area.T.ravel()
        self.total_area = self.flat_area.sum()
        self.days, self.events, self.morph, self.seeds = [], [], [], []
        self.out.mkdir(parents=True, exist_ok=True)
        self.blocks = ResidualMaps(self.edges)

    def score(self, model, date, mass, mu, cells, ids, *, availability="", front=False, phase="",
              residual=False, morphological=False, exact=None):
        values = np.asarray(mass, dtype=float).T.ravel()
        total = values.sum()
        if mass.shape != self.area.shape or not np.isclose(total, 1., rtol=0., atol=2e-5) or np.any(~np.isfinite(values) | (values <= 0)):
            raise ValueError(f"Invalid field {model} on {date}")
        n = len(cells)
        ranks = np.empty(0)
        nll = np.empty(0)
        factorial = 0.
        if n:
            indices = np.ravel_multi_index((cells[:,1], cells[:,0]), self.area.shape[::-1])
            values /= total
            ranks, repeats = area_before_each_event(values / self.flat_area, self.flat_area, indices)
            nll = -np.log(values[indices])
            factorial = sum(lgamma(int(r)+1) for r in repeats)
            for i in range(n):
                self.events.append({"date":date, "model":model, "event_id":ids[i], "ix":cells[i,0], "iy":cells[i,1],
                                    "mass_nll":nll[i], "area_through_m2":ranks[i]+self.flat_area[indices[i]],
                                    **{k:int(ranks[i] < f*self.total_area) for k,f in AREA_BUDGETS.items()}})
        row = {"date":date, "model":model, "availability":availability, "front":front, "phase":phase,
               "events":n, "spatial_nll_sum":float(nll.sum()), **poisson_row(mu, n, float(nll.sum()), factorial)}
        if exact is not None:
            row.update(exact)
        self.days.append(row)
        if residual:
            self.blocks.add(model, mass, mu, cells)
        if morphological:
            self.morph.append({"date":date,"model":model,**morphology(mass, *self.edges)})

    def seed(self, model, seed, date, mass, mu, cells, availability):
        if len(cells):
            nll = -np.log(mass[tuple(cells.T)].astype(float) / mass.sum(dtype=float)).sum()
        else:
            nll = 0.
        count = poisson_row(mu, len(cells), nll, 0)
        self.seeds.append({"model":model,"seed":seed,"date":date,"availability":availability,"events":len(cells),
                           "spatial_nll_sum":nll,"count_nll":count["count_nll"],"brier":count["count_brier"]})

    def finish(self, mode):
        daily = pd.DataFrame(self.days)
        events = pd.DataFrame(self.events)
        summaries, pairs, reliability = [], [], []
        if daily.duplicated(["date","model"]).any() or events.duplicated(["date","model","event_id"]).any():
            raise ValueError("Duplicate scored case or event")
        data = {"all_eligible":daily}
        if mode == "rolling":
            for label in ("full", "partial", "none"):
                data[label] = daily.loc[daily.availability.eq(label)]
            primary = [STAT, POOL, TWO, CNN, FUSED]
            comparisons = [(STAT, POOL), (POOL, TWO), (STAT, CNN), (POOL, FUSED), (TWO, FUSED), (CNN, FUSED),
                           (CNN, "cnn_last1"), (CNN, "cnn_last3"), ("cnn_last1","cnn_last3"), ("cnn_last3",FUSED),
                           ("cnn_older4",FUSED), (FUSED,"cnn_rollout")]
        else:
            data["matched_front"] = daily.loc[daily.front]
            primary = [f"{model}_{plan}" for model in ("stat","cnn") for plan in ("static_layout","plan_nominal","plan_mix")]
            comparisons = [(f"stat_{a}",f"cnn_{a}") for a in ("static_layout","plan_nominal","plan_mix","plan_slow","plan_fast","plan_stop")]
            comparisons += [(f"{a}_plan_nominal",f"{a}_plan_mix") for a in ("stat","cnn")]
        for cohort, frame in data.items():
            if not len(frame):
                continue
            arm_days, arm_events = {}, {}
            for model,g in frame.groupby("model", sort=False):
                if mode=="rolling" and cohort!="full" and model in ("cnn_last1","cnn_last3","cnn_older4","cnn_none"):
                    continue
                g = g.sort_values("date").reset_index(drop=True)
                e = events.loc[events.model.eq(model) & events.date.isin(g.date)].sort_values(["date","event_id","ix","iy"]).reset_index(drop=True)
                arm_days[model], arm_events[model] = g,e
                area80 = np.sort(e.area_through_m2)[ceil(.8*len(e))-1] if len(e) else np.nan
                row = {"site":self.name,"cohort":cohort,"model":model,"days":len(g),"events":len(e),"positive_days":int((g.events > 0).sum()),
                       "mass_nll":e.mass_nll.mean(),"area80_pct":100*area80/self.total_area,"expected_events":g.expected_count.sum(),
                       **{k:int(e[k].sum()) for k in AREA_BUDGETS},
                       **{k:g[k].mean() for k in ("count_nll","count_brier","count_mae","joint_nll")}}
                summaries.append(row)
                if cohort == "all_eligible" and model in primary:
                    for bin_ix in range(10):
                        use = np.minimum((10*g.prob_any).astype(int),9).eq(bin_ix)
                        if use.any():
                            reliability.append({"site":self.name,"model":model,"bin_left":bin_ix/10,"days":int(use.sum()),
                                                "mean_forecast":g.prob_any[use].mean(),"observed_any":(g.events[use]>0).mean()})
            for a,b in comparisons:
                if a not in arm_days or b not in arm_days:
                    continue
                da,db,ea,eb = arm_days[a],arm_days[b],arm_events[a],arm_events[b]
                if not da.date.equals(db.date):
                    continue
                if not da.events.equals(db.events) or not ea[["date","event_id","ix","iy"]].equals(eb[["date","event_id","ix","iy"]]):
                    raise ValueError("Unmatched target observations")
                origin = pd.Timestamp(da.date.iloc[0])
                blocks = (pd.to_datetime(da.date)-origin).dt.days.to_numpy()//BLOCK_LENGTH
                nblock = int(blocks.max())+1
                sample = np.random.default_rng(BOOTSTRAP_SEED).integers(nblock, size=(BOOTSTRAP_DRAWS,nblock))
                ebk = (pd.to_datetime(ea.date)-origin).dt.days.to_numpy(dtype=int)//BLOCK_LENGTH
                for k in ("mass_nll","hit_5","count_nll","count_brier","joint_nll"):
                    spatial = k in ("mass_nll","hit_5")
                    if spatial and not len(ea):
                        continue
                    x,y,block = (ea,eb,ebk) if spatial else (da,db,blocks)
                    pairs.append({"site":self.name, "cohort":cohort, **compare(a,b,k,x[k],y[k],block,sample,min_records=10 if spatial else 1)})
        daily.to_csv(self.out/"daily_scores.csv",index=False)
        events.to_csv(self.out/"event_scores.csv",index=False)
        for filename, rows in (("summary",summaries),("paired_14d",pairs),("reliability",reliability),("morphology",self.morph)):
            pd.DataFrame(rows).to_csv(self.out/f"{filename}.csv",index=False)
        seeds = pd.DataFrame(self.seeds)
        seed_summary = []
        for group, g in [("all_eligible",seeds),("full",seeds.loc[seeds.availability.eq("full")])]:
            for (arm,seed),f in g.groupby(["model","seed"]):
                seed_summary.append({"site":self.name,"cohort":group,"model":arm,"seed":seed,"days":len(f),"events":f.events.sum(),
                                     "mass_nll":f.spatial_nll_sum.sum()/f.events.sum() if f.events.sum() else np.nan,
                                     "count_nll":f.count_nll.mean(),"count_brier":f.brier.mean()})
        pd.DataFrame(seed_summary).to_csv(self.out/"seed_scores.csv",index=False)
        self.blocks.save(self.out/"multiscale_residuals.npz")
        self.blocks.table(self.name).to_csv(self.out/"residual_scores.csv",index=False)
        return pd.DataFrame(summaries)


class ResidualMaps:
    def __init__(self, edges):
        self.grids = {}
        for scale in (50,150):
            centers = [(a[1:]+a[:-1])/2 for a in edges]
            idx = [np.floor((c-a[0])/scale+1e-9).astype(int) for c,a in zip(centers,edges)]
            cuts = [np.r_[0,np.flatnonzero(np.diff(v))+1] for v in idx]
            bedges = [np.r_[a[c],a[-1]] for a,c in zip(edges,cuts)]
            shape = tuple(len(v) for v in cuts)
            self.grids[scale] = (idx,cuts,bedges,defaultdict(lambda shape=shape: np.zeros((3,*shape))))

    def add(self, model, mass, mu, cells):
        for idx,cuts,_,storage in self.grids.values():
            arrays = storage[model]
            coarse = np.add.reduceat(np.add.reduceat(mass,cuts[0],axis=0,dtype=float),cuts[1],axis=1)
            if len(cells):
                np.add.at(arrays[0], (idx[0][cells[:,0]],idx[1][cells[:,1]]), 1)
            arrays[1] += coarse*mu
            arrays[2] += coarse*len(cells)

    def save(self, path):
        archive = {}
        for scale, (_,_,edges,storage) in self.grids.items():
            archive.update({f"x_{scale}":edges[0],f"y_{scale}":edges[1]})
            for model, values in storage.items():
                archive[f"{model}_{scale}"] = values
        np.savez_compressed(path, **archive)

    def table(self, site):
        rows = []
        for scale, (_,_,_,storage) in self.grids.items():
            for model,(obs,mean,conditional) in storage.items():
                rows.append({"site":site,"model":model,"scale_m":scale,"events":int(obs.sum()),"expected":mean.sum(),
                             "absolute_residual_l1":np.abs(obs-mean).sum(),
                             "conditional_total_variation":np.abs(obs-conditional).sum()/(2*max(obs.sum(),1))})
        return pd.DataFrame(rows)
