"""Blind inference on a frozen engineering packet. This entry point never loads a catalogue."""

from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from pooled_spatial_data import OUTPUT, SEEDS, read_json
from pooled_spatial_net import NativeGrid, engineering_inputs, load_networks, relative_density, tensor
from run_cold_start import ForecastGrid, MIX, MIX_WEIGHTS, NOMINAL, PLAN_ARMS, STATIC, mixed_mass, state_packet
from run_cold_start_auxiliary import frozen_geometry
from run_engineering_additive import FLOOR


class PureForecast:
    def __init__(self, archive, fit_dir, device, days=None):
        self.device = device
        with np.load(archive, allow_pickle=False) as data:
            if any(key.startswith(("event", "observed", "catalog")) for key in data.files):
                raise ValueError("Target event information is not an engineering input")
            self.site,self.geometry,self.grids,self.rates = frozen_geometry(data)
            ends,advance = data[f"{STATIC}_ends"],data[f"{STATIC}_advance"]
            self.grids[STATIC] = ForecastGrid(state_packet(self.site,ends,advance),ends,self.geometry)
            self.rates[STATIC] = data[f"{STATIC}_mean"]
            np.testing.assert_array_equal(MIX_WEIGHTS,data["mix_weights"])
            self.beta,self.launch = data["beta"],str(data["launch"])
            self.threshold_j = int(data["threshold_j"])
        files = [fit_dir/f"seed_{seed}.pt" for seed in SEEDS]
        for f in files:
            package = torch.load(f, map_location="cpu", weights_only=True)
            if package["held_out"]!=self.site.name or self.site.name in package["sources"]:
                raise ValueError("Cold forecast weights have the wrong target provenance")
        self.models = load_networks(files, device, history=False)
        self.layout = NativeGrid(self.site.edges)
        self.area = tensor(self.layout.node_weight,device)
        n = len(self.site.dates)
        self.days = np.arange(n) if days is None else np.asarray(days,dtype=int)
        self.index = {a:np.full(n,-1,dtype=int) for a in self.grids}
        self.representative = []
        seen = {}
        for arm,grid in self.grids.items():
            for day in self.days:
                key = grid.ends[day].tobytes()+grid.site.advance[day].tobytes()
                if key not in seen:
                    seen[key] = len(self.representative)
                    self.representative.append((arm,day))
                self.index[arm][day] = seen[key]
        self.node = np.empty((len(self.representative),len(SEEDS),*self.layout.shape),dtype=np.float32)
        self.mean = np.empty(self.node.shape[:2],dtype=float)
        self._compute()

    @torch.inference_mode()
    def _compute(self):
        for arm,grid in self.grids.items():
            records = [(i,d) for i,(model,d) in enumerate(self.representative) if model==arm]
            for start in range(0,len(records),16):
                ix,days = zip(*records[start:start+16])
                planes,context = engineering_inputs(grid,self.layout,days)
                x,h = tensor(planes,self.device),tensor(context,self.device)
                for j,(model,_) in enumerate(self.models):
                    logits,log_mu = model(x,h)
                    self.node[list(ix),j] = relative_density(logits,self.area).cpu().numpy()
                    self.mean[list(ix),j] = log_mu.exp().cpu().numpy()

    @lru_cache(maxsize=24)
    def at_state(self, index):
        arm,d = self.representative[index]
        stat = self.grids[arm].mass(self.beta, d)
        neural = self.layout.mass(self.node[index].mean(axis=0,dtype=float))
        return stat,neural

    def fields(self, day):
        fields = {"stat":{}, "cnn":{}}
        means = {"stat":{}, "cnn":{}}
        for arm in (STATIC,*PLAN_ARMS):
            index = self.index[arm][day]
            if index<0:
                raise ValueError("Requested an issue outside the generated day set")
            p_stat,p_cnn = self.at_state(index)
            fields["stat"][arm],fields["cnn"][arm] = p_stat,p_cnn
            means["stat"][arm],means["cnn"][arm] = float(self.rates[arm][day]),float(self.mean[index].mean())
        for kind in fields:
            mu = [means[kind][arm] for arm in PLAN_ARMS]
            fields[kind][MIX] = mixed_mass(fields[kind],mu)
            means[kind][MIX] = float(MIX_WEIGHTS @ mu)
        return fields,means

    def event_values(self, arm, day, cells):
        index = self.index[arm][day]
        indices,weights = self.layout.event_basis(cells)
        values = self.node[index].reshape(len(SEEDS),-1)[:,indices]
        density = (1-FLOOR)*(values*weights).sum(axis=-1)+FLOOR
        return density*self.layout.native_weight[tuple(cells.T)], self.mean[index]

    def all_daily_rates(self):
        return {arm:self.mean[self.index[arm][self.days]].mean(axis=1) for arm in (STATIC,*PLAN_ARMS)}

    def packet(self, day):
        fields,means = self.fields(day)
        packet = {"site":self.site.name, "date":str(self.site.dates[day]),"launch":self.launch,
                  "x_edges":self.site.edges[0],"y_edges":self.site.edges[1],"threshold_j":self.threshold_j,
                  "front_segments":self.grids[NOMINAL].ends[day:day+1],**self.geometry.overlays}
        for kind, arms in fields.items():
            for arm,p in arms.items():
                mu = means[kind][arm]
                if arm==MIX:
                    q = sum(w * -np.expm1(-means[kind][a]*arms[a]) for w,a in zip(MIX_WEIGHTS,PLAN_ARMS))
                    q_any = float(MIX_WEIGHTS @ [-np.expm1(-means[kind][a]) for a in PLAN_ARMS])
                else:
                    q,q_any = -np.expm1(-mu*p),-np.expm1(-mu)
                packet.update({f"{kind}_{arm}_p":p,f"{kind}_{arm}_mu":mu,
                               f"{kind}_{arm}_prob_any":q_any,f"{kind}_{arm}_prob_any_xy":q})
        return packet


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--fold",type=Path,required=True)
    parser.add_argument("--date",required=True)
    parser.add_argument("--destination",type=Path,required=True)
    args = parser.parse_args()
    with np.load(args.archive,allow_pickle=False) as a:
        found = np.flatnonzero(a["dates"]==args.date)
    if len(found)!=1:
        raise ValueError("Date outside the archived schedule")
    manifest = read_json(args.fold)
    forecaster = PureForecast(args.archive,OUTPUT/manifest["weights"],"cuda" if torch.cuda.is_available() else "cpu",days=found)
    args.destination.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.destination,**forecaster.packet(int(found[0])))


if __name__=="__main__":
    main()
