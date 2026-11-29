"""Paired scalar-count comparison using a frozen spatial ConvLSTM and 1D models."""
import csv
import json
from datetime import timedelta
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, PoissonRegressor
from sklearn.ensemble import RandomForestRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataset import START, CATALOG, GRID, daily_counts, chronological_split
from compare import fit_rate, write_csv

ROOT=Path(__file__).resolve().parent

def score(y,p):
    return dict(mae=float(np.mean(abs(y-p))),count_nll=float(np.mean(p-y*np.log(p))),
                brier=float(np.mean((-np.expm1(-p)-(y>0))**2)),expected_total=float(p.sum()))

def main():
    torch.set_num_threads(2)
    daily,*_=daily_counts(CATALOG,GRID)
    counts=daily.sum((1,2)).astype(float)
    splits=chronological_split()
    tr,va,te=[np.array(splits[k]) for k in ("train","validation","test")]
    energy=np.zeros((181,2))
    with CATALOG.open(encoding="utf-8-sig") as f:
        from datetime import date
        for r in csv.DictReader(f):
            i=(date.fromisoformat(r["source_day"])-START).days
            e=float(r["energy_j"])
            energy[i,0]+=e
            energy[i,1]=max(energy[i,1],e)
    physical=np.column_stack([counts,np.log1p(energy)])
    features=np.zeros((181,27))
    for i in range(9,181):
        features[i]=physical[i-9:i].ravel()
    advance=np.zeros(181)
    with (ROOT/"data/actual_advance_2022H1.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            advance[(date.fromisoformat(r["target_day"])-START).days]=float(r["actual_advance_m"])
    recent=np.r_[0,np.convolve(counts,np.ones(3),"full")[:180]]/3
    base=np.nan_to_num(np.load(ROOT/"data/baseline_rates.npy"))
    predictions={}
    selection={}
    for mining in (False,True):
        tag="with_advance" if mining else "without_advance"
        extras=[advance] if mining else []
        for name,columns in (
            ("Mean_Poisson",[np.ones(181)]),
            ("Recent_Poisson",[np.ones(181),recent]),
            ("ConvLSTM_frozen_head",[base,recent]),
        ):
            design=np.column_stack(columns+extras)
            p,w=fit_rate(design,counts,tr)
            predictions[name,tag]=np.maximum(p,1e-8)
            selection[name+"_"+tag]={"coefficients":w}
        X=np.column_stack([features,*extras])
        candidates={
            "Ridge":[make_pipeline(StandardScaler(),Ridge(alpha=a)) for a in (1,10,100)],
            "Poisson":[make_pipeline(StandardScaler(),PoissonRegressor(alpha=a,max_iter=2000)) for a in (0.1,1,10)],
            "RandomForest":[RandomForestRegressor(n_estimators=200,min_samples_leaf=n,random_state=42,n_jobs=2) for n in (2,5,10)]
        }
        for name,models in candidates.items():
            best=(float("inf"),None,None)
            for j,m in enumerate(models):
                m.fit(X[tr],counts[tr])
                p=np.maximum(m.predict(X),1e-6)
                loss=score(counts[va],p[va])["count_nll"]
                if loss<best[0]:best=(loss,p,j)
            predictions[name,tag]=best[1]
            selection[name+"_"+tag]={"validation_nll":best[0],"candidate_index":best[2]}
        # A sequence model operating only on daily physical parameters.
        mean=physical[:tr[-1]+1].mean(0)
        std=physical[:tr[-1]+1].std(0)
        sequences=np.array([(physical[max(0,i-9):i]-mean)/np.maximum(std,1) for i in range(9,181)])
        torch.manual_seed(42)
        lstm=nn.LSTM(3,8,batch_first=True)
        head=nn.Linear(8+int(mining),1)
        optimizer=torch.optim.Adam(list(lstm.parameters())+list(head.parameters()),lr=.01)
        sequence=torch.tensor(sequences,dtype=torch.float32)
        target=torch.tensor(counts[9:],dtype=torch.float32)
        a=torch.tensor(advance[9:,None],dtype=torch.float32)
        best_loss=float("inf")
        best_pred=None
        for epoch in range(200):
            hidden=lstm(sequence)[0][:,-1]
            h=torch.cat([hidden,a],1) if mining else hidden
            rate=nn.functional.softplus(head(h)).squeeze()+1e-6
            loss=(rate[tr-9]-target[tr-9]*rate[tr-9].log()).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                hidden=lstm(sequence)[0][:,-1]
                h=torch.cat([hidden,a],1) if mining else hidden
                p=(nn.functional.softplus(head(h)).squeeze()+1e-6).numpy()
            v=score(counts[va],p[va-9])["count_nll"]
            if v<best_loss:
                best_loss=v
                best_pred=np.r_[np.zeros(9),p.copy()]
                best_epoch=epoch+1
        predictions["LSTM_1D",tag]=best_pred
        selection["LSTM_1D_"+tag]={"epoch":best_epoch,"validation_nll":best_loss}
    predictions["Rolling3_fixed","without_advance"]=(recent*3+counts[tr].mean())/4
    predictions["ConvLSTM_original","without_advance"]=np.maximum(base,1e-8)
    out=ROOT/"results"
    out.mkdir(exist_ok=True)
    metrics=[]
    rows=[]
    for (name,tag),p in predictions.items():
        for split,ix in splits.items():
            ix=np.array(ix)
            metrics.append(dict(model=name,variant=tag,split=split,**score(counts[ix],p[ix])))
        for i in te:
            rows.append(dict(model=name,variant=tag,date=(START+timedelta(days=int(i))).isoformat(),
                             observed=counts[i],predicted=p[i],advance=advance[i]))
    write_csv(out/"metrics.csv",metrics)
    write_csv(out/"test_daily.csv",rows)
    (out/"selection.json").write_text(json.dumps(selection,indent=2))
    dates=[START+timedelta(days=int(i)) for i in te]
    names=sorted(set(n for n,t in predictions))
    fig,axes=plt.subplots(5,2,figsize=(15,16),sharex=True,sharey=True,layout="constrained")
    for name,axis in zip(names,axes.flat):
        axis.plot(dates,counts[te],color="black",marker="o",ms=3,label="Observed")
        for tag,color in (("without_advance","#2676aa"),("with_advance","#d26927")):
            if (name,tag) in predictions:
                axis.plot(dates,predictions[name,tag][te],color=color,label=tag.replace("_"," "))
        axis.set_title(name)
        axis.tick_params(axis="x",rotation=35)
        axis.grid(alpha=.2)
        small,ax=plt.subplots(figsize=(10,4),layout="constrained")
        for line in axis.lines:
            ax.plot(line.get_xdata(),line.get_ydata(),label=line.get_label(),color=line.get_color())
        ax.set_title(name+" | target-day actual advance as known plan")
        ax.set_ylabel("Events / day")
        ax.legend()
        small.savefig(out/(name+".png"),dpi=160)
        plt.close(small)
    axes.flat[-1].set_visible(False)
    axes[0,0].legend(fontsize=8)
    fig.savefig(out/"all_models.png",dpi=150)
    for r in metrics:
        if r["split"]=="test":print(r)
if __name__=="__main__":
    main()
