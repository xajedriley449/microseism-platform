from pathlib import Path
import numpy as np
import pandas as pd
LABELS={'coupled_base':'Coupled baseline','coupled_total':'Coupled + total energy','static':'Training static','recent10':'Recent 10 days','uniform':'Uniform'}

def plot(out,stages,metrics,grades,seeds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    folder=out/'figures';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for period in [s.name for s in stages]:
        tab=metrics[(metrics.period==period)&(metrics.scope=='full_calendar')]
        fig,axs=plt.subplots(1,3,figsize=(13,3.7))
        for j,band in enumerate(('band1','band2','band3')):
            for arm in LABELS:
                sub=tab[(tab.group==band)&(tab.arm==arm)]
                if sub.empty or arm=='energy_only':continue
                budgets=[.01,.025,.05,.1,.2]
                axs[j].plot(np.array(budgets)*100,[sub[f'event_coverage_{b:g}'].mean()*100 for b in budgets],marker='o',ms=3,label=LABELS[arm])
            axs[j].set(title=band,xlabel='XYZ physical volume budget (%)',ylabel='Event coverage (%)',ylim=(0,105))
            axs[j].grid(alpha=.2)
        axs[-1].legend(fontsize=7);fig.suptitle(period+' | Daily three-dimensional event coverage')
        fig.tight_layout();fig.savefig(folder/f'{period}_coverage.png',dpi=170);plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,4))
        sub=tab[tab.group=='ge1e3'].groupby('arm').energy_daily_MAE_J.agg(['mean','std']).reindex(LABELS)
        ax.bar(np.arange(len(sub)),sub['mean'],yerr=sub['std'].fillna(0),color='#3b6f91',capsize=3)
        ax.set_xticks(np.arange(len(sub)),[LABELS[x] for x in sub.index],rotation=25,ha='right')
        ax.set(title=period+' | E >= 1e3 J',ylabel='Daily total energy MAE (J)')
        fig.tight_layout();fig.savefig(folder/f'{period}_energy_error.png',dpi=170);plt.close(fig)
    # Predeclared case selection: every high-energy evaluation day, first fixed seed; no best-day selection.
    for stage in stages:
        high=stage.events[stage.events.day_index.isin(stage.evaluation)&(stage.events.band==2)]
        for target in sorted(high.day_index.unique()):
            pos=int(np.flatnonzero(stage.evaluation==target)[0]);actual_c,actual_e=stage.targets([target])
            maps=[]
            for arm in ('coupled_base','coupled_total'):
                with np.load(out/'predictions'/f'{stage.name}_{arm}_seed{seeds[0]}.npz') as f:
                    maps.append((LABELS[arm],f['energy'][pos,2].astype(float)))
            maps.append(('Observed high-band energy',actual_e[0,2]))
            projections=[lambda a:a.sum(0),lambda a:a.sum(1),lambda a:a.sum(2)]
            fig,axs=plt.subplots(3,3,figsize=(11,8))
            for row,(project,label) in enumerate(zip(projections,('XY','XZ','YZ'))):
                values=[project(m) for _,m in maps];vmax=max(max(float(a.max()),1) for a in values)
                positive=np.concatenate([a[a>0] for a in values]);vmin=max(float(np.quantile(positive,.1)) if len(positive) else 1,vmax*1e-6)
                for col,((name,_),a) in enumerate(zip(maps,values)):
                    ax=axs[row,col];im=ax.imshow(np.ma.masked_less_equal(a,0),origin='lower',aspect='auto',cmap='magma',norm=LogNorm(vmin=vmin,vmax=vmax))
                    ax.set_title(name if row==0 else '',fontsize=9);ax.set_ylabel(label+' grid index' if col==0 else '')
                    fig.colorbar(im,ax=ax,fraction=.046,pad=.03)
            fig.suptitle(f'{stage.name} {stage.dates[target]} | High-band energy projections (J), seed {seeds[0]}')
            fig.tight_layout();fig.savefig(folder/f'case_{stage.name}_{stage.dates[target]}.png',dpi=150);plt.close(fig)
