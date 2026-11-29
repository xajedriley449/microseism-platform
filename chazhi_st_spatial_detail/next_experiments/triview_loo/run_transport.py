"""Held-donor test of advancing the older event centres with known front motion."""

import numpy as np

from run_anisotropic import HERE, ProfileFace, main
import run_loo as core


# Axis bandwidths, recency and band weights as in the sibling study, followed by
# the engineering-derived fraction of movement applied to old events.
SHIFTED=(
    (28.,16.,8.,5.,.15,.025,.65),
    (45.,22.,10.,4.,.30,.025,.65),
    (72.,26.,15.,5.,.40,.025,.65),
    (30.,22.,9.,5.,.15,.025,1.),
    (53.,32.,12.,4.,.30,.025,1.),
    (82.,32.,15.,5.,.20,.025,1.),
    (38.,22.,8.,4.,.6,.025,1.),
    (63.,27.,12.,5.,.85,.025,1.),
    (34.,22.,9.,5.,.15,.025,1.5),
    (67.,35.,14.,5.,.35,.025,1.5),
)


class TransportFace(ProfileFace):
    def __init__(self,name):
        with np.load(HERE/"inputs"/f"{name}.npz",allow_pickle=False) as a:
            self.front=np.where(a["front_known"],a["front_x"],np.nan)
        super().__init__(name)

    def component_cells(self,day,info,params):
        old=super().component_cells(day,info,params)
        if len(params)<7 or not len(old) or not np.isfinite(self.front[day]):
            return old
        d=self.front[day]-self.front[self.day[info.rows]]
        known=np.isfinite(d)
        progress=np.where(known,d.clip(0,90),0.)
        shifts=params[6]*progress
        x=self.xyz[info.rows,0]+shifts
        moved=old.copy()
        moved[:,0]=(np.searchsorted(self.edges[0],x,side="right")-1).clip(0,self.shape[0]-1)
        return moved

    def features(self,day,rows,bands,lags):
        values=list(super().features(day,rows,bands,lags))
        front=self.front[day]
        if len(rows) and np.isfinite(front):
            delta=front-self.front[self.day[rows]]
            use=np.isfinite(delta)
            advance=float(np.median(delta[use].clip(0,90))) if use.any() else 0.
            ahead=float(np.mean(self.xyz[rows,0]>front))
            near=float(np.mean(np.abs(self.xyz[rows,0]-front)<100))
            summary=[advance/30.,float(use.mean()),ahead,near]
        else:
            summary=[0.,0.,0.,0.]
        values[0]=np.r_[values[0],summary]
        return tuple(values)


if __name__=="__main__":
    main(TransportFace,SHIFTED,HERE/"transported",
         "Add 10 kernels that translate historical event X by a fixed fraction of already available front displacement. Fit only on donors. Cap shifts from input geometry.")
