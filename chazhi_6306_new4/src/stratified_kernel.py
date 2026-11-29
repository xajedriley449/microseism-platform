"""保持每个源核域内质量的地层/规则边界感知Z核；float64纯统计实现。"""
from collections import defaultdict
import numpy as np
from kde_borehole170 import axis_kernel,layer_fractions

def interval_index(z,edges,tol=1e-10):
    """上闭下开（按降序地层边界等价）；最底界纳入最后区间。"""
    e=np.asarray(edges,float)
    if z<e[0]-tol or z>e[-1]+tol:raise ValueError(f"Z越界: {z}")
    return min(len(e)-2,max(0,int(np.searchsorted(e,z,side="right")-1)))

def canonical_layer_index(z,layers,tol=1e-9):
    """返回L06→L20的canonical索引，边界约定与assign_layer完全相同。"""
    for j,r in enumerate(layers):
        if z<=r['top_z_m']+tol and (z>r['bottom_z_m']+tol or j==len(layers)-1 and z>=r['bottom_z_m']-tol):return j
    raise ValueError(f"Z不属于170孔层序: {z}")

def integration_grid(z_edges,geologic_edges,regular_edges):
    edges=np.unique(np.r_[z_edges,geologic_edges,regular_edges]);edges.sort()
    a,b=edges[:-1],edges[1:];mid=(a+b)/2
    voxel=np.searchsorted(z_edges,mid,side="right")-1
    geo=np.searchsorted(geologic_edges,mid,side="right")-1
    reg=np.searchsorted(regular_edges,mid,side="right")-1
    if np.any(voxel<0) or np.any(voxel>=len(z_edges)-1):raise ValueError("积分子区间超出正式Z域")
    return {'edges':edges,'bottom':a,'top':b,'dz':b-a,'mid':mid,'voxel':voxel,'geo':geo,'regular':reg}

def adjusted_subinterval_mass(kz,z_edges,grid,source_voxel,source_group,target_groups,tau):
    base=kz[grid['voxel'],source_voxel]*grid['dz']/5.
    w=np.where(np.asarray(target_groups)==int(source_group),1.,float(tau));S=base.sum();B=np.dot(base,w)
    if not S>0 or not B>0:raise ValueError(f"无有效Z核质量: voxel={source_voxel}, group={source_group}, tau={tau}, S={S}, B={B}")
    out=base*w*S/B
    if abs(out.sum()-S)>1e-12:raise AssertionError("逐源Z核质量不守恒")
    return out

class StratifiedKDE:
    def __init__(self,data,records,layers,train_ids):
        self.data,self.layers=data,layers;self.nz=len(data.z_edges)-1;self.ny=len(data.y_edges)-1;self.nx=len(data.x_edges)-1
        self.kx=axis_kernel(self.nx,16);self.ky=axis_kernel(self.ny,16);self.kz=axis_kernel(self.nz,2)
        self.areas=np.asarray(data.areas,dtype=np.float64).copy();self.area_scale=self.areas/25.
        self.volume=np.diff(data.z_edges)[:,None,None]*np.broadcast_to(self.areas[None],(self.nz,self.ny,self.nx));self.vp=self.volume/self.volume.sum();self.frac=layer_fractions(data.z_edges,layers)
        if not np.allclose(self.areas,25.):raise ValueError("本有限实现只接受完整5m矩形XY域")
        # 积分网格按Z升序；grid geo=0..14对应L20..L06，canonical_geo显式映射为L06..L20。
        geo=np.array([data.z_edges[0]]+sorted({x['top_z_m'] for x in layers}|{x['bottom_z_m'] for x in layers})[1:-1]+[data.z_edges[-1]],float);assert len(geo)==16
        reg=np.linspace(data.z_edges[0],data.z_edges[-1],16);self.grid=integration_grid(data.z_edges,geo,reg);self.grid['canonical_geo']=14-self.grid['geo'];self.geo_edges,self.reg_edges=geo,reg
        # 保留原始事件Z所决定的层归属；不由体素格心替代。聚合键保留(g,z,source_group,y,x)。
        self.by_day=[]
        for evs in data.events:
            q=defaultdict(int)
            for g,z,y,x,n,row,xx,yy,zz,*_ in evs:q[(g,z,canonical_layer_index(zz,layers),interval_index(zz,reg),y,x)]+=n
            self.by_day.append([(*k,n) for k,n in q.items()])
        self.train=defaultdict(float)
        for i in map(int,train_ids):
            for g,z,sg,sr,y,x,n in self.by_day[i]:self.train[(g,z,sg,sr,y,x)]+=n/len(train_ids)
        self.train_by_g={g:[(z,sg,sr,y,x,w,'train') for (gg,z,sg,sr,y,x),w in self.train.items() if gg==g] for g in range(4)}
        self.zcache={};self.train_cache={}
        # 体素质量已在目标点乘area/25；完整矩形下XY域内核质量就是两轴离散核和。
        self.xmass=self.kx.sum(axis=0);self.ymass=self.ky.sum(axis=0)
    def zparts(self,scheme,tau,z,sg,sr):
        key=(scheme,float(tau),z,sg,sr)
        if key not in self.zcache:
            groups=self.grid['canonical_geo'] if scheme=='G' else self.grid['regular'];source=sg if scheme=='G' else sr
            sub=adjusted_subinterval_mass(self.kz,self.data.z_edges,self.grid,z,source,groups,tau);vox=np.bincount(self.grid['voxel'],weights=sub,minlength=self.nz);native=np.bincount(self.grid['canonical_geo'],weights=sub,minlength=15)
            self.zcache[key]=(sub,vox,native)
        return self.zcache[key]
    def sources(self,i,g):
        out=list(self.train_by_g[g])
        for j in range(max(0,int(i)-9),int(i)):
            out += [(z,sg,sr,y,x,n,'recent') for gg,z,sg,sr,y,x,n in self.by_day[j] if gg==g]
        return out
    def transformed_train(self,g,scheme,tau):
        """训练先验不随目标日变化；按候选一次变换并复用。"""
        key=(int(g),scheme,float(tau))
        if key not in self.train_cache:
            out=[]
            for z,sg,sr,y,x,w,role in self.train_by_g[g]:out.append((z,sg,sr,y,x,w,role,*self.zparts(scheme,tau,z,sg,sr)))
            self.train_cache[key]=out
        return self.train_cache[key]
    def transformed_sources(self,i,g,scheme,tau):
        out=list(self.transformed_train(g,scheme,tau))
        for j in range(max(0,int(i)-9),int(i)):
            for gg,z,sg,sr,y,x,n in self.by_day[j]:
                if gg==g:out.append((z,sg,sr,y,x,n,'recent',*self.zparts(scheme,tau,z,sg,sr)))
        return out
    def sparse_level(self,i,g,scheme,tau,targets):
        """仅在目标体素求概率；同时返回解析XY边缘、native/reconstructed层质量与来源。"""
        src=self.sources(i,g);den=0.;native=np.zeros(15);voxlayer=np.zeros(15);parts={x:np.zeros(15) for x in ('train','recent')};transfer={x:np.zeros((15,15)) for x in ('train','recent')};raw=np.zeros(len(targets));rawxy=np.zeros(len(targets))
        for z,sg,sr,y,x,w,role,sub,zv,nat in self.transformed_sources(i,g,scheme,tau):
            xyden=self.xmass[x]*self.ymass[y];den+=w*zv.sum()*xyden;v=w*nat*xyden;native+=v;parts[role]+=v;transfer[role][sg]+=v;voxlayer+=w*(self.frac@zv)*xyden
            for j,(tz,ty,tx) in enumerate(targets):raw[j]+=w*zv[tz]*self.ky[ty,y]*self.kx[tx,x]*self.area_scale[ty,tx];rawxy[j]+=w*zv.sum()*self.ky[ty,y]*self.kx[tx,x]*self.area_scale[ty,tx]
        bg=self.frac@self.vp.sum((1,2));idx=np.asarray(targets,dtype=int).reshape(-1,3)
        if den<=0:return self.vp[idx[:,0],idx[:,1],idx[:,2]],self.vp[:,idx[:,1],idx[:,2]].sum(0),bg,bg,{'train':np.zeros(15),'recent':np.zeros(15),'background':bg,'transfer':transfer},True
        p=.99*raw/den+.01*self.vp[idx[:,0],idx[:,1],idx[:,2]];px=.99*rawxy/den+.01*self.vp[:,idx[:,1],idx[:,2]].sum(0);native=.99*native/den+.01*bg;recon=.99*voxlayer/den+.01*bg;parts={k:.99*v/den for k,v in parts.items()};parts['background']=.01*bg
        parts['transfer']={k:.99*v/den for k,v in transfer.items()};return p,px,native,recon,parts,False
    def projections(self,i,g,scheme,tau):
        """直接生成XZ/YZ概率投影；不构造完整XYZ。"""
        xz=np.zeros((self.nz,self.nx));yz=np.zeros((self.nz,self.ny));den=0.
        for z,sg,sr,y,x,w,role,sub,zv,nat in self.transformed_sources(i,g,scheme,tau):
            xm=self.kx[:,x];ym=self.ky[:,y];d=w*zv.sum()*self.xmass[x]*self.ymass[y];den+=d;xz+=w*zv[:,None]*xm[None]*self.ymass[y];yz+=w*zv[:,None]*ym[None]*self.xmass[x]
        bgxz=self.vp.sum(1);bgyz=self.vp.sum(2)
        if den<=0:return bgxz,bgyz
        return .99*xz/den+.01*bgxz,.99*yz/den+.01*bgyz
    def level(self,i,g,scheme='G',tau=1.):
        raw=np.zeros((self.nz,self.ny,self.nx));native=np.zeros(15);source_native={x:np.zeros(15) for x in ('train','recent')};den=0.
        for z,sg,sr,y,x,w,role,sub,zv,nat in self.transformed_sources(i,g,scheme,tau):
            xy=np.outer(self.ky[:,y],self.kx[:,x]);mass=zv[:,None,None]*xy[None]*self.area_scale[None];raw+=w*mass;v=w*nat*self.xmass[x]*self.ymass[y];native+=v;source_native[role]+=v;den+=mass.sum()*w
        if den<=0:return self.vp.copy(),self.frac@self.vp.sum((1,2)),self.frac@self.vp.sum((1,2)),{'train':np.zeros(15),'recent':np.zeros(15),'background':self.frac@self.vp.sum((1,2))},True
        p=.99*raw/den+.01*self.vp;p/=p.sum();native=.99*native/den+.01*(self.frac@self.vp.sum((1,2)));recon=self.frac@p.sum((1,2));parts={k:.99*v/den for k,v in source_native.items()};parts['background']=.01*(self.frac@self.vp.sum((1,2)))
        return p,native,recon,parts,False
    def predict(self,i,scheme,tau):
        q=[self.level(i,g,scheme,tau) for g in range(4)];return np.stack([x[0] for x in q]),np.stack([x[1] for x in q]),np.stack([x[2] for x in q]),[{**x[3],'fallback':x[4]} for x in q]

def soft_label(data,i,layers,scheme,tau,kernel):
    """目标日事件自身构造标签：无历史、训练先验或背景；每条事件核全域归一1。"""
    p=np.zeros((4,kernel.nz,kernel.ny,kernel.nx));native=np.zeros((4,15));counts=np.zeros(4,int)
    for g,z,y,x,n,row,xx,yy,zz,*_ in data.events[i]:
        sg=canonical_layer_index(zz,layers);sr=interval_index(zz,kernel.reg_edges);sub,zv,nat=kernel.zparts(scheme,tau,z,sg,sr);mass=zv[:,None,None]*np.outer(kernel.ky[:,y],kernel.kx[:,x])[None]*kernel.area_scale[None];mass/=mass.sum();p[g]+=n*mass;native[g]+=n*nat/nat.sum();counts[g]+=n
    return p,native,counts