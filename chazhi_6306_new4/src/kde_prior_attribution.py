"""固定训练空间先验(alpha)×Z平滑四组合的精确稀疏归因。"""
import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d
from kde_borehole170 import axis_kernel,layer_fractions

METHODS={"prior1_z10":(1,2.),"prior0_z10":(0,2.),"prior1_z0":(1,0.),"prior0_z0":(0,0.)}

class PriorKDE:
    def __init__(self,data,records,layers,train_ids):
        self.data,self.records,self.layers=data,records,layers;self.shape=(4,len(data.z_edges)-1,len(data.y_edges)-1,len(data.x_edges)-1)
        self.th=np.diff(data.z_edges);self.volume=self.th[:,None,None]*data.areas[None];self.vp=self.volume/self.volume.sum();self.frac=layer_fractions(data.z_edges,layers);self.bg_layer=(self.volume[None]*self.frac[:,:,None,None]).sum((1,2,3))/self.volume.sum()
        self.kx=axis_kernel(self.shape[3],16);self.ky=axis_kernel(self.shape[2],16);self.train=np.zeros(self.shape,np.float64)
        for i in train_ids:
            for g,z,y,x,n,src in records[int(i)]:self.train[g,z,y,x]+=n/len(train_ids)
        self.cache={}
        for name,(alpha,sz) in METHODS.items():
            kz=axis_kernel(self.shape[1],sz);mass_factor=self.volume/125.;support=np.einsum('zs,yv,xu,zyx->svu',kz,self.ky,self.kx,mass_factor,optimize=True)
            # 完整长方体中XY积分可分离；仍由真实XY面积进入support。
            ztrans=np.einsum('zs,lz,z->sl',kz,self.frac,self.th/5.,optimize=True);xyw=np.einsum('yv,xu,yx->vu',self.ky,self.kx,data.areas/25.,optimize=True)
            train_s=gaussian_filter(self.train,sigma=(0,0,16,16),mode='constant',cval=0.,truncate=4.)
            if sz:train_s=gaussian_filter1d(train_s,sigma=sz,axis=1,mode='constant',cval=0.,truncate=4.)
            train_mass=train_s*mass_factor[None];train_den=train_mass.sum((1,2,3));train_layer=np.einsum('gzyx,lz->gl',train_mass,self.frac,optimize=True)
            self.cache[name]={"alpha":alpha,"sz":sz,"kz":kz,"support":support,"ztrans":ztrans,"xyw":xyw,"train_s":train_s,"train_den":train_den,"train_layer":train_layer}
    def history(self,i,g):return [e for j in range(max(0,int(i)-9),int(i)) for e in self.records[j] if e[0]==g]
    def components(self,i,g,name,mu=1.):
        c=self.cache[name];hist=self.history(i,g);recent_den=sum(n*c['support'][z,y,x] for _,z,y,x,n,_ in hist);train_den=c['alpha']*c['train_den'][g];den=recent_den+train_den
        recent_layer=np.zeros(15)
        for _,z,y,x,n,_ in hist:recent_layer+=n*c['ztrans'][z]*c['xyw'][y,x]
        train_layer=c['alpha']*c['train_layer'][g]
        if den<=0:return {"recent":np.zeros(15),"train":np.zeros(15),"background":mu*self.bg_layer,"layer":mu*self.bg_layer,"fallback":True,"den":0.}
        recent=mu*.99*recent_layer/den;train=mu*.99*train_layer/den;background=mu*.01*self.bg_layer
        return {"recent":recent,"train":train,"background":background,"layer":recent+train+background,"fallback":False,"den":den}
    def event_prob(self,i,g,z,y,x,name):
        c=self.cache[name];hist=self.history(i,g);raw=c['alpha']*c['train_s'][g,z,y,x]
        for _,zz,yy,xx,n,_ in hist:raw+=n*c['kz'][z,zz]*self.ky[y,yy]*self.kx[x,xx]
        den=sum(n*c['support'][zz,yy,xx] for _,zz,yy,xx,n,_ in hist)+c['alpha']*c['train_den'][g]
        p=self.vp[z,y,x] if den<=0 else .99*raw*(self.volume[z,y,x]/125.)/den+.01*self.vp[z,y,x]
        # XY边缘：直接按Z求和，避免忽略Z边界留存和末格厚度。
        rawxy=c['alpha']*(c['train_s'][g,:,y,x]*self.volume[:,y,x]/125.).sum()
        for _,zz,yy,xx,n,_ in hist:rawxy+=n*self.ky[y,yy]*self.kx[x,xx]*np.dot(c['kz'][:,zz],self.volume[:,y,x]/125.)
        pxy=self.vp[:,y,x].sum() if den<=0 else .99*rawxy/den+.01*self.vp[:,y,x].sum()
        return float(p),float(pxy),den<=0
    def dense(self,i,name):
        c=self.cache[name];v=c['alpha']*self.train.copy()
        for j in range(max(0,int(i)-9),int(i)):
            for g,z,y,x,n,src in self.records[j]:v[g,z,y,x]+=n
        s=gaussian_filter(v,sigma=(0,0,16,16),mode='constant',cval=0.,truncate=4.)
        if c['sz']:s=gaussian_filter1d(s,sigma=c['sz'],axis=1,mode='constant',cval=0.,truncate=4.)
        mass=s*(self.volume[None]/125.);out=np.empty_like(mass)
        for g in range(4):
            den=mass[g].sum();out[g]=self.vp if den<=0 else .99*mass[g]/den+.01*self.vp;out[g]/=out[g].sum()
        return out
    def direct_layers(self,p,mu):return mu*np.einsum('zyx,lz->l',p,self.frac,optimize=True)