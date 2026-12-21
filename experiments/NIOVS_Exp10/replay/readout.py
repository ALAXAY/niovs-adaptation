"""Standalone NumPy implementation of the fitted NIOVS readout for one decision."""
import numpy as np
import math

class NIOVS:
    @classmethod
    def from_npz(cls,path):
        with np.load(path,allow_pickle=False) as a:
            return cls(**{k:a[k] for k in a.files})
    def __init__(self,W,b,hp,tcols,mask,k1,csat,pos,cd):
        self.T=len(tcols)
        if list(tcols)!=list(range(self.T)) or self.T not in (1,4):raise ValueError('expected exp7 target layout')
        self.W,self.b=W,b
        self.bits=tuple(bool(x) for x in mask)
        D=22+self.T*(9+int(np.dot(mask,[2,3,5,3,3])))
        if W.shape!=(D,self.T) or b.shape!=(self.T,):raise ValueError('wrong readout shape')
        es,ec,g=hp
        d2=np.sum((pos[:,None,:]-pos[None,:,:])**2,axis=-1)
        self.K=np.exp(-d2/(2.*es**2))*np.exp(-(cd**2)/(2.*ec**2))
        np.fill_diagonal(self.K,0.)
        self.M=len(self.K)
        ages=np.arange(25,dtype=float)
        self.gamma=np.exp(-g*ages)
        self.age=np.log1p(ages)/math.log1p(24.)
        self.gate=np.exp(-float(k1)*ages)
        self.gate[24]=0.
        self.ic=1./max(float(csat),.5)
        h=np.arange(24)*(2.*math.pi/24.)
        self.clock=np.column_stack([np.sin(h),np.cos(h)])
        self.tod=np.broadcast_to(self.clock[:,None,:],(24,self.M,2))

    def __call__(self,buf):
        if buf.M!=self.M:raise ValueError('sensor count differs from fit')
        return self.predict_arrays(buf.arrays())

    def predict_arrays(self,a):
        T=self.T
        z=a['z_anchor'][0,:,:T]
        y=a['y_part'][0,:,:T]
        old=a['z_ell_at_sstar'][0,:,:,:T]
        s=a['s_star_p0'][0]
        age0=a['age_p0'][0].astype(np.intp)
        age1=a['age_p1'][0].astype(np.intp)
        k=a['k_avail_bin'][0,:,None]
        v=1.-k
        # Graph is evaluated only once, with the exact gate and normalization used by g_core.
        w=self.K*self.gamma[age0][None,:]
        w*=((s[None,:]>s[:,None])*a['has_ell_at_sstar'][0])
        row=w.sum(axis=1,keepdims=True)
        has=(row>1.e-9).astype(float)
        w=w/np.maximum(row,1.e-9)*has
        trans=np.einsum('ij,ijc->ic',w,z[None,:,:]-old)
        nb=w@z
        h=a['h_p0_bands'][0,:,:,:T].reshape(self.M,-1)
        weather=a['w_latest'][0]
        tod=self.tod[(int(a['bin_hours'][0])-3)%24]
        dt=tod-self.clock[np.maximum(s,0)%24]
        vz=v*z
        yn=k*y
        parts=[vz,h,k,self.age[age0,None],self.age[age1,None],tod,dt,weather,
               (weather-a['w_anchor'][0])*v,trans*v,nb*v,has*v,yn+v*(z+trans),yn]
        b0,b1,b2,b3,b4=self.bits
        if b0 or b1:e=self.gate[age0,None]
        if b0:parts.extend([e*vz,(1.-e)*vz])
        if b1:parts.extend([has*vz,(1.-has)*vz,has*e*vz])
        if b2:
            r=k*v;v2=v*v
            parts.extend([r*(y-z),r*(y-nb)*has,v2*z,v2*trans,v2*nb])
        if b3:
            delta=nb-z
            gate=has*v
            parts.extend([gate*delta,gate*np.tanh(delta*self.ic),gate*np.tanh(trans*self.ic)])
        if b4:
            parts.extend([np.tanh(z*self.ic)*v,np.tanh(nb*self.ic)*v,
                          np.sign(z)*np.log1p(np.abs(z)*self.ic)*v])
        return np.concatenate(parts,axis=1)@self.W+self.b

    def state_bytes(self):
        # tod is a view of clock.
        return sum(a.nbytes for k,a in vars(self).items() if isinstance(a,np.ndarray) and k!='tod')

