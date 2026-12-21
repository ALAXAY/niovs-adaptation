"""Reuse historical rows for identical anchor hours. The output dictionary
must match Strict24.arrays() element for element, including all 4 channels."""
from common import Strict24,np
class Grouped24(Strict24):
    def arrays(self):
        """One decision. bin_ratio is a retrospective scoring mask, deliberately absent."""
        if self.closed!=self.clock or self.clock<=0:raise ValueError('close a positive deadline first')
        T,M,L=self.clock,self.M,self.L
        col=self.pos
        avail=self.a>=0
        # n>0 implies arrival, even when other features of a packet were missing.
        valid=self.n[:,:,:,0]>0
        ss=np.where(valid,self._hour[:,None,None],-1).max(axis=0)
        s0=ss[:,0];s1=ss[:,1]
        ages=np.where(ss>=0,T-1-ss,L).astype(np.float64)
        b=(T+self._seq[-min(T,6):])%L
        k=avail[b,:,0].mean(axis=0)
        a=self.rem[b]
        part=a[:,:,:4].sum(0)/np.maximum(a[:,:,4:].sum(0),1.)
        # Empty channels must return precisely zero, even after many decays.
        den=self.acc[:,:,4:]
        h=np.where(den>1e-9,self.acc[:,:,:4]/(np.maximum(den,0.)+1e-4),0.)
        t=s0[:,None]-self._lag3
        j=t%L
        ok=(t>=max(0,T-L))&valid[j,col[:,None],0]
        v=self.rem[j,col[:,None]]*ok[:,:,None]
        an=v[:,:,:4].sum(1)/np.maximum(v[:,:,4:].sum(1),1.)
        an=np.where((s0>=0)[:,None],an,h[:,-1])
        def weather(s,offsets,by_first):
            t=s[:,None]-offsets
            j=t%L
            valid1=valid[:,:,1] if by_first else avail[:,:,1]
            ok=((s>=0)[:,None]&(t>=max(T-L,0))&(t<T)&valid1[j,col[:,None]])
            v=self.z[j,col[:,None],1,:]*ok[:,:,None]
            return v.sum(1)/np.maximum(ok.sum(1)[:,None],1)
        wa=weather(s0,self._lag5,False);wl=weather(s1,self._lag3,True)
        # Every target station with the same local anchor hour has the same
        # donor history vector. At most 24 distinct hours plus a missing code.
        unique,inverse=np.unique(s0,return_inverse=True)
        t=unique[:,None]-self._lagN
        ok=(unique>=0)[:,None]&(t>=max(T-L,0))&(t<T)
        v=(self.rem[t%L]*ok[:,:,None,None]).sum(1)
        old=v[:,:,:4]/np.maximum(v[:,:,4:],1.)
        has=(v[:,:,4]>0).astype(float)
        old=old[inverse]
        has=has[inverse]
        return dict(y_part=part[None],k_avail_bin=k[None],z_anchor=an[None],
                    age_p0=ages[None,:,0],s_star_p0=s0[None].astype(np.int32),
                    w_anchor=wa[None],w_latest=wl[None],age_p1=ages[None,:,1],
                    h_p0_bands=h[None],z_ell_at_sstar=old[None],
                    has_ell_at_sstar=has[None],bin_hours=np.asarray([T],dtype=np.int32))

