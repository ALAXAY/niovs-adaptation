"""Finite, causal, per-channel exponential memory for the original strict24 estimator.

The estimator never receives a history array, a future arrival time, target or
an evaluation mask. T is the EXCLUSIVE integer deadline (arrival a < T).
Packet p0 has 6 normalized features and p1 has 7, padded here to 7. Missing
measurements are represented by a false mask. Even an empty p0 packet is an
arrival in exp7. Predict only at forward-moving deadlines.
"""
from __future__ import annotations
from typing import NamedTuple
import numpy as np


class Packets(NamedTuple):
    s: np.ndarray       # measurement times, int
    m: np.ndarray       # zero-based sensor
    p: np.ndarray       # 0 or 1
    a: np.ndarray       # arrival times, int
    z: np.ndarray       # [P, 7], standardized
    mask: np.ndarray    # [P, 7], binary

    def cut(self,i,j):
        return Packets(*(v[i:j] for v in self))


class Window:
    """24-hour circular packet storage. Methods are for a single serial consumer."""
    L=24
    def __init__(self,stations):
        self.M=int(stations)
        if self.M<1: raise ValueError('nonpositive station count')
        L,M=self.L,self.M
        self.pos=np.arange(M)
        self.ord=np.arange(L)
        self.clock=0      # state expressed at clock - 1
        self.closed=0     # all deadlines <= closed have been emitted
        self.a=np.full((L,M,2),-1,dtype=np.int64)
        self.z=np.zeros((L,M,2,7),dtype=np.float64)
        self.n=np.zeros_like(self.z,dtype=np.int32)
        self._hour=np.full(L,-1,dtype=np.int64)
        self._seq=np.arange(-L,0)

    def state_bytes(self):
        """Payload size, excludes Python object overhead, temporary arrays and model."""
        return sum(v.nbytes for v in vars(self).values() if isinstance(v,np.ndarray))

    def _advance(self,T):
        dt=T-self.clock
        if dt<0: raise ValueError('backwards clock')
        if dt==0: return
        if dt==1:
            j=self.clock%self.L
            self._step(j)
            self.a[j]=-1;self.z[j]=0;self.n[j]=0
            self._hour[j]=self.clock
        elif dt>=self.L:
            self._reset()
            self.a.fill(-1);self.z.fill(0);self.n.fill(0)
            self._hour[:]=T-self.L+((self.ord-T)%self.L)
        else:
            j=self.ord[:dt]
            slots=(self.clock+j)%self.L
            self._expire(dt,slots)
            self.a[slots]=-1;self.z[slots]=0;self.n[slots]=0
            self._hour[slots]=self.clock+j
        self.clock=T

    def _step(self,j):pass
    def _expire(self,dt,slots):pass
    def _accept0(self,j,m,age,z,k):pass

    def push_packet(self,s,m,p,a,z,k):
        """Fast path for a validated, complete, unique exp7 packet.
        Precondition: 7 normalized values (zeros at missing positions), binary
        mask, integral header and monotone arrival. Use push() for fragments.
        """
        if a<self.closed or a+1<self.clock or s>a or s<0:
            raise ValueError('out-of-order arrival or future sample')
        if a+1>self.clock:self._advance(a+1)
        age=a-s
        if age>=self.L:return False
        j=s%self.L
        if self.a[j,m,p]!=-1: raise ValueError('duplicate packet')
        self.a[j,m,p]=a
        self.z[j,m,p]=z
        self.n[j,m,p]=k
        if p==0:self._accept0(j,m,age,z,k)
        return True

    def _reset(self):pass
    def _batch_add(self,s,m,q,idx):pass
    def _one_add(self,s,m,dz,dm):pass

    def ingest(self,T,events:Packets,*,trusted=False):
        """Close [previous T, T), updating each new packet once.

        Vector path for exp7: unique (s,m,p), no repeated or fragmented packets.
        Only set trusted=True if a producer already guarantees validity, uniqueness,
        and causal delivery. Use push for repeats/fragments. No sorting needed.
        """
        T=int(T)
        if T<=self.closed or self.closed!=self.clock:
            raise ValueError('close previous push sequence first, then increase T')
        s,m,q,a,z,k=events
        if not trusted:
            if any(x.ndim!=1 or x.dtype.kind not in 'iu' for x in events[:4]):
                raise TypeError('integer index vectors required')
            if any(len(x)!=len(s) for x in events) or z.shape!=(len(s),7) or k.shape!=z.shape:
                raise ValueError('malformed packets')
            if (np.any(a>=T) or np.any(a<self.closed) or np.any(s>a) or np.any(s<0) or
                    np.any((m<0)|(m>=self.M)) or np.any((q<0)|(q>1))):
                raise ValueError('invalid arrival time or packet id')
            if not np.isfinite(z).all() or not np.isin(k,[0,1]).all():
                raise ValueError('invalid normalized data or mask')
        use=s>=T-self.L
        if not use.all():
            s,m,q,a,z,k=(v[use] for v in events)
        slot=s%self.L
        if not trusted:
            code=(s*self.M+m)*2+q
            if np.unique(code).size!=s.size or np.any((self._hour[slot]==s)&(self.a[slot,m,q]>=0)):
                raise ValueError('duplicate key: feed fragments using push')
        self._advance(T)
        idx=slot,m,q
        self.a[idx]=a;self.n[idx]=k;self.z[idx]=z*k
        self._batch_add(s,m,q,slot)
        self.closed=T

    def push(self,s,m,p,a,values,mask):
        """One actual arrival. Accepts fragments and averages repeated (s,m,v).
        Arrival order a must be nondecreasing. Measurement times s need not be.
        """
        if not all(isinstance(v,(int,np.integer)) for v in (s,m,p,a)):
            raise TypeError('expected integral packet header')
        if not (0<=m<self.M and p in (0,1) and 0<=s<=a and a>=self.closed and a+1>=self.clock):
            raise ValueError('bad header, old arrival or closed deadline')
        width=6 if p==0 else 7
        v=np.asarray(values,dtype=np.float64)
        mask=np.asarray(mask)
        if v.shape!=(width,) or mask.shape!=v.shape or not np.all((mask==0)|(mask==1)):
            raise ValueError('bad vector or mask')
        valid=mask.astype(bool)
        if not np.all(np.isfinite(v[valid])):raise ValueError('nonfinite observation')
        self._advance(int(a)+1)
        if s<self.clock-self.L: return False
        slot=s%self.L
        if self.a[slot,m,p]<0:self.a[slot,m,p]=a
        cnt=self.n[slot,m,p,:width]
        z=self.z[slot,m,p,:width]
        first=valid & (cnt==0)
        cnt+=valid
        dz=np.where(valid,(v-z)/np.maximum(cnt,1),0.)
        z+=dz
        if p==0:
            self._one_add(s,m,dz[:4],first[:4])
        return True

    def close(self,T):
        """Advance past all arrivals before T, even if no packets arrived."""
        T=int(T)
        if T<self.closed or T<self.clock: raise ValueError('backwards deadline')
        self._advance(T)
        self.closed=T

    def grid(self):
        """Causal tensors for the neural comparators from exactly the same packets."""
        if self.closed!=self.clock: raise ValueError('close before reading')
        j=(self.ord+self.clock)%self.L
        z=self.z[j];n=self.n[j]
        x=np.concatenate((z[:,:,0,:6],z[:,:,1,:]),axis=2).astype(np.float32)
        m=np.concatenate((n[:,:,0,:6],n[:,:,1,:]),axis=2).astype(bool).astype(np.float32)
        a=self.a[j,:,0]
        lag=(np.where(a>=0,np.clip(a-self._hour[j,None],0,48),0).astype(np.float32)/24.)
        return x[None],m[None],lag[None]


class Strict24(Window):
    """Causal NIOVS memory with finite-window removal and no dependence on total H."""
    def __init__(self,stations,taus=(2.,6.,12.,24.)):
        super().__init__(stations)
        taus=np.asarray(taus,dtype=float)
        if not len(taus) or not np.all(taus>0):raise ValueError('positive time scales required')
        self.dec=np.exp(-np.arange(2*self.L+1)[:,None]*(1./taus)[None,:])
        # first 4 columns are weighted signals, last 4 are observed counts
        self.acc=np.zeros((self.M,len(taus),8))
        self.rem=np.zeros((self.L,self.M,8))
        self._lag3=np.array([2,1,0])
        self._lag5=np.array([2,1,0,-1,-2])
        self._lagN=np.array([1,0,-1])

    def _reset(self):
        self.acc.fill(0.)
        self.rem.fill(0.)

    def _accept0(self,j,m,age,z,k):
        row=self.rem[j,m]
        row[:4]=z[:4];row[4:]=k[:4]
        self.acc[m]+=self.dec[age,:,None]*row

    def _step(self,j):
        self.acc*=self.dec[1,:,None]
        self.acc-=self.dec[self.L,:,None]*self.rem[j,:,None,:]
        self.rem[j]=0.

    def _expire(self,dt,slots):
        # evicted hours in chronological order have new ages L+dt-1,...,L
        self.acc*=self.dec[dt,:,None]
        self.acc-=np.einsum('lb,lmd->mbd',self.dec[self.L:self.L+dt][::-1],self.rem[slots])
        self.rem[slots]=0.

    def _one_add(self,s,m,dz,dm):
        delta=np.concatenate((dz,dm))
        self.rem[s%self.L,m]+=delta
        self.acc[m]+=self.dec[self.clock-1-s,:,None]*delta

    def _batch_add(self,s,m,q,slot):
        take=q==0
        j=slot[take];u=m[take]
        pairs=np.concatenate((self.z[j,u,0,:4],self.n[j,u,0,:4]),axis=1)
        self.rem[j,u]=pairs
        np.add.at(self.acc,u,self.dec[self.clock-1-s[take],:,None]*pairs[:,None,:])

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
        t=s0[:,None]-self._lagN
        ok=(s0>=0)[:,None]&(t>=max(T-L,0))&(t<T)
        v=(self.rem[t%L]*ok[:,:,None,None]).sum(1)
        old=v[:,:,:4]/np.maximum(v[:,:,4:],1.)
        has=(v[:,:,4]>0).astype(float)
        return dict(y_part=part[None],k_avail_bin=k[None],z_anchor=an[None],
                    age_p0=ages[None,:,0],s_star_p0=s0[None].astype(np.int32),
                    w_anchor=wa[None],w_latest=wl[None],age_p1=ages[None,:,1],
                    h_p0_bands=h[None],z_ell_at_sstar=old[None],
                    has_ell_at_sstar=has[None],bin_hours=np.asarray([T],dtype=np.int32))

    def estimate(self,model,pos,cd):
        """Run the unmodified fitted NIOVS readout, returning [stations, targets]."""
        return model.predict_from_arrays(self.arrays(),pos,cd).reshape(self.M,-1)

