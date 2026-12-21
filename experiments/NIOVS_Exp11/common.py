"""Exp11 shared protocol. One CPU thread per measured process. PM2.5 is the sole measured input."""
from pathlib import Path
import sys,os,hashlib,json,csv,time,copy
for name in ('OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'original'))
import numpy as np,pandas as pd
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from stream import Strict24,Window,Packets
from packets import as_messages,receive
from readout import NIOVS
from reserve import restore
from networks import build_model
O=ROOT/'out';D=ROOT/'data';MOD=ROOT/'models'
O.mkdir(exist_ok=True);MOD.mkdir(exist_ok=True)
KNOWN=['BDMP','BEX','CLL2','HIL','MY1']
UNKNOWN=['CA1','HP1','HRL','KC1','TED2','THUR']
NETS=['GRIN','GraFITi','MSAGNN','ImputeFormer','ContiFormer','CSDI']
MODELS=['NIOVS']+NETS
LIM=182*24   # start 1 July 2024
TEST=244*24  # start 1 September 2024
clock=time.perf_counter_ns

def uk(source_only=False):
    sites=KNOWN if source_only else KNOWN+UNKNOWN
    # No held-out concentration, metadata or statistics enter fitting.
    tabs=pd.read_csv(D/'uk_pm25.csv',usecols=['timestamp_utc']+sites,index_col=0,parse_dates=True)[sites]
    assert len(tabs)==8784 and tabs.index[TEST]==pd.Timestamp('2024-09-01')
    meta=pd.read_csv(D/'uk_stations.csv').set_index('code').loc[sites]
    return tabs.to_numpy(),meta[['lat','lon']].to_numpy()

def coords(latlon,ref):
    """Common local equirectangular projection normalized on base nodes alone."""
    cent=ref.mean(0)
    a=np.array([1.,np.cos(np.deg2rad(cent[0]))])
    spread=np.sqrt(np.mean(np.sum(((ref-cent)*a)**2,axis=1)))
    return (latlon-cent)*a/spread

def basegraph(raw,xy):
    # Frozen geometric scales and selected blocks are inherited from hil/A, T=1.
    with np.load(ROOT/'original/hil_A_1x.npz') as a: cfg={k:a[k] for k in a.files}
    cfg['pos']=xy
    corr=pd.DataFrame(raw).corr(min_periods=100).to_numpy()
    assert np.isfinite(corr).all()
    cfg['cd']=np.sqrt(np.maximum(0,2*(1-np.clip(corr,-1,1))))
    return cfg,float(np.median(corr[np.triu_indices(len(corr),1)]))
def priorrow(x0,x,es,ec,rho0):
    return np.exp(-np.sum((x0-x)**2,axis=1)/(2*es**2)-(1-rho0)/ec**2)
def addK(K,row):
    a=np.empty((len(K)+1,len(K)+1),float)
    a[:-1,:-1]=K;a[-1,:-1]=row;a[:-1,-1]=row;a[-1,-1]=0.
    return a
def delays(n,m,seed):
    return np.stack([np.random.default_rng(np.random.SeedSequence([seed,i])).geometric(.15,n)-1 for i in range(m)],axis=1)
def series(std,lag):
    """Only actually measured hourly PM2.5 values yield a message. No auxiliary channel."""
    n,m=std.shape
    s,i=np.where(np.isfinite(std))
    a=s+lag[s,i];order=np.argsort(a,kind='stable')
    z=np.zeros((len(i),7),float);z[:,0]=std[s,i];mask=np.zeros_like(z,dtype=np.int32);mask[:,0]=1
    v=Packets(*(r[order] for r in (s,i,np.zeros_like(s),a,z,mask)))
    edges=np.searchsorted(v.a,np.arange(0,n+1,6))
    return [v.cut(int(j),int(h)) for j,h in zip(edges[:-1],edges[1:])]
def select(e,base,q=None,start=0):
    if q is None:keep=e.m<base
    else:keep=(e.m<base)|((e.m==q)&(e.s>=start))
    a=Packets(*(c[keep] for c in e))
    if q is not None:a.m[a.m==q]=base
    return a
def torchgrid(b):
    return tuple(torch.from_numpy(f) for f in b.grid())
def build(name,k):
    return build_model('Causal_'+name,len(k),13,1,k+np.eye(len(k)))
def dump(p,rows):
    if not rows:raise ValueError(str(p))
    with Path(p).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
