"""Exp9: paired station outages on exp8 delivered messages. No learning or labels here.
Run from the folder containing demo.py. Raw predictions are written to a separate directory.
"""
from demo import inputs,read_nets,call_net,RES,HERE,Window,Strict24,NIOVS,Packets,np,os,sys,Path,csv
import argparse,copy
from concurrent.futures import ProcessPoolExecutor
TAGS=['beijing_A','hil_A']
NETS=['CSDI','GRIN','ImputeFormer','ContiFormer','MSAGNN','GraFITi']
OPERATORS=['NIOVS','robust','hold_k','no_transfer','static_k','local_only']
CTRL=Path(os.getenv('EXP9_CONTROLS',HERE/'adapt_controls'))
OUT=Path(os.getenv('EXP9_OUT',HERE/'exp9_run'))
def plan(seq):
    keep=np.array([r[3] for r in seq])
    ticks=np.array([r[0] for r in seq])
    assert np.all(np.diff(ticks)==6)
    first=np.flatnonzero(keep)[0]
    # Advance by 9 decisions to rotate the time of day. Never use targets to select stations.
    idx=np.array([i for i in range(first,len(seq)-7,9) if np.all(keep[i:i+8])])
    score=np.cumsum(keep)-1
    return idx,score[idx[:,None]+np.arange(8)],ticks[idx]-6

def write(fn,**kwargs):
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(OUT/fn,**kwargs)

def tensor_replay(tag):
    adj,seq=inputs(tag)
    M=len(adj)
    idx,score,start=plan(seq)
    ordinary=Window(M)
    picked={int(i+j):(u,j) for u,i in enumerate(idx) for j in range(8)}
    bundles={};drop=[];totals=np.zeros((len(idx),M),int)
    for i,(t,e,_,_,_) in enumerate(seq):
        ordinary.ingest(t,e)
        if i not in picked:continue
        u,j=picked[i]
        x,m,l=ordinary.grid()
        for key,v in zip('xml',(x,m,l)):
            bundles.setdefault(key,[]).append(v[0])
        if j<4:totals[u]+=np.bincount(e.m,minlength=M)
        # Drop only messages actually delivered during the interruption.
        # Same 24h queue and ordering as in Window.grid().
        stamp=ordinary.a[(ordinary.ord+t)%24]
        bad=(stamp>=start[u])&(stamp<start[u]+24)
        assert np.all(stamp<t)
        if j==7:assert not bad.any()
        drop.append(bad)
    write(tag+'_grids.npz',**bundles,drop=drop,score=score,start=start,totals=totals,adj=adj)
    print(tag,'n episodes',len(idx),'pairs',len(idx)*M,'dropped packets',totals.sum(),flush=True)

def damaged(x,m,l,bad,q):
    a,b,c=x.copy(),m.copy(),l.copy()
    for p,sl in [(0,slice(0,6)),(1,slice(6,13))]:
        pos=bad[:,q,p]
        a[0,pos,q,sl]=0
        b[0,pos,q,sl]=0
        if p==0:c[0,pos,q]=0
    return a,b,c

def netjob(task):
    tag,names=task
    if os.getenv('EXTRA_TORCH_SITE'):sys.path.insert(0,os.environ['EXTRA_TORCH_SITE'])
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    with np.load(OUT/(tag+'_grids.npz'),allow_pickle=False) as a:
        x,m,l,bad,adj,start=[a[k] for k in ['x','m','l','drop','adj','start']]
    M=len(adj)
    T=NIOVS.from_npz(RES/'numpy_2.3.5'/(tag+'_1x.npz')).T
    nets=read_nets(tag,adj,T,torch)
    for name in names:
        model=nets[name]
        ans=np.empty((len(x),M+1,M,T),dtype=np.float32)
        with torch.inference_mode():
            for i in range(len(x)):
                orig=(x[i:i+1],m[i:i+1],l[i:i+1])
                for q in range(-1,M):
                    batch=orig if q<0 else damaged(*orig,bad[i],q)
                    ans[i,q+1]=model(*(torch.from_numpy(v) for v in batch)).numpy()[0]
        assert np.isfinite(ans).all()
        ans=ans.reshape(len(start),8,M+1,M,T)
        assert np.array_equal(ans[:,7],np.repeat(ans[:,7,:1],M+1,axis=1))
        write(tag+'_'+name+'.npz',y=ans,start=start)
        print(tag,name,ans.shape,'done',flush=True)

def without(e,q):
    return Packets(*(v[e.m!=q] for v in e))

def opjob(tag):
    adj,seq=inputs(tag)
    ix,score,start=plan(seq)
    with np.load(OUT/(tag+'_grids.npz'),allow_pickle=False) as f:
        x,m,l,drop=[f[k] for k in ['x','m','l','drop']]
        assert np.array_equal(start,f['start'])
    M=len(adj)
    op,rob=[NIOVS.from_npz(RES/'numpy_2.3.5'/(tag+'_'+s+'.npz')) for s in ['1x','robust']]
    static=NIOVS.from_npz(CTRL/(tag+'_static_k.npz'))
    k_train=np.load(CTRL/(tag+'_k.npy'),allow_pickle=False)
    local=NIOVS.from_npz(CTRL/(tag+'_local_only.npz'))
    local.K.fill(0)
    plain=copy.deepcopy(op)
    plain.K.fill(0)
    ans={name:np.empty((len(ix),8,M+1,M,op.T)) for name in OPERATORS}
    b=Strict24(M)
    cursor=0
    state=np.zeros((len(ix),8,M+1,M,4))
    for u,first in enumerate(ix):
        while cursor<first:
            t,e,*_=seq[cursor];b.ingest(t,e);cursor+=1
        assert b.closed==start[u]
        frozen=b.arrays()['k_avail_bin'].copy()
        forks=[b]+[copy.deepcopy(b) for q in range(M)]
        for j in range(8):
            t,e,*_=seq[first+j]
            i=u*8+j
            grid=(x[i:i+1],m[i:i+1],l[i:i+1])
            for v,buf in enumerate(forks):
                q=v-1
                buf.ingest(t,e if not v or j>=4 else without(e,q))
                expected=grid if not v else damaged(*grid,drop[i],q)
                assert all(np.array_equal(xx,yy) for xx,yy in zip(buf.grid(),expected))
                a=buf.arrays()
                ans['NIOVS'][u,j,v]=op.predict_arrays(a)
                ans['robust'][u,j,v]=rob.predict_arrays(a)
                ans['static_k'][u,j,v]=static.predict_arrays(dict(a,k_avail_bin=k_train))
                ans['local_only'][u,j,v]=local.predict_arrays(a)
                ans['no_transfer'][u,j,v]=plain.predict_arrays(a)
                # Matched within-operator control: freeze only the observed fraction k for all nodes.
                ans['hold_k'][u,j,v]=op.predict_arrays(dict(a,k_avail_bin=frozen))
                s=a['s_star_p0'][0]
                age=a['age_p0'][0].astype(int)
                w=op.K*op.gamma[age][None,:]*((s[None,:]>s[:,None])*a['has_ell_at_sstar'][0])
                state[u,j,v,:,0]=a['k_avail_bin'][0]
                state[u,j,v,:,1]=age
                state[u,j,v,:,2]=w.sum(1)>1.e-9
                state[u,j,v,:,3]=frozen[0]
                if v and j<=3:assert a['k_avail_bin'][0,q]==0
                if v and j==3:assert age[q]==24 and s[q]==-1 and w[q].sum()==0
                if v and j==7:
                    clean=b.arrays()
                    for k in a:np.testing.assert_allclose(a[k],clean[k],atol=1.e-10,rtol=0)
            cursor+=1
    for name,val in ans.items():
        assert np.isfinite(val).all()
        assert np.max(abs(val[:,7]-val[:,7,:1]))<1.e-10
        write(tag+'_'+name+'.npz',y=val,start=start)
    write(tag+'_state.npz',data=state,start=start,score=score)
    print(tag,'all packet-path grids matched',len(ix)*8*(M+1),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=1)
    ap.add_argument('--operators-only',action='store_true')
    ap.add_argument('--part',choices=['all','input','net','op'],default='all')
    a=ap.parse_args()
    if a.part in ('input','all'):
        for tag in TAGS:tensor_replay(tag)
    if a.part in ('net','all') and not a.operators_only:
        tasks=[(tag,names) for names in [NETS[:1],NETS[1:2],NETS[2:]] for tag in TAGS]
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            futures=[pool.submit(netjob,t) for t in tasks]
            if a.part=='all':
                for tag in TAGS:opjob(tag)
            for fut in futures:fut.result()
    elif a.part in ('op','all'):
        for tag in TAGS:opjob(tag)
if __name__=='__main__':main()

