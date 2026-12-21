"""Freeze one rule and evaluate three controls without fitting anything.
Ages and predictions for all systems are taken at the same exclusive deadlines.
Run this script from the directory containing reserve.py, followed by score.py.
"""
from pathlib import Path
import sys,itertools,copy
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'replay'))
from adapt_replay import inputs,plan,NIOVS,RES,Strict24,Packets,TAGS,NETS,np
from reserve import restore,combine,EPS
OD=ROOT/'result'
OD.mkdir(exist_ok=True)
def replay(tag):
    adj,seq=inputs(tag)
    ix,score,start=plan(seq)
    op=NIOVS.from_npz(RES/'numpy_2.3.5'/(tag+'_1x.npz'))
    m=op.M
    idx=np.arange(m)
    refs={}
    for name in ['NIOVS']+NETS:
        with np.load(ROOT/'replay'/'snapshot'/(tag+'_'+name+'.npz')) as f:
            assert np.array_equal(start,f['start'])
            refs[name]=f['y'].astype(float)
    for size in [1,2]:
        groups=np.array(list(itertools.combinations(range(m),size)))
        shape=(len(ix),8,len(groups),size,op.T)
        results={key:np.empty(shape) for key in ('original','reserve','uniform','always')}
        if size==1:
            for name in NETS:
                for suffix in ['','_plus']:results[name+suffix]=np.full(shape,np.nan)
        missing=np.zeros(shape[:-1],bool)
        eligible=np.zeros_like(missing)
        diffs=[];unguarded=[]
        raw=Strict24(m)
        cursor=0
        for u,first in enumerate(ix):
            while cursor<first:
                t,e,*_=seq[cursor];raw.ingest(t,e);cursor+=1
            assert raw.closed==start[u]
            for g,ids in enumerate(groups):
                down=np.zeros(m,bool);down[ids]=True
                buf=copy.deepcopy(raw)
                for j in range(8):
                    t,e,*_=seq[first+j]
                    keep=~down[e.m]
                    buf.ingest(t,Packets(*(c[keep] for c in e)))
                    a=buf.arrays()
                    s=a['s_star_p0'][0];age=a['age_p0'][0]
                    lost=s<0
                    ready=lost&(a["k_avail_bin"][0]==0)
                    assert (a['k_avail_bin'][0,ids]==0).all()
                    if j>=3:assert lost[ids].all()
                    raw_pred=op.predict_arrays(a)
                    updated=restore(op,a,raw_pred)
                    # Against unshifted history (all nodes with a reference).
                    assert np.array_equal(updated[~ready],raw_pred[~ready])
                    prev=combine(op,raw_pred,s,age,lost)
                    assert np.array_equal(prev[ids],updated[ids])
                    unguarded.append(np.max(abs(prev[~down]-raw_pred[~down])))
                    diffs.append(np.max(abs(updated[~down]-raw_pred[~down])))
                    flat=combine(op,raw_pred,s,age,ready,uniform=True)
                    forced=combine(op,raw_pred,s,age,a['k_avail_bin'][0]==0)
                    for key,value in zip(('original','reserve','uniform','always'),(raw_pred,updated,flat,forced)):
                        results[key][u,j,g]=value[ids]
                    missing[u,j,g]=lost[ids]
                    den=op.K[ids]@(op.gamma[age.astype(int)]*(~lost))
                    eligible[u,j,g]=lost[ids]&(den>EPS)
                    if size==1 and j<4:
                        q=g+1
                        np.testing.assert_allclose(refs['NIOVS'][u,j,q],raw_pred,atol=1.e-10,rtol=0)
                        for name in NETS:
                            net=refs[name][u,j,q]
                            results[name][u,j,g]=net[ids]
                            results[name+'_plus'][u,j,g]=restore(op,a,net)[ids]
        assert max(diffs)==0
        assert np.array_equal(results['reserve'][~eligible],results['original'][~eligible])
        assert all(np.isfinite(results[k][:,:4]).all() for k in results)
        for name in NETS if size==1 else []:
            for suffix in ['', '_plus']:results[name+suffix]=results[name+suffix][:,:4].copy()
        np.savez_compressed(OD/(tag+'_gap'+str(size)+'.npz'),start=start,score=score,groups=groups,
            missing=missing,eligible=eligible,max_other_change=max(diffs),unguarded_max=max(unguarded),unguarded_changes=np.count_nonzero(unguarded),**results)
        print(tag,size,shape,'max other change',max(diffs),'eligible',eligible.sum(),'lost',missing.sum(),flush=True)
if __name__=='__main__':
    for tag in TAGS:replay(tag)
