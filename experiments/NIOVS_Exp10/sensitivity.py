"""Deterministic non-overlapping blocks of 4 decisions outside main epochs.
The two embargo plans are separate sensitivity analyses and can overlap one another.
Also compares a simple spatial interpolation of local reference measurements with no readout.
"""
from score import ROOT,OD,TAGS,np,RES,store
from adapt_replay import inputs,NIOVS,Strict24,plan,without
from reserve import restore,combine
import copy

def windows(ok,selected,guard):
    avail=ok.copy()
    ix=selected[:,None]+np.arange(-guard,8+guard)
    avail[ix[(ix>=0)&(ix<len(ok))]]=False
    rows=[]; t=0
    while t+4<=len(ok):
        if avail[t:t+4].all():
            rows.append(t);t+=4
        else:t+=1
    return np.array(rows)

def run(tag):
    adj,seq=inputs(tag);op=NIOVS.from_npz(RES/'numpy_2.3.5'/(tag+'_1x.npz'))
    ix,score,start=plan(seq)
    ok=np.array([x[3] for x in seq])
    pl={'main':ix,'outside':windows(ok,ix,0),'guard24':windows(ok,ix,4)}
    by_period=[];rows=[]
    for name,periods in pl.items():
        at=periods[:,None]+np.arange(4)
        assert len(np.unique(at))==at.size and ok[at].all()
        if name!='main':
            ref=ix[:,None]+np.arange(8)
            dist=np.min(abs(at.reshape(-1,1)-ref.reshape(1,-1)))
            assert dist>=1+(4 if name=='guard24' else 0)
        score_ids=(np.cumsum(ok)-1)[at]
        pred={k:np.empty((len(periods),4,op.M,op.T)) for k in ['original','reserve','uniform','always','raw_anchor']}
        i=0;raw=Strict24(op.M);off=np.arange(op.M)
        for u,first in enumerate(periods):
            while i<first:
                t,e,*_=seq[i];raw.ingest(t,e);i+=1
            for q in off:
                b=copy.deepcopy(raw)
                for j in range(4):
                    t,e,*_=seq[first+j];b.ingest(t,without(e,q))
                    a=b.arrays();s=a['s_star_p0'][0];age=a['age_p0'][0]
                    k=a['k_avail_bin'][0]
                    assert k[q]==0
                    y=op.predict_arrays(a)
                    pred['original'][u,j,q]=y[q]
                    pred['reserve'][u,j,q]=restore(op,a,y)[q]
                    pred['uniform'][u,j,q]=combine(op,y,s,age,(s<0)&(k==0),uniform=True)[q]
                    pred['always'][u,j,q]=combine(op,y,s,age,k==0)[q]
                    z=a['z_anchor'][0,:,:op.T]
                    pred['raw_anchor'][u,j,q]=combine(op,z,s,age,k==0)[q]
        if name=='main':
            with np.load(OD/(tag+'_gap1.npz')) as chk:
                for key in set(pred)-{'raw_anchor'}:
                    np.testing.assert_allclose(pred[key],chk[key][:,:4,:,0],rtol=0,atol=1e-10)
        with np.load(RES/'portable'/('score_'+tag+'.npz')) as f:truth=f['target'][score_ids]
        mse={k:np.mean((p-truth)**2,axis=(1,2,3)) for k,p in pred.items()}
        for u,first in enumerate(periods):
            by_period.append(dict(tag=tag,plan=name,period=u,t0=seq[first][0]-6,
                                 **{k:vals[u] for k,vals in mse.items()}))
        r={k:np.sqrt(x.mean()) for k,x in mse.items()}
        rows.append(dict(tag=tag,plan=name,periods=len(periods),trials=len(periods)*op.M,
          **r,reduction=100*(1-r['reserve']/r['original']),periods_better=int(np.sum(mse['reserve']<mse['original']))))
        print(rows[-1],flush=True)
    return rows,by_period
if __name__=='__main__':
    summary=[];detail=[]
    for tag in TAGS:
        a,b=run(tag)
        summary+=a;detail+=b
    store('sensitivity.csv',summary);store('sensitivity_periods.csv',detail)
