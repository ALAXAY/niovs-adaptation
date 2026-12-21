"""Paired local timing for single-station dropout, at hour 24 only.
Each pair starts at hour 18 from identical memory. No timing from previous hardware.
"""
from score import ROOT,OD,TAGS,np,RES,store
from demo import inputs,NIOVS,Strict24
from adapt_replay import plan,without
from packets import as_messages,receive
from reserve import restore
from time import perf_counter_ns
import copy,random,platform
def run(tag):
    rng=random.Random(4813)
    adj,seq=inputs(tag)
    ix,score,start=plan(seq)
    op=NIOVS.from_npz(RES/'numpy_2.3.5'/(tag+'_1x.npz'))
    rows=[]
    mem=Strict24(op.M)
    i=0
    with np.load(OD/(tag+'_gap1.npz')) as f:
        check={k:f[k][:,3,:,0] for k in ('original','reserve')}
    for u,first in enumerate(ix):
        while i<first:
            t,e,*_=seq[i]
            mem.ingest(t,e)
            i+=1
        for q in range(op.M):
            b=copy.deepcopy(mem)
            for j in range(3):
                t,e,*_=seq[first+j];b.ingest(t,without(e,q))
            t,e,*_=seq[first+3]
            m=as_messages(without(e,q))
            for r in range(-32 if not (u or q) else 0,3):
                order=['original','reserve'];rng.shuffle(order)
                for pos,k in enumerate(order):
                    enhanced=(k=='reserve')
                    z=copy.deepcopy(b)
                    left=perf_counter_ns()
                    receive(z,t,m)
                    a=z.arrays()
                    raw=op.predict_arrays(a)
                    before=perf_counter_ns()
                    y=restore(op,a,raw) if enhanced else raw
                    right=perf_counter_ns()
                    if r<0:continue
                    assert np.max(abs(y[q]-check[k][u,q]))<1e-10
                    rows.append(dict(tag=tag,period=u,q=q,rep=r,pos=pos,method=k,packets=len(m),
                                 full_ns=right-left,tail_ns=right-before))
    for method in ('original','reserve'):
        item=[line for line in rows if line['method']==method]
        print(tag,method,len(item),'full us',np.percentile([x['full_ns']/1000 for x in item],[50,95]),'tail us',np.percentile([x['tail_ns']/1000 for x in item],[50,95]))
    return rows
if __name__=='__main__':
    print(platform.python_version(),np.__version__,platform.machine(),flush=True)
    all_times=[]
    for unit in TAGS:all_times+=run(unit)
    store('runtime.csv',all_times)
