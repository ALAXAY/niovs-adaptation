"""Remove and re-add known stations without retraining or global history access.
Run separately after adapt_replay.py. Timing only covers switching the set of nodes.
"""
from adapt_replay import *
from time import perf_counter_ns as clock
from adapt_stats import load,save,read

class ActiveSet:
    """Fixed schema, known station metadata and pair kernel. Public packet IDs do not change."""
    def __init__(self,model):
        self.source=model
        self.ids=np.arange(model.M)
        self.local=self.ids.copy()
        self.memory=Strict24(model.M)
        self.operator=model
    def consume(self,t,events):
        if np.any(events.m<0) or np.any(events.m>=self.source.M):
            raise ValueError('unknown physical id')
        destination=self.local[events.m]
        use=destination>=0
        self.memory.ingest(t,Packets(events.s[use],destination[use],events.p[use],events.a[use],
                              events.z[use],events.mask[use]))
    def resize(self,ids):
        """Switch at a closed deadline. Existing nodes retain their buffers.
        Rejoining stations start with empty buffers, and no history is synthesized.
        """
        if self.memory.closed!=self.memory.clock:raise ValueError('close deadline first')
        ids=np.asarray(ids)
        if ids.dtype.kind not in 'iu' or ids.ndim!=1 or not len(ids) or len(np.unique(ids))!=len(ids):
            raise ValueError('one or more distinct station ids required')
        if np.any(ids<0) or np.any(ids>=self.source.M):raise ValueError('unknown physical id')
        ids=ids.astype(np.intp,copy=True)
        where=self.local[ids]
        new=np.flatnonzero(where>=0)
        old=where[new]
        source=self.source
        op=copy.copy(source)
        op.M=len(ids)
        op.K=source.K[np.ix_(ids,ids)]
        op.tod=np.broadcast_to(op.clock[:,None,:],(24,op.M,2))
        src=self.memory
        dst=Strict24(op.M)
        if not np.array_equal(dst.dec,src.dec):raise ValueError('expected exp8 time scales')
        dst._hour[:]=src._hour
        dst.closed=src.closed;dst.clock=src.clock
        dst.acc[new]=src.acc[old]
        for k in ('a','z','n','rem'):
            getattr(dst,k)[:,new]=getattr(src,k)[:,old]
        local=np.full(source.M,-1,dtype=np.intp)
        local[ids]=np.arange(op.M)
        self.ids,self.local,self.memory,self.operator=ids,local,dst,op
    def evaluate(self):
        return self.operator(self.memory)

def run(tag):
    adj,seq=inputs(tag)
    M=len(adj)
    all_ids=np.arange(M)
    op=NIOVS.from_npz(RES/'numpy_2.3.5'/(tag+'_1x.npz'))
    model=ActiveSet(op)
    ix,score,start=plan(seq)
    reference,ts=load(tag,'NIOVS','y','start')
    assert np.array_equal(start,ts)
    rows=[]
    survivors=np.empty((len(ix),4,M,M-1,op.T))
    cursor=0
    for u,first in enumerate(ix):
        while cursor<first:
            t,e,*_=seq[cursor];model.consume(t,e);cursor+=1
        assert model.memory.clock==start[u]
        for q in range(M):
            ids=all_ids[all_ids!=q]
            fork=copy.copy(model)
            # The branch and the reference are isolated by resize before receiving events.
            if u==0 and q==0:
                for _ in range(32):
                    cold=copy.copy(model);cold.resize(ids);cold.resize(all_ids)
            a=clock()
            fork.resize(ids)
            drop_ns=clock()-a
            assert fork.operator.W is op.W and fork.operator.b is op.b
            contracted_bytes=fork.memory.state_bytes()
            delta=[]
            for j in range(4):
                t,e,*_=seq[first+j]
                fork.consume(t,e)
                pred=fork.evaluate()
                survivors[u,j,q]=pred
                delta.append(float(np.max(np.abs(pred-reference[u,j,q+1,ids]))))
            # After 24 h of zero input, a masked node has no remaining contribution.
            assert delta[-1]<1.e-10
            a=clock()
            fork.resize(all_ids)
            join_ns=clock()-a
            assert fork.operator.W is op.W and fork.operator.b is op.b
            rejoin=float(np.max(abs(fork.evaluate()-reference[u,3,q+1])))
            for j in range(4,8):
                t,e,*_=seq[first+j]
                fork.consume(t,e)
                rejoin=max(rejoin,float(np.max(abs(fork.evaluate()-reference[u,j,q+1]))))
            assert rejoin<1.e-10
            rows.append(dict(unit=tag,period=u,start=int(start[u]),removed=q,M=M,P=op.W.size+op.b.size,
                remove_ns=drop_ns,rejoin_ns=join_ns,normal_buffer=fork.memory.state_bytes(),
                reduced_buffer=contracted_bytes,delta_before_24h=max(delta[:3]),delta_at_24h=delta[-1],delta_return=rejoin))
    # Evaluate survivors separately, after all state transitions and timings.
    (target,)=read(RES/'portable'/('score_'+tag+'.npz'),fields=['target'])
    y=target[score[:,:4]]
    label=np.stack([y[:,:,all_ids!=q] for q in range(M)],axis=2)
    affected=float(np.sqrt(np.mean((survivors-label)**2)))
    clean=float(np.sqrt(np.mean((reference[:,:4,0]-y)**2)))
    metrics=dict(unit=tag,actual_removals=len(rows),remove_nodes=M-1,original_nodes=M,
        P=op.W.size+op.b.size,clean_rmse=clean,active_rmse=affected,
        survivors_change_pct=100*(affected/clean-1),maxdiff_at_24h=max(r['delta_at_24h'] for r in rows),
        maxdiff_after_return=max(r['delta_return'] for r in rows))
    for key in ('remove','rejoin'):
        t=np.array([r[key+'_ns'] for r in rows])/1.e6
        metrics[key+'_p50_ms'],metrics[key+'_p95_ms']=np.percentile(t,[50,95])
    print(metrics,flush=True)
    return rows,metrics
if __name__=='__main__':
    rr=[];ss=[]
    for tag in TAGS:
        a,b=run(tag);rr.extend(a);ss.append(b)
    save('switches.csv',rr)
    save('switch_summary.csv',ss)

