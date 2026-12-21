"""Sensitivity analysis: change the hour of introduction while scoring exactly
the same targets as the main 24-hour replay. Only the first estimate is used.
No time measurements here. Same network checkpoints and simulated arrivals.
"""
from bench import *
@torch.inference_mode()
def run():
    conf=json.loads((MOD/'fit.json').read_text())
    raw,loc=uk()
    b=len(KNOWN)
    xy=coords(loc,loc[:b]);mu=conf['mu'];sd=conf['sd']
    messages=series((raw-mu)/sd,delays(*raw.shape,112026))
    refs=base_models(2026);K=refs['NIOVS'].K
    frozen=NIOVS.from_npz(ROOT/'original/hil_A_1x.npz')
    models={}
    for q in range(b,len(xy)):
        models[q]=copy.deepcopy(refs)
        for name,m in models[q].items():
            start=Strict24(b) if name=='NIOVS' else Window(b)
            mem,_,_=append(m,name,start,xy[:b],xy[q],K,conf['scale'],conf['rho'])
            check_append(name,m,refs[name],mem,start)
    op=Strict24(b);net=Window(b)
    rows=[]
    for j in range((TEST-24)//6,len(messages)):
        t=6*j
        if t>=TEST:
            day=(t-TEST)//24
            if t%24==0 and day%20==0: print(day,len(rows),flush=True)
            for q in models:
                e=select(messages[j],b,q,t)
                assert ((e.m!=b)|(e.s>=t)).all()
                msg=as_messages(e)
                a=memory_plus(op);n=memory_plus(net)
                receive(a,t+6,msg);receive(n,t+6,msg)
                inp={}
                for name,m in models[q].items():
                    buf=a if name=='NIOVS' else n
                    inp[name]=(m,buf,*read(m,name,buf))
                shared_check(inp,t,q)
                z=estimate_rows(inp,day,q,0,frozen,0,t);z['start_hour']=t%24;rows.append(z)
        p=select(messages[j],b)
        for window in [op,net]:window.ingest(t+6,p)
    for row in rows:
        t=row['t0']
        target=raw[t:t+6,b+UNKNOWN.index(row['site'])]
        row['valid_hours']=int(np.isfinite(target).sum())
        row['truth']=float(target.mean()) if row['valid_hours']==6 else np.nan
    d=pd.DataFrame(rows)
    a=pd.read_csv(O/'uk_2026_112026_pred.csv')
    a['t0']+=a['h']-6
    a=a.sort_values(['t0','site']).reset_index(drop=True)
    d=d.sort_values(['t0','site']).reset_index(drop=True)
    assert a.site.equals(d.site) and a.t0.equals(d.t0)
    np.testing.assert_allclose(a.truth,d.truth,equal_nan=True)
    ix=d.start_hour.eq(0)
    for name in MODELS+['NIOVS_raw','hil_fixed','partial','spatial']:
        np.testing.assert_allclose(d.loc[ix,name],a.loc[ix,name],rtol=1.e-10,atol=1.e-10)
    d.to_csv(O/'phase_pred.csv',index=False)
    print('All',len(d),'rows done. All midnight results reproduced.')
if __name__=='__main__':run()
