"""Reproduce the tables from saved records without PyTorch. All scores in original units.
Cluster pairs over complete calendar days (UK), preserving the sites and all methods.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
O=ROOT/'out'
NN=['GRIN','GraFITi','MSAGNN','ImputeFormer','ContiFormer','CSDI']
ALL=['NIOVS']+NN
RES=[m+'_reserve' for m in NN]
EXTRA=['NIOVS_raw','hil_fixed','partial','spatial']
METHODS=ALL+RES+EXTRA
fit=json.loads((ROOT/'models/fit.json').read_text())
BOOT=2000
def blocks(n,block,seed):
    rng=np.random.default_rng(seed)
    start=rng.integers(n,size=(BOOT,(n+block-1)//block))
    return ((start[:,:,None]+np.arange(block))%n).reshape(BOOT,-1)[:,:n]
def save(tab,name):
    pd.DataFrame(tab).to_csv(O/(name+'.csv'),index=False,float_format='%.12g')
def summary_cost(c,seed,region,valid,operator='NIOVS'):
    order=[operator]+NN
    for size,v in c.groupby('sites'):
        t='UK' if region=='UK' else 'US'
        assert (v.groupby('case').size()==7).all()
        assert v.groupby('case').packets.nunique().eq(1).all()
        assert (v.total_ns==v.add_ns+v.ingest_ns+v.eval_ns).all()
        assert (v.first_ns==v.ingest_ns+v.eval_ns).all()
        loc=dict(region=region,seed=seed,sites=size,operator=operator)
        for scope,part in [('all',v)]+([('valid',v[v['case'].isin(valid)])] if valid is not None else []):
            for name in order:
                q=part[part.method==name]
                d=dict(**loc,scope=scope,method=name,n=len(q),packets_med=q.packets.median(),
                       buffer_B=q.buffer_B.iloc[0],p_before=q.count_before.iloc[0],p_after=q.count_after.iloc[0])
                for m in ['add','ingest','eval','first','total']:
                    arr=q[m+'_ns'].to_numpy()/1e6
                    d[m+'_p50_ms'],d[m+'_p95_ms']=np.quantile(arr,[.5,.95])
                cost.append(d)
        if t=='UK':
            idx=blocks(122,7,115711)
            idx=(idx[:,:,None]*6+np.arange(6)).reshape(BOOT,-1)
        else:idx=blocks(56,4,115711)
        for col in ['add','first','total']:
            a=v.pivot(index='case',columns='method',values=col+'_ns')[order].to_numpy()/1e6
            assert a.shape==(idx.shape[1],7)
            m=np.median(a,axis=0); fast=np.argmin(m[1:])+1
            reps=np.vstack([np.median(a[j].transpose((0,2,1)),axis=2) for j in np.array_split(idx,40)])
            val=100*(1-m[0]/m[fast])
            lo,hi=np.percentile(100*(1-reps[:,0]/reps[:,1:].min(1)),[2.5,97.5])
            race.append(dict(**loc,metric=col,best_net=ALL[fast],nio_ms=m[0],net_ms=m[fast],
                        net_over_nio=m[fast]/m[0],save_pct=val,lo_pct=lo,hi_pct=hi,
                        faster_cases=(a[:,0]<a[:,fast]).sum(),n=len(a)))
def score(p,seed,group,plot=False):
    p=p[p.truth.notna()].copy()
    assert (p.valid_hours==6).all()
    err=p[METHODS].to_numpy()*fit['sd']+fit['mu']-p.truth.to_numpy()[:,None]
    assert np.isfinite(err).all()
    rmse=np.sqrt((err*err).mean(0));mae=np.abs(err).mean(0)
    for j,name in enumerate(METHODS):
        quality.append(dict(seed=seed,scope=group,n=len(p),method=name,rmse=rmse[j],mae=mae[j],bias=err[:,j].mean()))
    if plot:
        days=p.day.to_numpy().astype(int)
        e=np.zeros((122,len(METHODS)))
        np.add.at(e,days,err*err)
        idx=blocks(122,7,118878)
        daycount=np.bincount(days,minlength=122)
        den=daycount[idx].sum(1)
        assert (den>0).all()
        sims=np.sqrt(e[idx].sum(1)/den[:,None])
        named={m:[METHODS.index(m)] for m in METHODS if m!='NIOVS'}
        named['min_nn']=list(range(1,7))
        named['min_nn_reserve']=list(range(7,13))
        for name,inds in named.items():
            ref=rmse[inds].min(); net=sims[:,inds].min(1)
            diff=net-sims[:,0]
            lo,hi=np.percentile(100*diff/net,[2.5,97.5])
            a,b=np.percentile(diff,[2.5,97.5])
            comp.append(dict(seed=seed,scope=group,n=len(p),ref=name,actual=METHODS[inds[np.argmin(rmse[inds])]],
                       nio_rmse=rmse[0],ref_rmse=ref,diff=ref-rmse[0],diff_lo=a,diff_hi=b,
                       save_pct=100*(1-rmse[0]/ref),lo_pct=lo,hi_pct=hi))
def analyse_uk(seed):
    cols=f'uk_{seed}_112026_'
    p=pd.read_csv(O/(cols+'pred.csv'))
    c=pd.read_csv(O/(cols+'cost.csv'))
    assert len(p)==122*6*4 and len(c)==122*6*7 and p.truth.isna().eq(p.valid_hours<6).all()
    fst=p[p.h.eq(6)].reset_index(drop=True)
    assert np.array_equal(c[c.method.eq('NIOVS')][['day','site']].values,fst[['day','site']].values)
    summary_cost(c,seed,'UK',fst.index[fst.truth.notna()])
    for n,b in p.groupby('h'):score(b,seed,'h'+str(n),True)
    score(p,seed,'pooled',True)
    complete=p[p.groupby(['day','site']).valid_hours.transform('sum').eq(24)]
    score(complete,seed,'complete_day',True)
    score(fst[fst.n_current.eq(0)],seed,'no_local',True)
    score(fst[fst.n_current.gt(0)],seed,'with_local',True)
    score(fst[fst.n_current.lt(6)],seed,'incomplete',True)
    score(fst[~fst.site.eq('TED2')],seed,'except_TED2',True)
    for code,b in fst.groupby('site'):score(b,seed,'station_'+code)
    for k,b in fst.groupby('n_current'):
        if b.truth.notna().any():score(b,seed,'packets_'+str(k))
    # Reconstruct physical-unit predictions in a separate, convenient file.
    ms=p[['day','site','h','n_current','anchor','triggered','valid_hours','truth']].copy()
    ms.insert(0,'connection_utc',pd.Timestamp('2024-01-01')+pd.to_timedelta(p.t0,unit='h'))
    ms[METHODS]=p[METHODS]*fit['sd']+fit['mu']
    save(ms,'physical_'+str(seed))
if __name__=='__main__':
    race=[];cost=[];quality=[];comp=[]
    seeds=[s for s in [2026,2027,2028] if (O/f'uk_{s}_112026_cost.csv').exists()]
    assert 2026 in seeds
    for seed in seeds:analyse_uk(seed)
    us=pd.read_csv(O/'us_cost.csv')
    assert len(us)==4*56*7
    summary_cost(us,2026,'US',None)
    if (O/'phase_pred.csv').is_file():
        phases=pd.read_csv(O/'phase_pred.csv')
        for h,p in phases.groupby('start_hour'):score(p,2026,'clock_'+str(h),True)
        score(phases,2026,'clock_all',True)
        score(phases[phases.n_current.eq(0)],2026,'clock_no_local',True)
        score(phases[phases.n_current.gt(0)],2026,'clock_with_local',True)
    if (O/'us_holdout_cost.csv').is_file():
        v=pd.read_csv(O/'us_holdout_cost.csv')
        assert len(v)==4*56*8 and v.groupby(['sites','case']).packets.nunique().eq(1).all()
        for op in ['NIOVS','Grouped']:
            summary_cost(v[v.method.isin([op]+NN)],2026,'US2',None,op)
        idx=blocks(56,4,115711);test=[]
        for n,frame in v.groupby('sites'):
            for col in ['eval','total']:
                a=frame.pivot(index='case',columns='method',values=col+'_ns')[['NIOVS','Grouped']].to_numpy()/1.e6
                m=np.median(a,axis=0);reps=np.median(a[idx],axis=1)
                lo,hi=np.percentile(100*(1-reps[:,1]/reps[:,0]),[2.5,97.5])
                test.append(dict(sites=n,metric=col,n=len(a),original_ms=m[0],grouped_ms=m[1],
                        reduction_pct=100*(1-m[1]/m[0]),lo_pct=lo,hi_pct=hi))
        save(test,'grouped_effect')
    for table,name in [(cost,'latency'),(race,'timing_comparison'),(quality,'quality'),(comp,'quality_comparison')]:save(table,name)
    print('Completed',seeds)
    print(pd.DataFrame(race).query('metric=="total"').round(3).to_string(index=False))
    print(pd.DataFrame(comp).query('scope=="h6" and ref in ["min_nn","min_nn_reserve","partial","NIOVS_raw"]').round(3).to_string(index=False))
