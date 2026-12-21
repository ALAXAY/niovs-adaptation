"""Audit of the saved study independent of PyTorch. Run this before a new replay."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,json,sys
ROOT=Path(__file__).resolve().parent
O=ROOT/'out';D=ROOT/'data';M=ROOT/'models'
source=['BDMP','BEX','CLL2','HIL','MY1']
unseen=['CA1','HP1','HRL','KC1','TED2','THUR']
nets=['GRIN','GraFITi','MSAGNN','ImputeFormer','ContiFormer','CSDI']
allm=['NIOVS']+nets
def close(x,y):
    np.testing.assert_allclose(x,y,rtol=2.e-10,atol=2.e-10,equal_nan=True)
def hashes():
    if (ROOT/'SHA256SUMS').exists() and '--no-hash' not in sys.argv:
        lines=(ROOT/'SHA256SUMS').read_text().splitlines()
        for line in lines:
            a,n=line.split('  ',1)
            assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==a,n
        print('Files verified:',len(lines))
def audit():
    assert __debug__,'Use Python without -O'
    hashes()
    fit=json.loads((M/'fit.json').read_text());assert fit['known']==source and not set(source)&set(unseen)
    uk=pd.read_csv(D/'uk_pm25.csv',index_col=0,parse_dates=True)
    assert uk.HORS.isna().all() and len(uk)==8784
    assert (uk.index==pd.date_range('2024-01-01',periods=8784,freq='h')).all()
    x=uk[source].values[:5856];tr=x[:4368]
    close(np.nanmean(tr),fit['mu']);close(np.nanstd(tr),fit['sd'])
    ok=np.isfinite(x.reshape(-1,6,5)).all(axis=(1,2));ok[:3]=False
    assert ok[:728].sum()==fit['n_train']==607 and ok[728:].sum()==fit['n_val']==189
    with np.load(M/'uk_NIOVS.npz') as z:
        assert z['W'].size+z['b'].size==40 and z['pos'].shape==(5,2)
        r=pd.DataFrame(tr).corr(min_periods=100).values
        close(z['cd'],np.sqrt(np.maximum(0,2*(1-np.clip(r,-1,1)))))
        close(fit['rho'],np.median(r[np.triu_indices(5,1)]))
    dates=pd.date_range('2025-01-01',periods=1416,freq='h')
    us=pd.concat([pd.read_csv(D/f,index_col=0,parse_dates=True) for f in ['us_pm25.csv','us_holdout.csv']])
    loc=pd.read_csv(D/'us_stations.csv',dtype={'station':str})
    assert us.shape==(1416,200) and (dates==us.index).all()
    assert list(loc.station)==list(us.columns) and us.columns.is_unique and len(loc[['Latitude','Longitude']].drop_duplicates())==200
    assert us.iloc[:744].notna().mean().min()>=.95
    l=pd.read_csv(O/'latency.csv');q=pd.read_csv(O/'quality.csv')
    for region,seed,fn,cases in [('UK',s,f'uk_{s}_112026_cost.csv',732) for s in (2026,2027,2028)]+[('US',2026,'us_cost.csv',56),('US2',2026,'us_holdout_cost.csv',56)]:
        d=pd.read_csv(O/fn)
        assert set(d.sites)==({6} if region=='UK' else {25,50,100,200})
        ms=allm+(['Grouped'] if region=='US2' else [])
        assert set(d.method)==set(ms) and len(d)==len(ms)*d.sites.nunique()*cases
        g=d.groupby(['sites','case'])
        assert (g.packets.nunique()==1).all() and (g.order.nunique()==len(ms)).all() and (g.method.nunique()==len(ms)).all()
        assert (d.add_ns+d.first_ns==d.total_ns).all() and (d.eval_ns+d.ingest_ns==d.first_ns).all()
        assert (d[['add_ns','eval_ns','ingest_ns']]>0).all().all() and np.isfinite(d.checksum).all()
        delta={'MSAGNN':24,'GraFITi':48,'ContiFormer':48,'ImputeFormer':48}
        assert ((d.count_after-d.count_before)==d.method.map(lambda m:delta.get(m,0))).all()
        for (size,method),a in d.groupby(['sites','method']):
            tab=l[(l.region==region)&(l.seed==seed)&(l.sites==size)&(l.method==method)&(l.scope=='all')]
            assert len(tab)>0
            close(tab.total_p50_ms,a.total_ns.median()*1.e-6)
            close(tab.total_p95_ms,a.total_ns.quantile(.95)*1.e-6)
        if region=='US2':
            a=d.pivot(index=['sites','case'],columns='method',values='checksum')
            assert a.NIOVS.equals(a.Grouped)
    h=pd.read_csv(O/'parity.csv')
    assert len(h)==4*68 and h.unique_anchor.max()<=25
    assert (h[['arrays_equal','raw_equal','output_equal']]==1).all().all()
    codes=source+unseen;z=uk[codes].values
    delays=np.stack([np.random.default_rng(np.random.SeedSequence([112026,i])).geometric(.15,len(z))-1 for i in range(11)],axis=1)
    for s in [2026,2027,2028,0]:
        p=pd.read_csv(O/(f'uk_{s}_112026_pred.csv' if s else 'phase_pred.csv'))
        assert len(p)==2928 and set(p.site)==set(unseen)
        idx=p.t0.to_numpy()[:,None]+p.h.to_numpy()[:,None]-6+np.arange(6)
        assert idx.min()>=5856 and idx.max()==8783
        m=np.array([codes.index(code) for code in p.site])[:,None]
        arr=z[idx,m]
        assert np.array_equal(p.valid_hours,np.isfinite(arr).sum(1))
        close(p.truth,arr.mean(1))
        assert np.array_equal(p.n_current,(np.isfinite(arr)&(delays[idx,m]+np.arange(6)<6)).sum(1))
        first=p.h.eq(6)
        assert ((p.loc[first,'triggered']==1)==p.loc[first,'n_current'].eq(0)).all()
        if s:
            assert p.loc[first,'truth'].count()==643 and p.loc[first&p.n_current.eq(0),'truth'].count()==26
            if s==2026:ref=p
            else:
                for c in ['NIOVS','NIOVS_raw','partial','hil_fixed','truth','triggered','n_current']:close(ref[c],p[c])
            for k in nets:assert (M/f'{k}_{s}.pt').stat().st_size>0
        assert p.truth.count()==2549
        valid=p[first&p.truth.notna()]
        subset=q[(q.seed==(s or 2026))&(q.scope==('h6' if s else 'clock_all'))].set_index('method')
        for method,row in subset.iterrows():
            e=valid[method]*fit['sd']+fit['mu']-valid.truth
            close(np.sqrt((e*e).mean()),row.rmse);close(e.abs().mean(),row.mae)
    print('Verified UK/US source splits, delays, target values, RMSE, MAE, latency, parameter increments and grouped equivalence.')
if __name__=='__main__':audit()
