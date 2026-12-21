"""Check stored measurements and optionally repeat all station-removal calculations."""
from pathlib import Path
import hashlib,sys,subprocess,csv,tempfile
import numpy as np
here=Path(__file__).resolve().parent
def table(f):
    with f.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))
def data(file):return table(here/'data'/(file+'.csv'))
def summary(a,b,**kwargs):
    return next(r for r in a if all(r[k]==v for k,v in kwargs.items()))[b]
def check(x,y,tol=1.e-10):
    np.testing.assert_allclose(np.asarray(x,dtype=float),np.asarray(y,dtype=float),atol=tol,rtol=tol)
def run():
    digest=here/'SHA256SUMS'
    if digest.exists():
        for ln in digest.read_text().splitlines():
            h,name=ln.split('  ',1)
            if hashlib.sha256((here/name).read_bytes()).hexdigest()!=h:raise ValueError(name)
    subprocess.run([sys.executable,'-B',str(here/'replay/verify_exp9.py')],check=True)
    timing=data('latency_summary')
    pairs=data('pairs')
    training=data('exp7_tuning_summary')
    operators=[x for x in data('source_training_cost') if x['method'].startswith('NIOVS')]
    if len(operators)!=1:raise ValueError('Missing operator timing')
    opmedian=float(operators[0]['one_training_median_s'])
    opsum=60*float(operators[0]['protocol_min'])
    for row in data('cloud_training'):
        method=row['method']
        fits=[u for u in training if u['model']=='Causal_'+method and u['role']!='base']
        sel=[float(u['train_s']) for u in fits if u['selected']=='True']
        if len(fits)!=20 or len(sel)!=15:raise ValueError('training protocol')
        median=np.median([float(u['train_s']) for u in fits if u['selected']=='True' and u['seed']=='2026'])
        check(median,row['first_seed_median_s'])
        check(median/opmedian,row['first_seed_ratio'])
        check(np.median(sel)/opmedian,row['all_selected_ratio'])
        check(float(row['protocol_s'])/opsum,row['protocol_ratio'])
        check(np.median(sel),row['all_selected_median_s'])
        check(sum(float(u['train_s']) for u in fits),row['protocol_s'])
    print('Table 3: checked 120 training records.')
    for t in ['beijing_A','hil_A']:
        name=t.replace('_','/')
        records=[x for x in data('latency_'+t) if x['rep']=='0' and x['mode']=='packet']
        for r in [e for e in timing if e['unit']==name and e['mode']=='packet']:
            a=[x for x in records if x['method']==r['method']]
            if len(a)!=int(r['n']):raise ValueError('missing timestamps')
            if not all(int(x['total_ns'])==int(x['decision_ns'])+int(x['update_ns']) for x in a):
                raise ArithmeticError('timeline')
            check(np.percentile([int(x['total_ns'])/1e6 for x in a],[50,95]),[r['p50_ms'],r['p95_ms']])
        legacy=data('legacy_'+t)
        for m in ('full_history','slice_24h'):
            check(np.median([int(x['total_ns']) for x in legacy if x['method']==m])/1e6,
                summary(data('legacy_summary'),'p50_ms',unit=name,method=m))
        print(t,'Tables 4–5: verified latency summaries.')
        sn=here/'replay/snapshot'
        score=np.load(sn/(t+'_grids.npz'),allow_pickle=False)['score']
        y=np.load(here/'replay/results/portable'/('score_'+t+'.npz'),allow_pickle=False)['target'][score]
        n,_,M,T=y.shape
        gen=np.random.default_rng(29032026)
        ii=(gen.integers(n,size=(4000,(n+3)//4,1))+np.arange(4)).reshape(4000,-1)[:,:n]%n
        def boot(method,count):
            preds=np.load(sn/(t+'_'+method+'.npz'),allow_pickle=False)['y'].astype('float64')
            v=np.stack([preds[:,:,j+1,j,:] for j in range(M)],axis=2)
            means=np.mean((v[:,:count]-y[:,:count])**2,axis=(1,2,3))
            return np.sqrt(np.r_[means.mean(),means[ii].mean(axis=1)])
        for model,phase,k in [('static_k','outage24',4),('local_only','outage24',4),('GRIN','first12',2)]:
            dif=100*(1-boot('NIOVS',k)/boot(model,k))
            obs=[summary(pairs,s,unit=t,ref=model,phase=phase) for s in ['rmse_reduction_pct','lower','upper']]
            check(np.r_[dif[0],np.percentile(dif[1:],[2.5,97.5])],obs)
        print(t,'Table 8 and Discussion: paired 95% intervals match.')
    if '--full' in sys.argv:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable,'-B',str(here/'diagnose.py'),str(here/'replay'),tmp],check=True)
            for fn in sorted((here/'diagnostics').glob('*.csv')):
                a=table(fn);b=table(Path(tmp)/fn.name)
                if len(a)!=len(b):raise ValueError(fn.name)
                for ra,rb in zip(a,b):
                    for field in ra:
                        if ra[field]!=rb[field]:
                            check(ra[field],rb[field],1.e-9)
                print('Recalculated',fn.name)
    print('PASS')
if __name__=='__main__':run()

