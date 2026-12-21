"""Verify the saved experiment without network, PyTorch or access to the original project."""
from pathlib import Path
import os,csv,hashlib
base=Path(__file__).resolve().parent
def table(filename):
    with (base/'snapshot'/filename).open(encoding='utf8') as f:return list(csv.DictReader(f))
def require(condition,detail):
    if not condition:raise ValueError(detail)
def validate():
    import numpy as np
    tests=table('checks.csv')
    rows=table('rmse.csv')
    timings=table('switches.csv')
    summary=table('switch_summary.csv')
    require(len(tests)==24 and len(rows)==288 and len(timings)==1460,'missing measurements')
    for tag,count,n in [('beijing_A',60,12),('hil_A',148,5)]:
        with np.load(base/'snapshot'/(tag+'_grids.npz'),allow_pickle=False) as f:
            keys,t0=f['score'],f['start']
        require(keys.shape==(count,8) and np.min(np.diff(t0))>=54,'schedule')
        with np.load(base/'results'/'portable'/('score_'+tag+'.npz'),allow_pickle=False) as f:
            y=f['target'][keys]
            require(f['omega'][keys].all(),'score mask')
        stations=np.arange(n)
        assert_column=0
        for test in tests:
            if test['unit']!=tag:continue
            method=test['model']
            with np.load(base/'snapshot'/(tag+'_'+method+'.npz'),allow_pickle=False) as f:
                require(np.array_equal(t0,f['start']),'inconsistent start')
                all_y=f['y'].astype(float)
            np.testing.assert_allclose(all_y[:,7]-all_y[:,7,:1],0.,atol=1.e-10,rtol=0)
            # Explicit sensor loop avoids the indexing used in adapt_stats.
            z=np.stack([all_y[:,:,q+1,q,:] for q in stations],axis=2)
            for phase,steps in [('outage24',slice(4)),('first12',slice(2)),('last12',slice(2,4)),('restore24',slice(4,8))]:
                r,=[v for v in rows if v['unit']==tag and v['phase']==phase and v['method']==method]
                for k,w in [('base',all_y[:,:,0]),('affected',z)]:
                    tmp=w[:,steps]-y[:,steps]
                    val=np.linalg.norm(tmp.ravel())/np.sqrt(tmp.size)
                    np.testing.assert_allclose(val,float(r[k]),rtol=1e-11,atol=1e-12)
                    assert_column+=1
        require(assert_column==96,tag)
        q,=[v for v in summary if v['unit']==tag]
        logs=[v for v in timings if v['unit']==tag]
        require(len(logs)==n*count,'missing switch')
        for field in ['remove','rejoin']:
            data=[int(v[field+'_ns'])/1.e6 for v in logs]
            for p in [50,95]:
                np.testing.assert_allclose(np.percentile(data,p),float(q[field+'_p%d_ms'%p]),rtol=1e-12)
        for key in ['delta_at_24h','delta_return']:
            require(max(abs(float(row[key])) for row in logs)<1.e-10,key)
        print(tag,assert_column,'paired RMSE values checked,',len(logs),'removals and returns checked')
    print('PASS')
if __name__=='__main__':
    files=(base/'SHA256SUMS').read_text(encoding='utf8').splitlines()
    for item in files:
        h,n=item.split('  ',1)
        fn=(base/n).resolve()
        require(base in fn.parents and hashlib.sha256(fn.read_bytes()).hexdigest()==h,n)
    print('Verified SHA-256 for',len(files),'files')
    validate()
