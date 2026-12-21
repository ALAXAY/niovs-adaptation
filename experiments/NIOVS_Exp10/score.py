"""Scoring is a separate pass, after the causal replay. NumPy is the only dependency."""
from pathlib import Path
import csv,sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'replay'))
from adapt_replay import NETS,TAGS,RES,np
OD=ROOT/'result'
def store(path,rows):
    with (OD/path).open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def resample(n,l=4,draws=4000):
    rng=np.random.default_rng(29032026)
    ids=(rng.integers(n,size=(draws,(n+l-1)//l,1))+np.arange(l)).reshape(draws,-1)[:,:n]%n
    freq=np.zeros((draws,n),int)
    np.add.at(freq,(np.arange(draws)[:,None],ids),1)
    return np.vstack((np.ones(n),freq))
def compare(tag,size):
    with np.load(OD/(tag+'_gap'+str(size)+'.npz')) as f:
        a={k:f[k] for k in f.files}
    with np.load(RES/'portable'/('score_'+tag+'.npz')) as f:
        assert f['omega'][a['score']].all()
        y=f['target'][a['score']][:,:,a['groups'],:]
    assert y.shape==a['reserve'].shape
    ne=len(y)
    methods=['original','reserve','uniform','always']+([w+s for w in NETS for s in ('','_plus')] if size==1 else [])
    mse={k:((a[k]-y[:,:a[k].shape[1]])**2).mean(axis=(2,3,4)) for k in methods}
    rows=[];eps=[];control=[]
    for k in methods:
        for u in range(ne):
            for j,val in enumerate(mse[k][u]):
                eps.append(dict(tag=tag,loss=size,period=u,t0=a['start'][u],h=(j+1)*6,method=k,mse=val))
    weights={l:resample(ne,l) for l in [2,4,8]}
    for label,sl in [('h01_24',slice(0,4)),('h25_48',slice(4,8)),('h01_48',slice(0,8))]+[('at_%02dh'%(6*j),slice(j-1,j)) for j in range(1,9)]:
        keys=[k for k in methods if sl.stop<=mse[k].shape[1]]
        losses=np.stack([mse[k][:,sl].mean(axis=1) for k in keys],axis=1)
        for l in ([2,4,8] if label in ('h01_24','h25_48','h01_48','at_24h') else [4]):
            result=np.sqrt((weights[l]@losses)/ne)
            repair=result[:,keys.index('reserve')]
            for col,k in enumerate(keys):
                comp=result[:,col]
                gain=100*(1-repair/comp)
                low,high=np.percentile(gain[1:],[2.5,97.5])
                rows.append(dict(tag=tag,loss=size,periods=ne,scenarios=ne*len(a['groups']),phase=label,block=l,
                  ref=k,rmse_ref=comp[0],rmse_reserve=repair[0],reduction_pct=gain[0],lo=low,hi=high,
                  trigger_count=int(a['eligible'][:,sl].sum()),targets=int(a['eligible'][:,sl].size),
                  max_other_change=float(a['max_other_change'])))
    for station in range(a['groups'].max()+1):
        for case in ['original','reserve','uniform','always']:
            pos=a['groups']==station
            sq=((a[case]-y)**2)[:,:4][:,:,pos]
            control.append(dict(tag=tag,loss=size,station=station,method=case,rmse24h=np.sqrt(sq.mean())))
    return rows,eps,control

if __name__=='__main__':
    rows=[];ep=[];stats=[]
    for tag in TAGS:
        for count in (1,2):
            r,e,b=compare(tag,count);rows+=r;ep+=e;stats+=b
    store('comparisons.csv',rows);store('periods.csv',ep);store('stations.csv',stats)
    for r in rows:
        if r['phase']=='h01_24' and r['block']==4:
            print(r['tag'],r['loss'],r['ref'],*(round(r[k],5) for k in ['rmse_ref','rmse_reserve','reduction_pct','lo','hi']))
