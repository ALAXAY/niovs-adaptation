"""Independent timing check. Unused EPA dates, original and grouped operator and all six models."""
from bench import *
from grouped import Grouped24
def parity(p,case):
    orig=p['NIOVS']
    new=p['Grouped']
    x,y=orig[1].arrays(),new[1].arrays()
    assert list(x)==list(y)
    assert all(np.array_equal(x[k],y[k]) for k in x),case
    for k in [2,3]:assert np.array_equal(orig[k],new[k]),case
    return len(np.unique(y['s_star_p0']))

@torch.inference_mode()
def repeat(smoke=False):
    dat=pd.concat([pd.read_csv(D/n,index_col=0,parse_dates=True) for n in ['us_pm25.csv','us_holdout.csv']])
    loc=pd.read_csv(D/'us_stations.csv',dtype={'station':str})
    assert list(loc.station)==list(dat.columns)
    assert (dat.index==pd.date_range('2025-01-01',periods=24*59,freq='h')).all()
    loc=loc[['Latitude','Longitude']].to_numpy()
    rng=random.Random(49311)
    cfg=json.loads((MOD/'fit.json').read_text())
    raw=dat.to_numpy();dly=delays(*raw.shape,113025)
    first=1080
    out=[];audit=[]
    for num in [25,50,100,200]:
        n=num-1;season=raw[:744,:n];z=(raw[:,:num]-np.nanmean(season))/np.nanstd(season)
        xy=coords(loc[:num],loc[:n]);hp,rho=basegraph(season,xy[:n])
        K=NIOVS(**hp).K
        mods=load_models(xy[:n],K)
        models=MODELS[:]+['Grouped']
        msg=series(z,dly[:,:num])
        base={'NIOVS':Strict24(n),'network':Window(n),'Grouped':Grouped24(n)}
        start=first-(12 if not smoke else 1)*6
        for j in range(start//6-4,len(msg)):
            t0=6*j
            e=select(msg[j],n)
            if t0>=start:
                ev=as_messages(select(msg[j],n,n,t0));rng.shuffle(models)
                predictions={}
                for order,label in enumerate(models):
                    name='NIOVS' if label=='Grouped' else label
                    b=base[label if label in base else 'network']
                    c=(t0-first)//6
                    p=pair(b,name,mods[name],c,xy[:n],xy[n],K,cfg['scale'],rho,ev,t0+6,True)
                    predictions[label]=p[:4]
                    if t0>=first:
                        vals=p[-1];vals['method']=label
                        out.append(dict(**vals,order=order,t=t0))
                shared_check(predictions,t0,n)
                unique=parity(predictions,c)
                audit.append(dict(sites=num,case=c,t=t0,unique_anchor=unique,
                    outputs=num,arrays_equal=1,raw_equal=1,output_equal=1))
                if smoke and t0>=first:break
            for b in base.values():b.ingest(t0+6,e)
        print('EPA follow-up',num,'rows',len(out),flush=True)
    if not smoke:
        dump(O/'us_holdout_cost.csv',out)
        dump(O/'parity.csv',audit)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--smoke',action='store_true')
    smoke=a.parse_args().smoke
    env=info()
    if not smoke:(O/'environment_repeat.json').write_text(json.dumps(env,indent=2))
    repeat(smoke)
