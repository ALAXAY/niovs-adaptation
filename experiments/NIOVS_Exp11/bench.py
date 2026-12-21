"""Paired end-to-end replay on the CPU. Each case gets a fresh model copy outside timing.
The copy is for independence of trials only, not part of deployment."""
from extend import *
import random,platform,argparse,gc
def affinity():
    if hasattr(os,'sched_getaffinity'):
        try:
            allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{allowed[min(2,len(allowed)-1)]})
            return sorted(os.sched_getaffinity(0))
        except OSError:pass
    return []
def info():
    from threadpoolctl import threadpool_info
    cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown') if Path('/proc/cpuinfo').exists() else platform.processor()
    t=dict(affinity=affinity(),cpu=cpu,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,
           threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),pools=[(r['internal_api'],r['num_threads']) for r in threadpool_info()])
    print(t,flush=True)
    return t

def pair(start,name,old,key,xy,x,K,hp,rho,messages,t,check):
    # Isolate experiments. This duplicates a fitted checkpoint, not an adaptation operation.
    m=copy.deepcopy(old)
    a=clock()
    b,loc,kk=append(m,name,start,xy,x,K,hp,rho)
    joined=clock()
    receive(b,t,messages)
    posted=clock()
    pred,raw=read(m,name,b)
    end=clock()
    if check:check_append_after(name,m,old,b,start,loc,x,kk,K)
    assert pred.shape==(start.M+1,1) and np.isfinite(pred).all()
    return m,b,pred,raw,dict(case=key,method=name,sites=m.M,packets=len(messages),add_ns=joined-a,
        ingest_ns=posted-joined,eval_ns=end-posted,first_ns=end-joined,total_ns=end-a,
        count_before=parameters(old,name),count_after=parameters(m,name),buffer_B=b.state_bytes(),
        checksum=float(np.sum(pred,dtype=float)))
def check_append_after(name,m,old,b,start,loc,x,kk,K):
    assert np.array_equal(loc[-1],x) and m.M==b.M==start.M+1
    if kk is not None:assert np.array_equal(kk[:-1,:-1],K)
    empty=memory_plus(start)
    check_append(name,m,old,empty,start)

def shared_check(data,pre,q):
    # All seven methods see the same measured packets. Missing values cannot be scored as zero.
    ref=data['NIOVS'][1]
    reference=ref.grid()
    assert not ((ref.a[:,-1,0]>=0)&(ref._hour<pre)).any()
    for name,(m,b,_,_) in data.items():
        if name=='NIOVS':continue
        assert all(np.array_equal(g,r) for g,r in zip(b.grid(),reference))
        assert not ((b.a[:,-1,0]>=0)&(b._hour<pre)).any()
    assert np.all(ref.a<ref.closed)

def estimate_rows(dataset,day,q,j,opkey,ci,tt):
    m,b,y,raw=dataset['NIOVS']
    a=b.arrays()
    s=a['s_star_p0'][0];age=a['age_p0'][0].astype(int)
    k=float(a['k_avail_bin'][0,-1])
    pred=dict(day=day,site=UNKNOWN[q-len(KNOWN)],h=(j+1)*6,n_current=int(round(k*6)),t0=tt,
              anchor=int(s[-1]>=0),triggered=int((s[-1]<0) and (k==0) and (m.K[-1]@(m.gamma[age]*(s>=0))>1e-9)))
    for name,(_,buf,r,u) in dataset.items():
        pred[name]=float(r[-1,0])
        if name!='NIOVS':pred[name+'_reserve']=float(restore(m,a,u.astype(float))[-1,0])
    pred['NIOVS_raw']=float(raw[-1,0])
    us=copy.copy(m);us.W=opkey.W;us.b=opkey.b
    pred['hil_fixed']=float(restore(us,a,us.predict_arrays(a))[-1,0])
    w=m.K[-1]*m.gamma[age]*(s>=0)
    z=a['z_anchor'][0,:,0]
    near=float(w@z/w.sum()) if w.sum()>1.e-9 else 0.
    pred['spatial']=near
    pred['partial']=float(a['y_part'][0,-1,0]) if k>0 else near
    pred['k_temp']=float(k)
    return pred

@torch.inference_mode()
def british(seed=2026,delay_seed=112026,smoke=False):
    conf=json.loads((MOD/'fit.json').read_text())
    raw,loc=uk()
    B=len(KNOWN)
    xy=coords(loc,loc[:B]);cfg_mu=conf['mu'];cfg_sd=conf['sd']
    messages=series((raw-cfg_mu)/cfg_sd,delays(*raw.shape,delay_seed))
    mods=base_models(seed);op=mods['NIOVS'];K=op.K
    assert np.array_equal(np.load(MOD/'uk_NIOVS.npz')['pos'],xy[:B])
    frozen=NIOVS.from_npz(ROOT/'original/hil_A_1x.npz')
    models=MODELS[:];rng=random.Random(991+seed)
    prev={'NIOVS':Strict24(B),'network':Window(B)}
    results=[];costs=[]
    cursor=(TEST-24)//6
    for d,t0 in enumerate(range(TEST,len(raw),24)):
        while cursor<t0//6:
            e=select(messages[cursor],B)
            for b in prev.values():b.ingest(6*(cursor+1),e)
            cursor+=1
        assert all(np.array_equal(a,b) for a,b in zip(prev['NIOVS'].grid(),prev['network'].grid()))
        for q in range(B,len(xy)):
            key=d*len(UNKNOWN)+q-B
            steps=[as_messages(select(e,B,q,t0)) for e in messages[cursor:cursor+4]]
            # No packets sampled by the new sensor before t0.
            for seq in steps:
                assert all(event[1]!=B or event[0]>=t0 for event in seq)
            if key==0:
                for rep in range(2 if smoke else 16):
                    rng.shuffle(models)
                    for name in models:
                        mcopy=copy.deepcopy(mods[name]);pr=prev['NIOVS' if name=='NIOVS' else 'network']
                        b,_,_=append(mcopy,name,pr,xy[:B],xy[q],K,conf['scale'],conf['rho'])
                        check_append(name,mcopy,mods[name],b,pr)
                        receive(b,t0+6,steps[0]);read(mcopy,name,b)
            rng.shuffle(models);data={}
            for order,name in enumerate(models):
                z=pair(prev['NIOVS' if name=='NIOVS' else 'network'],name,mods[name],key,xy[:B],xy[q],K,
                    conf['scale'],conf['rho'],steps[0],t0+6,True)
                data[name]=z[:4];costs.append(dict(**z[-1],order=order,day=d,site=UNKNOWN[q-B]))
            for j in range(4):
                if j:
                    for name in MODELS:
                        m,b,_,_=data[name]
                        receive(b,t0+6*(j+1),steps[j])
                        data[name]=(m,b,*read(m,name,b))
                shared_check(data,t0,q)
                results.append(estimate_rows(data,d,q,j,frozen,key,t0))
        if d%15==0:print('UK',seed,d+1,'days',len(costs),'timings',flush=True)
        if smoke and d==0:break
    prefix=('smoke' if smoke else 'uk')+'_'+str(seed)+'_'+str(delay_seed)
    # Retrospective targets are evaluated only after all predictions.
    for row in results:
        t=row['t0']+row['h']
        target=raw[t-6:t,B+UNKNOWN.index(row['site'])]
        row['valid_hours']=int(np.isfinite(target).sum())
        row['truth']=float(target.mean()) if row['valid_hours']==6 else ''
    dump(O/(prefix+'_pred.csv'),results);dump(O/(prefix+'_cost.csv'),costs)
    print(prefix,'done',len(results),'pred rows',flush=True)

@torch.inference_mode()
def american(smoke=False):
    dat=pd.read_csv(D/'us_pm25.csv',index_col=0,parse_dates=True)
    loc=pd.read_csv(D/'us_stations.csv',dtype={'station':str})
    assert list(loc.station)==list(dat.columns)
    loc=loc[['Latitude','Longitude']].to_numpy()
    dims=[25,50,100,200];out=[]
    rng=random.Random(49310)
    cfg=json.loads((MOD/'fit.json').read_text())
    raw=dat.to_numpy();dly=delays(*raw.shape,113025)
    assert dat.index[744]==pd.Timestamp('2025-02-01')
    for num in dims:
        n=num-1;season=raw[:744,:n];z=(raw[:,:num]-np.nanmean(season))/np.nanstd(season)
        xy=coords(loc[:num],loc[:n]);hp,rho=basegraph(season,xy[:n])
        K=NIOVS(**hp).K
        mods=load_models(xy[:n],K)
        assert len(mods)==7
        models=MODELS[:]
        msg=series(z,dly[:,:num])
        # Twelve warm-up windows on 29-31 January. Each scored case starts with n active stations.
        base={'NIOVS':Strict24(n),'network':Window(n)}
        start=744-(12 if not smoke else 1)*6
        for j in range(start//6-4,len(msg)):
            t0=6*j
            e=select(msg[j],n)
            if t0>=start:
                ev=as_messages(select(msg[j],n,n,t0));rng.shuffle(models)
                predictions={}
                for order,name in enumerate(models):
                    p=pair(base['NIOVS' if name=='NIOVS' else 'network'],name,mods[name],(t0-744)//6,
                      xy[:n],xy[n],K,cfg['scale'],rho,ev,t0+6,t0 in [start,744,768])
                    predictions[name]=p[:4]
                    if t0>=744:out.append(dict(**p[-1],order=order,t=t0))
                shared_check(predictions,t0,n)
                if smoke and t0>=744:break
            for b in base.values():b.ingest(t0+6,e)
        print('EPA',num,'rows',len(out),flush=True)
        dump(O/('smoke_us.csv' if smoke else 'us_cost.csv'),out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('region',choices=['uk','us','all'])
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--delay',type=int,default=112026)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    env=info()
    if not a.smoke:(O/'environment.json').write_text(json.dumps(env,indent=2))
    if a.region in ['all','uk']:british(a.seed,a.delay,a.smoke)
    if a.region in ['all','us']:american(a.smoke)
