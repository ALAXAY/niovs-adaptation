"""Initial UK fit uses only the five reference sites through 31 August.
One optional model per invocation. Independent of the timed reconfiguration."""
from common import *
import argparse
def prepare(dest):
    raw,latlon=uk(True)
    raw=raw[:TEST]
    train=raw[:LIM]
    mu,sd=np.nanmean(train),np.nanstd(train)
    y=(raw-mu)/sd
    pos=coords(latlon,latlon)
    cfg,rho=basegraph(train,pos)
    op=NIOVS(**cfg)
    # Extract original features exactly with the identity readout.
    identity=copy.copy(op);identity.W=np.eye(len(op.W));identity.b=np.zeros(len(op.W))
    buf=Strict24(len(KNOWN));data=[]
    for j,e in enumerate(series(y,delays(*y.shape,112026))):
        t=(j+1)*6;buf.ingest(t,e)
        if t<24:continue
        target=y[t-6:t]
        if not np.isfinite(target).all():continue
        a=buf.arrays()
        phi=identity.predict_arrays(a)
        np.testing.assert_allclose(phi@op.W+op.b,op.predict_arrays(a),atol=1.e-10,rtol=0.)
        data.append((t,phi,*[w[0] for w in buf.grid()],target.mean(0)[:,None]))
    ts,phi,x,mask,lag,yy=map(np.stack,zip(*data))
    fit=ts<=LIM;val=~fit
    assert ts.max()<=TEST and fit.sum()>100 and val.sum()>30
    print('train/val',fit.sum(),val.sum(),'rho prior',rho,'scale',mu,sd,flush=True)
    A=phi[fit].reshape(-1,phi.shape[2]);B=yy[fit].reshape(-1,1)
    a=A.mean(0);b=B.mean(0);A=A-a;B=B-b
    choices=[]
    for lam in (1.e-6,1.e-5,1.e-4,1.e-3,1.e-2,.1,1.):
        coef=np.linalg.solve(A.T@A+lam*len(A)*np.eye(A.shape[1]),A.T@B)
        intercept=b-a@coef
        err=np.sqrt(np.mean((phi[val]@coef+intercept-yy[val])**2))
        choices.append((err,lam,coef,intercept))
    err,lam,cfg['W'],cfg['b']=min(choices,key=lambda x:x[0])
    np.savez(MOD/'uk_NIOVS.npz',**cfg)
    np.savez_compressed(dest,x=x,mask=mask,lag=lag,y=yy.astype(np.float32),K=op.K,fit=fit)
    cfg2=dict(known=KNOWN,mu=float(mu),sd=float(sd),rho=rho,scale=cfg['hp'].tolist(),n_train=int(fit.sum()),n_val=int(val.sum()),ridge=lam,grid=[dict(lam=ll,rmse_std=e) for e,ll,_,_ in choices],val_rmse_std=float(err))
    (MOD/'fit.json').write_text(json.dumps(cfg2,indent=2))
def fitnet(name,dest,seed):
    torch.manual_seed(seed)
    with np.load(dest) as a:
        tr=np.where(a['fit'])[0];va=np.where(~a['fit'])[0];args=[torch.from_numpy(a[k]) for k in ['x','mask','lag','y']]
        model=build(name,a['K'])
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,40)
    best=np.inf;stats=[]
    def batches(ids):
        for j in range(0,len(ids),64):
            ix=ids[j:j+64]
            yield [x[ix] for x in args]
    rng=np.random.default_rng(seed)
    for ep in range(1,41):
        model.train()
        for x,m,l,y in batches(rng.permutation(tr)):
            opt.zero_grad(set_to_none=True)
            loss=model.training_loss(x,m,l,y) if name=='CSDI' else ((model(x,m,l)-y)**2).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
        schedule.step()
        with torch.inference_mode():
            model.eval()
            err=float(torch.cat([(model(x,m,l)-y)**2 for x,m,l,y in batches(va)],0).mean().sqrt())
        stats.append(dict(model=name,seed=seed,epoch=ep,rmse_val_std=err))
        if err<best:
            best,at=err,ep
            keep={k:v.detach().clone() for k,v in model.state_dict().items()}
        print(name,seed,ep,round(err,6),flush=True)
        if ep-at>=8:break
    torch.save(keep,MOD/(name+'_'+str(seed)+'.pt'))
    dump(MOD/(name+'_'+str(seed)+'.csv'),stats)
    print('done',name,'best',at,best,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name',choices=['prepare','all']+NETS)
    parser.add_argument('--cache',type=Path,default=ROOT/'fit_tmp.npz')
    parser.add_argument('--seed',type=int,default=2026)
    args=parser.parse_args()
    if args.name in ('prepare','all'):prepare(args.cache)
    for name in NETS if args.name=='all' else [args.name]:
        if name in NETS:fitnet(name,args.cache,args.seed)
