"""Per-station paired scoring and time-clustered sensitivity analysis.
No targets are loaded in adapt_replay. This module reads only completed predictions.
"""
from adapt_replay import *
from math import sqrt
import hashlib
def read(p,**kw):
    with np.load(p,allow_pickle=False) as h:return tuple(h[k] for k in kw['fields'])
def load(tag,suffix,*names):
    return read(OUT/(tag+'_'+suffix+'.npz'),fields=names)
def save(dest,records):
    if not records:return
    with (OUT/dest).open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
def report(models):
    phases={'outage24':slice(0,4),'first12':slice(0,2),'last12':slice(2,4),'restore24':slice(4,8)}
    phases.update({('outage' if j<4 else 'restore')+'_h'+str((j%4+1)*6):slice(j,j+1) for j in range(8)})
    summary=[];epi=[];pairs=[];tests=[];changes=[];by_station=[]
    for tag in TAGS:
        start,score,ndrop=load(tag,'grids','start','score','totals')
        E,M=ndrop.shape
        target,omega,gold=read(RES/'portable'/('score_'+tag+'.npz'),fields=['target','omega','gold'])
        assert omega[score].all() and np.all(np.diff(start)>=54)
        y=target[score]
        assert np.isfinite(y).all() and y.shape[:3]==(E,8,M)
        idx=np.arange(M)
        real={};control={}
        ctx,ref=load(tag,'state','data','start')
        assert np.array_equal(start,ref)
        diagonal=ctx[:,:,idx+1,idx,:]
        for j in range(8):
            changes.append(dict(unit=tag,phase='outage' if j<4 else 'restored',hours=(j%4+1)*6,
                k=diagonal[:,j,:,0].mean(),age=diagonal[:,j,:,1].mean(),
                graph_coverage=diagonal[:,j,:,2].mean(),fixed_k=diagonal[:,j,:,3].mean(),
                no_local_anchor_fraction=(diagonal[:,j,:,1]==24).mean()))
        for name in models:
            v,tt=load(tag,name,'y','start')
            assert np.array_equal(start,tt) and v.shape==(E,8,M+1,M,y.shape[-1])
            if name=='NIOVS':np.testing.assert_allclose(v[:,:,0],gold[score],atol=1.e-10,rtol=0.)
            if name in NETS+['NIOVS']:
                with (RES/('latency_'+tag+'.csv')).open(encoding='utf8') as f:
                    lookup={int(r['window']):float(r['checksum']) for r in csv.DictReader(f)
                        if r['rep']=='0' and r['mode']=='packet' and r['method']==name}
                z=np.array([lookup[int(i)] for i in score.ravel()]).reshape(E,8)
                delta=float(np.max(abs(z-np.sum(v[:,:,0],axis=(-1,-2),dtype=float))))
                # CPU-specific float32 differences may arise on a different backend.
                if delta>1.e-4:print('WARNING: exp8 checksum differs',name,tag,delta)
            else:delta=''
            v=v.astype(float)
            diff=np.max(abs(v[:,-1]-v[:,-1,:1]))
            tests.append(dict(unit=tag,model=name,base_sum_maxdiff=delta,restore_h24_maxdiff=diff,
                periods=E,sensor_trials=E*M,drop_count_sum=ndrop.sum(),eval_timestamps=score.size))
            se=np.mean((v-y[:,:,None,:,:])**2,axis=-1)
            off=se[:,:,idx+1,idx]
            on=se[:,:,0,:]
            rest=(se[:,:,1:,:].sum(axis=-1)-off)/(M-1)
            rest0=(on.sum(axis=-1,keepdims=True)-on)/(M-1)
            real[name]=off;control[name]=on
            for key,sl in phases.items():
                rr=[]
                for fields in [on,off,rest0,rest]:rr.append(np.sqrt(fields[:,sl,:].mean()))
                r0,r1,n0,n1=rr
                summary.append(dict(unit=tag,phase=key,method=name,periods=E,station_trials=M*E,
                    windows_targets=off[:,sl].size,base=r0,affected=r1,absolute_loss=r1-r0,
                    relative_loss_pct=100*(r1/r0-1),others_base=n0,others_affected=n1,others_loss=n1-n0))
                if key in ['outage24','restore24']:
                    for q in idx:
                        by_station.append(dict(unit=tag,phase=key,method=name,sensor=q,
                                base=np.sqrt(on[:,sl,q].mean()),affected=np.sqrt(off[:,sl,q].mean())))
                    for a in range(E):
                        epi.append(dict(unit=tag,method=name,phase=key,episode=a,t0=int(start[a]),
                                      base_mse=on[a,sl].mean(),affected_mse=off[a,sl].mean(),
                                      others_clean_mse=rest0[a,sl].mean(),others_bad_mse=rest[a,sl].mean()))
            print(tag,name,*[round(np.sqrt(r[:,s,:].mean()),5) for r,s in [(on,slice(0,4)),(off,slice(0,4)),(off,slice(0,2)),(off,slice(2,4)),(off,slice(4,8))]])
        rng=np.random.default_rng(29032026)
        # Keep every station and all horizons in the same time cluster. Consecutive blocks
        # of four consecutive eligible periods preserve part of the short-term dependence.
        ids=(rng.integers(E,size=(4000,(E+3)//4,1))+np.arange(4)).reshape(4000,-1)[:,:E]%E
        def percentile(p):return np.percentile(p,[2.5,97.5])
        for phase,sl in phases.items():
            def boot(A):
                x=A[:,sl].mean(axis=(1,2))
                return np.r_[np.sqrt(x.mean()),np.sqrt(x[ids].mean(1))]
            full=boot(real['NIOVS']);norm=boot(control['NIOVS'])
            for other in models:
                if other=='NIOVS':continue
                damaged=boot(real[other]);clean=boot(control[other])
                advantage=100*(1.-full/damaged)
                dd=(damaged-clean)-(full-norm)
                a,b=percentile(advantage[1:])
                d,e=percentile(dd[1:])
                pairs.append(dict(unit=tag,phase=phase,ref=other,n=E,rmse_reduction_pct=advantage[0],
                             lower=a,upper=b,loss_reduction_abs=dd[0],loss_lo=d,loss_hi=e))
    save('rmse.csv',summary);save('checks.csv',tests);save('pairs.csv',pairs)
    save('periods.csv',epi);save('gate.csv',changes);save('stations.csv',by_station)
if __name__=='__main__':
    report(OPERATORS if '--operators-only' in sys.argv else OPERATORS+NETS)

