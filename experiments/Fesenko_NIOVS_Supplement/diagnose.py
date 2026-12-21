"""A paired check on the unmodified input/weights of NIOVS_exp9. No model fitting.
Usage: python diagnose.py path/to/NIOVS_exp9 [output_folder]
"""
import sys, os, csv, copy
from pathlib import Path
root = Path(sys.argv[1]).resolve()
dest = Path(sys.argv[2] if len(sys.argv)>2 else 'diagnostics')
dest.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(root))
from adapt_resize import ActiveSet
from adapt_replay import plan,inputs,NIOVS,RES,np,TAGS

def rows_write(path,rows):
    with (dest/path).open("w",newline="",encoding="utf8") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)

def weights(a,op):
    t = op.T
    z=a['z_anchor'][0,:,:t]
    old=a['z_ell_at_sstar'][0,:,:,:t]
    s=a['s_star_p0'][0]
    k=a['k_avail_bin'][0]
    age=a['age_p0'][0].astype(int)
    u=op.K*op.gamma[age][None,:]*((s[None,:]>s[:,None])*a['has_ell_at_sstar'][0])
    su=u.sum(1,keepdims=True)
    w=u/np.maximum(su,1e-9)*(su>1e-9)
    return u,w,np.broadcast_to(z[None,:,:],old.shape),z[None,:,:]-old,k,a

def band(x,length=4):
    n=len(x)
    rng=np.random.default_rng(29032026)
    ids=(rng.integers(n,size=(4000,(n+length-1)//length,1))+np.arange(length)).reshape(4000,-1)[:,:n]%n
    tmp=x[ids].mean(1)
    r=100*(np.sqrt(tmp[:,1]/tmp[:,0])-1.)
    return np.percentile(r,[2.5,97.5])

def analyse(tag):
    adj,seq=inputs(tag)
    M=len(adj)
    ids0=np.arange(M)
    op=NIOVS.from_npz(RES/'numpy_2.3.5'/(tag+'_1x.npz'))
    normW=np.linalg.norm(op.W,ord=2)
    q0,q1,q2,q3,q4=map(int,op.bits)
    model=ActiveSet(op)
    ix,score,start=plan(seq)
    ref=np.load(root/'snapshot'/(tag+'_NIOVS.npz'))['y']
    goal=np.load(RES/'portable'/('score_'+tag+'.npz'))['target'][score[:,:4]]
    cur=0
    rows=[]
    epi=[]
    detail=[]
    for u,first in enumerate(ix):
        while cur<first:
            t,e,*_=seq[cur]
            model.consume(t,e)
            cur+=1
        base=copy.copy(model)
        base.resize(ids0)
        full=[]
        for j in range(4):
            t,e,*_=seq[first+j]
            base.consume(t,e)
            base_pred=base.evaluate()
            np.testing.assert_allclose(base_pred,ref[u,j,0],atol=1e-10,rtol=0)
            full.append(weights(base.memory.arrays(),op))
        E0=[];E1=[]
        for r in ids0:
            keep=ids0[ids0!=r]
            vnet=copy.copy(model)
            vnet.resize(keep)
            for j in range(4):
                t,e,*_=seq[first+j]
                vnet.consume(t,e)
                pred=vnet.evaluate()
                true=goal[u,j,keep]
                orig=ref[u,j,0,keep]
                E0.append(((orig-true)**2).mean())
                E1.append(((pred-true)**2).mean())
                U,W,Z,I,K,arr=full[j]
                Wr=W[keep,r]
                U1=U[np.ix_(keep,keep)]
                S1=U1.sum(1,keepdims=True)
                W1=U1/np.maximum(S1,1e-9)*(S1>1e-9)
                change=np.linalg.norm(pred-orig,axis=-1)
                for h,i in enumerate(keep):
                    w,k=Wr[h],K[i]
                    if w==0:
                        case='inactive'
                        bound=0.
                    elif S1[h,0]<=1e-9:
                        case='last'
                        n=W[i]@Z[i]
                        d=W[i]@I[i]
                        z=Z[i,i]
                        e=op.gate[int(arr["age_p0"][0,i])]
                        y=arr["y_part"][0,i,:op.T]
                        sq=lambda x:np.sum(np.square(x))
                        s2=2*sq(d)+sq(n)+1
                        s2+=q1*(2+e*e)*sq(z)
                        s2+=q2*(k*k*sq(y-n)+(1-k)**2*(sq(n)+sq(d)))
                        s2+=q3*(sq(n-z)+sq(np.tanh((n-z)*op.ic))+sq(np.tanh(d*op.ic)))
                        s2+=q4*sq(np.tanh(n*op.ic))
                        bound=normW*(1-k)*np.sqrt(s2)
                    else:
                        case='retained'
                        N=W1[h]@Z[i,keep]
                        D=W1[h]@I[i,keep]
                        cn=1+q2*(k*k+(1-k)**2)+q3*(1+op.ic**2)+q4*op.ic**2
                        cd=2+q2*(1-k)**2+q3*op.ic**2
                        bound=normW*(1-k)*w*np.sqrt(cn*np.sum((Z[i,r]-N)**2)+cd*np.sum((I[i,r]-D)**2))
                        np.testing.assert_allclose((W[i]@Z[i])-N,w*(Z[i,r]-N),atol=1e-11,rtol=0)
                        np.testing.assert_allclose((W[i]@I[i])-D,w*(I[i,r]-D),atol=1e-11,rtol=0)
                    if np.isfinite(bound):
                        assert change[h]<=bound+1e-10,(change[h],bound)
                    detail.append((j,case,change[h],bound))
        epi.append([np.mean(E0),np.mean(E1)])
        rows.append(dict(dataset=tag,period=u,t0=start[u],mse0=epi[-1][0],mse1=epi[-1][1]))
    epi=np.array(epi)
    a,b=np.sqrt(epi.mean(0))
    for l in [2,4,8]:
        lo,hi=band(epi,l)
        cir.append(dict(dataset=tag,length=l,control=a,removed=b,change_pct=100*(b/a-1),lo=lo,hi=hi))
    print(tag,len(epi),a,b,'change,%',100*(b/a-1),'intervals',[(l,band(epi,l)) for l in (2,4,8)],'opnorm',normW)
    stats=[]
    for case in ['inactive','last','retained','all']:
        data=np.array([[x,z] for _,c,x,z in detail if c==case or case=='all'])
        if not len(data):continue
        f=data[:,1]>1e-10
        ratios=data[f,0]/data[f,1]
        stats.append(dict(dataset=tag,case=case,N=len(data),changed=int((data[:,0]>1e-10).sum()),maxdiff=data[:,0].max(),npos=int(f.sum()),ratio50=np.median(ratios) if len(ratios) else None,ratio100=max(ratios,default=None)))
        print(stats[-1])
    cut=np.array([[x,z] for _,c,x,z in detail])
    dif,bd=np.sqrt(np.mean(cut**2,axis=0)/op.T)
    assert abs(b-a)<=dif+1e-10 and dif<=bd+1e-10
    aggr.append(dict(dataset=tag,nvectors=len(detail),T=op.T,opnorm=normW,rmse_difference=abs(b-a),rms_change=dif,rms_bound=bd))
    return rows,stats
A=[];B=[];cir=[];aggr=[]
for unit in TAGS:
    a,b=analyse(unit)
    A+=a;B+=b
rows_write('paired_periods.csv',A)
rows_write('sensitivity.csv',B)


rows_write('intervals.csv',cir)

rows_write('aggregate.csv',aggr)
