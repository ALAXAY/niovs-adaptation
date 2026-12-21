"""Simultaneous deletion of sets of known nodes. Applies to ORIGINAL readout.
No output repair here. All four decisions per period are evaluated.
"""
from pathlib import Path
import sys,copy,itertools
from score import ROOT,store,resample,RES,TAGS,np
from adapt_resize import ActiveSet
from adapt_replay import plan,inputs,NIOVS

def affected_rows(op,stop):
    t=op.T
    mask=np.zeros(len(op.W),bool)
    o=5*t+21
    mask[o:o+2*t]=True # d,n
    mask[o+2*t]=stop    # g
    mask[o+2*t+1:o+3*t+1]=True # blended estimate
    o=9*t+22
    for on,flags in zip(op.bits,[[0,0],[stop]*3,[0,1,0,1,1],[1,1,1],[0,1,0]]):
        if on:
            mask[o:o+t*len(flags)]=np.repeat(flags,t)
            o+=t*len(flags)
    assert o==len(mask)
    return mask

def sq(a):return np.sum(a*a,axis=-1)
def analyse(tag):
    adj,seq=inputs(tag)
    op=NIOVS.from_npz(RES/'numpy_2.3.5'/(tag+'_1x.npz'))
    ix,score,start=plan(seq)
    ids=np.arange(len(adj))
    with np.load(RES/'portable'/('score_'+tag+'.npz')) as h:
        y=h['target'][score[:,:4]]
    ref=np.load(ROOT/'replay'/'snapshot'/(tag+'_NIOVS.npz'))['y']
    all_records=[]
    norma=np.linalg.norm(op.W,ord=2)
    nr,nl=[np.linalg.norm(op.W[affected_rows(op,b)],ord=2) for b in [False,True]]
    assert max(nr,nl)<=norma+1.e-10
    _,q1,q2,q3,q4=map(int,op.bits)
    cs=op.ic**2
    net=ActiveSet(op)
    tick={int(i+j):(u,j) for u,i in enumerate(ix) for j in range(4)}
    groups=[(np.array(g),np.array([i for i in ids if i not in g])) for k in (1,2) for g in itertools.combinations(ids,k)]
    for v,(t,events,*_) in enumerate(seq):
        net.consume(t,events)
        if v not in tick:continue
        u,j=tick[v]
        a=net.memory.arrays()
        full=op.predict_arrays(a)
        np.testing.assert_allclose(full,ref[u,j,0],rtol=0,atol=1e-10)
        k=a['k_avail_bin'][0]
        vv=1-k
        z=a['z_anchor'][0,:,:op.T]
        P=a['y_part'][0,:,:op.T]
        D=z[None,:,:]-a['z_ell_at_sstar'][0,:,:,:op.T]
        s=a['s_star_p0'][0]
        age=a['age_p0'][0].astype(int)
        U=op.K*op.gamma[age][None,:]*((s[None,:]>s[:,None])*a['has_ell_at_sstar'][0])
        S=U.sum(1)
        w=(S>1e-9)[:,None]*U/np.maximum(S[:,None],1e-9)
        n=w@z
        d=(w[:,:,None]*D).sum(1)
        e=op.gate[age]
        # The last-reference case uses the exact norm of the affected feature entries.
        R=1+sq(n)+2*sq(d)+q1*(2+e**2)*sq(z)
        R+=q2*(k**2*sq(P-n)+vv**2*(sq(n)+sq(d)))
        R+=q3*(sq(n-z)+sq(np.tanh((n-z)*op.ic))+sq(np.tanh(d*op.ic)))
        R+=q4*sq(np.tanh(n*op.ic))
        cn=1+q2*(k**2+vv**2)+q3*(1+cs)+q4*cs
        cd=2+q2*vv**2+q3*cs
        for cut,keep in groups:
            sub=copy.copy(net)
            sub.resize(keep)
            post=sub.evaluate()
            mass=w[:,cut].sum(1)
            sd=U[:,keep].sum(1)
            retained=(mass>0)&(sd>1e-9)
            stopped=(mass>0)&(sd<=1e-9)
            case=retained.astype(int)+stopped.astype(int)*2
            # Compute m * differences of the two group centroids without dividing by m.
            p=U[:,keep]/np.maximum(sd[:,None],1e-9)*(sd>1e-9)[:,None]
            n1=p@z[keep];d1=(p[:,:,None]*D[:,keep]).sum(1)
            dn=w[:,cut]@z[cut]-mass[:,None]*n1
            dd=(w[:,cut,None]*D[:,cut]).sum(1)-mass[:,None]*d1
            assert np.max(abs((n-n1-dn)[retained]),initial=0.)<1e-10
            assert np.max(abs((d-d1-dd)[retained]),initial=0.)<1e-10
            B=vv*np.sqrt(np.where(stopped,R,np.where(retained,cn*sq(dn)+cd*sq(dd),0.)))
            old=(norma*B)[keep];new=(np.where(stopped,nl,nr)*B)[keep]
            diff=np.linalg.norm(full[keep]-post,axis=1)
            assert (diff<=new+1e-10).all() and (new<=old+1e-10).all()
            a0=sq(full[keep]-y[u,j,keep])/op.T
            a1=sq(post-y[u,j,keep])/op.T
            all_records.append(np.column_stack([np.full(len(keep),len(cut)),np.full(len(keep),u),case[keep],
                              a0,a1,diff,old,new]))
    vals=np.vstack(all_records)
    rows=[];cluster=[]
    for ncut in (1,2):
        x=vals[vals[:,0]==ncut]
        for which,hit in [('all',x[:,2]>=0),('inactive',x[:,2]==0),('positive',x[:,2]>0),('retained',x[:,2]==1),('last',x[:,2]==2)]:
            a=x[hit]
            if len(a)==0:continue
            periods=a[:,1].astype(int)
            count=np.bincount(periods,minlength=len(ix))
            a0=np.bincount(periods,a[:,3],minlength=len(ix))
            a1=np.bincount(periods,a[:,4],minlength=len(ix))
            for u in range(len(ix)):
                cluster.append(dict(tag=tag,removed=ncut,case=which,period=u,n=count[u],ss0=a0[u],ss1=a1[u]))
            ctl,exc=np.sqrt(a[:,3:5].mean(0))
            draws=resample(len(ix))
            den=draws@a0
            pct=100*(np.sqrt((draws@a1)[den>0]/den[den>0])-1)
            assert den[0]>0
            lo,hi=np.percentile(pct[1:],[2.5,97.5])
            shift,old,new=np.sqrt((a[:,5:8]**2).mean(0)/op.T)
            assert abs(exc-ctl)<=shift+1e-10 and shift<=new+1e-10 and new<=old+1e-10
            rows.append(dict(tag=tag,removed=ncut,case=which,n=len(a),changed=np.count_nonzero(a[:,5]>1e-10),
                  base=ctl,reduced=exc,pct=pct[0],lo=lo,hi=hi,norm=norma,norm_retained=nr,norm_last=nl,
                  rms_displacement=shift,original_bound=old,new_bound=new,tighter_factor=(old/new if new else ''),
                  max_excess=np.max(a[:,5]-a[:,7]),violations=np.count_nonzero(a[:,5]>a[:,7]+1e-10)))
    print(tag,'n=',len(vals),'norms',norma,nr,nl,'OK',flush=True)
    return rows,cluster
if __name__=='__main__':
    main=[];breakdown=[]
    for tag in TAGS:
        a,b=analyse(tag);main+=a;breakdown+=b
    store('bounds.csv',main);store('deletion_periods.csv',breakdown)
