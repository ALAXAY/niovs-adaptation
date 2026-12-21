"""Cold join of one previously unregistered station, without reading its history.
Caller owns the inference model and can replace its small node-indexed tensors.
"""
from common import *
from torch import nn
def memory_plus(old):
    m=old.M
    if old.closed!=old.clock:raise ValueError('finish the previous window')
    q=type(old)(m+1)
    q._hour[:]=old._hour
    q.closed=old.closed;q.clock=old.clock
    q.a[:,:m]=old.a
    q.z[:,:m]=old.z
    q.n[:,:m]=old.n
    if isinstance(old,Strict24):
        q.rem[:,:m]=old.rem
        q.acc[:m]=old.acc
    return q

def replace_station_tensor(x,wt,dimension=0):
    shape=x.shape
    x1=x.detach().movedim(dimension,0)
    assert x1.shape[0]==wt.shape[0]
    added=(wt@x1.reshape(len(wt),-1)).reshape((1,)+tuple(x1.shape[1:]))
    return nn.Parameter(torch.cat([x1,added],0).movedim(0,dimension).contiguous(),requires_grad=False)

def graph(model,method,k):
    if method=='NIOVS':
        model.K=k
        model.M=len(k)
        model.tod=np.broadcast_to(model.clock[:,None,:],(24,len(k),2))
    if method=='GRIN':
        sm=k.sum(1,keepdims=True)
        model.A_off=torch.from_numpy((k/np.maximum(sm,1e-6)*(sm>1e-6)).astype(np.float32))
    if method=='MSAGNN':
        v=k.copy()
        np.fill_diagonal(v,1.)
        model.A_stat=torch.from_numpy((v/v.sum(1,keepdims=True)).astype(np.float32))
    model.M=len(k)

def append(model,method,buf,positions,x_new,K,hp,rho0):
    """Fresh start with an empty window at a known coordinate. Old tensors stay frozen.
    Position arrays are already in the common coordinate system, as are pollutant readings.
    K is only expanded in methods that use the static adjacency at inference.
    """
    if not np.all(np.isfinite(x_new)) or x_new.shape!=(2,):raise ValueError('invalid new position')
    enlarged=memory_plus(buf)
    pos_plus=np.vstack((positions,x_new))
    K_plus=None
    if method!='CSDI':
        # The prior for an unobserved edge is the median correlation among known sites.
        row=priorrow(positions,x_new,hp[0],hp[1],rho0)
        if method in ['GraFITi','MSAGNN','ImputeFormer','ContiFormer']:
            denom=row.sum()
            normed=row/denom if denom>1.e-9 else np.full_like(row,1./len(row))
            w=torch.from_numpy(normed.astype(np.float32))
            if method in ('ContiFormer','GraFITi'):
                table=model.sensor_emb if method=='ContiFormer' else model.node_emb
                table.weight=replace_station_tensor(table.weight,w)
                table.num_embeddings=len(pos_plus)
            elif method=='ImputeFormer':
                model.node_emb=replace_station_tensor(model.node_emb,w,2)
            else:
                model.E1=replace_station_tensor(model.E1,w)
                model.E2=replace_station_tensor(model.E2,w)
        if method in ('NIOVS','GRIN','MSAGNN'):
            K_plus=addK(K,row)
            graph(model,method,K_plus)
    else:
        # The saved CSDI forward does not read A_norm. Keep the buffer dimension
        # consistent for checkpoints using identity indexing after a join.
        # Do not materialize an unused matrix as part of the timed update.
        model.A_norm=None
    model.M=len(pos_plus)
    return enlarged,pos_plus,K_plus

def check_append(method,model,old,buf,prev):
    assert buf.M==prev.M+1==model.M and buf.closed==prev.closed
    for name in ('a','n','z','rem'):
        if not hasattr(prev,name):continue
        new=getattr(buf,name)
        assert np.array_equal(new[:,:-1],getattr(prev,name))
        assert (new[:,-1]==(-1 if name=='a' else 0)).all()
    if method=='NIOVS':
        assert np.array_equal(buf.acc[:-1],prev.acc) and not buf.acc[-1].any()
        assert np.array_equal(old.W,model.W) and np.array_equal(old.b,model.b)
        assert np.array_equal(old.K,model.K[:-1,:-1])
        return
    for name,p in model.named_parameters():
        p0=old.get_parameter(name)
        if name=='node_emb' and method=='ImputeFormer':p=p[:,:,:-1]
        elif name in ('node_emb.weight','sensor_emb.weight','E1','E2'):p=p[:-1]
        assert torch.equal(p,p0),(name,method)
    if method=='GRIN':assert model.A_off.shape==(model.M,model.M)
    if method=='MSAGNN':assert model.A_stat.shape==(model.M,model.M)

def base_models(seed=2026):
    op=NIOVS.from_npz(MOD/'uk_NIOVS.npz')
    models={'NIOVS':op}
    for net in NETS:
        m=build(net,op.K)
        m.load_state_dict(torch.load(MOD/(net+'_'+str(seed)+'.pt'),map_location='cpu',weights_only=True))
        models[net]=m.eval().requires_grad_(False)
    return models

def load_models(sites,K,seed=2026):
    """For EPA timing only, tile the mean of the five trained UK embeddings.
    This is a shape benchmark, never used to claim US prediction accuracy."""
    models=base_models(seed)
    n=len(K)
    assert n==len(sites)
    def resize(p,dim=0):
        v=p.mean(dim,keepdim=True);shape=list(p.shape);shape[dim]=n
        return nn.Parameter(v.expand(*shape).contiguous().clone(),requires_grad=False)
    for name,model in models.items():
        if name in ('ContiFormer','GraFITi'):
            a=model.sensor_emb if name=='ContiFormer' else model.node_emb
            a.weight=resize(a.weight);a.num_embeddings=n
        if name=='ImputeFormer':model.node_emb=resize(model.node_emb,2)
        if name=='MSAGNN':model.E1=resize(model.E1);model.E2=resize(model.E2)
        if name=='CSDI':model.A_norm=None
        graph(model,name,K)
    return models

def read(m,name,b):
    if name=='NIOVS':
        a=b.arrays();raw=m.predict_arrays(a)
        return restore(m,a,raw),raw
    z=m(*torchgrid(b))[0].numpy()
    return z,z
def parameters(m,name):
    return m.W.size+m.b.size if name=='NIOVS' else sum(x.numel() for x in m.parameters())
