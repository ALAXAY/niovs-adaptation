"""Standalone CPU replay. No project imports, no cloud, no training.
python demo.py                 # NumPy, replays and checks full NIOVS output
python demo.py --nets          # same events, also compare 6 trained PyTorch nets
python demo.py --nets --group  # group arrivals up to the decision deadline
"""
from __future__ import annotations
import argparse, os, sys, csv, hashlib, json, random
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter_ns as clock
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','OMP_NUM_THREADS',
          'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from packets import receive,as_messages
from stream import Strict24,Window,Packets
from readout import NIOVS
HERE=Path(__file__).resolve().parent
RES=HERE/'results'

def inputs(tag):
    with np.load(RES/'portable'/('input_'+tag+'.npz'),allow_pickle=False) as data:
        adj=data['adj']
        events=Packets(*(data[key] for key in Packets._fields))
        sessions=[]
        start=0
        for tick,end,keep,warm in zip(data['tick'],data['end'],data['keep'],data['warm']):
            e=events.cut(start,end)
            sessions.append((int(tick),e,as_messages(e),bool(keep),bool(warm)))
            start=end
        if start!=len(events.s): raise ValueError('bad event offsets')
    return adj,sessions

def read_nets(tag,adj,T,torch):
    # Exp7 used d=48 on all twelve fits. Preserve the original model order.
    from results.networks import build_model
    models={}
    for name in ('CSDI','ContiFormer','GRIN','GraFITi','ImputeFormer','MSAGNN'):
        f=RES/'weights'/(tag+'_Causal_'+name+'.pt')
        d=json.loads(f.with_suffix('.json').read_text(encoding='utf8'))
        if d['sha256']!=hashlib.sha256(f.read_bytes()).hexdigest() or d['d']!=48:
            raise ValueError('Invalid checkpoint for '+name)
        torch.manual_seed(2026)
        m=build_model('Causal_'+name,len(adj),13,T,adj)
        m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
        if sum(p.numel() for p in m.parameters() if p.requires_grad)!=d['n_params']:
            raise ValueError('Unexpected architecture')
        models[name]=m.eval()
    return models

def call_net(net,window,torch):
    x,m,l=window.grid()
    return net(torch.from_numpy(x),torch.from_numpy(m),torch.from_numpy(l)).numpy()[0]

def measure(tag,torch,group):
    op=NIOVS.from_npz(RES/'numpy_2.3.5'/(tag+'_1x.npz'))
    adj,sessions=inputs(tag)
    nets={} if torch is None else read_nets(tag,adj,op.T,torch)
    stores={'NIOVS':Strict24(op.M),**{m:Window(op.M) for m in nets}}
    names=list(stores)
    rng=random.Random(881+int(group))
    times={m:[] for m in names}
    outputs={m:[] for m in names}
    ticks=[]
    for t,e,messages,keep,warm in sessions:
        if keep:ticks.append(t)
        rng.shuffle(names)
        for name in names:
            buf=stores[name]
            a=clock()
            if group:buf.ingest(t,e,trusted=True)
            else:receive(buf,t,messages)
            b=clock()
            if not (keep or warm):continue
            pred=op(buf) if name=='NIOVS' else call_net(nets[name],buf,torch)
            c=clock()
            if keep:
                times[name].append((b-a,c-b,c-a))
                outputs[name].append(pred.copy())
    # Scoring data is first read AFTER timing. No target or retrospective mask is given to a model.
    with np.load(RES/'portable'/('score_'+tag+'.npz'),allow_pickle=False) as data:
        gold,omega,y=data['gold'],data['omega'],data['target']
    pred=np.array(outputs['NIOVS'])
    if y.shape!=pred.shape or gold.shape!=pred.shape:raise ValueError('wrong replay shape')
    np.testing.assert_allclose(pred,gold,rtol=0,atol=1.e-10)
    print(tag,'n =',len(pred),'max |NIOVS - batch| = %.3g'%np.max(np.abs(gold-pred)),flush=True)
    mode='group' if group else 'packet'
    with (RES/('latency_'+tag+'.csv')).open(encoding='utf8') as f:
        old={(int(r['t']),r['method']):float(r['checksum']) for r in csv.DictReader(f)
             if r['rep']=='0' and r['mode']==mode}
    rows=[]
    for m in times:
        v=np.array(outputs[m],dtype=np.float64)
        if v.shape!=y.shape or not np.all(np.isfinite(v)):raise ValueError('bad result '+m)
        delta=max(abs(old[(t,m)]-z.sum()) for t,z in zip(ticks,v))
        rmse=np.sqrt(np.mean(np.square(v[omega]-y[omega])))
        p50,p95,p99=np.percentile(np.array(times[m])[:,2]/1.e6,[50,95,99])
        rows.append(dict(unit=tag,mode=mode,model=m,windows=len(pred),omega=int(omega.sum()),rmse=rmse,
                         checksum_max_abs=delta,p50_ms=p50,p95_ms=p95,p99_ms=p99))
        print('%14s  RMSE %.7f   p50 %.4f   p95 %.4f   p99 %.4f ms   sum diff %.3g'%
              (m,rmse,p50,p95,p99,delta),flush=True)
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--nets',action='store_true')
    ap.add_argument('--group',action='store_true')
    ap.add_argument('--unit',choices=['beijing_A','hil_A','both'],default='both')
    ap.add_argument('--save',type=Path,help='new summary CSV file')
    args=ap.parse_args()
    torch=None
    if args.nets:
        if os.getenv('EXTRA_TORCH_SITE'):sys.path.insert(0,os.environ['EXTRA_TORCH_SITE'])
        import torch
        torch.set_num_threads(1)
        if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
        print('torch',torch.__version__,torch.get_num_threads(),torch.get_num_interop_threads())
    print('Python',sys.version.split()[0],'NumPy',np.__version__)
    rows=[]
    with torch.inference_mode() if torch is not None else nullcontext():
        for u in (['beijing_A','hil_A'] if args.unit=='both' else [args.unit]):
            rows+=measure(u,torch,args.group)
    if args.save:
        with args.save.open('x',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
if __name__=='__main__':main()

