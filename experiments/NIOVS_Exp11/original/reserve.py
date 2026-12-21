"""Causal readout for a known station with no remaining P0 reference.
Only an output transformation. Neither graph, readout nor state is overwritten.
"""
import numpy as np
EPS=1.e-9

def restore(op, a, pred):
    """Return repaired estimates for all stations, with no fault labels.
    Inputs: fitted readout, current Strict24.arrays(), and original estimates.
    A donor must have a local reference. Simultaneous corrections cannot feed one another.
    """
    s=a['s_star_p0'][0]
    lost=(s<0)&(a["k_avail_bin"][0]==0)
    if not np.any(lost):
        return pred
    return combine(op,pred,s,a['age_p0'][0],lost)

def combine(op,pred,s,age,rows,uniform=False):
    """rows is a Boolean mask. No application-time labels, fits or extra history."""
    donors=s>=0
    if not donors.any():return pred
    who=np.flatnonzero(rows)
    if not len(who):return pred
    if uniform:
        weight=np.broadcast_to(donors.astype(float),(len(who),len(s))).copy()
        weight[np.arange(len(who)),who]=0.
    else:
        weight=op.K[who]*(op.gamma[age.astype(int)]*donors)[None,:]
    den=weight.sum(axis=1)
    ok=den>EPS
    result=pred.copy()
    result[who[ok]]=(weight[ok]@pred)/den[ok,None]
    return result

def estimate(op,memory):
    features=memory.arrays()
    raw=op.predict_arrays(features)
    return restore(op,features,raw)
