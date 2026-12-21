"""Paired comparisons with spatial controls. Run after sensitivity.py."""
from score import OD,TAGS,np,resample,store,csv
with (OD/'sensitivity_periods.csv').open(encoding='utf8') as h:data=list(csv.DictReader(h))
rows=[]
for tag in TAGS:
    keys=['original','reserve','raw_anchor','always','uniform']
    d=np.array([[float(r[k]) for k in keys] for r in data if r['tag']==tag and r['plan']=='main'])
    for l in [2,4,8]:
        z=np.sqrt(resample(len(d),l)@d/len(d))
        for j,k in enumerate(keys):
            diff=100*(1-z[:,1]/z[:,j])
            lo,hi=np.percentile(diff[1:],[2.5,97.5])
            rows.append(dict(tag=tag,reference=k,block=l,reference_rmse=z[0,j],reserve_rmse=z[0,1],
                reduction_pct=diff[0],lo=lo,hi=hi))
store('spatial_controls.csv',rows)
