"""Optional reimport from UK-AIR openair data files (pre-extracted data included).
© Crown 2026 copyright Defra via uk-air.defra.gov.uk, licenced under the Open Government Licence (OGL).
https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/
"""
from urllib.request import urlretrieve
import warnings,sys,hashlib,time
import numpy as np,pandas as pd,rdata
from pathlib import Path
ROOT=Path(__file__).resolve().parent
RAW=Path(sys.argv[1] if len(sys.argv)>1 else 'sources')
RAW.mkdir(exist_ok=True,parents=True)
prefix='https://uk-air.defra.gov.uk/openair/R_data/'
def read(filename):
    p=RAW/filename
    if not p.is_file():
        for t in range(3):
            try:
                urlretrieve(prefix+filename,p.with_suffix('.part'))
                p.with_suffix('.part').replace(p)
                break
            except Exception as e:print(e,filename);time.sleep(1+t)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        v=rdata.read_rda(p)
    return v,hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
    d,md=read('AURN_metadata.RData')
    m=next(iter(d.values()))
    m=m[(m.parameter=='PM2.5')&(m.start_date.astype(str)<'2024-01-01')&(m.end_date.isna()|(m.end_date.astype(str)>='2024-12-31'))]
    m=m[(m.latitude.between(51.2,51.8))&(m.longitude.between(-.65,.35))].sort_values('site_id').reset_index(drop=True)
    print(m.site_id.tolist())
    uk={};index=pd.date_range('2024-01-01','2025-01-01',inclusive='left',freq='h')
    desc=[]
    for rec in m.itertuples():
        s=rec.site_id
        try:
            data,sha=read(s+'_2024.RData')
            print(s,[(key,getattr(y,'shape',())) for key,y in data.items()][:7])
            tb=next(obj for key,obj in data.items() if hasattr(obj,'columns') and len(obj)>=8700 and 'PM2.5' in obj.columns)
            ts=pd.to_datetime(tb['date'],unit='s')
            series=pd.Series(np.asarray(tb['PM2.5'],float),index=ts)
            print(s,ts.min(),ts.max(),series.notna().sum(),series.min(),series.max(),list(tb.columns)[:20])
            assert ts.is_unique and len(ts)==len(index) and np.all(ts.values==index.values)
            uk[s]=series.reindex(index)
            desc.append(dict(code=s,name=rec.site_name,lat=rec.latitude,lon=rec.longitude,ratified_to=rec.ratified_to,filename=s+'_2024.RData',sha256=sha))
        except Exception as e:print('FAIL',s,repr(e))
    print('usable',list(uk))
    df=pd.DataFrame(uk,index=index)
    df.to_csv(ROOT/'data/uk_pm25.csv',index_label='timestamp_utc')
    pd.DataFrame(desc).to_csv(ROOT/'data/uk_stations.csv',index=False)
    (ROOT/'data/uk_metadata.sha256').write_text(md+'  AURN_metadata.RData\n')
