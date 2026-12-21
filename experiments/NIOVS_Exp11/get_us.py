"""Optional EPA reconstruction from archived hourly file. No training data."""
from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd,numpy as np,sys,hashlib,zipfile
home=Path(__file__).resolve().parent
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path('hourly_88101_2025.zip')
if not p.exists():urlretrieve('https://aqs.epa.gov/aqsweb/airdata/hourly_88101_2025.zip',p)
sha=hashlib.sha256(p.read_bytes()).hexdigest();print('source SHA256',sha)
parts=[]
cols=['State Code','County Code','Site Num','POC','Latitude','Longitude','Date GMT','Time GMT','Sample Measurement','Method Type','Units of Measure']
with zipfile.ZipFile(p) as z,z.open(z.namelist()[0]) as f:
    for df in pd.read_csv(f,chunksize=100000,usecols=cols):
        df=df[(df['Date GMT']>='2025-01-01')&(df['Date GMT']<'2025-03-01')&(df['Method Type']=='FEM')&(df['Units of Measure']=='Micrograms/cubic meter (LC)')].copy()
        df=df.dropna(subset=['Sample Measurement','Latitude','Longitude'])
        if len(df):parts.append(df)
a=pd.concat(parts,ignore_index=True)
a['utc']=pd.to_datetime(a['Date GMT']+' '+a['Time GMT'])
a['sid']=a['State Code'].astype(int)*10000000+a['County Code'].astype(int)*10000+a['Site Num'].astype(int)
print('records',len(a),'unique',len(a.sid.unique()))
xy=a.groupby('sid')[['Latitude','Longitude']].first()
x=a.pivot_table(index='utc',columns='sid',values='Sample Measurement',aggfunc='mean').reindex(pd.date_range('2025-01-01','2025-03-01',inclusive='left',freq='h'))
c=x.iloc[:744].notna().mean()
u=xy.loc[c[c>=0.95].index].drop_duplicates()
print('sites >=95%',len(u))
ids=np.random.default_rng(11025).choice(u.index,200,replace=False)
xy=xy.loc[ids];xy.index=xy.index.map(lambda n:f'{n:09d}');xy['valid_january']=c.loc[ids].values
xx=x[ids];xx.columns=xy.index
xy.to_csv(home/'data/us_stations.csv',index_label='station')
xx.iloc[:1080].to_csv(home/'data/us_pm25.csv',index_label='timestamp_utc')
xx.iloc[1080:].to_csv(home/'data/us_holdout.csv',index_label='timestamp_utc')
(home/'data/us_original.sha256').write_text(sha+'  '+p.name+'\n')
print(xx.shape,xx.iloc[744:].notna().mean().mean())
