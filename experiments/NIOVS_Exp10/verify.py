"""Check integrity and recompute principal reported numbers with NumPy only."""
import sys, hashlib, csv, itertools
from score import ROOT,OD,TAGS,NETS,np,RES,compare,store,resample
from reserve import restore
from readout import NIOVS

def rows(f):
    with (OD/f).open(encoding='utf-8') as h:return list(csv.DictReader(h))

def check():
    if (ROOT/'SHA256SUMS').exists() and '--recomputed' not in sys.argv:
        for row in (ROOT/'SHA256SUMS').read_text().splitlines():
            sha,file=row.split('  ',1)
            assert sha==hashlib.sha256((ROOT/file).read_bytes()).hexdigest(),file
        print('File checksums OK')
    b=rows('bounds.csv');g=rows('comparisons.csv');s=rows('sensitivity.csv')
    specs=[(12,60,0.50836,0.29942,0.30256),(5,148,0.45751,0.34973,0.35631)]
    total=0;trials=0
    for tag,(m,p,orig,new,two) in zip(TAGS,specs):
        op=NIOVS.from_npz(RES/'numpy_2.3.5'/(tag+'_1x.npz'))
        test=np.arange(m*op.T,dtype=float).reshape(m,op.T)
        empty={'s_star_p0':np.full((1,m),-1),'k_avail_bin':np.zeros((1,m)),'age_p0':np.full((1,m),24)}
        assert np.array_equal(restore(op,empty,test),test)
        empty['s_star_p0'][0,0]=0;empty['age_p0'][0,0]=1;empty['k_avail_bin'][0,1]=.5
        res=restore(op,empty,test)
        np.testing.assert_array_equal(res[:2],test[:2])
        assert np.isfinite(res).all()
        for size in (1,2):
            saved=[v for v in g if v['tag']==tag and int(v['loss'])==size]
            replay=compare(tag,size)[0]
            assert len(replay)==len(saved)
            for a,c in zip(replay,saved):
                assert a['ref']==c['ref'] and a['phase']==c['phase']
                for key in ('rmse_ref','rmse_reserve','reduction_pct','lo','hi','max_other_change'):
                    assert abs(float(c[key])-a[key])<1e-9
            with np.load(OD/(tag+'_gap'+str(size)+'.npz')) as f:
                groups=f['groups']
                assert np.array_equal(groups,np.array(list(itertools.combinations(range(m),size))))
                assert f['max_other_change']==0 and len(f['start'])==p
                assert np.all(np.diff(f['start'])>=54)
                assert f['eligible'][:,3:].all()
                assert np.array_equal(f['original'][~f['eligible']],f['reserve'][~f['eligible']])
                with np.load(RES/'portable'/('score_'+tag+'.npz')) as h:
                    y=h['target'][f['score'][:,:4]][:,:,groups,:]
                def error(name):return np.sqrt(((y-f[name][:,:4])**2).mean())
                if size==1:assert round(error('original'),5)==orig
                assert round(error('reserve'),5)==(new if size==1 else two)
                n=p*len(groups)*4*(m-size)
                total+=n;trials+=p*len(groups)
                print(tag,size,'scenarios',p*len(groups),'original',error('original'),'reserve',error('reserve'))
            q={r['case']:r for r in b if r['tag']==tag and int(r['removed'])==size}
            assert int(q['all']['n'])==n and int(q['positive']['n'])+int(q['inactive']['n'])==n
            assert int(q['retained']['n'])+int(q['last']['n'])==int(q['positive']['n'])
            for r in q.values():
                assert int(r['violations'])==0
                assert float(r['max_excess'])<=1.e-10
                assert abs(float(r['base'])-float(r['reduced']))<=float(r['rms_displacement'])+1.e-10
                assert float(r['rms_displacement'])<=float(r['new_bound'])+1.e-10
                assert float(r['new_bound'])<=float(r['original_bound'])+1.e-10
        sens=[row for row in s if row['tag']==tag]
        assert [row['plan'] for row in sens]==['main','outside','guard24']
        assert abs(float(sens[0]['reserve'])-new)<.000005
        assert all(float(t['reserve'])<float(t['original']) for t in sens)
    assert (total,trials)==(219680,6900)
    print('Scenarios',trials,'surviving-node comparisons',total,'PASS')
if __name__=='__main__':check()
