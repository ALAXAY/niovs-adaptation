"""Edge-case tests of Algorithm 1 (no Internet access and no PyTorch needed)."""
import unittest
import numpy as np
from algorithm import AdaptiveNIOVS, Packet
from reproduce import FILE, FIT, BASE
from stream import Strict24

def event(name, s, a=None, x=1., valid=1):
    return Packet(name,s,s if a is None else a,0,
                  np.array([x,0,0,0,0,0.]),np.array([valid,0,0,0,0,0]))


class AlgorithmTest(unittest.TestCase):
    def setUp(self):
        self.n = AdaptiveNIOVS(FILE, BASE, FIT['rho'])

    def test_same_order_invariant(self):
        # Permutation of simultaneous packets and permutation of graph nodes.
        other = AdaptiveNIOVS(FILE, BASE, FIT['rho'], grouped=False)
        ev = [event(n, j, 5, x=j-.5) for j,n in enumerate(BASE)]
        a = self.n.step(ev)
        b = other.step(reversed(ev),active=BASE[::-1])
        np.testing.assert_allclose(a.estimate,b.estimate[::-1],rtol=0,atol=1e-12)

    def test_remove_and_rejoin(self):
        self.n.step([event(name,i,x=i+.25) for i,name in enumerate(BASE)])
        saved = self.n.buffer.acc.copy()
        kernel = self.n.op.K.copy()
        w, b = self.n.op.W,self.n.op.b
        self.n.change([BASE[3], BASE[0], BASE[2]])
        np.testing.assert_array_equal(self.n.buffer.acc,saved[[3,0,2]])
        self.assertFalse(self.n.receive(event(BASE[1],6)))
        self.n.change(BASE)
        np.testing.assert_array_equal(self.n.op.K,kernel)
        self.assertIs(w,self.n.op.W)
        self.assertIs(b,self.n.op.b)
        self.assertEqual(np.count_nonzero(self.n.buffer.acc[[1,4]]),0)
        self.assertTrue((self.n.buffer.a[:,[1,4]]==-1).all())
        np.testing.assert_array_equal(self.n.buffer.acc[[0,2,3]],saved[[0,2,3]])

    def test_new_id_rejects_history(self):
        self.n.step([])
        self.n.change(BASE+("NEW",), {"NEW":np.array([.3,-.1])})
        self.assertFalse(self.n.receive(event("NEW",5,7)))
        self.assertTrue(self.n.receive(event("NEW",6,8)))
        result=self.n.close()
        self.assertEqual(result.anchor[-1],6)
        self.assertAlmostEqual(result.coverage[-1],1/6)
        self.assertAlmostEqual(self.n.op.K[-1,-1],0)
        self.assertTrue((self.n.op.K[-1,:-1]>0).all())

    def test_exclusive_deadline(self):
        with self.assertRaises(ValueError):
            self.n.receive(event(BASE[0],4,6))
        self.assertEqual(self.n.close().anchor[0],-1)
        self.assertTrue(self.n.receive(event(BASE[0],4,6)))
        out=self.n.close()
        self.assertEqual(out.anchor[0],4)
        self.assertEqual(out.coverage[0],0)
        self.assertNotIn(BASE[0],out.reserve_weights)

    def test_mixed_missing_and_absent(self):
        out=self.n.step([event(BASE[0],1),event(BASE[1],2,valid=0)])
        self.assertEqual(out.anchor[1],-1)
        self.assertGreater(out.coverage[1],0)
        self.assertNotIn(BASE[1],out.reserve_weights)
        for i in range(2,5):
            self.assertAlmostEqual(out.reserve_weights[BASE[i]].sum(),1)
            self.assertAlmostEqual(out.estimate[i,0],out.raw[0,0])
        self.assertTrue((self.n.buffer.a[:,2:,:]==-1).all())

    def test_zero_mass(self):
        self.n.op.K[:]=0.
        out=self.n.step([event(BASE[0],3)])
        self.assertFalse(out.reserve_weights)
        np.testing.assert_array_equal(out.estimate,out.raw)

    def test_expiry_at_24_hours(self):
        self.n.step([event(BASE[0],0,1)])
        for _ in range(3):
            d=self.n.step([])
        self.assertEqual(d.time,24)
        self.assertEqual(d.anchor[0],0)
        self.assertFalse(self.n.receive(event(BASE[0],0,24)))
        d=self.n.close()
        self.assertTrue((d.anchor==-1).all())
        self.assertFalse(d.reserve_weights)
        np.testing.assert_array_equal(d.estimate,d.raw)

    def test_accumulators_and_grouping(self):
        rng=np.random.default_rng(13)
        # Four channels with gaps, delays and different reference hours.
        stream=[]
        for s in range(120):
            for site in BASE:
                a=s+int(rng.geometric(.18))-1
                mask=rng.integers(0,2,6)
                stream.append(Packet(site,s,a,0,rng.normal(size=6),mask))
        stream.sort(key=lambda p:p.a)
        for t in range(6,145,6):
            d=self.n.step(x for x in stream if t-6<=x.a<t)
            self.assertLessEqual(d.unique_hours, min(25,len(BASE)))
            by_sum=np.zeros_like(self.n.buffer.acc)
            for e in stream:
                if t-24<=e.s<=e.a<t:
                    v=np.r_[e.mask[:4]*e.x[:4],e.mask[:4]]
                    decay=np.exp(-(t-1-e.s)/np.array([2.,6.,12.,24.]))
                    by_sum[BASE.index(e.station)] += decay[:,None]*v
            np.testing.assert_allclose(self.n.buffer.acc,by_sum,atol=1e-12,rtol=0)
            plain=Strict24.arrays(self.n.buffer)
            compact=self.n.buffer.arrays()
            for key in plain:
                np.testing.assert_array_equal(plain[key],compact[key])


if __name__=="__main__":
    unittest.main(verbosity=2)

