"""Historical-only tests; no fresh transfer cohort."""
import unittest
import os
from pathlib import Path

import numpy as np
import lx_matched_cues as c
import lx_residual_scale_shift as h


class Softsign(unittest.TestCase):
    def test_tanh_default_exact_snapshot(self):
        path = os.environ.get("RFLT_TANH_SNAPSHOT")
        if not path:
            self.skipTest("supply a pre-change snapshot from the same environment")
        prior = Path(path).read_bytes()
        self.assertEqual(c.historical_smoke().encode("utf-8") + b"\n", prior)

    def test_odd_activation_and_gradients_on_historical_seed(self):
        import lx_softsign as s
        z=np.array([-1e10,-2.,0.,2.,1e10])
        np.testing.assert_array_equal(s.phi(-z),-s.phi(z))
        self.assertEqual(float(s.phi_prime(np.array(0.))),1.)
        self.assertTrue(np.all(np.isfinite(s.phi(z)) & (np.abs(s.phi(z))<1.)))
        x,_,_,_,noise,init=h.inputs(27239)
        tr=h.TRAIN
        m,l=x.mean(axis=1)[tr],x[:,-1][tr]
        r=float(np.sqrt(np.mean(s.phi(m@init[:64].reshape(8,8)+init[64:72])**2)))
        self.assertGreater(r,1e-6)
        for y in c.targets(x,noise[0])[:,tr]:
            for alpha in (0.,2.):
                p=init.copy()
                for step in (0,4):
                    if step:
                        for _ in range(step):
                            p -= .03*s.gradient(p,m,l,y,alpha,r)[1]
                    loss,g=s.gradient(p,m,l,y,alpha,r)
                    self.assertAlmostEqual(loss,h.mse(s.forward(p,m,l,alpha,r)-y),places=13)
                    for i in (0,17,63,64,71,72,79,80):
                        e=np.zeros(81)
                        e[i]=1e-5
                        d=(h.mse(s.forward(p+e,m,l,alpha,r)-y)-h.mse(s.forward(p-e,m,l,alpha,r)-y))/(2e-5)
                        self.assertLessEqual(abs(g[i]-d),1e-7+1e-5*abs(d))

    def test_counterfactual_and_test_labels_do_not_influence_fit(self):
        import lx_softsign as s
        rr=c.report(27239,(27239,),backend=s)
        self.assertEqual(len(rr["checks"]),5)
        self.assertLessEqual(max(rr["checks"]),1e-10)
        x,_,_,_,noise,p=h.inputs(27239)
        y=c.targets(x,noise[0])
        yy=y.copy()
        yy[:,h.TEST]+=100.
        a,b=c.evaluate(x,p,y,backend=s),c.evaluate(x,p,yy,backend=s)
        for u,v in zip(a,b):
            self.assertEqual(u["valid"],v["valid"])
            self.assertEqual(u["selected"],v["selected"])
            np.testing.assert_array_equal(u["params"],v["params"])
            self.assertGreater(min(v["test"]),1000.)
            self.assertGreater(min(v["ols"]),1000.)

if __name__=="__main__":
    unittest.main()
