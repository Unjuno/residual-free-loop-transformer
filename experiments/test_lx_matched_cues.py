import unittest
import numpy as np
import lx_residual_scale_shift as h

SEED = 27239


class MatchedCues(unittest.TestCase):
    def test_target_pair_and_frozen_counterfactual(self):
        import lx_matched_cues as c
        x,_,_,_,noise,p = h.inputs(SEED)
        y=c.targets(x,noise[0])
        m,l=x[:,:,0].mean(axis=1),x[:,-1,0]
        np.testing.assert_allclose(y[0]-np.sqrt(6)*m,noise[0],rtol=0,atol=1e-12)
        np.testing.assert_allclose(y[1]-np.sqrt(6/5)*(m-l),noise[0],rtol=0,atol=1e-12)
        r=c.report(SEED, (SEED,))
        self.assertEqual(r["task_order"],["pool","contrast"])
        self.assertEqual(len(r["checks"]),5)
        self.assertLessEqual(max(r["checks"]),1e-10)
        self.assertEqual(len(r["rows"]),2)
        self.assertTrue(all(v["ols"][3]<.03 for v in r["rows"]))
        self.assertGreater(r["rows"][1]["ols"][1],.25)

    def test_changing_only_test_labels_does_not_change_fit_or_selection(self):
        import lx_matched_cues as c
        x,_,_,_,noise,p = h.inputs(SEED)
        y=c.targets(x,noise[0])
        shift=y.copy()
        shift[:,h.TEST]+=100.
        a,b=map(lambda labels:c.evaluate(x,p,labels), (y,shift))
        for u,v in zip(a,b):
            self.assertEqual(u["valid"],v["valid"])
            self.assertEqual(u["selected"],v["selected"])
            for p0,p1 in zip(u["params"],v["params"]):
                np.testing.assert_array_equal(p0,p1)
            self.assertGreater(min(v["test"]),1000.)
            self.assertGreater(min(v["ols"]),1000.)

    def test_unregistered_execution_rejected(self):
        import lx_matched_cues as c
        with self.assertRaisesRegex(ValueError,"unregistered"):
            c.report(SEED, ())


if __name__=="__main__":
    unittest.main()
