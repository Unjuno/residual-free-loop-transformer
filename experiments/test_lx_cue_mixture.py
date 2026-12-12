import unittest
import numpy as np
import lx_matched_cues as C
import lx_residual_scale_shift as H
import lx_softsign as S

SEED = 27239


class IntermediateCues(unittest.TestCase):
    def test_noise_added_once_and_angles_match_independent_formula(self):
        import lx_cue_mixture as M
        x,_,_,_,noise,_=H.inputs(SEED)
        p=x[:,:-1,0].mean(axis=1)
        l=x[:,-1,0]
        P=np.sqrt(6)*(5*p+l)/6
        Q=(p-l)/np.sqrt(1.2)
        a=np.sqrt(3)/2
        expected=np.stack((a*P+.5*Q+noise[0], .5*P+a*Q+noise[0]))
        np.testing.assert_allclose(M.labels(x,noise[0]),expected,rtol=0,atol=1e-12)

    def test_null_shuffles_only_within_each_split_and_keeps_real_labels(self):
        import lx_cue_mixture as M
        x,_,_,_,noise,_=H.inputs(SEED)
        y=M.labels(x,noise[0])
        prior=y.copy()
        null,perm=M.null_labels(y[0],SEED)
        again,second=M.null_labels(y[0],SEED)
        np.testing.assert_array_equal(y,prior)
        np.testing.assert_array_equal(null,again)
        for sl,i,j in zip(C.SPLITS,perm,second):
            np.testing.assert_array_equal(i,j)
            np.testing.assert_array_equal(np.sort(i),np.arange(len(null))[sl])
            np.testing.assert_array_equal(null[sl],prior[0][i])

    def test_policy_ties_and_historical_gate(self):
        import lx_cue_mixture as M
        row=dict(valid=[1.,.9,.9,1.],test=[.1,.2,.3,.4],ols=[1.,2.,3.,4.],selected=.25)
        self.assertEqual(M.policies(row,3)["choice"],[3,0,1])
        with self.assertRaisesRegex(ValueError,"unregistered"):
            M.report(SEED,())
        r=M.report(SEED,(SEED,))
        self.assertEqual(r["angles"],["pi/6","pi/3"])
        for row,map_index in zip(r["rows"],(0,3)):
            valid=np.asarray(row["valid"])
            self.assertEqual(row["choice"],[map_index,(0,3)[int(valid[[0,3]].argmin())],int(valid.argmin())])

    def test_test_only_label_change_leaves_selection_and_fits_fixed(self):
        import lx_cue_mixture as M
        x,_,_,_,noise,p0=H.inputs(SEED)
        real=M.labels(x,noise[0])
        null,_=M.null_labels(real[0],SEED)
        y=np.vstack((real,null)); yy=y.copy(); yy[:,H.TEST]+=100.
        for a,b in zip(C.evaluate(x,p0,y,backend=S),C.evaluate(x,p0,yy,backend=S)):
            self.assertEqual(a["valid"],b["valid"])
            self.assertEqual(a["selected"],b["selected"])
            np.testing.assert_array_equal(a["params"],b["params"])
            self.assertGreater(min(b["test"]),1000.)
            self.assertGreater(min(b["ols"]),1000.)


if __name__=="__main__":
    unittest.main()
