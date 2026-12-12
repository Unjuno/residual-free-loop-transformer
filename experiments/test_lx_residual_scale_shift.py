import json
import unittest
from pathlib import Path
import numpy as np
import lx_trainable81_sweep as base
import lx_residual_scale_shift as shift

class ScaleShift(unittest.TestCase):
    def test_parity_with_all_published_cells(self):
        path = Path(__file__).resolve().parents[1] / "results/lx_trainable81_sweep_20261212/observations.json"
        data = json.loads(path.read_text())
        for row in data["runs"]:
            raw = shift.evaluate(row["seed"])
            for task, expected in row["observations"]["results"].items():
                if task == "shuffled_mix":
                    continue
                actual = raw[task]
                self.assertEqual(actual["selected"], expected["selection"])
                np.testing.assert_allclose(actual["errors"][:, :, 0], np.asarray(expected["errors"])[:, :, 1], atol=2e-7, rtol=0)
                np.testing.assert_allclose(actual["validation"], np.asarray(expected["errors"])[:, :, 0], atol=2e-7, rtol=0)
                self.assertAlmostEqual(actual["skip"][0], expected["skip_only_test_mse"], places=6)
    def test_transform_is_paired_and_keeps_noise_and_weights(self):
        x, wq, wk, ys, noises, p0 = shift.inputs(191)
        original_m, original_s, original_y, original_p = base.make_seed(191)
        for a, b in zip(shift.mixers(x,wq,wk), original_m):
            np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(x[:,-1], original_s)
        np.testing.assert_array_equal(p0, original_p)
        frozen = (x.copy(), wq.copy(), wk.copy())
        for c,l in shift.SHIFTS:
            xt, target = shift.heldout(x,noises,c,l)
            np.testing.assert_array_equal(xt[:,:-1],x[base.TEST,:-1]*c)
            np.testing.assert_array_equal(xt[:,-1],x[base.TEST,-1]*l)
            np.testing.assert_array_equal(target[2], .5*(xt[:,:-1,0].mean(axis=1)+xt[:,-1,0])+noises[2][base.TEST])
            if c == l == 1:
                for a,b in zip(target,original_y):
                    np.testing.assert_array_equal(a,b[base.TEST])
            self.assertTrue(all(np.isfinite(m).all() for m in shift.mixers(xt,wq,wk)))
        for a,b in zip((x,wq,wk),frozen):
            np.testing.assert_array_equal(a,b)
    def test_primary_json_fits_per_seed(self):
        for seed in base.SEEDS:
            blob=shift.primary_json(seed)
            self.assertLessEqual(len(blob.encode("utf-8"))+1,3500)
            self.assertNotIn('NaN',blob)
            obj=json.loads(blob)
            self.assertEqual(len(obj["selected"]),3)
            self.assertEqual(np.shape(obj["mse"]),(3,5,3))
            self.assertEqual(np.shape(obj["skip"]),(5,))
            self.assertGreater(obj["base_target_var"],0)

if __name__ == "__main__":
    unittest.main()
