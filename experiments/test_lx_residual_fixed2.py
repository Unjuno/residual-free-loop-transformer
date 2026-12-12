import json
import unittest
from pathlib import Path
import numpy as np
import lx_residual_scale_shift as shift

TEST_SEED = 27239
RESULTS = Path(__file__).resolve().parent.parent / "results/lx_residual_scale_shift_20261212/independent_replication.json"
OLD = next(r["output"] for r in json.loads(RESULTS.read_text(encoding="utf-8"))["runs"] if r["seed"] == TEST_SEED)

class FixedControl(unittest.TestCase):
    def test_fixed2_matches_full_tensor_and_previous_receipt(self):
        import lx_residual_fixed2 as fixed
        with self.assertRaises(ValueError):
            fixed.run(TEST_SEED)
        observed = fixed.make_report(TEST_SEED, (TEST_SEED,))
        self.assertEqual(list(observed['mse_order']), ['selected','fixed0','fixed1','fixed2'])
        for k in ('arch','shifts','rates','selected'):
            self.assertEqual(json.loads(json.dumps(observed[k])), OLD[k])
        for k in ('identity','validation','skip','base_target_var'):
            np.testing.assert_allclose(observed[k], OLD[k], rtol=0, atol=1e-12)
        scores=np.asarray(observed['mse'])
        np.testing.assert_allclose(scores[:,:,:3], OLD['mse'], rtol=0, atol=1e-12)
        independent = shift._evaluate(TEST_SEED, ('mix',))['mix']['errors'][:,shift.RATES.index(2.),:]
        np.testing.assert_allclose(scores[:,:,3], independent, rtol=0, atol=1e-12)
        np.testing.assert_allclose(scores[:,0,3], np.asarray(OLD['identity'])[:,3], rtol=0, atol=1e-12)
        self.assertLessEqual(max(observed['gain'][:3]), 1e-10)
        self.assertGreater(observed['gain'][3], 1e-8)

    def test_bundle_size_and_seed_gate_without_running_new_seeds(self):
        from build_lx_residual_fixed2 import build
        from lx_residual_fixed2 import FIXED2_SEEDS
        for seed in FIXED2_SEEDS:
            code = build(seed)
            self.assertLessEqual(len(code.encode("utf-8")), 16_384)
            compile(code, "<fixed2-bundle>", "exec")
        with self.assertRaises(ValueError):
            build(TEST_SEED)
        with self.assertRaises(ValueError):
            build(FIXED2_SEEDS[0], smoke=True)

    def test_degenerate_zero_branch_is_rejected(self):
        import lx_residual_fixed2 as fixed
        with self.assertRaises(ValueError):
            fixed.gain_control(np.zeros(81),np.ones((2,8)),np.ones((2,8)),1.)
