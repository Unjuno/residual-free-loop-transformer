"""Regression gates: never execute any of the eight replication seeds."""
import json
import unittest
import lx_residual_scale_shift as old
import lx_residual_scale_replication as rep

class TestReplication(unittest.TestCase):
    def test_old_seed_remains_byte_identical(self):
        for seed in old.SEEDS:
            a = rep.build_runner(old.SEEDS)(seed)
            self.assertEqual(a, old.primary_json(seed))
            self.assertLessEqual(len(a.encode("utf-8"))+1,3500)
    def test_negative_control(self):
        self.assertEqual(rep.same_model_contrast(191),(0.,0.))
    def test_allowlist(self):
        self.assertEqual(rep.REPLICATION_SEEDS,(27181,27211,27239,27259,27271,27281,27283,27299))
        self.assertEqual(set(old.SEEDS) & set(rep.REPLICATION_SEEDS),set())
        for seed in (191,0,27180):
            with self.assertRaisesRegex(ValueError,"seed"):
                rep.replicate(seed)
        old_out = json.loads(old.primary_json(191))
        self.assertEqual(old_out["seed"],191)

if __name__ == "__main__":
    unittest.main()
