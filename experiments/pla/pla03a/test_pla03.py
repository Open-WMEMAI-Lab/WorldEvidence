"""Verify the archived native simulation outputs."""
import csv,json,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).with_name("results")
CFG=json.loads(Path(__file__).with_name("protocol.json").read_text())
class TestNativeEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT/"test_metrics.csv").open() as f: cls.r=list(csv.DictReader(f))
        cls.z=np.load(ROOT/"test_native_evidence.npz",allow_pickle=False)
        cls.rec=json.loads((ROOT/"test_receipt.json").read_text())
    def test_model_identity(self):
        m=self.rec["model"]
        self.assertEqual(m["commit"],CFG["commit"]);self.assertEqual(m["checkpoint_sha256"],CFG["checkpoint_sha256"]);self.assertEqual(m["num_hist"],3)
        self.assertEqual(m["encoder"],"SmallResNetGeM");self.assertTrue(m["params"]>1_000_000)
    def test_complete_independent_context_grid(self):
        expected={(i,b,a) for i in range(CFG["contexts"]["test"]) for b in ("R","D") for a in CFG["arms"]}
        actual={(int(r["context"]),r["branch"],r["arm"]) for r in self.r}
        self.assertEqual(actual,expected);self.assertEqual(len(actual),len(self.r))
    def test_no_nonfinite(self):
        for r in self.r:
            for key in ("latent_mse_current_encoder","top1_retrieval","decision_regret","wall_s"):
                self.assertTrue(np.isfinite(float(r[key])))
            self.assertTrue(np.isfinite(json.loads(r["update_losses"])).all())
    def test_frozen_target_identity_across_fixed_encoder_arms(self):
        for i in range(CFG["contexts"]["test"]):
            for b in ("R","D"):
                t=self.z[f"c{i}_{b}_frozen_target"]
                for a in CFG["arms"]:
                    if a!="default_encoder_current":np.testing.assert_array_equal(t,self.z[f"c{i}_{b}_{a}_target"])
    def test_native_latent_metric_recomputation(self):
        for r in self.r:
            i,b,a=r["context"],r["branch"],r["arm"]
            p=self.z[f"c{i}_{b}_{a}_pred"];t=self.z[f"c{i}_{b}_{a}_target"]
            self.assertAlmostEqual(float(((p-t)**2).mean()),float(r["latent_mse_current_encoder"]),places=6)
    def test_query_alignment_and_equal_prefix(self):
        for i in range(CFG["contexts"]["test"]):
            for b in ("R","D"):
                a=self.z[f"c{i}_{b}_actions"];f=self.z[f"c{i}_{b}_frames"]
                self.assertEqual(a.shape,(4,15,2));self.assertEqual(f.shape[:2],(4,4))
                for x in f[1:]:np.testing.assert_array_equal(x[:3],f[0,:3])
                np.testing.assert_allclose(np.linalg.norm(a[:,-5:],axis=-1),CFG["query_raw_action_amplitude"],rtol=1e-6)
    def test_actual_physic_change(self):
        differences=[]
        for i in range(CFG["contexts"]["test"]):
            a=self.z[f"c{i}_R_states"];b=self.z[f"c{i}_D_states"]
            np.testing.assert_allclose(a[:,0],b[:,0],atol=1e-5,rtol=0)
            differences.extend(np.linalg.norm(a[:,-1,2:4]-b[:,-1,2:4],axis=-1))
        self.assertGreater(np.mean(differences),1.0)
    def test_metric_regret_nonnegative(self):
        for r in self.r:self.assertGreaterEqual(float(r["decision_regret"]),0)
    def test_update_budget(self):
        expected={"frozen":0,"current":1,"history_replay":1,"crossed_history":1,"persistent_weights":3,"three_step_current":3,"default_encoder_current":1}
        for r in self.r:self.assertEqual(int(r["update_steps"]),expected[r["arm"]])
    def test_archived_target_semantics(self):
        if not (ROOT/"historical_audit.json").exists():self.skipTest("historical archive audit not supplied")
        a=json.loads((ROOT/"historical_audit.json").read_text());self.assertEqual(len(a),5)
        hashes={r["target_semantic_sha256"] for r in a};self.assertEqual(len(hashes),1);self.assertNotIn(None,hashes)
        self.assertEqual({r["n_episodes"] for r in a},{50})
    def test_readout_splits_and_numerical_finite(self):
        p=ROOT/"test_physical_readout.csv"
        if not p.exists():self.skipTest("readout not executed")
        with p.open() as f:rr=list(csv.DictReader(f))
        self.assertEqual(len(rr),CFG["contexts"]["test"]*2*6)
        for r in rr:self.assertTrue(np.isfinite(float(r["block_effect_mse_px2"])))
if __name__=="__main__":unittest.main(verbosity=2)
