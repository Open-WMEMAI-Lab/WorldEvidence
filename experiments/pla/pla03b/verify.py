"""Validate the recorded experiment arrays against the data contract."""
import csv,json,unittest
from pathlib import Path
import numpy as np
from native_mpc import CFG,objerr,angle,objsuccess,native_success
ROOT=Path(__file__).parent/"results"
class Evidence(unittest.TestCase):
 def test_protocol_identity(self):
    import hashlib
    for name,d in [('protocol.json','5dd85c845f809eed695b7f829403cfcc47882fb31f13656d90416750748108c1'),('protocol_dev_initial.json','5b609329ce8d2b97b8a3abf3da10cf6788790a39422970eb3d636dcd49c00970'),('memory_protocol.json','54cb579ea642b293aaeb752a784ca5d97b445003f3beae36e352a51fcee9f59f')]:
        self.assertEqual(hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest(),d)
 def cases(self):
    return sorted((ROOT/"test").rglob("result.json"))
 def test_completed_grid(self):
    expected={(s,b,m) for s in CFG["test_seeds"] for b in CFG["branches"] for m in list(CFG["arms"])+["action_random","action_zero"]}
    rows=[json.loads(p.read_text()) for p in self.cases()];actual={(r["seed"],r["branch"],r["arm"]) for r in rows}
    self.assertEqual(len(actual),len(rows));self.assertEqual(actual,expected)
 def test_model_identity(self):
    for b in ("ada","optta"):
        r=json.loads((ROOT/"test"/f"model_{b}.json").read_text())
        self.assertEqual(r["checkpoint_sha256"],CFG["checkpoint_sha256"]);self.assertEqual(r["commit"],CFG["source_commits"][b]);self.assertEqual(r["params"],34295767)
 def test_metric_recomputation(self):
    for p in self.cases():
        r=json.loads(p.read_text())
        with np.load(p.parent/"evidence.npz",allow_pickle=False) as z:
            s=z["states"];g=z["goal"]
            self.assertEqual(len(s),len(z["actions"])+1);self.assertTrue(np.isfinite(s).all())
            self.assertAlmostEqual(objerr(s[-1],g),r["final_object_error_px"],places=6)
            self.assertEqual(objsuccess(s[-1],g),r["object_success"]);self.assertEqual(native_success(s[-1],g),r["native_success"])
            self.assertEqual(int(z["contacts"].sum()),r["contacts"])
 def test_schedule_and_switch(self):
    for p in self.cases():
        r=json.loads(p.read_text())
        with np.load(p.parent/"evidence.npz",allow_pickle=False) as z:
            phys=z["physics"];a=phys[0]
            if r["branch"]=="stable":np.testing.assert_allclose(phys,np.broadcast_to(a,phys.shape))
            else:
                x=min(10,len(phys));y=min(30,len(phys))
                if y>x:np.testing.assert_allclose(phys[x:y],np.broadcast_to(a*np.array([3,3,.12/.65]),phys[x:y].shape),rtol=1e-6)
                if len(phys)>30:np.testing.assert_allclose(phys[30:],np.broadcast_to(a,phys[30:].shape),rtol=1e-6)
 def test_native_paired_goals(self):
    for s in CFG["test_seeds"]:
        goal=None;init=None;img=None
        for b in CFG["branches"]:
            for m in CFG["arms"]:
                p=ROOT/"test"/str(s)/b/m/"evidence.npz"
                if not p.exists():continue
                with np.load(p,allow_pickle=False) as z:
                    if goal is None:goal=z["goal"];init=z["init"];img=z["goal_visual"]
                    else:
                        np.testing.assert_allclose(z["goal"],goal,rtol=0,atol=1e-6);np.testing.assert_allclose(z["init"],init,rtol=0,atol=1e-6);np.testing.assert_array_equal(z["goal_visual"],img)
 def test_adaptation_logs(self):
    for p in self.cases():
        r=json.loads(p.read_text())
        m=r["arm"]
        if m in ("adajepa","optta"):
            self.assertEqual(len(r["native_records"]),r["replans"])
            for n in r["native_records"]:
                self.assertTrue(np.isfinite(n[("adajepa" if m=="adajepa" else "optta")+"/pred_loss"]))
                if m=="optta":self.assertTrue(np.isfinite(n["optta/optimism_loss"]))
        if m in CFG["arms"]:
            self.assertEqual(r["raw_actions"],r["replans"]*10)
 def test_memory_data_contract(self):
    seen=set()
    for split,count in [("train",36),("val",8),("test",12)]:
        with np.load(ROOT/"memory"/f"{split}_data.npz",allow_pickle=False) as z:
            self.assertEqual(len(z["Y"]),count*10)
            ss=set(z["meta"][:,3]);self.assertEqual(len(ss),count);self.assertFalse(seen&ss);seen|=ss
            y=(z["query_states"][:,-1,2:4]-z["query_states"][:,0,2:4])/100
            np.testing.assert_allclose(y,z["Y"],rtol=0,atol=1e-6)
            self.assertTrue(np.isfinite(z["S"]).all())
            for i in range(count):
                for b in range(2):
                    ix=(z["meta"][:,0]==i)&(z["meta"][:,1]==b)
                    self.assertEqual(int(ix.sum()),5)
                    np.testing.assert_allclose(z["S"][ix],np.repeat(z["S"][ix][:1],5,axis=0))
                    np.testing.assert_allclose(np.linalg.norm(z["query_actions"][ix],axis=-1),.21,rtol=1e-6)
 def test_memory_metrics(self):
    with np.load(ROOT/"memory"/"predictions.npz",allow_pickle=False) as z:
        t=z["truth"];ii,jj=np.triu_indices(5,1)
        with (ROOT/"memory"/"metrics.csv").open() as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),120)
        for r in rows:
            c=int(r["context"]);b="AB".index(r["branch"]);a=r["arm"];sl=slice((2*c+b)*5,(2*c+b+1)*5);x=z[a][sl];y=t[sl]
            self.assertTrue(np.isfinite(x).all())
            self.assertAlmostEqual(float(((x-y)**2).mean()),float(r["endpoint_mse_px2"]),places=4)
            self.assertAlmostEqual(float((((x[ii]-x[jj])-(y[ii]-y[jj]))**2).mean()),float(r["effect_mse_px2"]),places=4)
 def test_oracle_menu(self):
    with (ROOT/"oracle"/"metrics.csv").open() as f:rows=list(csv.DictReader(f))
    self.assertEqual(len(rows),12)
    for r in rows:
        with np.load(ROOT/"oracle"/f"{r['seed']}_{r['branch']}.npz",allow_pickle=False) as z:
            s=z["states"];g=z["goal"];err=np.array([objerr(y[-1],g) for y in s])
            self.assertEqual(len(s),10);self.assertAlmostEqual(float(err.min()),float(r["best_object_error_px"]),places=5)
            self.assertEqual(int(err.argmin()),int(r["best"]))
            self.assertTrue(float(r["block_endpoint_span_px"])>10)
 def test_paired_goals(self):
    from math import pi
    if not (ROOT/"paired_goals"/"receipt.json").exists():self.skipTest("prospective cohort still pending")
    r=json.loads((ROOT/"paired_goals"/"receipt.json").read_text());self.assertEqual(len(r),12)
    self.assertFalse(set(x["seed"] for x in r)&set(CFG["test_seeds"]))
    for row in r:
        with np.load(ROOT/"paired_goals"/f"{row['seed']}.npz",allow_pickle=False) as z:
            self.assertEqual(int(z["valid_pair_mask"].sum()),row["matching_pairs"])
            if row["accepted"]:
                g=z["goal_state"];s=z["reference_stable"][-1];t=z["reference_reversal"][-1]
                np.testing.assert_array_equal(g,s)
                self.assertTrue(native_success(t,g));self.assertLess(objerr(t,g),10);self.assertLess(angle(t[4],g[4]),pi/18)
                self.assertGreaterEqual(objerr(z["init"],g),35)
 def test_oracle_rescue(self):
    if not (ROOT/"oracle_rescue"/"metrics.csv").exists():self.skipTest("rescue pending")
    with (ROOT/"oracle_rescue"/"metrics.csv").open() as f:rows=list(csv.DictReader(f))
    self.assertEqual(len(rows),6)
    for r in rows:
        with np.load(ROOT/"oracle_rescue"/f"{r['seed']}.npz",allow_pickle=False) as z:
            self.assertEqual(len(z["states"]),36);self.assertEqual(int(z["success"].sum()),int(r["n_success"]))
            np.testing.assert_array_equal(z["success"],(z["pos"]<20)&(z["angle"]<np.pi/9))
 def test_mechanism_effect_audit(self):
    data=json.loads((ROOT/"memory"/"mechanism_identifiability.json").read_text())
    self.assertEqual(len(data["contexts"]),12)
    with np.load(ROOT/"memory"/"predictions.npz",allow_pickle=False) as z:
        y=z["truth"].reshape(12,2,5,2);d=y[:,1]-y[:,0]
        self.assertAlmostEqual(float((d**2).mean()),data["means"]["oracle_true_mechanism_delta_mse_px2"],places=4)
        for k in ("memory","crossed_memory","state_only","action_only","zero_displacement"):
            pred=z[k].reshape(12,2,5,2);pred=pred[:,1]-pred[:,0]
            self.assertAlmostEqual(float(np.mean((pred-d)**2)),data["means"][k+"_mechanism_effect_error_px2"],places=4)
if __name__=="__main__":unittest.main(verbosity=2)
