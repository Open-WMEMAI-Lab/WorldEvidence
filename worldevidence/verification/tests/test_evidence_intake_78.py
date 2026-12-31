"""Test archive intake using software fixtures."""
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts import evidence_intake_78 as m


class IntakeTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.inputs=self.root/"input"
        self.inputs.mkdir()
        self.prefix="worldevidence-v15-"
        self.expected={}
        for kind in ("features","results"):
            name=self.prefix+kind+".zip"
            p=self.inputs/name
            with zipfile.ZipFile(p,"w") as z:
                if kind=="results":
                    z.writestr("results/audit.json",json.dumps({
                        "status":"v15_saved_coefficients_replayed",
                        "prediction_rows":1,"contrasts":{},"primary_descriptive_pass":False}))
                    z.writestr("results/summary.json","{}")
                else:
                    z.writestr("fixture.txt","software test only")
            self.expected[name]={"bytes":p.stat().st_size,
                                 "sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
        self.manifest=self.inputs/(self.prefix+"manifest.json")
        self.manifest.write_text(json.dumps(self.expected))

    def intake(self):
        return m.intake([self.inputs],self.root)["versions"]["v15"]

    def test_complete_version_in_partial_global_report(self):
        report=m.intake([self.inputs],self.root)
        self.assertFalse(report["complete"])
        self.assertEqual(report["status"],"partial_intake")
        self.assertTrue(report["versions"]["v15"]["all_archives_verified"])
        self.assertFalse(report["versions"]["v15"]["summary"]["primary_descriptive_pass"])

    def test_missing_features_does_not_discard_results(self):
        (self.inputs/(self.prefix+"features.zip")).unlink()
        v=self.intake()
        self.assertEqual(v["missing"],[self.prefix+"features.zip"])
        self.assertEqual(v["archive_count_verified"],1)
        self.assertIsNotNone(v["summary"])
        self.assertFalse(v["all_archives_verified"])

    def test_opaque_renamed_file_recognized(self):
        p=self.inputs/(self.prefix+"results.zip")
        p.rename(self.inputs/"renamed.bin")
        self.assertTrue(self.intake()["all_archives_verified"])

    def test_nested_combined_bundle(self):
        bundle=self.root/"originals.zip"
        with zipfile.ZipFile(bundle,"w") as z:
            for p in self.inputs.iterdir():
                z.write(p,"nested/V15/"+p.name)
        v=m.intake([bundle],self.root)["versions"]["v15"]
        self.assertTrue(v["all_archives_verified"])
        self.assertIn("::nested/V15/",v["assets"][self.prefix+"results.zip"]["path"])

    def test_same_size_changed_archive_rejected(self):
        p=self.inputs/(self.prefix+"features.zip")
        data=bytearray(p.read_bytes());data[-1]^=1;p.write_bytes(data)
        v=self.intake()
        self.assertIn(p.name,v["missing"])
        self.assertIsNotNone(v["summary"])

    def test_conflicting_manifest_rejected(self):
        other=self.inputs/(self.prefix+"manifest (1).json")
        data=json.loads(self.manifest.read_text())
        data[self.prefix+"features.zip"]["sha256"]="0"*64
        other.write_text(json.dumps(data))
        v=self.intake()
        self.assertIn("Conflicting manifests",v["errors"])
        self.assertFalse(v["assets"])


if __name__=="__main__":
    unittest.main()
