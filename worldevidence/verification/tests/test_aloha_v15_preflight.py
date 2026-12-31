"""Software regression tests for ALOHA V15 setup."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from requests.exceptions import HTTPError, ConnectionError
from requests import Response
from worldevidence import aloha_v15 as v


def metadata():
    features={k:{"shape":[14]} for k in ("observation.state","action")}
    features.update({k:{"shape":[480,640,3],"dtype":"video",
                        "video_info":{"video.codec":"av1","video.fps":50}} for k in v.CAMS})
    m=dict(codebase_version="v2.0",robot_type="aloha",fps=50,total_episodes=85,
           total_frames=127500,chunks_size=1000,total_tasks=1,features=features,
           data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
           video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")
    return m,[{"episode_index":i,"length":1500} for i in range(85)]


class PreflightTests(unittest.TestCase):
    def test_original_inventory(self):
        m,e=metadata()
        self.assertEqual(v.verify_metadata(m,e),{str(i):1500 for i in range(85)})
        names=[n for i in range(85) for n in v.episode_names(i)]
        self.assertEqual(len(set(names)),255)
        self.assertEqual(names[0],"data/chunk-000/episode_000000.parquet")
        self.assertEqual(names[-1],"videos/chunk-000/observation.images.cam_left_wrist/episode_000084.mp4")

    def test_wrong_layout_rejected(self):
        m,e=metadata()
        m["codebase_version"]="v3.0"
        with self.assertRaisesRegex(RuntimeError,"Publisher metadata"):
            v.verify_metadata(m,e)

    def test_duplicate_episode_rejected(self):
        m,e=metadata()
        e[-1]["episode_index"]=0
        with self.assertRaisesRegex(RuntimeError,"duplicate"):
            v.verify_metadata(m,e)

    def test_wrong_frame_count_rejected(self):
        m,e=metadata()
        e[-1]["length"]-=1
        with self.assertRaisesRegex(RuntimeError,"episode lengths"):
            v.verify_metadata(m,e)

    def test_failed_contract_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"v15"
            root.mkdir()
            p=root/"contract.json"
            p.write_text(json.dumps(dict(protocol="aloha-matched-physical-views-v15",
                                         dataset=v.DATA,revision=v.FAILED_REV)))
            original=p.read_bytes()
            (root/"raw").mkdir()
            v.preserve_failed_contract(root)
            self.assertFalse(p.exists())
            self.assertEqual((root/"failed-attempt-contract.json").read_bytes(),original)
            preserved=list(Path(tmp).glob("v15-failed-*"))
            self.assertEqual(len(preserved),1)
            self.assertEqual((preserved[0]/"contract.json").read_bytes(),original)
            self.assertTrue((preserved[0]/"raw").is_dir())
            v.contract(root)
            self.assertEqual(v.read(p)["revision"],v.REV)

    def test_refuse_migration_after_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"v15"
            root.mkdir()
            p=root/"contract.json"
            p.write_text(json.dumps(dict(protocol="aloha-matched-physical-views-v15",
                                         dataset=v.DATA,revision=v.FAILED_REV)))
            (root/"features").mkdir()
            with self.assertRaisesRegex(RuntimeError,"additional evidence"):
                v.preserve_failed_contract(root)
            self.assertTrue(p.is_file())

    def test_404_never_retried_or_substituted(self):
        response=Response()
        response.status_code=404
        with patch.object(v.time,"sleep") as sleep:
            with patch("builtins.print"):
                from unittest.mock import Mock
                f=Mock(side_effect=HTTPError(response=response))
                with self.assertRaises(HTTPError):v.retry(f)
                self.assertEqual(f.call_count,1)
            sleep.assert_not_called()

    def test_transient_failure_retries(self):
        from unittest.mock import Mock
        f=Mock(side_effect=[ConnectionError("software fixture"),"ok"])
        with patch.object(v.time,"sleep"):
            self.assertEqual(v.retry(f),"ok")
        self.assertEqual(f.call_count,2)


if __name__=="__main__":
    unittest.main()
