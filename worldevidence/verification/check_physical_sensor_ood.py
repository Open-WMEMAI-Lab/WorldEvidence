import unittest
import torch
from worldevidence.physical_sensor_ood import SHIFTS, transform, digest, select


class SensorTests(unittest.TestCase):
    def setUp(self):
        mean=torch.tensor([.485,.456,.406]).view(3,1,1,1,1)
        std=torch.tensor([.229,.224,.225]).view(3,1,1,1,1)
        rgb=torch.linspace(0,1,3*16*12*16).reshape(3,1,16,12,16)
        self.video=(rgb-mean)/std

    def test_shift_shapes_determinism_and_source(self):
        original=digest(self.video)
        for arm in SHIFTS:
            x=transform(self.video,arm,"episode-1")
            self.assertEqual(tuple(x.shape),(3,1,8,12,16))
            self.assertEqual(digest(x),digest(transform(self.video,arm,"episode-1")))
            if arm!="clean":
                self.assertNotEqual(digest(x),digest(self.video[:,:,:8]))
        self.assertEqual(digest(self.video),original)

    def test_delay_causal(self):
        x=transform(self.video,"delay","episode-1")
        for t in range(8):
            self.assertTrue(torch.equal(x[:,:,t],self.video[:,:,max(0,t-2)]))

    def test_future_excluded(self):
        v=self.video.clone();v[:,:,8:]=0
        for arm in SHIFTS:
            self.assertTrue(torch.equal(transform(v,arm,"a"),transform(self.video,arm,"a")))

    def test_selection_no_test_peeking(self):
        a=[dict(early=1.,late=2.,uniform=3.)]
        b=[dict(early=4.,late=1.,uniform=2.)]
        q=select(a,b)
        self.assertEqual(q["selected"],"early")
        self.assertEqual(q["selection_regret"],3.)
        with self.assertRaises(ValueError): select(a,[dict(early=1.)])


if __name__=="__main__": unittest.main()
