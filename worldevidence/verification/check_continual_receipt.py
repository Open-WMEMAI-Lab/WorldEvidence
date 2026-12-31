import unittest

import torch

from worldevidence.continual_receipt import adapted_bias, decode_base, encode_base, tensor_hash, verify_hashes


class ContinualReceiptTests(unittest.TestCase):
    def test_native_precision_and_shapes(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for shape in ((3,), (2, 3)):
                with self.subTest(dtype=dtype, shape=shape):
                    base = torch.arange(torch.tensor(shape).prod().item(), dtype=dtype).reshape(shape)
                    restored = decode_base(encode_base(base))
                    self.assertEqual(tensor_hash(restored), tensor_hash(base))
                    offsets = [[0., 0., 0.], [.05, -.05, .05]]
                    hashes = [tensor_hash(adapted_bias(restored, v)) for v in offsets]
                    self.assertNotEqual(hashes[0], hashes[1])
                    self.assertEqual(verify_hashes(base, offsets, hashes), hashes)

    def test_signed_zero_preserved(self):
        base = torch.tensor([-0., 1.])
        self.assertEqual(tensor_hash(base), tensor_hash(adapted_bias(base, [0., 0.])))

    def test_tampered_base_rejected(self):
        record = encode_base(torch.ones(2))
        record["base_hex"] = "00" * 8
        with self.assertRaises(ValueError):
            decode_base(record)

    def test_tampered_adaptation_rejected(self):
        base = torch.ones(2)
        with self.assertRaises(ValueError):
            verify_hashes(base, [[.05, .05]], [tensor_hash(base)])

    def test_bad_shape_and_nonfinite_rejected(self):
        for offset in ([.05], [float("nan"), 0.]):
            with self.assertRaises(ValueError):
                adapted_bias(torch.ones(2), offset)


if __name__ == "__main__":
    unittest.main()
