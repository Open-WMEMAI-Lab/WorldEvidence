import unittest
import torch
from worldevidence.native_head_search import candidate,choices,identity,select

class HeadTests(unittest.TestCase):
    def test_native_tensor_search(self):
        for dtype in (torch.float16,torch.bfloat16,torch.float32):
            b={"w":torch.ones(4,3,dtype=dtype),"b":torch.zeros(3,dtype=dtype)}
            a,p,m=[candidate(b,v,11) for v in choices([0,0],0)]
            self.assertEqual(identity(a),identity(b))
            self.assertEqual(len({identity(a),identity(p),identity(m)}),3)
            for k in b:
                self.assertEqual(p[k].dtype,dtype)
                self.assertFalse(torch.equal(p[k],b[k]))
                self.assertTrue(torch.equal(p[k],candidate(b,[1,0],11)[k]))
    def test_reject_invalid(self):
        with self.assertRaises(ValueError):choices([1],0)
        with self.assertRaises(ValueError):candidate({"w":torch.ones(2)},[2],11)
        with self.assertRaises(ValueError):select(torch.nn.Linear(2,2),"smolvla")
    def test_select_native(self):
        model=torch.nn.Module();model.action_out_proj=torch.nn.Linear(3,2)
        self.assertEqual(set(select(model,"smolvla")),{"action_out_proj.weight","action_out_proj.bias"})

if __name__=="__main__":unittest.main()
