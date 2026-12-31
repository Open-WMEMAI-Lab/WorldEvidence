import itertools
import unittest
from worldevidence.cue_witness import witness

class WitnessTests(unittest.TestCase):
    def rows(self,h,t=0,blind=0,reset=-1):
        x=dict(pair=0,start=0,layout="original",target=t)
        rows=[dict(context=x,delay=80,arm=a,target=j,first_hit=v) for a,j,v in
              [("correct",t,h[t]),("swapped",t,h[1-t]),("blind",0,blind),("blind",1,blind),("reset",0,reset),("reset",1,reset)]]
        return [x],rows
    def test_all_first_hit_patterns_and_assignments(self):
        for h in itertools.product((-1,0,1),repeat=2):
            a=witness(*self.rows(h,0));b=witness(*self.rows(h,1))
            self.assertEqual(a,b)
            self.assertEqual(a["correct_balanced"],sum(h[j]==j for j in (0,1))/2)
            self.assertEqual(a["swapped_balanced"],sum(h[j]==1-j for j in (0,1))/2)
            self.assertEqual(a["both_goals_witness"],float(h==(0,1)))
            self.assertLessEqual(a["blind_balanced"],.5)
    def test_leakage_and_missing(self):
        x,r=self.rows((0,1))
        with self.assertRaises(ValueError):witness(x,r[:-1])
        r[-1]["first_hit"]=1
        with self.assertRaises(ValueError):witness(x,r)
    def test_duplicate_and_same_cue(self):
        x,r=self.rows((0,1))
        with self.assertRaises(ValueError):witness(x,r+r[:1])
        with self.assertRaises(ValueError):witness(x,r+[dict(r[0],target=1,first_hit=0)])

if __name__=="__main__":unittest.main()
