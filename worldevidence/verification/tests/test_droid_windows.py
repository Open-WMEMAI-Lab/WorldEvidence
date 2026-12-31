"""Test DROID short-episode indexing."""
import numpy as np
from worldevidence.droid_real import window_starts,eligibility,samples,split
def test_boundaries():
    for h in (1,4,16):
        assert window_starts(8+h,h).size==0
        np.testing.assert_array_equal(window_starts(9+h,h),[8])
        np.testing.assert_array_equal(window_starts(13+h,h),[8,12])
def test_eligibility_and_matched_windows():
    rows=[dict(s=np.zeros((n,7)),a=np.zeros((n,7)),im=np.zeros((n,432)),tasks=[i],id=i) for i,n in enumerate((24,25,29))]
    c=eligibility(rows,[0,1,2],16)
    assert c["eligible_episodes"]==[1,2] and c["windows"]==3 and c["excluded"][0]["episode"]==0
    scale=(np.zeros(7),np.ones(7),np.zeros(7),np.ones(7))
    for mode in ("state_action","history_action","visual_history_action"):
        x,y,ids=samples(rows,c["eligible_episodes"],16,mode,scale)
        assert len(x)==len(y)==3
        np.testing.assert_array_equal(ids,[1,2,2])
if __name__=="__main__":
    test_boundaries();test_eligibility_and_matched_windows();print("DROID window boundary and matched-coverage tests passed")
