import json,itertools
import numpy as np
from data_ops import H,P,load,quality,digest
def main():
 assert not (H/'data'/'test').exists()
 ds=load('development');v=[quality(d) for d in ds];amb=np.mean([x[0] for x in v],axis=0);w=np.mean([x[1] for x in v],axis=0)
 pairs=[(i,j) for i,j in itertools.permutations(range(8),2) if w[i]<w[j]-1e-12 and abs(amb[i]-amb[j])<=.05+1e-12]
 G=int(np.argmin(amb));match=bool(pairs)
 if pairs:
  A,B=min(pairs,key=lambda ij:(-(w[ij[1]]-w[ij[0]]),abs(amb[ij[0]]-amb[ij[1]]),*ij))
 else:
  A=int(np.argmin(w));B=next(int(j) for j in sorted(range(8),key=lambda j:(amb[j],j)) if j!=A)
 rec={'selected_A':int(A),'selected_B':int(B),'generic_G':G,'matched_on_development':match,'dev_ambiguity_fraction':amb.tolist(),'dev_weighted_residual_mm':(w*1000).tolist(),'dev_data_sha256':{str(int(d['seed'])):digest(H/'data/development'/f"{int(d['seed'])}.npz") for d in ds},'protocol_sha256':digest(H/'protocol.json')}
 f=H/'selection.json';f.write_text(json.dumps(rec,indent=2)+'\n');(H/'selection.json.sha256').write_text(digest(f)+'  selection.json\n');print(json.dumps({k:v for k,v in rec.items() if k!='dev_data_sha256'},indent=2))
if __name__=='__main__':main()
