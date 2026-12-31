"""Execute every pending original open-loop control without waiting for CEM runs."""
import argparse,json
from pathlib import Path
import torch
from native_mpc import HERE,CFG,case,controls,load_native,digest
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);a=p.parse_args()
 torch.set_num_threads(2)
 assert digest(HERE/'protocol.json')==(HERE/'protocol_frozen.sha256').read_text().split()[0]
 cfg={'checkpoint_sha256':CFG['checkpoint_sha256'],'frameskip':5,'commit':CFG['source_commits']['ada']}
 wm,pre,_,meta=load_native(a.source,a.checkpoint,HERE/'recovered_training_config.yaml',cfg,'cpu','ada')
 del wm
 ts={t['seed']:t for t in json.loads((HERE/'targets.json').read_text())}
 for seed in CFG['test_seeds']:
  c=case(seed,ts[seed]['shape'])
  for branch in CFG['branches']:
   root=HERE/'results'/'test'/str(seed)/branch
   paths=[root/arm/'result.json' for arm in ['action_zero','action_random']]
   if all(p.exists() for p in paths):continue
   # Original harness writes both together; refuse partially written cached control pairs.
   if any(p.exists() for p in paths):raise RuntimeError(f'Partial control pair {root}; inspect first')
   controls(pre,c,seed,ts[seed]['shape'],branch,root)
   print('COMPLETED_ORIGINAL_CONTROLS',seed,branch,flush=True)
if __name__=='__main__':main()
