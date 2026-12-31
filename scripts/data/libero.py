import argparse,zipfile,json,subprocess,hashlib,tarfile,concurrent.futures,pathlib,time,io
parser=argparse.ArgumentParser(description='Recover and verify the exact original LIBERO-CF64k source subset.')
parser.add_argument('archive',type=pathlib.Path,help='Original WorldEvidence_PLA05G_CPU_Complete.zip')
parser.add_argument('--output',type=pathlib.Path,default=pathlib.Path('pla05g_source_recovery'))
args=parser.parse_args();root=args.output.resolve();root.mkdir(parents=True,exist_ok=True);out=root/'libero_source_verified';out.mkdir(exist_ok=True)
with zipfile.ZipFile(args.archive) as z:
 p='WorldEvidence_PLA05G/';prot=json.loads(z.read(p+'protocol.json'));rec={x['path']:x for x in json.loads(z.read(p+'results/download_receipt.json'))};sel=json.loads(z.read(p+'selection.json')); rows=[r for c in sel for r in [c['context'],*c['samples']]]
 for row in rows:
  name=p+'data/'+row['path']; dest=out/row['path'];dest.parent.mkdir(parents=True,exist_ok=True)
  if name in z.namelist():
   raw=z.read(name);assert hashlib.sha256(raw).hexdigest()==row['sha256'];dest.write_bytes(raw)
assert len(rows)==120 and all(rec[r['path']]['status']=='verified' for r in rows)
def fetch(r):
 d=out/r['path']; a,b=rec[r['path']]['range'];expected=r['bytes'];err='';
 for i in range(3):
  try:
   if d.exists():data=d.read_bytes()
   else:
    url=f"https://huggingface.co/datasets/OpenWAM-Stanford/LIBERO-CF64k/resolve/{prot['dataset_revision']}/{r['shard']}?download=true&member={r['path'].split('/')[-1]}"
    proc=subprocess.run(['curl','-fsSL','--max-time','90','--max-filesize',str(512+expected),'--range',f'{a}-{b}',url],capture_output=True,check=True);raw=proc.stdout;h=tarfile.TarInfo.frombuf(raw[:512],'utf-8','strict');assert h.name==r['path'] and h.size==expected and h.isfile();data=raw[512:]
   assert len(data)==expected and hashlib.sha256(data).hexdigest()==r['sha256'];d.write_bytes(data);return {'path':r['path'],'sha256':r['sha256'],'bytes':expected,'status':'verified'}
  except Exception as e:err=str(e)[:200];time.sleep(1)
 return {'path':r['path'],'status':'failed','error':err}
records=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
 futs=[pool.submit(fetch,x) for x in rows]
 for f in concurrent.futures.as_completed(futs):
  a=f.result();records.append(a);print(len(records),a['path'],a['status'],flush=True)
  (root/'libero_source_recovery_receipt.json').write_text(json.dumps({'dataset_revision':prot['dataset_revision'],'records':records},indent=2))
print('verified',sum(x['status']=='verified' for x in records),'of',len(rows))

if any(x['status']!='verified' for x in records): raise SystemExit('Incomplete retrieval; retry unchanged protocol.')
import numpy as np
alignment=[]
with zipfile.ZipFile(args.archive) as z:
 for c in sel:
  for r in c['samples']:
   with np.load(out/r['path'],allow_pickle=False) as src:
    ref,commands=src['observation.state'],src['future_actions']
    for arm in ['replay','replay_refresh']:
     with np.load(io.BytesIO(z.read(f"WorldEvidence_PLA05G/results/{arm}/{r['sample_id']:05d}.npz")),allow_pickle=False) as saved:
      assert np.array_equal(saved['reference'],ref) and np.array_equal(saved['actions'],commands)
     alignment.append({'sample':r['sample_id'],'arm':arm,'reference_exact':True,'actions_exact':True})
assert len(alignment)==180
(root/'LIBERO_FULL_SOURCE_ALIGNMENT.json').write_text(json.dumps({'source_revision':prot['dataset_revision'],'source_samples_verified':90,'source_contexts_verified':30,'replay_alignment_checks':alignment},indent=2))
print('Verified 90 original segments, 30 contexts, and all 180 replay reference/action arrays.')
