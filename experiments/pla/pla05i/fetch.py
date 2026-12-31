import concurrent.futures,json,hashlib,pathlib,subprocess,argparse
R=pathlib.Path(__file__).resolve().parent;revision='7333a70f44bbe96ed84ac8dfb565e65766cd2194'
rows=[json.loads(l) for l in (R/'upstream/contextworld/resources/manifest.jsonl').read_text().splitlines()]
p=argparse.ArgumentParser();p.add_argument('--split',required=True);p.add_argument('--tasks',default='contact_friction');a=p.parse_args()
sel=[x for x in rows if x.get('component') in a.tasks.split(',') and x.get('split')==a.split]
print('files',len(sel),'bytes',sum(x['bytes'] for x in sel),flush=True)
if a.split=='training':
    sel=[min([x for x in sel if x['component']==t and '/data/' in x['path']], key=lambda x:x['path']) for t in a.tasks.split(',')]
def fetch(x):
    out=R/'data'/x['path'];out.parent.mkdir(parents=True,exist_ok=True)
    if not out.exists():
        url=f'https://huggingface.co/datasets/ag6666/ContextWorld/resolve/{revision}/'+x['path']
        r=subprocess.run(['curl','--http1.1','-fL','--retry','1','--connect-timeout','15','--max-time','360','--max-filesize',str(x['bytes']),'-o',str(out),url],capture_output=True)
        if r.returncode: print(x['path'],r.returncode,r.stderr[-400:].decode(errors='replace'),flush=True);out.unlink(missing_ok=True);return False
    ok=len(out.read_bytes())==x['bytes'] and hashlib.sha256(out.read_bytes()).hexdigest()==x['sha256']
    print(x['path'],'VERIFIED' if ok else 'BAD',flush=True)
    return ok
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as p:
    result=list(p.map(fetch,sel))
if not all(result):raise SystemExit('incomplete')
