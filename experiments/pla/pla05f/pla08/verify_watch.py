from verify_analyze import R,P,verify_exec
import json,hashlib,joblib,time
models={k:joblib.load(R/f'{k}.joblib') for k in ('early','delayed','delayed_state')}
expected={f'{s}_{c}_{m}.npz' for c in P['execution_conditions'] for s in P['execution_seeds_by_condition'][c] for m in P['methods']}
out=R/'verified_execute_watch.json'
records=json.loads(out.read_text()) if out.exists() else {}
while len(records)<len(expected):
    for name in sorted(expected):
        key='execute/'+name
        p=R/key
        if key in records or not p.exists():continue
        n=verify_exec(p,models)
        records[key]=dict(sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),replayed_steps=n)
        out.write_text(json.dumps(records,indent=2))
        print(name,n,len(records),flush=True)
    if len(records)<len(expected):time.sleep(3)
