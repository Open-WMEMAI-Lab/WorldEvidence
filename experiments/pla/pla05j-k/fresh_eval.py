"""Evaluate method selection frozen on Development on one additional source fragment per task."""
import hashlib,json,pathlib,sys,numpy as np
import context_model as cm
R=pathlib.Path(__file__).resolve().parent
sel=json.loads((R/'results/method_selection.json').read_text());src=json.loads((R/'results/fresh_source_fragments.json').read_text())
all_results={}
for task in cm.TASKS:
    cm.TASK=task
    # Fresh source fragments are separate from fit, development and first confirmation.
    cm.src=[dict(x,partition='confirmation') for x in src]
    d=cm.read(task,'confirmation');out=R/'results'/task
    raw=len(d[0]);rec=np.load(out/'fit_receipt.npz');prior=np.load(out/'confirmation_predictions.npz');test=np.load(out/'test_predictions.npz')
    seen=set(rec['hashes'])|set(rec['dev_hashes'])|set(prior['hashes'])|set(test['hashes']);seenid=set(rec['ids'])|set(rec['dev_ids'])|set(prior['ids'])|set(test['ids'])
    keep=np.array([i not in seenid and h not in seen for i,h in zip(d[0],d[3])])
    d=tuple(x[keep] for x in d);assert len(d[0])>0
    assert hashlib.sha256((out/'weights.npz').read_bytes()).hexdigest()==(out/'freeze.sha256').read_text()
    pred=cm.predict(d,np.load(out/'weights.npz'));pr={n:cm.metric(d,p) for n,p in pred.items()}
    selected=sel['selected'][task]
    *_,cur,tar=cm.feature(d)
    np.savez_compressed(out/'fresh_predictions.npz',ids=d[0],hashes=d[3],current=cur,target=tar,**pred)
    all_results[task]={'raw_pairs':raw,'excluded_overlap':raw-len(d[0]),'selected':selected,'metrics':pr}
    print(task,all_results[task],flush=True)
(R/'results/fresh_confirmation.json').write_text(json.dumps(all_results,indent=2))
