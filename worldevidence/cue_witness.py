"""Compute finite-context cue diagnostics using both executed cue conditions."""
from collections import Counter

def witness(contexts,rows,delay=80):
    def key(x):return x["pair"],x["start"],x["layout"]
    targets={key(x):x["target"] for x in contexts}
    if not targets or len(targets)!=len(contexts) or any(t not in (0,1) for t in targets.values()):
        raise ValueError("Invalid contexts")
    cells={}
    for row in rows:
        if row["delay"]!=delay or row["arm"] not in ("correct","swapped","blind","reset"):continue
        k=key(row["context"]);t=row["target"];a=row["arm"];h=row["first_hit"]
        if k not in targets or t not in (0,1) or h not in (-1,0,1):raise ValueError("Invalid outcome")
        cell=(k,a,t)
        if cell in cells:raise ValueError("Duplicate outcome")
        cells[cell]=h
    patterns=Counter();correct=swapped=blind=reset=0;details=[]
    for k,t in targets.items():
        required=[(k,a,j) for a in ("blind","reset") for j in (0,1)]+[(k,a,t) for a in ("correct","swapped")]
        if any(c not in cells for c in required):raise ValueError("Incomplete cue witness")
        h=[None,None];h[t]=cells[k,"correct",t];h[1-t]=cells[k,"swapped",t]
        for a,j in (("correct",1-t),("swapped",1-t)):
            if (k,a,j) in cells and cells[k,a,j]!=h[j if a=="correct" else 1-j]:
                raise ValueError("Same-cue outcome changed with evaluator label")
        for a in ("blind","reset"):
            if cells[k,a,0]!=cells[k,a,1]:raise ValueError("Target leakage in negative control")
        c=sum(h[j]==j for j in (0,1));s=sum(h[j]==1-j for j in (0,1))
        correct+=c;swapped+=s;blind+=int(cells[k,"blind",0]!=-1);reset+=int(cells[k,"reset",0]!=-1)
        label="both_correct" if c==2 else "both_reversed" if s==2 else "cue_invariant" if h[0]==h[1] else "partial"
        patterns[label]+=1
        details.append(dict(context=list(k),cue0_hit=h[0],cue1_hit=h[1],pattern=label))
    n=len(targets);den=2*n
    return dict(contexts=n,patterns=dict(patterns),correct_balanced=correct/den,swapped_balanced=swapped/den,
        blind_balanced=blind/den,reset_balanced=reset/den,correct_minus_swapped=(correct-swapped)/den,
        correct_minus_reset=(correct-reset)/den,both_goals_witness=patterns["both_correct"]/n,
        details=details,limits="Exact finite-context average over both target labels, conditional on verified identical query and cue-only intervention. Not population inference, semantic memory proof or hardware performance.")
