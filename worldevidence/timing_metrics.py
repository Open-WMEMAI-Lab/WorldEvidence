"""Observation timing interventions. Pure, independently unit-testable protocol."""
import itertools

BLOCK=40
BUDGET=10
ORDERS=("CC","AB","BA")
TIMINGS=("full","early","late","uniform")
ARMS=tuple(itertools.product(ORDERS,TIMINGS))

def refresh(t,timing):
    if timing not in TIMINGS or t<0:raise ValueError("Invalid observation schedule")
    if t==0 or timing=="full":return True
    k=(t-1)%BLOCK
    if timing=="early":return k<BUDGET
    if timing=="late":return k>=BLOCK-BUDGET
    return k%(BLOCK//BUDGET)==0

def indices(n,timing):
    last=0;result=[]
    for t in range(n):
        if refresh(t,timing):last=t
        result.append(last)
    return result

def contrasts(outcomes):
    if set(outcomes)!=set(ARMS) or any(type(v) is not bool for v in outcomes.values()):
        raise ValueError("Complete matched native outcomes required")
    y={k:int(v) for k,v in outcomes.items()}
    # Early and late are equally budgeted for every complete 40-step window.
    # CC accounts for baseline timing effects, rather than calling all differences adaptation.
    delta=lambda o,a,b:y[o,a]-y[o,b]
    shift=lambda a,b:(delta("AB",a,b)+delta("BA",a,b))/2-delta("CC",a,b)
    result={f"{o}_{a}":y[o,a] for o,a in ARMS}
    result.update(early_late_shift_interaction=shift("early","late"),
        uniform_early_shift_interaction=shift("uniform","early"),
        uniform_late_shift_interaction=shift("uniform","late"),
        full_uniform_shift_interaction=shift("full","uniform"),
        nominal_success_break=sum(y["CC","full"]*(1-y[o,a]) for o in ("AB","BA") for a in TIMINGS[1:])/6)
    return result
