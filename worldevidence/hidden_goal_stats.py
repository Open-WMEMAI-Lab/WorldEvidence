"""Exact finite-design statistics for the hidden-goal first-hit experiment."""
from math import comb

def tail(n,k,p):
    if not 0<=p<=1 or not 0<=k<=n+1:raise ValueError("Invalid binomial parameters")
    return sum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(k,n+1))

def critical(n,alpha=.05/6):
    if n<1 or not 0<alpha<1:raise ValueError("Invalid design")
    # Integer arithmetic at p=1/2; no floating point underflow.
    total=0
    for k in range(n,-1,-1):
        total+=comb(n,k)
        if total>alpha*2**n:return k+1
    return 0

def design(p=.65,power=.90,alpha=.05/6):
    if not .5<p<1 or not 0<power<1:raise ValueError("Invalid alternative")
    for n in range(1,1001):
        k=critical(n,alpha)
        actual=tail(n,k,p)
        if actual>=power:return dict(n=n,critical=k,alpha=alpha,alternative=p,power=actual)
    raise ValueError("Design exceeds search range")

def score(flags,target):
    if target not in (0,1):raise ValueError("Invalid goal")
    for a,b in flags:
        if a and b:return -1 # simultaneous: neither goal earns credit
        if a:return 0
        if b:return 1
    return -1

def report(rows):
    if not rows:raise ValueError("No independent assignments")
    seen=set();wins=0
    for r in rows:
        key=tuple(r["context"])
        if key in seen:raise ValueError("Repeated assignment")
        seen.add(key)
        if r["target"] not in (0,1) or r["first_hit"] not in (-1,0,1):
            raise ValueError("Invalid recorded outcome")
        wins+=int(r["target"]==r["first_hit"])
    n=len(rows);k=critical(n)
    return dict(n=n,wins=wins,rate=wins/n,critical=k,
        conservative_p=tail(n,wins,.5),reject_at_bonferroni=wins>=k,
        power_at_independent_p65=tail(n,k,.65))
