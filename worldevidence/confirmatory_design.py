"""Compute finite-menu memory-oracle scores and distribution-free design quantities. Unit tests verify arithmetic on abstract binary tables."""
import argparse
import json
import math
from pathlib import Path


def finite_memory_oracle(table):
    """Rows are executed fixed traces; columns are equiprobable hidden worlds."""
    if not table or not table[0] or any(len(r)!=len(table[0]) for r in table):
        raise ValueError("Complete rectangular outcome table required")
    if any(type(v) not in (int,bool) or v not in (0,1) for r in table for v in r):
        raise ValueError("Native binary outcomes required")
    n=len(table[0])
    informed=sum(max(r[j] for r in table) for j in range(n))/n
    blind=max(sum(r) for r in table)/n
    return dict(worlds=n,traces=len(table),informed_ceiling=informed,
        blind_ceiling=blind,information_gap=informed-blind,
        necessary_for_perfect_menu_success=(informed==1 and blind<1))


def power_bound(delta,claims=30,alpha=.05,beta=.2):
    """Sufficient independent clusters for a one-sided paired mean contrast.

    Each independent cluster contributes a prespecified score in [-1,1].
    Bonferroni and Hoeffding control familywise type-I error; per-claim power
    is >= 1-beta if its true mean is >= delta. Not joint power.
    """
    if not 0<delta<=1 or not 0<alpha<1 or not 0<beta<1 or type(claims)!=int or claims<1:
        raise ValueError("Invalid design")
    return math.ceil(2*(math.sqrt(math.log(claims/alpha))+math.sqrt(math.log(1/beta)))**2/delta**2)


def critical_mean(n,claims=30,alpha=.05):
    if type(n)!=int or n<1 or type(claims)!=int or claims<1 or not 0<alpha<1:
        raise ValueError("Invalid design")
    return math.sqrt(2*math.log(claims/alpha)/n)


def zero_shortcut_upper(n,claims=30,alpha=.05):
    """Exact one-sided binomial upper bound after zero successes, Bonferroni."""
    if type(n)!=int or n<1 or type(claims)!=int or claims<1 or not 0<alpha<1:
        raise ValueError("Invalid design")
    return -math.expm1(math.log(alpha/claims)/n)


def shortcut_sample_size(epsilon,claims=30,alpha=.05):
    if not 0<epsilon<1:raise ValueError("Invalid shortcut tolerance")
    zero_shortcut_upper(1,claims,alpha)
    return math.ceil(math.log(alpha/claims)/math.log1p(-epsilon))


def design():
    return dict(status="prospective_sufficient_sample_sizes_not_observed_power",
        claims=30,familywise_alpha=.05,per_claim_power=.8,
        required_independent_clusters={str(d):power_bound(d) for d in (.05,.1,.15,.2,.3)},
        zero_success_shortcut_clusters={str(e):shortcut_sample_size(e) for e in (.01,.025,.05,.1)},
        limits="One preregistered contrast per model/dataset; other contrasts require a new multiplicity allocation. Independent draws of bounded clusters required; repeated frames, seeds, starts or shifts within a task are not new independent clusters. The shortcut bound applies only to a specified tested strategy with independent Bernoulli outcomes. No universal shortcut exclusion, hardware evidence or novelty claim.")


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=Path("/kaggle/working/output/confirmatory-design.json"));a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    q=design();a.output.write_text(json.dumps(q,indent=2)+"\n");print(json.dumps(q,indent=2))

if __name__=="__main__":main()
