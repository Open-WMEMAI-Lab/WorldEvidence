"""Compute bounded paired forecast contrasts at episode level."""
from math import ceil, isfinite, log, sqrt


def advantage(control, factual):
    if not all(isfinite(x) and x >= 0 for x in (control, factual)):
        raise ValueError("Nonfinite or negative error")
    return 0.0 if control + factual == 0 else (control - factual) / (control + factual)


def summarize(rows, control, alpha=.05/30, delta=.2, beta=.2):
    if not rows or not 0 < alpha < 1 or not 0 < delta <= 1 or not 0 < beta < 1:
        raise ValueError("Invalid design")
    values = []
    seen = set()
    for row in rows:
        i = row["test_index"]
        if i in seen:
            raise ValueError("Duplicate episode")
        seen.add(i)
        a, b = row["errors"][control], row["errors"]["full"]
        if len(a) != 8 or len(b) != 8:
            raise ValueError("Incomplete horizon")
        if not all(isfinite(x) and x >= 0 for x in (*a, *b)):
            raise ValueError("Invalid horizon error")
        values.append(advantage(sum(a)/8, sum(b)/8))
    n = len(values)
    mean = sum(values)/n
    radius = sqrt(2*log(1/alpha)/n)
    required = ceil(2*(sqrt(log(1/alpha))+sqrt(log(1/beta)))**2/delta**2)
    return dict(n=n, mean=mean, conditional_lower=max(-1., mean-radius),
                required_independent_episodes=required, design_delta=delta,
                per_claim_power_target=1-beta, alpha=alpha,
                sample_count_gate=n>=required,
                limits="Descriptive; conditional bound only for independent episodes; sample count alone cannot establish independence, OOD or memory necessity.")
