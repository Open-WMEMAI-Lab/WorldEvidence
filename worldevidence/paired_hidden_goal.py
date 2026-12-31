"""Complete matched descriptive effects at the preregistered delay."""
ARMS = ("visible", "correct", "swapped", "reset", "blind")


def summarize(contexts, rows, delay=80):
    """Every context contributes once, on its assigned target, including failure."""
    def key(x):
        return (x["pair"], x["start"], x["layout"])
    targets = {key(x): x["target"] for x in contexts}
    if not targets or len(targets) != len(contexts) or any(t not in (0, 1) for t in targets.values()):
        raise ValueError("Invalid assigned contexts")
    outcomes = {}
    for row in rows:
        if row["delay"] != delay:
            continue
        k = key(row["context"])
        if k not in targets or row["arm"] not in ARMS or row["target"] not in (0, 1) or row["first_hit"] not in (-1, 0, 1):
            raise ValueError("Invalid delayed outcome")
        if row["target"] != targets[k]:
            continue
        cell = (k, row["arm"])
        if cell in outcomes:
            raise ValueError("Repeated matched outcome")
        outcomes[cell] = int(row["first_hit"] == targets[k])
    if set(outcomes) != {(k, a) for k in targets for a in ARMS}:
        raise ValueError("Incomplete matched outcome cohort")
    n = len(targets)
    rates = {a: sum(outcomes[k, a] for k in targets) / n for a in ARMS}
    contrasts = {}
    for arm in ("swapped", "reset", "blind", "visible"):
        wins = sum(outcomes[k, "correct"] > outcomes[k, arm] for k in targets)
        losses = sum(outcomes[k, "correct"] < outcomes[k, arm] for k in targets)
        contrasts["correct_minus_" + arm] = dict(improved=wins, worsened=losses, ties=n-wins-losses, difference=(wins-losses)/n)
    return dict(n=n, delay=delay, rates=rates, contrasts=contrasts,
                limits="Matched descriptive effects, not additional confirmatory hypothesis tests or observed power.")
