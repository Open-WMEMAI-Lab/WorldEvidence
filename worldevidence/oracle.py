"""Evaluate the exact finite-population decision oracle."""
import numpy as np

def partition(q, a, k):
    """Equivalence classes of declared observation AND action histories."""
    if q.ndim != 3 or a.ndim != 3 or len(q) != len(a):
        raise ValueError("Expected [world,time,feature] histories")
    if not 0 <= k < q.shape[1] or k > a.shape[1]:
        raise ValueError("Invalid evidence budget")
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite actions")
    groups = {}
    for i in range(len(q)):
        # Actions are deterministic float64 functions of quantized observations.
        # Normalize signed zero; record exact actions, no approximate clustering.
        actions = np.where(a[i,:k] == 0, 0., a[i,:k]).astype("<f8")
        key = (q[i,:k+1].astype("<i4").tobytes(), actions.tobytes())
        groups.setdefault(key, []).append(i)
    return list(groups.values())

def evaluate(q, a, u, k):
    """Uniform prior over rows. u[world,plan,goal]. Returns per-goal values."""
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 3 or len(u) != len(q) or not len(u) or not np.isfinite(u).all():
        raise ValueError("Invalid utility tensor")
    if np.any((u < 0) | (u > 1)):
        raise ValueError("Utilities must be in [0,1]")
    groups = partition(q, a, k)
    privileged = u.max(axis=1).mean(axis=0)
    bayes = np.zeros(u.shape[2])
    choice = np.empty((len(u),u.shape[2]), dtype=np.int64)
    for indices in groups:
        avg = u[indices].mean(axis=0)
        best = avg.argmax(axis=0)
        bayes += len(indices)/len(u)*avg.max(axis=0)
        choice[indices] = best
    gap = privileged-bayes
    if np.min(gap) < -1e-12:
        raise AssertionError("Oracle inequality violated")
    return {"privileged":privileged, "bayes":bayes,
            "evidence_deficit":gap, "choice":choice,
            "classes":len(groups)}

def model_values(u, choices):
    """Matched-policy model evaluation; never supply oracle choices to learner."""
    u, choices = np.asarray(u), np.asarray(choices)
    if choices.shape != (u.shape[0],u.shape[2]) or choices.dtype.kind not in "iu":
        raise ValueError("Expected integer choices [world,goal]")
    if np.any((choices < 0) | (choices >= u.shape[1])):
        raise ValueError("Invalid plan choice")
    return u[np.arange(len(u))[:,None], choices, np.arange(u.shape[2])[None,:]].mean(axis=0)
