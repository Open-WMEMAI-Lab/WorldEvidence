"""Define metrics for physical trajectory selection."""
import hashlib
import numpy as np

MODELS = ('lewm', 'hjepa_l2', 'jepa_wm_droid', 'dino_wm_droid', 'vjepa2_ac_droid', 'robojepa')
SHIFTS = ('clean', 'dim', 'noise', 'blur', 'occlusion', 'delay')
QUERY, HORIZON = 6, 30
SCHEDULES = {'early': (3, 6, 9, 30), 'late': (21, 24, 27, 30),
             'uniform': (6, 15, 24, 30), 'goal_only': (30,)}
TIMES = tuple(sorted(set().union(*SCHEDULES.values())))


def split(ids):
    if len(ids) != 16 or len(set(ids)) != 16:
        raise ValueError('Expected 16 distinct publisher episodes')
    order = sorted(ids, key=lambda x: hashlib.sha256(('WE-physical-plan-v1:'+x).encode()).hexdigest())
    return dict(donor=order[:8], calibration=order[8:12], test=order[12:])


def physical_cost(candidates, reference):
    a, b = np.asarray(candidates, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if a.ndim != 3 or a.shape[1:] != (HORIZON, 7) or b.shape != (HORIZON, 7):
        raise ValueError('Expected measured Cartesian delta trajectories')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite physical motion')
    return np.linalg.norm(a[:, :, :3].cumsum(1)-b[:, :3].cumsum(0), axis=-1).mean(1)


def rank_average(cost, steps):
    x = np.asarray(cost, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(TIMES) or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError('Incomplete native goal costs')
    cols = x[:, [TIMES.index(t) for t in steps]]
    # Midranks are invariant to increasing per-waypoint cost transformations.
    r = (cols[:, None, :] > cols[None, :, :]).sum(1) + .5*(cols[:, None, :] == cols[None, :, :]).sum(1)
    return r.mean(1)


def evaluate(cost, truth):
    q = np.asarray(truth, dtype=np.float64)
    if q.shape != (8,) or not np.isfinite(q).all() or (q < 0).any() or np.shape(cost) != (8, len(TIMES)):
        raise ValueError('Expected fixed eight-candidate menu')
    out = {}
    for arm, steps in SCHEDULES.items():
        chosen = int(np.argmin(rank_average(cost, steps)))
        out[arm] = dict(index=chosen, error_m=float(q[chosen]), regret_m=float(q[chosen]-q.min()))
    return out


def transfer(calibration, test):
    arms = tuple(a for a in SCHEDULES if a != 'goal_only')
    if not calibration or not test:
        raise ValueError('Empty split')
    def means(rows):
        if any(set(r) != set(SCHEDULES) for r in rows):
            raise ValueError('Incomplete paired rows')
        vals = {a: float(np.mean([r[a]['regret_m'] for r in rows])) for a in arms}
        if not all(np.isfinite(x) and x >= 0 for x in vals.values()):
            raise ValueError('Invalid regret')
        return vals
    c, t = means(calibration), means(test)
    chosen = min(c, key=c.get)
    best = min(t, key=t.get)
    return dict(chosen=chosen, calibration=c, test=t, hindsight_best=best,
                extra_regret_m=t[chosen]-t[best])
