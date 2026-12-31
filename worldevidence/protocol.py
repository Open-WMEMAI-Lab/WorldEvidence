"""Frozen phase-1 design. All positions in metres, mass in kg."""
import itertools
import numpy as np

VERSION = "push-reset-v1"
ENV_ID = "FetchPush-v4"
RESOLUTION = 0.002
HORIZON = 48
BUDGETS = (0, 8, 24, 40, 48)
PROBES = ("idle", "x_short", "y_short")
PLANS = ("idle", "x_short", "x_long", "nx_short", "nx_long",
         "y_short", "y_long", "ny_short", "ny_long")
GOAL_NAMES = ("hold", "x_near", "x_far", "nx_near", "y_near", "y_far", "ny_near")
GOAL_OFFSETS = np.array([[0,0], [.04,0], [.11,0], [-.04,0],
                         [0,.04], [0,.11], [0,-.04]], dtype=np.float64)
# Each split is a separate declared prior, uniform across its four worlds.
# Context seed ranges are non-overlapping. Parameter OOD is relative to train.
SPLITS = {
    "train": (100000, (0.75, 1.5), (0.35, 0.85)),
    "validation": (200000, (0.75, 1.5), (0.35, 0.85)),
    "test_id": (300000, (0.75, 1.5), (0.35, 0.85)),
    "test_mass": (400000, (2.25, 3.0), (0.35, 0.85)),
    "test_friction": (500000, (0.75, 1.5), (0.12, 1.25)),
    "test_joint": (600000, (2.25, 3.0), (0.12, 1.25)),
}

def worlds(split):
    _, masses, frictions = SPLITS[split]
    return np.array(list(itertools.product(masses, frictions)), dtype=np.float64)

def quantize(obs):
    x = np.asarray(obs["observation"][:6], dtype=np.float64)
    if x.shape != (6,) or not np.isfinite(x).all():
        raise ValueError("Invalid grip/object observation")
    return np.rint(x / RESOLUTION).astype(np.int32)

def decode(q):
    return np.asarray(q, dtype=np.float64) * RESOLUTION

def control(plan, t, q0, q):
    """Fixed finite library; policy sees only the declared quantized channel."""
    if plan == "idle" or t >= 40:
        return np.zeros(4, dtype=np.float64)
    direction_name, length = plan.split("_")
    d = np.array({"x":[1.,0.], "nx":[-1.,0.], "y":[0.,1.],
                  "ny":[0.,-1.]}[direction_name])
    p0 = decode(q0)
    current = decode(q)
    obj = p0[3:6]
    behind = obj[:2] - 0.075*d
    z = obj[2] + 0.005
    if t < 8:
        target = np.r_[p0[:2], obj[2]+0.15]
    elif t < 16:
        target = np.r_[behind, obj[2]+0.15]
    elif t < 24:
        target = np.r_[behind, z]
    else:
        distance = 0.065 if length == "short" else 0.145
        fraction = (t-23)/16
        target = np.r_[behind + (0.075+distance)*fraction*d, z]
    # Fetch Cartesian action is scaled internally by 0.05 m.
    return np.r_[np.clip((target-current[:3])/0.05, -1., 1.), 0.]

def goals(q0):
    return decode(q0)[3:5] + GOAL_OFFSETS

def utilities(final_xyz, target_xy):
    """Evaluator-only bounded final-position utility, and success within 3 cm."""
    xyz = np.asarray(final_xyz)
    dist = np.linalg.norm(xyz[...,None,:2] - target_xy, axis=-1)
    # Table surface z=0.4, nominal cube center z=0.425. Off-table is failure.
    on_table = (xyz[...,2] >= 0.39) & (xyz[...,2] <= 0.49)
    score = np.maximum(0., 1.-dist/0.20)*on_table[...,None]
    success = (dist <= 0.03) & on_table[...,None]
    return score, success
