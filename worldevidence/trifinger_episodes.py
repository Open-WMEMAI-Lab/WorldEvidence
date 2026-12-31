"""Episode metadata validation for the original TriFinger recording format."""
import numpy as np


def episode_bounds(timeouts, n, publisher_ends=None):
    flags = np.asarray(timeouts)
    if flags.shape not in ((n,), (n, 1)) or not np.isin(flags, (0, 1)).all():
        raise ValueError("Invalid publisher timeout shape or values")
    ends = np.flatnonzero(flags.reshape(-1))
    if not len(ends):
        raise ValueError("No publisher-marked episode endings")
    starts = np.r_[0, ends[:-1] + 1]
    lengths = ends - starts + 1
    values, counts = np.unique(lengths, return_counts=True)
    audit = dict(rows=int(n), timeout_count=len(ends),
                 length_histogram={str(int(k)): int(v) for k, v in zip(values, counts)},
                 last_timeout=int(ends[-1]), unmarked_tail_rows=int(n-1-ends[-1]),
                 publisher_ends="not present")
    if publisher_ends is not None:
        e = np.asarray(publisher_ends)
        if e.ndim != 1 or e.dtype.kind not in "iu":
            raise ValueError("Invalid publisher episode_ends array")
        if np.array_equal(e, ends):
            audit["publisher_ends"] = "matches inclusive timeout indices"
        elif np.array_equal(e, ends + 1):
            audit["publisher_ends"] = "matches exclusive timeout endpoints"
        else:
            audit["publisher_ends"] = "conflicting metadata"
            raise ValueError(f"Conflicting publisher episode metadata: {audit}; "
                             f"episode_ends count={len(e)}, first={e[:8].tolist()}, "
                             f"timeout first={ends[:8].tolist()}")
    return starts, ends, audit


def window_steps(length, history=8, horizon=16, stride=24):
    return np.arange(history, length-horizon, stride, dtype=np.int64)
