"""Deterministic, acquisition-cluster-disjoint cohort selection, before scoring."""
import hashlib


def key(label, value):
    return hashlib.sha256(("WE-confirmatory-v2:" + label + ":" + value).encode()).hexdigest()


def split_clusters(mapping, ntest, ncal=4):
    if type(ntest) is not int or ntest < 1 or type(ncal) is not int or ncal < 1:
        raise ValueError("Invalid cohort size")
    if not mapping or any(not isinstance(e,str) or not e.strip() or not isinstance(c,str) or not c.strip()
                          for e,c in mapping.items()):
        raise ValueError("Missing source episode or acquisition cluster")
    groups = {}
    for episode, cluster in mapping.items():
        groups.setdefault(cluster, []).append(episode)
    ordered = sorted(groups, key=lambda c:(key("cluster",c),c))
    need = 8 + ncal + ntest
    if len(ordered) < need:
        raise ValueError(f"Need {need} distinct acquisition clusters; have {len(ordered)}")
    selected = [min(groups[c],key=lambda e:(key("episode",e),e)) for c in ordered[:need]]
    return dict(donor=selected[:8],calibration=selected[8:8+ncal],test=selected[8+ncal:])


def validate_split(records, mapping, split, ntest, ncal=4):
    expected = split_clusters(mapping,ntest,ncal)
    if split != expected:
        raise ValueError("Changed preregistered cohort")
    ids = [e for k in ("donor","calibration","test") for e in split[k]]
    if set(records) != set(ids) or len(ids) != len(set(ids)):
        raise ValueError("Export does not cover exactly the selected episodes")
    if len({mapping[e] for e in ids}) != len(ids):
        raise ValueError("Acquisition cluster reused")
    return expected
