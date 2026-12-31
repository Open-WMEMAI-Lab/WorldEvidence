"""Prespecified power analysis for physical evidence-allocation transfer.
Use acquisition clusters as the independent units and one signed contrast
per model and target embodiment with frozen source calibration."""
import math
from statistics import mean

MODELS = ('lewm', 'hjepa_l2', 'jepa_wm_droid', 'dino_wm_droid', 'vjepa2_ac_droid', 'robojepa')
DOMAINS = ('droid', 'bridge', 'rt1', 'soarm', 'ur5')
SHIFTS = ('dim', 'noise', 'blur', 'occlusion', 'delay')
SOURCE = {d: ('bridge' if d == 'droid' else 'droid') for d in DOMAINS}
CLAIMS = len(MODELS) * len(DOMAINS)
ALPHA = .05
BETA = .2
DELTA = .2


def required_clusters(delta=DELTA, joint=False):
    if not 0 < delta <= 1:
        raise ValueError('Invalid bounded effect')
    beta = BETA / CLAIMS if joint else BETA
    return math.ceil(2 * (math.sqrt(math.log(CLAIMS / ALPHA)) + math.sqrt(math.log(1 / beta))) ** 2 / delta ** 2)


def contrast(cluster_values):
    """Hoeffding lower bound/p-value; valid conditional on independent clusters.

    Passing the count gate does not prove those assumptions or an effect.
    Joint power is a sufficient union-bound design, not observed power.
    """
    x = tuple(float(v) for v in cluster_values)
    if not x or any(not math.isfinite(v) or not -1 <= v <= 1 for v in x):
        raise ValueError('Expected finite signed cluster-level differences in [-1,1]')
    n = len(x)
    effect = mean(x)
    lower = max(-1., effect - math.sqrt(2 * math.log(CLAIMS / ALPHA) / n))
    p = math.exp(-n * max(effect, 0.) ** 2 / 2)
    return dict(n=n, mean=effect, simultaneous_lower=lower, adjusted_p=min(1., CLAIMS * p),
                required_per_claim=required_clusters(), required_joint=required_clusters(joint=True),
                per_claim_count_gate=n >= required_clusters(), joint_count_gate=n >= required_clusters(joint=True),
                rejects_zero_conditional=lower > 0)


def aggregate(values, mapping):
    """Average five within-episode OOD contrasts, then episodes within cluster."""
    if not values or set(values) != set(mapping):
        raise ValueError('Episode coverage mismatch')
    groups = {}
    for episode, row in values.items():
        if set(row) != set(SHIFTS):
            raise ValueError('Exactly five paired shifts required')
        x = tuple(float(row[k]) for k in SHIFTS)
        if any(not math.isfinite(v) or not -1 <= v <= 1 for v in x):
            raise ValueError('Invalid paired shift difference')
        cluster = mapping[episode]
        if not isinstance(cluster, str) or not cluster.strip():
            raise ValueError('Missing acquisition-cluster identifier')
        groups.setdefault(cluster, []).append(mean(x))
    return {k: mean(v) for k, v in sorted(groups.items())}


def design():
    return dict(models=list(MODELS), domains=list(DOMAINS), shifts=list(SHIFTS), fixed_source=SOURCE,
                claims=CLAIMS, familywise_alpha=ALPHA, minimum_effect=DELTA,
                per_claim_power=1-BETA, family_power_target=1-BETA,
                independent_clusters_per_claim=required_clusters(),
                independent_clusters_for_joint_design=required_clusters(joint=True),
                estimand='mean independent-cluster rank-regret improvement over uniform; five OODs equally weighted; source schedule fixed before target scores',
                assumptions='Independent acquisition-cluster draws; frozen disjoint donor and source calibration; no target selection; bounded contrasts. No empirical power or population inference without these assumptions.')
