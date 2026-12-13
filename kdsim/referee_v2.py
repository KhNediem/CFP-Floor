"""The xApp checks of the letter (Section III, eqs. 2-3) applied to what the watcher observed.

Deterministic: no calibration, no alpha.  Margins: 2*d_min (two traversals) and 2*eps (two timestamps).
exact=False (the test the letter uses): step floor phi (compute only, sound under micro-batching) and
    phi_U after the k-th label completion (sound under micro-batching).
exact=True (the exact variant of Proposition 2: no micro-batching, no accumulation, labels in order): step floor
    phi + phi_U (updates are sequential) and phi_B + phi_U after a label completion.
"""

import numpy as np

from events import batches_seen, bytes_by, label_completion_times


def _post_label_floor(floors, exact):
    return (floors.phi_B + floors.phi_U) if exact else floors.phi_U


def _step_floor(floors, exact):
    return (floors.phi + floors.phi_U) if exact else floors.phi


def _label_need(N, C, floors, spec, exact):
    """For every k with N > E_max (k-1): the floor of the work that must follow the k-th label completion."""
    k = np.arange(1, len(C) + 1)
    sel = N > spec.E_max * (k - 1)
    need = (N - spec.E_max * (k[sel] - 1) - 1) * _step_floor(floors, exact) + _post_label_floor(floors, exact) \
        + 2 * spec.d_min - 2 * spec.eps
    return C[sel], need


def check(obs, N, floors, spec, exact=False):
    """Returns (accepted, details).  details: count_ok, Mhat, window_slack, label_slack (ms; >= 0 means satisfied)."""
    eps, d = spec.eps, spec.d_min
    u, t0 = obs["u"], obs["t0"]
    # labels counted up to u + 2 eps - 2 d_min: a label the tenant used passed the watcher at least 2 d_min before
    # COMMIT did, so with timestamp errors its stamp is at most 2 eps - 2 d_min after COMMIT's (S1 finding)
    Mhat = batches_seen(obs, u + 2 * eps - 2 * d)   # a batch counts at 99 % of its bytes (S12)
    Mhat = min(Mhat, spec.M)             # capped at the M batches of the job specification (label reuse) / max queries (fresh)
    count_ok = N <= spec.E_max * Mhat
    window_slack = (u - t0) - (N * _step_floor(floors, exact) + 2 * d - 2 * eps)
    C = label_completion_times(obs)
    Ck, need = _label_need(N, C, floors, spec, exact)
    label_slack = float(np.min((u - Ck) - need)) if Ck.size else np.inf
    if N > spec.E_max * len(C):          # claims more uses than labelled batches ever arrived
        count_ok = False
    ok = bool(count_ok and window_slack >= 0 and label_slack >= 0)
    return ok, dict(count_ok=count_ok, Mhat=Mhat, window_slack=window_slack, label_slack=label_slack)


def earliest_commit(obs, N, floors, spec, exact=False):
    """Earliest watcher time at which a COMMIT claiming N steps passes eqs. 2-3 (ignores the count check)."""
    u = obs["t0"] + N * _step_floor(floors, exact) + 2 * spec.d_min - 2 * spec.eps
    Ck, need = _label_need(N, label_completion_times(obs), floors, spec, exact)
    u = float(max(u, np.max(Ck + need))) if Ck.size else float(u)
    return u + 1000 * float(np.spacing(max(1.0, abs(u))))   # nudge past float rounding so the boundary commit really passes check()


def hollow_max_claim(obs, floors, spec, exact=False):
    """Largest claim N a tenant that computed nothing can get accepted by the deadline, and its commit time.
    This is BY DEFINITION what the test accepts: the honest side of E3 comes from events.run_honest instead.
    earliest_commit is increasing in N, so a binary search finds the largest N meeting the deadline; the count
    check is then enforced by stepping down."""
    n_max = spec.E_max * min(len(label_completion_times(obs)), spec.M)
    lo, hi = 0, n_max
    while lo < hi:                                   # largest N with earliest_commit(N) <= D
        mid = (lo + hi + 1) // 2
        if earliest_commit(obs, mid, floors, spec, exact) <= spec.D:
            lo = mid
        else:
            hi = mid - 1
    for N in range(lo, 0, -1):
        u = earliest_commit(obs, N, floors, spec, exact)
        if check(dict(obs, u=u), N, floors, spec, exact)[0]:
            return N, u
    return 0, obs["t0"]


def teacher_check(obs, floor_T, spec):
    """Flags every reply whose time from the first query byte to the last reply byte beats the teacher's floor."""
    rt = obs["rbar"] - obs["a"]
    return rt < floor_T + 2 * spec.d_min - 2 * spec.eps


def check_v1(obs, N, floors):
    """The OLD (v1) test, in its most lenient form (no delay subtracted, no margin): reject if the summed
    'reply -> next query' gaps are shorter than N floors.  Used only to show why v1 was abandoned."""
    from events import turn_time_v1
    return turn_time_v1(obs, N) >= N * floors.phi
