"""Closed forms of the letter (Section III-D).  Used only to compare with the simulation (E3/E4)."""

import numpy as np


def k_fresh(tau, c, phi):
    """Fresh-label mode: hollow / honest claim ratio for a long round (eq. in Sec. III-D).  tau includes transfer
    and path delays of one query round trip as seen by the tenant."""
    return max(tau, c) / max(tau, phi)


def k_count_fresh(tau, c):
    """Same, when the operator only counts queries (no timing test)."""
    return max(tau, c) / tau


def k_reuse(E_max, M, D, c, phi):
    """Label reuse (eq. 5): min(E_max M, D/phi) / min(E_max M, D/c), for a tenant that does not wait for labels."""
    cap = E_max * M
    return min(cap, D / phi) / min(cap, D / c)


def regime_ratio(teacher_ms_per_sample, phi_ms_per_sample):
    """tau / phi per sample (the batch cancels): fresh-label timing adds protection only if this is < 1."""
    return teacher_ms_per_sample / phi_ms_per_sample


def theory_curve_fresh(ratios, c, phi):
    return np.array([k_fresh(x * phi, c, phi) for x in ratios])
