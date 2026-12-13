"""S1, step 1: closed form of the largest claim the xApp accepts on one watcher record.

The test (referee_v2.check) accepts a claim N when the three checks of Section III-A hold:
  count   N <= E_max * min(M_hat, number of label completions seen), M_hat = label batches counted up to
          u + 2*eps - 2*d_min, capped at M
  window  u - t0 >= N*s + 2*d_min - 2*eps                                   (eq. 2)
  labels  u - C_k >= (N - E_max*(k-1) - 1)*s + p + 2*d_min - 2*eps,
          for every k with N > E_max*(k-1)                                   (eq. 3)
with s = phi and p = phi_U for the deployed test, and s = phi + phi_U, p = phi_B + phi_U for the
stricter variant of Proposition 2 (exact=True).

Each check alone accepts a downward-closed set {N <= bound}, so the largest accepted claim is the
minimum of three bounds:
  count bound   E_max * min(M_hat, len(C))
  window bound  floor((u - t0 - 2*d_min + 2*eps) / s)
  label bound   min over k of  E_max*(k-1) + max(0, 1 + floor((u - C_k - p - 2*d_min + 2*eps) / s))
The label bound for one k: either N <= E_max*(k-1) (the condition does not apply), or
N - E_max*(k-1) - 1 <= (u - C_k - p - 2*d_min + 2*eps) / s.

Returns -1 if no claim is accepted, which happens only when the window bound is negative (N = 0 passes
the count and label checks). This file reads the watcher record with the same two primitives as the
test (bytes counted, label completion times); it does not call the test itself, so step 3 can compare
the two.
"""

import math

import numpy as np

from events import batches_seen, bytes_by, label_completion_times


def _floors(floors, exact):
    """Step floor s and post-label floor p, as in referee_v2."""
    if exact:
        return floors.phi + floors.phi_U, floors.phi_B + floors.phi_U
    return floors.phi, floors.phi_U


def bounds(obs, floors, spec, exact=False):
    """The three bounds of the closed form, for reporting which check binds."""
    s, p = _floors(floors, exact)
    d, eps = spec.d_min, spec.eps
    u, t0 = obs["u"], obs["t0"]
    m_hat = min(batches_seen(obs, u + 2 * eps - 2 * d), spec.M)
    C = np.asarray(label_completion_times(obs), dtype=float)
    count = spec.E_max * min(m_hat, len(C))
    window = math.floor((u - t0 - 2 * d + 2 * eps) / s)
    if C.size:
        k = np.arange(1, C.size + 1)
        per_k = spec.E_max * (k - 1) + np.maximum(0, 1 + np.floor((u - C - p - 2 * d + 2 * eps) / s))
        label = int(per_k.min())
    else:
        label = math.inf
    return dict(count=count, window=window, label=label)


def largest_accepted(obs, floors, spec, exact=False):
    """Largest N the test accepts on this record (-1 if none)."""
    b = bounds(obs, floors, spec, exact)
    n = min(b["count"], b["window"], b["label"])
    return int(max(n, -1))
