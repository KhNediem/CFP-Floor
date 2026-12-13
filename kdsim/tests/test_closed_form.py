"""S1, step 1: hand-checked cases for closed_form.largest_accepted."""

import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import closed_form as cf      # noqa: E402
import referee_v2 as ref      # noqa: E402


def record(C, u, t0=0.0, label_bytes=100):
    """A watcher record whose k-th label batch completes exactly at C[k-1] (one reply per batch)."""
    C = np.asarray(C, dtype=float)
    return dict(t0=t0, u=u, a=C - 2.0, r=C - 1.0, rbar=C, reply_bytes=label_bytes, spec_bytes=label_bytes)


def spec(E, M, eps=0.0, d_min=0.0):
    return SimpleNamespace(E_max=E, M=M, eps=eps, d_min=d_min, D=1e12)


F = SimpleNamespace(phi=10.0, phi_F=10.0 / 3, phi_B=20.0 / 3, phi_U=1.0)


def test_count_binds():
    # cap 2*3 = 6; window 10; labels k=1: 10, k=2: 9, k=3: 8
    assert cf.bounds(record([5, 30, 60], 100.0), F, spec(2, 3)) == dict(count=6, window=10, label=8)
    assert cf.largest_accepted(record([5, 30, 60], 100.0), F, spec(2, 3)) == 6


def test_label_binds():
    # u = 70: window 7; labels k=1: 1+6=7, k=2: 2+1+3=6, k=3: 4+1+0=5
    assert cf.largest_accepted(record([5, 30, 60], 70.0), F, spec(2, 3)) == 5
    s = spec(2, 3)
    assert ref.check(record([5, 30, 60], 70.0), 5, F, s)[0]
    assert not ref.check(record([5, 30, 60], 70.0), 6, F, s)[0]


def test_window_binds_and_margins():
    # labels all early; window floor((45 - 2*1 + 2*0.5)/10) = 4
    o = record([1, 2, 3], 45.0)
    assert cf.largest_accepted(o, F, spec(5, 3, eps=0.5, d_min=1.0)) == 4


def test_cap_at_M():
    # 4 batches arrive but the job specification has M = 2
    assert cf.bounds(record([1, 2, 3, 4], 1000.0), F, spec(3, 2))["count"] == 6


def test_none_accepted():
    # COMMIT before START + margins: window bound negative
    assert cf.largest_accepted(record([1], 0.5, t0=1.0), F, spec(1, 1)) == -1


def test_exact_variant_floors():
    # exact: s = 11, p = 20/3 + 1; u = 70: window 6; k=3: 4 + max(0, 1 + floor((70-60-7.667)/11)) = 5
    o = record([5, 30, 60], 70.0)
    assert cf.largest_accepted(o, F, spec(2, 3), exact=True) == 5
    assert ref.check(o, 5, F, spec(2, 3), exact=True)[0]
    assert not ref.check(o, 6, F, spec(2, 3), exact=True)[0]


def test_late_label_branch():
    # batch 3 completes after COMMIT (C3 = 85 > u = 70): its per-k bound uses max(0, .) -> E*(3-1) = 4,
    # and only 2 batches have fully passed by u, so the count bound is also 4
    o = record([5, 30, 85], 70.0)
    b = cf.bounds(o, F, spec(2, 3))
    assert b["count"] == 4 and b["label"] == 4
    assert cf.largest_accepted(o, F, spec(2, 3)) == 4
    assert ref.check(o, 4, F, spec(2, 3))[0] and not ref.check(o, 5, F, spec(2, 3))[0]


def test_label_just_short_branch():
    # x = u - C3 - p = 70 - 69.9 - 1 = -0.9 in [-s, 0): bound for k=3 is E*(k-1) = 4, not 5
    o = record([5, 30, 69.9], 70.0)
    assert cf.bounds(o, F, spec(2, 3))["label"] == 4
    assert ref.check(o, 4, F, spec(2, 3))[0] and not ref.check(o, 5, F, spec(2, 3))[0]


def test_count_uses_timestamp_tolerance():
    # S1 finding: the last label bytes are stamped 0.05 ms after the observed COMMIT (within 2*eps = 0.1 ms).
    # They must still be counted: counting only up to u gave M_hat = 0 and rejected a claim of 1 step.
    o = dict(t0=0.0, u=70.0, a=np.array([69.0]), r=np.array([69.5]), rbar=np.array([70.05]),
             reply_bytes=100, spec_bytes=100)
    Fs = SimpleNamespace(phi=10.0, phi_F=10.0 / 3, phi_B=20.0 / 3, phi_U=0.01)
    s = spec(1, 1, eps=0.05)
    assert ref.check(o, 1, Fs, s)[0]
    assert cf.largest_accepted(o, Fs, s) == 1
