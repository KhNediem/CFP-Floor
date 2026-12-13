"""S1, step 5: soundness and tightness of the test against the independent oracle.

For each random case: true times at the tenant (START, label pieces, COMMIT) -> oracle_s1.max_steps gives N_o,
the most steps a peak-speed tenant can finish. The same times are turned into a watcher record (one-way
delays >= d_min, label transfer, optional extra replies, timestamp errors within eps) in two views:
  random  each timestamp off by U(-eps, eps)
  worst   START eps late, labels eps late, COMMIT eps early (all towards rejection)
Then:
  soundness  closed form >= N_o, and referee_v2.check accepts N_o itself (so ties cannot hide a failure)
  tightness  gap = closed form - N_o, against r*N_o + 2 (r = phi_U/phi); the extra that timestamp error and
             delays above d_min can add is reported as an allowance of (2 eps + extra delays) / phi steps
  tightness, watcher-equivalent  the watcher cannot tell a duplicated label reply from a new batch, so a
             peak-speed tenant that requested distinct batches could have produced the same record: N_eq is the
             oracle on the label times as the bytes show them (k-th complete batch + d_min), and gap_eq is
             measured against it
  exact      on the subset with eps = 0, delays exactly d_min, no transfer time and no extra replies, for
             plain and prefetching tenants: the stricter variant must accept exactly N_o (Proposition 2),
             and the gap must be below r*N_o + 5/3 (the slack bound as proved)

Tenant types: plain (labels at random times), prefetch (all labels early), microbatch (m = 2/4/8 pieces,
normal teacher), stream (m = 2/4/8 pieces, teacher streams label pieces; S7).

Usage:  python s1_step5_sound_tight.py [cases_per_type] [workers]
Writes  results/s1_step5.csv   (one row per case and view)
"""

import csv
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

import closed_form as cf
import oracle_s1 as orc
import referee_v2 as ref
from events import label_completion_times

SEED = 20261213
TYPES = ["plain", "prefetch", "microbatch", "stream"]
PIECES = [2, 4, 8]                             # micro-batch pieces m (step 6 overrides)
REAL_R = [0.031, 0.012, 0.002, 0.008]          # phi_U/phi of RTX 4090, A10, A100, H100 (Table I)
SPEC_BYTES = 1000.0
RES = Path(__file__).resolve().parent / "results"


def make_case(t, i):
    """True times at the tenant and the watcher record for case i of type t (index into TYPES)."""
    typ = TYPES[t]
    rng = np.random.default_rng([SEED, t, i])
    M, E = int(rng.integers(1, 5)), int(rng.integers(1, 4))
    phi = float(np.exp(rng.uniform(np.log(1.0), np.log(50.0))))
    r = float(rng.choice(REAL_R)) if rng.random() < 0.5 else float(rng.uniform(0.0, 0.5))
    phi_U = r * phi
    m = 1 if typ in ("plain", "prefetch") else int(rng.choice(PIECES))
    d_min = float(rng.uniform(0.0, 2.0))
    exact_cond = typ in ("plain", "prefetch") and rng.random() < 0.15
    if exact_cond:
        eps, xscale, xfer_max, n_extra = 0.0, 0.0, 0.0, 0
    else:
        eps = 0.0 if rng.random() < 0.2 else float(rng.uniform(0.0, 0.3 * phi))
        xscale = float(rng.uniform(0.0, 2.0))          # mean extra one-way delay above d_min (ms)
        xfer_max = 0.05 * phi
        n_extra = int(rng.integers(1, 3)) if rng.random() < 0.2 else 0

    def delay():
        return d_min + (float(rng.exponential(xscale)) if xscale > 0 else 0.0)

    # ---- true times at the tenant (START reaches it at 0) ----
    T = E * M * (phi + phi_U)
    if typ == "prefetch":
        A = np.sort(rng.uniform(0.0, 0.2 * (phi + phi_U), M))
    else:
        A = np.sort(rng.uniform(0.0, rng.uniform(0.0, 1.5) * T + 1e-9, M))
    if typ == "stream":
        pieces = []
        for a in A:
            w = float(rng.uniform(0.0, phi))
            pieces.append(tuple(max(0.0, a - w * (m - 1 - j) / m) for j in range(m)))
    else:
        pieces = [tuple([float(a)] * m) for a in A]
    labels_oracle = [p for p in pieces] if typ in ("microbatch", "stream") else [(p[0],) for p in pieces]
    c = float(rng.uniform(0.0, 1.3) * (T + A.max()))
    N_o = orc.max_steps(0.0, c, labels_oracle, E, phi, phi_U)

    # ---- watcher record (true watcher times) ----
    dS, dC = delay(), delay()
    reply_bytes = SPEC_BYTES / m if typ == "stream" else SPEC_BYTES
    rbar, extra_lab = [], 0.0
    for p in pieces:
        for a in (p if typ == "stream" else p[:1]):
            dL = delay()
            extra_lab = max(extra_lab, dL - d_min)
            rbar.append(a - dL)
    for _ in range(n_extra):                       # duplicated replies: real bytes, no new batch for the oracle
        for _ in range(m if typ == "stream" else 1):
            rbar.append(float(rng.uniform(-1.0, c)))
    rbar = np.sort(np.asarray(rbar))
    xfer = rng.uniform(0.0, xfer_max, rbar.size) if xfer_max > 0 else np.zeros(rbar.size)
    true = dict(t0=-dS, u=c + dC, r=rbar - xfer, rbar=rbar)
    rec = dict(true, a=true["r"], reply_bytes=reply_bytes, spec_bytes=SPEC_BYTES)
    C_true = np.asarray(label_completion_times(rec))[:M]          # k-th complete batch, as the true bytes show it
    # whole-batch view of the bytes; never below N_o, since the true tenant's own schedule also fits the record
    N_eq = max(N_o, orc.max_steps(0.0, c, [(float(a) + d_min,) for a in C_true], E, phi, phi_U)) if n_extra else N_o
    meta = dict(type=typ, i=i, M=M, E=E, phi=phi, r=r, m=m, d_min=d_min, eps=eps, exact_cond=exact_cond,
                n_extra=n_extra, c=c, N_o=N_o, N_eq=N_eq, extra_S=dS - d_min, extra_C=dC - d_min, extra_L=extra_lab,
                xfer_max=float(xfer.max()) if xfer.size else 0.0)
    return true, reply_bytes, rng, meta


def view(true, reply_bytes, rng, eps, kind):
    n = true["r"].size
    if kind == "random":
        e0, eu = rng.uniform(-eps, eps), rng.uniform(-eps, eps)
        el = rng.uniform(-eps, eps, n)
    else:                                          # towards rejection
        e0, eu, el = eps, -eps, np.full(n, eps)
    r = true["r"] + el
    rb = true["rbar"] + el
    return dict(t0=true["t0"] + e0, u=true["u"] + eu, a=r.copy(), r=r, rbar=rb,
                reply_bytes=reply_bytes, spec_bytes=SPEC_BYTES)


def one(arg):
    t, i = arg
    true, reply_bytes, rng, meta = make_case(t, i)
    F = NS(phi=meta["phi"], phi_F=meta["phi"] / 3, phi_B=2 * meta["phi"] / 3, phi_U=meta["r"] * meta["phi"])
    S = NS(E_max=meta["E"], M=meta["M"], eps=meta["eps"], d_min=meta["d_min"], D=1e12)
    rows = []
    for kind in ("random", "worst"):
        obs = view(true, reply_bytes, rng, meta["eps"], kind)
        n_cf = cf.largest_accepted(obs, F, S)
        n_ex = cf.largest_accepted(obs, F, S, exact=True)
        real_ok = bool(ref.check(obs, meta["N_o"], F, S)[0])
        N_o = meta["N_o"]
        allow = (2 * meta["eps"] + max(meta["extra_S"] + meta["extra_C"],
                                       meta["extra_C"] + meta["extra_L"] + meta["xfer_max"])) / meta["phi"]
        rows.append(dict(meta, view=kind, n_cf=n_cf, n_exact_variant=n_ex, real_test_accepts_N_o=real_ok,
                         sound=(n_cf >= N_o) and real_ok, gap=n_cf - N_o,
                         bound=meta["r"] * N_o + 2, allowance=allow,
                         gap_eq=n_cf - meta["N_eq"], bound_eq=meta["r"] * meta["N_eq"] + 2))
    return rows


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t0 = time.time()
    jobs = [(t, i) for t in range(len(TYPES)) for i in range(n)]
    with Pool(workers) as p:
        rows = [r for rs in p.imap(one, jobs, chunksize=500) for r in rs]
    RES.mkdir(exist_ok=True)
    out = RES / "s1_step5.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    bad = sum(not r["sound"] for r in rows)
    print(f"cases {len(jobs)}, rows {len(rows)}, soundness failures {bad}, time {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
