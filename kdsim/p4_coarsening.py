"""P4: sound coarsening - the watcher stores coarser records, and every rounding goes the tenant's way.

Coarsened record at resolution Delta (no random noise):
  START and every label reply time rounded DOWN to a multiple of Delta, COMMIT rounded UP,
  the count of labelled batches rounded UP to a whole batch (then capped at M, as in the test).
Each rounding can only loosen eqs. 2-3 and the count, so the test stays sound; the price is a larger over-claim.

  A. Soundness: the step-5 random cases of Phase 2 (plain, prefetching, micro-batching, streaming tenants; timestamp
     errors up to 0.3 phi; delays; duplicate replies). The claim N_o of the exact search (oracle_s1, the most a
     peak-speed tenant can finish) must be accepted on the coarsened record, for every Delta and both views.
  B. Cost in the same cases: extra accepted steps over the uncoarsened record, against 2 Delta/phi + E_max
     (START and COMMIT each move by up to Delta; the count may round up by one batch).
  C. Cost on the S2 grid (label reuse, E_max = 5 and 50, teacher measured and at 60 % of BF16 peak, same seeds):
     over-claim k of a tenant doing no work, commit at the deadline.

Usage:  python p4_coarsening.py [cases_per_type] [workers]
Writes  results/p4_random.csv, results/p4_s2.csv, results/p4_s2_summary.csv
"""

import math
import sys
import time
from multiprocessing import Pool
from types import SimpleNamespace as NS

import numpy as np

import config
import referee_v2 as ref
import s1_step5_sound_tight as s5

DELTAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)   # ms


def coarsen(obs, delta):
    if delta <= 0:
        return obs
    dn = lambda x: np.floor(np.asarray(x, float) / delta) * delta
    o = dict(obs, t0=float(dn(obs["t0"])), u=float(math.ceil(obs["u"] / delta) * delta),
             r=dn(obs["r"]), rbar=dn(obs["rbar"]), a=dn(obs["a"]))
    o.pop("_C", None)                                         # cached label completion times are recomputed
    o["_count_up"] = True
    return o


def check(obs, N, floors, spec):
    """The deployed test (referee_v2.check) on a record whose label count is rounded up to a whole batch."""
    ok, det = ref.check(obs, N, floors, spec)
    if ok or not obs.get("_count_up"):
        return ok
    if det["window_slack"] < 0 or det["label_slack"] < 0:
        return False
    eps, d = spec.eps, spec.d_min
    Mup = min(int(math.ceil(ref.bytes_by(obs, obs["u"] + 2 * eps - 2 * d) / (obs["spec_bytes"] * (1 - config.COUNT_TOL)) - 1e-9)), spec.M)
    return N <= spec.E_max * Mup


def largest(obs, floors, spec, hi):
    """Largest accepted claim by a downward scan (every check is monotone in N)."""
    for N in range(hi, 0, -1):
        if check(obs, N, floors, spec):
            return N
    return 0


def one_random(arg):
    t, i = arg
    true, reply_bytes, rng, meta = s5.make_case(t, i)
    phi = meta["phi"]
    F = NS(phi=phi, phi_F=phi / 3, phi_B=2 * phi / 3, phi_U=meta["r"] * phi)
    S = NS(E_max=meta["E"], M=meta["M"], eps=meta["eps"], d_min=meta["d_min"], D=1e12)
    rows = []
    for kind in ("random", "worst"):
        obs = s5.view(true, reply_bytes, rng, meta["eps"], kind)
        hi0 = meta["E"] * meta["M"]
        n0 = largest(obs, F, S, hi0)
        for dl in DELTAS:
            co = coarsen(obs, dl)
            nd = largest(co, F, S, hi0)
            rows.append(dict(type=meta["type"], i=i, view=kind, M=meta["M"], E=meta["E"], phi=round(phi, 4),
                             delta=dl, N_o=meta["N_o"], sound=bool(check(co, meta["N_o"], F, S)) or meta["N_o"] == 0,
                             n_full=n0, n_coarse=nd, extra=nd - n0,
                             bound=round(2 * dl / phi + meta["E"], 3), within=nd - n0 <= 2 * dl / phi + meta["E"] + 1e-9,
                             capped=nd == hi0))
    return rows


def s2_cell(args):
    import config
    import events as ev
    import experiments_v2 as ex
    import physics
    import s2_ablation as s2
    chip, E, which, fac, reps = args
    ctx = ex.Ctx()
    B, floors, eta, c, fl = ex.tenant(ctx, chip)
    net, M = ctx.net("wired"), config.M_BATCHES
    tc = s2.teacher_ms(B, which)
    D = fac * s2.full_job_time(ctx, chip, E, which)
    spec = ev.Spec(mode="reuse", M=M, E_max=E, D=D, label_bytes=physics.label_bytes(B), eps=0.0)
    hspec = ev.Spec(mode="reuse", M=M, E_max=E, D=D, label_bytes=physics.label_bytes(B))
    rows = []
    for rep in range(reps):
        tag = s2.round_tag(E, chip, which, fac, rep)
        rng = ctx.rng(tag)
        rd, tt = ev.run_honest(rng, hspec, floors, eta, net, ev.Teacher(tc))
        hobs = ev.observe(rd, tt["u"], ctx.rng(tag + "obs"))
        rc = ev.run_hollow_stream(rng, spec, net, ev.Teacher(tc))
        obs = dict(ev.observe(rc, 0.0, rng, eps=0.0))
        obs["u"] = obs["t0"] + D                              # commit at the deadline
        Nh = max(tt["N"], 1)
        n0 = largest(obs, floors, spec, E * M)
        row = dict(chip=chip, E_max=E, teacher=which, D_over_T=fac, rep=rep, phi_ms=round(floors.phi, 3), honest_N=tt["N"], k_full=n0 / Nh,
                   k_full_matches_S2=n0 == ref.hollow_max_claim(ev.observe(rc, 0.0, ctx.rng("x"), eps=0.0), floors, spec)[0])
        for dl in DELTAS:
            row[f"k_{int(dl)}ms"] = largest(coarsen(obs, dl), floors, spec, E * M) / Nh
            row[f"honest_ok_{int(dl)}ms"] = tt["N"] == 0 or check(coarsen(hobs, dl), tt["N"], floors, hspec)
        rows.append(row)
    return rows


def main():
    import config
    import s2_ablation as s2
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t = time.time()
    with Pool(w) as p:
        rows = [r for rs in p.imap(one_random, [(ty, i) for ty in range(len(s5.TYPES)) for i in range(n)],
                                   chunksize=200) for r in rs]
        srows = [r for rs in p.imap(s2_cell, [(ch, E, wh, f, 30) for E in s2.EMAX for ch in config.STUDENT_CHIPS
                                            for wh in s2.TEACHERS for f in s2.DT]) for r in rs]
    s2._save(rows, "p4_random.csv")
    s2._save(srows, "p4_s2.csv")
    summ = []
    for E, ch, wh, f in [(E, ch, wh, f) for E in s2.EMAX for ch in config.STUDENT_CHIPS for wh in s2.TEACHERS
                         for f in s2.DT]:
            rr = [r for r in srows if r["chip"] == ch and r["D_over_T"] == f and r["E_max"] == E and r["teacher"] == wh]
            s = dict(chip=ch, E_max=E, teacher=wh, D_over_T=f, phi_ms=rr[0]["phi_ms"], k_full=round(float(np.mean([r["k_full"] for r in rr])), 3))
            for dl in DELTAS:
                s[f"k_{int(dl)}ms"] = round(float(np.mean([r[f"k_{int(dl)}ms"] for r in rr])), 3)
            s["honest_rejected"] = sum(not r[f"honest_ok_{int(dl)}ms"] for r in rr for dl in DELTAS)
            s["k_full_matches_S2"] = all(r["k_full_matches_S2"] for r in rr)
            summ.append(s)
    s2._save(summ, "p4_s2_summary.csv")
    print(f"A: rows {len(rows)}, soundness failures {sum(not r['sound'] for r in rows)}")
    print(f"B: extra above 2 Delta/phi + E_max: {sum(not r['within'] for r in rows)}")
    print(f"C: rounds {len(srows)}, honest rejected {sum(s['honest_rejected'] for s in summ)}, "
          f"full record matches S2 in all cells: {all(s['k_full_matches_S2'] for s in summ)}; time {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
