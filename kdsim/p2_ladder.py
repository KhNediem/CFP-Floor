"""P2: observation ladder - how much must the watcher record for the test to work?

  L1  START, COMMIT and the label bytes received by COMMIT: the test keeps the count (N <= E_max * M_hat) and the
      window (eq. 2) but cannot apply the per-batch label check (eq. 3).
  L2  L1 plus the arrival time of each label reply, rounded DOWN to a resolution delta (1 ms, 10 ms, 100 ms, 1 s).
      Rounding earlier only loosens eq. 3 and the count, so the test stays sound. L2 still holds the exact L1 byte
      count by COMMIT, so a claim must pass both the L1 test and the test on the rounded times (both sound).
  L3  the full record (the deployed test).

Same rounds, seeds and grid as S2 (s2_ablation.py: label reuse, E_max = 5 and 50, wired delays, four GPUs, teacher at
its measured efficiency and at 60 % of its BF16 peak, D/T = 0.1 ... 1.0, 30 rounds per cell). For each level: the largest claim of a tenant doing
no work (k = claim / honest steps) and whether any honest round is rejected (honest records carry timestamp errors
eps, as in the paper).

Usage:  python p2_ladder.py [reps] [workers]    writes results/p2_ladder.csv and results/p2_ladder_summary.csv
"""

import math
import sys
import time
from multiprocessing import Pool

import numpy as np

import config
import events as ev
import experiments_v2 as ex
import physics
import referee_v2 as ref
import s2_ablation as s2

DELTAS = (1.0, 10.0, 100.0, 1000.0)          # ms


def coarsen(obs, delta):
    """L2: label reply times rounded down to multiples of delta (START and COMMIT kept)."""
    f = lambda x: np.floor(np.asarray(x) / delta) * delta
    return dict(obs, r=f(obs["r"]), rbar=f(obs["rbar"]), a=f(obs["a"]))


def check_L1(obs, N, floors, spec):
    ok, det = ref.check(obs, N, floors, spec)
    return bool(det["count_ok"] and det["window_slack"] >= 0)


def hollow_L1(obs, floors, spec):
    u = obs["t0"] + spec.D
    Mhat = min(ref.batches_seen(obs, u + 2 * spec.eps - 2 * spec.d_min), spec.M)
    return min(spec.E_max * Mhat, max(0, math.floor((spec.D - 2 * spec.d_min + 2 * spec.eps) / floors.phi + 1e-9)))


def cell(args):
    chip, E, which, fac, reps = args
    ctx = ex.Ctx()
    B, floors, eta, c, fl = ex.tenant(ctx, chip)
    net, M = ctx.net("wired"), config.M_BATCHES
    tc = s2.teacher_ms(B, which)
    D = fac * s2.full_job_time(ctx, chip, E, which)
    spec = ev.Spec(mode="reuse", M=M, E_max=E, D=D, label_bytes=physics.label_bytes(B))
    hspec = ev.Spec(mode="reuse", M=M, E_max=E, D=D, label_bytes=physics.label_bytes(B), eps=0.0)
    rows = []
    for rep in range(reps):
        tag = s2.round_tag(E, chip, which, fac, rep)     # the seeds of S2
        rng = ctx.rng(tag)
        rd, tt = ev.run_honest(rng, spec, floors, eta, net, ev.Teacher(tc))
        hobs = ev.observe(rd, tt["u"], ctx.rng(tag + "obs"))
        rc = ev.run_hollow_stream(rng, spec, net, ev.Teacher(tc))
        obs = ev.observe(rc, 0.0, rng, eps=0.0)
        Nh = max(tt["N"], 1)
        row = dict(chip=chip, E_max=E, teacher=which, D_over_T=fac, rep=rep, inv_eta=round(1 / eta, 3), honest_N=tt["N"])
        n_L1 = hollow_L1(obs, floors, hspec)
        row["k_L1"] = n_L1 / Nh
        row["honest_rej_L1"] = tt["N"] >= 1 and not check_L1(hobs, tt["N"], floors, spec)
        for d in DELTAS:
            row[f"k_L2_{int(d)}ms"] = min(n_L1, ref.hollow_max_claim(coarsen(obs, d), floors, hspec)[0]) / Nh
            row[f"honest_rej_L2_{int(d)}ms"] = tt["N"] >= 1 and not (check_L1(hobs, tt["N"], floors, spec) and
                                                                  ref.check(coarsen(hobs, d), tt["N"], floors, spec)[0])
        row["k_L3"] = ref.hollow_max_claim(obs, floors, hspec)[0] / Nh
        row["honest_rej_L3"] = tt["N"] >= 1 and not ref.check(hobs, tt["N"], floors, spec)[0]
        rows.append(row)
    return rows


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t = time.time()
    with Pool(w) as p:
        rows = [r for rs in p.imap_unordered(cell, [(ch, E, wh, f, reps) for E in s2.EMAX for ch in config.STUDENT_CHIPS
                                                 for wh in s2.TEACHERS for f in s2.DT])
                for r in rs]
    rows.sort(key=lambda r: (r["E_max"], r["chip"], r["teacher"], r["D_over_T"], r["rep"]))
    s2._save(rows, "p2_ladder.csv")
    keys = ["k_L1"] + [f"k_L2_{int(d)}ms" for d in DELTAS] + ["k_L3"]
    summ = []
    for E, ch, wh, f in [(E, ch, wh, f) for E in s2.EMAX for ch in config.STUDENT_CHIPS for wh in s2.TEACHERS
                         for f in s2.DT]:
            rr = [r for r in rows if r["chip"] == ch and r["D_over_T"] == f and r["E_max"] == E and r["teacher"] == wh]
            s = dict(chip=ch, E_max=E, teacher=wh, D_over_T=f, inv_eta=rr[0]["inv_eta"])
            s.update({k: round(float(np.mean([r[k] for r in rr])), 3) for k in keys})
            s["honest_rejected"] = sum(v for r in rr for k, v in r.items() if k.startswith("honest_rej"))
            s["monotone"] = all(r["k_L1"] + 1e-9 >= r["k_L2_1000ms"] >= r["k_L2_100ms"] - 1e-9 and
                                r["k_L2_100ms"] + 1e-9 >= r["k_L2_10ms"] and r["k_L2_10ms"] + 1e-9 >= r["k_L2_1ms"] and
                                r["k_L2_1ms"] + 1e-9 >= r["k_L3"] for r in rr)
            summ.append(s)
    s2._save(summ, "p2_ladder_summary.csv")
    print(f"rounds {len(rows)}, honest rejections at any level {sum(s['honest_rejected'] for s in summ)}, "
          f"cells where coarser is not looser {sum(not s['monotone'] for s in summ)}, time {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
