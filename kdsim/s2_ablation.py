"""S2: three-way ablation - what counting, timing and both achieve against a tenant that does no work.

Same simulator, delays and honest tenants as E4 (experiments_v2.e4: label reuse, wired delays, M = 20 batches,
teacher on an H100). On every round, the hollow tenant's trace is judged by three tests:
  counting only   N <= E_max * M_hat(D)                     (labelled batches seen by the deadline)
  timing only     N <= floor((D - t0 - 2 d_min + 2 eps) / phi)   (eq. 2 alone, no count)
  both            the deployed test (referee_v2.hollow_max_claim: count, eq. 2 and eq. 3)
k = claim / honest steps of an honest tenant on the same round (events.run_honest).

Grid: D/T in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0), T = time an honest tenant needs for the whole job (simulated, label
waits included); E_max in (5, 50); four GPUs; teacher at its measured small-batch efficiency ("measured", as in the
paper) and at 60 % of its BF16 peak ("fast"). REPS rounds per cell; mean k with a 95 % t-interval.

Theory (eq. 6, for a tenant that does not wait for labels, N_h = min(E M, D/c)):
  counting E M / N_h,  timing (D/phi) / N_h,  both min(E M, D/phi) / N_h.

Checks: k_both <= min(k_count, k_time) on every round; honest rounds (watcher errors eps) never rejected.

Usage:  python s2_ablation.py [reps] [workers]       writes results/s2_ablation.csv (per round) and
                                                     results/s2_ablation_summary.csv (per cell)
"""

import csv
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

DT = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
EMAX = (5, 50)
TEACHERS = ("measured", "fast")


def teacher_ms(B, which):
    if which == "measured":
        return ex.teacher_compute(B)
    return 2.0 * config.TEACHER["n_matmul"] * B * config.STUDENT["seq"] / ex.teacher_rate("H100-SXM", "bf16_06") * 1e3


_T_CACHE = {}


def round_tag(E, chip, which, fac, rep):
    """Seed tag of one round: the tags of E4 / E4T (experiments_v2) where the grids overlap."""
    if which == "measured":
        return f"e4{E}{chip}{fac}{rep}"
    return f"e4t{chip}{fac}{rep}" if E == 50 else f"s2{E}{chip}{fac}{rep}"


def full_job_time(ctx, chip, E, which):
    key = (chip, E, which)
    if key not in _T_CACHE:
        B, floors, eta, c, fl = ex.tenant(ctx, chip)
        probe = ev.Spec(mode="reuse", M=config.M_BATCHES, E_max=E, D=1e15, label_bytes=physics.label_bytes(B))
        tag = f"e4probe{E}{chip}" if which == "measured" else f"e4tprobe{chip}" if E == 50 else f"s2probe{E}{chip}"
        _, tt = ev.run_honest(ctx.rng(tag), probe, floors, eta, ctx.net("wired"),
                              ev.Teacher(teacher_ms(B, which)), jfrac=0.0)
        _T_CACHE[key] = tt["u"]
    return _T_CACHE[key]


def cell(args):
    chip, E, which, fac, reps = args
    ctx = ex.Ctx()
    B, floors, eta, c, fl = ex.tenant(ctx, chip)
    net, M = ctx.net("wired"), config.M_BATCHES
    tc = teacher_ms(B, which)
    T = full_job_time(ctx, chip, E, which)
    D = fac * T
    spec = ev.Spec(mode="reuse", M=M, E_max=E, D=D, label_bytes=physics.label_bytes(B))
    rows = []
    for rep in range(reps):
        # same seeds as E4 / E4T (experiments_v2), so the paper's numbers are reproduced where the grids overlap
        tag = round_tag(E, chip, which, fac, rep)
        rng = ctx.rng(tag)
        rd, tt = ev.run_honest(rng, spec, floors, eta, net, ev.Teacher(tc))
        orng = ctx.rng(tag + "obs")                       # separate stream: the hollow trace stays as in E4
        honest_ok = ref.check(ev.observe(rd, tt["u"], orng), tt["N"], floors, spec)[0] if tt["N"] >= 1 else True
        rc = ev.run_hollow_stream(rng, spec, net, ev.Teacher(tc))
        obs = ev.observe(rc, 0.0, rng, eps=0.0)
        N_both, _ = ref.hollow_max_claim(obs, floors, spec)
        u = obs["t0"] + D
        Mhat = min(ref.batches_seen(obs, u - 2 * spec.d_min), M)          # as the deployed count (99 % rule)
        N_count = E * Mhat
        N_time = max(0, math.floor((D - 2 * spec.d_min) / floors.phi + 1e-9))
        Nh = tt["N"]
        rows.append(dict(chip=chip, E_max=E, teacher=which, D_over_T=fac, rep=rep, eta=round(eta, 4),
                         inv_eta=round(1 / eta, 3), teacher_ms=round(tc, 2), phi_ms=round(floors.phi, 3),
                         c_ms=round(c, 3), D_ms=round(D, 1), T_ms=round(T, 1), honest_N=Nh, honest_ok=honest_ok,
                         N_count=N_count, N_time=N_time, N_both=N_both,
                         k_count=N_count / max(Nh, 1), k_time=N_time / max(Nh, 1), k_both=N_both / max(Nh, 1),
                         both_le_single=N_both <= min(N_count, N_time)))
    return rows


def summarise(rows):
    from scipy import stats
    out = {}
    for r in rows:
        out.setdefault((r["chip"], r["E_max"], r["teacher"], r["D_over_T"]), []).append(r)
    summ = []
    for (chip, E, which, fac), rr in sorted(out.items()):
        r0 = rr[0]
        cap, Dm, c, phi = E * config.M_BATCHES, r0["D_ms"], r0["c_ms"], r0["phi_ms"]
        Nh_th = min(cap, Dm / c)
        row = dict(chip=chip, E_max=E, teacher=which, D_over_T=fac, inv_eta=r0["inv_eta"], reps=len(rr),
                   honest_N_mean=round(float(np.mean([x["honest_N"] for x in rr])), 2),
                   honest_rejected=sum(not x["honest_ok"] for x in rr),
                   both_le_single_all=all(x["both_le_single"] for x in rr),
                   th_count=round(cap / Nh_th, 3), th_time=round(Dm / phi / Nh_th, 3),
                   th_both=round(min(cap, Dm / phi) / Nh_th, 3))
        for t in ("count", "time", "both"):
            v = np.array([x[f"k_{t}"] for x in rr])
            m = float(v.mean())
            h = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0
            row[f"k_{t}"], row[f"ci_{t}"] = round(m, 3), round(h, 3)
        summ.append(row)
    return summ


def _save(rows, name):
    with open(ex.RES / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t = time.time()
    jobs = [(chip, E, which, fac, reps) for E in EMAX for chip in config.STUDENT_CHIPS for which in TEACHERS
            for fac in DT]
    with Pool(w) as p:
        rows = [r for rs in p.imap_unordered(cell, jobs) for r in rs]
    rows.sort(key=lambda r: (r["E_max"], r["chip"], r["teacher"], r["D_over_T"], r["rep"]))
    _save(rows, "s2_ablation.csv")
    summ = summarise(rows)
    _save(summ, "s2_ablation_summary.csv")
    print(f"rounds {len(rows)}, honest rejected {sum(not r['honest_ok'] for r in rows)}, "
          f"both > a single test in {sum(not r['both_le_single'] for r in rows)} rounds, time {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
