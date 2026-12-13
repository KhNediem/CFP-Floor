"""S10: network and timestamp sensitivity (label reuse, E_max = 50, measured teacher, D = T/10, four GPUs).

A. Grid: path (none = d_min exactly, wired PTP trace, commercial 5G trace) x d_min (0, 0.05, 0.5 ms; delays are
   never below it) x teacher load (0, 0.5, 0.9) x timestamp error bound eps (0.01, 0.03, 0.1 ms = 1x, 3x, 10x the
   paper's). Honest rounds with errors uniform in [-eps, eps] (must never be rejected); a tenant doing no work with
   every error in its favour (START and label times stamped eps early, COMMIT eps late): its over-claim k. The same
   rounds are replayed for every eps, so the extra steps from a larger eps are compared with the analytic bound:
   both the stamps and the test's tolerance grow, by 2 (eps - 0.01) each, i.e. 4 (eps - 0.01) / phi + 1 steps.
B. Skew beyond eps: the stamps are off by delta > eps (the test still assumes eps = 0.01 ms).
   In the tenant's favour (START and labels early, COMMIT late), a tenant doing no work gains extra steps; analytic
   bound 2 (delta + eps) / phi + 1 (the window grows by 2 delta, the test's tolerance adds 2 eps). Against an honest
   tenant (START and labels late, COMMIT early), at measured efficiency and at peak: rejection rate; it should start
   once the skew eats the margin of Table I.

Usage:  python s10_network.py [reps] [workers]   writes results/s10_grid.csv and results/s10_skew.csv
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

E, FAC, M = 50, 0.1, config.M_BATCHES
PATHS = ("none", "wired", "cots5g")
DMINS = (0.0, 0.05, 0.5)
LOADS = (0.0, 0.5, 0.9)
EPSS = (0.01, 0.03, 0.1)
SKEWS = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0)       # ms


def net_of(ctx, path, d_min):
    if path == "none":
        return ev.Net(None, d_min)
    base = ctx.net(path)
    return ev.Net(base.path, d_min)


def shifted(obs, d0, du, dl):
    """Watcher record with START shifted by d0, COMMIT by du and every label time by dl."""
    o = dict(obs, t0=obs["t0"] + d0, u=obs["u"] + du, r=np.asarray(obs["r"]) + dl,
             rbar=np.asarray(obs["rbar"]) + dl, a=np.asarray(obs["a"]) + dl)
    o.pop("_C", None)
    return o


def largest(obs, floors, spec, hi):
    hi = min(hi, int((obs["u"] - obs["t0"] + 2 * spec.eps) / floors.phi) + 1)   # window bound: no larger N passes
    for N in range(hi, 0, -1):
        if ref.check(obs, N, floors, spec)[0]:
            return N
    return 0


def grid_cell(args):
    """One (GPU, path, d_min, load) cell; the same rounds are replayed for every eps (paired comparison)."""
    chip, path, d_min, load, reps = args
    ctx = ex.Ctx()
    B, floors, eta, c, fl = ex.tenant(ctx, chip)
    tc = s2.teacher_ms(B, "measured")
    net = net_of(ctx, path, d_min)
    probe = ev.Spec(mode="reuse", M=M, E_max=E, D=1e15, label_bytes=physics.label_bytes(B), d_min=d_min)
    _, tt = ev.run_honest(ctx.rng(f"s10p{chip}{path}{d_min}{load}"), probe, floors, eta, net, ev.Teacher(tc, load=load),
                          jfrac=0.0)
    D = FAC * tt["u"]
    out = []
    base = None
    for eps in EPSS:
        spec = ev.Spec(mode="reuse", M=M, E_max=E, D=D, label_bytes=physics.label_bytes(B), eps=eps, d_min=d_min)
        rej, ks, ns = 0, [], []
        for rep in range(reps):
            rng = ctx.rng(f"s10{chip}{path}{d_min}{load}{rep}")      # same rounds for every eps
            rd, tt = ev.run_honest(rng, spec, floors, eta, net, ev.Teacher(tc, load=load))
            rej += tt["N"] >= 1 and not ref.check(ev.observe(rd, tt["u"], rng), tt["N"], floors, spec)[0]
            rc = ev.run_hollow_stream(rng, spec, net, ev.Teacher(tc, load=load))
            obs = shifted(ev.observe(rc, D, rng, eps=0.0), -eps, eps, -eps)   # every error in the tenant's favour
            n = largest(obs, floors, spec, E * M)
            ns.append(n)
            ks.append(n / max(tt["N"], 1))
        if base is None:
            base = ns
        extra = max(a - b for a, b in zip(ns, base))
        out.append(dict(gpu=chip, path=path, d_min=d_min, load=load, eps=eps, rounds=reps, honest_rejected=rej,
                        k=round(float(np.mean(ks)), 3), extra_steps_vs_eps001=extra,
                        bound_2deps_over_phi=round(4 * (eps - EPSS[0]) / floors.phi + 1, 4)))
    return out


def skew_cell(args):
    chip, delta, reps = args
    ctx = ex.Ctx()
    B, floors, eta_m, c, fl = ex.tenant(ctx, chip)
    tc = s2.teacher_ms(B, "measured")
    net = ctx.net("wired")
    out = []
    for eta_t, eta in (("measured", eta_m), ("peak", 1.0)):
        probe = ev.Spec(mode="reuse", M=M, E_max=E, D=1e15, label_bytes=physics.label_bytes(B))
        _, tt = ev.run_honest(ctx.rng(f"s10sp{chip}{eta_t}"), probe, floors, eta, net, ev.Teacher(tc), jfrac=0.0)
        D = FAC * tt["u"] if eta_t == "measured" else 0.7 * tt["u"]
        spec = ev.Spec(mode="reuse", M=M, E_max=E, D=D, label_bytes=physics.label_bytes(B))
        rej, extra, bound = 0, [], 2 * (delta + spec.eps) / floors.phi + 1
        for rep in range(reps):
            rng = ctx.rng(f"s10s{chip}{eta_t}{delta}{rep}")
            rd, tt = ev.run_honest(rng, spec, floors, eta, net, ev.Teacher(tc))
            ho = shifted(ev.observe(rd, tt["u"], rng, eps=0.0), delta, -delta, delta)   # against the honest tenant
            rej += tt["N"] >= 1 and not ref.check(ho, tt["N"], floors, spec)[0]
            if eta_t == "measured":
                rc = ev.run_hollow_stream(rng, spec, net, ev.Teacher(tc))
                obs = ev.observe(rc, D, rng, eps=0.0)
                n0 = largest(obs, floors, spec, E * M)
                n1 = largest(shifted(obs, -delta, delta, -delta), floors, spec, E * M)
                extra.append(n1 - n0)
        out.append(dict(gpu=chip, efficiency=eta_t, skew_ms=delta, phi_ms=round(floors.phi, 2), rounds=reps,
                        honest_rejected=rej, hollow_extra_steps_max=(max(extra) if extra else ""),
                        analytic_bound_steps=(round(bound, 3) if extra else ""),
                        within_bound=(all(x <= bound + 1e-9 for x in extra) if extra else "")))
    return out


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t = time.time()
    with Pool(w) as p:
        g = [r for rs in p.map(grid_cell, [(ch, pa, dm, ld, reps) for ch in config.STUDENT_CHIPS for pa in PATHS
                                          for dm in DMINS for ld in LOADS], chunksize=2) for r in rs]
        s = [r for rs in p.map(skew_cell, [(ch, dl, reps) for ch in config.STUDENT_CHIPS for dl in SKEWS]) for r in rs]
    s2._save(g, "s10_grid.csv")
    s2._save(s, "s10_skew.csv")
    print(f"grid cells {len(g)}, honest rejected {sum(r['honest_rejected'] for r in g)}, time {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
