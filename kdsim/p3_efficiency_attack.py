"""P3: can an observer of the watcher's record infer a tenant's GPU efficiency eta?  And does sound coarsening (P4) help?

Data: honest rounds from the simulator (events.run_honest), four student GPUs, wired and 5G (cots5g) delay traces,
label reuse with E_max = 5 and 50, measured teacher.  Each tenant draws its efficiency log-uniformly within a factor
2 of the GPU's measured eta (capped at 1).  The deadline D is a random fraction of the time T an honest tenant at the
measured eta needs (0.1 to 1.5 T), so some tenants are stopped by the deadline and some finish early.

Attacker (knows the declared GPU, hence phi, and E_max and M from the job spec; sees the watcher's record and the claim N):
  features  (u - t0) / (N phi),  median and spread of label inter-arrival gaps / phi,  N / (E_max M),  path, E_max
  regressor random forest on log eta;  classifier random forest on three eta buckets (tertiles per GPU)
Baselines: the mean log eta of the GPU (regression) and the majority bucket of the GPU (classification).
Coarsening: features are computed from the record coarsened at Delta (p4_coarsening.coarsen: START and label times
rounded down, COMMIT up); the claim N is the paid quantity and is not coarsened.
Seeds: 5 independent sets of rounds; in each, 70 % train / 30 % test (rounds never shared).  Reported: mean and 95 % CI
over seeds of the relative error |eta_hat - eta| / eta and of the bucket accuracy.

Usage:  python p3_efficiency_attack.py [rounds_per_cell] [workers]
Writes  results/p3_attack.csv (per seed and Delta), results/p3_attack_summary.csv
"""

import sys
import time
from multiprocessing import Pool

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

import config
import events as ev
import experiments_v2 as ex
import physics
import p4_coarsening as p4
import s2_ablation as s2

DELTAS = (0.0, 10.0, 100.0, 1000.0, 10000.0)   # ms
PATHS = ("wired", "cots5g")
EMAX = (5, 50)
SEEDS = 5


def features(obs, N, phi, E, M):
    a = np.sort(np.asarray(obs["a"], float))
    gaps = np.diff(np.concatenate([[obs["t0"]], a])) / phi
    w = (obs["u"] - obs["t0"]) / phi
    return [w / max(N, 1), float(np.median(gaps)), float(np.std(gaps)), N / (E * M), w]


def cell(args):
    seed, chip, path, E, n = args
    ctx = ex.Ctx(seed=config.SEED + 1000 * seed)
    B, floors, eta_m, c, fl = ex.tenant(ctx, chip)
    net, M = ctx.net(path), config.M_BATCHES
    T = s2.full_job_time(ctx, chip, E, "measured")
    tc = s2.teacher_ms(B, "measured")
    rows = []
    for i in range(n):
        rng = ctx.rng(f"p3{seed}{chip}{path}{E}{i}")
        eta = float(min(1.0, eta_m * np.exp(rng.uniform(np.log(0.5), np.log(2.0)))))
        D = float(rng.uniform(0.1, 1.5)) * T
        spec = ev.Spec(mode="reuse", M=M, E_max=E, D=D, label_bytes=physics.label_bytes(B))
        rd, tt = ev.run_honest(rng, spec, floors, eta, net, ev.Teacher(tc))
        if tt["N"] == 0:
            continue
        obs = ev.observe(rd, tt["u"], rng)
        r = dict(seed=seed, chip=chip, path=path, E_max=E, eta=eta, eta_m=eta_m, N=tt["N"])
        for dl in DELTAS:
            r[dl] = features(p4.coarsen(obs, dl), tt["N"], floors.phi, E, M)
        rows.append(r)
    return rows


def evaluate(rows, dl, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    ntr = int(0.7 * len(rows))
    tr, te = [rows[i] for i in idx[:ntr]], [rows[i] for i in idx[ntr:]]
    chips = config.STUDENT_CHIPS

    def X(rs):
        return np.array([r[dl] + [chips.index(r["chip"]), PATHS.index(r["path"]), r["E_max"]] for r in rs])

    y_tr = np.log([r["eta"] for r in tr])
    y_te = np.array([r["eta"] for r in te])
    reg = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=seed, n_jobs=1).fit(X(tr), y_tr)
    err_att = np.mean(np.abs(np.exp(reg.predict(X(te))) - y_te) / y_te)
    base = {ch: np.mean([np.log(r["eta"]) for r in tr if r["chip"] == ch]) for ch in chips}
    err_base = np.mean([abs(np.exp(base[r["chip"]]) - r["eta"]) / r["eta"] for r in te])
    # buckets: tertiles of eta / eta_m, the same edges for every GPU (eta is drawn the same way relative to eta_m)
    edges = np.quantile([np.log(r["eta"] / r["eta_m"]) for r in tr], [1 / 3, 2 / 3])
    b = lambda r: int(np.searchsorted(edges, np.log(r["eta"] / r["eta_m"])))
    clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=seed, n_jobs=1)
    clf.fit(X(tr), [b(r) for r in tr])
    acc_att = float(np.mean(clf.predict(X(te)) == np.array([b(r) for r in te])))
    maj = {ch: np.bincount([b(r) for r in tr if r["chip"] == ch], minlength=3).argmax() for ch in chips}
    acc_base = float(np.mean([maj[r["chip"]] == b(r) for r in te]))
    return dict(seed=seed, delta_ms=dl, n_train=len(tr), n_test=len(te), rel_err_attacker=round(float(err_att), 4),
                rel_err_baseline=round(float(err_base), 4), acc_attacker=round(acc_att, 4), acc_baseline=round(acc_base, 4))


def ci(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t = time.time()
    jobs = [(s, ch, p, E, n) for s in range(SEEDS) for ch in config.STUDENT_CHIPS for p in PATHS for E in EMAX]
    with Pool(w) as pool:
        by_seed = {}
        for rs in pool.imap_unordered(cell, jobs):
            for r in rs:
                by_seed.setdefault(r["seed"], []).append(r)
    out = []
    for s in range(SEEDS):
        rows = sorted(by_seed[s], key=lambda r: (r["chip"], r["path"], r["E_max"], r["eta"]))
        for dl in DELTAS:
            out.append(evaluate(rows, dl, s))
    s2._save(out, "p3_attack.csv")
    summ = []
    for dl in DELTAS:
        rr = [o for o in out if o["delta_ms"] == dl]
        row = dict(delta_ms=dl, n_rounds=sum(o["n_train"] + o["n_test"] for o in rr))
        for key in ("rel_err_attacker", "rel_err_baseline", "acc_attacker", "acc_baseline"):
            m, h = ci([o[key] for o in rr])
            row[key], row[key + "_ci95"] = round(m, 4), round(h, 4)
        adv = [1 - o["rel_err_attacker"] / o["rel_err_baseline"] for o in rr]
        row["error_reduction"], row["error_reduction_ci95"] = [round(x, 4) for x in ci(adv)]
        summ.append(row)
        print(row)
    s2._save(summ, "p3_attack_summary.csv")
    print(f"time {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
