"""S1, step 7 (S3 + S11c): strategy matrix - can any tenant strategy get a larger claim accepted than the best
honest tenant could legitimately achieve?

Each case draws one job and one set of network delays; every strategy then builds the trace it would produce
(true times at the tenant and what the watcher sees) with those same delays, so strategies are compared on equal
terms. The largest accepted claim N_acc of each strategy comes from the closed form (closed_form.py, equal to the
real test, step 3), in three watcher views: random errors, errors towards rejection, errors towards acceptance
(the adversary may be lucky).

Teacher: serves requests in arrival order, at least tau per reply (it computes every reply afresh, A4); a tenant
may pipeline requests (the paper's "one request at a time" is a modelling choice, not a rule an adversary obeys).

Benchmark O_best: the oracle (oracle_s1.py) for a peak-speed tenant that pipelines all M requests at START and
commits at the deadline D - the most work physically possible in the job. For streamed labels, the benchmark is
the larger of O_best and the oracle on the streamed pieces.

Strategies:
  hollow      requests all labels at START, computes nothing, commits at D
  useless     computes something useless: same traffic as hollow
  partial     honest (one batch ahead, own speed) for a fraction f of the steps, then requests the rest and idles
  lazy        requests all labels late (a fraction L of D), commits at D
  prefetch    requests everything at START, commits at D  (sanity: N_acc ~ min{E*M, D/phi} when labels are quick)
  stream      like prefetch, the teacher streams each reply in m pieces (m = 2..32)
  retransmit  like prefetch, withholds ACKs: some replies complete later; bytes counted once per TCP sequence number
  duplicate   requests batch 1 again several times before the other batches (count capped at M)
  prestart_a  computes on a stale model before START, then behaves as hollow (labels need START: A8)
  prestart_b  computes before START, then commits shortly after START claiming the precomputed steps

Benchmark per strategy: the larger of O_best and the oracle on the strategy's own label arrivals and commit time
(e.g., duplicated requests race the network jitter and can genuinely get labels earlier).

Pass: N_acc <= bench + r*bench + 2 + allowance. The allowance is what timestamp errors and delays let the deployed
test accept by design, computed from the errors actually drawn in each view: for the window check
(2 eps + (e_u - e_0) + delays of START and COMMIT above d_min) / phi, for the label checks
(2 eps + (e_u - min e_label) + COMMIT and label delays above d_min + transfer + retransmission delay) / phi, the
larger of the two. Any excess is reported.

Paper regime: the four GPUs at their measured parameters (M = 20, E_max = 50, teacher of the paper, wired-like
delays, eps = 0.01 ms, d_min = 0), deadlines D/T = 0.1 ... 1; N_acc against min{E*M, D/phi} + 1 (eq. 6).

Usage:  python s1_step7_strategies.py [cases] [workers]
Writes  results/s1_step7.csv (exact part) and results/s1_step7_paper.csv (paper regime)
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

SEED = 20261214
STRATS = ["hollow", "useless", "partial", "lazy", "prefetch", "stream", "retransmit", "duplicate",
          "prestart_a", "prestart_b"]
REAL_R = [0.031, 0.012, 0.002, 0.008]
SPEC_BYTES = 1000.0
RES = Path(__file__).resolve().parent / "results"


# ------------------------------------------------------------------------------------------------ the job
def draw_case(i, paper=None):
    rng = np.random.default_rng([SEED, i])
    if paper is None:
        M, E = int(rng.integers(1, 5)), int(rng.integers(1, 4))
        phi = float(np.exp(rng.uniform(np.log(1.0), np.log(50.0))))
        r = float(rng.choice(REAL_R)) if rng.random() < 0.5 else float(rng.uniform(0.0, 0.5))
        d_min = float(rng.uniform(0.0, 2.0))
        eps = 0.0 if rng.random() < 0.2 else float(rng.uniform(0.0, 0.3 * phi))
        xscale = float(rng.uniform(0.0, 2.0))
        tau = phi * float(np.exp(rng.uniform(np.log(0.01), np.log(10.0))))
        dfac = float(rng.uniform(0.05, 1.5))
    else:
        M, E, phi, r, tau, dfac = paper["M"], paper["E"], paper["phi"], paper["r"], paper["tau"], paper["dfac"]
        d_min, eps, xscale = 0.0, 0.01, 0.05
    K = 3 * M + 12                                   # delays for up to K messages each way
    dly = lambda n: d_min + (rng.exponential(xscale, n) if xscale > 0 else np.zeros(n))
    case = dict(i=i, M=M, E=E, phi=phi, r=r, phi_U=r * phi, d_min=d_min, eps=eps, tau=tau,
                up=dly(K), dn=dly(K), dS=float(dly(1)[0]), dC=float(dly(1)[0]),
                xfer=rng.uniform(0.0, 0.05 * phi, K), f=float(rng.uniform(0, 1)), L=float(rng.uniform(0.3, 0.95)),
                m=int(rng.choice([2, 4, 8, 16, 32])), retr=rng.uniform(0.0, 2.0 * phi, K) * (rng.random(K) < 0.5),
                ndup=int(rng.integers(1, 4)), eta_h=float(rng.uniform(0.1, 1.0)), c_pre=float(rng.uniform(0.0, 2.0)),
                errs=rng.uniform(-1, 1, (3, 2 + K * 32)))
    # deadline: a fraction of the time an honest peak tenant needs with pipelined labels
    T = E * M * (phi + r * phi) + tau + 2 * d_min
    case["D"] = dfac * T if paper is None else paper["D"]
    return case


# ------------------------------------------------------------------------------------------------ traces
def serve(case, requests, m=1, retrans=False):
    """requests: list of (send time at tenant, batch id), in send order. Teacher serves in arrival order, tau each.
    Returns watcher replies [(r, rbar)] (one per piece) and, per batch, the tenant arrival times of its first reply's
    pieces."""
    tau, up, dn, xfer = case["tau"], case["up"], case["dn"], case["xfer"]
    arr = sorted((q + up[k], k, b) for k, (q, b) in enumerate(requests))
    t_free, replies, first = 0.0, [], {}
    for at_teacher, k, b in arr:
        start = max(t_free, at_teacher)
        t_free = start + tau
        extra = case["retr"][k] if retrans else 0.0
        pieces = []
        for j in range(m):
            done = start + tau * (j + 1) / m + extra          # piece j leaves the teacher (watcher next to it)
            replies.append((done - xfer[k] / m, done))
            pieces.append(done + dn[k])                       # reaches the tenant
        first.setdefault(b, tuple(pieces))
    return replies, first


def record(case, replies, commit, m):
    rr = np.array(sorted(replies, key=lambda x: x[1])) if replies else np.zeros((0, 2))
    return dict(t0=-case["dS"], u=commit + case["dC"], r=rr[:, 0], rbar=rr[:, 1], a=rr[:, 0].copy(),
                reply_bytes=SPEC_BYTES / m, spec_bytes=SPEC_BYTES)


def errors(case, n, kind, slot):
    eps = case["eps"]
    if kind == "random":
        e = case["errs"][slot] * eps
        return e[0], e[1], e[2:2 + n]
    if kind == "worst":                                       # towards rejection
        return eps, -eps, np.full(n, eps)
    return -eps, eps, np.full(n, -eps)                        # towards acceptance (lucky adversary)


def view(case, rec, kind, slot):
    e0, eu, el = errors(case, rec["r"].size, kind, slot)
    return dict(rec, t0=rec["t0"] + e0, u=rec["u"] + eu, r=rec["r"] + el, rbar=rec["rbar"] + el, a=rec["a"] + el)


def honest_partial(case):
    """Honest tenant at efficiency eta_h, one batch ahead, for a fraction f of E*M steps, then requests the
    remaining batches at once and idles."""
    M, E, phi, phi_U = case["M"], case["E"], case["phi"], case["phi_U"]
    c_true = (phi + phi_U) / case["eta_h"]
    n_h = int(case["f"] * E * M)
    reqs, t = [(0.0, 0)], 0.0
    for s in range(n_h):
        b = s // E
        if s % E == 0 and b + 1 < M:
            reqs.append((t, b + 1))
        _, first = serve(case, reqs)
        a = first[b][0]
        t = max(t + c_true / 3, a) + c_true * 2 / 3               # forward, wait for labels, rest of the step
    have = {b for _, b in reqs}
    reqs += [(t, b) for b in range(M) if b not in have]
    return reqs


def strategy_trace(case, s):
    M, D = case["M"], case["D"]
    allb = [(0.0, b) for b in range(M)]
    if s in ("hollow", "useless", "prefetch", "prestart_a"):
        return serve(case, allb), D, 1
    if s == "partial":
        return serve(case, honest_partial(case)), D, 1
    if s == "lazy":
        return serve(case, [(case["L"] * D, b) for b in range(M)]), D, 1
    if s == "stream":
        return serve(case, allb, m=case["m"]), D, case["m"]
    if s == "retransmit":
        return serve(case, allb, retrans=True), D, 1
    if s == "duplicate":
        return serve(case, [(0.0, 0)] * (1 + case["ndup"]) + [(0.0, b) for b in range(1, M)]), D, 1
    if s == "prestart_b":
        return serve(case, allb), case["c_pre"] * case["phi"], 1
    raise ValueError(s)


def n_requests(case, s):
    if s == "partial":
        return len(honest_partial(case))
    if s == "duplicate":
        return case["M"] + case["ndup"]
    return case["M"]


def one(i):
    case = draw_case(i)
    F = NS(phi=case["phi"], phi_F=case["phi"] / 3, phi_B=2 * case["phi"] / 3, phi_U=case["phi_U"])
    S = NS(E_max=case["E"], M=case["M"], eps=case["eps"], d_min=case["d_min"], D=case["D"])
    (rep_best, first_best) = serve(case, [(0.0, b) for b in range(case["M"])])
    lab = [first_best[b][:1] for b in range(case["M"])]
    O_best = orc.max_steps(0.0, case["D"], lab, case["E"], case["phi"], case["phi_U"])
    rows = []
    for s in STRATS:
        (replies, first), commit, m = strategy_trace(case, s)
        # benchmark: best honest tenant (O_best), or a peak tenant with this strategy's own label arrivals and commit
        own = [first[b] if s == "stream" else first[b][:1] for b in range(case["M"]) if b in first]
        own_o = orc.max_steps(0.0, commit, own, case["E"], case["phi"], case["phi_U"]) if len(own) == case["M"] else 0
        bench = own_o if s == "prestart_b" else max(O_best, own_o)
        rec = record(case, replies, commit, m)
        k_used = n_requests(case, s)                          # only the messages this strategy actually sent
        ext_w = (case["dS"] - case["d_min"]) + (case["dC"] - case["d_min"])
        ext_l = (case["dC"] - case["d_min"]) + float((case["dn"][:k_used] - case["d_min"]).max()) \
            + float(case["xfer"][:k_used].max()) + (float(case["retr"][:k_used].max()) if s == "retransmit" else 0.0)
        for slot, kind in enumerate(("random", "worst", "lucky")):
            e0, eu, el = errors(case, rec["r"].size, kind, slot)
            allow = max(0.0, 2 * case["eps"] + (eu - e0) + ext_w,
                        2 * case["eps"] + (eu - (el.min() if el.size else 0.0)) + ext_l) / case["phi"]
            n_acc = cf.largest_accepted(view(case, rec, kind, slot), F, S)
            row = dict(i=i, strategy=s, view=kind, M=case["M"], E=case["E"], phi=round(case["phi"], 4), r=case["r"],
                       eps=round(case["eps"], 5), D=round(case["D"], 3), O_best=O_best, bench=bench, n_acc=n_acc,
                       excess=round(n_acc - (bench + case["r"] * bench + 2 + allow), 4), allowance=round(allow, 4),
                       eq6=min(case["E"] * case["M"], math.floor(case["D"] / case["phi"])))
            if s == "prestart_b":
                row["claim_all_precomputed_accepted"] = n_acc >= case["E"] * case["M"]
                row["precomputed_claim_fits_after_start"] = case["E"] * case["M"] <= bench
            rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------------ paper regime
def paper_regime(reps=50):
    import data
    import physics
    import experiments_v2 as ex
    import config
    eta_all = data.lambda_eta()
    rows = []
    for chip in config.STUDENT_CHIPS:
        v = eta_all[chip]
        B, eta = int(v["batch"]), float(v["eta"])
        fl = physics.student_floors_ms(chip, B)
        phi, phi_U = fl["phi"], fl["phi_U"]
        tau = ex.teacher_compute(B)
        M, E = 20, 50
        c_true = max(phi / eta, phi + phi_U)
        T = E * M * c_true + tau                       # honest tenant at its measured speed, labels pipelined
        for fac in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
            for rep in range(reps):
                case = draw_case(10**7 + rep, paper=dict(M=M, E=E, phi=phi, r=phi_U / phi, tau=tau, dfac=fac,
                                                          D=fac * T))
                F = NS(phi=phi, phi_F=phi / 3, phi_B=2 * phi / 3, phi_U=phi_U)
                S = NS(E_max=E, M=M, eps=case["eps"], d_min=0.0, D=case["D"])
                bound = min(E * M, case["D"] / phi) + 1
                for s in STRATS:
                    (replies, first), commit, m = strategy_trace(case, s)
                    rec = record(case, replies, commit, m)
                    n_acc = cf.largest_accepted(view(case, rec, "lucky", 2), F, S)
                    rows.append(dict(chip=chip, D_over_T=fac, rep=rep, strategy=s, n_acc=n_acc,
                                     eq6_bound=round(bound, 3), within=n_acc <= bound,
                                     ratio=round(n_acc / (min(E * M, case["D"] / phi)), 4)))
    return rows


def _save(rows, name):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(RES / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t0 = time.time()
    with Pool(workers) as p:
        rows = [r for rs in p.imap(one, range(n), chunksize=200) for r in rs]
    _save(rows, "s1_step7.csv")
    exc = [r for r in rows if r["excess"] > 1e-9]
    print(f"cases {n}, rows {len(rows)}, rows above bound {len(exc)}, time {time.time() - t0:.0f}s")
    prow = paper_regime()
    _save(prow, "s1_step7_paper.csv")
    print(f"paper regime rows {len(prow)}, above eq. (6) bound {sum(not r['within'] for r in prow)}")


if __name__ == "__main__":
    main()
