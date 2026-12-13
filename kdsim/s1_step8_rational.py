"""S1, step 8 (S6): rational tenant - does doing some real work, or none, ever let a tenant over-claim more than the
paper's bound k <= 1/eta (up to one step)?

A rational tenant is paid per accepted step and pays for every real step it computes. It picks a real-work fraction
f in {0, 0.25, 0.5, 0.75, 1}: it trains honestly (it requests the next batch as soon as the current batch's
labels are in, and runs at its true speed c) until time f*D, then requests
all remaining labels at once, idles, and commits at D claiming the most the deployed test accepts (closed form,
equal to the real test, step 3), in the lucky watcher view (errors towards acceptance). f = 0 is the hollow tenant.

  n_real(f)   real steps it computed by D
  N_acc(f)    largest claim the test accepts
  N_h         steps an honest tenant at the same speed completes by D (it may wait for labels)
  N_hw        same, if it never waited for labels: min{E*M, floor(D/c)}
  eta         phi / c  (the tenant's efficiency against the floor)

The rational tenant maximises N_acc(f) - lambda * n_real(f) for every cost lambda >= 0; we report the best f and
k = max_f N_acc(f) / N_h.

Checks
  A  (paper regime: four GPUs at measured parameters, M = 20, E_max = 50, eps = 0.01 ms, d_min = 0, D/T = 0.1..1)
     k_w = max_f N_acc / N_hw <= 1/eta + 1/N_hw     ("up to one step", the paper's statement)
     and the same with N_h (honest tenant that does wait for labels) - reported, not asserted: the paper's bound is
     stated for a tenant that does not wait.
  B  (random jobs of step 7, every delay and timestamp error)
     N_acc(f) <= (1+r) * (c/phi) * min{E*M, D/c} + 2 + allowance     (from step 7: N_acc <= bench + r*bench + 2 + allowance,
     with bench <= min{E*M, D/phi} + ... <= (c/phi) * min{E*M, D/c}); excess reported.
  C  real work never helps: N_acc(f) <= N_acc(0) + 1 for every f.
  Mutations (A must fail): counting only; no label check; tolerance 4 eps.

Usage:  python s1_step8_rational.py [cases] [workers]
Writes  results/s1_step8_rational.csv (B, C) and results/s1_step8_paper.csv (A)
"""

import math
import sys
import time
from multiprocessing import Pool
from types import SimpleNamespace as NS

import closed_form as cf
import s1_step7_strategies as s7

FRACS = (0.0, 0.25, 0.5, 0.75, 1.0)


def honest_until(case, t_stop, c):
    """Honest tenant (next batch requested once the current labels are in), step time c, until t_stop (or E*M steps). Returns (requests, steps done,
    end time). The remaining labels are requested at t_stop."""
    M, E = case["M"], case["E"]
    reqs, t, n, first = [(0.0, 0)], 0.0, 0, None
    while n < E * M:
        b = n // E
        if n == 0 or first is None:
            _, first = s7.serve(case, reqs)                      # replies change only when a request is added
        if n % E == 0 and b + 1 < M:
            # next batch requested once this batch's labels are in: otherwise both requests leave at t = 0 and the
            # network may deliver the second one first, making an honest tenant wait a whole extra teacher reply
            reqs.append((max(t, first[b][0]), b + 1))
            _, first = s7.serve(case, reqs)
        end = max(t + c / 3, first[b][0]) + 2 * c / 3            # forward, wait for labels, rest of the step
        if end > t_stop:
            break
        t, n = end, n + 1
    have = {b for _, b in reqs}
    return reqs + [(min(t_stop, case["D"]), b) for b in range(M) if b not in have], n


def evaluate(case, c, largest=cf.largest_accepted, kind="lucky"):
    F = NS(phi=case["phi"], phi_F=case["phi"] / 3, phi_B=2 * case["phi"] / 3, phi_U=case["phi_U"])
    S = NS(E_max=case["E"], M=case["M"], eps=case["eps"], d_min=case["d_min"], D=case["D"])
    out = []
    for f in FRACS:
        reqs, n_real = honest_until(case, f * case["D"], c)
        replies, _ = s7.serve(case, reqs)
        rec = s7.record(case, replies, case["D"], 1)
        n_acc = largest(s7.view(case, rec, kind, 2), F, S)
        out.append((f, n_real, n_acc, len(reqs)))
    _, N_h = honest_until(case, case["D"], c)[0:2]
    N_hw = min(case["E"] * case["M"], math.floor(case["D"] / c + 1e-9))
    return out, N_h, N_hw


def best_f(out):
    """Choices a rational tenant makes over all costs lambda >= 0 (upper envelope of N_acc - lambda * n_real)."""
    top = max(o[2] for o in out)
    return min(o[1] for o in out if o[2] == top), top          # least real work among the claim-maximising choices


# ------------------------------------------------------------------------------------------------ B and C
def one(i):
    case = s7.draw_case(i)
    c = (case["phi"] + case["phi_U"]) / case["eta_h"]
    out, N_h, N_hw = evaluate(case, c)
    n0 = out[0][2]
    rows = []
    for f, n_real, n_acc, k_used in out:
        ext = max((case["dS"] - case["d_min"]) + (case["dC"] - case["d_min"]),
                  (case["dC"] - case["d_min"]) + float((case["dn"][:k_used] - case["d_min"]).max())
                  + float(case["xfer"][:k_used].max()))
        allow = (4 * case["eps"] + ext) / case["phi"]           # lucky view: e_u - e_0 = 2 eps
        bound = (1 + case["r"]) * (c / case["phi"]) * min(case["E"] * case["M"], case["D"] / c) + 2 + allow
        rows.append(dict(i=i, f=f, M=case["M"], E=case["E"], phi=round(case["phi"], 4), r=case["r"],
                         eta=round(case["phi"] / c, 4), eps=round(case["eps"], 5), D=round(case["D"], 3),
                         n_real=n_real, n_acc=n_acc, N_h=N_h, N_hw=N_hw, bound=round(bound, 4),
                         excess=round(n_acc - bound, 4), work_helps=n_acc > n0 + 1))
    return rows


# ------------------------------------------------------------------------------------------------ A
def paper_cases(reps):
    import config
    import data
    import experiments_v2 as ex
    import physics
    eta_all = data.lambda_eta()
    for chip in config.STUDENT_CHIPS:
        v = eta_all[chip]
        B, eta = int(v["batch"]), float(v["eta"])
        fl = physics.student_floors_ms(chip, B)
        phi, phi_U = fl["phi"], fl["phi_U"]
        tau = ex.teacher_compute(B)
        M, E = 20, 50
        c = max(phi / eta, phi + phi_U)
        T = E * M * c + tau
        for fac in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
            for rep in range(reps):
                case = s7.draw_case(10**7 + rep, paper=dict(M=M, E=E, phi=phi, r=phi_U / phi, tau=tau, dfac=fac,
                                                             D=fac * T))
                yield chip, fac, rep, case, c


def paper_one(args, largest=cf.largest_accepted):
    chip, fac, rep, case, c = args
    out, N_h, N_hw = evaluate(case, c, largest)
    n_real, top = best_f(out)
    eta = case["phi"] / c
    return dict(chip=chip, D_over_T=fac, rep=rep, eta=round(eta, 4), inv_eta=round(1 / eta, 3),
                N_acc=top, n_real_chosen=n_real, N_h=N_h, N_hw=N_hw,
                k_w=round(top / N_hw, 4), k_h=round(top / max(N_h, 1), 4),
                ok_w=top <= N_hw / eta + 1 + 1e-9, ok_h=top <= N_h / eta + 1 + 1e-9,
                N_acc_by_f=";".join(str(o[2]) for o in out))


def count_only(o, F, S, exact=False):
    return int(cf.bounds(o, F, S, exact)["count"])


def no_label(o, F, S, exact=False):
    b = cf.bounds(o, F, S, exact)
    return int(max(min(b["count"], b["window"]), -1))


def loose_eps(o, F, S, exact=False):
    return cf.largest_accepted(o, F, NS(**{**vars(S), "eps": 2 * S.eps}), exact)


def _mut(args):
    name, a = args
    fn = dict(count_only=count_only, no_label=no_label, loose_eps=loose_eps)[name]
    return name, not paper_one(a, fn)["ok_w"]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t = time.time()
    with Pool(w) as p:
        rows = [r for rs in p.imap(one, range(n), chunksize=200) for r in rs]
        prow = p.map(paper_one, list(paper_cases(20)), chunksize=4)
        muts = p.map(_mut, [(m, a) for m in ("count_only", "no_label", "loose_eps") for a in paper_cases(5)])
    s7._save(rows, "s1_step8_rational.csv")
    s7._save(prow, "s1_step8_paper.csv")
    print(f"B: cases {n}, rows {len(rows)}, above bound {sum(r['excess'] > 1e-9 for r in rows)}, "
          f"max excess {max(r['excess'] for r in rows):.4f}")
    print(f"C: real work helps by more than one step in {sum(r['work_helps'] for r in rows)} rows")
    print(f"A: rows {len(prow)}, k_w > 1/eta + 1/N_hw: {sum(not r['ok_w'] for r in prow)}, "
          f"k_h > 1/eta + 1/N_h: {sum(not r['ok_h'] for r in prow)}")
    for m in ("count_only", "no_label", "loose_eps"):
        print(f"mutation {m:10s} breaks A in {sum(b for k, b in muts if k == m)} / {len(muts) // 3}")
    print(f"time {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
