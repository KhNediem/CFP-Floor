"""S12: transport robustness - how errors in the watcher's byte count move M_hat and the accepted claim.

The watcher counts label bytes once per TCP sequence number (Section II). A counting error is a factor f on the
label bytes it sees (f > 1 over-counts, f < 1 under-counts):
  TCP retransmissions and network duplicates, deduplicated by sequence number    f = 1 (exact)
  the same without deduplication, retransmitting a fraction x                     f = 1 + x
  TLS 1.3 framing: 5-byte header + 16-byte tag per record of up to 16 KiB        f = 1 + 21/16384
    (the handshake, a few KB per connection, is negligible against MB-sized label batches)
  capture loss at the switch (mirror port drops a fraction x of label bytes)      f = 1 - x
  QUIC: packet numbers are encrypted, so the watcher cannot tell a retransmitted
    packet from a new one; a tenant can provoke retransmissions (drop or delay
    ACKs), so f = 1 + x with x chosen by the tenant                                f = 1.25, 1.5, 2, 3
Over-counting can only loosen the count and the label check (eq. 3: the k-th batch looks complete earlier), so it
never rejects an honest tenant but may let a tenant doing no work claim more; under-counting can reject honest
tenants. Each factor is applied to every label reply as the watcher sees it (an upper bound for the tenant: extra
bytes arrive together with the original ones).

Setting: the S2 rounds (label reuse, E_max = 5 and 50, measured teacher, wired delays, four GPUs, D/T = 0.1 ... 1.0,
30 rounds per cell, same seeds). Reported: honest rejection rate, M_hat error and k of a tenant doing no work.

Usage:  python s12_transport.py [reps] [workers]   writes results/s12_transport.csv and results/s12_transport_summary.csv
"""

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

TLS = 1 + 21 / 16384
CASES = [("TCP, deduplicated (retransmissions, duplicates)", 1.0),
         ("TCP, not deduplicated, 5% retransmitted", 1.05),
         ("TLS 1.3 framing", TLS),
         ("capture loss 0.1%", 0.999),
         ("capture loss 1%", 0.99),
         ("QUIC, provoked retransmissions x1.25", 1.25),
         ("QUIC, provoked retransmissions x1.5", 1.5),
         ("QUIC, provoked retransmissions x2", 2.0),
         ("QUIC, provoked retransmissions x3", 3.0)]


def distort(obs, f):
    """Watcher view with every label reply's byte count multiplied by f."""
    o = dict(obs)
    o.pop("_C", None)
    o["reply_bytes"] = float(o["reply_bytes"]) * f
    return o


def cell(args):
    chip, E, fac, reps = args
    ctx = ex.Ctx()
    B, floors, eta, c, fl = ex.tenant(ctx, chip)
    net, M = ctx.net("wired"), config.M_BATCHES
    tc = s2.teacher_ms(B, "measured")
    D = fac * s2.full_job_time(ctx, chip, E, "measured")
    spec = ev.Spec(mode="reuse", M=M, E_max=E, D=D, label_bytes=physics.label_bytes(B))
    hspec = ev.Spec(mode="reuse", M=M, E_max=E, D=D, label_bytes=physics.label_bytes(B), eps=0.0)
    rows = []
    for rep in range(reps):
        tag = s2.round_tag(E, chip, "measured", fac, rep)
        rng = ctx.rng(tag)
        rd, tt = ev.run_honest(rng, spec, floors, eta, net, ev.Teacher(tc))
        hobs = ev.observe(rd, tt["u"], ctx.rng(tag + "obs"))
        rc = ev.run_hollow_stream(rng, spec, net, ev.Teacher(tc))
        obs = ev.observe(rc, 0.0, rng, eps=0.0)
        Nh = max(tt["N"], 1)
        mh_true = ref.check(hobs, tt["N"], floors, spec)[1]["Mhat"]
        for name, f in CASES:
            ho = distort(hobs, f)
            ok, det = ref.check(ho, tt["N"], floors, spec)
            n_hollow = ref.hollow_max_claim(distort(obs, f), floors, hspec)[0]
            rows.append(dict(chip=chip, E_max=E, D_over_T=fac, rep=rep, case=name, factor=round(f, 5),
                             honest_N=tt["N"], honest_rejected=bool(tt["N"] >= 1 and not ok),
                             Mhat_true=mh_true, Mhat_seen=det["Mhat"], k_hollow=n_hollow / Nh))
    return rows


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t = time.time()
    with Pool(w) as p:
        rows = [r for rs in p.imap_unordered(cell, [(ch, E, f, reps) for E in s2.EMAX for ch in config.STUDENT_CHIPS
                                                    for f in s2.DT]) for r in rs]
    rows.sort(key=lambda r: (r["E_max"], r["chip"], r["D_over_T"], r["case"], r["rep"]))
    s2._save(rows, "s12_transport.csv")
    summ = []
    keyset = sorted({(r["case"], r["E_max"], r["chip"], r["D_over_T"]) for r in rows})
    for case, E, ch, f in keyset:
        rr = [r for r in rows if (r["case"], r["E_max"], r["chip"], r["D_over_T"]) == (case, E, ch, f)]
        summ.append(dict(case=case, E_max=E, chip=ch, D_over_T=f,
                         honest_rejection_rate=round(float(np.mean([r["honest_rejected"] for r in rr])), 3),
                         Mhat_error=round(float(np.mean([r["Mhat_seen"] - r["Mhat_true"] for r in rr])), 3),
                         k_hollow=round(float(np.mean([r["k_hollow"] for r in rr])), 3)))
    s2._save(summ, "s12_transport_summary.csv")
    print(f"rows {len(rows)}, time {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
