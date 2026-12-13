"""S1, step 2: is the real test's acceptance monotone in the claim?

For each random record (s1_traces.record), call referee_v2.check for every claim N = 0 .. E_max*M + 2, for the
deployed test and for the stricter variant. Acceptance is monotone if no rejected N is followed by an accepted
larger N. Only if this holds everywhere is "the largest accepted claim" well defined, so that a scan (step 3)
can find it.

Usage:  python s1_step2_monotone.py [n_records] [seed] [workers]
Writes  results/s1_step2_monotone.csv   (one row per record and variant)
"""

import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import referee_v2 as ref
import s1_traces

SEED = 20261212
RES = Path(__file__).resolve().parent / "results"


def one(i):
    obs, floors, spec, meta = s1_traces.record(SEED, i)
    rows = []
    for exact in (False, True):
        acc = [ref.check(obs, N, floors, spec, exact)[0] for N in range(spec.E_max * spec.M + 3)]
        first_rej = next((N for N, a in enumerate(acc) if not a), None)
        monotone = first_rej is None or not any(acc[first_rej:])
        largest = (first_rej - 1) if first_rej is not None else len(acc) - 1
        rows.append(dict(meta, exact=exact, n_scanned=len(acc), monotone=monotone,
                         largest_accepted_scan=largest if monotone else "",
                         accepted_after_rejection=sum(acc[first_rej:]) if first_rej is not None else 0))
    return rows


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    global SEED
    SEED = int(sys.argv[2]) if len(sys.argv) > 2 else SEED
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    t = time.time()
    with Pool(workers) as p:
        rows = [r for rs in p.imap(one, range(n), chunksize=200) for r in rs]
    RES.mkdir(exist_ok=True)
    out = RES / "s1_step2_monotone.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if not r["monotone"]]
    print(f"records {n}, checks {sum(r['n_scanned'] for r in rows)}, non-monotone {len(bad)}, "
          f"time {time.time() - t:.0f}s -> {out}")


if __name__ == "__main__":
    main()
