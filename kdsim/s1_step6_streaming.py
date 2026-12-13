"""S1, step 6 (S7): streaming teacher - the labels of each batch arrive in m pieces, and Ĉ_k is the last byte.

Paired sweep over m = 2, 4, 8, 16, 32 and per sample (m = 80, 96, 320, the batch sizes of the paper's GPUs): 10^5 streaming cases drawn as in step 5, identical across the five values of
m (same seed and draws) except for the number of label pieces. They are not the step-5 cases themselves: forcing
m changes how many random draws the choice of m consumes. For each m: soundness against the oracle (whose tenant may start the backward
pass of each piece as soon as its labels arrive), tightness against the oracle and the watcher-equivalent oracle,
and how often the stricter variant of Proposition 2 (post-label floor phi_B + phi_U) would reject the honest
maximum - which is why the deployed test uses phi_U after the last labels.

Usage:  python s1_step6_streaming.py [cases] [workers]
Writes  results/s1_step6_streaming.csv   (one row per case, view and m)
"""

import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import s1_step5_sound_tight as s5

MS = [2, 4, 8, 16, 32, 80, 96, 320]   # 80, 96, 320: one piece per sample at the paper's batch sizes
RES = Path(__file__).resolve().parent / "results"


def one(arg):
    m, i = arg
    s5.PIECES = [m]
    return [dict(r, m_forced=m) for r in s5.one((s5.TYPES.index("stream"), i))]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t0 = time.time()
    jobs = [(m, i) for m in MS for i in range(n)]
    with Pool(workers) as p:
        rows = [r for rs in p.imap(one, jobs, chunksize=500) for r in rs]
    out = RES / "s1_step6_streaming.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"cases {len(jobs)}, rows {len(rows)}, soundness failures {sum(not r['sound'] for r in rows)}, "
          f"time {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
