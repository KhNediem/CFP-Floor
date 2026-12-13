"""S1, step 3: does the closed form (closed_form.py) give exactly the largest claim the real test accepts?

Regenerates the step-2 records from their seeds and compares, for the deployed test and the stricter variant,
closed_form.largest_accepted with the scan of referee_v2.check saved by step 2 (valid because step 2 showed
acceptance is monotone). Mismatches are re-examined: if the real test's slack at the boundary claim is within
TIE of zero, the mismatch is a rounding tie (division in the closed form vs subtraction in the test);
otherwise it is a real difference.

Usage:  python s1_step3_closedform.py [workers]
Reads   results/s1_step2_monotone.csv(.gz)
Writes  results/s1_step3_closedform.csv   (one row per record and variant)
"""

import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

import closed_form as cf
import referee_v2 as ref
import s1_traces

RES = Path(__file__).resolve().parent / "results"
TIE = 1e-9          # ms; |slack| below this at the boundary claim counts as a rounding tie
SCAN = None


def _load_scan():
    p = RES / "s1_step2_monotone.csv"
    if not p.exists():
        p = RES / "s1_step2_monotone.csv.gz"
    d = pd.read_csv(p, usecols=["seed", "i", "exact", "largest_accepted_scan"])
    return {(int(r.i), bool(r.exact)): (int(r.seed), int(r.largest_accepted_scan)) for r in d.itertuples()}


def _slack(obs, N, floors, spec, exact):
    """Smallest slack of the window and label checks for claim N (ms); count is exact integer arithmetic."""
    _, det = ref.check(obs, N, floors, spec, exact)
    return min(det["window_slack"], det["label_slack"])


def one(i):
    rows = []
    for exact in (False, True):
        seed, scan = SCAN[(i, exact)]
        obs, floors, spec, meta = s1_traces.record(seed, i)
        b = cf.bounds(obs, floors, spec, exact)
        closed = cf.largest_accepted(obs, floors, spec, exact)
        binding = min(b, key=lambda k: b[k]) if closed >= 0 else "none"
        kind = ""
        if closed != scan:
            boundary = max(closed, scan)              # the claim one side accepts and the other rejects
            s = _slack(obs, boundary, floors, spec, exact)
            kind = "tie" if abs(s) < TIE else "real"
        rows.append(dict(i=i, seed=seed, exact=exact, chip=meta["chip"], mode=meta["mode"],
                         behaviour=meta["behaviour"], path=meta["path"], scan=scan, closed=closed,
                         match=closed == scan, binding=binding, mismatch_kind=kind))
    return rows


def _init(scan):
    global SCAN
    SCAN = scan


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    t = time.time()
    scan = _load_scan()
    n = len({i for i, _ in scan})
    with Pool(workers, initializer=_init, initargs=(scan,)) as p:
        rows = [r for rs in p.imap(one, range(n), chunksize=500) for r in rs]
    out = RES / "s1_step3_closedform.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    mism = [r for r in rows if not r["match"]]
    print(f"comparisons {len(rows)}, mismatches {len(mism)} "
          f"(ties {sum(r['mismatch_kind'] == 'tie' for r in mism)}, real {sum(r['mismatch_kind'] == 'real' for r in mism)}), "
          f"time {time.time() - t:.0f}s -> {out}")


if __name__ == "__main__":
    main()
