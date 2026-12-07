"""Run the v2 experiments.   python run_v2.py [--quick] [--only e1 e1b e3 e4 map]
First run the checks:     python -m pytest -q tests/test_v2.py"""

import argparse
import time

import experiments_v2 as ex

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", default=list(ex.EXPERIMENTS))
    a = ap.parse_args()
    ctx = ex.Ctx(quick=a.quick)
    for name in a.only:
        t0 = time.time()
        ex.EXPERIMENTS[name](ctx)
        print(f"  {name} done in {time.time() - t0:.0f} s")
