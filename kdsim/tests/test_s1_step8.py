"""Step 8 (S6): the rational tenant gains nothing from real work, and k stays within 1/eta + 1/N_hw."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import s1_step8_rational as s8  # noqa: E402


def test_real_work_never_helps_and_bound_holds():
    for i in range(300):
        rows = s8.one(i)
        assert all(not r["work_helps"] for r in rows)
        assert all(r["excess"] <= 1e-9 for r in rows)


def test_hollow_is_the_rational_choice():
    for i in range(300):
        case = s8.s7.draw_case(i)
        c = (case["phi"] + case["phi_U"]) / case["eta_h"]
        out, _, _ = s8.evaluate(case, c)
        n_real, top = s8.best_f(out)
        assert n_real == 0 and out[0][2] == top
