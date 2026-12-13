"""S1, step 7: quick checks of the strategy matrix on 200 cases (the full run uses 10^5)."""

import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import closed_form as cf               # noqa: E402
import s1_step7_strategies as s7       # noqa: E402


def test_no_strategy_beats_its_bound():
    for i in range(200):
        for row in s7.one(i):
            assert row["excess"] <= 1e-9, row


def test_same_traffic_same_claim():
    # hollow, useless computation, pre-START work then hollow, and prefetching all look the same to the watcher
    for i in range(200):
        acc = {}
        for row in s7.one(i):
            acc[(row["strategy"], row["view"])] = row["n_acc"]
        for v in ("random", "worst", "lucky"):
            assert acc[("hollow", v)] == acc[("useless", v)] == acc[("prestart_a", v)] == acc[("prefetch", v)]
            assert acc[("lazy", v)] <= acc[("prefetch", v)]
            assert acc[("retransmit", v)] <= acc[("prefetch", v)]
