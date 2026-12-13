"""S1, step 4: checks of the independent oracle (oracle_s1.py) before it is used against the test."""

import ast
import os
import random
import sys
from itertools import permutations

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import oracle_s1 as orc   # noqa: E402

HERE = os.path.join(os.path.dirname(__file__), "..")


# ---- independence -----------------------------------------------------------------------------------
def test_oracle_imports_nothing_from_the_project():
    tree = ast.parse(open(os.path.join(HERE, "oracle_s1.py")).read())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    project = {f[:-3] for f in os.listdir(HERE) if f.endswith(".py")}
    assert names <= {"itertools"}, names
    assert not (names & project)


# ---- hand cases (phi = 3: forward 1, backward 2; phi_U = 1) ----------------------------------------------
def test_all_labels_at_start():
    # each step takes phi + phi_U = 4; min(E*M = 6, floor(10/4) = 2)
    labels = [(0.0,), (0.0,)]
    assert orc.max_steps(0.0, 10.0, labels, 3, 3.0, 1.0) == 2
    assert orc.max_steps(0.0, 100.0, labels, 3, 3.0, 1.0) == 6


def test_late_label_one_batch():
    # F 0-1, B waits for labels at 5: 5-7, U 7-8; then F 8-9, B 9-11, U 11-12
    labels = [(5.0,)]
    assert orc.max_steps(0.0, 12.0, labels, 2, 3.0, 1.0) == 2
    assert orc.max_steps(0.0, 11.9, labels, 2, 3.0, 1.0) == 1
    assert orc.max_steps(0.0, 7.9, labels, 2, 3.0, 1.0) == 0


def test_second_batch_late():
    # batch 1: 0-4; batch 2: F 4-5, B waits until 10: 10-12, U 12-13
    labels = [(0.0,), (10.0,)]
    assert orc.max_steps(0.0, 13.0, labels, 1, 3.0, 1.0) == 2
    assert orc.max_steps(0.0, 12.9, labels, 1, 3.0, 1.0) == 1


def test_streaming_pieces():
    # 2 pieces arriving at 2 and 6: F 0-1, B1 2-3, B2 6-7, U 7-8; whole labels at 6 would end at 9
    assert orc.step_end(0.0, (2.0, 6.0), 3.0, 1.0) == 8.0
    assert orc.step_end(0.0, (6.0, 6.0), 3.0, 1.0) == 9.0
    assert orc.step_end(0.0, (6.0,), 3.0, 1.0) == 9.0


def test_nothing_before_start():
    assert orc.max_steps(5.0, 8.9, [(0.0,)], 3, 3.0, 1.0) == 0
    assert orc.max_steps(5.0, 9.0, [(0.0,)], 3, 3.0, 1.0) == 1


# ---- random cross-checks ----------------------------------------------------------------------------------
def _case(rng, M_max=3, E_max=2, m_max=2, streaming=None):
    M, E, m = rng.randint(1, M_max), rng.randint(1, E_max), rng.randint(1, m_max)
    phi, phi_U = rng.uniform(1, 10), rng.uniform(0, 3)
    stream = rng.random() < 0.5 if streaming is None else streaming
    start = rng.uniform(0, 5)
    labels = []
    for _ in range(M):
        if stream:
            labels.append(tuple(sorted(rng.uniform(0, 40) for _ in range(m))))
        else:
            a = rng.uniform(0, 40)
            labels.append(tuple([a] * m))
    commit = start + rng.uniform(0, (E * M + 1) * (phi + phi_U) * 1.3 + 40)
    return start, commit, labels, E, phi, phi_U


def test_search_equals_naive_enumeration():
    rng = random.Random(1)
    for _ in range(2000):
        c = _case(rng)
        assert orc.max_steps(*c) == orc.max_steps_naive(*c), c


def test_piece_order_rule_is_optimal():
    # arrival-order backward pieces vs every order of the pieces (each piece still waits for its own labels)
    rng = random.Random(2)
    for _ in range(2000):
        m = rng.randint(1, 4)
        phi, phi_U, t = rng.uniform(1, 10), rng.uniform(0, 3), rng.uniform(0, 5)
        pieces = [rng.uniform(0, 30) for _ in range(m)]
        best = min(_end_in_order(t, order, phi, phi_U) for order in permutations(pieces))
        assert abs(orc.step_end(t, tuple(pieces), phi, phi_U) - best) < 1e-9


def _end_in_order(t, order, phi, phi_U):
    tb = t + phi / 3.0
    for a in order:
        tb = max(tb, a) + (2.0 * phi / 3.0) / len(order)
    return tb + phi_U


def test_normal_teacher_microbatching_equals_plain():
    rng = random.Random(3)
    for _ in range(1000):
        start, commit, labels, E, phi, phi_U = _case(rng, M_max=4, E_max=3, m_max=8, streaming=False)
        plain = [(lab[0],) for lab in labels]
        assert orc.max_steps(start, commit, labels, E, phi, phi_U) == orc.max_steps(start, commit, plain, E, phi, phi_U)


def test_streaming_never_worse_than_whole_labels():
    rng = random.Random(4)
    for _ in range(1000):
        start, commit, labels, E, phi, phi_U = _case(rng, M_max=4, E_max=3, m_max=8, streaming=True)
        whole = [(max(lab),) for lab in labels]
        assert orc.max_steps(start, commit, labels, E, phi, phi_U) >= orc.max_steps(start, commit, whole, E, phi, phi_U)


def test_monotone_in_time_and_labels():
    rng = random.Random(5)
    for _ in range(1000):
        start, commit, labels, E, phi, phi_U = _case(rng, M_max=4, E_max=3, m_max=4)
        n = orc.max_steps(start, commit, labels, E, phi, phi_U)
        assert orc.max_steps(start, commit + rng.uniform(0, 20), labels, E, phi, phi_U) >= n
        earlier = [tuple(a - rng.uniform(0, 10) for a in lab) for lab in labels]
        assert orc.max_steps(start, commit, earlier, E, phi, phi_U) >= n
        assert orc.max_steps(start + rng.uniform(0, 10), commit, labels, E, phi, phi_U) <= n


def _best_interleaving(t, pieces, phi, phi_U):
    """Fastest end of one step over every interleaving of forward and backward pieces
    (F_j before B_j; B_j waits for its labels; one processor; update last)."""
    m = len(pieces)
    f, b = phi / 3.0 / m, 2.0 * phi / 3.0 / m
    best = [float("inf")]

    def go(time, fdone, bdone):
        if len(bdone) == m:
            best[0] = min(best[0], time + phi_U)
            return
        for j in range(m):
            if j not in fdone:
                go(time + f, fdone | {j}, bdone)
            elif j not in bdone:
                go(max(time, pieces[j]) + b, fdone, bdone | {j})

    go(t, frozenset(), frozenset())
    return best[0]


def test_forward_first_is_optimal_over_all_interleavings():
    rng = random.Random(6)
    for _ in range(1500):
        m = rng.randint(1, 3)
        phi, phi_U, t = rng.uniform(1, 10), rng.uniform(0, 3), rng.uniform(0, 5)
        pieces = tuple(rng.uniform(0, 30) for _ in range(m))
        assert abs(orc.step_end(t, pieces, phi, phi_U) - _best_interleaving(t, pieces, phi, phi_U)) < 1e-9


def test_search_equals_naive_at_larger_sizes():
    # closer to the S1 limits (M <= 4, E <= 3): M = 4, E = 2 (8 steps) and M = 3, E = 3 (9 steps)
    rng = random.Random(7)
    for M, E in [(4, 2), (3, 3)]:
        for _ in range(60):
            phi, phi_U, start = rng.uniform(1, 10), rng.uniform(0, 3), rng.uniform(0, 5)
            m = rng.randint(1, 2)
            labels = [tuple(sorted(rng.uniform(0, 40) for _ in range(m))) for _ in range(M)]
            commit = start + rng.uniform(0, (E * M + 1) * (phi + phi_U) * 1.3 + 40)
            c = (start, commit, labels, E, phi, phi_U)
            assert orc.max_steps(*c) == orc.max_steps_naive(*c), c
