"""Checks of the v2 simulator (letter Sections II-III).  Run:  python -m pytest -q tests/test_v2.py

The execution engine (events.py) and the test (referee_v2.py) are written independently; several tests below
check that they agree where the theory says they must (Prop. 1 soundness, Prop. 2 exactness, E2 boundary).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config            # noqa: E402
import events as ev      # noqa: E402
import physics           # noqa: E402
import referee_v2 as ref # noqa: E402
import sim               # noqa: E402
import theory_v2 as th   # noqa: E402

RNG = lambda s=0: np.random.default_rng(s)  # noqa: E731


def floors_of(chip="A100-SXM", B=320, n_devices=1):
    fl = physics.student_floors_ms(chip, B, n_devices=n_devices)
    return ev.Floors(phi=fl["phi"], phi_F=fl["phi_F"], phi_B=fl["phi_B"], phi_U=fl["phi_U"]), fl


def synthetic_net(seed=0, mean=0.3):
    rng = np.random.default_rng(seed)
    segs = [rng.exponential(mean, 20000)]
    return ev.Net(sim.Path(segs, segs))


# ------------------------------------------------------------------------------------------------ physics
def test_floor_split_and_values():
    f, fl = floors_of()
    assert f.phi == pytest.approx(6 * 85e6 * 320 * 384 / 312e12 * 1e3)
    assert f.phi_F + f.phi_B == pytest.approx(f.phi)
    assert fl["phi_BU"] == pytest.approx(f.phi_B + f.phi_U)
    f2, _ = floors_of(n_devices=2)
    assert f2.phi == pytest.approx(f.phi / 2)          # aggregate peak of the declared devices


def test_label_bytes_fixed():
    assert physics.label_bytes(320) == 320 * 384 * config.TOPK * config.LABEL_ENTRY_BYTES


def test_completion_times(monkeypatch):
    monkeypatch.setattr(config, "COUNT_TOL", 0.0)                  # exact count
    obs = dict(r=np.array([0.0, 10.0]), rbar=np.array([5.0, 15.0]), reply_bytes=100, spec_bytes=100)
    assert np.allclose(ev.label_completion_times(obs), [5.0, 15.0])
    obs = dict(r=np.array([0.0, 10.0]), rbar=np.array([5.0, 15.0]), reply_bytes=50, spec_bytes=100)
    assert np.allclose(ev.label_completion_times(obs), [15.0])      # compressed: one batch-worth after both


def test_completion_times_with_tolerance():
    """99 % rule (S12): the k-th batch counts once k * 0.99 * spec bytes passed - earlier by k % of a transfer."""
    obs = dict(r=np.array([0.0, 10.0]), rbar=np.array([5.0, 15.0]), reply_bytes=100, spec_bytes=100)
    assert np.allclose(ev.label_completion_times(obs), [5.0 - 0.01 * 5, 15.0 - 0.02 * 5])


@pytest.mark.parametrize("loss", [0.001, 0.01])
def test_capture_loss_rejects_no_honest_tenant(loss):
    """S12: the watcher misses a fraction of the label bytes; with the 99 % rule no honest round is rejected."""
    f, _ = floors_of()
    rng = RNG(11)
    for mode, M, E in (("reuse", 20, 5), ("reuse", 20, 50)):
        spec = ev.Spec(mode=mode, M=M, E_max=E, D=1e12, label_bytes=physics.label_bytes(320))
        for _ in range(5):
            rd, tt = ev.run_honest(rng, spec, f, 1.0, ev.Net(None), ev.Teacher(0.2 * f.phi))
            obs = ev.observe(rd, tt["u"], rng)
            obs["reply_bytes"] = obs["reply_bytes"] * (1 - loss)
            assert tt["N"] == E * M and ref.check(obs, tt["N"], f, spec)[0]


# ------------------------------------------------------------------------------------------------ Prop. 1
@pytest.mark.parametrize("mode,beh", [("fresh", "prefetch"), ("fresh", "serial"), ("fresh", "microbatch"),
                                      ("reuse", "prefetch"), ("reuse", "microbatch")])
def test_honest_never_rejected(mode, beh):
    f, _ = floors_of()
    rng = RNG(1)
    net = synthetic_net()
    for tc in (0.1 * f.phi, 3 * f.phi):                  # teacher faster and slower than the student
        M, E = (30, 1) if mode == "fresh" else (10, 4)
        spec = ev.Spec(mode=mode, M=M, E_max=E, D=0.6 * E * M * (f.phi / 0.3 + tc + 20),
                       label_bytes=physics.label_bytes(320))
        for load in (0.0, 0.9):
            for _ in range(15):
                rd, tt = ev.run_honest(rng, spec, f, 0.3, net, ev.Teacher(tc, load=load), behaviour=beh)
                ok, det = ref.check(ev.observe(rd, tt["u"], rng), tt["N"], f, spec)
                assert ok, det


def test_v1_test_rejects_honest_prefetching():
    """Why v1 was abandoned: an honest prefetching tenant with a slow teacher fails the old test."""
    f, _ = floors_of()
    rng = RNG(2)
    spec = ev.Spec(mode="fresh", M=30, E_max=1, D=1e9, label_bytes=physics.label_bytes(320), eps=0.0)
    rd, tt = ev.run_honest(rng, spec, f, 0.3, ev.Net(None), ev.Teacher(10 * f.phi), behaviour="prefetch")
    obs = ev.observe(rd, tt["u"], rng)
    assert ref.check(obs, tt["N"], f, spec)[0]
    assert not ref.check_v1(obs, tt["N"], f)


# ------------------------------------------------------------------------------------------------ Prop. 2 / E2
@pytest.mark.parametrize("mode", ["fresh", "reuse"])
@pytest.mark.parametrize("tc_ratio", [0.2, 5.0])
def test_peak_tenant_meets_exact_bound(mode, tc_ratio, monkeypatch):
    """A peak-speed honest tenant (eta=1, no jitter, delays d_min) played out by the engine commits exactly at the
    earliest time allowed by the exact variant of the test: Prop. 2 and the engine agree (exact byte count)."""
    monkeypatch.setattr(config, "COUNT_TOL", 0.0)
    f, _ = floors_of()
    rng = RNG(3)
    M, E = (25, 1) if mode == "fresh" else (8, 3)
    spec = ev.Spec(mode=mode, M=M, E_max=E, D=1e12, label_bytes=physics.label_bytes(320), eps=0.0)
    rd, tt = ev.run_honest(rng, spec, f, 1.0, ev.Net(None), ev.Teacher(tc_ratio * f.phi), jfrac=0.0)
    obs = ev.observe(rd, tt["u"], rng)
    assert tt["N"] == E * M
    assert tt["u"] == pytest.approx(ref.earliest_commit(obs, tt["N"], f, spec, exact=True), rel=1e-9, abs=1e-6)


@pytest.mark.parametrize("mode", ["fresh", "reuse"])
def test_E2_boundary_and_naive_hollow(mode):
    f, _ = floors_of()
    rng = RNG(4)
    M, E = (40, 1) if mode == "fresh" else (10, 4)
    spec = ev.Spec(mode=mode, M=M, E_max=E, D=1e12, label_bytes=physics.label_bytes(320), eps=0.0)
    rc = ev.run_hollow_stream(rng, spec, ev.Net(None), ev.Teacher(0.5 * f.phi))
    obs = ev.observe(rc, 0.0, rng, eps=0.0)
    N, u = ref.hollow_max_claim(obs, f, spec)
    assert N == E * M
    assert ref.check(dict(obs, u=u), N, f, spec)[0]                  # accepted at its earliest commit
    assert not ref.check(dict(obs, u=u - 1e-6), N, f, spec)[0]       # rejected just before
    naive_u = float(obs["rbar"][-1]) + 1e-3                          # commits right after the last label
    assert not ref.check(dict(obs, u=naive_u), N, f, spec)[0]


def test_microbatching_needs_the_safe_term(monkeypatch):
    """CE26: with micro-batching the exact variant can reject an honest tenant; the test used (phi_U) does not."""
    monkeypatch.setattr(config, "COUNT_TOL", 0.0)                  # Prop. 2 is stated for an exact byte count
    f, _ = floors_of()
    rng = RNG(5)
    spec = ev.Spec(mode="fresh", M=10, E_max=1, D=1e12, label_bytes=physics.label_bytes(320),
                   link_Bps=1e7, eps=0.0)                             # slow link: long label transfers
    rd, tt = ev.run_honest(rng, spec, f, 1.0, ev.Net(None), ev.Teacher(0.1 * f.phi), behaviour="microbatch",
                           jfrac=0.0)
    obs = ev.observe(rd, tt["u"], rng)
    assert ref.check(obs, tt["N"], f, spec, exact=False)[0]
    assert not ref.check(obs, tt["N"], f, spec, exact=True)[0]


# ------------------------------------------------------------------------------------------------ E1b
def test_violations_cause_false_alarms():
    f, _ = floors_of()
    rng = RNG(6)
    sb = physics.label_bytes(320)
    spec = ev.Spec(mode="reuse", M=10, E_max=4, D=1e12, label_bytes=sb)
    tc = 0.2 * f.phi
    rd, tt = ev.run_honest(rng, spec, f, 0.3, ev.Net(None), ev.Teacher(tc), speedup=4.0)
    assert not ref.check(ev.observe(rd, tt["u"], rng), tt["N"], f, spec)[0]       # undeclared accelerators
    rd, tt = ev.run_honest(rng, spec, f, 0.3, ev.Net(None), ev.Teacher(tc), actual_label_bytes=sb // 2)
    assert not ref.check(ev.observe(rd, tt["u"], rng), tt["N"], f, spec)[0]       # compressed labels


def test_teacher_check():
    f, _ = floors_of()
    rng = RNG(7)
    spec = ev.Spec(mode="reuse", M=50, E_max=1, D=1e12, label_bytes=physics.label_bytes(320))
    floor_T = physics.teacher_batch_floor_ms("H100-SXM", 320)
    rd = ev.run_hollow_stream(rng, spec, ev.Net(None), ev.Teacher(floor_T / 0.25, load=0.9))
    assert not ref.teacher_check(ev.observe(rd, 0.0, rng), floor_T, spec).any()     # honest, busy teacher
    rd = ev.run_hollow_stream(rng, spec, ev.Net(None), ev.Teacher(floor_T / 0.25, cache_prob=0.5))
    assert ref.teacher_check(ev.observe(rd, 0.0, rng), floor_T, spec).any()         # caching flagged


# ------------------------------------------------------------------------------------------------ theory
def test_theory_extremes():
    assert th.k_fresh(tau=10.0, c=5.0, phi=1.0) == 1.0            # teacher-bound
    assert th.k_fresh(tau=0.5, c=5.0, phi=1.0) == 5.0             # student-bound: 1/eta
    assert th.k_count_fresh(tau=0.5, c=5.0) == 10.0
    assert th.k_reuse(5, 20, D=1e9, c=5.0, phi=1.0) == 1.0         # everyone finishes all epochs
    assert th.k_reuse(5, 20, D=50.0, c=5.0, phi=1.0) == pytest.approx(5.0)


def test_earliest_commit_always_passes_check():
    """Regression: the boundary commit must pass check() despite float rounding (E3a fresh k<1 bug)."""
    f, _ = floors_of(); rng = np.random.default_rng(3)
    for tc_ratio in (0.3, 4.2, 10.0):
        tc = tc_ratio * f.phi
        spec = ev.Spec(mode="fresh", M=300, E_max=1, D=400 * tc, label_bytes=physics.label_bytes(320), eps=0.0)
        rd = ev.run_hollow_stream(rng, spec, ev.Net(None), ev.Teacher(tc))
        obs = ev.observe(rd, 0.0, rng, eps=0.0)
        for N in (1, 17, 64, 65, 150, 199):
            u = ref.earliest_commit(obs, N, f, spec)
            assert ref.check(dict(obs, u=u), N, f, spec)[0]


# ------------------------------------------------------------------------------------------------ audit fixes (5 Dec)
def test_floor_uses_fastest_rate():
    """The floor uses the chip's fastest dense rate (FP8 on H100, FP16-accumulate on Ada), never the BF16 one."""
    for chip, p in config.CHIPS.items():
        assert p["peak"] >= p["peak16"]
        f = physics.student_floors_ms(chip, 64)
        assert f["phi"] == pytest.approx(6 * config.STUDENT["n_nonemb"] * 64 * config.STUDENT["seq"] / p["peak"] * 1e3)
    # teacher: the honest time is computed from the BF16 peak, the floor from the fastest one
    assert physics.teacher_batch_time_ms("H100-SXM", 8) > physics.teacher_batch_floor_ms("H100-SXM", 8)


def test_undeclared_speedup_alarms_iff_beyond_peak_when_student_paced():
    """Student-paced reuse: no alarm below effective eta 1, alarms above it (E1b audit finding)."""
    f, _ = floors_of(); rng = RNG(11); eta = 0.3
    c = f.phi / eta
    spec = ev.Spec(mode="reuse", M=20, E_max=50, D=0.7 * 1000 * c, label_bytes=physics.label_bytes(320))
    for target, expect_alarm in [(0.9, False), (0.97, False), (1.05, True), (1.5, True)]:
        alarms = 0
        for _ in range(20):
            rd, tt = ev.run_honest(rng, spec, f, eta, ev.Net(None), ev.Teacher(0.1 * f.phi), speedup=target / eta)
            alarms += not ref.check(ev.observe(rd, tt["u"], rng), tt["N"], f, spec)[0]
        assert (alarms > 0) == expect_alarm, (target, alarms)


def test_hollow_never_exceeds_hard_limit():
    """Any accepted claim satisfies N <= min(E_max M, D / phi) (window term with d_min = 0, eps = 0)."""
    f, _ = floors_of(); rng = RNG(12)
    for mode, M, E in [("fresh", 400, 1), ("reuse", 20, 5)]:
        for tc in (0.05 * f.phi, 0.5 * f.phi, 3 * f.phi):
            D = 150 * f.phi
            spec = ev.Spec(mode=mode, M=M, E_max=E, D=D, label_bytes=physics.label_bytes(320), eps=0.0)
            rc = ev.run_hollow_stream(rng, spec, ev.Net(None), ev.Teacher(tc))
            N, _ = ref.hollow_max_claim(ev.observe(rc, 0.0, rng, eps=0.0), f, spec)
            assert N <= min(E * M, D / f.phi) + 1e-9


# ------------------------------------------------------------------------------------------------ audit v6 (7 Dec)
def test_regime_map_scenarios_ordered():
    """Faster teacher scenarios can only make fresh-label timing help in more pairs, never fewer."""
    import experiments_v2 as ex
    rows = ex.regime_map(ex.Ctx(quick=True))
    counts = [sum(r[f"can_help_{sc}"] for r in rows) for sc in config.TEACHER_SCENARIOS]
    assert counts == sorted(counts) and counts[-1] >= counts[0]
    for r in rows:   # every ratio shrinks as the teacher gets faster
        vals = [r[f"tau_over_phi_{sc}"] for sc in config.TEACHER_SCENARIOS]
        assert all(a >= b for a, b in zip(vals, vals[1:]))


def test_student_output_layer_counted():
    """Map students include the 128k-token output layer (audit v6, P1)."""
    assert config.MAP_STUDENTS["BERT-base body + 128k output"] == pytest.approx(85e6 + 128256 * 768, rel=0.01)
