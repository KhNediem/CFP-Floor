"""v2 experiments (see ../EXPERIMENTS.md).  Writes results/v2_*.csv and figures/fig_v2_*.pdf.

E1   soundness of the v2 test on independently executed honest rounds (+ the v1 test on the same traces)  RQ1
E1b  the same engine with one assumption violated at a time                                              RQ1
E3   hollow advantage vs tau/phi (fresh vs reuse) and vs the deadline (reuse)                           RQ3
E4   cap per chip under reuse with time-limited honest tenants, vs 1/eta                                RQ4
MAP  regime map: tau/phi per teacher/student chip pair (derived arithmetic, no simulation)
E2 (exact boundary) lives in tests/test_v2.py.
"""

import argparse
import csv
import zlib
from pathlib import Path

import numpy as np

import config
import data
import events as ev
import physics
import referee_v2 as ref
import sim
import theory_v2 as th

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"


class Ctx:
    def __init__(self, quick=False, seed=config.SEED):
        self.quick, self.seed = quick, seed
        self.n_traces = config.QUICK_V2["N_TRACES"] if quick else config.N_TRACES
        self.reps = config.QUICK_V2["REPS"] if quick else config.REPS_V2
        self._paths, self._eta = {}, None

    def rng(self, tag):
        return np.random.default_rng([self.seed, zlib.crc32(tag.encode())])

    def eta(self):
        if self._eta is None:
            self._eta = data.lambda_eta()
        return self._eta

    def net(self, name):
        if name == "none":
            return ev.Net(None)
        if name not in self._paths:
            d, u = data.path_delays(name, "op")
            self._paths[name] = sim.Path(d, u, name=name)
        return ev.Net(self._paths[name])


def save(rows, name):
    RES.mkdir(parents=True, exist_ok=True)
    with open(RES / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote results/{name} ({len(rows)} rows)")


def tenant(ctx, chip, n_devices=1):
    v = ctx.eta()[chip]
    B = int(v["batch"])
    fl = physics.student_floors_ms(chip, B, n_devices=n_devices)
    floors = ev.Floors(phi=fl["phi"], phi_F=fl["phi_F"], phi_B=fl["phi_B"], phi_U=fl["phi_U"])
    c = max(fl["phi"] / v["eta"], fl["phi"] + fl["phi_U"])   # honest step, update included (= events.run_honest)
    return B, floors, v["eta"], c, fl


def teacher_compute(B, chip="H100-SXM"):
    """Honest teacher reply compute for the tenant's batch: BF16 at the top of the measured kernel band (fastest
    plausible honest teacher) [pub, upper bound on speed]."""
    return physics.teacher_batch_time_ms(chip, B)


def mean_reply(tc, load):
    """Mean teacher reply time under M/M/1 load (compute + mean wait): tc / (1 - load)."""
    return tc / (1.0 - load)


def _honest_cell(ctx, tag, spec, floors, eta, net, teach, beh, phi, v1=False, **kw):
    """Runs ctx.n_traces honest rounds; returns rejections, rounds with N >= 1, min slack (in steps phi) over them."""
    rng = ctx.rng(tag)
    rej = rej1 = n_pos = 0
    min_slack = np.inf
    Ns = []
    for _ in range(ctx.n_traces):
        rd, tt = ev.run_honest(rng, spec, floors, eta, net, teach, behaviour=beh, **kw)
        obs = ev.observe(rd, tt["u"], rng)
        ok, det = ref.check(obs, tt["N"], floors, spec)
        rej += (not ok)
        if tt["N"] >= 1:
            n_pos += 1
            min_slack = min(min_slack, det["window_slack"] / phi, det["label_slack"] / phi)
        if v1:
            rej1 += (not ref.check_v1(obs, tt["N"], floors))
        Ns.append(tt["N"])
    return rej, rej1, n_pos, min_slack, Ns


# ------------------------------------------------------------------------------------------------ E1
def e1(ctx):
    """Two families of cells.
    teacher-paced: the realistic teacher (8B, top of its efficiency band), so labels set the pace;
    student-paced: a fast teacher (0.1 phi) and E_max = 50 under reuse, so the tenant's own computation sets the
                   pace and the window test is tight; eta = measured, 0.9 and 1.0 (a tenant at peak).
    Deadlines include the mean waiting time at the teacher's load, so honest tenants claim most of their work.
    Margins are reported in student steps phi over rounds that claim at least one step."""
    print("E1  soundness on independently executed honest rounds")
    rows = []
    variants = [("fresh", "prefetch"), ("fresh", "serial"), ("fresh", "microbatch"),
                ("reuse", "prefetch"), ("reuse", "microbatch")]
    for path in ("wired", "cots5g"):
        net = ctx.net(path)
        for chip, ndev in [(c, 1) for c in config.STUDENT_CHIPS] + [("A100-SXM", 2)]:
            B, floors, eta_m, c_m, fl = tenant(ctx, chip, ndev)
            sbytes = physics.label_bytes(B)
            xfer = sbytes / config.LINK_BPS * 1e3
            cells = [("teacher-paced", load, None, teacher_compute(B)) for load in config.TEACHER_LOADS]
            cells += [("student-paced", 0.0, e, 0.1 * floors.phi) for e in config.E1_ETAS]
            for family, load, eta_set, tc in cells:
                eta = eta_m if eta_set is None else eta_set
                c = max(floors.phi / eta, floors.phi + floors.phi_U)
                teach = ev.Teacher(tc, load=load)
                tr = mean_reply(tc, load) + xfer
                for mode, beh in variants:
                    if mode == "fresh":
                        M, E = 40, 1
                        D = 0.7 * M * (max(c, tr) + (tr if beh == "serial" else 0.0))
                    else:
                        M, E = config.M_BATCHES, (50 if family == "student-paced" else config.E_MAX)
                        D = 0.7 * (M * tr + E * M * c) if family == "teacher-paced" else 0.7 * (tr + E * M * c)
                    spec = ev.Spec(mode=mode, M=M, E_max=E, D=D, label_bytes=sbytes)
                    rej, rej1, n_pos, ms, Ns = _honest_cell(ctx, f"e1{path}{chip}{ndev}{family}{load}{eta}{mode}{beh}",
                                                            spec, floors, eta, net, teach, beh, floors.phi,
                                                            v1=(mode == "fresh"))
                    rows.append(dict(path=path, chip=chip, devices=ndev, family=family, load=load,
                                     eta=round(eta, 3), mode=mode, behaviour=beh, E_max=E, traces=ctx.n_traces,
                                     rounds_claiming=n_pos, mean_claim=round(float(np.mean(Ns)), 1),
                                     cap=E * M, v2_rejections=rej,
                                     v2_min_slack_steps=round(float(ms), 4) if n_pos else "",
                                     v1_rejections=(rej1 if mode == "fresh" else "")))
    save(rows, "v2_e1_soundness.csv")
    return rows


def e1b(ctx):
    """One assumption violated at a time.  Undeclared accelerators: speed-up sweep in a teacher-paced and in a
    student-paced setting (alarms are expected exactly when the effective eta = eta * speed-up exceeds ~1 and the
    tenant sets the pace).  Compressed labels.  Teacher caching."""
    print("E1b violated assumptions")
    rows = []
    net = ctx.net("wired")
    chip = "A100-SXM"
    B, floors, eta, c, fl = tenant(ctx, chip)
    sbytes = physics.label_bytes(B)
    xfer = sbytes / config.LINK_BPS * 1e3
    settings = [("teacher-paced (E_max=5, realistic teacher)", teacher_compute(B), config.E_MAX),
                ("student-paced (E_max=50, fast teacher)", 0.1 * floors.phi, 50)]
    M = config.M_BATCHES
    for sname, tc, E in settings:
        D = 0.7 * (M * (tc + xfer) + E * M * c) if E == config.E_MAX else 0.7 * (tc + xfer + E * M * c)
        spec = ev.Spec(mode="reuse", M=M, E_max=E, D=D, label_bytes=sbytes)
        for target in config.E1B_TARGET_ETAS:
            speed = 1.0 if target is None else target / eta     # undeclared speed-up that yields this effective eta
            rej, _, n_pos, _, _ = _honest_cell(ctx, f"e1b{sname}{target}", spec, floors, eta, net, ev.Teacher(tc),
                                               "prefetch", floors.phi, speedup=speed)
            rows.append(dict(party="tenant", setting=sname,
                             violation=("none (control)" if target is None else "undeclared accelerators"),
                             speedup=round(speed, 3), effective_eta=round(eta * speed, 3),
                             traces=ctx.n_traces, false_alarm_rate=rej / ctx.n_traces))
        if E == config.E_MAX:
            rej, _, _, _, _ = _honest_cell(ctx, "e1bcomp", spec, floors, eta, net, ev.Teacher(tc), "prefetch",
                                           floors.phi, actual_label_bytes=sbytes // 2)
            rows.append(dict(party="tenant", setting=sname, violation="compressed labels (half the specified size)",
                             speedup=1.0, effective_eta=round(eta, 3), traces=ctx.n_traces,
                             false_alarm_rate=rej / ctx.n_traces))
    tc = teacher_compute(B)
    spec = ev.Spec(mode="reuse", M=M, E_max=config.E_MAX, D=1e12, label_bytes=sbytes)
    floor_T = physics.teacher_batch_floor_ms("H100-SXM", B)
    for name, cp in [("none (control)", 0.0), ("teacher caching (30% of replies)", 0.3)]:
        rng = ctx.rng("e1bT" + name)
        flagged = total = 0
        for _ in range(ctx.n_traces):
            rd = ev.run_hollow_stream(rng, spec, net, ev.Teacher(tc, cache_prob=cp))
            f = ref.teacher_check(ev.observe(rd, 0.0, rng), floor_T, spec)
            flagged += int(f.sum()); total += f.size
        rows.append(dict(party="teacher", setting="H100 teacher, 8B, BF16", violation=name, speedup="",
                         effective_eta="", traces=ctx.n_traces, false_alarm_rate=flagged / total))
    save(rows, "v2_e1b_violations.csv")
    return rows


# ------------------------------------------------------------------------------------------------ E3 / E4
def _advantage(ctx, rng, spec_h, spec_c, floors, eta, net, teach):
    rd, tt = ev.run_honest(rng, spec_h, floors, eta, net, teach)
    rc = ev.run_hollow_stream(rng, spec_c, net, teach)
    Nc, _ = ref.hollow_max_claim(ev.observe(rc, 0.0, rng, eps=0.0), floors, spec_c)
    return Nc, tt["N"]


def _e3row(exp, mode, x, D, Nh, Nc, kt, kc, floors, cap):
    hard = min(cap, D / floors.phi)        # hard limit on any accepted claim (window term + count)
    return dict(exp=exp, mode=mode, tau_over_phi=round(x, 4), D_ms=round(D, 1), honest_N=Nh, hollow_N=Nc,
                hollow_hard_limit=round(hard, 2), hollow_within_limit=bool(Nc <= hard + 1e-9),
                k_sim=round(Nc / max(Nh, 1), 4), k_theory=round(kt, 4), k_count_only=round(kc, 4))


def e3(ctx):
    print("E3  hollow advantage vs tau/phi (fresh, reuse) and vs deadline (reuse)")
    rows = []
    chip = "A100-SXM"
    B, floors, eta, c, fl = tenant(ctx, chip)
    sbytes = physics.label_bytes(B)
    xfer = sbytes / config.LINK_BPS * 1e3
    grid = config.TAU_RATIO_GRID
    if ctx.quick:
        grid = grid[:: max(1, len(grid) // config.QUICK_V2["TAU_POINTS"])]
    net = ctx.net("none")
    Mr, E = config.M_BATCHES, config.E_MAX
    for x in grid:
        tc = x * floors.phi                        # teacher compute per reply, swept
        tau = tc + xfer + 2 * config.D_MIN_MS
        teach = ev.Teacher(tc)
        D = 200.0 * max(c, tau)                    # fresh: a deadline worth ~200 honest steps
        M = min(int(np.ceil(D / max(min(tau, floors.phi), 1e-6))) + 5, 4000)
        sf = ev.Spec(mode="fresh", M=M, E_max=1, D=D, label_bytes=sbytes, eps=0.0)
        Nc, Nh = _advantage(ctx, ctx.rng(f"e3f{x}"), sf, sf, floors, eta, net, teach)
        rows.append(_e3row("E3a", "fresh", x, D, Nh, Nc, th.k_fresh(tau, c, floors.phi), th.k_count_fresh(tau, c),
                           floors, M))
        Dr = 0.5 * E * Mr * c + Mr * tau           # reuse: time-limited honest tenants
        sr = ev.Spec(mode="reuse", M=Mr, E_max=E, D=Dr, label_bytes=sbytes, eps=0.0)
        Nc, Nh = _advantage(ctx, ctx.rng(f"e3r{x}"), sr, sr, floors, eta, net, teach)
        rows.append(_e3row("E3a", "reuse", x, Dr, Nh, Nc, th.k_reuse(E, Mr, Dr, c, floors.phi),
                           E * Mr / max(Nh, 1), floors, E * Mr))
    tc = 0.1 * floors.phi                          # E3b: reuse, fast labels, deadline sweep
    teach = ev.Teacher(tc)
    for fac in config.DEADLINE_FACTORS:
        Dr = fac * E * Mr * c + Mr * (tc + xfer)
        sr = ev.Spec(mode="reuse", M=Mr, E_max=E, D=Dr, label_bytes=sbytes, eps=0.0)
        Nc, Nh = _advantage(ctx, ctx.rng(f"e3b{fac}"), sr, sr, floors, eta, net, teach)
        rows.append(_e3row("E3b", "reuse", 0.1, Dr, Nh, Nc, th.k_reuse(E, Mr, Dr, c, floors.phi),
                           E * Mr / max(Nh, 1), floors, E * Mr))
    save(rows, "v2_e3_regimes.csv")
    _fig_e3(rows, eta)
    return rows


def e4(ctx):
    """Advantage per chip under reuse with the realistic teacher, as a function of how tight the deadline is:
    deadline = factor x (time an honest tenant at its measured speed needs for the whole job, label waits
    included, simulated).  factor >= 1: honest tenants finish, k = 1 (counting suffices); < 1: time-limited."""
    print("E4  advantage per chip under reuse vs deadline tightness, wired delays, E_max in (5, 50)")
    rows = []
    net = ctx.net("wired")
    for E in (config.E_MAX, 50):
        for chip in config.STUDENT_CHIPS:
            B, floors, eta, c, fl = tenant(ctx, chip)
            sbytes = physics.label_bytes(B)
            tc = teacher_compute(B)
            Mr = config.M_BATCHES
            probe = ev.Spec(mode="reuse", M=Mr, E_max=E, D=1e15, label_bytes=sbytes)
            _, tt = ev.run_honest(ctx.rng(f"e4probe{E}{chip}"), probe, floors, eta, net, ev.Teacher(tc), jfrac=0.0)
            T_full = tt["u"]                        # time to the COMMIT of the whole job (E * M steps)
            for fac in config.E4_DEADLINE_FACTORS:
                Dr = fac * T_full
                sr = ev.Spec(mode="reuse", M=Mr, E_max=E, D=Dr, label_bytes=sbytes)
                ks, hs, cs_ = [], [], []
                hard = min(E * Mr, Dr / floors.phi)
                for rep in range(ctx.reps):
                    Nc, Nh = _advantage(ctx, ctx.rng(f"e4{E}{chip}{fac}{rep}"), sr, sr, floors, eta, net,
                                        ev.Teacher(tc))
                    ks.append(Nc / max(Nh, 1)); hs.append(Nh); cs_.append(Nc)
                rows.append(dict(E_max=E, chip=chip, eta=round(eta, 4), inv_eta=round(1 / eta, 3),
                                 deadline_factor=fac, D_ms=round(Dr, 1), full_job_ms=round(T_full, 1),
                                 honest_N_mean=round(float(np.mean(hs)), 1), hollow_N_mean=round(float(np.mean(cs_)), 1),
                                 cap=E * Mr, hollow_hard_limit=round(hard, 2),
                                 hollow_within_limit=bool(max(cs_) <= hard + 1e-9),
                                 honest_D_over_c=round(Dr / c, 1), k_sim_mean=round(float(np.mean(ks)), 3),
                                 k_sim_min=round(float(np.min(ks)), 3), k_sim_max=round(float(np.max(ks)), 3),
                                 reps=ctx.reps))
    save(rows, "v2_e4_cap.csv")
    return rows


def e1_worst(ctx):
    """Worst case for soundness (audit v6): no path delay, every timestamp error pushed towards rejection (t0 and
    label times late by eps, COMMIT early by eps), no execution jitter, tenants at their measured efficiency and at
    peak (eta = 1), fast to slow teachers, every honest behaviour, three deadlines."""
    print("E1W worst-case soundness (no delay, adversarial timestamp errors, no jitter)")
    rows = []
    for chip in config.STUDENT_CHIPS:
        B, f, eta_m, c, fl = tenant(ctx, chip)
        sb = physics.label_bytes(B)
        for eta in (eta_m, 1.0):
            cc = max(f.phi / eta, f.phi + f.phi_U)
            for tc_ratio in (0.05, 0.5, 2.0, 20.0):
                tc = tc_ratio * f.phi
                for mode, beh, M, E in [("fresh", "prefetch", 60, 1), ("fresh", "serial", 60, 1),
                                        ("fresh", "microbatch", 60, 1), ("reuse", "prefetch", 20, 5),
                                        ("reuse", "microbatch", 20, 5), ("reuse", "prefetch", 20, 50)]:
                    for dfac in (0.2, 0.6, 1.5):
                        D = (dfac * (M * (tc + sb / config.LINK_BPS * 1e3) + E * M * cc) if mode == "reuse"
                             else dfac * M * (max(cc, tc) + tc))
                        spec = ev.Spec(mode=mode, M=M, E_max=E, D=D, label_bytes=sb)
                        rng = ctx.rng(f"e1w{chip}{eta}{tc_ratio}{mode}{beh}{E}{dfac}")
                        rej, ms = 0, np.inf
                        for _ in range(10):
                            rd, tt = ev.run_honest(rng, spec, f, eta, ev.Net(None), ev.Teacher(tc), behaviour=beh,
                                                   jfrac=0.0)
                            o = ev.observe(rd, tt["u"], rng, eps=0.0)
                            o["t0"] += spec.eps; o["u"] -= spec.eps
                            o["r"] = o["r"] + spec.eps; o["rbar"] = o["rbar"] + spec.eps
                            ok, d = ref.check(o, tt["N"], f, spec)
                            rej += (not ok)
                            if tt["N"]:
                                ms = min(ms, d["window_slack"], d["label_slack"])
                        rows.append(dict(chip=chip, eta=round(eta, 3), teacher_over_phi=tc_ratio, mode=mode,
                                         behaviour=beh, E_max=E, deadline_factor=dfac, rounds=10, rejections=rej,
                                         min_slack_ms=round(float(ms), 4)))
    save(rows, "v2_e1_worst.csv")
    print(f"  {sum(r['rejections'] for r in rows)} rejections in {sum(r['rounds'] for r in rows)} rounds")
    return rows


def teacher_rate(chip, scenario):
    """FLOP/s at which an honest teacher on chip runs a reply, per config.TEACHER_SCENARIOS."""
    p = config.CHIPS[chip]
    return {"kernel": p["peak16"] * config.ETA_TEACHER_TOP[chip], "bf16_06": 0.6 * p["peak16"],
            "fp8_06": 0.6 * p["peak"], "floor": p["peak"]}[scenario]


def regime_map(ctx):
    """tau/phi per teacher/student model and chip pair, derived, for each teacher-efficiency scenario.
    tau >= teacher compute (transfer and delays ignored), phi = student floor at the chip's fastest rate, both with
    every matmul counted (student output layer included).  'timing can help' iff tau/phi < 1.  B and L cancel."""
    print("MAP regime map (derived, no simulation)")
    rows = []
    for tname, NT in config.MAP_TEACHERS.items():
        for tchip in config.TEACHER_CHIPS:
            for sname, NS in config.MAP_STUDENTS.items():
                for schip in config.STUDENT_CHIPS:
                    phi_tok = 6.0 * NS / config.CHIPS[schip]["peak"]
                    row = dict(teacher=tname, teacher_chip=tchip, student=sname, student_chip=schip,
                               size_ratio=round(NT / NS, 1))
                    for sc in config.TEACHER_SCENARIOS:
                        r = (2.0 * NT / teacher_rate(tchip, sc)) / phi_tok
                        row[f"tau_over_phi_{sc}"] = round(r, 3)
                        row[f"can_help_{sc}"] = bool(r < 1)
                    rows.append(row)
    save(rows, "v2_regime_map.csv")
    for sc in config.TEACHER_SCENARIOS:
        n = sum(r[f"can_help_{sc}"] for r in rows)
        print(f"  teacher {sc:8s}: fresh-label timing can help in {n}/{len(rows)} pairs")
    return rows


def e4_teacher(ctx):
    """E4 (E_max = 50, wired) again with a faster honest teacher (60% of the BF16 peak instead of the small-batch
    kernel efficiency): does the per-chip advantage at D/T = 0.1, 0.5, 1 depend on the teacher's speed?"""
    print("E4T advantage per chip with a faster teacher (60% of BF16 peak)")
    rows = []
    net = ctx.net("wired")
    E, Mr = 50, config.M_BATCHES
    for chip in config.STUDENT_CHIPS:
        B, floors, eta, c, fl = tenant(ctx, chip)
        sbytes = physics.label_bytes(B)
        tc = 2.0 * config.TEACHER["n_matmul"] * B * config.STUDENT["seq"] / teacher_rate("H100-SXM", "bf16_06") * 1e3
        probe = ev.Spec(mode="reuse", M=Mr, E_max=E, D=1e15, label_bytes=sbytes)
        _, tt = ev.run_honest(ctx.rng(f"e4tprobe{chip}"), probe, floors, eta, net, ev.Teacher(tc), jfrac=0.0)
        T_full = tt["u"]
        for fac in (0.1, 0.5, 1.0):
            Dr = fac * T_full
            sr = ev.Spec(mode="reuse", M=Mr, E_max=E, D=Dr, label_bytes=sbytes)
            ks, hard_ok = [], True
            for rep in range(ctx.reps):
                Nc, Nh = _advantage(ctx, ctx.rng(f"e4t{chip}{fac}{rep}"), sr, sr, floors, eta, net, ev.Teacher(tc))
                ks.append(Nc / max(Nh, 1)); hard_ok &= Nc <= min(E * Mr, Dr / floors.phi) + 1e-9
            rows.append(dict(chip=chip, teacher="H100, 60% of BF16 peak", teacher_reply_ms=round(tc, 1),
                             inv_eta=round(1 / eta, 3), deadline_factor=fac, k_sim_mean=round(float(np.mean(ks)), 3),
                             hollow_within_limit=hard_ok, reps=ctx.reps))
    save(rows, "v2_e4_teacher_sens.csv")
    return rows


# ------------------------------------------------------------------------------------------------ figure
def _fig_e3(rows, eta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.7))
    for mode, col, mk in [("fresh", "C0", "o"), ("reuse", "C3", "s")]:
        rr = [r for r in rows if r["exp"] == "E3a" and r["mode"] == mode]
        x = [r["tau_over_phi"] for r in rr]
        ax[0].plot(x, [r["k_theory"] for r in rr], "-", color=col, lw=1, label=f"{mode} (theory)")
        ax[0].plot(x, [r["k_sim"] for r in rr], mk, color=col, ms=2.5, label=f"{mode} (sim.)")
    ax[0].axhline(1 / eta, color="k", ls=":", lw=0.8, label=r"$1/\eta$")
    ax[0].set_xscale("log")
    ax[0].set_xlabel(r"teacher round trip / step floor, $\tau/\varphi$")
    ax[0].set_ylabel("hollow advantage $k$")
    ax[0].legend(fontsize=5, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62))
    rb = [r for r in rows if r["exp"] == "E3b"]
    ax[1].plot(config.DEADLINE_FACTORS[: len(rb)], [r["k_theory"] for r in rb], "-", color="C3", lw=1)
    ax[1].plot(config.DEADLINE_FACTORS[: len(rb)], [r["k_sim"] for r in rb], "s", color="C3", ms=2.5)
    ax[1].axhline(1 / eta, color="k", ls=":", lw=0.8)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("deadline / time for all epochs")
    fig.tight_layout(pad=0.3)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_v2_regimes.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_v2_regimes.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  wrote figures/fig_v2_regimes.pdf")


EXPERIMENTS = dict(e1=e1, e1w=e1_worst, e1b=e1b, e3=e3, e4=e4, e4t=e4_teacher, map=regime_map)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(EXPERIMENTS))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ctx = Ctx(quick=a.quick)
    for n in a.only:
        EXPERIMENTS[n](ctx)
