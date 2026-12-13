"""S5: fixed-margin curve (illustration only, not a comparison with the state of the art).

A simpler operator could skip the physical floor and accept any claim up to a fixed margin c over what a tenant at
the benchmark efficiency eta_b (Lambda, Table I) would compute in the round:
        margin test:  N <= E_max * M_hat   and   N <= c * eta_b * (u - t0) / phi
(the same count as our test; c = 1/eta_b gives our window check). A larger c lets more honest tenants through, a
smaller c caps a tenant doing no work more tightly. The margin test is only as good as the operator's knowledge of how
fast honest tenants really are, so false alarms are measured on two populations of honest tenants:
  narrow  efficiency log-uniform within a factor 2 of the benchmark, [eta_b/2, 2 eta_b] (capped at 1)
  wide    efficiency log-uniform from eta_b/2 up to the peak, [eta_b/2, 1]
Over-claim k(c) of a tenant doing no work: on the S2 rounds (label reuse, E_max = 50, measured teacher, D = T/10,
same seeds), claim min(E_max M_hat(D), floor(c eta_b D / phi)) over the honest steps. Our test: k of S2, and no false
alarm in either population (Proposition 1; checked here too).

Usage:  python s5_margin.py [honest_rounds] [workers]   writes results/s5_margin.csv and figures/fig_s5_margin.png
"""

import math
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config
import events as ev
import experiments_v2 as ex
import physics
import referee_v2 as ref
import s2_ablation as s2

FAC, E = 0.1, 50
POPS = {"narrow": (0.5, 2.0), "wide": (0.5, None)}


def honest(args):
    chip, pop, n = args
    ctx = ex.Ctx()
    B, floors, eta_b, c_b, fl = ex.tenant(ctx, chip)
    tc = s2.teacher_ms(B, "measured")
    D = FAC * s2.full_job_time(ctx, chip, E, "measured")
    spec = ev.Spec(mode="reuse", M=config.M_BATCHES, E_max=E, D=D, label_bytes=physics.label_bytes(B))
    lo, hi = POPS[pop]
    lo, hi = lo * eta_b, 1.0 if hi is None else min(1.0, hi * eta_b)
    rng = ctx.rng(f"s5{chip}{pop}")
    out = []
    for _ in range(n):
        eta = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        rd, tt = ev.run_honest(rng, spec, floors, eta, ctx.net("wired"), ev.Teacher(tc))
        if tt["N"] < 1:
            continue
        obs = ev.observe(rd, tt["u"], rng)
        ok, det = ref.check(obs, tt["N"], floors, spec)
        # smallest margin c at which the margin test accepts this round (count passes for honest tenants)
        c_need = tt["N"] * floors.phi / (eta_b * (obs["u"] - obs["t0"] - 2 * spec.d_min + 2 * spec.eps))
        out.append(dict(chip=chip, pop=pop, eta=eta, N=tt["N"], our_test_ok=ok, count_ok=det["count_ok"], c_need=c_need))
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t = time.time()
    with Pool(w) as p:
        hon = pd.DataFrame([r for rs in p.map(honest, [(ch, pop, n) for ch in config.STUDENT_CHIPS for pop in POPS])
                            for r in rs])
    s = pd.read_csv(ex.RES / "s2_ablation.csv")
    s = s[(s.E_max == E) & (s.teacher == "measured") & (s.D_over_T == FAC)]
    rows = []
    for chip in config.STUDENT_CHIPS:
        g = s[s.chip == chip]
        eta_b = 1 / g.inv_eta.iloc[0]
        cs = np.unique(np.concatenate([np.linspace(0.5, 1.2 / eta_b, 120), [1 / eta_b]]))
        for c in cs:
            k = float(np.mean(np.minimum(g.N_count, np.floor(c * eta_b * g.D_ms / g.phi_ms + 1e-9)) / g.honest_N.clip(lower=1)))
            row = dict(chip=chip, c=round(float(c), 4), c_times_eta=round(float(c * eta_b), 4), k_margin=round(k, 4),
                       k_our_test=round(float(g.k_both.mean()), 4))
            for pop in POPS:
                h = hon[(hon.chip == chip) & (hon["pop"] == pop)]
                row[f"false_alarms_{pop}"] = round(float(np.mean(h.c_need > c + 1e-12)), 4)
                row[f"our_false_alarms_{pop}"] = int((~h.our_test_ok).sum())
                row[f"c_zero_fa_{pop}"] = round(float(h.c_need.max()), 4)
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(ex.RES / "s5_margin.csv", index=False)
    plot(out)
    for chip in config.STUDENT_CHIPS:
        o = out[out.chip == chip]
        msg = [f"{chip}: our test k={o.k_our_test.iloc[0]:.2f} (false alarms {o.our_false_alarms_narrow.iloc[0]}+{o.our_false_alarms_wide.iloc[0]})"]
        for pop in POPS:
            cz = o[f"c_zero_fa_{pop}"].iloc[0]
            kz = o[o.c >= cz - 1e-9].k_margin.min() if (o.c >= cz - 1e-9).any() else float("nan")
            msg.append(f"{pop}: zero false alarms from c={cz:.2f} (c*eta={cz / o.c.iloc[0] * o.c_times_eta.iloc[0]:.2f}), k={kz:.2f}")
        print("; ".join(msg))
    print(f"honest rounds {len(hon)}, time {time.time() - t:.0f}s")


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.0), sharey=True)
    names = {"RTX4090": "RTX 4090", "A10": "A10", "A100-SXM": "A100", "H100-SXM": "H100"}
    for ax, chip in zip(axes, config.STUDENT_CHIPS):
        o = out[out.chip == chip].sort_values("c")
        ax.plot(o.k_margin, 100 * o.false_alarms_narrow, "-", color="C1", lw=1, label="margin test, honest within 2x of benchmark")
        ax.plot(o.k_margin, 100 * o.false_alarms_wide, "-", color="C3", lw=1, label="margin test, honest up to peak")
        ax.plot([o.k_our_test.iloc[0]], [0], "o", color="C0", ms=4, label="our test (no false alarm)")
        ax.set_title(names[chip], fontsize=7, pad=2)
    axes[0].set_ylabel("honest rounds rejected (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.06))
    fig.supxlabel("over-claim $k$ of a tenant doing no work ($E_{\\max}=50$, $D=T/10$)", fontsize=7, y=0.02)
    fig.tight_layout(pad=0.3, rect=(0, 0.04, 1, 0.93))
    fig.savefig(ex.HERE / "figures" / "fig_s5_margin.png", dpi=300, bbox_inches="tight")
    fig.savefig(ex.HERE / "figures" / "fig_s5_margin.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
