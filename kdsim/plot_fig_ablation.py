"""Draws the S2 figure (fig_ablation.pdf/png), which replaces the former Figs. 3 and 4 of the paper: over-claim
factor k of a tenant doing no work under label reuse (E_max = 50, wired delays), allowed by
  counting all labels of the round (no timestamps)   E_max * M / N_h
  counting the labels that passed before COMMIT       E_max * M_hat(D) / N_h
  timing alone                                         floor(D / phi) / N_h
  our test                                             referee_v2.hollow_max_claim / N_h
(a) A100 against D/T (lines: theory, eq. 6 and the single tests with N_h = min(E M, D/c); markers: simulation, mean of
    the rounds with a 95 % t-interval);  (b) D/T = 0.1, the four GPUs; diamonds: our test with a teacher at 60 % of
    its BF16 peak; ticks: 1/eta.
Reads results/s2_ablation.csv and results/s2_ablation_summary.csv (python s2_ablation.py), runs no simulation.
Usage:  python plot_fig_ablation.py      (run from the kdsim folder; writes to figures/)"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
r = pd.read_csv(HERE / "results" / "s2_ablation.csv")
r["k_all"] = r.E_max * 20 / r.honest_N.clip(lower=1)
M = 20


def mean_ci(v):
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return v.mean(), h


plt.rcParams.update({"font.size": 7, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42})
TESTS = [("k_all", "count, all labels", "0.62", "s"), ("k_count", "count, labels before COMMIT", "0.35", "v"),
         ("k_time", "timing only", "C1", "^"), ("k_both", "our test", "C0", "o")]

import sys
B_ONLY = "--b-only" in sys.argv          # the paper's Fig. 3: panel (b) alone (fig_ablation_b.pdf)
if B_ONLY:
    fig, b = plt.subplots(figsize=(3.5, 1.5))
else:
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.5, 2.72), gridspec_kw=dict(height_ratios=[1.0, 1.0], hspace=0.75))

if not B_ONLY:
    # (a) A100, E_max = 50, measured teacher, against D/T
    s = r[(r.chip == "A100-SXM") & (r.E_max == 50) & (r.teacher == "measured")]
    T, phi, c = s.T_ms.iloc[0], s.phi_ms.iloc[0], s.c_ms.iloc[0]
    x = np.linspace(0.08, 1.05, 200)
    D = x * T
    Nh = np.minimum(50 * M, D / c)
    a.plot(x, 50 * M / Nh, "-", color="0.62", lw=1)
    a.plot(x, (D / phi) / Nh, "-", color="C1", lw=1)
    a.plot(x, np.minimum(50 * M, D / phi) / Nh, "-", color="C0", lw=1)
    for key, lab, col, mk in TESTS:
        g = s.groupby("D_over_T")[key].apply(list)
        m = [mean_ci(v) for v in g.values]
        a.errorbar(g.index, [u for u, _ in m], yerr=[h for _, h in m], fmt=mk, color=col, ms=2.6, lw=0.8, capsize=1.2,
                   label=lab, ls=":" if key == "k_count" else "none")
    a.set_xlabel("deadline / time an honest tenant needs, $D/T$")
    a.set_ylabel("over-claim $k$")
    a.set_ylim(0, 12.5)
    a.set_title("(a) A100 tenant", fontsize=7, pad=2)

# (b) D/T = 0.1, four GPUs; only our test is labelled (under the GPU name), 1/eta is a tick on our test's bar
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
gpus = [("RTX4090", "RTX 4090"), ("A10", "A10"), ("A100-SXM", "A100"), ("H100-SXM", "H100")]
w = 0.2
ticklabels = []
for i, (chip, name) in enumerate(gpus):
    g = r[(r.chip == chip) & (r.E_max == 50) & (r.D_over_T == 0.1)]
    gm = g[g.teacher == "measured"]
    for j, (key, lab, col, mk) in enumerate(TESTS):
        m, h = mean_ci(gm[key])
        xx = i + (j - 1.5) * w
        b.bar(xx, m, w * 0.92, color=col, yerr=h, error_kw=dict(lw=0.5, capsize=0.8), zorder=2)
        if key == "k_both":
            ours = m
    fm, _ = mean_ci(g[g.teacher == "fast"]["k_both"])
    b.plot(i + 1.5 * w, fm, "D", color="k", ms=2.6, mfc="white", mew=0.7, zorder=4)
    inv = gm.inv_eta.iloc[0]
    b.plot([i + 1.5 * w - 0.55 * w, i + 1.5 * w + 0.55 * w], [inv, inv], color="k", lw=1.3, zorder=5,
           solid_capstyle="butt")
    ticklabels.append(f"{name}\nours {ours:.1f}" + r"$\times$")
b.set_xticks(range(4))
b.set_xticklabels(ticklabels, fontsize=6.3)
b.set_ylabel("over-claim $k$")
b.set_ylim(0, 17)
b.set_yticks([0, 5, 10, 15])
if not B_ONLY:
    b.set_title("(b) $D/T=0.1$", fontsize=7, pad=2)
handles = [Patch(color=col, label=lab) for key, lab, col, mk in TESTS] + [
    Line2D([0], [0], marker="D", color="k", mfc="white", mew=0.7, ms=3, ls="none", label="our test, faster teacher"),
    Line2D([0], [0], color="k", lw=1.3, label=r"$1/\eta$ (tick on our test)")]
fig.legend(handles=handles, fontsize=5.6, frameon=False, ncol=3, loc="lower center",
           bbox_to_anchor=(0.53, 0.83 if B_ONLY else 0.885), handletextpad=0.4, columnspacing=0.9)
b.grid(axis="x", visible=False)

fig.subplots_adjust(top=0.80 if B_ONLY else 0.84)
out = HERE.parent / "figures" if (HERE.parent / "figures").exists() else HERE / "figures"
out.mkdir(parents=True, exist_ok=True)
name = "fig_ablation_b" if B_ONLY else "fig_ablation"
fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
print("wrote", out / f"{name}.pdf")
