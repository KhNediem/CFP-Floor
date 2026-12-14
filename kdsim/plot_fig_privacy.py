"""Draws the privacy trade-off figure (fig_privacy.pdf/png): for each rounding step Delta of the watcher's record,
  x: extra over-claim of a tenant doing no work (k at Delta minus k on the exact record; mean over the four GPUs,
     label reuse with E_max = 50, measured teacher, D = T/10; results/p4_s2_summary.csv from p4_coarsening.py)
  y: the efficiency attacker's bucket accuracy minus the majority-bucket baseline, in percentage points
     (mean over 5 seeds with a 95 % t-interval; results/p3_attack.csv from p3_efficiency_attack.py).
Runs no simulation.  Usage:  python plot_fig_privacy.py   (run from the kdsim folder; writes to figures/)"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
att = pd.read_csv(HERE / "results" / "p3_attack.csv")
att["adv"] = 100 * (att.acc_attacker - att.acc_baseline)
p4 = pd.read_csv(HERE / "results" / "p4_s2_summary.csv")
p4 = p4[(p4.E_max == 50) & (p4.teacher == "measured") & (p4.D_over_T == 0.1)]

DELTAS = [(0.0, "k_full", "exact"), (10.0, "k_10ms", "10 ms"), (100.0, "k_100ms", "100 ms"),
          (1000.0, "k_1000ms", "1 s"), (10000.0, "k_10000ms", "10 s")]

plt.rcParams.update({"font.size": 7, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.5, 1.28))
xs, ys = [], []
for dl, col, lab in DELTAS:
    v = att[att.delta_ms == dl].adv.to_numpy()
    m = v.mean()
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    x = float((p4[col] - p4["k_full"]).mean())
    xs.append(x), ys.append(m)
    ax.errorbar(x, m, yerr=h, fmt="o", color="C0", ms=3.5, capsize=2, lw=0.8)
    txt = {"100 ms": ("exact record, $\\Delta$ = 10 ms, 100 ms", (8, 4), "left"), "1 s": ("$\\Delta$ = 1 s", (7, -9), "left"),
           "10 s": ("$\\Delta$ = 10 s", (-8, 5), "right")}.get(lab)
    if txt:
        ax.annotate(txt[0], (x, m), textcoords="offset points", xytext=txt[1], fontsize=6, ha=txt[2])
ax.plot(xs, ys, color="C0", lw=0.6, alpha=0.5)
ax.set_xlabel("extra over-claim allowed (steps per honest step)")
ax.set_ylabel("attacker gain (pp)")
ax.set_xlim(-0.05, 0.95)
ax.set_ylim(30, 60)
fig.tight_layout(pad=0.3)
out = HERE / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "fig_privacy.pdf")
fig.savefig(out / "fig_privacy.png", dpi=200)
print("x (extra k):", [round(x, 3) for x in xs])
print("y (gain pp):", [round(y, 1) for y in ys])
