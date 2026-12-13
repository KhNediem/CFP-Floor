"""Redraws the supplementary teacher-regime figure, formerly Fig. 3 of the paper (fig_v2_regimes.pdf/png): over-claim factor k vs. teacher reply time for an A100 tenant,
theory (lines) and simulation (markers), with ticks marking the 64 teacher/student/GPU setups of the regime map.
Reads results/v2_e3_regimes.csv (experiment E3a) and results/v2_regime_map.csv; no simulation, no dataset.
Usage:  python plot_fig_v2_regimes.py      (run from the kdsim folder; writes to figures/)"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
rows = pd.read_csv(HERE / "results" / "v2_e3_regimes.csv")
setups = pd.read_csv(HERE / "results" / "v2_regime_map.csv")

plt.rcParams.update({"font.size": 7, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.5, 1.6))
ax.axvspan(1e-2, 1, color="C2", alpha=0.08, lw=0)                        # teacher faster than a step
for mode, name, col, mk in [("fresh", "without label reuse", "C0", "o"), ("reuse", "with label reuse", "C3", "s")]:
    rr = rows[(rows.exp == "E3a") & (rows["mode"] == mode)]
    ax.plot(rr.tau_over_phi, rr.k_theory, "-", color=col, lw=1)          # theory
    ax.plot(rr.tau_over_phi, rr.k_sim, mk, color=col, ms=2.3, label=name)  # simulation
# where real setups sit: reply time over step floor at measured kernel efficiency, 64 combinations
ax.plot(setups.tau_over_phi_kernel, [0.62] * len(setups), "|", color="0.25", ms=6, mew=0.6)
ax.text(30, 0.78, "64 real teacher/student/GPU setups", fontsize=5.5, ha="center", color="0.25")
ax.text(0.1, 2.75, "teacher faster than\na step ($\\tau<\\varphi$)", fontsize=5.5, ha="center", color="C2")
ax.set_xscale("log")
ax.set_xlim(1e-2, 3e3)
ax.set_ylim(0.45, 3.9)
ax.set_xlabel(r"teacher reply time / student step floor, $\tau/\varphi$")
ax.set_ylabel("over-claim factor $k$")
ax.legend(fontsize=5.5, frameon=False, loc="upper right", handlelength=1.2)
fig.tight_layout(pad=0.3)
(HERE / "figures").mkdir(exist_ok=True)
fig.savefig(HERE / "figures" / "fig_v2_regimes.pdf", bbox_inches="tight")
fig.savefig(HERE / "figures" / "fig_v2_regimes.png", dpi=300, bbox_inches="tight")
print("wrote figures/fig_v2_regimes.pdf and .png")
