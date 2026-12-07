"""Redraws Fig. 3 (fig_v2_regimes.pdf/png) from results/v2_e3_regimes.csv, without re-running the simulation.
Usage:  python plot_fig_v2_regimes.py      (run from the kdsim folder; writes to figures/)"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
import experiments_v2 as ex

HERE = Path(__file__).resolve().parent
rows = pd.read_csv(HERE / "results" / "v2_e3_regimes.csv")
eta = ex.Ctx().eta()["A100-SXM"]["eta"]       # Fig. 3 uses the A100 tenant

plt.rcParams.update({"font.size": 7, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42})
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.7))
for mode, col, mk in [("fresh", "C0", "o"), ("reuse", "C3", "s")]:
    rr = rows[(rows.exp == "E3a") & (rows["mode"] == mode)]
    ax[0].plot(rr.tau_over_phi, rr.k_theory, "-", color=col, lw=1, label=f"{mode} (theory)")
    ax[0].plot(rr.tau_over_phi, rr.k_sim, mk, color=col, ms=2.5, label=f"{mode} (sim.)")
ax[0].axhline(1 / eta, color="k", ls=":", lw=0.8, label=r"$1/\eta$")
ax[0].set_xscale("log")
ax[0].set_xlabel(r"teacher round trip / step floor, $\tau/\varphi$")
ax[0].set_ylabel("hollow advantage $k$")
ax[0].legend(fontsize=5, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62))
rb = rows[rows.exp == "E3b"]
x = list(config.DEADLINE_FACTORS[: len(rb)])
ax[1].plot(x, rb.k_theory, "-", color="C3", lw=1)
ax[1].plot(x, rb.k_sim, "s", color="C3", ms=2.5)
ax[1].axhline(1 / eta, color="k", ls=":", lw=0.8)
ax[1].set_xscale("log")
ax[1].set_xlabel("deadline / time for all epochs")
fig.tight_layout(pad=0.3)
(HERE / "figures").mkdir(exist_ok=True)
fig.savefig(HERE / "figures" / "fig_v2_regimes.pdf", bbox_inches="tight")
fig.savefig(HERE / "figures" / "fig_v2_regimes.png", dpi=300, bbox_inches="tight")
print("wrote figures/fig_v2_regimes.pdf and .png")
