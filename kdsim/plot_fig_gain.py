"""Draws Fig. 4 (fig_gain.pdf/png): over-claim factor k of a hollow tenant at D/T = 0.1, E_max = 50,
counting labels only vs. our test, from results/v2_e4_cap.csv, without re-running the simulation.
Usage:  python plot_fig_gain.py      (run from the kdsim folder; writes to figures/; needs no dataset)"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
c = pd.read_csv(HERE / "results" / "v2_e4_cap.csv")
r = c[(c.E_max == 50) & (c.deadline_factor == 0.1)].set_index("chip")
gpus = [("RTX4090", "RTX 4090"), ("A10", "A10"), ("A100-SXM", "A100"), ("H100-SXM", "H100")]

plt.rcParams.update({"font.size": 7, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.5, 1.35))
w = 0.36
for i, (key, name) in enumerate(gpus):
    g = r.loc[key]
    count_only = g.cap / g.honest_N_mean          # counting labels only: the hollow tenant claims the whole cap
    ours = g.k_sim_mean                            # our test
    ax.bar(i - w / 2, count_only, w, color="0.72", label="counting labels only" if i == 0 else None)
    ax.bar(i + w / 2, ours, w, color="C0", label="our test" if i == 0 else None)
    ax.text(i - w / 2, count_only + 0.25, f"{count_only:.1f}", ha="center", fontsize=6)
    y = ours + 0.25 if g.inv_eta > ours + 1.2 else g.inv_eta + 0.3   # keep the label clear of the bound tick
    ax.text(i + w / 2, y, f"{ours:.1f}", ha="center", fontsize=6)
    ax.plot([i, i + w], [g.inv_eta, g.inv_eta], "k-", lw=1.1)   # bound 1/eta of our test
ax.set_xticks(np.arange(len(gpus)), [n for _, n in gpus])
ax.set_ylabel("over-claim factor $k$\n(× honest work)")
ax.set_ylim(0, 14)
ax.grid(axis="x", visible=False)
ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.17), handlelength=1.2)
fig.tight_layout(pad=0.3)
(HERE / "figures").mkdir(exist_ok=True)
fig.savefig(HERE / "figures" / "fig_gain.pdf", bbox_inches="tight")
fig.savefig(HERE / "figures" / "fig_gain.png", dpi=300, bbox_inches="tight")
print("wrote figures/fig_gain.pdf and .png")
