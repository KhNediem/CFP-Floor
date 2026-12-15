# Passive Timing Bounds on Claimed Training Work in Federated Distillation at AI-RAN Edge Sites

Simulation code for the letter (repository: https://github.com/nedim-khalfallah/CFP-Floor)

> N. Khalfallah, R. Boussada, L. Nasraoui, and M. Guizani, "Passive Timing Bounds on Claimed Training Work in
> Federated Distillation at AI-RAN Edge Sites," submitted to *IEEE Networking Letters*, 2026.

FLOOR lets an O-RAN operator bound the training work that tenants claim in federated distillation, using only
passive network metadata: when a round starts and commits, and how many bytes of soft labels each tenant receives.
A claim is rejected if the tenant's declared accelerators could not have performed it in the observed time.

This repository contains the event-level simulator, the test, the theory used in the letter, every result file and
the scripts that draw Figs. 3 and 4. **The simulator models timing only** (computation, label traffic, commits); no model
is trained. See [`ASSUMPTIONS.md`](ASSUMPTIONS.md) for every modelling choice and where its value comes from,
and [`PROOFS.md`](PROOFS.md) for the full proofs of the propositions and the tightness bound.

## Layout

```
kdsim/
  config.py              chips, student, teacher, protocol and experiment parameters
  physics.py             floors: phi (compute), phi_U (update), teacher reply floor, label size
  events.py              honest and hollow tenants, teacher, network, watcher observations
  referee_v2.py          the test of the letter (eqs. 2-3), its exact variant (Prop. 2), the teacher check
  theory_v2.py           closed-form advantages (Sec. IV-D)
  experiments_v2.py      all experiments; run_v2.py is the entry point
  data.py, noise.py, sim.py   loaders for the measured datasets and delay paths
  s2_ablation.py         counting, timing and both on the same rounds (S2, Fig. 3)
  plot_fig_ablation.py   draws the ablation figure from results/s2_ablation*.csv (--b-only: the paper's Fig. 3)
  p3_efficiency_attack.py  infers a tenant's GPU efficiency from the watcher's record (privacy check)
  plot_fig_privacy.py    draws Fig. 4 from results/p3_attack.csv and results/p4_s2_summary.csv
  plot_fig_v2_regimes.py draws the teacher-regime figure of the supplementary (formerly Fig. 3)
  plot_fig_gain.py       draws the former Fig. 4 from results/v2_e4_cap.csv (superseded by Fig. 3)
  tests/test_v2.py       28 unit tests (no dataset needed)
  results/               the CSV files behind every number of the letter
  figures/               Fig. 3 and the supplementary figure
datasets/                measured inputs (not redistributed; see DATA.md)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd kdsim
python -m pytest -q tests/test_v2.py                    # 28 tests, no data needed
python plot_fig_ablation.py --b-only && python plot_fig_privacy.py   # redraw Figs. 3 and 4 from the shipped results
python plot_fig_v2_regimes.py                           # redraw the supplementary teacher-regime figure
```

To re-run the experiments, first get the datasets (see [`DATA.md`](DATA.md)), then:

```bash
python ../scripts/fetch_data.py                         # Lambda CSVs + checksum check of all inputs
python run_v2.py --quick                                # under a minute, smaller sample
python run_v2.py                                        # full run, about 5 min on a laptop CPU
python run_v2.py --only e3 map                          # selected experiments
```

Runs are deterministic: every random stream is seeded from the experiment tag, and a full re-run reproduces the
files in `results/` byte for byte.

## Where each result of the letter comes from

| Letter | Experiment | Result file |
|---|---|---|
| Table III: rounds, alarms, margins | `e1` | `results/v2_e1_soundness.csv` |
| Fig. 3 and Sec. V: counting, timing and both | `s2_ablation.py` | `results/s2_ablation.csv`, `results/s2_ablation_summary.csv` |
| Advantage k vs deadline (same seeds as Fig. 3) | `e4` | `results/v2_e4_cap.csv` |
| Worst-case soundness (5,760 rounds) | `e1w` | `results/v2_e1_worst.csv` |
| Broken assumptions | `e1b` | `results/v2_e1b_violations.csv` |
| Supplementary: over-claim vs teacher reply time | `e3` | `results/v2_e3_regimes.csv` |
| Teacher/student pairs where timing helps (ticks in that figure) | `map` | `results/v2_regime_map.csv` |
| H100 with a faster teacher | `e4t` | `results/v2_e4_teacher_sens.csv` |

[`EXPERIMENTS.md`](EXPERIMENTS.md) describes the design of each experiment and the history of the audits.

## Citation

If you use this code, please cite the letter (see [`CITATION.cff`](CITATION.cff)).

## License

Code: MIT (see [`LICENSE`](LICENSE)). The datasets belong to their authors and keep their own licences
(see [`DATA.md`](DATA.md)).
