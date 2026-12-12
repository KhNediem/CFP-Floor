# Datasets

The experiments read three public datasets from `datasets/` (next to `kdsim/`). They are not redistributed here:
download them from their sources, place the files as shown, and run `python scripts/fetch_data.py`, which downloads
the Lambda files automatically and checks every input against [`datasets/SHA256SUMS`](datasets/SHA256SUMS).

The unit tests and the two plotting scripts (`plot_fig_v2_regimes.py`, `plot_fig_gain.py`) need no dataset.

| Folder | What it is | Used for | Source | Licence |
|---|---|---|---|---|
| `datasets/lambda_gpu_benchmarks/` | Lambda PyTorch training throughput and batch sizes (FP16): `pytorch-train-throughput-fp16.csv`, `pytorch-train-bs-fp16.csv`, `pytorch-train-throughput-v2-fp16.csv` | honest step time and efficiency eta of the BERT-base student on each chip | https://github.com/lambdal/deeplearning-benchmark (folder `pytorch/`); downloaded by `scripts/fetch_data.py`; the v2 file must exist but its content does not affect any result of the letter | no licence file in the repository: cite it, do not redistribute |
| `datasets/ptp_wan/roa/delay/` | one-way delays of a 300 km PTP-over-WAN link, 24 h files; the simulator uses `2024070*.csv` (3 files) and keeps only the jitter | the "wired" delay path | V. Vazquez et al., Zenodo, doi:10.5281/zenodo.16794348 | see the Zenodo record |
| `datasets/cots5g/s20-UL/`, `datasets/cots5g/s19-DL/` | DETERMINISTIC6G commercial 5G one-way delays (irtt), sessions 20 (uplink) and 19 (downlink), parquet files | the "cots5g" delay path | DETERMINISTIC6G, "COTS 5G latency measurements," Zenodo, doi:10.5281/zenodo.10390211 (`COTS5G measurements.zip`, 541 MB) | CC BY 4.0 |

Manual steps for the two Zenodo datasets:

1. Download the archive from the Zenodo record.
2. Extract it and copy the folders listed above to the same paths under `datasets/`
   (only the listed sessions and files are needed).
3. Run `python scripts/fetch_data.py`; it reports any missing or modified file.

Files of other sessions or dates may sit in the same folders; the simulator only reads the ones listed in
`kdsim/data.py` (`PATHS`, role `"op"`).
