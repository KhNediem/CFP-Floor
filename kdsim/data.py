"""Loaders that turn the downloaded datasets into simulator inputs.

  lambda_eta()        eta of a student training step per chip, from Lambda's measured training throughput
  path_delays(name)   per-exchange path delays (down, up) in ms, for calibration and for operation
  fedscale_steps()    per-sample compute latency of real phones (FedScale / AI Benchmark)
  azure_arrivals()    request inter-arrival times and sizes of a real LLM service (Azure 2023)
"""

import gzip
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import config
import physics
from noise import load_delay_segments_ms, load_wan_segments_ms, load_irtt_json_segments_ms

HERE = Path(__file__).resolve().parent
DS = HERE.parent / "datasets"


# ---------------------------------------------------------------- eta of training steps (Lambda)
def lambda_eta(model_col="bert_base_squad", precision="fp16"):
    """{chip: dict(eta, throughput, batch, c_ms, f_ms, runs, eta_runs)}.  Single-GPU rows only.
    For chips with repeated runs on identical machines (H100 in the v2 file), eta_runs lists every run."""
    lam = DS / "lambda_gpu_benchmarks"
    thr = pd.read_csv(lam / f"pytorch-train-throughput-{precision}.csv")
    bs = pd.read_csv(lam / f"pytorch-train-bs-{precision}.csv")
    v2 = pd.read_csv(lam / f"pytorch-train-throughput-v2-{precision}.csv")
    v2 = v2.rename(columns={v2.columns[0]: "name"})
    out = {}
    for chip, spec in config.CHIPS.items():
        row = thr[thr["name_gpu"] == spec["lambda_row"]]
        brow = bs[bs["name_gpu"] == spec["lambda_row"]]
        if row.empty or brow.empty:
            raise KeyError(f"no Lambda row for {chip}")
        t = float(row[model_col].iloc[0])
        b = float(brow[model_col].iloc[0])
        eta = physics.eta_from_throughput(chip, t, b)
        runs = [eta]
        if chip == "H100-SXM":   # repeated single-GPU runs on identical H100 SXM machines (v2 benchmark)
            sel = v2[v2["name"].str.contains("_1xH100_80GB_SXM5_", regex=False)]
            runs = [physics.eta_from_throughput(chip, float(x), b) for x in sel[model_col] if x > 0] or runs
        out[chip] = dict(eta=eta, throughput=t, batch=b, c_ms=b / t * 1e3,
                         f_ms=physics.student_floor_ms(chip, b), runs=len(runs), eta_runs=np.array(runs))
    return out


# ---------------------------------------------------------------- path delays
# Each path gives two pools of one-way delays (ms): "down" (watcher -> machine) and "up" (machine -> watcher),
# one pool for CALIBRATION (what the rApp measured earlier) and one for OPERATION (another recording).
PATHS = {
    # wired: PTP-over-WAN live 300 km link, minus its own minimum (only the jitter is kept): a pessimistic
    # stand-in for the metres of cable between a site switch and a server.
    "wired": dict(cal=("wan", "2024062*.csv"), op=("wan", "2024070*.csv")),
    # commercial 5G (DETERMINISTIC6G COTS5G): uplink and downlink sessions
    "cots5g": dict(cal=("cots", "s1-UL", "s10-DL"), op=("cots", "s20-UL", "s19-DL")),
    # open-source 5G (OAI, D4.3): uplink only; used for both directions [assumed]
    "oai5g": dict(cal=("d43", 1), op=("d43", 14)),
}
_CACHE = {}


def _segments(kind, *args):
    key = (kind,) + args
    if key in _CACHE:
        return _CACHE[key]
    if kind == "wan":
        segs = load_wan_segments_ms(str(DS / "ptp_wan" / "roa" / "delay" / args[0]))
        lo = min(float(np.min(s)) for s in segs)
        segs = [s - lo for s in segs]
    elif kind == "cots":
        segs = load_delay_segments_ms(str(DS / "cots5g" / args[0] / "*.parquet"))
    elif kind == "d43":
        segs = load_irtt_json_segments_ms(str(DS / "oai5g_d43" / "measurements" / str(args[0]) / "upf" / "meas.json.gz"))
    else:
        raise ValueError(kind)
    segs = [s[np.isfinite(s)] for s in segs if s.size]
    _CACHE[key] = segs
    return segs


def path_delays(name, role):
    """(down_segments, up_segments) for path name and role 'cal' or 'op'."""
    if name not in PATHS:
        raise KeyError(name)
    spec = PATHS[name][role]
    if spec[0] == "wan":
        s = _segments("wan", spec[1])
        return s, s
    if spec[0] == "cots":
        return _segments("cots", spec[2]), _segments("cots", spec[1])   # down = DL, up = UL
    if spec[0] == "d43":
        s = _segments("d43", spec[1])
        return s, s
    raise ValueError(spec)


# ---------------------------------------------------------------- phones (FedScale)
def fedscale_compute_ms():
    """Per-sample compute latency (ms) of 500k real mobile clients (AI Benchmark via FedScale)."""
    with gzip.open(DS / "fedscale_device_traces" / "client_device_capacity.gz", "rb") as fh:
        d = pickle.load(fh)
    c = np.array([float(v["computation"]) for v in d.values()])
    return c[np.isfinite(c) & (c > 0)]


# ---------------------------------------------------------------- LLM service load (Azure 2023)
def azure_arrivals(service="conv"):
    """(inter-arrival seconds, context tokens) of one Azure LLM service, in time order."""
    d = pd.read_csv(DS / "azure_llm_2023" / f"AzureLLMInferenceTrace_{service}.csv")
    t = pd.to_datetime(d["TIMESTAMP"]).astype("int64").to_numpy() / 1e9
    order = np.argsort(t, kind="stable")
    t = t[order]
    gaps = np.diff(t)
    tok = d["ContextTokens"].to_numpy(dtype=float)[order][1:]
    keep = gaps >= 0
    return gaps[keep], tok[keep]
