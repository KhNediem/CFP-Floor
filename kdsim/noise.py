"""Measurement-error models: the epsilon in  t = c + J + Q + epsilon.

Every model has  .sample(rng, shape) -> ndarray of milliseconds.  epsilon CAN BE NEGATIVE.

  ZeroNoise          no error (used for exact checks)
  ParametricNoise    symmetric Laplace or Student-t(3); the "wired cable" case, scale is a CHOSEN number
  EmpiricalOWD       built from real 5G one-way-delay samples (DETERMINISTIC6G COTS5G)
        mode "two": eps = d_a - d_b  (entering and leaving packet each cross a radio path)  -> pessimistic
        mode "one": eps = d - median(d)  (one radio segment; the rest is a constant removed by calibration)
        Block resampling: for a 2-D shape (windows, K) each window gets a CONTIGUOUS run of K real delays
        from one file, so the correlation between consecutive packets is kept.  A 1-D shape draws independently.
  Scaled             multiplies another model by a constant (noise axis, stress runs)
  (load_wan_segments_ms gives wired delays from the PTP-over-WAN dataset, and load_irtt_json_segments_ms
   the open-source 5G (OpenAirInterface) delays; both are usable with EmpiricalOWD)
  Offset             adds a constant clock offset (ms).  0 = both timestamps taken by the same O-RAN node.
                     Negative = times read too short (risk of false alarms); positive = cheats look slower.
"""

import glob
import numpy as np


class ZeroNoise:
    name = "zero"

    def sample(self, rng, shape):
        return np.zeros(shape)


class ParametricNoise:
    def __init__(self, scale_ms, kind="laplace"):
        if scale_ms < 0:
            raise ValueError("scale_ms must be >= 0")
        if kind not in ("laplace", "t3"):
            raise ValueError("kind must be 'laplace' or 't3'")
        self.scale = float(scale_ms)
        self.kind = kind
        self.name = f"wired_{kind}_{scale_ms:g}"

    def sample(self, rng, shape):
        if self.kind == "laplace":
            return rng.laplace(0.0, self.scale, shape)
        return self.scale * rng.standard_t(3, shape)


class EmpiricalOWD:
    """segments: one array of delays (ms) per file, in packet order."""

    def __init__(self, segments, mode, label="5g", block=True):
        if isinstance(segments, np.ndarray):
            segments = [segments]
        segs = []
        for s in segments:
            s = np.asarray(s, dtype=float)
            s = s[np.isfinite(s)]
            if s.size:
                segs.append(s)
        if sum(s.size for s in segs) < 1000:
            raise ValueError("too few delay samples")
        if mode not in ("one", "two"):
            raise ValueError("mode must be 'one' or 'two'")
        self.segs = segs
        self.d = np.concatenate(segs)
        self.offsets = np.cumsum([0] + [s.size for s in segs[:-1]])
        self.mode = mode
        self.block = block
        self.median = float(np.median(self.d))
        self.name = f"{label}_{mode}seg"
        self._starts = {}

    def _valid_starts(self, K):
        """All start indices in self.d whose run of K stays inside one file."""
        if K not in self._starts:
            parts = [np.arange(o, o + s.size - K + 1) for o, s in zip(self.offsets, self.segs) if s.size >= K]
            if not parts:
                raise ValueError(f"no file has {K} consecutive samples")
            self._starts[K] = np.concatenate(parts)
        return self._starts[K]

    def _draw(self, rng, shape):
        if self.block and len(shape) == 2:
            n, K = shape
            starts = self._valid_starts(K)
            s0 = starts[rng.integers(0, starts.size, n)]
            return self.d[s0[:, None] + np.arange(K)[None, :]]
        n = int(np.prod(shape))
        return self.d[rng.integers(0, self.d.size, n)].reshape(shape)

    def sample(self, rng, shape):
        a = self._draw(rng, shape)
        if self.mode == "one":
            return a - self.median
        return a - self._draw(rng, shape)


class Scaled:
    def __init__(self, base, factor):
        self.base = base
        self.factor = float(factor)
        self.name = f"{base.name}_x{factor:g}"

    def sample(self, rng, shape):
        return self.factor * self.base.sample(rng, shape)


class Offset:
    def __init__(self, base, offset_ms):
        self.base = base
        self.offset = float(offset_ms)
        self.name = base.name if offset_ms == 0 else f"{base.name}_off{offset_ms:+g}"

    def sample(self, rng, shape):
        return self.base.sample(rng, shape) + self.offset


def load_delay_segments_ms(pattern, max_files=None):
    """One array of one-way delays (ms) per parquet file matching pattern. Uses 'delay.send' (ns)."""
    import pandas as pd  # imported here so the other modules work without pandas

    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no parquet files match: {pattern}")
    segs = []
    for f in files[:max_files]:
        col = pd.read_parquet(f, columns=["delay.send"])["delay.send"].to_numpy(dtype=float) * 1e-6
        segs.append(col[np.isfinite(col)])
    return segs


def load_wan_segments_ms(pattern, direction="delay_c2s"):
    """Wired one-way delays (ms) from the PTP-over-WAN dataset (roa/delay/*.csv, long format, ns),
    one array per 24-hour file, in time order.  San Fernando - Granada live network."""
    import pandas as pd

    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no csv files match: {pattern}")
    segs = []
    for f in files:
        d = pd.read_csv(f)
        d = d[d["variable"] == direction].sort_values("timestamp")
        v = d["value"].to_numpy(dtype=float) * 1e-6
        segs.append(v[np.isfinite(v)])
    return segs


def load_irtt_json_segments_ms(pattern):
    """One-way delays (ms) from irtt JSON output, one array per file, in sequence order.
    Works for the OpenAirInterface 5G data of DETERMINISTIC6G: the server-side files of the 2024 runs
    (se_*.json / se_*.json.gz, key 'oneway_trips') and the UPF files of the D4.3 campaign (meas.json.gz).
    Lost packets (no 'delay.send') are skipped."""
    import gzip
    import json

    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no irtt json files match: {pattern}")
    segs = []
    for f in files:
        opener = gzip.open if f.endswith(".gz") else open
        with opener(f, "rt") as fh:
            j = json.load(fh)
        trips = j.get("oneway_trips") or j.get("round_trips") or []
        trips = sorted(trips, key=lambda t: t.get("seqno", 0))
        v = np.array([t["delay"]["send"] for t in trips
                      if isinstance(t.get("delay"), dict) and "send" in t["delay"]], dtype=float) * 1e-6
        segs.append(v[np.isfinite(v)])
    return segs
