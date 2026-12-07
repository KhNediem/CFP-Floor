"""What the watcher sees, for students (one FedProx round) and for the teacher (replies).

STUDENT, one round with N claimed steps (N queries to the teacher).  The watcher adds up the N intervals in
which the student holds the turn (from a reply passing the watcher to the next query, or the upload, passing it):
    gap_k = down_k + compute_k + up_k + ts_k
  down_k, up_k  path delay watcher->student and student->watcher (>= 0, real data)
  compute_k     honest: c * (1 + J_k); a skipped (fake) step: 0
  ts_k          timestamp error of the switch (tiny, either sign)
The operator removes a lower bound of the path delay per exchange, d_hat, so it tests
    T' = sum_k gap_k - N * d_hat   against   N * f - delta(N).
Padding: the cheater waits until its measured busy time reaches pad_to_ms (it cannot exceed the round budget).

TEACHER, one window of K replies.  Reply time at the watcher (query in -> soft labels out):
    tau = down + Q + compute + up + ts - d_hat,  compute = c_T * (1 + J) * ratio  (ratio < 1 for a cheaper model)
Q is the wait behind other customers' requests (virtual waiting time of a FIFO queue fed by a real trace).
"""

import numpy as np

import config


class BlockPool:
    """Delays (ms) from one or more recordings.  draw(rng, n, L) gives n rows of L CONSECUTIVE delays from one
    recording each, so the correlation between back-to-back exchanges is kept."""

    def __init__(self, segments):
        segs = [np.asarray(s, float) for s in segments]
        segs = [s[np.isfinite(s)] for s in segs if s.size]
        if not segs or sum(s.size for s in segs) < 1000:
            raise ValueError("too few delay samples")
        self.d = np.concatenate(segs)
        self.offsets = np.cumsum([0] + [s.size for s in segs[:-1]])
        self.sizes = [s.size for s in segs]
        self._starts = {}

    def starts(self, L):
        if L not in self._starts:
            parts = [np.arange(o, o + n - L + 1) for o, n in zip(self.offsets, self.sizes) if n >= L]
            if not parts:
                raise ValueError(f"no recording has {L} consecutive samples")
            self._starts[L] = np.concatenate(parts)
        return self._starts[L]

    def draw(self, rng, n, L):
        st = self.starts(L)
        s0 = st[rng.integers(0, st.size, n)]
        return self.d[s0[:, None] + np.arange(L)[None, :]]

    def quantile(self, q):
        return float(np.quantile(self.d, q))


class Path:
    """Down and up delay pools of one path, for one role (calibration or operation)."""

    def __init__(self, down_segments, up_segments, name="path"):
        self.down = BlockPool(down_segments)
        self.up = BlockPool(up_segments)
        self.name = name

    def two_way(self, rng, n, L):
        return self.down.draw(rng, n, L) + self.up.draw(rng, n, L)

    def d_hat(self, rng, q=config.DMIN_Q, n=200000):
        """q-quantile of one exchange's two-way delay: what the operator subtracts per exchange."""
        return float(np.quantile(self.two_way(rng, n, 1).ravel(), q))


class ZeroPath:
    name = "zero"

    def two_way(self, rng, n, L):
        return np.zeros((n, L))

    def d_hat(self, rng, q=config.DMIN_Q, n=0):
        return 0.0


def ts_error(rng, shape, scale=config.TS_JITTER_MS):
    return rng.laplace(0.0, scale, shape) if scale > 0 else np.zeros(shape)


# ------------------------------------------------------------------------------------------- students
def student_busy(rng, n_rounds, N, c_ms, path, d_hat, work_frac=1.0, pad_to_ms=None,
                 jfrac=config.JFRAC, ts_scale=config.TS_JITTER_MS, chunk=2000):
    """Corrected busy time T' (ms) of n_rounds rounds with N claimed steps.
    work_frac: share of the N steps really computed (1 = honest).  pad_to_ms: the cheater waits until its
    measured busy time reaches this value (None = no padding)."""
    if N < 1 or not 0.0 <= work_frac <= 1.0:
        raise ValueError("N >= 1 and 0 <= work_frac <= 1")
    n_real = int(round(work_frac * N))
    out = np.empty(n_rounds)
    done = 0
    while done < n_rounds:
        n = min(chunk, n_rounds - done)
        net = path.two_way(rng, n, N).sum(axis=1)
        comp = n_real * c_ms + (jfrac * c_ms * rng.exponential(1.0, (n, n_real)).sum(axis=1) if n_real else 0.0)
        t = comp + net + ts_error(rng, (n, N), ts_scale).sum(axis=1)
        if pad_to_ms is not None:
            t = np.maximum(t, pad_to_ms)
        out[done:done + n] = t - N * d_hat
        done += n
    return out


# ------------------------------------------------------------------------------------------- teacher
class TeacherQueue:
    """Wait Q (ms) of our queries at a teacher that also serves another service's requests.
    Arrivals and request sizes come from a real trace; inter-arrival times are rescaled so that the teacher is
    busy a fraction rho of the time.  Service time of a request = its context tokens * ms_per_token.
    Our (rare) queries see the virtual waiting time: the work already queued when they arrive."""

    def __init__(self, gaps_s, tokens, ms_per_token, rho, rng, n_jobs=200000):
        if not 0.0 <= rho < 1.0:
            raise ValueError("0 <= rho < 1")
        self.rho = rho
        if rho == 0.0:
            return
        idx = np.arange(n_jobs) % gaps_s.size
        svc = tokens[idx] * ms_per_token
        raw_gaps = np.maximum(gaps_s[idx] * 1e3, 1e-6)
        scale = svc.mean() / (rho * raw_gaps.mean())
        gaps = raw_gaps * scale
        arr = np.cumsum(gaps)
        wait = np.zeros(n_jobs)
        for j in range(1, n_jobs):                      # Lindley recursion, FIFO
            wait[j] = max(0.0, wait[j - 1] + svc[j - 1] - gaps[j])
        self.arr = arr
        self.work_after = wait + svc                    # work in system just after arrival j
        self.horizon = arr[-1]
        self.rng = rng

    def sample(self, shape):
        if self.rho == 0.0:
            return np.zeros(shape)
        t = self.rng.uniform(self.arr[0], self.horizon, shape)
        j = np.searchsorted(self.arr, t, side="right") - 1
        return np.maximum(0.0, self.work_after[j] - (t - self.arr[j]))


def teacher_window_times(rng, n_windows, K, c_ms, path, d_hat, queue=None, ratio=1.0, pad=False,
                         jfrac=config.JFRAC, ts_scale=config.TS_JITTER_MS):
    """(n_windows, K) reply times seen by the watcher, minus d_hat.  ratio < 1: cheaper model.
    pad: the cheater waits until the honest-looking compute time (honest c with honest jitter)."""
    honest = c_ms * (1.0 + jfrac * rng.exponential(1.0, (n_windows, K)))
    comp = honest * ratio
    if pad:
        comp = np.maximum(comp, honest)
    q = queue.sample((n_windows, K)) if queue is not None else 0.0
    net = path.two_way(rng, n_windows, K)
    return comp + q + net + ts_error(rng, (n_windows, K), ts_scale) - d_hat
