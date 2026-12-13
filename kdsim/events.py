"""Event-level execution of one FLOOR round (v2 model).  INDEPENDENT of referee_v2: nothing here uses the
test's inequalities.  It plays out what a tenant and the teacher do, and records what the watcher sees.

Times in ms; the watcher's clock has t0 = 0 at the START packet.

Protocol (letter Section II):
  START (watcher t0=0) --d_down--> tenant can start.
  Label queries, one outstanding at a time (receipt-before-send):
      query j leaves the tenant at q_j, passes the watcher at a_j = q_j + d_up,
      the teacher answers after tau_j (compute + queue), first reply byte at the watcher r_j = a_j + tau_j,
      last reply byte at the watcher rbar_j = r_j + bytes/link, reception at the tenant + d_down.
  Training steps: forward F (needs the model), backward B (needs the labels: all of them, or the first byte if
      the tenant micro-batches), update U (needs all labels).  Steps are sequential (one model replica).
  COMMIT leaves the tenant after the last update and passes the watcher at u = end + d_up.

Modes:   'reuse'  : the tenant streams the labels of M batches as fast as allowed and reuses each up to E_max times.
         'fresh'  : one query per step (E_max = 1); 'prefetch' asks for the labels of step k+1 when step k starts,
                    'serial' only after step k ends.
Honest behaviours:  'prefetch' (default), 'serial' (fresh only), 'microbatch'.
"""

from dataclasses import dataclass

import numpy as np

import config


# ------------------------------------------------------------------------------------------------ inputs
@dataclass
class Floors:
    phi: float          # declared step floor (ms)  6 N B L / P_declared
    phi_F: float
    phi_B: float
    phi_U: float


@dataclass
class Spec:
    """Job specification (published by the trusted FL server) plus round parameters."""
    mode: str               # 'reuse' or 'fresh'
    M: int                  # labelled batches requested (reuse) / maximum queries (fresh)
    E_max: int              # 1 in fresh mode
    D: float                # deadline: COMMIT must pass the watcher by t0 + D (ms)
    label_bytes: int        # specified wire size of one batch of labels
    link_Bps: float = config.LINK_BPS
    eps: float = config.EPS_MS
    d_min: float = config.D_MIN_MS


class Net:
    """One-way delays watcher <-> tenant.  path=None: d_min exactly; otherwise consecutive draws from a sim.Path."""

    def __init__(self, path=None, d_min=config.D_MIN_MS):
        self.path, self.d_min = path, d_min

    def stream(self, rng, n):
        if self.path is None:
            return (np.full(n, self.d_min), np.full(n, self.d_min))
        down = self.path.down.draw(rng, 1, n)[0]
        up = self.path.up.draw(rng, 1, n)[0]
        return np.maximum(down, self.d_min), np.maximum(up, self.d_min)


class Teacher:
    """Reply time at the watcher = compute (>= floor) + M/M/1 waiting time behind other customers [assumed].
    cache_prob > 0 (violation E1b): a reply is served from a cache with compute time 0."""

    def __init__(self, compute_ms, load=0.0, cache_prob=0.0):
        if not 0.0 <= load < 1.0:
            raise ValueError("0 <= load < 1")
        self.compute_ms, self.load, self.cache_prob = compute_ms, load, cache_prob

    def reply(self, rng):
        comp = 0.0 if (self.cache_prob and rng.random() < self.cache_prob) else self.compute_ms
        wait = 0.0
        if self.load > 0 and rng.random() < self.load:        # M/M/1: wait = 0 w.p. 1-rho, else Exp(mean s/(1-rho))
            wait = rng.exponential(self.compute_ms / (1.0 - self.load))
        return comp, wait


# ------------------------------------------------------------------------------------------------ round
class Round:
    """Mutable record of one round: label stream + training + commit, true times and watcher view."""

    def __init__(self, rng, spec, net, teacher, actual_label_bytes=None, n_delays=4096):
        self.rng, self.spec, self.teacher = rng, spec, teacher
        self.down, self.up = net.stream(rng, n_delays)
        self._i = 0
        self.bytes = spec.label_bytes if actual_label_bytes is None else actual_label_bytes
        self.xfer = self.bytes / spec.link_Bps * 1e3
        self.start_rx = self._down()                 # START reaches the tenant
        self.q, self.a, self.r, self.rbar, self.first_rx, self.comp_rx = [], [], [], [], [], []
        self.reply_compute = []

    def _down(self):
        v = self.down[self._i % self.down.size]; self._i += 1; return float(v)

    def _up(self):
        v = self.up[self._i % self.up.size]; self._i += 1; return float(v)

    def query(self, send_time):
        """Tenant sends the next query at send_time (>= reception of the previous reply: receipt-before-send)."""
        if self.comp_rx and send_time < self.comp_rx[-1] - 1e-9:
            raise RuntimeError("receipt-before-send violated")
        a = send_time + self._up()
        comp, wait = self.teacher.reply(self.rng)
        r = a + comp + wait
        rbar = r + self.xfer
        dd = self._down()
        self.q.append(send_time); self.a.append(a); self.r.append(r); self.rbar.append(rbar)
        self.first_rx.append(r + dd); self.comp_rx.append(rbar + dd); self.reply_compute.append(comp)
        return len(self.a) - 1

    def next_query_time(self):
        return self.start_rx if not self.comp_rx else self.comp_rx[-1]


# ------------------------------------------------------------------------------------------------ honest tenant
def run_honest(rng, spec, floors, eta, net, teacher, behaviour="prefetch", speedup=1.0, jfrac=config.JFRAC,
               actual_label_bytes=None):
    """Honest tenant.  A full step (forward, backward, update) lasts phi/eta (letter Sec. II), times (1+J) >= 1,
    divided by speedup (speedup > 1 = undeclared accelerator, E1b).
    Returns (Round, true_times dict).  The claim N is the number of steps whose COMMIT reaches the watcher by D."""
    if behaviour == "serial" and spec.mode != "fresh":
        raise ValueError("'serial' only exists in fresh mode")
    rd = Round(rng, spec, net, teacher, actual_label_bytes)
    # Letter Sec. II: an honest step, update included, lasts c = phi / eta.  Each part is scaled by the same factor,
    # never below its floor (only binds at eta ~ 1, where c < phi + phi_U).  speedup > 1: undeclared accelerators.
    c_step = floors.phi / eta
    scale = max(1.0, c_step / (floors.phi + floors.phi_U)) / speedup

    def dur(x):
        return x * scale * (1.0 + jfrac * rng.exponential(1.0))

    n_cap = spec.E_max * spec.M
    if spec.mode == "reuse":                           # stream all labels as fast as allowed
        for _ in range(spec.M):
            rd.query(rd.next_query_time())
    else:
        rd.query(rd.next_query_time())                 # labels of step 1
    uses = np.zeros(spec.M, int)
    t = rd.start_rx
    ends = []
    for n in range(n_cap):
        if spec.mode == "fresh":
            j = n
            if j >= len(rd.a):                         # serial: ask now (after the previous step)
                rd.query(max(t, rd.next_query_time()))
            f_start = t
            if behaviour == "prefetch" and j + 1 < spec.M and j + 1 >= len(rd.a):
                rd.query(max(f_start, rd.next_query_time()))   # ask for step k+1 when step k starts
        else:                                          # reuse: complete labels with uses left, least used first
            avail = [k for k in range(spec.M) if uses[k] < spec.E_max and rd.comp_rx[k] <= t]
            if avail:
                j = min(avail, key=lambda k: (uses[k], k))
            else:
                left = [k for k in range(spec.M) if uses[k] < spec.E_max]
                j = min(left, key=lambda k: rd.comp_rx[k])
            f_start = t
        uses[j] += 1
        f_end = f_start + dur(floors.phi_F)
        need = rd.first_rx[j] if behaviour == "microbatch" else rd.comp_rx[j]
        b_end = max(f_end, need) + dur(floors.phi_B)
        u_end = max(b_end, rd.comp_rx[j]) + dur(floors.phi_U)     # the update needs all labels
        ends.append(u_end)
        t = u_end
    # commit after the last step whose COMMIT still reaches the watcher by the deadline
    ups = np.array([rd._up() for _ in range(len(ends))])
    ok = [k for k in range(len(ends)) if ends[k] + ups[k] <= spec.D]
    N = (max(ok) + 1) if ok else 0
    end_N = ends[N - 1] if N else rd.start_rx
    u = end_N + (ups[N - 1] if N else rd._up())
    return rd, dict(N=N, u=u, end=end_N)


# ------------------------------------------------------------------------------------------------ hollow tenants
def run_hollow_stream(rng, spec, net, teacher):
    """A hollow tenant computes nothing; it only collects labels as fast as allowed (receipt-before-send)."""
    rd = Round(rng, spec, net, teacher)
    n_q = spec.M if spec.mode == "reuse" else spec.M
    for _ in range(n_q):
        rd.query(rd.next_query_time())
    return rd


# ------------------------------------------------------------------------------------------------ watcher view
def observe(rd, u_true, rng=None, eps=None):
    """What the watcher records: t0, label first/last byte times, COMMIT time (each with an error in [-eps, eps]),
    and the reply bytes.  Returns dict used by referee_v2."""
    eps = rd.spec.eps if eps is None else eps
    rng = rd.rng if rng is None else rng

    def e(n=None):
        return rng.uniform(-eps, eps, n) if eps > 0 else (np.zeros(n) if n else 0.0)

    n = len(rd.a)
    return dict(t0=0.0 + float(e()), u=float(u_true + e()),
                a=np.array(rd.a) + e(n), r=np.array(rd.r) + e(n), rbar=np.array(rd.rbar) + e(n),
                reply_bytes=rd.bytes, spec_bytes=rd.spec.label_bytes)


def label_completion_times(obs):
    """C_hat[k-1] = earliest watcher time at which k * spec_bytes label bytes have passed (k = 1..).
    Bytes of reply j pass linearly between r_j and rbar_j (a valid lower bound for any interleaving)."""
    if "_C" in obs:
        return obs["_C"]
    s, b = obs["spec_bytes"] * (1.0 - config.COUNT_TOL), obs["reply_bytes"]   # a batch counts at 99 % of its bytes
    r, rbar = np.asarray(obs["r"]), np.asarray(obs["rbar"])
    kmax = int(np.floor(len(r) * b / s + 1e-9))
    if kmax == 0:
        return np.array([])
    need = np.arange(1, kmax + 1) * float(s)
    j = np.clip(np.ceil(need / b - 1e-9).astype(int) - 1, 0, len(r) - 1)
    frac = np.clip((need - j * b) / b, 0.0, 1.0)
    C = r[j] + frac * (rbar[j] - r[j])
    obs["_C"] = C
    return C


def batches_seen(obs, t):
    """Labelled batches the watcher counts by time t: a batch counts once (1 - COUNT_TOL) of its bytes passed (S12)."""
    return int(np.floor(bytes_by(obs, t) / (obs["spec_bytes"] * (1.0 - config.COUNT_TOL)) + 1e-9))


def bytes_by(obs, t):
    """Label bytes that passed the watcher by time t (same linear model)."""
    r, rbar, b = obs["r"], obs["rbar"], obs["reply_bytes"]
    span = np.maximum(rbar - r, 1e-12)
    frac = np.clip((t - r) / span, 0.0, 1.0)
    return float(np.sum(frac) * b)


def turn_time_v1(obs, N):
    """The OLD (v1) measurement on the same trace: sum of 'reply -> next query' gaps + last reply -> commit."""
    a, rbar = obs["a"], obs["rbar"]
    T = sum(max(0.0, a[k + 1] - rbar[k]) for k in range(min(N, len(a)) - 1))
    if N:
        T += max(0.0, obs["u"] - rbar[min(N, len(a)) - 1])
    return T
