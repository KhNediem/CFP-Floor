"""S1: random watcher records from the simulator, for the monotonicity, closed-form and oracle checks.

Each record is one round played out by events.run_honest (real label stream, teacher queue and path delays),
then seen by the watcher (events.observe, timestamp errors uniform in [-eps, eps]). The COMMIT time is either
the honest tenant's own (half the records) or a random time between START and 1.5 deadlines (half), so the
records also cover tenants that commit early or late, as a hollow tenant would.

Everything is drawn from one seed per record, so any record can be regenerated: record(seed, i).
"""

import numpy as np

import config
import events as ev
import physics
import sim
import data

_PATHS = {}


def _net(name, d_min):
    if name == "none":
        return ev.Net(None, d_min=d_min)
    if name not in _PATHS:
        d, u = data.path_delays(name, "op")
        _PATHS[name] = sim.Path(d, u, name=name)
    return ev.Net(_PATHS[name], d_min=d_min)


_ETA = None


def _eta_measured(chip):
    global _ETA
    if _ETA is None:
        _ETA = data.lambda_eta()
    return _ETA[chip]


def record(seed, i):
    """One random record. Returns (obs, floors, spec, meta)."""
    rng = np.random.default_rng([seed, i])
    chip = str(rng.choice(config.STUDENT_CHIPS))
    ndev = 2 if rng.random() < 0.1 else 1
    v = _eta_measured(chip)
    B = int(v["batch"])
    fl = physics.student_floors_ms(chip, B, n_devices=ndev)
    floors = ev.Floors(phi=fl["phi"], phi_F=fl["phi_F"], phi_B=fl["phi_B"], phi_U=fl["phi_U"])
    eta = float(v["eta"]) if rng.random() < 0.5 else float(rng.uniform(0.05, 1.0))

    path = str(rng.choice(["none", "wired", "cots5g"]))
    d_min = float(rng.uniform(0.0, 0.5)) if path == "none" else float(rng.uniform(0.0, 0.05))
    eps = 0.0 if rng.random() < 0.3 else float(rng.uniform(0.0, 0.05))

    if rng.random() < 0.7:
        mode = "reuse"
        beh = str(rng.choice(["prefetch", "microbatch"]))
        if rng.random() < 0.1:
            M, E = int(rng.integers(10, 21)), int(rng.integers(20, 51))
        else:
            M, E = int(rng.integers(1, 11)), int(rng.integers(1, 16))
    else:
        mode, E = "fresh", 1
        beh = str(rng.choice(["prefetch", "serial", "microbatch"]))
        M = int(rng.integers(1, 41))

    tc = floors.phi * float(np.exp(rng.uniform(np.log(0.01), np.log(10.0))))   # teacher compute per reply
    load = float(rng.choice([0.0, 0.5, 0.9]))
    sbytes = physics.label_bytes(B)
    xfer = sbytes / config.LINK_BPS * 1e3
    c = max(floors.phi / eta, floors.phi + floors.phi_U)
    work = E * M * c + M * (tc + xfer)
    D = float(rng.uniform(0.05, 2.0)) * work

    spec = ev.Spec(mode=mode, M=M, E_max=E, D=D, label_bytes=sbytes, eps=eps, d_min=d_min)
    net = _net(path, d_min)
    rd, tt = ev.run_honest(rng, spec, floors, eta, net, ev.Teacher(tc, load=load), behaviour=beh)
    honest_commit = rng.random() < 0.5
    u_true = tt["u"] if honest_commit else float(rng.uniform(rd.start_rx, 1.5 * D))
    obs = ev.observe(rd, u_true, rng)
    meta = dict(seed=seed, i=i, chip=chip, ndev=ndev, eta=eta, path=path, d_min=d_min, eps=eps, mode=mode,
                behaviour=beh, M=M, E_max=E, D=D, load=load, tc_over_phi=tc / floors.phi,
                honest_commit=honest_commit, honest_N=tt["N"] if honest_commit else -1)
    return obs, floors, spec, meta
