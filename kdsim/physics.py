"""Speed limits (floors) and efficiencies.

floor = max(bytes that must come from memory / peak bandwidth,  FLOPs that must be done / peak compute)
Both terms are lower bounds on the time, so their maximum is one too (roofline).

Student training step on a batch of B sequences of L tokens:
    FLOPs >= 6 * N_nonemb * B * L          (forward + backward through every non-embedding weight)
    bytes >= 2 * N_total                    (FP16 weights read at least once; they do not fit on chip)
Teacher reply (one forward pass over the student's batch, B * L tokens):
    FLOPs >= 2 * N_matmul * B * L
    bytes >= weight_bytes
"""

import config


def floor_ms(flops, bytes_, chip):
    p = config.CHIPS[chip]
    if flops < 0 or bytes_ < 0:
        raise ValueError("flops and bytes must be >= 0")
    return max(bytes_ / p["bw"], flops / p["peak"]) * 1e3


def student_step_flops(batch, seq=config.STUDENT["seq"], n_nonemb=config.STUDENT["n_nonemb"]):
    return 6.0 * n_nonemb * batch * seq


def student_step_bytes(n_total=config.STUDENT["n_total"]):
    return 2.0 * n_total


def student_floor_ms(chip, batch, seq=config.STUDENT["seq"]):
    return floor_ms(student_step_flops(batch, seq), student_step_bytes(), chip)


def teacher_reply_flops(tokens, n_matmul=config.TEACHER["n_matmul"]):
    return 2.0 * n_matmul * tokens


def teacher_floor_ms(chip, tokens):
    return floor_ms(teacher_reply_flops(tokens), config.TEACHER["weight_bytes"], chip)


def eta_from_throughput(chip, samples_per_s, batch, seq=config.STUDENT["seq"]):
    """eta = floor / honest step time, with the honest step time = batch / measured throughput."""
    if samples_per_s <= 0 or batch <= 0:
        raise ValueError("throughput and batch must be positive")
    c_ms = batch / samples_per_s * 1e3
    return student_floor_ms(chip, batch, seq) / c_ms


# ===================================================================================== v2 floors (letter eq. 1)
# Compute-only floors over the AGGREGATE peak of the declared accelerators: valid whatever the overlap
# between steps or the number of devices (memory traffic is not additive across concurrent passes).
def student_floors_ms(chip, batch, seq=config.STUDENT["seq"], n_devices=1):
    """dict(phi, phi_F, phi_B, phi_U, phi_BU) in ms for one step on n_devices declared accelerators of type chip.
    phi = 6 N B L / P (forward 2/6, backward 4/6); phi_U = update floor (reads + writes FP32 parameters)."""
    p = config.CHIPS[chip]
    P = p["peak"] * n_devices
    W = p["bw"] * n_devices
    phi = 6.0 * config.STUDENT["n_nonemb"] * batch * seq / P * 1e3
    phi_U = config.UPDATE_MIN_BYTES_PER_PARAM * config.STUDENT["n_total"] / W * 1e3
    return dict(phi=phi, phi_F=phi / 3.0, phi_B=2.0 * phi / 3.0, phi_U=phi_U, phi_BU=2.0 * phi / 3.0 + phi_U)


def teacher_batch_floor_ms(chip, batch, seq=config.STUDENT["seq"], n_matmul=config.TEACHER["n_matmul"]):
    """Compute floor of one teacher reply covering the tenant's whole batch (B x L tokens, prefill only),
    at the chip's fastest dense rate (a teacher may legitimately serve in FP8)."""
    return 2.0 * n_matmul * batch * seq / config.CHIPS[chip]["peak"] * 1e3


def teacher_batch_time_ms(chip, batch, seq=config.STUDENT["seq"], n_matmul=config.TEACHER["n_matmul"], eta=None):
    """Honest teacher compute for one reply: BF16 work at efficiency eta of the BF16 peak (top of the measured
    band by default, i.e. the FASTEST plausible honest teacher)."""
    eta = config.ETA_TEACHER_TOP[chip] if eta is None else eta
    return 2.0 * n_matmul * batch * seq / config.CHIPS[chip]["peak16"] / eta * 1e3


def label_bytes(batch, seq=config.STUDENT["seq"]):
    """Wire size of the soft labels of one batch, fixed by the job specification."""
    return int(batch * seq * config.TOPK * config.LABEL_ENTRY_BYTES)
