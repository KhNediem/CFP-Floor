"""Constants of the KD + FedProx simulator.  Times in ms, sizes in bytes, compute in FLOP/s.

Every number is tagged:
  [datasheet]  vendor datasheet value (dense FP16/BF16 tensor-core peak with FP32 accumulate; memory bandwidth)
  [measured]   derived in data.py from a downloaded dataset
  [design]     a choice we made and will state in the paper
  [assumed]    no measurement behind it: say so in the paper
"""

SEED = 20261205

# ---- chips --------------------------------------------------------------------------------------
# peak_flops: dense FP16/BF16 tensor throughput with FP32 accumulate (what PyTorch AMP uses);
# bw: peak memory bandwidth.  [datasheet]  (re-check against the official datasheets before submission)
CHIPS = {
    # peak16: dense FP16/BF16 tensor rate with FP32 accumulate (what PyTorch AMP uses; what efficiencies refer to)
    # peak:   the FASTEST dense floating-point tensor rate the datasheet gives (FP8 on H100 and Ada; RTX 4090: 660.6 TFLOP/s).
    #         The floors use this one so that no honest precision choice can beat them (letter Prop. 1).  [datasheet]
    #         Excluded and stated as assumptions: 2:4 structured sparsity and integer (INT8/INT4) training.
    #  name           peak (floor)     peak16        bytes/s     Lambda benchmark row (training throughput)
    "RTX4090":   dict(peak=660.6e12, peak16=165.2e12, bw=1008e9,  lambda_row="RTX 4090"),   # FP8 tensor, dense, Ada whitepaper (FP16 or FP32 accumulate)
    "A10":       dict(peak=125.0e12, peak16=125.0e12, bw=600e9,   lambda_row="LambdaCloud A10"),
    "A100-SXM":  dict(peak=312.0e12, peak16=312.0e12, bw=2039e9,  lambda_row="A100 80GB SXM4"),
    "H100-SXM":  dict(peak=1978.9e12, peak16=989.4e12, bw=3350e9, lambda_row="H100 80GB SXM5"),
}
STUDENT_CHIPS = ["RTX4090", "A10", "A100-SXM", "H100-SXM"]
TEACHER_CHIPS = ["A100-SXM", "H100-SXM"]

# ---- student model: BERT-base-sized transformer, trained as in the Lambda SQuAD benchmark -------
# Non-embedding parameters (12 layers x 7.08M) give the FLOP lower bound 6 * N_ne * tokens. [design]
STUDENT = dict(name="BERT-base (110M)", n_nonemb=85.0e6, n_total=110.0e6, seq=384)
# Lambda's BERT SQuAD runs use NVIDIA DeepLearningExamples with max sequence length 384.  [assumed, DLE default]

# ---- teacher: 8B LLM serving soft labels, BF16 ------------------------------------------------------
# Matmul parameters that every token must touch: all but the input embedding (8.03B - 0.53B).  [design]
TEACHER = dict(name="Llama-3.1-8B", n_matmul=7.5e9, weight_bytes=16.06e9)
# Teacher efficiency band: GEMM-kernel efficiency of 8B-class BF16 prefill in AgentPerfBench
# (A100: 0.30-0.39, H100: 0.15-0.25, 128-token batches).  [measured, kernel level: an upper bound for a full pass]
ETA_TEACHER = {"A100-SXM": 0.39, "H100-SXM": 0.25}
ETA_TEACHER_GRID = (0.15, 0.25, 0.39, 0.6, 0.8)   # sensitivity: larger batches run closer to peak  [design]

# ---- execution jitter of one step: identical kernels repeat within 0.3% (median) / 1.5% (p90) ---
JFRAC = 0.005     # J = JFRAC * c * Exp(1)   [measured order of magnitude, AgentPerfBench repeat spread]

# ---- watcher timestamps ------------------------------------------------------------------------------
TS_JITTER_MS = 0.005   # Laplace scale of one hardware timestamp difference [assumed; PTP data: +-0.019 ms worst]

# ---- referee -----------------------------------------------------------------------------------------
ALPHA = 1e-3           # promised false-alarm probability per round (students) / per window (teacher) [design]
DMIN_Q = 0.01          # the operator subtracts this quantile of the calibration path delay per exchange [design]
K_TEACHER = 50         # replies per teacher window [design, from D1]
R_TEACHER = 3          # r-th smallest reply time [design, from D1]
N_STEPS = (50, 100, 200, 500)   # local steps per FedProx round [design]

# ---- teacher-side cheats: compute time relative to the honest model --------------------------------
TEACHER_CHEATS = {"skip-25%": 0.75, "skip-50%": 0.50, "INT8": 0.50, "INT4": 0.25}

# ---- Monte Carlo sizes ------------------------------------------------------------------------------
N_ROUNDS = 20000       # rounds per detection-rate estimate
N_CAL = 100000         # rounds / windows for calibration (N_CAL * ALPHA = 100 tail samples)
QUICK = dict(N_ROUNDS=2000, N_CAL=20000)

# =====================================================================================================
# v2 model (letter Sections II-III, methodology note v5).  Tags as above.
# =====================================================================================================
COUNT_TOL = 0.01         # a labelled batch counts once (1 - COUNT_TOL) of its bytes passed the watcher:
                         # a capture loss of up to 1 % rejects no honest tenant (S12)                    [design]
EPS_MS = 0.01            # bound on one watcher timestamp error, uniform in [-EPS, EPS]   [assumed: hardware timestamping]
D_MIN_MS = 0.0           # hard lower bound on a one-way delay watcher <-> machine; 0 is always safe  [design]
LINK_BPS = 10e9 / 8      # bytes/s on the teacher -> tenant link at the site                          [assumed]
TOPK = 32                # soft-label entries per token                                               [assumed]
LABEL_ENTRY_BYTES = 6    # int32 token id + fp16 probability per entry                                [assumed]
UPDATE_MIN_BYTES_PER_PARAM = 8   # an optimizer update reads and writes every FP32 parameter at least once [derived lower bound]
M_BATCHES = 20           # labelled batches per round under label reuse                               [design]
E_MAX = 5                # reuse cap used in E1/E4                                                    [design]
TEACHER_LOADS = (0.0, 0.5, 0.9)  # utilisation of the teacher by other customers, M/M/1 waiting time  [assumed]
N_TRACES = 500           # honest rounds per E1 cell                                                  [design]
TAU_RATIO_GRID = tuple(float(x) for x in __import__("numpy").logspace(-2, 2, 33))   # tau / phi sweep (E3)
DEADLINE_FACTORS = (0.1, 0.2, 0.5, 1.0, 2.0)   # deadline / (E_max * M * c): < 1 means time-limited honest tenants (E3b)
QUICK_V2 = dict(N_TRACES=50, TAU_POINTS=9, REPS=2)
REPS_V2 = 5

# ---- LLM-sized pairs for the regime map (derived arithmetic only) ------------------------------------------
# Matmul (non-embedding) parameters, i.e. what 2N (forward) / 6N (training) FLOPs per token count.   [design, model cards]
MAP_TEACHERS = {"Llama-3.1-8B": 7.5e9, "Llama-3.1-70B": 69.5e9}
# Students that can distil from a Llama-3 teacher must output its vocabulary (128 256 tokens), so the output layer
# is a matmul every token pays for: matmul parameters = non-embedding + output layer (audit v6, P1).   [model cards]
#   BERT-base body (85M) + 128k x 768 output layer (98.5M); Qwen2.5-0.5B-sized (0.49B, tied output layer);
#   Llama-3.2-1B (1.24B, tied); Llama-3.2-3B (3.21B, tied).
MAP_STUDENTS = {"BERT-base body + 128k output": 0.1835e9, "0.5B (Qwen2.5-0.5B size)": 0.494e9,
                "Llama-3.2-1B": 1.236e9, "Llama-3.2-3B": 3.213e9}
# Teacher efficiency scenarios for the regime map and E4 (audit v6, E-T): rate a reply runs at, per teacher chip.
#   kernel : top of the measured small-batch GEMM band, BF16 (the letter's baseline)                [measured]
#   bf16_06: 60% of the BF16 peak, typical of large-batch prefill                                    [assumed]
#   fp8_06 : 60% of the fastest rate (FP8 on H100; BF16 on A100, which has no FP8)                   [assumed]
#   floor  : the fastest rate itself (bound: no honest teacher can be faster)                       [datasheet]
TEACHER_SCENARIOS = ("kernel", "bf16_06", "fp8_06", "floor")
ETA_TEACHER_TOP = {"A100-SXM": 0.39, "H100-SXM": 0.25}   # top of the measured kernel band (vs peak16): fastest teacher
E1_ETAS = (None, 0.9, 1.0)        # E1 student-paced cells: measured eta (None), then near-peak and peak tenants  [design]
E1B_TARGET_ETAS = (None, 0.5, 0.9, 0.97, 1.03, 1.2, 2.0)   # E1b: effective eta = eta * speed-up; None = control [design]
E4_DEADLINE_FACTORS = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5)   # deadline / time an honest tenant needs for the whole job
