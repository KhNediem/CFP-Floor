# Modelling assumptions

Every input of the simulator, its value, and where it comes from. Tags: **[datasheet]** vendor specification,
**[measured]** public measurement, **[model card]** published model size, **[assumed]** our choice,
**[design]** a protocol or experiment parameter of the letter. Values are in `kdsim/config.py` unless noted.

## What is and is not simulated

- **Timing only.** The simulator plays out the timing of each round (START, label queries and replies, training
  steps, COMMIT) and applies the test to what a payload-blind watcher would record. No model, loss, gradient or
  label content exists in the code, and FedProx enters only through the fact that a tenant may do partial work.
- **Honest steps never beat their floors.** Each part of an honest step (forward, backward, update) lasts its floor
  divided by the tenant's efficiency, times `1 + J` with `J >= 0`. The soundness experiments therefore verify that
  the test accounts correctly for overlap, micro-batching, label order, delays and timestamp errors; that real
  hardware respects the floor is the physical assumption of Proposition 1 (below), not a simulation result.
- **Steps are synchronous**: each step starts from the previous update (one model replica).

## Physical assumptions behind the floor (Proposition 1)

- Tenants compute only on their declared accelerators, in floating point, without 2:4 structured sparsity.
- Every step processes all `B x L` tokens of its batch (no removal of padding), trains every weight, and starts
  from the previous update.
- A training step performs at least 6 floating-point operations per trained (non-embedding) weight and token
  (2 forward, 4 backward).
- The teacher computes every request afresh; soft labels have the fixed size of the job specification.

## Accelerators [datasheet]

| Chip | Floor rate `peak` (fastest dense floating-point) | `peak16` (FP16/BF16, FP32 accumulate) | Memory bandwidth |
|---|---|---|---|
| RTX 4090 | 660.6 TFLOP/s (FP8, FP16 or FP32 accumulate, Ada whitepaper) | 165.2 TFLOP/s | 1008 GB/s |
| A10 | 125 TFLOP/s (FP16/BF16) | 125 TFLOP/s | 600 GB/s |
| A100 SXM 80 GB | 312 TFLOP/s (FP16/BF16) | 312 TFLOP/s | 2039 GB/s |
| H100 SXM 80 GB | 1978.9 TFLOP/s (FP8) | 989.4 TFLOP/s | 3350 GB/s |

The floor uses `peak` so that no honest choice of precision can beat it. Accelerators are provisioned by the
operator, so the declared chip is known. Some users measure only ~330 TFLOP/s for FP8 with FP32 accumulate on the
RTX 4090; using the datasheet 660.6 keeps the floor valid either way, at the cost of a looser cap (1/eta = 11.4).

## Student

- Compute profile of BERT-base: 85M non-embedding parameters, 110M total, sequence length 384 [model card].
- Batch size and training throughput per chip from the Lambda benchmark (BERT-base SQuAD, FP16) [measured],
  giving the honest step time and eta = 0.09 (RTX 4090), 0.21 (A10), 0.28 (A100), 0.08 (H100) against `peak`.
- Batch per chip: 96 (RTX 4090), 80 (A10), 320 (A100), 320 (H100); single GPU, FP16 mixed precision.
- A student that distils from a Llama-3 teacher must also produce its 128k-token vocabulary. This output layer
  is **not** included in the floor of experiments E1-E4: the floor stays valid, but the hollow advantage is
  understated. The regime map (`map`) does include it.
- Update floor: every FP32 master weight read and written once at peak memory bandwidth, 8 bytes per parameter
  [assumed]; divided across devices (lenient).
- Execution jitter: each part of a step lasts `floor / eta x (1 + 0.005 x Exp(1))` [measured order of magnitude, AgentPerfBench repeats].

## Teacher

- Llama-3.1-8B, 7.5B matmul parameters [model card], on an H100 (A100 in the regime map).
- Honest reply time for a batch: `2 x 7.5e9 x B x L / (peak16 x eta_T)` with `eta_T` = 0.25 (H100), 0.39 (A100),
  the top of the small-batch kernel efficiencies measured in AgentPerfBench [measured]. Large-batch or FP8
  serving can be faster; the regime map and `e4t` sweep 60% of the BF16 peak, 60% of the FP8 peak and the floor.
- Queue: M/M/1 waiting time with load 0, 0.5 or 0.9 [assumed]; only claim counts are affected.
- Teacher check floor: `2 x 7.5e9 x B x L / peak` (fastest rate).

## Labels and link

- Top-32 tokens per position, 6 bytes per entry (int32 token id + FP16 probability) [assumed], no compression.
- Teacher-to-tenant link: 10 Gb/s [assumed].

## Network and watcher

- One-way delays replayed from (i) the jitter of a 300 km PTP-over-WAN link (minimum removed), standing in for a
  wired site link, and (ii) DETERMINISTIC6G commercial 5G sessions 20 (UL) and 19 (DL) [measured]; see DATA.md.
- Minimum one-way delay `d_min = 0` (always safe) [design].
- Each watcher timestamp errs by at most `eps = 0.01 ms`, uniform in `[-eps, eps]`; the worst-case experiment
  `e1w` pushes every error towards rejection instead [assumed: hardware timestamps of a single watcher clock].
- Flows are attributable to tenants by address; START and COMMIT messages are marked.

## Protocol and experiments [design]

- Fresh-label mode: one query per step, one query outstanding.
- Label-reuse mode: `M = 20` labelled batches, each used at most `E_max` = 5 (or 50) times.
- E1: 500 rounds per configuration; deadlines at about 70% of the time an honest tenant needs.
- E3/E4: hollow claim = the largest claim the test accepts at the deadline (cross-checked by exhaustive search).

## Added after the fifth review (8 Dec 2026)
- Clock: accelerators run at most at their rated boost clock (operator-enforced; consumer cards need a locked
  clock limit). A tenant at peak that sets its own pace tolerates only phi_U/phi = 0.2-3.1% overclocking (S4 sweep, s4_headroom.csv);
  a tenant at its measured efficiency would need to run 1/eta = 3.6-12.4x faster to be flagged. Alternatively, a
  headroom h in P keeps soundness under overclocking up to h, at the price of a cap (1+h)/eta.
- Byte counting: label bytes are counted once per TCP sequence number; only the teacher sends labels; it is trusted for their size, not for its computation.
  The simulator models no retransmissions, so results are unaffected.
- Peak-tolerance numbers: min over E1 rows with eta = 1 of v2_min_slack_steps / mean_claim:
  A100 0.53%, H100 0.84%, A10 1.49%, RTX 4090 1.96%.
