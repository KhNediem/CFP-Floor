# Proofs

(Submitted with the paper as supplementary material.)

Full proofs of Propositions 1 and 2 and of the tightness bound in the paper
"Passive Timing Bounds on Claimed Training Work in Federated Distillation at AI-RAN Edge Sites".

## Notation

For tenant *i* (the index is dropped below):

| Symbol | Meaning |
|---|---|
| `P` | sum of the fastest dense floating-point datasheet rates of the declared accelerators, at their rated boost clock |
| `Φ = 6·Θ·B·L` | FLOPs of one training step (2 forward + 4 backward per trained weight and token) |
| `φ = Φ/P` | step floor; forward floor `φ/3`, backward floor `φ^B = 2φ/3` |
| `φ^U` | update floor: 8 bytes per parameter read and written at peak memory bandwidth, divided by the number of devices |
| `φ^BU = φ^B + φ^U` | floor of a full backward pass and update |
| `r = φ^U/φ` | update-to-step ratio (0.2%–3.1% on the chips of the paper) |
| `E` | `E_max`, the maximum number of uses of one labelled batch (1 without label reuse) |
| `t0, u` | watcher timestamps of START and COMMIT |
| `Ĉ_k` | watcher time at which it has seen the complete labels of `k` batches |
| `M̂` | number of labelled batches counted by the watcher among the label bytes stamped up to `u + 2ε − 2d_min`: bytes / (0.99 × fixed label size per batch), rounded down (a batch counts at 99% of its bytes), capped at the `M` batches of the job specification; `Ĉ_k` is likewise the time at which `0.99·k` batch-sizes of bytes have passed |
| `d_min ≥ 0` | lower bound on the one-way delay between the watcher and the tenant |
| `ε` | maximum timestamp error of the watcher |

The deployed test accepts a claim of `N` steps iff

1. **Count:** `N ≤ E·M̂`
2. **Window:** `u − t0 ≥ N·φ + 2d_min − 2ε`
3. **Labels:** for every `k` with `N > E(k−1)`:
   `u − Ĉ_k ≥ (N − E(k−1) − 1)·φ + φ^U + 2d_min − 2ε`

The stricter test of Proposition 2 replaces the step floor `φ` by `φ + φ^U`
in (2) and (3), and `φ^U` by `φ^BU` in (3).

## Assumptions (Section II of the paper)

The paper's assumptions (A1)–(A8), with what each gives the proofs:

- (A1) GPUs run at most at their rated boost clock, which the operator enforces when it
  provisions them. With (A2) and (A7), no step completes faster than `φ` and no update
  faster than `φ^U`.
- (A2) Arithmetic is dense floating point: no step skips part of its computation
  (e.g., structured sparsity).
- (A3) Each step processes a full, padded batch of `B·L` tokens, trains every weight, kept in 32-bit master copies (so the update floor `φ^U`
  reads and writes 32 bits per weight), and starts from the result of the previous step (synchronous training). Hence steps are
  sequential, and the forward pass of step `j+1` cannot start before the update of step `j` ends.
- (A4) An honest teacher computes every request afresh (no response cache). Used only by
  the teacher check, not by the propositions below.
- (A5) Honest soft labels have a fixed size and are not compressed. Only the teacher sends
  labels (it is trusted for their size, not for its computation), and the watcher counts
  label bytes once per TCP sequence number; labels travel over TCP (over QUIC, whose packet
  numbers are encrypted, the watcher cannot deduplicate, and the teacher host would report
  the replies it sends instead; see "Transport and byte counting" below).
- (A6) The watcher attributes traffic to the right tenant, sees at least 99% of the label
  bytes of each batch and stamps them within `ε` of the true time; `d_min` is a lower bound on the watcher-tenant delay.
- (A7) Tenants compute only on their declared, operator-provisioned GPUs.
- (A8) No work before START counts toward a claim: computation starts after START reaches
  the tenant (it needs the model and the seed), and it ends before COMMIT leaves the tenant
  (the hash needs the final model).

One fact of the training model, not an assumption on behavior, is also used:

- (F) The backward pass and the update on a batch need the complete labels of that batch,
  and each labelled batch is used at most `E` times (job specification).

## Proposition 1 (no false alarms)

*Under (A1)–(A8), the deployed test never rejects an honest tenant.*

Let `s` and `e` be the true start and end of the tenant's computation, and let true
times carry no hat.

**Count.** An honest tenant receives the complete labels of every batch it uses, so
at least `M·size` label bytes passed the watcher, where `M` is the number of batches used,
and by (A6) it sees at least `0.99·M·size` of them.
Each of these bytes reached the tenant before COMMIT left it (A8), so it passed the watcher
at a true time at most `u_true − 2d_min` (one delay of at least `d_min` each way); its stamp
is at most `ε` later and `u` at most `ε` earlier than the truth, so it is stamped no later
than `u + 2ε − 2d_min` and is counted. (Counting only up to `u` is not sound: with streamed
labels, the last piece can be stamped after `u`; the independent checks below found such cases.)
The watcher counts each label byte once (by TCP sequence number), so retransmissions,
including those a tenant induces through its acknowledgements, neither raise the count nor make
`Ĉ_k` earlier; the teacher is the only sender (A5), so a tenant cannot pad the labels. Hence
the raw count `⌊bytes / (0.99·size)⌋` is at least `M`, so the capped count `M̂ = min(M, raw count)` equals `M` and, by (F),
`N ≤ E·M = E·M̂`. The cap at `M` stops a tenant from raising its count by requesting labels for
extra batches.

**Window.** START passes the watcher before it reaches the tenant, so
`s ≥ t0_true + d_min ≥ t0 − ε + d_min`. COMMIT leaves the tenant before it passes the watcher,
so `e ≤ u_true − d_min ≤ u + ε − d_min`. By (A1)–(A3) and (A7), the `N` steps run one after
the other, each taking at least `φ`, so `e − s ≥ N·φ`. Combining,
`u − t0 ≥ N·φ + 2d_min − 2ε`.

**Labels.** Fix `k` with `N > E(k−1)` and let `A_k` be the true time at which the
labels of `k` batches are complete *at the tenant*. Labels pass the watcher before the
tenant, so `A_k ≥ Ĉ_k − ε + d_min`. (By (A6) the watcher sees at least 99% of the bytes of each batch
that passed it, hence of the first `k` batches, so `0.99·k` batch-sizes of the bytes it sees have passed no later than all
`k` batches have: the 99% rule can only make `Ĉ_k` earlier, never later.)

Before `A_k`, at most `k−1` batches have complete labels, and each can be used at most
`E` times (F). So at most `E(k−1)` updates can start before `A_k`. Since updates occur
in step order (A3), the update of step `j* = E(k−1)+1` starts at or after `A_k`.
Two cases arise for step `j*`:

- *The step straddles `A_k`*: its forward pass (and possibly part of its backward pass)
  ran before `A_k`. Only its update is certain to follow `A_k`, which takes at least `φ^U` (A1, A7).
- *The step starts after `A_k`*: it takes at least `φ ≥ φ^U` after `A_k`.

In both cases, at least `φ^U` of step `j*` lies after `A_k`. Each of the remaining
`N − j* = N − E(k−1) − 1` steps starts after the previous update ends (A3), hence
after `A_k`, and takes at least `φ`. Therefore

`e − A_k ≥ (N − E(k−1) − 1)·φ + φ^U`.

With `e ≤ u + ε − d_min` and `A_k ≥ Ĉ_k − ε + d_min`, condition (3) follows. ∎

Micro-batching (one update per batch, computed in pieces) does not change the argument:
a step still ends with one update, and its forward pieces can only precede `A_k`
within the straddling step. Gradient accumulation over several batches per update
violates (A3) (a forward pass would not start from the previous update) and is not covered:
a tenant could then run the forward passes of a whole accumulation group before its labels
arrive.

## Proposition 2 (exactness of the stricter test)

*If tenants neither split nor accumulate batches, nor overlap a step's update with its backward
pass (each update follows its backward pass, so a step costs at least `φ + φ^U`), labels arrive in order,
`d_min = ε = 0` and bytes are counted exactly (a batch counts only once all its bytes have
passed, i.e. without the 1% loss tolerance of the deployed count), the stricter test accepts a trace of START, label and COMMIT times
iff an honest tenant whose accelerators run exactly at peak could have produced it.*

**If.** Without splitting or accumulation, every step ends with its own update, so each
step takes at least `φ + φ^U`, and the window condition follows as in Proposition 1.
For the label condition, fix `k` and let `j* = E(k−1)+1`. Batches `1..k−1` allow at most
`E(k−1)` uses, so some step `i ≤ j*` uses a batch whose labels complete at or after `A_k`
(pigeonhole: steps `1..j*` are `E(k−1)+1` uses). The backward pass of step `i` needs those
labels, so at least `φ^B + φ^U = φ^BU` of step `i` follows `A_k`, and each of the
`N − i` later steps starts after the previous update and takes at least `φ + φ^U`. Hence

`e − A_k ≥ (N − i)(φ + φ^U) + φ^BU ≥ (N − E(k−1) − 1)(φ + φ^U) + φ^BU`,

which, with `d_min = ε = 0`, is the stricter label condition. (Note that step `j*` itself
may use an earlier batch with uses left; the pigeonhole step is what makes the bound hold.)

**Only if.** Suppose the stricter test accepts `N`. With in-order labels, let the tenant
use batch `b_j = ⌈j/E⌉` at step `j` (each batch `E` times in a row; the count condition
guarantees `⌈N/E⌉ ≤ M̂` batches exist). Consider the greedy peak-speed schedule:
the forward pass of step `j` starts as soon as update `j−1` ends (`T_0 = t0`), takes
exactly `φ/3` and needs no labels; the backward pass starts as soon as both the
forward pass has ended and the labels of `b_j` are complete; backward and update take
exactly `φ^B + φ^U`. The end time `T_j` of update `j` is

`T_j = max(T_{j−1} + φ/3, C_{b_j}) + φ^BU = max(T_{j−1} + φ + φ^U, C_{b_j} + φ^BU)`.

Unrolling the recursion,

`T_N = max( t0 + N(φ + φ^U),  max_{1≤j≤N} [ C_{⌈j/E⌉} + φ^BU + (N − j)(φ + φ^U) ] )`.

For a fixed batch `k`, the inner term is largest at the first use, `j = E(k−1)+1`, giving
`C_k + φ^BU + (N − E(k−1) − 1)(φ + φ^U)`. With `d_min = ε = 0` watcher and true times
coincide, so `T_N ≤ u` is exactly the stricter window and label conditions. The tenant
then idles until `u`, sends COMMIT, and has produced the observed trace while running
exactly at peak. ∎

## Tightness of the deployed test

*Let `N_d` and `N_e` be the largest claims accepted by the deployed and the stricter
test on the same trace, with `d_min = ε = 0` and the same, exact byte counts (no 1% tolerance). Then `N_d < (1 + r)·N_e + 5/3`; in
particular, the deployed test accepts at most a fraction `r` more steps, plus two.*

Let `N' = ⌊(N_d − 2/3 + r)/(1 + r)⌋`. We show the stricter test accepts `N'`.

- **Count:** `N' ≤ N_d ≤ E·M̂`, since `r ≤ 2/3`.
- **Window:** `N'(φ + φ^U) = N'(1 + r)φ ≤ (N_d − 2/3 + r)φ ≤ N_d·φ ≤ u − t0`.
- **Labels:** fix `k` with `N' > a := E(k−1)`, so also `N_d > a`. Then
  `(N' − a − 1)(1 + r) = N'(1 + r) − (a + 1)(1 + r) ≤ N_d − 2/3 + r − (a + 1) − r(a + 1) ≤ N_d − a − 5/3`.
  Hence
  `(N' − a − 1)(φ + φ^U) + φ^BU ≤ (N_d − a − 5/3)φ + (2/3)φ + rφ = (N_d − a − 1)φ + φ^U ≤ u − Ĉ_k`,
  where the last step is the deployed label condition for `N_d`.

So `N_e ≥ N' > (N_d − 2/3 + r)/(1 + r) − 1`, i.e., `N_d < (1 + r)N_e + 5/3`. ∎

So the deployed test accepts fewer than `r·N_e + 2` more steps than the exact boundary,
where `r = φ^U/φ` is at most 3.1% on the chips of the paper (RTX 4090); 3.1% is this
ratio, not a measured gap. A check over 200,000 random traces
(`E ∈ 1..7`, `M̂ ∈ 1..7`, `r` from 0.2% to 60%) found no violation; the largest value
of `N_d − (1+r)N_e − 5/3` was −0.008.

## Over-claim factor of a hollow tenant (eq. 6)

Under label reuse, a hollow tenant that commits at the deadline `D` is accepted for
about `min(E·M̂, D/φ)` steps (window and count), while an honest tenant with true step
time `c = φ/η` completes about `min(E·M̂, D/c)`. Each count holds up to about one step when `r` and `ε` are small;
for larger `r` the error grows (step 8 below: up to 6.4 steps in random jobs).
The ratio `k = min(E·M̂, D/φ) / min(E·M̂, D/c)` equals 1 when `D/c ≥ E·M̂` (the honest
tenant finishes) and is at most `c/φ = 1/η` otherwise.
Both counts assume that neither tenant waits for labels. An honest tenant that does wait
completes fewer steps, so `k` can exceed `1/η` by slightly more than one step: in the
check below, 1.6 steps at most (A10, `D/T = 0.2`); Fig. 2 of the paper shows the same
(A10 4.78 against `1/η` = 4.73).

## Teacher regimes (without label reuse)

![Over-claim factor of a tenant doing no work against the teacher round trip over the student step floor, τ/φ, for an A100 tenant, without and with label reuse (lines: theory; markers: simulation). Ticks: 64 real teacher/student/GPU setups.](kdsim/figures/fig_v2_regimes.png){width=62%}

Simulation and the analysis of Section III-D agree within 5% across 66 points, and no accepted
claim of a tenant doing no work exceeds `min{E·M̂, D/φ}`. Without label reuse, such a tenant
gains `1/η` = 3.6 while the teacher answers faster than one step floor, whereas counting alone
lets the gain grow as `D/τ`. With label reuse and a fast teacher, the count cap limits the gain
to 2×. Over 64 combinations of an 8B or 70B teacher, students of 0.18B to 3.2B parameters and
the four GPUs, the teacher answers faster than one student step in only 3 at its measured
efficiency and in at most 14 at its floor (`results/v2_regime_map.csv`).

## Counting, timing and both (Fig. 2 of the paper shows `D/T` = 0.1)

`kdsim/s2_ablation.py` judges the trace of a tenant doing no work by four tests on the same
rounds as the paper's simulator: counting all labels of the round (no timestamps), counting the
labels that passed before COMMIT, timing alone (eq. 2 without the count) and the deployed test.
Grid: `D/T` = 0.1 to 1.0, `E_max` = 5 and 50, four GPUs, teacher at its measured efficiency and at
60% of its BF16 peak, 30 rounds per cell (`results/s2_ablation_summary.csv`). No honest round is
rejected, and the deployed test never allows more than either single test. At `D/T` = 0.1,
`E_max` = 50, measured teacher:

| GPU | Count, all labels | Count, before COMMIT | Timing only | Our test | `1/η` |
|---|---|---|---|---|---|
| RTX 4090 | 10.75 | 7.53 | 12.29 | 7.43 | 11.36 |
| A10 | 10.39 | 10.39 | 4.92 | 4.78 | 4.73 |
| A100 | 11.11 | 5.00 | 4.03 | 3.63 | 3.60 |
| H100 | 12.20 | 3.05 | 15.45 | 3.05 | 12.44 |

Counting labels before COMMIT already uses one timestamp; it helps when students wait for labels
(H100, A100), while timing helps when students set their own pace (A10, A100).

## Broken assumptions

`kdsim/s4_violations.py` breaks one assumption at a time, per GPU, in two settings: a tenant
that waits for labels (teacher-paced: `E_max` = 5, teacher at measured efficiency) and one that
sets its own pace (student-paced: `E_max` = 50, fast teacher), deadline 0.7 × the time an honest
tenant needs, at measured efficiency and at peak (`η` = 1), 200 honest rounds per cell.

**Honest tenants that break an assumption** run faster than the floors allow, by a factor `s`.
Prediction: a tenant that sets its own pace is rejected iff `s > c/φ`, i.e. `s > 1/η` at measured
efficiency and `s > 1 + φ_U/φ` at peak (padding removal: iff it skips more than `1 − η` of the
tokens). Thresholds `s` at measured efficiency: 11.36 (RTX 4090), 4.73 (A10), 3.60 (A100), 12.44
(H100); at peak: 1.031, 1.012, 1.002, 1.008. A tenant that waits for labels has extra slack, so
it is never rejected below that threshold and may not be above it. The teacher-side rows below
do not depend on the tenant's efficiency. GPUs with at least one rejected round:

| Violation (assumption) | `s` | Measured, own pace | Measured, waits | Peak, own pace | Peak, waits |
|---|---|---|---|---|---|
| none (control) | 1 | none | none | none | none |
| frozen layers / LoRA, 4 of 6 FLOPs (A2, A3) | 1.5 | none | none | all | all |
| overclock +1% (A1) | 1.01 | none | none | A100 | none |
| overclock +5%, +10% (A1) | 1.05, 1.1 | none | none | all | none |
| overclock +25% (A1) | 1.25 | none | none | all | A10, A100 |
| 2:4 structured sparsity (A2) | 2 | none | none | all | all |
| padding removal, 10% of tokens (A3) | 1.11 | none | none | all | none |
| padding removal, 30% / 50% (A3) | 1.43 / 2 | none | none | all | all |
| padding removal, 75% (A3) | 4 | A100 | none | all | all |

Prediction and simulation agree in every student-paced cell but one: H100 at peak with +1%
(`s` = 1.01 against a threshold of 1.008), which the 0.5% execution jitter of honest steps hides;
without jitter it is rejected, as predicted. No tenant that waits for labels is rejected below
the threshold. At measured efficiency, only removing 75% of the padding on the A100 (`s` = 4 >
`1/η` = 3.6) is caught: a slow tenant has room to hide any of these savings.

**Clock headroom (A1)**, smallest overclock with a rejected honest round, swept 0 to 30% in 1%
steps (`results/s4_headroom.csv`): at peak, a tenant that sets its own pace is rejected from 4%
(RTX 4090), 2% (A10), 1% (A100) and 2% (H100), against predicted thresholds of 3.1, 1.2, 0.2 and
0.8%; one that waits for labels from 28, 24, 24 and 28%. At measured efficiency, none up to 30%
(predicted: 260% to 1,144%).

**Dishonest behaviour.**

- Labels compressed to 90% or 50% of the specified size (A5): an honest tenant is rejected
  exactly when its claim exceeds `E_max` times the batches the watcher counts by COMMIT (the
  prediction holds in every round). At 50%, every round is rejected; at 90%, only rounds that
  claim more than the reduced count (all teacher-paced rounds except on the A10 at measured
  efficiency; no student-paced round, whose claims of about 700 steps stay below the reduced count of 900).
- Teacher cache serving 10, 30 or 50% of replies at no cost (A4): exactly the cached replies are
  flagged, in every round (50 rounds per GPU; 7 to 11%, 29 to 31%, 48 to 52% of replies).
- Teacher faster than its floor (half the floor): every reply flagged.
- Cheaper teacher that delays its replies to the floor of the declared one: never flagged, as
  stated in Section III; timing cannot detect it.

## Modelling sensitivity

`kdsim/s9_sensitivity.py`, label reuse, `E_max` = 50, measured teacher, `D = T/10`, 10 rounds
per point; no honest round is rejected in any of them.

**The student's output layer.** To distil from the Llama-3 teacher, the student must output its
128,256-word vocabulary: 98.5M weights, more than the 85M of the BERT-base body
(`ρ` = 1.16). The paper's student omits it, in the floor and in the honest step alike. Adding
it lengthens the honest step by `φ·ρ/η_out`, where `η_out` is the efficiency of this one large
matrix product. Over-claim `k`:

| GPU | Paper (no layer) | Layer, floor omits it: `η_out` = body / 50% / 80% of FP16 peak | Layer, floor counts it: same three |
|---|---|---|---|
| RTX 4090 | 7.43 | 10.42 / 10.42 / 10.53 | 10.41 / 9.62 / 8.02 |
| A10 | 4.78 | 10.20 / 7.12 / 6.24 | 4.77 / 3.31 / 2.89 |
| A100 | 3.63 | 7.82 / 5.94 / 5.07 | 3.62 / 2.76 / 2.36 |
| H100 | 3.05 | 6.04 / 4.02 / 3.49 | 6.04 / 3.87 / 3.50 |

If the operator's floor omits the layer while honest tenants compute it, `k` rises on every
GPU (to `(c + φρ/η_out)/φ` when time binds). The floor should count it, since the job
specification names the student: then, where time binds (A10, A100), `k` falls to
`(1/η + ρ/η_out)/(1 + ρ)`, at most `1/η` (equal when `η_out = η`); on the RTX 4090 and H100,
whose students wait for labels without the layer, the slower honest step makes labels bind
less, so `k` rises towards that bound. Across GPUs and `η_out`, a floor that counts the layer
gives `k` = 2.4 to 10.4, against 3.0 to 7.4 without the layer.

**Sequence length, batch size and student size**, at the benchmark efficiency of each GPU
(assumed unchanged; the benchmark measures only BERT-base at `L` = 384):

| GPU | `L` = 128 … 512 | `B` × 0.5 … × 2 | BERT-small (28M) | BERT-base (85M) | BERT-large (302M) | `1/η` |
|---|---|---|---|---|---|---|
| RTX 4090 | 7.42 – 7.43 | 7.43 | 2.50 | 7.43 | 10.22 | 11.36 |
| A10 | 4.77 – 4.79 | 4.78 – 4.79 | 4.75 | 4.79 | 4.75 | 4.73 |
| A100 | 3.63 | 3.63 | 1.87 | 3.63 | 3.62 | 3.60 |
| H100 | 3.05 | 3.05 | 1.82 | 3.05 | 9.51 | 12.44 |

`L` and `B` scale the teacher's and the student's work alike, so `k` barely moves. Student size
moves the balance: a small student waits for labels and `k` falls; a large one sets its own pace
and `k` approaches `1/η` (RTX 4090 10.2, H100 9.5). The paper's 3.0–7.4× is for BERT-base.

## A fixed margin instead of the floor (illustration)

`kdsim/s5_margin.py` compares our test with a simpler one that skips the physical floor and
accepts any claim up to a margin `c` over what a tenant at the benchmark efficiency `η_b` of
Table III would compute in the round: `N ≤ c·η_b·(u − t0)/φ`, with the same count (`c = 1/η_b`
gives our window check). False alarms are measured on 2,000 honest rounds per GPU from two
populations of honest tenants, whose efficiency is log-uniform within a factor 2 of the
benchmark ("narrow") or from half the benchmark up to the peak ("wide"); the over-claim of a
tenant doing no work comes from the rounds of Fig. 2 (`E_max` = 50, `D = T/10`, measured teacher).
This illustrates a trade-off; it is not a comparison with the state of the art.

![Honest rounds rejected by the margin test against the over-claim it allows, as the margin `c` grows, for two populations of honest tenants; our test (dot) rejects none.](kdsim/figures/fig_s5_margin.png){width=100%}

| GPU | Our test: `k` (false alarms) | Margin, narrow: zero alarms from `c` | its `k` | Margin, wide: zero alarms from `c` | its `k` |
|---|---|---|---|---|---|
| RTX 4090 | 7.43 (0) | 1.86 | 2.09 | 6.85 | 7.46 |
| A10 | 4.78 (0) | 1.93 | 2.02 | 4.51 | 4.73 |
| A100 | 3.63 (0) | 1.79 | 2.03 | 3.21 | 3.61 |
| H100 | 3.05 (0) | 1.62 | 2.12 | 2.53 | 3.05 |

If the operator knew that honest tenants never run more than twice as fast as the benchmark,
a margin of about 2 would cap a tenant doing no work at about 2×, well below our test. Every
honest tenant that runs faster, e.g. with better software, would then be rejected, and the
guarantee rests on that knowledge. When honest tenants may run up to the peak, the margin
needed to reject none of these 2,000 rounds gives the same over-claim as our test (within
0.05), but only for this sample: a tenant at the peak that sets its own pace needs `c = 1/η_b`
(here, tenants wait for labels at `D = T/10`, so none reaches it). Our test needs no assumption
about how fast honest tenants are.

## Network and timestamp sensitivity

`kdsim/s10_network.py`, label reuse, `E_max` = 50, measured teacher, `D = T/10`, four GPUs, 20
rounds per cell.

**Grid** (324 cells, 6,480 honest rounds): path (exactly `d_min`, the wired PTP trace, the
commercial 5G trace) × `d_min` (0, 0.05, 0.5 ms) × teacher load (0, 0.5, 0.9) × timestamp
error bound `ε` (0.01, 0.03, 0.1 ms, i.e. 1×, 3× and 10× the paper's). No honest round is
rejected. The same rounds are replayed for every `ε`: raising `ε` from 0.01 to 0.1 ms adds at
most one step to the claim of a tenant doing no work with every timestamp error in its favour,
never more than the analytic bound `4(ε − 0.01 ms)/φ + 1` (stamps and the test's tolerance each
grow by `2(ε − 0.01 ms)`). With an idle teacher, its over-claim moves by at most 0.06 across
paths, `d_min` and `ε` (RTX 4090 7.37 to 7.43, A10 4.77 to 4.79, A100 3.62 to 3.63, H100 3.05).
With a loaded teacher, `k` ranges from 1.0 to 36.5 at load 0.9: the honest tenant here requests
one batch ahead and waits in the teacher's queue at every batch, while a tenant doing no work
requests all labels at START. Against the best honest tenant, which also requests early, no
strategy gains more than the slack (step 7 below); the accepted claim never exceeds the window
and count bounds.

**Skew beyond `ε`** (the test still assumes `ε` = 0.01 ms; wired path):

| Skew `δ` | Extra steps of a tenant doing no work (max over GPUs) | Analytic bound `2(δ + ε)/φ + 1` | Honest rounds rejected (skew against them) |
|---|---|---|---|
| 0 to 1 ms | 0 | 1.00 to 1.07 | 0 |
| 10 ms | 1 (RTX 4090) | 1.10 to 1.70 | 0 |
| 100 ms | 7 (RTX 4090), 1 (A10, A100), 0 (H100) | 2.0 to 8.0 | at peak: all on RTX 4090 and H100; none on A10 and A100 |

Skews up to 1 ms, 100 times `ε`, change nothing. A skew in the tenant's favour never adds more
than the analytic bound. A skew of 100 ms against an honest tenant at peak rejects it on the
GPUs with short steps (`φ` ≈ 30 ms), whose margins of Table III are 0.33 to 0.69 steps; on the
A10 and A100, the honest tenant waits for labels in this setting and keeps enough slack.

## Transport and byte counting

`kdsim/s12_transport.py` multiplies the label bytes the watcher sees by a factor `f` on the rounds
of Fig. 2 (`E_max` = 5 and 50, four GPUs, all deadlines, 1,440 rounds per case) and reports honest
rejections, the error in `M̂` and the over-claim `k` of a tenant doing no work.

| Case | `f` | Honest rejections | `M̂` error (batches) | Effect on `k` |
|---|---|---|---|---|
| TCP retransmissions and duplicates, deduplicated by sequence number | 1 | 0 | 0 | none |
| TCP, 5% retransmitted and not deduplicated | 1.05 | 0 | 0 to +1 | none |
| TLS 1.3 framing (21 bytes per 16 KiB record) | 1.0013 | 0 | 0 | none |
| capture loss 0.1% / 1% at the switch | 0.999 / 0.99 | 0 | 0 | none |
| QUIC, retransmissions provoked by the tenant | 1.25 to 3 | 0 | up to +12 | up to +5.4 |

**Over-counting never rejects.** The count is rounded down, `⌊bytes/(0.99·size)⌋`, but extra
bytes can only raise it and make each `Ĉ_k` earlier, so over-counting only loosens the count
and the label check: no honest round is rejected in any over-counting case above. Retransmissions
are modelled as extra bytes here; their timing (a tenant withholding ACKs) is step 7's
"withheld ACKs" strategy.

**Capture loss.** With a count that needs every byte of a batch, a loss of only 0.1% made the
count one batch short whenever all `M` batches were counted, and honest tenants using all of
them were rejected (23 of 48 settings, every round). The deployed count therefore counts a
batch at 99% of its bytes (`M̂` and `Ĉ_k` above), which tolerates a capture loss of up to 1% in each batch. These runs remove the same share from every
batch. A loss bunched in one batch can break the rule: if the watcher misses more than 1% of batch 1
but sees all of batch 2, `Ĉ_1` moves to the arrival of batch 2, and under label reuse an honest tenant
can then fail the label check for `k` = 1, although 99% of all label bytes were seen. This is why (A6)
asks for 99% of each batch, not 99% overall. A watcher that cannot guarantee this should fall back to
the exact count, or report the batch as incomplete.
Since `M` < 100, the rule never adds a batch to an exact count; it only moves `Ĉ_k` earlier by
at most `k`% of one label transfer. All checks of this supplement were re-run with it: the
results are unchanged except for the margins of Table III (up to +0.1 steps), 17 points of the
teacher-regime figure without label reuse (up to +1%, still within 5% of theory), three
clock-headroom thresholds of tenants that wait for labels (+1 to +4%), and one cell of P4
(+0.05). The paper's Fig. 2 numbers are byte-identical.

**QUIC.** QUIC encrypts its packet numbers, so the watcher cannot tell a retransmitted packet
from a new one. A tenant that provokes retransmissions (by dropping or delaying ACKs) inflates
its count: at `D/T` = 0.1, `E_max` = 50, the over-claim rises on the H100 from 3.05 to 5.96
(2× the bytes) and 8.40 (3×), and on the RTX 4090 from 7.43 to 10.75; the A10 and A100,
whose claims are bounded by timing rather than by the count, are unaffected. The paper
therefore counts labels over TCP only; over QUIC, the teacher host (trusted for its label
sizes and not colluding with tenants) would report the replies it sends.

## What each party sees

Who can see what in one round, from Section II of the paper (Table II there). Tenants query the
teacher with batches of a public transfer set, selected by the round's seed, so their private data
never leave them. START and COMMIT are encrypted (TLS); the watcher marks them by their flow but
cannot read them, so it does not see the claim or the model hash in COMMIT. "Own" means only the
traffic or data that party sends or receives itself.

| Party | Times | Sizes | Flows | Label bytes | Claim | Hash | Requests | Weights |
|---|---|---|---|---|---|---|---|---|
| Watcher (switch) | all | all | all | yes | no | no | no | no |
| xApp | per tenant | no | no | yes | yes | no | no | no |
| FL server | own | own | own | no | yes | yes | no | yes |
| Teacher host | own | own | own | yes | no | no | public | no |

Watcher: all packets of the site, attributed to tenants by address, START and COMMIT marked;
label bytes counted once per TCP sequence number; the model hash travels in the encrypted COMMIT.
xApp: per tenant, START, COMMIT and label reply times and label bytes from the watcher, the claim
from the FL server. FL server: the global model and the uploaded copies. Teacher host: it produces
the labels and sees only the public transfer-set batches it is sent.

**The records carry no information about the data's content.** By (A3), every step processes a
full, padded batch of `B·L` tokens, and by (A5) every label reply has the size fixed by the job
specification. The START, COMMIT and label times and the label bytes therefore depend only on
the job specification (known to the operator), the network and the tenant's efficiency, never
on what its data contain. Beyond the work done, which the test exists to bound, they reveal when
the tenant is active, how many labels it fetched, and the efficiency of its GPUs; "What an observer
learns about efficiency" below measures the last. Any rounding of these records in the tenant's
favour keeps the test sound ("Rounding the watcher's records" below). This is reduced exposure by
design, not a formal privacy guarantee.

The xApp that runs the test receives only what it needs: per tenant, START and COMMIT times, label
reply times and label bytes from the watcher; the claim `N_i` and the job specification from the FL
server. The test adds no party that sees data, labels or models.

## What the watcher must record

`kdsim/p2_ladder.py` re-runs all rounds of the grid above (label reuse, `E_max` = 5 and 50, teacher measured
and at 60% of BF16 peak, 30 rounds per cell, 2,880 rounds) with three watcher levels. L1 keeps START, COMMIT and the label bytes received
by COMMIT, so the test keeps the count and the window (eq. 2) but loses the per-batch label check
(eq. 3). L2 adds the arrival time of each label reply, rounded down to `δ`; rounding earlier only
loosens the test, so it stays sound; L2 keeps the exact L1 byte count, so a claim must pass
both. L3 is the full record. No honest round is rejected at any level, and a coarser record
never gives a smaller over-claim. Over-claim `k` at `D/T` = 0.1, `E_max` = 50, measured teacher:

| GPU | L1 | L2, `δ` = 1 s | L2, 100 ms | L2, 10 ms | L2, 1 ms | L3 |
|---|---|---|---|---|---|---|
| RTX 4090 | 7.53 | 7.53 | 7.46 | 7.43 | 7.43 | 7.43 |
| A10 | 4.92 | 4.85 | 4.78 | 4.78 | 4.78 | 4.78 |
| A100 | 4.03 | 3.66 | 3.63 | 3.63 | 3.63 | 3.63 |
| H100 | 3.05 | 3.05 | 3.05 | 3.05 | 3.05 | 3.05 |

Over the whole grid, rounding to 1 ms gives exactly the full record's `k` and 10 ms at most
0.001 more; L1 gives at most 0.6 more (A100, `E_max` = 5, `D/T` = 0.1: 2.0 against 1.4). From
`D/T` = 0.3 on, L1 and L3 differ only in three cells (A100 with the faster teacher and
`E_max` = 5 at 0.3 and 0.5; H100 at 0.3: L1 2.81, L3 2.73).
These numbers are for a tenant doing no work under label reuse; the label check matters more
when labels gate every step (no reuse) and for the strategies of Step 7 below.

## Rounding the watcher's records

`kdsim/p4_coarsening.py` stores coarser records at a resolution `Δ`, with no random noise: START
and every label reply time rounded down, COMMIT rounded up, and the count of labelled batches
rounded up to a whole batch (then capped at `M`). Every rounding goes the tenant's way, so the
test stays sound; the price is a larger over-claim. This is a reduction of granularity, not a
privacy guarantee; "What an observer learns about efficiency" below measures what it hides.

Soundness, on the 100,000 random cases of step 5 below (four tenant types, two watcher views,
`Δ` = 1 ms to 10 s, 1,000,000 rows): the claim of the exact search is accepted in every row. The
extra accepted steps never exceed `2Δ/φ + E_max` (START and COMMIT each move by up to `Δ`; the
count may round up by one batch); for `Δ` up to 100 ms and where the job's cap does not bind, they average 0.62 to 0.84
`Δ/φ`; at 1 s and 10 s the cap binds in almost every case.

Cost on the whole grid of "Counting, timing and both" (2,880 rounds, no honest round rejected at any `Δ`); over-claim `k` at
`D/T` = 0.1, `E_max` = 50, measured teacher:

| GPU | `φ` (ms) | full record | `Δ` = 10 ms | 100 ms | 1 s | 10 s |
|---|---|---|---|---|---|---|
| RTX 4090 | 28.5 | 7.43 | 7.43 | 7.48 | 7.53 | 9.14 |
| A10 | 125.3 | 4.78 | 4.78 | 4.79 | 4.89 | 4.97 |
| A100 | 200.9 | 3.63 | 3.63 | 3.63 | 3.66 | 4.42 |
| H100 | 31.7 | 3.05 | 3.05 | 3.05 | 3.05 | 3.66 |

With `E_max` = 50, rounding to 1 s adds at most 0.12 to `k` over all deadlines and both
teachers, because a round lasts seconds to minutes. In the shortest rounds (`E_max` = 5,
honest tenants finishing about 5 steps), it adds up to 0.7 (A100, `D/T` = 0.1: 1.4 to 2.0).
10 ms never adds more than 0.001. Rounding to 10 s adds up to 1.71 with `E_max` = 50 (RTX 4090,
`D/T` = 0.1: 7.43 to 9.14) and up to 5.0 with `E_max` = 5 (RTX 4090, faster teacher, `D/T` = 0.1:
2.1 to 7.1). The extra steps stay within `2Δ/φ + E_max` in every round.

## What an observer learns about efficiency

`kdsim/p3_efficiency_attack.py` asks whether an observer of the watcher's record can infer a
tenant's GPU efficiency `η`. Data: honest rounds of the paper's simulator, four GPUs, wired and 5G
paths, label reuse with `E_max` = 5 and 50, measured teacher; each tenant draws `η` log-uniformly
within a factor 2 of its GPU's measured value (capped at 1), and the deadline is a random fraction
0.1 to 1.5 of the time `T` an honest tenant at the measured `η` needs, so some tenants are stopped by
the deadline and some finish early. Rounds last 30 s to 8.5 min (10th to 90th percentile). The
attacker knows the declared GPU (hence `φ`), `E_max` and `M`, and sees the record and the claim `N`.
Features: `(u − t0)/(Nφ)`, the median and spread of the label inter-arrival gaps over `φ`, `N/(E_max M)`,
the window over `φ`, the path and `E_max`. A random forest (200 trees) estimates `log η`, and a second
one the efficiency tercile. Baselines: the GPU's mean `log η`, and its most common tercile. Five
seeds, 1,600 rounds each, 70% for training and 30% for testing (no round in both). Mean and 95%
confidence interval over the seeds (`results/p3_attack_summary.csv`):

| Record rounded to `Δ` | Relative error of `η`, attacker | baseline | Tercile accuracy, attacker | baseline |
|---|---|---|---|---|
| exact | 7.0% ± 0.1 | 36.2% ± 0.7 | 85.0% ± 1.4 | 32.5% ± 1.8 |
| 10 ms | 6.7% ± 0.1 | 36.2% ± 0.7 | 86.1% ± 1.3 | 32.5% ± 1.8 |
| 100 ms | 6.8% ± 0.3 | 36.2% ± 0.7 | 86.1% ± 1.1 | 32.5% ± 1.8 |
| 1 s | 8.8% ± 0.8 | 36.2% ± 0.7 | 82.3% ± 1.3 | 32.5% ± 1.8 |
| 10 s | 16.1% ± 0.5 | 36.2% ± 0.7 | 72.3% ± 1.9 | 32.5% ± 1.8 |

The attack succeeds: an honest step lasts `φ/η`, so the window per claimed step gives `η` away.
As a control, the same attacker trained on efficiencies shuffled within each GPU does no better
than the baseline (37.1% error, 34.4% accuracy, one seed). Rounding (above) is sound at every `Δ`
and lowers the attacker's gain over the baseline from 52.5 to 39.8 points at 10 s, for 0.82 more
steps of over-claim per honest step (mean over the four GPUs, `E_max` = 50, `D/T` = 0.1; Fig. 3 of
the paper, `kdsim/plot_fig_privacy.py`). Because rounds last minutes, rounding reduces this exposure
but cannot remove it: the claim the tenant is paid for, together with the round's length, reveals
its speed.

## Independent checks

These checks were written separately from the simulator of the paper, and were re-run with the 99% count rule of "Transport and byte counting" above; every number below holds with it. They test the
statements of the propositions above on random cases; they do not replace the proofs. The code is in `kdsim/` (files `s1_step*.py`,
`oracle_s1.py`, `closed_form.py`, tests in `kdsim/tests/`, 54 tests). Every result file is
in `kdsim/results/`. Steps 3, 4, 7 and 8 also plant bugs in the test or in the search and check that
they are caught.

| Step | What is checked | Size | Result |
|--|------------------|--------|----------|
| 1 | Generator of random watcher records, one seed per record | 100,000 records | re-generation identical in 60/60 samples |
| 2 | Acceptance is monotone: if a claim `N` passes, every smaller claim passes | 14.7 M checks | 0 violations; 0 false alarms in 49,816 honest records |
| 3 | A closed form of the largest accepted claim equals the real test | 200,000 comparisons | 0 mismatches; off-by-one bug caught 8,000/8,000 |
| 4 | An exact search (dynamic programming over batch use counts) for the most steps a peak-speed tenant can finish, written without the test's code | 13 tests + 60 cases with `M` = 4, `E` = 3 | planted bugs caught; agrees with plain enumeration of every batch sequence (answers up to 5 steps; larger ones are too slow to enumerate) |
| 5 | Soundness (no honest claim rejected) and tightness (no claim above the exact search plus the slack of Section III, widened by what timestamp errors and delays allow) with micro-batching, prefetching, streamed labels, timestamp errors up to `0.3φ`, duplicate replies | 400,000 cases, 2 watcher views each (800,000 rows) | 0 soundness failures; with `ε` = 0 and fixed delays (60,006 rows), Proposition 2 exact and the slack bound `r·N + 2` hold in all; overall, 98.8% at most `r·N + 2` above the exact search and 100% within it plus the timing allowance |
| 6 | Labels streamed in `m` = 2 to 32 pieces, and one piece per sample (`m` = 80, 96, 320, the batch sizes of the paper) | 800,000 cases, 2 views each (1,600,000 rows) | 0 soundness failures; mean gap 0.42 to 0.47 steps; 100% within `r·N + 2` plus the timing allowance |
| 7 | Ten tenant strategies (hollow, useless work, partial work, lazy, prefetch, streaming, withheld ACKs, duplicate requests, work before START on a stale model, work before START then early COMMIT), three watcher views (random, worst, lucky errors) | 3,000,000 rows + 12,000 in the paper's setting | 38% of rows accept 1 to 9 steps more than the best honest tenant could finish, all within the slack `r·N + 2` plus the timing allowance (46,596 rows need the allowance); 0 above `min{E·M, D/φ}` in the paper's setting |
| 8 | A rational tenant paid per accepted step and charged per real step, choosing how much real work to do | 500,000 rows + 480 rounds in the paper's setting | doing no work is always its best choice; paper's setting: `k ≤ 1/η + 1/N` in all 480 rounds (honest tenant that does not wait); random jobs: `k` exceeds `1/η` in 28% of jobs, by up to 6.4 steps (one honest step, `k` = 12 against `1/η` = 5.6), from the factor `1 + r` and the slack of 2 steps plus the timing allowance; always within `(1+r)/η` plus that slack over `N` |

What the checks found:

- **Step 5:** an error in the label count `M̂`. Counting label bytes only up to COMMIT
  `u` rejected honest tenants with streamed labels and large timestamp errors (23 of
  800,000 rows). The count now runs up to `u + 2ε − 2d_min`, as in the paper and in
  the proof of Proposition 1 above. The paper's results did not change: with `ε` = 0.01 ms
  and `d_min` = 0, all seven result files are byte-identical.
- **Step 7:** the deployed test accepts more than the exact search in 38% of rows, by the slack
  of Section III (up to `r·N + 2` steps) and, when timestamps are off or delays exceed `d_min`, by
  the timing allowance. No strategy gets more than this slack.
- **Step 7:** duplicate requests can get labels earlier by racing the network jitter.
  An honest tenant that also duplicates its requests gets the same labels, so the
  benchmark is the best honest tenant with the same label arrivals; against it, no
  strategy gains.
- **Step 7:** work before START counts within the timing slack only. This is assumption (A8).
- **Step 8:** an honest tenant that waits for labels makes `k` exceed `1/η` by at most
  1.6 steps (see the over-claim factor above).
  In random jobs, where `r` reaches 50% and timestamp errors `0.3φ`, `k` exceeds `1/η` by the
  factor `1 + r` and the slack, by up to 6.4 steps; `1/η` holds only up to this slack.

Limits of the checks: they are timing-only (no learning), use one teacher at a time,
and take the floors of Section III as given (assumptions A1 to A8).
