# Proofs

(Submitted with the paper as supplementary material.)

Full proofs of Propositions 1 and 2 and of the tightness bound in the paper
"Passive Timing Bounds on Claimed Training Work in Federated Distillation over O-RAN".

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
| `M̂` | number of labelled batches counted by the watcher (bytes / fixed label size per batch), capped at the `M` batches of the job specification |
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

- A1. The tenant computes only on its declared, operator-provisioned accelerators,
  in floating point, without structured sparsity, and at most at the rated boost clock
  (the operator enforces this at provisioning; consumer cards need a locked clock limit). Hence no step completes faster than `φ`
  and no update faster than `φ^U`.
- A2. Every step processes all `B·L` tokens, trains every weight, and starts from
  the previous update (synchronous training). Hence steps are sequential, and the
  forward pass of step `j+1` cannot start before the update of step `j` ends.
- A3. The backward pass and the update on a batch need the complete labels of that
  batch. Each labelled batch is used at most `E` times.
- A4. Labels of a batch have a fixed size and are not compressed. Only the trusted teacher
  sends labels, and the watcher counts label bytes once per TCP sequence number.
- A5. Computation starts after START reaches the tenant (it needs the model key and
  seed) and ends before COMMIT leaves it (the hash needs the final model).

## Proposition 1 (no false alarms)

*Under A1–A5, the deployed test never rejects an honest tenant.*

Let `s` and `e` be the true start and end of the tenant's computation, and let true
times carry no hat.

**Count.** An honest tenant receives the complete labels of every batch it uses, so
the watcher sees at least `M·size` label bytes, where `M` is the number of batches used.
The watcher counts each label byte once (by TCP sequence number), so retransmissions,
including those a tenant induces through its acknowledgements, neither raise the count nor make
`Ĉ_k` earlier; the trusted teacher is the only sender, so a tenant cannot pad the labels. Hence
the raw count is at least `M`, so the capped count `M̂ = min(M, raw count)` equals `M` and, by A3,
`N ≤ E·M = E·M̂`. The cap at `M` stops a tenant from raising its count by requesting labels for
extra batches.

**Window.** START passes the watcher before it reaches the tenant, so
`s ≥ t0_true + d_min ≥ t0 − ε + d_min`. COMMIT leaves the tenant before it passes the watcher,
so `e ≤ u_true − d_min ≤ u + ε − d_min`. By A1 and A2, the `N` steps run one after
the other, each taking at least `φ`, so `e − s ≥ N·φ`. Combining,
`u − t0 ≥ N·φ + 2d_min − 2ε`.

**Labels.** Fix `k` with `N > E(k−1)` and let `A_k` be the true time at which the
labels of `k` batches are complete *at the tenant*. Labels pass the watcher before the
tenant, so `A_k ≥ Ĉ_k − ε + d_min`.

Before `A_k`, at most `k−1` batches have complete labels, and each can be used at most
`E` times (A3). So at most `E(k−1)` updates can start before `A_k`. Since updates occur
in step order (A2), the update of step `j* = E(k−1)+1` starts at or after `A_k`.
Two cases arise for step `j*`:

- *The step straddles `A_k`*: its forward pass (and possibly part of its backward pass)
  ran before `A_k`. Only its update is certain to follow `A_k`, which takes at least `φ^U` (A1).
- *The step starts after `A_k`*: it takes at least `φ ≥ φ^U` after `A_k`.

In both cases, at least `φ^U` of step `j*` lies after `A_k`. Each of the remaining
`N − j* = N − E(k−1) − 1` steps starts after the previous update ends (A2), hence
after `A_k`, and takes at least `φ`. Therefore

`e − A_k ≥ (N − E(k−1) − 1)·φ + φ^U`.

With `e ≤ u + ε − d_min` and `A_k ≥ Ĉ_k − ε + d_min`, condition (3) follows. ∎

Micro-batching (one update per batch, computed in pieces) does not change the argument:
a step still ends with one update, and its forward pieces can only precede `A_k`
within the straddling step. Gradient accumulation over several batches per update
violates A2 (a forward pass would not start from the previous update) and is not covered:
a tenant could then run the forward passes of a whole accumulation group before its labels
arrive.

## Proposition 2 (exactness of the stricter test)

*If tenants neither split nor accumulate batches, labels arrive in order and
`d_min = ε = 0`, the stricter test accepts a trace of START, label and COMMIT times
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
test on the same trace, with `d_min = ε = 0`. Then `N_d < (1 + r)·N_e + 5/3`; in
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

With `r ≤ 3.1%` on the chips of the paper, the deployed test accepts at most 3.1%
more steps, plus two, than the exact boundary. A check over 200,000 random traces
(`E ∈ 1..7`, `M̂ ∈ 1..7`, `r` from 0.2% to 60%) found no violation; the largest value
of `N_d − (1+r)N_e − 5/3` was −0.008.

## Over-claim factor of a hollow tenant (eq. 6)

Under label reuse, a hollow tenant that commits at the deadline `D` is accepted for
about `min(E·M̂, D/φ)` steps (window and count), while an honest tenant with true step
time `c = φ/η` completes about `min(E·M̂, D/c)`. Each count holds up to one step.
The ratio `k = min(E·M̂, D/φ) / min(E·M̂, D/c)` equals 1 when `D/c ≥ E·M̂` (the honest
tenant finishes) and is at most `c/φ = 1/η` otherwise.
