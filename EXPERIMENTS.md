# FLOOR experiments: design and audit history

The simulator implements the model of the letter (Sections II-III). An earlier (v1) design is not included in this
repository; its test survives only as the "gap test" baseline (`referee_v2.check_v1`), which the letter shows to be
unsound. The table below records why each v1 choice was replaced.

## Audit of the proposed experiments

| Exp. | Risk found | Decision |
|---|---|---|
| E1 soundness | Circular if honest traces are generated from the test's formulas | `events.py` plays out every forward, backward and update with overlap, micro-batching, jitter and real delays; it never calls `referee_v2`. Report the minimum slack (ms), not only "0 rejections" |
| E1 timestamps | v1 used unbounded Laplace errors, which contradicts a deterministic guarantee | Uniform errors in [-EPS, EPS] [asm: hardware timestamping] |
| E1b violations | — | Inject each violation (undeclared accelerator, compressed labels, teacher caching) into the same engine; report false-alarm rates |
| E2 boundary | Deterministic by construction, so trivial as a "result" | Kept as automated checks in `tests/test_v2.py` and one sentence in the paper |
| E3 regimes | The hollow maximum is defined by the test (correct), while the honest count must be independent | Honest count from the execution engine; hollow maximum = largest claim accepted by the deadline. The pace ratio tau/phi is **swept**; realistic chip pairs are only marked (regime map) |
| Teacher load | The Azure trace is no longer cited | M/M/1 waiting time at fixed loads [asm] |
| Label size, link | [unk] | TOPK = 32, 6 bytes per entry, 10 Gb/s [asm]; they only affect the label transfer time |
| Teacher batch | v1 used 32 sequences while students used 80–320 | A reply covers the tenant's batch B |
| Statistics | v1 Monte Carlo framing | Not needed for soundness; E3 uses a few repetitions only to show the effect of delays |

## Experiments

- **E1** — honest variants × modes × paths × chips. Report rejections under v2 (expected 0) and the minimum slack, and rejections under the v1 test on the same traces (fresh mode). → RQ1
- **E1b** — the three violations: false alarms appear, which documents the failure modes. → RQ1
- **E2** — tests only: a smart hollow tenant is accepted at its earliest commit and rejected just before it; a naive hollow tenant is rejected. → RQ2
- **E3** — hollow advantage k against tau/phi (fresh vs reuse) and against the deadline (reuse); simulation vs `theory_v2`. → RQ3, main figure
- **E4** — the cap per chip under reuse with time-limited honest tenants; simulation vs 1/eta. A consistency check, not validation. → RQ4
- **Regime map** — derived arithmetic only (no simulation): tau/phi for each teacher/student chip pair at the floor and at the measured kernel eta_T.

Run order (not yet run): `python -m pytest -q tests/test_v2.py`, then `python run_v2.py --quick`, then `python run_v2.py`.

## v2 assumptions (all in config.py)
- [asm] Watcher timestamp error bounded, uniform in [-0.01, 0.01] ms (hardware timestamping).
- [design] d_min = 0 (always safe).
- [asm] Soft labels: top-32 entries per token, 6 bytes each, fixed size, no compression; 10 Gb/s teacher -> tenant link.
- [derived] Update floor: every FP32 parameter read and written once (8 bytes/param over the aggregate bandwidth).
- [asm] Teacher load: M/M/1 waiting time at utilisation 0, 0.5, 0.9 (no trace cited).
- [pub, upper bound] Teacher compute: floor / kernel-level eta_T (H100 0.25), for the tenant's whole batch.
- [pub->der] Student eta from Lambda throughput; honest step = floors / eta, split forward/backward/update.
- [design] Reuse: M = 20 batches, E_max = 5 (E1, E3) and 5 or 50 (E4); fresh: up to 40 queries (E1).
- [design] Honest jitter J >= 0 (exponential, 0.5 %): only ever makes honest steps longer.

## Known modelling limits (state them in the paper)
- No gradient accumulation in the engine (the test is sound for it; the exact variant excludes it).
- Reply bytes are modelled as passing the watcher linearly between the first and the last byte.
- The teacher's own network path is folded into its reply time.

## Audit of 5 Dec 2026 and what changed

Findings (results of the first full run):
1. Float rounding made the boundary COMMIT fail the test by ~1e-11 ms, so the cheater search under-counted
   (E3a fresh showed k < 1). Fixed in `referee_v2.earliest_commit`; regression test added.
2. E1's "smallest margin" came from rounds claiming 0 steps; deadlines ignored teacher load (honest tenants
   claimed ~3 of 40 steps at load 0.9). Now: margins in student steps over rounds claiming >= 1 step;
   deadlines include the mean M/M/1 wait; every round now claims >= 1 step (55-84 % of the cap).
3. E1 only had slow teachers, so the tight window term was never exercised. Added student-paced cells (fast
   teacher, E_max = 50 under reuse) with eta = measured, 0.9 and 1.0 (a tenant at peak).
4. E1b ran undeclared accelerators with a slow teacher, which hides the tenant's speed. Now a sweep of the
   effective eta in a teacher-paced and a student-paced setting.
5. The floor used the 16-bit peak; FP8 (H100, Ada) and FP16-accumulate (Ada) are up to 2x faster, so an honest
   tenant choosing them could be rejected. The floor now uses the fastest dense floating-point rate (`peak`);
   efficiencies of the honest teacher still refer to `peak16`. Assumptions stated: no 2:4 sparsity, no integer
   training. Effect: 1/eta becomes 5.68 (RTX 4090) and 12.44 (H100); A10 and A100 unchanged.
6. The regime map only covered BERT-base. Now 2 teachers x 4 students x 2 teacher chips x 4 student chips.
7. E4 used one deadline (half the job), so its k was a choice, not a finding. Now a sweep of the deadline
   relative to the simulated time of the whole job.
8. E3/E4 report the hard limit min(E_max M, D/phi) on any accepted claim; the ratio to an honest tenant can
   exceed 1/eta by ~1-5 % in short rounds because the honest tenant loses part of a step at the edges.

Independent checks run in the audit: brute-force search over every claim N (accepted at the deadline iff the
test passes at u = D) agrees with `hollow_max_claim` on all E3 and E4 cases checked (0 mismatches); honest step
times equal batch / Lambda throughput; datasheet peaks and BERT parameter counts re-checked.

## Audit v6 (7 Dec 2026) and what changed
No critical finding; code changes:
1. `e1w` (`results/v2_e1_worst.csv`): worst case for soundness, i.e. no path delay, every timestamp error pushed
   towards rejection, no jitter, eta = measured and 1, 4 chips x 4 teacher speeds x 6 behaviours x 3 deadlines.
   Result: 0 rejections in 5 760 rounds, smallest slack 2.24 ms.
2. Regime map: students now count their output layer over the teacher's 128k vocabulary (a student must produce
   it to distil from Llama-3), and the teacher speed is swept over four scenarios (`TEACHER_SCENARIOS`).
   Fresh-label timing can help in 3 / 5 / 9 / 16 of 64 pairs (kernel efficiency / 60% BF16 / 60% FP8 / floor).
3. `e4t` (`results/v2_e4_teacher_sens.csv`): E4 with a teacher at 60% of the BF16 peak. Only the H100 row moves:
   k at D/T = 0.1 rises from 3.0 to 6.5 (its student no longer waits for labels); other chips within 0.03.
4. E1, E1b, E3, E4 unchanged (re-run byte-identical). 25 unit tests pass.
Known and stated in the letter: the simulator is timing-only (no learning); honest steps never beat their floors by
construction, so E1 verifies the test's bookkeeping, while the physical guarantee rests on the assumptions of
Proposition 1 (full B x L tokens per step, every weight trained, synchronous steps, floating point, no sparsity).

## Second review (7 Dec 2026) and what changed
1. RTX 4090 `peak` corrected from 330.3 to 660.6 TFLOP/s (datasheet FP8 rate, the fastest dense floating-point rate).
   All experiments re-run. RTX 4090: eta 0.088, 1/eta 11.4, phi 28.5 ms, phi_U/phi 3.07%; 0 alarms in 30 000 rounds,
   smallest margin 7.47 steps (measured) / 0.64 (peak); E4 k at D/T = 0.1 / 0.5 / 1 = 7.43 / 2.02 / 1.00
   (10.31 with the faster teacher). Other chips unchanged.
2. Regime map now: fresh-label timing can help in 3 / 5 / 8 / 14 of 64 pairs (kernel / 60% BF16 / 60% FP8 / floor).
3. Counting-only baseline (E_max = 50, cap = 1000 / honest N): k at D/T = 0.1 is 10.75 (RTX 4090), 10.40 (A10),
   11.11 (A100), 12.20 (H100); at D/T = 0.5 and 1 it equals FLOOR's k (timing adds nothing there).
4. Full proofs in [`PROOFS.md`](PROOFS.md); the tightness bound is N_d < (1 + r) N_e + 5/3, checked on 200 000 random traces.
5. Still 0 rejections in the 5 760 worst-case rounds (smallest slack 2.24 ms); 25 unit tests pass.
6. Re-review fixes: PROOFS.md Proposition 2 "if" direction now uses a pigeonhole step (the straddling
   step may use an earlier batch). Counting-only k exceeds T/D = 10 because honest tenants also wait for labels.
7. Fourth review (8 Dec): the count cap is now E_max * min(M, M_hat), with M from the job specification
   (referee_v2.check and hollow_max_claim). Simulated tenants never request more than M batches, so every
   result file is byte-identical after the change (re-run and compared).
8. Fifth (fresh) review: no code change. Paper text adds the clock assumption (with the overclock tolerance above,
   computed from v2_e1_soundness.csv), counting label bytes once per TCP sequence number, and the payment framing.
9. Independent checks (12-13 Dec, co-author request S1, S3, S6): eight steps written separately from the simulator,
   summarised in PROOFS.md, section "Independent checks". They found one error, in the label count of the test
   (labels were counted only up to COMMIT; now up to u + 2 eps - 2 d_min, as in Proposition 1); every result file
   of the paper is byte-identical after the fix. Run from kdsim/ (2 workers):
       python -m pytest -q tests/
       python s1_step2_monotone.py 100000 20261212 2
       python s1_step3_closedform.py 2
       python s1_step5_sound_tight.py 200000 2
       python s1_step6_streaming.py 100000 2
       (its output is stored gzipped in two halves, results/s1_step6_streaming_part1/2.csv.gz, to stay under
       file-size limits; concatenate them, dropping the second header, to get s1_step6_streaming.csv)
       python s1_step7_strategies.py 100000 2
       python s1_step8_rational.py 100000 2
10. S2 three-way ablation (13 Dec, Phase 3): s2_ablation.py judges each hollow trace by counting all labels, counting
   labels before COMMIT, timing only and the deployed test, on the same seeds as E4/E4T (it reproduces v2_e4_cap.csv
   at D/T = 0.1, 0.5, 1). Fig. 3 of the paper (plot_fig_ablation.py) replaces the former Figs. 3 and 4; the former
   Fig. 3 moves to the supplementary. Run from kdsim/:  python s2_ablation.py 30 2 && python plot_fig_ablation.py
11. P2 observation ladder (13 Dec, Phase 3): p2_ladder.py re-runs the S2 rounds with the watcher seeing L1 (START,
   COMMIT, label bytes), L2 (plus reply times rounded down to 1 ms ... 1 s) and L3 (full record). Run from kdsim/:
   python p2_ladder.py 30 2
12. P4 sound coarsening (13 Dec, Phase 3): p4_coarsening.py rounds START and label times down, COMMIT and the
   label count up, re-checks soundness on the step-5 random cases and measures the cost in the S2 setting.
   Run from kdsim/:  python p4_coarsening.py 25000 2
13. S4 violation table (13 Dec, Phase 4): s4_violations.py breaks one assumption at a time (LoRA, overclock,
   sparsity, padding removal, label compression, teacher cache, fast or cheaper teacher) with predicted thresholds,
   plus a clock-headroom sweep. Run from kdsim/:  python s4_violations.py 200 2   (about 2.5 min)
14. S12 transport robustness (13 Dec, Phase 4): s12_transport.py scales the label bytes the watcher sees (TCP with and
   without deduplication, TLS, capture loss, QUIC). Two findings changed the test and the paper: (1) a batch now
   counts at 99 % of its bytes (config.COUNT_TOL = 0.01, events.batches_seen and label_completion_times), so a
   capture loss of up to 1 % rejects no honest tenant; (2) labels are counted over TCP only (QUIC: teacher-side
   reply counts). All experiments and checks were re-run with the 99 % rule: v2_e4_cap, v2_e1b, v2_e4_teacher_sens
   and v2_regime_map are byte-identical; Table III margins, E3 fresh-mode points and the S4 headroom of teacher-paced
   tenants moved slightly (see PROOFS.md, S12). Run from kdsim/:  python run_v2.py && python s12_transport.py 30 2
15. S5 fixed-margin curve (13 Dec, Phase 4): s5_margin.py, illustration of a margin test N <= c eta_b (u - t0)/phi
   against two populations of honest efficiencies. Run from kdsim/ after s2_ablation.py:  python s5_margin.py 2000 2
16. S9 modelling sensitivity (13 Dec, Phase 4): s9_sensitivity.py, output layer of 128k words (floor omits or counts
   it, three efficiencies of that layer), sequence length, batch size, student size. Run from kdsim/ after
   s2_ablation.py:  python s9_sensitivity.py 10 2
17. S10 network and timestamp sensitivity (13 Dec, Phase 4): s10_network.py, path x d_min x teacher load x eps grid,
   and a skew beyond eps. Run from kdsim/:  python s10_network.py 20 2
18. P3 efficiency attacker and P4 trade-off (14 Dec, privacy framing for Track 3): p3_efficiency_attack.py trains a
   random forest on honest rounds (four GPUs, wired and 5G, E_max = 5 and 50, eta within a factor 2 of the measured
   value, D = 0.1 to 1.5 T; 5 seeds x 1,600 rounds, 70/30 split) to infer eta from the watcher's record rounded to
   Delta = 0, 10 ms, 100 ms, 1 s, 10 s. p4_coarsening.py now also covers Delta = 10 s (1,000,000 soundness rows, 0
   failures; earlier columns unchanged). plot_fig_privacy.py draws Fig. 4 (attacker gain against extra over-claim);
   plot_fig_ablation.py --b-only draws the paper's Fig. 3 (panel (b) of the full figure).
   Run from kdsim/:  python p3_efficiency_attack.py 100 2 && python p4_coarsening.py 25000 2 &&
   python plot_fig_privacy.py && python plot_fig_ablation.py --b-only
