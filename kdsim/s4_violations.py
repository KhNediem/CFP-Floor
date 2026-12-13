"""S4: violation table - what happens when one assumption of Proposition 1 is broken.

Honest tenants that break an assumption run faster than the floors allow, by a factor s:
  frozen layers / LoRA   (A2/A3: 4 instead of 6 FLOPs per weight and token)   s = 6/4
  overclock +h           (A1)                                                  s = 1 + h,  h = 1, 5, 10, 25 %
  2:4 structured sparsity (A2: tensor cores run sparse matmuls up to 2x)      s = 2
  padding removal        (A3: a fraction p of the B*L tokens skipped)         s = 1/(1-p), p = 10, 30, 50, 75 %
Prediction: a tenant that sets its own pace is rejected iff its steps get shorter than the floor, i.e. iff
s > c/phi (= 1/eta at measured efficiency, 1 + phi_U/phi at peak); padding removal thus only iff p > 1 - c/phi... i.e.
p > 1 - eta at measured efficiency. A tenant that waits for labels has extra slack, so the threshold can only be higher.

Dishonest behaviour:
  label compression to a fraction rho of the specified size (A5): the count check sees rho * M batches, so an honest
    tenant claiming more than E_max * floor(rho * M) steps is rejected;
  teacher cache (A4), 10/30/50 % of replies served at no compute: exactly those replies are flagged by the teacher
    check (reply faster than the teacher floor);
  teacher faster than its floor (e.g. a smaller model replying at once): every reply flagged;
  cheaper teacher that delays its replies to the floor of the declared one: never flagged (not detectable by timing).

Plus a clock-headroom sweep h = 0 ... 30 % (A1): the smallest headroom with an honest rejection, per GPU.

Settings (as E1b, per GPU): teacher-paced (E_max = 5, teacher at measured efficiency) and student-paced (E_max = 50,
fast teacher 0.1 phi), deadline 0.7 x the time an honest tenant needs, wired delays, timestamp errors eps; tenants at
measured efficiency and at peak (eta = 1). TRACES honest rounds per cell.

Usage:  python s4_violations.py [traces] [workers]   writes results/s4_violations.csv, results/s4_headroom.csv
"""

import math
import sys
import time
from multiprocessing import Pool

import numpy as np

import config
import events as ev
import experiments_v2 as ex
import physics
import referee_v2 as ref

GPUS = config.STUDENT_CHIPS
SETTINGS = ("teacher-paced", "student-paced")
TENANT_VIOLATIONS = ([("none (control)", 1.0, "")] +
                     [("frozen layers / LoRA (4 of 6 FLOPs)", 1.5, "A2, A3")] +
                     [(f"overclock +{h}%", 1 + h / 100, "A1") for h in (1, 5, 10, 25)] +
                     [("2:4 structured sparsity", 2.0, "A2")] +
                     [(f"padding removal, {p}% of tokens", 1 / (1 - p / 100), "A3") for p in (10, 30, 50, 75)])
COMPRESSION = (0.9, 0.5)


def setting(ctx, chip, sname, eta_t):
    B, floors, eta_m, c_m, fl = ex.tenant(ctx, chip)
    eta = eta_m if eta_t == "measured" else 1.0
    c = max(floors.phi / eta, floors.phi + floors.phi_U)
    sbytes = physics.label_bytes(B)
    tc, E = (ex.teacher_compute(B), config.E_MAX) if sname == "teacher-paced" else (0.1 * floors.phi, 50)
    M = config.M_BATCHES
    probe = ev.Spec(mode="reuse", M=M, E_max=E, D=1e15, label_bytes=sbytes)
    _, tt = ev.run_honest(ctx.rng(f"s4probe{chip}{sname}{eta_t}"), probe, floors, eta, ctx.net("wired"),
                          ev.Teacher(tc), jfrac=0.0)
    spec = ev.Spec(mode="reuse", M=M, E_max=E, D=0.7 * tt["u"], label_bytes=sbytes)
    return B, floors, eta, c, tc, spec


def honest_rate(ctx, tag, spec, floors, eta, tc, traces, speedup=1.0, label_bytes=None, jfrac=config.JFRAC,
                with_count=False):
    """Rejection rate of honest rounds; with_count: also the rate predicted by the count rule alone
    (N > E_max * labelled batches the watcher counts by COMMIT) and the rate of rounds where both agree."""
    rng = ctx.rng(tag)
    rej = pred = agree = 0
    for _ in range(traces):
        rd, tt = ev.run_honest(rng, spec, floors, eta, ctx.net("wired"), ev.Teacher(tc), speedup=speedup,
                               actual_label_bytes=label_bytes, jfrac=jfrac)
        if tt["N"] >= 1:
            ok, det = ref.check(ev.observe(rd, tt["u"], rng), tt["N"], floors, spec)
            rej += not ok
            p = not det["count_ok"]
            pred += p
            agree += p == (not ok)
        else:
            agree += 1
    return (rej / traces, pred / traces, agree / traces) if with_count else rej / traces


def cell(args):
    chip, sname, eta_t, traces = args
    ctx = ex.Ctx()
    B, floors, eta, c, tc, spec = setting(ctx, chip, sname, eta_t)
    thr = c / floors.phi                                    # predicted speed-up threshold (own pace)
    rows = []
    for name, s, assum in TENANT_VIOLATIONS:
        rate = honest_rate(ctx, f"s4{chip}{sname}{eta_t}{name}", spec, floors, eta, tc, traces, speedup=s)
        rate0 = honest_rate(ctx, f"s4{chip}{sname}{eta_t}{name}", spec, floors, eta, tc, traces, speedup=s, jfrac=0.0)
        pred = s > thr * (1 + 1e-9)
        if sname == "student-paced":
            ptxt = "rejected" if pred else "not rejected"
        else:                                     # label waits add slack: rejection needs s > thr, and more
            ptxt = "not rejected" if not pred else "rejected only if waits do not absorb it"
        rows.append(dict(gpu=chip, setting=sname, efficiency=eta_t, eta=round(eta, 4), party="tenant",
                         violation=name, assumption=assum, speedup=round(s, 3),
                         predicted=ptxt, rejection_rate_no_jitter=rate0,
                         predicted_threshold=f"s > {thr:.3f}" if "padding" not in name else
                         f"p > {100 * (1 - 1 / thr):.1f}%",
                         rejection_rate=rate))
    for rho in COMPRESSION:
        rate, prate, agree = honest_rate(ctx, f"s4{chip}{sname}{eta_t}comp{rho}", spec, floors, eta, tc, traces,
                                         label_bytes=int(rho * spec.label_bytes), with_count=True)
        rows.append(dict(gpu=chip, setting=sname, efficiency=eta_t, eta=round(eta, 4), party="teacher",
                         violation=f"labels compressed to {int(rho * 100)}% of the specified size", assumption="A5",
                         speedup=1.0, predicted=f"rejected iff N > E_max x batches counted by COMMIT ({prate:.0%} of rounds)",
                         rejection_rate_no_jitter="", predicted_threshold=f"rounds where prediction holds: {agree:.0%}",
                         rejection_rate=rate))
    return rows


class CountingTeacher(ev.Teacher):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.cached = []

    def reply(self, rng):
        comp, wait = super().reply(rng)
        self.cached.append(comp == 0.0 and self.compute_ms > 0)
        return comp, wait


def teacher_rows(traces):
    """Teacher check on the replies of a full job (independent of the tenant's efficiency)."""
    ctx = ex.Ctx()
    rows = []
    for chip in GPUS:
        B, floors, eta, c, fl = ex.tenant(ctx, chip)
        tc = ex.teacher_compute(B)
        floor_T = physics.teacher_batch_floor_ms("H100-SXM", B)
        spec = ev.Spec(mode="reuse", M=config.M_BATCHES, E_max=config.E_MAX, D=1e12, label_bytes=physics.label_bytes(B))
        cases = ([("none (control)", tc, 0.0, "exactly 0 flagged")] +
                 [(f"teacher cache ({int(p * 100)}% of replies)", tc, p, "exactly the cached replies flagged")
                  for p in (0.1, 0.3, 0.5)] +
                 [("teacher faster than its floor (0.5 floor)", 0.5 * floor_T, 0.0, "every reply flagged"),
                  ("cheaper teacher delaying replies to the floor", 1.0001 * floor_T, 0.0, "none flagged (undetectable)")])
        for name, comp, p, ptxt in cases:
            rng = ctx.rng(f"s4T{chip}{name}")
            flagged = total = exact = 0
            for _ in range(traces):
                teacher = CountingTeacher(comp, cache_prob=p)
                rd = ev.run_hollow_stream(rng, spec, ctx.net("wired"), teacher)
                f = ref.teacher_check(ev.observe(rd, 0.0, rng), floor_T, spec)
                should = np.array(teacher.cached[:f.size]) | (comp < floor_T)
                flagged += int(f.sum()); total += f.size; exact += int((f == should).all())
            rows.append(dict(gpu=chip, setting="teacher on an H100, 8B, BF16", efficiency="", eta="", party="teacher",
                             violation=name, assumption="A4" if p or "faster" in name or "cheaper" in name else "-",
                             speedup="", predicted=ptxt, rejection_rate_no_jitter="",
                             predicted_threshold=f"rounds where flags match exactly: {exact}/{traces}",
                             rejection_rate=flagged / total))
    return rows


def headroom(args):
    chip, eta_t, traces = args
    ctx = ex.Ctx()
    out = []
    for sname in SETTINGS:
        B, floors, eta, c, tc, spec = setting(ctx, chip, sname, eta_t)
        first = None
        for h in range(0, 31):
            rate = honest_rate(ctx, f"s4h{chip}{sname}{eta_t}{h}", spec, floors, eta, tc, traces, speedup=1 + h / 100)
            if rate > 0 and first is None:
                first = h
        out.append(dict(gpu=chip, setting=sname, efficiency=eta_t, predicted_min_headroom_pct=round(100 * (c / floors.phi - 1), 2),
                        smallest_headroom_with_rejection_pct=first if first is not None else ">30"))
    return out


def main():
    traces = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t = time.time()
    with Pool(w) as p:
        rows = [r for rs in p.imap(cell, [(g, s, e, traces) for g in GPUS for s in SETTINGS
                                          for e in ("measured", "peak")]) for r in rs]
        hrows = [r for rs in p.imap(headroom, [(g, e, max(50, traces // 4)) for g in GPUS for e in ("measured", "peak")])
                 for r in rs]
    rows += teacher_rows(max(50, traces // 4))
    import s2_ablation as s2
    s2._save(rows, "s4_violations.csv")
    s2._save(hrows, "s4_headroom.csv")
    print(f"rows {len(rows)}, headroom rows {len(hrows)}, time {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
