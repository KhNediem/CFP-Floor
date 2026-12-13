"""S9: modelling sensitivity of the over-claim factor k (label reuse, E_max = 50, measured teacher, D = T/10).

(a) The student's output layer. To distil from the Llama-3 teacher, the student must output its 128,256-word
    vocabulary: 768 x 128,256 = 98.5M weights, against 85M in the BERT-base body (rho = 1.159). The paper's floor and
    honest step omit it. With it, the honest step gains phi*rho/eta_out (eta_out: efficiency of that one large matrix
    product, against the fastest-format peak), and
      (i)  if the operator's floor still omits it:    k = (c + phi rho/eta_out)/phi          (larger than 1/eta)
      (ii) if the floor counts it too (as it should):  k = (1/eta + rho/eta_out)/(1 + rho)    (smaller than 1/eta
                                                                                            when eta_out > eta)
    eta_out: equal to the body's eta, 50 % and 80 % of the FP16/BF16 peak. Theory (time-limited, no label waits) and
    simulation of the S2 setting.
(b) Sequence length L (128 ... 512), batch size B (x0.5, x1, x2) and student size (BERT-small body 28M, base 85M,
    large 302M), at the benchmark efficiency eta of each GPU (assumed unchanged: the benchmark measures only
    BERT-base at L = 384). Shows how much k depends on these through the label pace (teacher work grows with B L,
    student work with size B L).

Usage:  python s9_sensitivity.py [reps] [workers]   writes results/s9_output_layer.csv and results/s9_sensitivity.csv
"""

import sys
import time
from multiprocessing import Pool

import numpy as np

import config
import events as ev
import experiments_v2 as ex
import physics
import referee_v2 as ref

RHO = 98.5e6 / config.STUDENT["n_nonemb"]
E, M, FAC = 50, config.M_BATCHES, 0.1


def run_k(chip, floors, eta, c_extra, B, L, tag, reps):
    """Mean k of a tenant doing no work at D = FAC T; honest step = max(phi/eta, phi + phi_U) + c_extra."""
    ctx = ex.Ctx()
    tc = physics.teacher_batch_time_ms("H100-SXM", B, L)
    lb = physics.label_bytes(B, L)
    c = max(floors.phi / eta, floors.phi + floors.phi_U) + c_extra
    eta_eff = floors.phi / c                                   # run_honest takes c = phi / eta
    probe = ev.Spec(mode="reuse", M=M, E_max=E, D=1e15, label_bytes=lb)
    _, tt = ev.run_honest(ctx.rng(tag + "probe"), probe, floors, eta_eff, ctx.net("wired"), ev.Teacher(tc), jfrac=0.0)
    D = FAC * tt["u"]
    spec = ev.Spec(mode="reuse", M=M, E_max=E, D=D, label_bytes=lb)
    hspec = ev.Spec(mode="reuse", M=M, E_max=E, D=D, label_bytes=lb, eps=0.0)
    ks, rej = [], 0
    for rep in range(reps):
        rng = ctx.rng(f"{tag}{rep}")
        rd, tt = ev.run_honest(rng, spec, floors, eta_eff, ctx.net("wired"), ev.Teacher(tc))
        rej += tt["N"] >= 1 and not ref.check(ev.observe(rd, tt["u"], ctx.rng(f"{tag}{rep}o")), tt["N"], floors, spec)[0]
        rc = ev.run_hollow_stream(rng, spec, ctx.net("wired"), ev.Teacher(tc))
        ks.append(ref.hollow_max_claim(ev.observe(rc, 0.0, rng, eps=0.0), floors, hspec)[0] / max(tt["N"], 1))
    return float(np.mean(ks)), rej, c / floors.phi


def floors_for(chip, B, L, n_nonemb, n_total, extra_flops_per_token=0.0):
    p = config.CHIPS[chip]
    phi = (6.0 * n_nonemb + extra_flops_per_token) * B * L / p["peak"] * 1e3
    phi_U = config.UPDATE_MIN_BYTES_PER_PARAM * n_total / p["bw"] * 1e3
    return ev.Floors(phi=phi, phi_F=phi / 3, phi_B=2 * phi / 3, phi_U=phi_U)


def output_layer(args):
    chip, eo_name, reps = args
    ctx = ex.Ctx()
    B, floors, eta, c, fl = ex.tenant(ctx, chip)
    L = config.STUDENT["seq"]
    p = config.CHIPS[chip]
    eta_out = {"same as body": eta, "50% of FP16 peak": 0.5 * p["peak16"] / p["peak"],
               "80% of FP16 peak": 0.8 * p["peak16"] / p["peak"]}[eo_name]
    c_out = floors.phi * RHO / eta_out                          # honest time of the output layer per step
    n_tot = config.STUDENT["n_total"] + 98.5e6
    f_omit = floors_for(chip, B, L, config.STUDENT["n_nonemb"], config.STUDENT["n_total"])   # floor ignores the layer
    f_incl = floors_for(chip, B, L, config.STUDENT["n_nonemb"], n_tot, extra_flops_per_token=6.0 * 98.5e6)
    k_omit, rej_o, _ = run_k(chip, f_omit, eta, c_out, B, L, f"s9o{chip}{eo_name}", reps)
    # floor counts the layer: honest step time unchanged, so its efficiency against the larger floor rises
    eta_incl = f_incl.phi / (max(floors.phi / eta, floors.phi + floors.phi_U) + c_out)
    k_incl, rej_i, _ = run_k(chip, f_incl, eta_incl, 0.0, B, L, f"s9i{chip}{eo_name}", reps)
    return dict(gpu=chip, eta=round(eta, 4), inv_eta=round(1 / eta, 3), eta_out=eo_name, eta_out_value=round(eta_out, 4),
                k_paper=None, k_floor_omits_layer=round(k_omit, 3),
                k_theory_omits=round((c + c_out) / floors.phi, 3), k_floor_counts_layer=round(k_incl, 3),
                k_theory_counts=round((1 / eta + RHO / eta_out) / (1 + RHO), 3), honest_rejected=rej_o + rej_i)


def sens(args):
    chip, var, val, reps = args
    ctx = ex.Ctx()
    B0, floors0, eta, c0, fl = ex.tenant(ctx, chip)
    L, B, n_ne, n_tot = config.STUDENT["seq"], B0, config.STUDENT["n_nonemb"], config.STUDENT["n_total"]
    if var == "L":
        L = val
    elif var == "B":
        B = max(1, int(round(B0 * val)))
    else:
        n_ne, n_tot = {"BERT-small (28M body)": (28e6, 29e6), "BERT-base (85M body)": (85e6, 110e6),
                       "BERT-large (302M body)": (302e6, 335e6)}[val]
    f = floors_for(chip, B, L, n_ne, n_tot)
    k, rej, inv = run_k(chip, f, eta, 0.0, B, L, f"s9s{chip}{var}{val}", reps)
    return dict(gpu=chip, variable=var, value=val, B=B, L=L, phi_ms=round(f.phi, 2), inv_eta=round(1 / eta, 3),
                teacher_over_phi=round(physics.teacher_batch_time_ms("H100-SXM", B, L) / f.phi, 2),
                k=round(k, 3), honest_rejected=rej)


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t = time.time()
    import s2_ablation as s2
    with Pool(w) as p:
        a = p.map(output_layer, [(ch, eo, reps) for ch in config.STUDENT_CHIPS
                                 for eo in ("same as body", "50% of FP16 peak", "80% of FP16 peak")])
        jobs = ([(ch, "L", v, reps) for ch in config.STUDENT_CHIPS for v in (128, 256, 384, 512)] +
                [(ch, "B", v, reps) for ch in config.STUDENT_CHIPS for v in (0.5, 1.0, 2.0)] +
                [(ch, "size", v, reps) for ch in config.STUDENT_CHIPS
                 for v in ("BERT-small (28M body)", "BERT-base (85M body)", "BERT-large (302M body)")])
        b = p.map(sens, jobs)
    s = __import__("pandas").read_csv(ex.RES / "s2_ablation_summary.csv")
    s = s[(s.E_max == E) & (s.teacher == "measured") & (s.D_over_T == FAC)].set_index("chip")
    for r in a:
        r["k_paper"] = float(s.loc[r["gpu"], "k_both"])
    s2._save(a, "s9_output_layer.csv")
    s2._save(b, "s9_sensitivity.csv")
    print(f"honest rejections {sum(r['honest_rejected'] for r in a + b)}, time {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
