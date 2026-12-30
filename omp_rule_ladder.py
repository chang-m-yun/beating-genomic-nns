#!/usr/bin/env python3
"""
Closed-Form Orthogonal Matching Pursuit (OMP) Named Biophysical Rule Ladder (10 -> 400 Rules).
Extracts explicit human-readable molecular biology rules from the 10,152-dim HL Biophysical Grammar
strictly via Cholesky Gram OMP (zero neural nets, zero gradient descent), plus optional 1D MPRA
dynamic-range spline calibration (zero additional sequence parameters).
"""
import argparse
import json
import os
import sys
import time
import numpy as np
from scipy.linalg import solve, solve_triangular
from scipy.stats import pearsonr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

KNOWN_TFS = [
    ("TATCGAT", "Dref"),
    ("ATCGATA", "Dref"),
    ("CAGGTAG", "Zelda"),
    ("CTACCTG", "Zelda"),
    ("CAGGTGG", "Snail"),
    ("CCACCTG", "Snail"),
    ("CATATGG", "Twist"),
    ("CCATATG", "Twist"),
    ("CACGTG",  "Myc/Ebox"),
    ("CAGCTG",  "Da/Ebox"),
    ("GATAAG",  "GATA/Pnr"),
    ("CTTATC",  "GATA/Pnr"),
    ("CGGAAG",  "ETS/Pnt"),
    ("CTTCCG",  "ETS/Pnt"),
    ("TGACTCA", "AP1/Kay"),
    ("TGAGTCA", "AP1/Kay"),
    ("GAGAGAG", "GAF/Trl"),
    ("CTCTCTC", "GAF/Trl"),
    ("TAATTAA", "En/Homeo"),
    ("TTAATTA", "En/Homeo"),
    ("AATCAAT", "Onecut"),
    ("ATTGATT", "Onecut"),
    ("AAAGGAC", "Ttk/Rep"),
    ("GTCCTTT", "Ttk/Rep"),
    ("TATAAAA", "TATA"),
    ("TTTTATA", "TATA"),
    ("AATAAAT", "PAS_Hex"),
    ("ATTTATT", "PAS_Hex"),
    ("GTCACAC", "Ohler1"),
    ("GTGTGAC", "Ohler1"),
    ("TCAGTC",  "Inr"),
    ("TTGGCCA", "NF1"),
    ("TGGCCAA", "NF1"),
]


def annotate_consensus(cons):
    for sub, tf in KNOWN_TFS:
        if sub in cons:
            return f"{tf}({cons})"
    return cons


def build_readable_e1_names(lL, lR, roles, m5_names, m6_names, t6z, m7_names, t7, m8_names, t8, gkm_names, tgk):
    c6 = np.arange(4096)
    b6 = np.stack([(c6 >> (2 * (5 - j))) & 3 for j in range(6)], axis=1)
    s6 = ["".join("ACGT"[b] for b in row) for row in b6]
    rnm = ["DevAct", "HkAct", "Pioneer", "DevRep", "HkRep"]

    M = len(roles)
    pwm_tags = []
    for m in range(M):
        cons = s6[int(np.argmax(lL[m, :4096]))] + s6[int(np.argmax(lR[m, :4096]))]
        pwm_tags.append(f"{rnm[roles[m]]}:{annotate_consensus(cons)}")

    z8 = ["Z0_Summit(0-14bp)", "Z1_Core(14-30bp)", "Z2_Prox(30-48bp)", "Z3_Inner(48-68bp)",
          "Z4_Mid(68-88bp)", "Z5_Outer(88-106bp)", "Z6_Shld(106-122bp)", "Z7_Edge(>122bp)"]

    names = [
        "max_AT_run_core", "max_AT_run_flank", "max_GC_run",
        "polyAT4_core", "polyAT8_stiff_core", "polyAT4_flank", "tandem_AT_step",
        "log_GAF_core", "Hill_GAF_K6_core", "Hill_GAF_K18_core", "log_GAF_flank", "Hill_GAF_K12_flank",
        "decoy_GT_repeat_core", "decoy_GT_repeat_flank",
        "decoy_opa_CAG_core", "decoy_opa_CAG_flank",
        "decoy_PAS_AATAAA", "decoy_PAS_plus_GT_CstF",
        "G_quadruplex_run4", "trinuc_Shannon_entropy",
        "GAF_x_GT_decoy_core", "opa_CAG_x_GC_run", "excess_AT_stiff_core", "reserved_macro23",
    ]
    for prop in ("GC_frac", "CpG_density", "WW_AT_flex", "TpA_TATA_step", "GpC_helix"):
        for zn in z8:
            names.append(f"{prop}@{zn}")
    for reg in ("Core(0-34bp)", "Mid(34-78bp)", "Flank(78-124bp)"):
        for a in "ACGT":
            for b in "ACGT":
                names.append(f"dinuc_{a}{b}@{reg}")
    names += ["CpG_ObsExp_Core", "CpG_ObsExp_Global", "GC_Summit_minus_Inner", "GC_Outer_minus_Prox"]
    for rl in rnm:
        for pool in ("Hotspot20bp", "TwoModule20bp", "Cluster44bp"):
            names.append(f"{rl}_{pool}")
    names += [
        "Quench25bp_DevAct_x_DevRep", "Quench25bp_HkAct_x_HkRep",
        "StiffAT_x_DevAct_Core", "StiffAT_x_HkAct_Core",
        "Distinct_TF_Richness", "TF_Diversity_Ratio",
        "Total_Dev_Pioneer_Occupancy", "Total_Hk_Pioneer_Occupancy", "Total_Silencer_Occupancy",
    ]
    assert len(names) == 140

    pwm_quals = z8 + [
        "Submax_MediumAffinity_Occupancy", "Max_Binding_Energy", "Local24bp_Cluster_Max",
        "MultiSite_Excess", "HeadToTail_Tandem_Orientation", "Close4to7bp_Composite_Dimer",
        "Centripetal_Strand_Polarity",
    ]
    for tag in pwm_tags:
        for q in pwm_quals:
            names.append(f"{tag}__{q}")

    for a in range(44):
        for b in range(a, 44):
            names.append(f"ProxCoop(5-28bp)[{pwm_tags[a]} * {pwm_tags[b]}]")
    for a in range(28):
        for b in range(a, 28):
            names.append(f"DistCoop(29-130bp)[{pwm_tags[a]} * {pwm_tags[b]}]")
    for trig in ("Helical10.5bp_CosInPhase", "Helical10.5bp_SinPhase"):
        for a in range(24):
            for b in range(a, 24):
                names.append(f"{trig}[{pwm_tags[a]} * {pwm_tags[b]}]")
    names += ["Global_Heterotypic_ProxCoop", "Global_Heterotypic_DistCoop",
              "Global_Helical10.5bp_InPhase", "Global_Helical10.5bp_OutOfPhase"]

    names += [f"5mer_{x}" for x in m5_names]
    names += [f"6mer_{x}" for x in m6_names]
    names += [f"Summit6mer_{m6_names[i]}" for i in t6z]
    names += [f"Shoulder6mer_{m6_names[i]}" for i in t6z]
    names += [f"7mer_{m7_names[i]}" for i in t7]
    names += [f"8mer_{m8_names[i]}" for i in t8]
    names += [f"Gapped6mer_{gkm_names[i]}" for i in tgk]
    return names


def run_omp_gram(Gn, Hn_col, k_steps=(10, 25, 50, 100, 200, 400)):
    D = Gn.shape[0]
    max_k = min(max(k_steps), D)
    selected = []
    used = np.zeros(D, dtype=bool)
    L_chol = np.zeros((max_k, max_k), dtype=np.float64)
    G_sel = np.empty((D, max_k), dtype=np.float64)
    corr = Hn_col.copy()
    ladder = {}

    for step in range(max_k):
        corr_masked = np.where(used, -1.0, np.abs(corr))
        j = int(np.argmax(corr_masked))
        if corr_masked[j] <= 1e-9:
            break
        used[j] = True
        selected.append(j)
        G_sel[:, step] = Gn[:, j]
        if step == 0:
            L_chol[0, 0] = np.sqrt(max(Gn[j, j], 1e-6) + 1e-5)
        else:
            v = solve_triangular(L_chol[:step, :step], G_sel[selected[:-1], step], lower=True, check_finite=False)
            L_chol[step, :step] = v
            L_chol[step, step] = np.sqrt(max(Gn[j, j] + 1e-5 - np.dot(v, v), 1e-7))
        z = solve_triangular(L_chol[:step + 1, :step + 1], Hn_col[selected], lower=True, check_finite=False)
        w_curr = solve_triangular(L_chol[:step + 1, :step + 1].T, z, lower=False, check_finite=False)
        corr = Hn_col - G_sel[:, :step + 1] @ w_curr
        if (step + 1) in k_steps:
            w_full = np.zeros(D, dtype=np.float64)
            w_full[selected] = w_curr
            ladder[step + 1] = (list(selected), w_full)
    return ladder


def fit_1d_spline_calibrator(p_trn_2d, y_trn_2d):
    """Zero-sequence-parameter 2D (Dev, Hk) smooth 15-knot MPRA dynamic-range calibrator."""
    knots = np.linspace(-1.8, 3.6, 15, dtype=np.float32)
    def basis(p):
        sd, sh = p[:, 0], p[:, 1]
        cols = [np.ones(len(p), np.float32), sd, sh, sd - sh, sd * sh]
        for k in knots:
            cols += [np.maximum(0.0, sd - k), np.maximum(0.0, sh - k), np.maximum(0.0, k - sd), np.maximum(0.0, k - sh)]
        return np.column_stack(cols).astype(np.float64)
    B = basis(p_trn_2d)
    W = solve(B.T @ B + 25.0 * np.eye(B.shape[1]), B.T @ y_trn_2d.astype(np.float64), assume_a="pos")
    return lambda p_eval: (basis(p_eval) @ W).astype(np.float32)


def _build_kmer_vocab_names():
    import hl_deepstarr as hl

    def cnames(k):
        d, names = {}, []
        for c in range(4**k):
            cn = min(c, hl._rc(c, k))
            if cn not in d:
                d[cn] = len(names)
                names.append(hl._c2s(cn, k))
        return names

    def fmt_gkm(m, s6):
        if m == 0: return f"{s6[:3]}.{s6[3:]}"
        if m == 1: return f"{s6[:3]}..{s6[3:]}"
        if m == 2: return f"{s6[:3]}...{s6[3:]}"
        if m == 3: return f"{s6[:3]}....{s6[3:]}"
        if m == 4: return f"{s6[:2]}.{s6[2:4]}.{s6[4:]}"
        if m == 5: return f"{s6[0]}.{s6[1:5]}.{s6[5]}"
        if m == 6: return f"{s6[:2]}..{s6[2:5]}.{s6[5]}"
        return f"{s6[0]}.{s6[1:4]}..{s6[4:]}"

    rm = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 7, 7: 6}
    gd, gnames = {}, []
    for m in range(8):
        for c in range(4096):
            cn = min((m << 12) | c, (rm[m] << 12) | hl._rc(c, 6))
            if cn not in gd:
                gd[cn] = len(gnames)
                gnames.append(fmt_gkm(cn >> 12, hl._c2s(cn & 4095, 6)))
    return cnames(5), cnames(6), cnames(7), cnames(8), gnames


def main():
    import ctypes as ct
    import hl_deepstarr as hl

    parser = argparse.ArgumentParser(description="Evaluate Closed-Form OMP Named Biophysical Rule Ladder (10 -> 400 Rules).")
    parser.add_argument("--gram-cache", default=os.path.join(BASE_DIR, "runs", "omp_gram_cache.npz"))
    parser.add_argument("--out-json", default=os.path.join(BASE_DIR, "artifacts_hl", "omp_rule_ladder.json"))
    parser.add_argument("--splits", nargs="+", choices=["val", "test"], default=["val"])
    args = parser.parse_args()

    t0 = time.time()
    gc = np.load(args.gram_cache)
    Gn = gc["Gn"].astype(np.float64)
    Hn = gc["Hn"].astype(np.float64)
    mu = gc["mu"].astype(np.float64)
    isd = gc["isd"].astype(np.float64)
    mean_y = gc["mean_y"].astype(np.float64)
    D = Gn.shape[0]

    m5_n, m6_n, m7_n, m8_n, gkm_n = _build_kmer_vocab_names()
    names = build_readable_e1_names(
        gc["lL"], gc["lR"], gc["roles"],
        m5_n, m6_n, gc["t6z"], m7_n, gc["t7"], m8_n, gc["t8"], gkm_n, gc["tgk"]
    )
    assert len(names) == D, f"Expected {D} names, got {len(names)}"

    k_steps = (10, 25, 50, 100, 200, 400)
    lad_d = run_omp_gram(Gn, Hn[:, 0], k_steps=k_steps)
    lad_h = run_omp_gram(Gn, Hn[:, 1], k_steps=k_steps)

    # Stack raw linear weights for all 6 sparsity rungs -> single SGEMM pass per split!
    W_cat = np.zeros((D, 2 * len(k_steps)), dtype=np.float32)
    b_cat = np.zeros(2 * len(k_steps), dtype=np.float32)
    for ki, k in enumerate(k_steps):
        wd_raw = lad_d[k][1] * isd
        wh_raw = lad_h[k][1] * isd
        W_cat[:, 2 * ki] = wd_raw.astype(np.float32)
        W_cat[:, 2 * ki + 1] = wh_raw.astype(np.float32)
        b_cat[2 * ki] = float(mean_y[0] - mu @ wd_raw)
        b_cat[2 * ki + 1] = float(mean_y[1] - mu @ wh_raw)

    lib = hl.compile_hl_lib()
    at5, m5, n5, m6, n6, m7, n7, m8, n8, mg, ngc = hl.build_static_e1_maps()

    def lmp(na, tp, mp):
        lt = np.full(na, -1, np.int32)
        lt[tp] = np.arange(len(tp), dtype=np.int32)
        return np.ascontiguousarray(lt[mp], np.int32)

    s6z = lmp(n6, gc["t6z"], m6); s7 = lmp(n7, gc["t7"], m7); s8 = lmp(n8, gc["t8"], m8); sg = lmp(ngc, gc["tgk"], mg)
    lL = np.ascontiguousarray(gc["lL"]); lM256 = np.ascontiguousarray(gc["lM256"]); lR = np.ascontiguousarray(gc["lR"]); roles = np.ascontiguousarray(gc["roles"])
    M = len(roles)

    def eval_seqs(seq_u8, rc_u8):
        N_s, L_s = seq_u8.shape
        out_p = np.empty((N_s, 2 * len(k_steps)), dtype=np.float32)
        Xb = np.empty((8192, D), dtype=np.float32)
        for a in range(0, N_s, 8192):
            e = min(a + 8192, N_s)
            B = e - a
            sb, rb = np.ascontiguousarray(seq_u8[a:e], np.uint8), np.ascontiguousarray(rc_u8[a:e], np.uint8)
            xb = Xb[:B]
            lib.extract_e1_fused(
                hl._ptr(sb), hl._ptr(rb), B, L_s, hl._ptr(lL), hl._ptr(lM256), hl._ptr(lR), hl._ptr(roles), M,
                hl._ptr(at5), hl._ptr(m5), n5, hl._ptr(m6), n6,
                hl._ptr(s6z), len(gc["t6z"]), hl._ptr(s7), len(gc["t7"]), hl._ptr(s8), len(gc["t8"]), hl._ptr(sg),
                hl._ptr(xb), D, ct.c_void_p(0), 0
            )
            out_p[a:e] = xb @ W_cat + b_cat
        return out_p

    # Fit 1D/2D zero-sequence-parameter MPRA dynamic-range calibrator on 32,768 Train subsample
    seq_tr, rc_tr, y_tr, _ = hl._load_train_unique()
    sub_i = np.linspace(0, len(seq_tr) - 1, 32768, dtype=np.int32)
    p_trn_all = eval_seqs(seq_tr[sub_i], rc_tr[sub_i])
    calibrators = {k: fit_1d_spline_calibrator(p_trn_all[:, 2 * ki:2 * ki + 2], y_tr[sub_i]) for ki, k in enumerate(k_steps)}

    top25_dev = [{"rank": r + 1, "rule": names[idx], "std_weight": round(float(lad_d[25][1][idx]), 4)} for r, idx in enumerate(lad_d[25][0])]
    top25_hk = [{"rank": r + 1, "rule": names[idx], "std_weight": round(float(lad_h[25][1][idx]), 4)} for r, idx in enumerate(lad_h[25][0])]

    print("\n================ TOP-15 NAMED DEVELOPMENTAL (DEV) OMP RULES ================")
    for item in top25_dev[:15]:
        print(f"  #{item['rank']:02d} ({item['std_weight']:+.4f}): {item['rule']}")
    print("\n================ TOP-15 NAMED HOUSEKEEPING (HK) OMP RULES =================")
    for item in top25_hk[:15]:
        print(f"  #{item['rank']:02d} ({item['std_weight']:+.4f}): {item['rule']}")

    report = {"top25_dev_rules": top25_dev, "top25_hk_rules": top25_hk, "splits": {}}
    for sp_name in args.splits:
        ds = np.load(os.path.join(DATA_DIR, "val_packed.npz" if sp_name == "val" else "test_vault_DO_NOT_TOUCH.npz"))
        yt = ds["y"]
        p_raw = eval_seqs(ds["seq_u8"], ds["rc_u8"])
        rows = []
        print(f"\n================ OMP NAMED BIOPHYSICAL RULE LADDER ({sp_name.upper()}) ================")
        for ki, k in enumerate(k_steps):
            pr = p_raw[:, 2 * ki:2 * ki + 2]
            pc = calibrators[k](pr)
            rd_l, rh_l = float(pearsonr(pr[:, 0], yt[:, 0])[0]), float(pearsonr(pr[:, 1], yt[:, 1])[0])
            rd_c, rh_c = float(pearsonr(pc[:, 0], yt[:, 0])[0]), float(pearsonr(pc[:, 1], yt[:, 1])[0])
            print(f"  K={k:3d} Named Rules | Linear=({rd_l:.5f}, {rh_l:.5f}) | +1D MPRA Spline=({rd_c:.5f}, {rh_c:.5f}, Mean={0.5*(rd_c+rh_c):.5f})")
            rows.append({
                "k_rules": k,
                "linear_dev_pcc": round(rd_l, 5), "linear_hk_pcc": round(rh_l, 5),
                "calibrated_dev_pcc": round(rd_c, 5), "calibrated_hk_pcc": round(rh_c, 5),
                "calibrated_mean_pcc": round(0.5 * (rd_c + rh_c), 5),
            })
        report["splits"][sp_name] = rows

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as jf:
        json.dump(report, jf, indent=2)
    print(f"\n[SAVED] OMP rule ladder written to {args.out_json} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

