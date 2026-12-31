#!/usr/bin/env python3
"""
Test 5: Audit of the Flagship "Persian Cat" / Snail-vs-AP-1 Vignette (Locus #65638).

Verifies:
  1. Code audit: Figure 2's claimed cross-motif steric denominator
     `1 + z_AP1 + g_2 * z_Snail` does NOT exist in `hl_deepstarr.py`. In both
     `extract_e1_fused` and `extract_cholesky_field_and_15win`, the steric denominator
     `1 + wz` sums `za[p-3..p+3]` strictly within a single motif `m` (self-overlap only).
  2. In-sample vs OOF check: the blog's `-0.71` is the in-sample prediction of the full
     checkpoint trained on `#65638` (`-0.7143`), whereas its OOF prediction is `-0.8096`.
  3. Causal mutagenesis on `#65638` (`bp 49-59 = CAGGTGACTCA`, Snail `CAGGTG` overlapping
     AP-1 `TGACTCA` by 2 bp):
     - Across 4 neutral Snail-deleting substitutions (keeping AP-1 `TGACTCA` intact),
       `Quench25bp_DevAct_x_DevRep` does NOT decrease at all (`12.80 -> 12.81-12.84`),
       and Pure Parametric HL remains strongly silenced (`-0.43` to `-0.92`, nowhere near
       `+1.85`) with weak average derepression (`~+0.10`, smaller than 2-strand CNN's `~+0.14`).
     - Deleting AP-1 (`TGACTCA -> TGAAAAA`, keeping Snail `CAGGTG` intact) drops Engine 1v2
       by `-0.78` and Pure Parametric HL by `-0.36`, proving HL scores AP-1 as actively bound
       rather than sterically vetoed by Snail.
"""
from __future__ import annotations

import ctypes as ct
import re
import sys
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _utils import (
    REPO_ROOT,
    decode_u8_seq,
    encode_sequences,
    load_deepstarr_cnn,
    load_hl_model,
    predict_cnn_torch,
    unpack_homology_train,
)


def audit_steric_denominator_code() -> Dict[str, object]:
    """Verify the steric denominator `1 + wz` in hl_deepstarr.py only sums within motif m."""
    src = (REPO_ROOT / "hl_deepstarr.py").read_text()
    lines = src.splitlines()
    hits = []
    for idx, line in enumerate(lines, 1):
        if re.search(r"za\[p\]\s*/\s*\(1\.f\s*\+\s*wz\)", line):
            # Capture surrounding 10 lines to confirm wz sums za[p-k] / za[p+k] (single-motif array)
            snippet = "\n".join(lines[max(0, idx - 6) : min(len(lines), idx + 2)])
            assert "za[p-k]" in snippet or "za[p - k]" in snippet
            assert "z_Snail" not in src and "z_AP1" not in src
            hits.append({"line": idx, "line_text": line.strip()})
    assert len(hits) >= 2, f"Expected steric denominator in E1v2 and E2 kernels, found {len(hits)}"
    return {"steric_sites": hits, "cross_motif_steric_exists": False}


def run_test() -> Dict[str, object]:
    code_audit = audit_steric_denominator_code()

    seq_tr, _, y_tr, oof_res = unpack_homology_train()
    wt_seq = decode_u8_seq(seq_tr[65638])
    y_dev_true = float(y_tr[65638, 0])
    oof_dev_pred = float(y_tr[65638, 0] - oof_res[65638, 0])

    # Confirm 0-indexed bp 49..59 (slice 49:60) is CAGGTGACTCA
    p_col = wt_seq.find("CAGGTGACTCA")
    assert p_col == 49, f"Expected CAGGTGACTCA at 0-idx 49, found {p_col}"

    # 4 neutral Snail-ablating mutations (mutate CAGG -> XXXX, keeping AP-1 TGACTCA intact)
    # + 1 AP-1-ablating mutation (keep Snail CAGGTG intact, mutate ACTCA -> AAAAA)
    variants = [
        ("WT (Snail+AP1)", wt_seq),
        ("Mut1_AAAG (no Snail)", wt_seq[:p_col] + "AAAG" + wt_seq[p_col + 4 :]),
        ("Mut2_TCAA (no Snail)", wt_seq[:p_col] + "TCAA" + wt_seq[p_col + 4 :]),
        ("Mut3_CTTT (no Snail)", wt_seq[:p_col] + "CTTT" + wt_seq[p_col + 4 :]),
        ("Mut4_ACGA (no Snail)", wt_seq[:p_col] + "ACGA" + wt_seq[p_col + 4 :]),
        ("Mut_AP1 (no AP1)", wt_seq[: p_col + 6] + "AAAAA" + wt_seq[p_col + 11 :]),
    ]

    seqs = [s for _, s in variants]
    u8, rc = encode_sequences(seqs)

    hl, hl_model = load_hl_model()
    lib = hl_model["lib"]
    cp = hl_model["cp"]
    d_e1 = cp["e1_W1"].shape[0]

    # Run Engine 1v2 raw features to read Quench25bp_DevAct_x_DevRep (col 131) & E1v2 Dev score
    xb = np.zeros((len(seqs), d_e1), dtype=np.float32)
    lib.extract_e1_fused(
        hl._ptr(u8), hl._ptr(rc), len(seqs), 249,
        hl._ptr(cp["e1_lL"]), hl._ptr(cp["e1_lM256"]), hl._ptr(cp["e1_lR"]),
        hl._ptr(cp["e1_roles"]), hl_model["M"],
        hl._ptr(hl_model["at5"]), hl._ptr(hl_model["m5"]), hl_model["n5"],
        hl._ptr(hl_model["m6"]), hl_model["n6"],
        hl._ptr(hl_model["e1_s6z"]), len(cp["e1_t6z"]),
        hl._ptr(hl_model["e1_s7"]), len(cp["e1_t7"]),
        hl._ptr(hl_model["e1_s8"]), len(cp["e1_t8"]),
        hl._ptr(hl_model["e1_sg"]),
        hl._ptr(xb), d_e1, ct.c_void_p(0), 0,
    )
    quench_idx = 131  # Verified in omp_rule_ladder.py: Quench25bp_DevAct_x_DevRep
    quench_vals = xb[:, quench_idx].astype(float)
    quench_w = float(cp["e1_W1"][quench_idx, 0])
    e1_dev = (xb @ cp["e1_W1"][:, 0] + cp["e1_b1"][0]).astype(float)

    # Pure Parametric HL & Full HL
    p_par = hl.predict_parametric(hl_model, u8, rc)[:, 0].astype(float)
    _, p_full_arr = hl.predict_both(hl_model, u8, rc, precomputed_param=hl.predict_parametric(hl_model, u8, rc))
    p_full = p_full_arr[:, 0].astype(float)

    # 2-strand DeepSTARR CNN
    cnn = load_deepstarr_cnn()
    p_cnn = 0.5 * (predict_cnn_torch(cnn, u8)[:, 0] + predict_cnn_torch(cnn, rc)[:, 0])

    rows = []
    print("\n=== Test 5: Locus #65638 ('Persian Cat' / Snail-vs-AP-1) Forensic Audit ===")
    print(f"  Code audit: cross-motif steric denominator exists? {code_audit['cross_motif_steric_exists']}")
    for h in code_audit["steric_sites"]:
        print(f"    L{h['line']:4d}: {h['line_text']}  (single-motif za[p] only)")
    print(
        f"  Locus #65638: bp 49-59 (0-idx) = {wt_seq[p_col:p_col + 11]} | true Dev = {y_dev_true:+.4f} | "
        f"OOF HL = {oof_dev_pred:+.4f} | in-sample HL = {p_par[0]:+.4f}"
    )
    print(
        f"\n  {'Variant':22s} | {'bp 49-59':11s} | {'Quench25bp':>10s} | "
        f"{'E1v2 Dev (d)':>15s} | {'HL Param (d)':>15s} | {'CNN 2-str (d)':>15s}"
    )
    print("  " + "-" * 102)
    for i, (name, seq) in enumerate(variants):
        row = {
            "variant": name,
            "site_49_59": seq[p_col : p_col + 11],
            "quench25bp": float(quench_vals[i]),
            "quench25bp_contrib": float(quench_vals[i] * quench_w),
            "e1_dev": float(e1_dev[i]),
            "e1_delta": float(e1_dev[i] - e1_dev[0]),
            "hl_param_dev": float(p_par[i]),
            "hl_param_delta": float(p_par[i] - p_par[0]),
            "hl_full_dev": float(p_full[i]),
            "cnn_2str_dev": float(p_cnn[i]),
            "cnn_2str_delta": float(p_cnn[i] - p_cnn[0]),
        }
        rows.append(row)
        print(
            f"  {name:22s} | {seq[p_col:p_col + 11]:11s} | {quench_vals[i]:10.3f} | "
            f"{e1_dev[i]:+7.4f} ({row['e1_delta']:+.3f}) | "
            f"{p_par[i]:+7.4f} ({row['hl_param_delta']:+.3f}) | "
            f"{p_cnn[i]:+7.4f} ({row['cnn_2str_delta']:+.3f})"
        )

    snail_muts = rows[1:5]
    ap1_mut = rows[5]
    mean_hl_snail_delta = float(np.mean([r["hl_param_delta"] for r in snail_muts]))
    mean_cnn_snail_delta = float(np.mean([r["cnn_2str_delta"] for r in snail_muts]))
    print(
        f"\n  Mean Snail-ablation delta across 4 neutral muts: "
        f"HL Param = {mean_hl_snail_delta:+.4f}, 2-strand CNN = {mean_cnn_snail_delta:+.4f}"
    )

    # Hard assertions proving the vignette does not match what the model actually computes
    assert all(r["quench25bp"] >= rows[0]["quench25bp"] - 1e-3 for r in snail_muts), (
        "Quench25bp unexpectedly decreased on Snail deletion"
    )
    assert all(r["hl_param_dev"] < -0.35 for r in snail_muts), (
        "Expected HL to remain strongly silenced after Snail deletion"
    )
    assert ap1_mut["e1_delta"] < -0.50 and ap1_mut["hl_param_delta"] < -0.25, (
        "Expected AP-1 deletion to drop score strongly (showing AP-1 was NOT vetoed)"
    )
    assert abs(p_par[0] - (-0.7143)) < 0.01 and abs(oof_dev_pred - (-0.8096)) < 0.01

    print("\n[PASS] Test 5: Flagship #65638 Snail-vs-AP-1 mechanism contradicted by code & mutagenesis.")
    return {
        "code_audit": code_audit,
        "locus_index": 65638,
        "site_49_59": wt_seq[p_col : p_col + 11],
        "true_dev": y_dev_true,
        "oof_hl_dev": oof_dev_pred,
        "insample_hl_dev": float(p_par[0]),
        "mean_hl_snail_ablation_delta": mean_hl_snail_delta,
        "mean_cnn_snail_ablation_delta": mean_cnn_snail_delta,
        "variants": rows,
    }


def test_snail_vignette() -> None:
    run_test()


if __name__ == "__main__":
    run_test()
