#!/usr/bin/env python3
"""
Test 3: Architecture, Parameter Count, Blend Weights, and Helical-Phase Ablation Audit.

Count checkpoint entries and inspect blend coefficients. Measure the effect
of masking 600 E1 helical pair terms on the E1 head and frozen v1 stack.
Two global helical summaries and other engines remain available.
"""
from __future__ import annotations

import ctypes as ct
import os
import sys
from pathlib import Path
from typing import Dict

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _utils import (
    ARTIFACTS_DIR,
    DATA_DIR,
    compute_metrics,
    load_hl_model,
    load_split,
)


def audit_deepstarr_params() -> Dict[str, int | float]:
    h5_path = DATA_DIR / "DeepSTARR.model.h5"
    trainable, nontrainable = 0, 0
    with h5py.File(h5_path, "r") as hf:
        def visit(name, obj):
            nonlocal trainable, nontrainable
            if isinstance(obj, h5py.Dataset):
                if "moving_" in name.split("/")[-1]:
                    nontrainable += int(obj.size)
                else:
                    trainable += int(obj.size)

        hf.visititems(visit)
    return {
        "trainable": trainable,
        "non_trainable": nontrainable,
        "total": trainable + nontrainable,
        "bytes": os.path.getsize(h5_path),
    }


def run_test() -> Dict[str, object]:
    ds = audit_deepstarr_params()
    assert ds["total"] == 624_738

    par_path = ARTIFACTS_DIR / "hl_parametric.npz"
    hom_path = ARTIFACTS_DIR / "hl_homology.npz"
    d = np.load(par_path)
    hom = np.load(hom_path)

    par_bytes = os.path.getsize(par_path)
    hom_bytes = os.path.getsize(hom_path)
    full_bytes = par_bytes + hom_bytes

    total_float = sum(int(d[k].size) for k in d.files if np.issubdtype(d[k].dtype, np.floating))
    total_int = sum(int(d[k].size) for k in d.files if not np.issubdtype(d[k].dtype, np.floating))
    total_stored = total_float + total_int

    pwm_lut = int(d["e1_lL"].size + d["e1_lM256"].size + d["e1_lR"].size)
    pwm_unique = 192 * (12 * 4 + 11 * 16 + 10 * 64)  # 165,888 underlying mono/di/tri weights
    s4_veto_sz = int(d["s4_W_veto"].size + d["s4_b_veto"].size + d["s4_mv_v"].size + d["s4_sv_v"].size)
    active_non_lut_floats = total_float - (pwm_lut - pwm_unique) - s4_veto_sz

    # Four Stage-2 prototype kernel heads (M4a-2, M4a-4, M4a-5, M4a-7)
    m4_krr_keys = [
        "s4_P_met2", "s4_protos2", "s4_W_m2", "s4_b_m2", "s4_g2",
        "s4_P_q64", "s4_protos4", "s4_W_m4", "s4_b_m4", "s4_g4",
        "s4_Pd_58", "s4_Ph_46", "s4_pr_d5", "s4_pr_h5", "s4_W_m5", "s4_b_m5", "s4_g5",
        "s4_P_unsup", "s4_protos7", "s4_W_m7", "s4_b_m7", "s4_g7",
    ]
    m4_krr_floats = sum(int(d[k].size) for k in m4_krr_keys)
    m4_krr_centroids = int(
        d["s4_protos2"].shape[0]
        + d["s4_protos4"].shape[0]
        + d["s4_pr_d5"].shape[0]
        + d["s4_pr_h5"].shape[0]
        + d["s4_protos7"].shape[0]
    )

    # Blend weights & dead veto check
    w_blend = d["s4_W_blend"]  # rows: [P_anch, M4a-1, M4a-2, M4a-4, M4a-5, M4a-7, intercept]
    w_veto_max = float(np.max(np.abs(d["s4_W_veto"])))
    assert w_veto_max == 0.0, f"Expected s4_W_veto == 0, got max abs {w_veto_max}"
    assert float(w_blend[0, 0]) == 0.0 and float(w_blend[0, 1]) == 0.0, "Expected P_anch blend weight == 0"

    krr_share_dev = float(w_blend[2:6, 0].sum() / w_blend[:6, 0].sum())
    krr_share_hk = float(w_blend[2:6, 1].sum() / w_blend[:6, 1].sum())
    m1_share_dev = float(w_blend[1, 0] / w_blend[:6, 0].sum())
    m1_share_hk = float(w_blend[1, 1] / w_blend[:6, 1].sum())

    assert krr_share_dev > 0.78 and krr_share_hk > 0.80
    assert m4_krr_floats > 8.0 * ds["total"]

    # Design matrix widths
    m1_width = int(d["s4_W_m1"].shape[0])
    stage2_total_width = int(
        d["s4_W_m1"].shape[0]
        + d["s4_W_m2"].shape[0]
        + d["s4_W_m4"].shape[0]
        + d["s4_W_m5"].shape[0]
        + d["s4_W_m7"].shape[0]
    )
    e3_prototypes = int(d["e3_C_win"].shape[0])

    # Homology sequence bank
    n_mem_seqs = int(hom["seq_nibbles"].shape[0])
    hom_nibbles = int(hom["seq_nibbles"].size)
    hom_ty4 = int(hom["ty4_f16"].size)

    # Helical-phase zero-out ablation on Engine 1v2 (Test set)
    hl, hl_model = load_hl_model()
    seq_u8, rc_u8, y_test = load_split("test")
    lib = hl_model["lib"]
    cp = hl_model["cp"]
    n_test, seq_len = seq_u8.shape
    d_e1 = cp["e1_W1"].shape[0]
    w1 = cp["e1_W1"]
    b1 = cp["e1_b1"]

    # In extract_e1_fused: o_c = 140 + 192*15 + 990 + 406 = 4416, 600 cos+sin helical cols (4416..5016)
    o_hel_start = 140 + hl_model["M"] * 15 + 990 + 406
    o_hel_end = o_hel_start + 600
    w1_no_hel = w1.copy()
    w1_no_hel[o_hel_start:o_hel_end, :] = 0.0

    pred_e1 = np.empty((n_test, 2), dtype=np.float32)
    pred_e1_no_hel = np.empty((n_test, 2), dtype=np.float32)
    xb = np.empty((4096, d_e1), dtype=np.float32)
    for start in range(0, n_test, 4096):
        end = min(start + 4096, n_test)
        bs = end - start
        sb = np.ascontiguousarray(seq_u8[start:end], np.uint8)
        rb = np.ascontiguousarray(rc_u8[start:end], np.uint8)
        x_slice = xb[:bs]
        lib.extract_e1_fused(
            hl._ptr(sb), hl._ptr(rb), bs, seq_len,
            hl._ptr(cp["e1_lL"]), hl._ptr(cp["e1_lM256"]), hl._ptr(cp["e1_lR"]),
            hl._ptr(cp["e1_roles"]), hl_model["M"],
            hl._ptr(hl_model["at5"]), hl._ptr(hl_model["m5"]), hl_model["n5"],
            hl._ptr(hl_model["m6"]), hl_model["n6"],
            hl._ptr(hl_model["e1_s6z"]), len(cp["e1_t6z"]),
            hl._ptr(hl_model["e1_s7"]), len(cp["e1_t7"]),
            hl._ptr(hl_model["e1_s8"]), len(cp["e1_t8"]),
            hl._ptr(hl_model["e1_sg"]),
            hl._ptr(x_slice), d_e1, ct.c_void_p(0), 0,
        )
        pred_e1[start:end] = (x_slice @ w1[:, :2] + b1[:2]).astype(np.float32)
        pred_e1_no_hel[start:end] = (x_slice @ w1_no_hel[:, :2] + b1[:2]).astype(np.float32)

    m_e1 = compute_metrics(pred_e1, y_test)
    m_e1_no_hel = compute_metrics(pred_e1_no_hel, y_test)
    hel_delta = m_e1_no_hel["Mean_PCC"] - m_e1["Mean_PCC"]

    # One representative per RC pair, identical rows in both conditions.
    # Override the checkpoint in memory without changing the original model.
    half = n_test // 2
    np.testing.assert_array_equal(seq_u8[half:], rc_u8[:half])
    np.testing.assert_array_equal(y_test[half:], y_test[:half])
    masked = {**hl_model, "cp": {**cp, "e1_W1": w1_no_hel}}
    baseline = hl.predict_both(hl_model, seq_u8[:half], rc_u8[:half])
    ablated = hl.predict_both(masked, seq_u8[:half], rc_u8[:half])
    stack = {}
    for name, before, after in zip(("parametric", "full"), baseline, ablated):
        a = compute_metrics(before, y_test[:half])
        b = compute_metrics(after, y_test[:half])
        assert np.isfinite(after).all() and not np.array_equal(before, after)
        stack[name] = {"baseline": a, "masked": b, "delta_mean_pcc": b["Mean_PCC"] - a["Mean_PCC"]}

    print("\n=== Test 3: Checkpoint Size, Blend Weights & Helical Ablation ===")
    print(f"  DeepSTARR CNN           : {ds['total']:>10,d} params | {ds['bytes']/1e6:6.2f} MB")
    print(
        f"  Pure Parametric HL      : {total_stored:>10,d} stored ({active_non_lut_floats:,d} estimated non-LUT floats) "
        f"| {par_bytes/1e6:6.2f} MB ({total_stored/ds['total']:.1f}x entries, {par_bytes/ds['bytes']:.1f}x disk)"
    )
    print(
        f"  Full HL (+Homology)     : +{n_mem_seqs:,d} memorized train seqs ({hom_nibbles:,d} bytes + {hom_ty4:,d} targets) "
        f"| {full_bytes/1e6:6.2f} MB ({full_bytes/ds['bytes']:.1f}x disk)"
    )
    print(
        f"  4 Stage-2 kernel heads  : {m4_krr_floats:>10,d} floats ({m4_krr_floats/ds['total']:.1f}x DeepSTARR alone), "
        f"{m4_krr_centroids:,d} centroids"
    )
    print(f"  Stage-2 M4a-1 width : {m1_width:,d} features ({m1_width/256:.1f}x DeepSTARR Dense_1=256)")
    print(f"  Stage-2 total width     : {stage2_total_width:,d} features across M4a-1/2/4/5/7")
    print(f"  Stage-1 E3 Conv net     : {e3_prototypes} K-means prototypes (1-layer 1D Conv, 1,062 channels/win)")
    print("\n  Final Stage-3 Blend Weights (`s4_W_blend`):")
    blend_names = ["P_anch (linear)", "M4a-1 (spline/gate/pair)", "M4a-2 (K-means KRR)", "M4a-4 (K-means KRR)", "M4a-5 (Dual K-means KRR)", "M4a-7 (Unsup K-means KRR)", "Intercept"]
    for idx, nm in enumerate(blend_names):
        print(f"    {nm:28s}: Dev={w_blend[idx,0]:+.4f}  Hk={w_blend[idx,1]:+.4f}")
    print(f"  4 K-means kernel heads share of blend : Dev={100*krr_share_dev:.1f}%, Hk={100*krr_share_hk:.1f}%")
    print(f"  M4a-1 share of blend             : Dev={100*m1_share_dev:.1f}%, Hk={100*m1_share_hk:.1f}%")
    print(f"  Stage-3 s4_W_veto max|w|             : {w_veto_max:.1e} (identically inactive)")
    print(
        f"  E1v2 10.5-bp Helical Block Ablation  : full={m_e1['Mean_PCC']:.5f} -> "
        f"zeroed={m_e1_no_hel['Mean_PCC']:.5f} (delta={hel_delta:+.5f})"
    )

    for name, scores in stack.items():
        print(f"  Frozen {name} Test mean r: {scores['baseline']['Mean_PCC']:.7f} -> "
              f"{scores['masked']['Mean_PCC']:.7f} (delta={scores['delta_mean_pcc']:+.7f})")

    assert total_stored > 8_000_000
    assert full_bytes / ds["bytes"] > 15.0
    assert abs(hel_delta) < 0.002

    print("\n[PASS] Test 3: Checkpoint accounting and frozen-stack ablation completed.")
    return {
        "deepstarr": ds,
        "hl_parametric_stored": total_stored,
        "hl_parametric_floats": total_float,
        "hl_parametric_active_non_lut_floats": active_non_lut_floats,
        "hl_parametric_bytes": par_bytes,
        "hl_homology_bytes": hom_bytes,
        "hl_full_bytes": full_bytes,
        "hl_memorized_train_seqs": n_mem_seqs,
        "m4_krr_floats": m4_krr_floats,
        "m4_krr_centroids": m4_krr_centroids,
        "m4_krr_blend_share_dev": krr_share_dev,
        "m4_krr_blend_share_hk": krr_share_hk,
        "m4_m1_blend_share_dev": m1_share_dev,
        "m4_m1_blend_share_hk": m1_share_hk,
        "m1_hidden_width": m1_width,
        "stage2_total_hidden_width": stage2_total_width,
        "e3_prototypes": e3_prototypes,
        "s4_W_blend": w_blend.tolist(),
        "s4_W_veto_max_abs": w_veto_max,
        "stack_test_helical_ablation": stack,
        "e1_test_full": m_e1,
        "e1_test_no_helical": m_e1_no_hel,
    }


def test_architecture_and_params() -> None:
    run_test()


if __name__ == "__main__":
    run_test()
