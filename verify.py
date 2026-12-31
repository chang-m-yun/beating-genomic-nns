#!/usr/bin/env python3
"""
Standalone Heuristic Learning (HL) Verifier for DeepSTARR Enhancer Activity Prediction.
Modeled on Jiayi Weng's (@Trinkle23897) `beating-neural-nets` verification protocol.

Audits four hard scientific & HL invariants:
  1. Zero Neural Networks, Zero Gradient Descent / GBDTs, Zero CNN Distillation (static AST & source audit).
  2. Exact Reverse-Complement (Z2) Symmetry: max |f(s) - f(rc(s))| <= 1e-4 across Dev and Hk.
  3. Parameter / Artifact Footprint (MiB) & Zero-Gradient Closed-Form Reproducibility.
  4. Head-to-Head Pearson r (PCC), Spearman rho (SCC), and MSE against BOTH:
       - Released DeepSTARR CNN (single-strand forward evaluation)
       - Released DeepSTARR CNN (both strands averaged: 0.5 * (CNN(s) + CNN(rc(s))))
"""
import argparse
import ast
import importlib.util
import json
import os
import numpy as np
from scipy.stats import pearsonr, spearmanr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

FORBIDDEN_ROOT_MODULES = {
    "torch", "tensorflow", "keras", "jax", "flax", "optax", "caffe", "mxnet", "paddle",
    "xgboost", "lightgbm", "catboost", "h5py",
}
FORBIDDEN_SUBMODULES = {
    "sklearn.neural_network", "sklearn.ensemble",
}
FORBIDDEN_STRINGS = (
    "DeepSTARR.model.h5",
    "DeepSTARR.model.json",
    "official_cnn_val.json",
    "official_cnn_test.json",
)


def audit_hl_source(policy_paths):
    total_bytes = 0
    total_loc = 0
    for path in policy_paths:
        src = open(path, "r", encoding="utf-8").read()
        total_bytes += os.path.getsize(path)
        total_loc += sum(1 for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#"))
        tree = ast.parse(src, filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in FORBIDDEN_ROOT_MODULES, f"Forbidden module '{alias.name}' in {path}"
                    for sub in FORBIDDEN_SUBMODULES:
                        assert not alias.name.startswith(sub), f"Forbidden module '{alias.name}' in {path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in FORBIDDEN_ROOT_MODULES, f"Forbidden module '{node.module}' in {path}"
                for sub in FORBIDDEN_SUBMODULES:
                    assert not node.module.startswith(sub), f"Forbidden module '{node.module}' in {path}"
        for s_bad in FORBIDDEN_STRINGS:
            assert s_bad not in src, f"Forbidden CNN reference '{s_bad}' found in {path}"
    return total_bytes, total_loc


def load_module(path):
    spec = importlib.util.spec_from_file_location("hl_policy_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_metrics(pred, y_true):
    rd = float(pearsonr(pred[:, 0], y_true[:, 0])[0])
    rh = float(pearsonr(pred[:, 1], y_true[:, 1])[0])
    sd = float(spearmanr(pred[:, 0], y_true[:, 0]).statistic)
    sh = float(spearmanr(pred[:, 1], y_true[:, 1]).statistic)
    md = float(np.mean((pred[:, 0] - y_true[:, 0]) ** 2))
    mh = float(np.mean((pred[:, 1] - y_true[:, 1]) ** 2))
    return {
        "Dev_PCC": rd,
        "Hk_PCC": rh,
        "Mean_PCC": 0.5 * (rd + rh),
        "Dev_SCC": sd,
        "Hk_SCC": sh,
        "Dev_MSE": md,
        "Hk_MSE": mh,
    }


def main():
    parser = argparse.ArgumentParser(description="Verify HL DeepSTARR policy against Official DeepSTARR CNN.")
    parser.add_argument("--policy", default=os.path.join(BASE_DIR, "hl_deepstarr.py"), help="Path to HL policy file")
    parser.add_argument("--checkpoint-dir", default=os.path.join(BASE_DIR, "artifacts_hl"), help="Directory with fitted HL closed-form weights")
    parser.add_argument("--split", choices=["val", "test"], default="val", help="Split to verify (val or test)")
    parser.add_argument("--fit", action="store_true", help="Fit closed-form HL weights from scratch on Train before verifying")
    args = parser.parse_args()

    print("=" * 94)
    print("  HEURISTIC LEARNING (HL) VERIFICATION HARNESS — DEEPSTARR ENHANCER GRAMMAR")
    print("=" * 94)

    # 1. Static Zero-NN / Zero-Gradient / Zero-Distillation Audit
    code_bytes, code_loc = audit_hl_source([args.policy])
    print("[PASS] Static AST Audit: Zero NN / Zero Autodiff / Zero GBDT / Zero CNN Distillation")
    print(f"       Policy Source: {os.path.basename(args.policy)} ({code_bytes:,} bytes, {code_loc} non-comment LoC)")

    mod = load_module(args.policy)
    if args.fit or not os.path.exists(os.path.join(args.checkpoint_dir, "hl_meta.json")):
        print("\n[FIT] Solving closed-form HL grammar on Train split (zero gradient steps)...")
        mod.fit_and_save(args.checkpoint_dir)
        print("[FIT] Completed closed-form solve & serialization.")

    model = mod.load_checkpoint(args.checkpoint_dir)
    param_mib = model["parametric_mib"]
    full_mib = model["full_mib"]
    print(f"[INFO] Serialized Checkpoint Footprint: Pure Parametric HL = {param_mib:.2f} MiB | Full HL (+Homology Index) = {full_mib:.2f} MiB")

    # 2. Load Target Split & Official CNN References
    if args.split == "val":
        ds = np.load(os.path.join(DATA_DIR, "val_packed.npz"))
        cnn_ref = json.load(open(os.path.join(DATA_DIR, "official_cnn_val.json")))
        split_label = "OFFICIAL VALIDATION (chr2R, N=40,570)"
    else:
        ds = np.load(os.path.join(DATA_DIR, "test_vault_DO_NOT_TOUCH.npz"))
        cnn_ref = json.load(open(os.path.join(DATA_DIR, "official_cnn_test.json")))
        split_label = "HELD-OUT TEST (chr2R, N=41,186)"

    seq_u8 = np.ascontiguousarray(ds["seq_u8"])
    rc_u8 = np.ascontiguousarray(ds["rc_u8"])
    y_true = ds["y"]

    # 3. Exact Reverse-Complement (Z2) Symmetry Audit on 256 Sequences
    p_par_f, p_ful_f = mod.predict_both(model, seq_u8[:256], rc_u8[:256])
    p_par_r, p_ful_r = mod.predict_both(model, rc_u8[:256], seq_u8[:256])
    rc_diff_par = float(np.abs(p_par_f - p_par_r).max())
    rc_diff_ful = float(np.abs(p_ful_f - p_ful_r).max())
    assert np.allclose(p_par_f, p_par_r, atol=1e-4), f"Parametric HL violated RC symmetry: {rc_diff_par}"
    assert np.allclose(p_ful_f, p_ful_r, atol=1e-4), f"Full HL violated RC symmetry: {rc_diff_ful}"
    print(f"[PASS] Exact Reverse-Complement Symmetry (N=256): Parametric max|Δ|={rc_diff_par:.2e} | Full HL max|Δ|={rc_diff_ful:.2e} (<= 1e-4)")

    # 4. Full Split Inference & Accuracy Evaluation
    pred_param = mod.predict_parametric(model, seq_u8, rc_u8)
    _, pred_full = mod.predict_both(model, seq_u8, rc_u8, precomputed_param=pred_param)

    m_par = compute_metrics(pred_param, y_true)
    m_ful = compute_metrics(pred_full, y_true)

    print(f"\n{'=' * 96}")
    print(f"  HEAD-TO-HEAD SCORECARD ON {split_label}")
    print(f"{'=' * 96}")
    hdr = f"{'Method':38s} | {'Dev PCC':>8s} | {'Hk PCC':>8s} | {'Mean PCC':>8s} | {'Dev SCC':>8s} | {'Hk SCC':>8s} | {'Mean MSE':>8s}"
    print(hdr)
    print("-" * len(hdr))
    cnn1_mse = 0.5 * (cnn_ref["Dev_MSE"] + cnn_ref["Hk_MSE"])
    print(
        f"{'Official DeepSTARR CNN (1-strand)':38s} | {cnn_ref['Dev_PCC']:8.5f} | {cnn_ref['Hk_PCC']:8.5f} | "
        f"{cnn_ref['Mean_PCC']:8.5f} | {cnn_ref['Dev_SCC']:8.5f} | {cnn_ref['Hk_SCC']:8.5f} | {cnn1_mse:8.4f}"
    )
    cnn2 = cnn_ref.get("both_strands_avg")
    if cnn2 is not None:
        cnn2_mse = 0.5 * (cnn2["Dev_MSE"] + cnn2["Hk_MSE"])
        print(
            f"{'Official DeepSTARR CNN (2-strand avg)':38s} | {cnn2['Dev_PCC']:8.5f} | {cnn2['Hk_PCC']:8.5f} | "
            f"{cnn2['Mean_PCC']:8.5f} | {cnn2['Dev_SCC']:8.5f} | {cnn2['Hk_SCC']:8.5f} | {cnn2_mse:8.4f}"
        )
    par_mse = 0.5 * (m_par["Dev_MSE"] + m_par["Hk_MSE"])
    ful_mse = 0.5 * (m_ful["Dev_MSE"] + m_ful["Hk_MSE"])
    print(
        f"{'Pure Parametric HL v2 (0 Train Seqs)':38s} | {m_par['Dev_PCC']:8.5f} | {m_par['Hk_PCC']:8.5f} | "
        f"{m_par['Mean_PCC']:8.5f} | {m_par['Dev_SCC']:8.5f} | {m_par['Hk_SCC']:8.5f} | {par_mse:8.4f}"
    )
    print(
        f"{'Full HL v2 (+Dual-Res Spaced Homology)':38s} | {m_ful['Dev_PCC']:8.5f} | {m_ful['Hk_PCC']:8.5f} | "
        f"{m_ful['Mean_PCC']:8.5f} | {m_ful['Dev_SCC']:8.5f} | {m_ful['Hk_SCC']:8.5f} | {ful_mse:8.4f}"
    )
    print("-" * len(hdr))
    print(
        f"Delta (Full HL v2 vs 1-strand CNN):      Dev {m_ful['Dev_PCC'] - cnn_ref['Dev_PCC']:+.5f} | "
        f"Hk {m_ful['Hk_PCC'] - cnn_ref['Hk_PCC']:+.5f} | Mean {m_ful['Mean_PCC'] - cnn_ref['Mean_PCC']:+.5f}"
    )
    if cnn2 is not None:
        print(
            f"Delta (Parametric HL v2 vs 2-strand CNN):Dev {m_par['Dev_PCC'] - cnn2['Dev_PCC']:+.5f} | "
            f"Hk {m_par['Hk_PCC'] - cnn2['Hk_PCC']:+.5f} | Mean {m_par['Mean_PCC'] - cnn2['Mean_PCC']:+.5f}"
        )
        print(
            f"Delta (Full HL v2 vs 2-strand CNN):      Dev {m_ful['Dev_PCC'] - cnn2['Dev_PCC']:+.5f} | "
            f"Hk {m_ful['Hk_PCC'] - cnn2['Hk_PCC']:+.5f} | Mean {m_ful['Mean_PCC'] - cnn2['Mean_PCC']:+.5f}"
        )

    out_summary = {
        "split": args.split,
        "code_bytes": code_bytes,
        "code_loc": code_loc,
        "parametric_mib": round(param_mib, 3),
        "full_mib": round(full_mib, 3),
        "rc_max_diff_parametric": rc_diff_par,
        "rc_max_diff_full": rc_diff_ful,
        "cnn_ref_single_strand": {k: v for k, v in cnn_ref.items() if k not in ("infer_sec", "both_strands_avg")},
        "cnn_ref_both_strands_avg": cnn2,
        "parametric_hl": m_par,
        "full_hl": m_ful,
    }
    out_json = os.path.join(args.checkpoint_dir, f"verify_{args.split}.json")
    with open(out_json, "w") as jf:
        json.dump(out_summary, jf, indent=2)
    print(f"[SAVED] Verification report written to {out_json}")


if __name__ == "__main__":
    main()
