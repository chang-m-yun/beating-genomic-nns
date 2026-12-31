#!/usr/bin/env python3
"""
Test 4: Cross-Fold CV Leakage Audit, Live 10-mer Leak Counterfactual, and Multi-Run Test Check.

Verifies:
  1. Static code audit of `hl_deepstarr.py`: documents exact lines where PWMs, k-mer screens,
     unsupervised/corr-weighted PCAs, feature selection, and all 30,664 K-means centroids
     (576 in E3 + 30,088 in Stage 4) are fit across all 4 training folds BEFORE fold splits
     (noting accurately that only a small supervised projection slice uses `_oof_sup_subspace`).
  2. Live counterfactual on Engine 6's exact C++ `screen_10mers` + `extract_gkm8_and_10mer`
     + Ridge pipeline across the 201,148 unique training loci (4 contiguous ~50k folds):
     screening 10-mers on all 4 folds (as coded) artificially inflates Fold-0 "OOF" Dev r
     while degrading actual Held-Out Test Dev r compared to strict 3-fold screening.
  3. Multi-run Test evaluation audit (`runs/trials.jsonl` + `artifacts_hl/verify_test.json`):
     proves Held-Out Test was unlocked on earlier prototypes (`v0`, `v5`) before the final
     `hl_deepstarr.py` run, contradicting the claim of only touching Test once after freezing.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _utils import (
    ARTIFACTS_DIR,
    REPO_ROOT,
    load_hl_model,
    load_split,
    unpack_homology_train,
)


def audit_pre_split_leaks(src_lines: List[str]) -> List[Dict[str, object]]:
    """Locate exact lines in hl_deepstarr.py where global fit precedes 4-fold CV."""
    checks: List[Tuple[str, str]] = [
        ("E1v2: 192 PWMs discovered on full train before 4-fold CV", r"= discover_sign_concordant_trinuc_pwms\(lib, seq_u8, rc_u8, y_trn"),
        ("E2: 430k-candidate k-mer screen on full train before 4-fold CV", r"lib\.screen_full_spectrum\(_ptr\(seq_tr\)"),
        ("E3: supervised P_win + 576 K-means centroids on full train before 4-fold CV", r"C_win = fast_kmeans\(Um_sub\[sel_w\], 576"),
        ("E6: 1.58M gapped-8mer & 10-mer screen on full train before 4-fold CV", r"lib\.screen_10mers\(_ptr\(seq_tr\)"),
        ("E6: 64 archetype K-means targets built on full train before 4-fold CV", r"Y78 = build_cis_regulatory_archetypes\(seq_tr, rc_tr, y_tr"),
        ("E9A: top-1344 7-mer screening on full train before 4-fold CV", r"top1344 = np\.argsort\("),
        ("Stage 4: cb mean/std standardization on full train before 4-fold CV", r"cmu = C_raw\.mean\(0, keepdims=True\)"),
        ("Stage 4a: M4a-1 corr_d/corr_h + ep_idx/gate_idx on full train before 4-fold CV", r"ep_idx_arr = np\.array\(list\(dict\.fromkeys"),
        ("Stage 4a: M4a-2 unsupervised 190D PCA + 7,680 K-means centroids on full train", r"protos2 = fast_kmeans\(Zm2\[sel_p\], 6144"),
        ("Stage 4b: M4a-4 corr-weighted PCA + 7,168 K-means centroids on full train", r"protos4 = fast_kmeans\(Zq\[sel_p\], 6144"),
        ("Stage 4b: M4a-5 corr-weighted PCAs + 7,560 K-means centroids on full train", r"pr_d5 = fast_kmeans\(Zd5\[sel_d5\]"),
        ("Stage 4b: M4a-7 unsupervised 200D PCA + 7,680 K-means centroids on full train", r"protos7 = fast_kmeans\(Zunsup\[sel_p\], 6144"),
    ]
    found = []
    for desc, pat in checks:
        line_no = None
        for idx, line in enumerate(src_lines, 1):
            if re.search(pat, line):
                line_no = idx
                break
        assert line_no is not None, f"Could not find expected pattern for: {desc}"
        found.append({"line": line_no, "description": desc})
    return found


def run_10mer_leak_counterfactual() -> Dict[str, float]:
    """Run Engine 6's exact 10-mer screener + Ridge in Leaky (all 4 folds) vs Strict (3 train folds)."""
    hl, hl_model = load_hl_model()
    lib = hl_model["lib"]

    seq_tr, rc_tr, y_tr, oof_res = unpack_homology_train()
    seq_te, rc_te, y_te = load_split("test")
    n_tr, seq_len = seq_tr.shape

    # Contiguous 4-way folds (~50k each; training FASTA is ordered by chromosome)
    folds = np.minimum(3, (np.arange(n_tr) * 4) // n_tr).astype(np.int32)
    m_tr = folds != 0
    m_va = folds == 0

    # Canonical 10-mer mapping (identical to fit_stage_e69a)
    rc10 = np.array([hl._rc(c, 10) for c in range(1048576)], dtype=np.int32)
    _, m10 = np.unique(np.minimum(np.arange(1048576, dtype=np.int32), rc10), return_inverse=True)
    m10 = m10.astype(np.int32)
    n10 = int(m10.max() + 1)

    d, h = y_tr[:, 0], y_tr[:, 1]
    rd, rh = oof_res[:, 0], oof_res[:, 1]
    p_base_d, p_base_h = d - rd, h - rh
    crd = (d > 1.8).astype(np.float32) - ((p_base_d > 0.35) & (d < -0.3)).astype(np.float32)
    crh = (h > 1.8).astype(np.float32) - ((p_base_h > 0.35) & (h < -0.3)).astype(np.float32)

    def make_y6(mask: np.ndarray) -> np.ndarray:
        cols = [d[mask], h[mask], rd[mask], rh[mask], crd[mask], crh[mask]]
        return np.ascontiguousarray(np.column_stack([c - c.mean() for c in cols]), dtype=np.float32)

    dummy_pext = np.zeros(1, dtype=np.uint32)
    dummy_span = np.array([32], dtype=np.int32)
    dummy_sg8 = np.full(65536, -1, dtype=np.int32)

    def eval_protocol(screen_mask: np.ndarray) -> Dict[str, float]:
        s_sc = np.ascontiguousarray(seq_tr[screen_mask], np.uint8)
        r_sc = np.ascontiguousarray(rc_tr[screen_mask], np.uint8)
        y6_sc = make_y6(screen_mask)
        cnt10 = np.zeros(1048576, dtype=np.float32)
        sum10 = np.zeros((1048576, 6), dtype=np.float32)
        lib.screen_10mers(
            hl._ptr(s_sc), hl._ptr(r_sc), len(s_sc), seq_len,
            hl._ptr(y6_sc), hl._ptr(cnt10), hl._ptr(sum10),
        )
        c_can = np.bincount(m10, weights=cnt10, minlength=n10)
        dn = np.sqrt(c_can + 10.0)
        ysd = y6_sc.std(0) + 1e-8
        zs = [np.abs(np.bincount(m10, weights=sum10[:, ch], minlength=n10)) / dn / ysd[ch] for ch in range(6)]
        z_dev = np.maximum(0.70 * zs[0], np.maximum(zs[2], 0.90 * zs[4]))
        z_hk = np.maximum(0.70 * zs[1], np.maximum(zs[3], 0.90 * zs[5]))
        k_keep = 1400
        kd = int(0.60 * k_keep)
        chosen = list(dict.fromkeys(list(np.argsort(-z_dev)[:kd]) + list(np.argsort(-z_hk)[: k_keep - kd])))
        seen = set(chosen)
        for j in np.argsort(-np.maximum(z_dev, z_hk)):
            if len(chosen) >= k_keep:
                break
            if int(j) not in seen:
                chosen.append(int(j))
                seen.add(int(j))
        tp = np.array(chosen[:k_keep], dtype=np.int32)
        lt = np.full(n10, -1, dtype=np.int32)
        lt[tp] = np.arange(k_keep, dtype=np.int32)
        s10_lut = np.ascontiguousarray(lt[m10], dtype=np.int32)

        d10 = 2 * k_keep

        def extract_10(s_arr: np.ndarray, r_arr: np.ndarray) -> np.ndarray:
            out = np.empty((len(s_arr), d10), dtype=np.float32)
            for a in range(0, len(s_arr), 16384):
                e = min(a + 16384, len(s_arr))
                sb = np.ascontiguousarray(s_arr[a:e], np.uint8)
                rb = np.ascontiguousarray(r_arr[a:e], np.uint8)
                ob = np.empty((e - a, d10), dtype=np.float32)
                lib.extract_gkm8_and_10mer(
                    hl._ptr(sb), hl._ptr(rb), e - a, seq_len,
                    hl._ptr(dummy_pext), hl._ptr(dummy_span), 0,
                    hl._ptr(dummy_sg8), 0, hl._ptr(s10_lut), k_keep,
                    hl._ptr(ob), d10,
                )
                out[a:e] = ob
            return out

        idx_tr = np.where(m_tr)[0]
        g_mat = np.zeros((d10, d10), dtype=np.float64)
        h_mat = np.zeros((d10, 2), dtype=np.float64)
        sx = np.zeros(d10, dtype=np.float64)
        for a in range(0, len(idx_tr), 16384):
            sub = idx_tr[a : a + 16384]
            xb = extract_10(seq_tr[sub], rc_tr[sub])
            g_mat += (xb.T @ xb).astype(np.float64)
            h_mat += (y_tr[sub].T @ xb).T.astype(np.float64)
            sx += xb.sum(0, dtype=np.float64)
        sy = y_tr[idx_tr].sum(0, dtype=np.float64)
        w, b = hl.solve_scaled_gram(g_mat, h_mat, sx, sy, len(idx_tr), [38000.0])[38000.0]

        x_va = extract_10(seq_tr[m_va], rc_tr[m_va])
        p_va = x_va @ w + b
        x_te = extract_10(seq_te, rc_te)
        p_te = x_te @ w + b
        return {
            "oof_dev_r": float(pearsonr(p_va[:, 0], y_tr[m_va, 0])[0]),
            "oof_hk_r": float(pearsonr(p_va[:, 1], y_tr[m_va, 1])[0]),
            "oof_mean_r": 0.5 * (
                float(pearsonr(p_va[:, 0], y_tr[m_va, 0])[0])
                + float(pearsonr(p_va[:, 1], y_tr[m_va, 1])[0])
            ),
            "test_dev_r": float(pearsonr(p_te[:, 0], y_te[:, 0])[0]),
            "test_hk_r": float(pearsonr(p_te[:, 1], y_te[:, 1])[0]),
            "test_mean_r": 0.5 * (
                float(pearsonr(p_te[:, 0], y_te[:, 0])[0])
                + float(pearsonr(p_te[:, 1], y_te[:, 1])[0])
            ),
        }

    leaky = eval_protocol(np.ones(n_tr, dtype=bool))
    strict = eval_protocol(m_tr)
    return {
        "leaky": leaky,
        "strict": strict,
        "delta_oof_dev_r": leaky["oof_dev_r"] - strict["oof_dev_r"],
        "delta_oof_mean_r": leaky["oof_mean_r"] - strict["oof_mean_r"],
        "delta_test_dev_r": leaky["test_dev_r"] - strict["test_dev_r"],
        "delta_test_mean_r": leaky["test_mean_r"] - strict["test_mean_r"],
    }


def audit_test_unlocks() -> List[Dict[str, object]]:
    """Parse runs/trials.jsonl and artifacts_hl/verify_test.json for Test unlock history."""
    trials_path = REPO_ROOT / "runs" / "trials.jsonl"
    test_runs = []
    for line in trials_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if "Test" in rec:
            test_runs.append({
                "timestamp": rec.get("timestamp"),
                "policy": rec.get("policy"),
                "test_dev_pcc": rec["Test"]["Dev_PCC"],
                "test_hk_pcc": rec["Test"]["Hk_PCC"],
                "test_mean_pcc": rec["Test"]["Mean_PCC"],
            })
    verify_test = json.loads((ARTIFACTS_DIR / "verify_test.json").read_text())
    test_runs.append({
        "timestamp": "final_hl_v1",
        "policy": "hl_deepstarr.py (Full HL)",
        "test_dev_pcc": verify_test["full_hl"]["Dev_PCC"],
        "test_hk_pcc": verify_test["full_hl"]["Hk_PCC"],
        "test_mean_pcc": verify_test["full_hl"]["Mean_PCC"],
    })
    return test_runs


def run_test() -> Dict[str, object]:
    src_lines = (REPO_ROOT / "hl_deepstarr.py").read_text().splitlines()
    pre_split_leaks = audit_pre_split_leaks(src_lines)
    test_runs = audit_test_unlocks()
    cf = run_10mer_leak_counterfactual()

    print("\n=== Test 4: Cross-Fold Leakage Audit & Multi-Run Test Evaluation ===")
    print(f"  Static audit: {len(pre_split_leaks)} global pre-split fitting steps found in hl_deepstarr.py:")
    for item in pre_split_leaks:
        print(f"    L{item['line']:4d}: {item['description']}")

    print("\n  Engine 6 10-mer Screening Counterfactual (Fold-0 OOF vs Held-Out Test):")
    print(
        f"    Leaky  (screen all 4 folds): Fold-0 Dev={cf['leaky']['oof_dev_r']:.5f}, "
        f"Mean={cf['leaky']['oof_mean_r']:.5f} | Test Dev={cf['leaky']['test_dev_r']:.5f}, "
        f"Mean={cf['leaky']['test_mean_r']:.5f}"
    )
    print(
        f"    Strict (screen 3 trn folds): Fold-0 Dev={cf['strict']['oof_dev_r']:.5f}, "
        f"Mean={cf['strict']['oof_mean_r']:.5f} | Test Dev={cf['strict']['test_dev_r']:.5f}, "
        f"Mean={cf['strict']['test_mean_r']:.5f}"
    )
    print(
        f"    Delta  (Leaky - Strict)    : Fold-0 Dev={cf['delta_oof_dev_r']:+.5f}, "
        f"Mean={cf['delta_oof_mean_r']:+.5f} (fake OOF gain!) | "
        f"Test Dev={cf['delta_test_dev_r']:+.5f}, Mean={cf['delta_test_mean_r']:+.5f} "
        f"(pure leak mirage = {cf['delta_oof_dev_r'] - cf['delta_test_dev_r']:+.5f} Dev)"
    )

    print(f"\n  Documented Held-Out Test unlocks ({len(test_runs)} total in repo):")
    for r in test_runs:
        print(
            f"    {str(r['timestamp']):20s} | {r['policy']:32s} | "
            f"Dev={r['test_dev_pcc']:.5f} Hk={r['test_hk_pcc']:.5f} Mean={r['test_mean_pcc']:.5f}"
        )

    assert len(pre_split_leaks) == 12
    assert cf["delta_oof_dev_r"] > 0.010, "Expected > +0.010 fake OOF Dev inflation from 10-mer leak"
    assert (cf["delta_oof_dev_r"] - cf["delta_test_dev_r"]) > 0.010, (
        "Expected > +0.010 OOF-vs-Test leakage inflation"
    )
    assert cf["delta_test_mean_r"] < 0.001, "Expected no real Held-Out Test Mean gain from leaky screening"
    assert len(test_runs) >= 3, "Expected >= 3 documented Test evaluations (v0, v5, final HL)"

    print("\n[PASS] Test 4: Pre-split CV leakage, counterfactual inflation, and multi-run Test checks verified.")
    return {
        "pre_split_leaks": pre_split_leaks,
        "counterfactual_10mer": cf,
        "documented_test_runs": test_runs,
    }


def test_leakage_audit() -> None:
    run_test()


if __name__ == "__main__":
    run_test()
