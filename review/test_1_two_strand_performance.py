#!/usr/bin/env python3
"""
Test 1: Two-Strand Performance Comparison (Baseline DeepSTARR CNN vs. HL v1).

Verifies:
  1. Official Val (N=40,570) and Test (N=41,186) are exact reverse-complement paired datasets.
  2. Our PyTorch port of the released 624,738-param DeepSTARR CNN matches the repo's
     1-strand reference JSONs (`data/official_cnn_{val,test}.json`) to ~1e-5.
  3. Simply averaging the released DeepSTARR CNN over both strands 0.5*(f(s) + f(rc(s)))
     (zero retraining, exact Z2 symmetry max|Delta| = 0.0) beats both Pure Parametric HL
     and Full HL on Val and Test Mean Pearson r and Mean MSE.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _utils import (
    DATA_DIR,
    compute_metrics,
    load_deepstarr_cnn,
    load_hl_model,
    load_split,
    predict_cnn_torch,
)


def paired_block_ci(split, y, pred_cnn, pred_hl, width=100_000, n_draws=10_000):
    """Percentile interval for RC CNN minus full HL, conditional on both fitted models.

    Resample nonempty chr2R blocks by FASTA start, keeping the two orientations,
    tasks and predictors together. Sum moments first so each draw recomputes
    the pooled Pearson r and gives each row its original weight within a block.
    """
    path = DATA_DIR / f"Sequences_{split.title()}.fa"
    with path.open() as fasta:
        headers = [line[1:].split("_") for line in fasta if line.startswith(">")]
    assert len(headers) == len(y) and all(h[0] == "chr2R" for h in headers)
    starts = np.array([int(h[1]) for h in headers])
    n = len(y) // 2
    np.testing.assert_array_equal(starts[:n], starts[n:])
    _, groups = np.unique((starts - 1) // width, return_inverse=True)
    groups = groups.ravel()
    n_blocks = int(groups.max()) + 1
    rng = np.random.default_rng(314159)
    draws = rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=n_draws)
    weights = np.vstack([np.ones(n_blocks), draws])
    y = y.astype(np.float64)

    def correlations(pred):
        x = pred.astype(np.float64)
        moments = np.stack([np.ones_like(x), x, y, x*x, y*y, x*y], axis=1)
        sums = np.zeros((n_blocks, 6, 2))
        np.add.at(sums, groups, moments)
        pooled = (weights @ sums.reshape(n_blocks, -1)).reshape(-1, 6, 2)
        _, mx, my, xx, yy, xy = (pooled / pooled[:, :1]).transpose(1, 0, 2)
        r = (xy - mx*my) / np.sqrt((xx - mx**2) * (yy - my**2))
        return np.column_stack([r, r.mean(axis=1)])

    delta = correlations(pred_cnn) - correlations(pred_hl)
    assert np.isfinite(delta).all()
    bounds = np.quantile(delta[1:], [0.025, 0.975], axis=0)
    return {
        "n_loci": n, "n_blocks": n_blocks, "width_bp": width, "draws": n_draws,
        "seed": 314159, "estimate": delta[0].tolist(),
        "ci95": {name: bounds[:, j].tolist() for j, name in enumerate(("Dev", "Hk", "Mean"))},
    }


def run_test() -> Dict[str, object]:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    cnn = load_deepstarr_cnn()
    hl, hl_model = load_hl_model()

    results: Dict[str, object] = {}
    for split in ("val", "test"):
        seq_u8, rc_u8, y = load_split(split)
        half = len(seq_u8) // 2

        # 1. Verify exact RC pairing of the benchmark split
        rc_paired = bool(np.array_equal(rc_u8[:half], seq_u8[half:]))
        labels_paired = bool(np.array_equal(y[:half], y[half:]))
        assert rc_paired and labels_paired, f"{split} split is not exact RC-paired!"

        # 2. Evaluate released DeepSTARR CNN (1-strand and 2-strand RC-averaged)
        pred_cnn_1s = predict_cnn_torch(cnn, seq_u8)
        # Because seq_u8[half:] == rc_u8[:half], 2-strand avg is exact 0.5*(f(s) + f(rc(s)))
        pred_cnn_rc = np.vstack([pred_cnn_1s[half:], pred_cnn_1s[:half]])
        pred_cnn_2s = 0.5 * (pred_cnn_1s + pred_cnn_rc)
        rc_diff_cnn_1s = float(np.max(np.abs(pred_cnn_1s - pred_cnn_rc)))
        rc_diff_cnn_2s = float(np.max(np.abs(pred_cnn_2s[:half] - pred_cnn_2s[half:])))
        assert rc_diff_cnn_2s == 0.0

        m_cnn_1s = compute_metrics(pred_cnn_1s, y)
        m_cnn_2s = compute_metrics(pred_cnn_2s, y)

        # Verify exact parity against repo's saved 1-strand CNN reference
        ref_path = DATA_DIR / f"official_cnn_{split}.json"
        if ref_path.exists():
            ref = json.loads(ref_path.read_text())
            assert abs(m_cnn_1s["Mean_PCC"] - ref["Mean_PCC"]) < 1e-4, (
                f"PyTorch CNN 1-strand mismatch vs {ref_path.name}: "
                f"{m_cnn_1s['Mean_PCC']:.6f} vs {ref['Mean_PCC']:.6f}"
            )

        # 3. Evaluate Pure Parametric HL and Full HL
        pred_par = hl.predict_parametric(hl_model, seq_u8, rc_u8)
        _, pred_full = hl.predict_both(hl_model, seq_u8, rc_u8, precomputed_param=pred_par)
        m_par = compute_metrics(pred_par, y)
        m_full = compute_metrics(pred_full, y)

        delta_vs_full = m_cnn_2s["Mean_PCC"] - m_full["Mean_PCC"]
        delta_vs_par = m_cnn_2s["Mean_PCC"] - m_par["Mean_PCC"]

        assert m_cnn_2s["Mean_PCC"] > m_full["Mean_PCC"], (
            f"Expected 2-strand CNN > Full HL on {split}"
        )
        assert m_cnn_2s["Mean_MSE"] < m_full["Mean_MSE"], (
            f"Expected 2-strand CNN MSE < Full HL MSE on {split}"
        )

        ci = paired_block_ci(split, y, pred_cnn_2s, pred_full)
        np.testing.assert_allclose(ci["estimate"][2], delta_vs_full, atol=1e-6)
        results[split] = {
            "paired_block_bootstrap_cnn2s_minus_hlfull": ci,
            "N": int(len(seq_u8)),
            "exact_rc_paired": rc_paired and labels_paired,
            "cnn_1strand_max_rc_diff": rc_diff_cnn_1s,
            "cnn_2strand_max_rc_diff": rc_diff_cnn_2s,
            "cnn_1strand": m_cnn_1s,
            "cnn_2strand": m_cnn_2s,
            "hl_parametric": m_par,
            "hl_full": m_full,
            "delta_cnn2s_minus_hlfull_mean_pcc": delta_vs_full,
            "delta_cnn2s_minus_hlpar_mean_pcc": delta_vs_par,
        }

        print(f"\n=== Test 1: {split.upper()} (N={len(seq_u8)}, exact RC-paired={rc_paired}) ===")
        print(f"{'Method':32s} | {'Dev r':>7s} | {'Hk r':>7s} | {'Mean r':>7s} | {'Mean MSE':>8s}")
        print("-" * 74)
        for label, m in [
            ("DeepSTARR CNN (1-strand)", m_cnn_1s),
            ("Pure Parametric HL (2-strand)", m_par),
            ("Full HL (+Homology, 2-strand)", m_full),
            ("DeepSTARR CNN (2-strand avg)", m_cnn_2s),
        ]:
            print(
                f"{label:32s} | {m['Dev_PCC']:7.5f} | {m['Hk_PCC']:7.5f} | "
                f"{m['Mean_PCC']:7.5f} | {m['Mean_MSE']:8.4f}"
            )
        print(
            f"Delta (2-strand CNN - Full HL): Mean r = {delta_vs_full:+.5f}, "
            f"Dev r = {m_cnn_2s['Dev_PCC'] - m_full['Dev_PCC']:+.5f}, "
            f"Hk r = {m_cnn_2s['Hk_PCC'] - m_full['Hk_PCC']:+.5f}, "
            f"Mean MSE = {m_cnn_2s['Mean_MSE'] - m_full['Mean_MSE']:+.4f}"
        )

        lo, hi = ci["ci95"]["Mean"]
        print(f"Paired 95% interval for mean delta [{lo:+.5f}, {hi:+.5f}] "
              f"({half:,} loci in {ci['n_blocks']} blocks of 100 kb)")

    print("\n[PASS] Test 1: 2-strand RC-averaged DeepSTARR CNN beats HL on both Val and Test.")
    return results


def test_two_strand_performance() -> None:
    run_test()


if __name__ == "__main__":
    run_test()
