#!/usr/bin/env python3
"""
Test 2: Matched 4-Thread CPU Runtime Benchmark (PyTorch DeepSTARR CNN vs. OpenMP C++ HL).

Verifies:
  1. The repository's original CNN reference (`prepare_data.py`) evaluated Conv1D via a
     hand-rolled NumPy `as_strided` + `np.tensordot` loop, whereas `hl_deepstarr.py`
     compiles custom OpenMP/AVX2/BMI2 C++.
  2. Measure the matched-thread ratios. Hardware, CPU load and the BLAS backend
     affect wall time, so check prediction parity rather than a required speedup.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _utils import (
    REPO_ROOT,
    load_deepstarr_cnn,
    load_hl_model,
    load_split,
    predict_cnn_torch,
)


def run_test(n_threads: int = 4) -> Dict[str, object]:
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    torch.set_num_threads(n_threads)

    # 1. Static source audit of prepare_data.py vs hl_deepstarr.py
    prep_src = (REPO_ROOT / "prepare_data.py").read_text()
    hl_src = (REPO_ROOT / "hl_deepstarr.py").read_text()
    uses_numpy_strided_conv = ("as_strided" in prep_src) and ("np.tensordot" in prep_src)
    uses_openmp_bmi2_cpp = ("-fopenmp" in hl_src) and ("-mbmi2" in hl_src)
    assert uses_numpy_strided_conv, "Expected naive NumPy as_strided + tensordot Conv1D in prepare_data.py"
    assert uses_openmp_bmi2_cpp, "Expected OpenMP + BMI2 compiled C++ in hl_deepstarr.py"

    # 2. Load Test split (N=41,186) and both models
    seq_u8, rc_u8, _ = load_split("test")
    cnn = load_deepstarr_cnn()
    hl, hl_model = load_hl_model()

    # Short warmup (512 sequences) to exclude one-time thread-pool / cache initialization
    _ = predict_cnn_torch(cnn, seq_u8[:512])
    _ = hl.predict_parametric(hl_model, seq_u8[:512], rc_u8[:512])

    # 3. Time PyTorch DeepSTARR CNN (1-strand on all 41,186 sequences)
    t0 = time.perf_counter()
    p_1s = predict_cnn_torch(cnn, seq_u8, batch_size=2048)
    t_cnn_1s = time.perf_counter() - t0

    # 4. Time PyTorch DeepSTARR CNN (explicit 2-strand evaluation on arbitrary N=41,186 sequences)
    t0 = time.perf_counter()
    p_f = predict_cnn_torch(cnn, seq_u8, batch_size=2048)
    p_r = predict_cnn_torch(cnn, rc_u8, batch_size=2048)
    p_2s = 0.5 * (p_f + p_r)
    t_cnn_2s = time.perf_counter() - t0

    # 5. Time Pure Parametric HL and Full HL on the exact same 41,186 sequences
    t0 = time.perf_counter()
    pred_par = hl.predict_parametric(hl_model, seq_u8, rc_u8)
    t_hl_par = time.perf_counter() - t0

    t0 = time.perf_counter()
    _, pred_full = hl.predict_both(hl_model, seq_u8, rc_u8, precomputed_param=pred_par)
    t_hl_hom = time.perf_counter() - t0
    t_hl_full = t_hl_par + t_hl_hom

    spd_1s_vs_par = t_hl_par / t_cnn_1s
    spd_1s_vs_full = t_hl_full / t_cnn_1s
    spd_2s_vs_par = t_hl_par / t_cnn_2s
    spd_2s_vs_full = t_hl_full / t_cnn_2s

    print(f"\n=== Test 2: Matched {n_threads}-Thread CPU Runtime on Held-Out Test (N={len(seq_u8)}) ===")
    print(f"  prepare_data.py naive NumPy as_strided + tensordot Conv1D : {uses_numpy_strided_conv}")
    print(f"  hl_deepstarr.py compiled OpenMP + BMI2 C++               : {uses_openmp_bmi2_cpp}")
    print(f"  PyTorch DeepSTARR CNN (1-strand)                         : {t_cnn_1s:6.2f}s")
    print(f"  PyTorch DeepSTARR CNN (2-strand RC-avg)                  : {t_cnn_2s:6.2f}s")
    print(f"  Pure Parametric HL (OpenMP/BMI2 C++)                     : {t_hl_par:6.2f}s")
    print(f"  Full HL (+5-seed Homology)                               : {t_hl_full:6.2f}s (+{t_hl_hom:.2f}s hom)")
    print(f"  Speedup (PyTorch 1-strand CNN vs Pure Param / Full HL)   : {spd_1s_vs_par:.2f}x / {spd_1s_vs_full:.2f}x")
    print(f"  Speedup (PyTorch 2-strand CNN vs Pure Param / Full HL)   : {spd_2s_vs_par:.2f}x / {spd_2s_vs_full:.2f}x")

    # The two explicit passes should reproduce Test 1's cheaper paired average.
    half = len(seq_u8) // 2
    np.testing.assert_array_equal(seq_u8[half:], rc_u8[:half])
    np.testing.assert_allclose(p_2s, 0.5 * (p_1s + np.roll(p_1s, half, axis=0)), atol=1e-4)
    for pred in (p_1s, p_2s, pred_par, pred_full):
        assert pred.shape == (len(seq_u8), 2) and np.isfinite(pred).all()
    print("\n[PASS] Test 2: Prediction checks passed. Ratios above 1 favor PyTorch.")
    return {
        "n_threads": n_threads,
        "N": int(len(seq_u8)),
        "uses_numpy_strided_conv": uses_numpy_strided_conv,
        "uses_openmp_bmi2_cpp": uses_openmp_bmi2_cpp,
        "cnn_1strand_sec": t_cnn_1s,
        "cnn_2strand_sec": t_cnn_2s,
        "hl_parametric_sec": t_hl_par,
        "hl_full_sec": t_hl_full,
        "speedup_1s_vs_param": spd_1s_vs_par,
        "speedup_1s_vs_full": spd_1s_vs_full,
        "speedup_2s_vs_param": spd_2s_vs_par,
        "speedup_2s_vs_full": spd_2s_vs_full,
    }


def test_cpu_runtime() -> None:
    run_test()


if __name__ == "__main__":
    run_test()
