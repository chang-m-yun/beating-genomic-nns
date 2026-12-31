#!/usr/bin/env python3
"""Run all 5 independent audit tests and save machine-readable results to review/results.json."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REVIEW_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REVIEW_DIR))

import test_1_two_strand_performance as t1
import test_2_cpu_runtime as t2
import test_3_architecture_and_params as t3
import test_4_leakage_audit as t4
import test_5_snail_vignette as t5


def main() -> None:
    t0 = time.perf_counter()
    summary = {
        "test_1_two_strand_performance": t1.run_test(),
        "test_2_cpu_runtime": t2.run_test(),
        "test_3_architecture_and_params": t3.run_test(),
        "test_4_leakage_audit": t4.run_test(),
        "test_5_snail_vignette": t5.run_test(),
    }
    out_path = REVIEW_DIR / "results.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nAll 5 audit tests PASSED in {time.perf_counter() - t0:.1f}s. Saved {out_path.name}.")


if __name__ == "__main__":
    main()
