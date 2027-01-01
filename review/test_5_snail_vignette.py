#!/usr/bin/env python3
"""Check the two v1 steric denominators and evaluate training locus #65638.

Scan the four Snail-side bases outside AP-1. Cross every single-base
change there with every single-base change on the AP-1 side. The shared
TG and flanking sequence are fixed. Scores are predictions at one locus.
"""
from __future__ import annotations

import argparse
import csv
import ctypes as ct
import re
import sys
from itertools import product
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
    for idx, line in enumerate(lines):
        if not re.search(r"za\[p\]\s*/\s*\(1\.f\s*\+\s*wz\)", line):
            continue
        # Pin the local source pattern in v1. Other parts of the model
        # combine different motifs, so this checks only these denominators.
        loop = max(i for i in range(idx) if "for (int m = 0;" in lines[i])
        body = "".join("".join(lines[loop:idx]).split())
        assert "tL=lL+(size_t)m*4097" in body and "za[p]=zf+zr;" in body
        init, update = ("".join(x.split()) for x in lines[idx - 2:idx])
        assert init == "floatwz=za[p];"
        assert update.replace("W_pwm", "W") == (
            "for(intk=1;k<=3;++k)wz+=gw[k]*"
            "(((p-k>=0)?za[p-k]:0.f)+((p+k<W)?za[p+k]:0.f));"
        )
        hits.append({"line": idx + 1, "line_text": line.strip(), "motif_loop": loop + 1,
                     "wz_update": lines[idx - 1].strip()})
    assert len(hits) == 2, f"Expected E1v2 and E2 steric denominators, found {len(hits)}"
    return {"steric_sites": hits}


def distance(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b, strict=True))


def summarize(values: np.ndarray) -> dict:
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
        "positive": int((values > 0).sum()),
        "negative": int((values < 0).sum()),
    }


def run_test(tsv: Path | None = None) -> Dict[str, object]:
    code_audit = audit_steric_denominator_code()

    seq_tr, _, y_tr, oof_res = unpack_homology_train()
    wt_seq = decode_u8_seq(seq_tr[65638])
    y_dev_true = float(y_tr[65638, 0])
    oof_dev_pred = float(y_tr[65638, 0] - oof_res[65638, 0])

    # Confirm 0-indexed bp 49..59 (slice 49:60) is CAGGTGACTCA
    p_col = wt_seq.find("CAGGTGACTCA")
    assert p_col == 49, f"Expected CAGGTGACTCA at 0-idx 49, found {p_col}"

    prefix, tail = wt_seq[49:53], wt_seq[55:60]
    words = map("".join, product("ACGT", repeat=4))
    alternatives = [word for word in words if word != prefix]
    singles = [a for a in alternatives if distance(a, prefix) == 1]
    tail_singles = [tail[:i] + b + tail[i+1:] for i, old in enumerate(tail) for b in "ACGT" if b != old]
    assert len(singles) == 12 and len(tail_singles) == 15
    assert all(distance(tail, b) == 1 for b in tail_singles)

    # Use the same WT and single-edit predictions in every interaction contrast.
    sites = [(prefix, tail)] + [(a, tail) for a in alternatives] + [(prefix, "AAAAA")]
    sites.extend(product([prefix] + singles, tail_singles))
    index = {site: i for i, site in enumerate(sites)}
    seqs = [wt_seq[:49] + a + "TG" + b + wt_seq[60:] for a, b in sites]
    assert seqs[0] == wt_seq and len(set(seqs)) == len(sites) == 452
    assert all(seqs[index[a, tail]][53:] == wt_seq[53:] for a in alternatives)

    # Retain the original four examples and AP-1 control for direct comparison.
    variants = [("WT", 0)]
    for i, a in enumerate(("AAAG", "TCAA", "CTTT", "ACGA"), 1):
        variants.append((f"Mut{i}_{a}", index[a, tail]))
    variants.append(("Mut_AP1", index[prefix, "AAAAA"]))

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
    quench_idx = 131  # extract_e1_fused assigns log1pf(qd) here.
    quench_vals = xb[:, quench_idx].astype(float)
    quench_w = float(cp["e1_W1"][quench_idx, 0])
    e1_dev = (xb @ cp["e1_W1"][:, 0] + cp["e1_b1"][0]).astype(float)

    # Pure Parametric HL & Full HL
    param, full = hl.predict_both(hl_model, u8, rc)
    p_par, p_full = param[:, 0].astype(float), full[:, 0].astype(float)

    # 2-strand DeepSTARR CNN
    cnn = load_deepstarr_cnn()
    p_cnn = 0.5 * (predict_cnn_torch(cnn, u8)[:, 0] + predict_cnn_torch(cnn, rc)[:, 0])

    rows = []
    print("\n=== Test 5: Locus #65638 ('Persian Cat' / Snail-vs-AP-1) Forensic Audit ===")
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
    for name, i in variants:
        seq = seqs[i]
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
        f"\n  Mean delta across the four original prefix edits: "
        f"HL Param = {mean_hl_snail_delta:+.4f}, 2-strand CNN = {mean_cnn_snail_delta:+.4f}"
    )

    # Regression checks on the original examples, independent of their interpretation.
    assert abs(p_par[0] - (-0.7143)) < 0.01 and abs(oof_dev_pred - (-0.8094)) < 0.01
    np.testing.assert_allclose(
        [mean_hl_snail_delta, mean_cnn_snail_delta, ap1_mut["e1_delta"], ap1_mut["hl_param_delta"]],
        [0.0976, 0.1405, -0.778, -0.360], atol=0.002,
    )

    scores = {"quench25bp": quench_vals, "e1_dev": e1_dev, "hl_param_dev": p_par,
              "hl_full_dev": p_full, "cnn_2str_dev": p_cnn.astype(float)}
    scan = {}
    for name, y in scores.items():
        assert np.isfinite(y).all()
        intact = y[[index[a, tail] for a in alternatives]]
        s = y[[index[a, tail] for a in singles]]
        a = y[[index[prefix, b] for b in tail_singles]]
        both = y[[[index[x, b] for b in tail_singles] for x in singles]]
        interaction = both - s[:, None] - a[None, :] + y[0]
        assert interaction.shape == (12, 15)
        scan[name] = {
            "wt": float(y[0]),
            "all_delta": summarize(intact - y[0]),
            "single_delta": summarize(s - y[0]),
            "interaction": summarize(interaction),
            "all_above_zero": int((intact > 0).sum()),
        }
        print(f"  {name:14s} | mean delta (255) {np.mean(intact - y[0]):+.5f} | "
              f"singles (12) {np.mean(s - y[0]):+.5f} | interaction (180) {interaction.mean():+.5f}")

    np.testing.assert_allclose(
        [scan["hl_param_dev"][key]["mean"] for key in ("all_delta", "single_delta", "interaction")],
        [0.03439, 0.05003, -0.01041], atol=0.002,
    )
    if tsv is not None:
        with tsv.open("w", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(["site_49_59", "prefix_edits", "tail_edits", *scores])
            for i, (a, b) in enumerate(sites):
                writer.writerow([seqs[i][49:60], distance(a, prefix), distance(b, tail),
                                 *(f"{y[i]:.8f}" for y in scores.values())])

    print("\n[PASS] Test 5: Audited the two v1 kernels and scored 452 distinct sequences.")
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
        "prefix_scan": scan,
        "quench25bp_e1_dev_weight": quench_w,
    }


def test_snail_vignette() -> None:
    run_test()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", type=Path, help="Export all 452 model predictions")
    run_test(parser.parse_args().tsv)
