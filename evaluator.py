import os
import sys
import time
import json
import argparse
import importlib.util
import numpy as np
from scipy.linalg import solve, solve_triangular
from scipy.linalg.blas import ssyrk
from scipy.stats import pearsonr, spearmanr

sys.stdout.reconfigure(line_buffering=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RUNS_DIR = os.path.join(BASE_DIR, "runs")
os.makedirs(RUNS_DIR, exist_ok=True)


def load_policy_module(policy_path):
    spec = importlib.util.spec_from_file_location("candidate_policy", policy_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def accumulate_gram(mod, state, seq_u8, rc_u8, bit4, rc_bit4, y, chunk_size=32768):
    """Stream batches to accumulate X^T X, X^T Y, sum(X) via native multi-threaded AVX-512 SGEMM."""
    N = len(seq_u8)
    C_cnt = y.shape[1]
    G = None
    H = None
    sum_x = None
    for s in range(0, N, chunk_size):
        e = min(s + chunk_size, N)
        Xb = mod.extract_batch(state, seq_u8[s:e], rc_u8[s:e], bit4[s:e], rc_bit4[s:e])
        if Xb.dtype != np.float32 or not Xb.flags["C_CONTIGUOUS"]:
            Xb = np.ascontiguousarray(Xb, dtype=np.float32)
        if G is None:
            D = Xb.shape[1]
            G = np.zeros((D, D), dtype=np.float64)
            H = np.zeros((D, C_cnt), dtype=np.float64)
            sum_x = np.zeros(D, dtype=np.float64)
        # Native NumPy SGEMM (Xb.T @ Xb) uses AVX-512 SPR multi-threading with zero f2py Fortran copy
        G += (Xb.T @ Xb)
        # Compute (C, B) @ (B, D) -> (C, D) sequentially in C-order (avoids 1.74GB cache-thrashing Xb.T.astype(float64)!)
        H += (y[s:e].astype(np.float32).T @ Xb).T.astype(np.float64)
        sum_x += Xb.sum(axis=0, dtype=np.float64)
    # Enforce exact symmetry
    G = 0.5 * (G + G.T)
    return G, H, sum_x, N


def fit_ridge_from_gram(G, H, sum_x, sum_y, N, lambdas, pen_mult=None):
    """
    Standardize features using training mean/std, then solve closed-form Ridge
    W = solve(Gn + lam * diag(pen_mult), Hn) via fast float32 LAPACK Cholesky.
    """
    mu = sum_x / N
    mean_y = sum_y / N
    Gc = G - N * np.outer(mu, mu)
    Hc = H - np.outer(mu, sum_y)

    var = np.maximum(np.diag(Gc) / N, 1e-12)
    sd = np.sqrt(var)
    inv_sd = 1.0 / sd

    Gn = (Gc * inv_sd[:, None]) * inv_sd[None, :]
    Hn = Hc * inv_sd[:, None]
    Gn32 = Gn.astype(np.float32)
    Hn32 = Hn.astype(np.float32)
    D = Gn.shape[0]
    diag_idx = np.arange(D)
    base_diag = Gn32[diag_idx, diag_idx].copy()
    pm = np.ones(D, dtype=np.float32) if pen_mult is None else np.asarray(pen_mult, dtype=np.float32)

    models = {}
    for lam in lambdas:
        Gn32[diag_idx, diag_idx] = base_diag + np.float32(lam) * pm
        Wn = solve(Gn32, Hn32, assume_a="pos", check_finite=False).astype(np.float64)
        W_raw = Wn * inv_sd[:, None]
        b_raw = mean_y - mu @ W_raw
        models[lam] = (W_raw.astype(np.float32), b_raw.astype(np.float32))

    return models, mu, sd, Gn, Hn, mean_y


def predict_linear_stream(mod, state, seq_u8, rc_u8, bit4, rc_bit4, models, chunk_size=8192):
    """Predict for multiple Ridge lambdas in one streaming pass via fast BLAS SGEMM."""
    N = len(seq_u8)
    lams = list(models.keys())
    L_cnt = len(lams)
    D, C_cnt = models[lams[0]][0].shape
    # Stack (D, L, C) -> reshape to (D, L*C) for one single SGEMM call per chunk!
    W_flat = np.ascontiguousarray(
        np.stack([models[l][0] for l in lams], axis=1).reshape(D, L_cnt * C_cnt),
        dtype=np.float32,
    )
    b_stack = np.stack([models[l][1] for l in lams], axis=0)  # (L, C)
    preds = np.zeros((L_cnt, N, C_cnt), dtype=np.float32)

    for s in range(0, N, chunk_size):
        e = min(s + chunk_size, N)
        Xb = mod.extract_batch(state, seq_u8[s:e], rc_u8[s:e], bit4[s:e], rc_bit4[s:e])
        if Xb.dtype != np.float32:
            Xb = Xb.astype(np.float32, copy=False)
        # (B, D) @ (D, L*C) -> (B, L, C) -> (L, B, C)
        yb = (Xb @ W_flat).reshape(e - s, L_cnt, C_cnt).transpose(1, 0, 2)
        preds[:, s:e, :] = yb + b_stack[:, None, :]
    return {l: preds[i] for i, l in enumerate(lams)}


def run_omp_gram(Gn, Hn_col, y_centered_sq, N, k_steps=(10, 25, 50, 100, 200, 400)):
    """
    Closed-form Orthogonal Matching Pursuit (OMP) strictly using the standardized
    Gram matrix Gn = Xn^T Xn and Hn_col = Xn^T yc (zero gradients, zero data pass!).
    Uses preallocated contiguous G_sel buffer -> completes max_k=400 on D=7000 in <0.4s!
    """
    D = Gn.shape[0]
    max_k = min(max(k_steps), D)
    selected = []
    used = np.zeros(D, dtype=bool)
    L_chol = np.zeros((max_k, max_k), dtype=np.float64)
    G_sel = np.empty((D, max_k), dtype=np.float64)
    corr = Hn_col.copy()
    w_curr = None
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
            L_chol[0, 0] = np.sqrt(Gn[j, j] + 1e-6)
        else:
            g_vec = G_sel[selected[:-1], step]
            v = solve_triangular(L_chol[:step, :step], g_vec, lower=True, check_finite=False)
            L_chol[step, :step] = v
            diag = max(Gn[j, j] + 1e-6 - np.dot(v, v), 1e-8)
            L_chol[step, step] = np.sqrt(diag)

        h_sub = Hn_col[selected]
        z = solve_triangular(L_chol[: step + 1, : step + 1], h_sub, lower=True, check_finite=False)
        w_curr = solve_triangular(L_chol[: step + 1, : step + 1].T, z, lower=False, check_finite=False)

        # Contiguous DGEMV instead of 350MB fancy-indexing copy Gn[:, selected]!
        corr = Hn_col - G_sel[:, : step + 1] @ w_curr

        k_now = step + 1
        if k_now in k_steps:
            w_full = np.zeros(D, dtype=np.float64)
            w_full[selected] = w_curr
            ladder[k_now] = (list(selected), w_full)

    return ladder


def print_oof_diagnostics(seq_u8, chrs, folds, y_true, y_oof):
    """Leak-free Residual Case Conference computed STRICTLY on Train 4-Fold OOF!"""
    print("\n================ OOF RESIDUAL CASE CONFERENCE (TRAIN ONLY) ================")
    for t_idx, t_name in enumerate(["Dev", "Hk"]):
        yt = y_true[:, t_idx]
        yp = y_oof[:, t_idx]
        r = pearsonr(yp, yt)[0]
        rho = spearmanr(yp, yt).statistic
        mse = np.mean((yp - yt) ** 2)
        print(f"[{t_name} OOF Overall] PCC={r:.5f} | Spearman={rho:.5f} | MSE={mse:.5f}")
        fold_str = []
        for f in range(4):
            m = folds == f
            rf = pearsonr(yp[m], yt[m])[0]
            fold_str.append(f"Fold{f}({chrs[m][0]}): {rf:.4f}")
        print("  By Chromosome Fold:", " | ".join(fold_str))

        # Decile calibration check (reveals saturation / noise floor nonlinearity!)
        qs = np.percentile(yt, np.linspace(0, 100, 11))
        dec_info = []
        for d in range(10):
            if d < 9:
                m = (yt >= qs[d]) & (yt < qs[d + 1])
            else:
                m = (yt >= qs[d]) & (yt <= qs[d + 1])
            dec_info.append(f"D{d+1}:true={yt[m].mean():+.2f}/pred={yp[m].mean():+.2f}")
        print("  Decile Calibration (1..5):", " | ".join(dec_info[:5]))
        print("  Decile Calibration (6..10):", " | ".join(dec_info[5:]))

        # Sequence property correlations with residual (yt - yp)
        res = yt - yp  # >0 means False Negative (underpredicted), <0 means False Positive (overpredicted)
        gc = ((seq_u8 == 1) | (seq_u8 == 2)).mean(axis=1)
        cpg = ((seq_u8[:, :-1] == 1) & (seq_u8[:, 1:] == 2)).mean(axis=1)
        at_run = (
            ((seq_u8[:, :-3] == 0) & (seq_u8[:, 1:-2] == 0) & (seq_u8[:, 2:-1] == 0) & (seq_u8[:, 3:] == 0))
            | ((seq_u8[:, :-3] == 3) & (seq_u8[:, 1:-2] == 3) & (seq_u8[:, 2:-1] == 3) & (seq_u8[:, 3:] == 3))
        ).mean(axis=1)
        center_gc = ((seq_u8[:, 84:165] == 1) | (seq_u8[:, 84:165] == 2)).mean(axis=1)
        flank_gc = 0.5 * (
            ((seq_u8[:, :60] == 1) | (seq_u8[:, :60] == 2)).mean(axis=1)
            + ((seq_u8[:, 189:] == 1) | (seq_u8[:, 189:] == 2)).mean(axis=1)
        )
        other_pred = y_oof[:, 1 - t_idx]
        print(
            f"  Residual (true-pred) corr: GC={pearsonr(res, gc)[0]:+.4f}, "
            f"CpG={pearsonr(res, cpg)[0]:+.4f}, PolyA/T_4={pearsonr(res, at_run)[0]:+.4f}, "
            f"Center-Flank_GC={pearsonr(res, center_gc - flank_gc)[0]:+.4f}, "
            f"Pred^2={pearsonr(res, yp**2)[0]:+.4f}, OtherProgPred={pearsonr(res, other_pred)[0]:+.4f}"
        )

        # Fast 6-mer residual enrichment scan on a 50k subsample of Train OOF to find missing motifs!
        sub_idx = np.arange(0, len(seq_u8), 8)
        sub_s = seq_u8[sub_idx]
        sub_r = res[sub_idx]
        valid6 = (sub_s <= 3)
        # Encode 6-mers into 0..4095
        k_codes = (
            (sub_s[:, :-5].astype(np.int32) << 10)
            | (sub_s[:, 1:-4].astype(np.int32) << 8)
            | (sub_s[:, 2:-3].astype(np.int32) << 6)
            | (sub_s[:, 3:-2].astype(np.int32) << 4)
            | (sub_s[:, 4:-1].astype(np.int32) << 2)
            | sub_s[:, 5:].astype(np.int32)
        )
        ok_m = (
            valid6[:, :-5] & valid6[:, 1:-4] & valid6[:, 2:-3]
            & valid6[:, 3:-2] & valid6[:, 4:-1] & valid6[:, 5:]
        )
        # Sum residual per 6-mer occurrence
        r_centered = sub_r - sub_r.mean()
        w_mat = np.broadcast_to(r_centered[:, None], k_codes.shape)[ok_m]
        flat_k = k_codes[ok_m]
        k_res_sum = np.bincount(flat_k, weights=w_mat, minlength=4096)
        k_cnt = np.bincount(flat_k, minlength=4096)
        k_z = k_res_sum / (np.sqrt(np.maximum(k_cnt, 1)) * sub_r.std() + 1e-8)
        bases = "ACGT"
        def k2s(c):
            return "".join(bases[(c >> (2 * (5 - b))) & 3] for b in range(6))
        top_under = np.argsort(-k_z)[:8]
        top_over = np.argsort(k_z)[:8]
        print("  Top 6-mers in False Negatives (true > pred):", ", ".join(f"{k2s(c)}({k_z[c]:+.1f})" for c in top_under))
        print("  Top 6-mers in False Positives (pred > true):", ", ".join(f"{k2s(c)}({k_z[c]:+.1f})" for c in top_over))

        # Print top 3 extreme OOF False Positives and False Negatives
        fp_idx = np.argsort(res)[:3]
        fn_idx = np.argsort(-res)[:3]
        b_arr = np.array(list("ACGTN"))
        print("  Sample OOF False Positives (Overpredicted):")
        for idx in fp_idx:
            s_str = "".join(b_arr[seq_u8[idx]])
            print(f"    idx={idx} ({chrs[idx]}) true={yt[idx]:+.2f} pred={yp[idx]:+.2f} | center80={s_str[84:164]}")
        print("  Sample OOF False Negatives (Underpredicted):")
        for idx in fn_idx:
            s_str = "".join(b_arr[seq_u8[idx]])
            print(f"    idx={idx} ({chrs[idx]}) true={yt[idx]:+.2f} pred={yp[idx]:+.2f} | center80={s_str[84:164]}")
    print("===========================================================================\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("policy", help="Path to policy python file")
    parser.add_argument("--no-diag", action="store_true", help="Skip OOF residual report")
    parser.add_argument("--run-omp", action="store_true", help="Evaluate closed-form OMP sparse rule ladder")
    parser.add_argument("--unlock-final-test", action="store_true", help="ONLY USE ONCE AT THE VERY END")
    args = parser.parse_args()

    t_start = time.time()
    mod = load_policy_module(args.policy)
    code_bytes = os.path.getsize(args.policy)
    with open(args.policy) as pf:
        code_lines = sum(1 for line in pf if line.strip() and not line.strip().startswith("#"))

    print(f"Evaluating Policy: {args.policy} ({code_bytes} bytes, {code_lines} non-comment LoC)")

    tr = np.load(os.path.join(DATA_DIR, "train_packed.npz"))
    va = np.load(os.path.join(DATA_DIR, "val_packed.npz"))

    seq_tr, rc_tr, bit_tr, rcbit_tr, y_tr, folds, chrs = (
        tr["seq_u8"], tr["rc_u8"], tr["bit4"], tr["rc_bit4"], tr["y"], tr["folds"], tr["chrs"]
    )
    seq_va, rc_va, bit_va, rcbit_va, y_va = (
        va["seq_u8"], va["rc_u8"], va["bit4"], va["rc_bit4"], va["y"]
    )

    lambdas = getattr(mod, "RIDGE_LAMBDAS", [100.0, 500.0, 2000.0, 8000.0, 25000.0, 80000.0, 250000.0])
    has_discover = hasattr(mod, "discover")
    has_stage2 = hasattr(mod, "fit_stage2") and hasattr(mod, "predict_stage2")
    s2_takes_state = getattr(mod, "STAGE2_USES_STATE", False)

    # Check if Train second half is exact RC duplicate of first half with identical targets
    half_tr = len(seq_tr) // 2
    if (
        len(seq_tr) % 2 == 0
        and np.array_equal(rc_tr[:half_tr], seq_tr[half_tr:])
        and np.array_equal(y_tr[:half_tr], y_tr[half_tr:])
    ):
        seq_tr = seq_tr[:half_tr]
        rc_tr = rc_tr[:half_tr]
        bit_tr = bit_tr[:half_tr]
        rcbit_tr = rcbit_tr[:half_tr]
        y_tr = y_tr[:half_tr]
        folds = folds[:half_tr]
        chrs = chrs[:half_tr]
        print(f"Verified exact RC-paired Train set -> using {half_tr} unique genomic loci (2.0x lossless speedup)")

    # 1. 4-Fold Leave-One-Chromosome-Out Cross-Validation strictly inside Train
    t_oof0 = time.time()
    y_tr_aug = mod.build_aux_targets(y_tr) if hasattr(mod, "build_aux_targets") else y_tr
    C_aug = y_tr_aug.shape[1]
    has_subblocks = hasattr(mod, "get_subblock_slices")

    import hashlib as _hl
    with open(args.policy, "rb") as _pf:
        pol_sha = _hl.sha256(_pf.read()).hexdigest()[:16]
    oof_cache_path = os.path.join(RUNS_DIR, f"s1_oof_{pol_sha}.npz")

    def _make_subblock_wb(W_base, mu_vec, slices):
        D_loc = W_base.shape[0]
        K_loc = len(slices)
        W_sb = np.zeros((D_loc, 2 * K_loc), dtype=np.float32)
        b_sb = np.zeros(2 * K_loc, dtype=np.float32)
        for kb, (sb, eb) in enumerate(slices):
            w_d = W_base[sb:eb, 0]
            w_h = W_base[sb:eb, 1]
            W_sb[sb:eb, 2 * kb] = w_d
            W_sb[sb:eb, 2 * kb + 1] = w_h
            b_sb[2 * kb] = -float(mu_vec[sb:eb] @ w_d)
            b_sb[2 * kb + 1] = -float(mu_vec[sb:eb] @ w_h)
        return W_sb, b_sb

    fold_states = [None] * 4
    if os.path.exists(oof_cache_path):
        print(f"  [Cache Hit] Loading deterministic Stage-1 4-Fold OOF from {os.path.basename(oof_cache_path)}")
        cdata = np.load(oof_cache_path)
        s1_oof = cdata["s1_oof"]
        best_lam = [float(x) for x in cdata["best_lam"]]
        for c_idx in range(2):
            c_name = "Dev" if c_idx == 0 else "Hk"
            r = pearsonr(s1_oof[:, c_idx], y_tr_aug[:, c_idx])[0]
            print(f"Stage-1 OOF Best Lambda [{c_name}]: lam={best_lam[c_idx]} -> OOF_PCC={r:.5f}")
        if has_discover and has_stage2 and s2_takes_state:
            for f in range(4):
                m_trn = ~(folds == f)
                fold_states[f] = mod.discover(
                    seq_tr[m_trn], rc_tr[m_trn], bit_tr[m_trn], rcbit_tr[m_trn], y_tr[m_trn]
                )
        elif not has_discover:
            state_global = mod.init_state()
            fold_states = [state_global] * 4
    else:
        oof_preds_by_lam = {l: np.zeros((len(y_tr), C_aug), dtype=np.float32) for l in lambdas}
        oof_subblocks = None

        if not has_discover:
            state_global = mod.init_state()
            x_f = mod.extract_batch(state_global, seq_tr[:64], rc_tr[:64], bit_tr[:64], rcbit_tr[:64])
            x_r = mod.extract_batch(state_global, rc_tr[:64], seq_tr[:64], rcbit_tr[:64], bit_tr[:64])
            assert np.allclose(x_f, x_r, atol=1e-4), "Policy is NOT reverse-complement symmetric!"

            G_folds, H_folds, sx_folds, sy_folds, n_folds = [], [], [], [], []
            for f in range(4):
                fold_states[f] = state_global
                m = folds == f
                Gf, Hf, sxf, nf = accumulate_gram(
                    mod, state_global, seq_tr[m], rc_tr[m], bit_tr[m], rcbit_tr[m], y_tr_aug[m]
                )
                G_folds.append(Gf)
                H_folds.append(Hf)
                sx_folds.append(sxf)
                sy_folds.append(y_tr_aug[m].astype(np.float64).sum(axis=0))
                n_folds.append(nf)

            G_all = sum(G_folds)
            H_all = sum(H_folds)
            sx_all = sum(sx_folds)
            sy_all = sum(sy_folds)
            N_all = sum(n_folds)
            D = G_all.shape[0]

            pen_global = mod.get_feature_penalties(state_global) if hasattr(mod, "get_feature_penalties") else None
            for f in range(4):
                m = folds == f
                models_f, _, _, _, _, _ = fit_ridge_from_gram(
                    G_all - G_folds[f],
                    H_all - H_folds[f],
                    sx_all - sx_folds[f],
                    sy_all - sy_folds[f],
                    N_all - n_folds[f],
                    lambdas,
                    pen_mult=pen_global,
                )
                pf = predict_linear_stream(
                    mod, state_global, seq_tr[m], rc_tr[m], bit_tr[m], rcbit_tr[m], models_f
                )
                for l in lambdas:
                    oof_preds_by_lam[l][m] = pf[l]
        else:
            for f in range(4):
                m_val = folds == f
                m_trn = ~m_val
                state_f = mod.discover(
                    seq_tr[m_trn], rc_tr[m_trn], bit_tr[m_trn], rcbit_tr[m_trn], y_tr[m_trn]
                )
                fold_states[f] = state_f
                if f == 0:
                    x_f = mod.extract_batch(state_f, seq_tr[:64], rc_tr[:64], bit_tr[:64], rcbit_tr[:64])
                    x_r = mod.extract_batch(state_f, rc_tr[:64], seq_tr[:64], rcbit_tr[:64], bit_tr[:64])
                    assert np.allclose(x_f, x_r, atol=1e-4), "Policy is NOT reverse-complement symmetric!"
                pen_f = mod.get_feature_penalties(state_f) if hasattr(mod, "get_feature_penalties") else None
                G_trn, H_trn, sx_trn, n_trn = accumulate_gram(
                    mod, state_f, seq_tr[m_trn], rc_tr[m_trn], bit_tr[m_trn], rcbit_tr[m_trn], y_tr_aug[m_trn]
                )
                sy_trn = y_tr_aug[m_trn].astype(np.float64).sum(axis=0)
                models_f, mu_f, _, _, _, _ = fit_ridge_from_gram(
                    G_trn, H_trn, sx_trn, sy_trn, n_trn, lambdas, pen_mult=pen_f
                )
                if has_subblocks:
                    sb_slices = mod.get_subblock_slices(state_f)
                    if oof_subblocks is None:
                        oof_subblocks = np.zeros((len(y_tr), 2 * len(sb_slices)), dtype=np.float32)
                    ld_ref = 22000.0 if 22000.0 in models_f else lambdas[len(lambdas) // 2]
                    lh_ref = 7500.0 if 7500.0 in models_f else lambdas[len(lambdas) // 2]
                    W_ref = np.column_stack([models_f[ld_ref][0][:, 0], models_f[lh_ref][0][:, 1]])
                    W_sb, b_sb = _make_subblock_wb(W_ref, mu_f, sb_slices)
                    if 2 * len(sb_slices) == C_aug:
                        models_stream = dict(models_f)
                        models_stream["__sub__"] = (W_sb, b_sb)
                        pf = predict_linear_stream(
                            mod, state_f, seq_tr[m_val], rc_tr[m_val], bit_tr[m_val], rcbit_tr[m_val], models_stream
                        )
                        oof_subblocks[m_val] = pf.pop("__sub__")
                    else:
                        pf = predict_linear_stream(
                            mod, state_f, seq_tr[m_val], rc_tr[m_val], bit_tr[m_val], rcbit_tr[m_val], models_f
                        )
                        oof_subblocks[m_val] = predict_linear_stream(
                            mod, state_f, seq_tr[m_val], rc_tr[m_val], bit_tr[m_val], rcbit_tr[m_val], {0: (W_sb, b_sb)}
                        )[0]
                else:
                    pf = predict_linear_stream(
                        mod, state_f, seq_tr[m_val], rc_tr[m_val], bit_tr[m_val], rcbit_tr[m_val], models_f
                    )
                for l in lambdas:
                    oof_preds_by_lam[l][m_val] = pf[l]
                print(f"  [OOF Fold {f}] completed (elapsed {time.time() - t_oof0:.1f}s)")

        best_lam = [None] * C_aug
        s1_oof = np.zeros((len(y_tr), C_aug), dtype=np.float32)
        for c_idx in range(C_aug):
            best_r = -1.0
            for l in lambdas:
                r = pearsonr(oof_preds_by_lam[l][:, c_idx], y_tr_aug[:, c_idx])[0]
                if r > best_r:
                    best_r = r
                    best_lam[c_idx] = l
            s1_oof[:, c_idx] = oof_preds_by_lam[best_lam[c_idx]][:, c_idx]
            if c_idx < 2:
                c_name = "Dev" if c_idx == 0 else "Hk"
                print(f"Stage-1 OOF Best Lambda [{c_name}]: lam={best_lam[c_idx]} -> OOF_PCC={best_r:.5f}")

        if oof_subblocks is not None:
            s1_oof = np.hstack([s1_oof, oof_subblocks])
        np.savez(oof_cache_path, s1_oof=s1_oof, best_lam=np.array(best_lam, dtype=np.float64))

    # Optional Stage-2 closed-form nonlinear saturation & multi-TF epistasis calibrator (strictly OOF!)
    y_oof_final = s1_oof[:, :2].copy()
    if has_stage2 and not (args.no_diag and os.path.exists(oof_cache_path)):
        for f in range(4):
            m_val = folds == f
            m_trn = ~m_val
            if s2_takes_state:
                s2_f = mod.fit_stage2(
                    fold_states[f], s1_oof[m_trn], seq_tr[m_trn], rc_tr[m_trn], bit_tr[m_trn], rcbit_tr[m_trn], y_tr[m_trn]
                )
                y_oof_final[m_val] = mod.predict_stage2(
                    s2_f, fold_states[f], s1_oof[m_val], seq_tr[m_val], rc_tr[m_val], bit_tr[m_val], rcbit_tr[m_val]
                )
            else:
                s2_f = mod.fit_stage2(
                    s1_oof[m_trn], seq_tr[m_trn], rc_tr[m_trn], bit_tr[m_trn], rcbit_tr[m_trn], y_tr[m_trn]
                )
                y_oof_final[m_val] = mod.predict_stage2(
                    s2_f, s1_oof[m_val], seq_tr[m_val], rc_tr[m_val], bit_tr[m_val], rcbit_tr[m_val]
                )
        r_dev_s2 = pearsonr(y_oof_final[:, 0], y_tr[:, 0])[0]
        r_hk_s2 = pearsonr(y_oof_final[:, 1], y_tr[:, 1])[0]
        print(f"Stage-2 OOF Calibrated: Dev_PCC={r_dev_s2:.5f}, Hk_PCC={r_hk_s2:.5f}, Mean={0.5*(r_dev_s2+r_hk_s2):.5f}")

    oof_sec = time.time() - t_oof0

    # 2. Fit Full Train Model in Closed Form
    t_fit0 = time.time()
    if has_discover:
        state_global = mod.discover(seq_tr, rc_tr, bit_tr, rcbit_tr, y_tr)
        G_all, H_all, sx_all, N_all = accumulate_gram(
            mod, state_global, seq_tr, rc_tr, bit_tr, rcbit_tr, y_tr_aug
        )
        sy_all = y_tr_aug.astype(np.float64).sum(axis=0)
        D = G_all.shape[0]

    pen_global = mod.get_feature_penalties(state_global) if hasattr(mod, "get_feature_penalties") else None
    unique_lams = sorted(set(best_lam) | ({22000.0, 7500.0} & set(lambdas)))
    full_models, mu_all, sd_all, Gn_all, Hn_all, mean_y_all = fit_ridge_from_gram(
        G_all, H_all, sx_all, sy_all, N_all, unique_lams, pen_mult=pen_global
    )
    W_full = np.column_stack([full_models[best_lam[c]][0][:, c] for c in range(C_aug)])
    b_full = np.array([full_models[best_lam[c]][1][c] for c in range(C_aug)], dtype=np.float32)
    if has_subblocks:
        sb_slices_g = mod.get_subblock_slices(state_global)
        ld_ref = 22000.0 if 22000.0 in full_models else best_lam[0]
        lh_ref = 7500.0 if 7500.0 in full_models else best_lam[1]
        W_ref_g = np.column_stack([full_models[ld_ref][0][:, 0], full_models[lh_ref][0][:, 1]])
        W_sb_g, b_sb_g = _make_subblock_wb(W_ref_g, mu_all, sb_slices_g)
        W_full = np.hstack([W_full, W_sb_g])
        b_full = np.concatenate([b_full, b_sb_g])

    s2_global = None
    if has_stage2:
        if s2_takes_state:
            s2_global = mod.fit_stage2(state_global, s1_oof, seq_tr, rc_tr, bit_tr, rcbit_tr, y_tr)
        else:
            s2_global = mod.fit_stage2(s1_oof, seq_tr, rc_tr, bit_tr, rcbit_tr, y_tr)
    fit_sec = time.time() - t_fit0

    # 3. Scalar-Only Validation Evaluation (ZERO Val sequence inspection!)
    t_inf0 = time.time()
    val_lin_dict = predict_linear_stream(
        mod, state_global, seq_va, rc_va, bit_va, rcbit_va, {0: (W_full, b_full)}
    )
    s1_val_pred = val_lin_dict[0]
    y_val_pred = s1_val_pred[:, :2]
    if has_stage2:
        if s2_takes_state:
            y_val_pred = mod.predict_stage2(s2_global, state_global, s1_val_pred, seq_va, rc_va, bit_va, rcbit_va)
        else:
            y_val_pred = mod.predict_stage2(s2_global, s1_val_pred, seq_va, rc_va, bit_va, rcbit_va)
    val_infer_sec = time.time() - t_inf0

    val_dev_r = float(pearsonr(y_val_pred[:, 0], y_va[:, 0])[0])
    val_hk_r = float(pearsonr(y_val_pred[:, 1], y_va[:, 1])[0])
    val_mean_r = 0.5 * (val_dev_r + val_hk_r)

    oof_dev_r = float(pearsonr(y_oof_final[:, 0], y_tr[:, 0])[0])
    oof_hk_r = float(pearsonr(y_oof_final[:, 1], y_tr[:, 1])[0])
    oof_mean_r = 0.5 * (oof_dev_r + oof_hk_r)

    print(f"\n>>> [SUMMARY] D={D} features | Fit={fit_sec:.2f}s | ValInfer={val_infer_sec:.3f}s ({len(seq_va)/max(val_infer_sec,1e-6):.0f} seq/s)")
    print(f">>> [TRAIN 4-FOLD CHR-OOF] Dev_PCC={oof_dev_r:.5f} | Hk_PCC={oof_hk_r:.5f} | Mean_PCC={oof_mean_r:.5f}")
    print(f">>> [VAL SCALAR ONLY]      Dev_PCC={val_dev_r:.5f} | Hk_PCC={val_hk_r:.5f} | Mean_PCC={val_mean_r:.5f}")

    # Optional OMP Sparsity Ladder (resolving Landmine 2: 10 -> 400 explicit named rules!)
    omp_results = {}
    if args.run_omp:
        print("\n--- Closed-Form OMP Sparse Biophysical Rule Ladder (Val Scalar PCC) ---")
        feat_names = mod.get_feature_names(state_global) if hasattr(mod, "get_feature_names") else [f"feat_{i}" for i in range(D)]
        k_steps = [10, 25, 50, 100, 200, 400]
        k_steps = [k for k in k_steps if k <= D]
        inv_sd = 1.0 / sd_all
        ladders = [
            run_omp_gram(Gn_all, Hn_all[:, c], 0.0, N_all, k_steps=k_steps)
            for c in range(2)
        ]
        omp_models = {}
        for k in k_steps:
            Wk = np.zeros((D, 2), dtype=np.float32)
            for c in range(2):
                if k in ladders[c]:
                    Wk[:, c] = (ladders[c][k][1] * inv_sd).astype(np.float32)
            bk = (mean_y_all[:2] - mu_all @ Wk).astype(np.float32)
            omp_models[k] = (Wk, bk)
        omp_val_preds = predict_linear_stream(mod, state_global, seq_va, rc_va, bit_va, rcbit_va, omp_models)
        for k in k_steps:
            pk_lin = omp_val_preds[k]
            rd_lin = float(pearsonr(pk_lin[:, 0], y_va[:, 0])[0])
            rh_lin = float(pearsonr(pk_lin[:, 1], y_va[:, 1])[0])
            pk = pk_lin
            if has_stage2:
                if s2_takes_state:
                    pk = mod.predict_stage2(s2_global, state_global, pk_lin, seq_va, rc_va, bit_va, rcbit_va)
                else:
                    pk = mod.predict_stage2(s2_global, pk_lin, seq_va, rc_va, bit_va, rcbit_va)
            rd = float(pearsonr(pk[:, 0], y_va[:, 0])[0])
            rh = float(pearsonr(pk[:, 1], y_va[:, 1])[0])
            omp_results[k] = {
                "Linear_Dev_PCC": rd_lin,
                "Linear_Hk_PCC": rh_lin,
                "Linear_Mean_PCC": 0.5 * (rd_lin + rh_lin),
                "Calib_Dev_PCC": rd,
                "Calib_Hk_PCC": rh,
                "Calib_Mean_PCC": 0.5 * (rd + rh),
            }
            print(
                f"  OMP Top-{k:3d} Rules -> PureLinear: Dev={rd_lin:.5f}, Hk={rh_lin:.5f} (Mean={0.5*(rd_lin+rh_lin):.5f})"
                f" | +Stage2: Dev={rd:.5f}, Hk={rh:.5f} (Mean={0.5*(rd+rh):.5f})"
            )

        # Print Top-15 Named Biophysical Rules for Dev and Hk!
        for c, cname in enumerate(["Dev", "Hk"]):
            sel_ids, w_std = ladders[c][max(k_steps)]
            print(f"\n  Top-15 Discovered Biophysical Rules [{cname}] (Standardized Effect Size):")
            for rank, fid in enumerate(sel_ids[:15], 1):
                print(f"    {rank:2d}. {feat_names[fid]:46s}  beta_std = {w_std[fid]:+.4f}")

    if not args.no_diag:
        print_oof_diagnostics(seq_tr, chrs, folds, y_tr, y_oof_final)

    record = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "policy": os.path.basename(args.policy),
        "code_bytes": code_bytes,
        "code_loc": code_lines,
        "D": int(D),
        "best_lambda": best_lam,
        "fit_sec": round(fit_sec, 3),
        "val_infer_sec": round(val_infer_sec, 4),
        "oof_sec": round(oof_sec, 3),
        "OOF_Dev_PCC": round(oof_dev_r, 5),
        "OOF_Hk_PCC": round(oof_hk_r, 5),
        "OOF_Mean_PCC": round(oof_mean_r, 5),
        "Val_Dev_PCC": round(val_dev_r, 5),
        "Val_Hk_PCC": round(val_hk_r, 5),
        "Val_Mean_PCC": round(val_mean_r, 5),
        "omp_ladder": omp_results,
    }

    if args.unlock_final_test:
        print("\n*** UNLOCKING HELD-OUT TEST SET (ONE-TIME FINAL EVALUATION) ***")
        te = np.load(os.path.join(DATA_DIR, "test_vault_DO_NOT_TOUCH.npz"))
        t_te0 = time.time()
        te_lin = predict_linear_stream(
            mod, state_global, te["seq_u8"], te["rc_u8"], te["bit4"], te["rc_bit4"], {0: (W_full, b_full)}
        )[0]
        if has_stage2:
            if s2_takes_state:
                te_lin = mod.predict_stage2(
                    s2_global, state_global, te_lin, te["seq_u8"], te["rc_u8"], te["bit4"], te["rc_bit4"]
                )
            else:
                te_lin = mod.predict_stage2(
                    s2_global, te_lin, te["seq_u8"], te["rc_u8"], te["bit4"], te["rc_bit4"]
                )
        te_sec = time.time() - t_te0
        y_te = te["y"]
        te_dev_r = float(pearsonr(te_lin[:, 0], y_te[:, 0])[0])
        te_hk_r = float(pearsonr(te_lin[:, 1], y_te[:, 1])[0])
        te_dev_rho = float(spearmanr(te_lin[:, 0], y_te[:, 0]).statistic)
        te_hk_rho = float(spearmanr(te_lin[:, 1], y_te[:, 1]).statistic)
        te_dev_mse = float(np.mean((te_lin[:, 0] - y_te[:, 0]) ** 2))
        te_hk_mse = float(np.mean((te_lin[:, 1] - y_te[:, 1]) ** 2))
        print(f">>> [FINAL HELD-OUT TEST] Dev_PCC={te_dev_r:.5f} (SCC={te_dev_rho:.5f}, MSE={te_dev_mse:.5f})")
        print(f">>> [FINAL HELD-OUT TEST] Hk_PCC ={te_hk_r:.5f} (SCC={te_hk_rho:.5f}, MSE={te_hk_mse:.5f})")
        print(f">>> [FINAL HELD-OUT TEST] Mean_PCC={0.5*(te_dev_r+te_hk_r):.5f} | TestInfer={te_sec:.3f}s")
        record["Test"] = {
            "Dev_PCC": round(te_dev_r, 5),
            "Hk_PCC": round(te_hk_r, 5),
            "Mean_PCC": round(0.5 * (te_dev_r + te_hk_r), 5),
            "Dev_SCC": round(te_dev_rho, 5),
            "Hk_SCC": round(te_hk_rho, 5),
            "Dev_MSE": round(te_dev_mse, 5),
            "Hk_MSE": round(te_hk_mse, 5),
            "infer_sec": round(te_sec, 4),
        }
        if args.run_omp:
            print("\n--- Held-Out Test OMP Sparse Biophysical Rule Ladder ---")
            omp_te_preds = predict_linear_stream(
                mod, state_global, te["seq_u8"], te["rc_u8"], te["bit4"], te["rc_bit4"], omp_models
            )
            te_omp_res = {}
            for k in k_steps:
                pk_lin = omp_te_preds[k]
                rd_l = float(pearsonr(pk_lin[:, 0], y_te[:, 0])[0])
                rh_l = float(pearsonr(pk_lin[:, 1], y_te[:, 1])[0])
                pk = pk_lin
                if has_stage2:
                    if s2_takes_state:
                        pk = mod.predict_stage2(
                            s2_global, state_global, pk_lin, te["seq_u8"], te["rc_u8"], te["bit4"], te["rc_bit4"]
                        )
                    else:
                        pk = mod.predict_stage2(
                            s2_global, pk_lin, te["seq_u8"], te["rc_u8"], te["bit4"], te["rc_bit4"]
                        )
                rd_c = float(pearsonr(pk[:, 0], y_te[:, 0])[0])
                rh_c = float(pearsonr(pk[:, 1], y_te[:, 1])[0])
                te_omp_res[k] = {
                    "Linear_Dev_PCC": round(rd_l, 5), "Linear_Hk_PCC": round(rh_l, 5), "Linear_Mean_PCC": round(0.5*(rd_l+rh_l), 5),
                    "Calib_Dev_PCC": round(rd_c, 5), "Calib_Hk_PCC": round(rh_c, 5), "Calib_Mean_PCC": round(0.5*(rd_c+rh_c), 5),
                }
                print(
                    f"  [TEST] OMP Top-{k:3d} Rules -> PureLinear: Dev={rd_l:.5f}, Hk={rh_l:.5f} (Mean={0.5*(rd_l+rh_l):.5f})"
                    f" | +Stage2: Dev={rd_c:.5f}, Hk={rh_c:.5f} (Mean={0.5*(rd_c+rh_c):.5f})"
                )
            record["Test_OMP"] = te_omp_res

    with open(os.path.join(RUNS_DIR, "trials.jsonl"), "a") as lf:
        lf.write(json.dumps(record) + "\n")
    print(f"Total trial wall-time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
