# Independent Technical Audit of HL-DeepSTARR (v1 / Blog Release)

This directory contains self-contained, reproducible verification scripts auditing the claims in the December 30, 2026 blog post (*"Beating Genomic Neural Nets with Code"*) and the corresponding `HL v1` repository release (commit `a704f73`).

Every script uses only relative repository paths, the released `artifacts_hl/` checkpoints, and the official DeepSTARR Zenodo 5502060 data (`data/`).

Reviewed and written with Gemini Neon.

---

## Setup & Reproduction

```bash
# 1. Install dependencies (Python 3.10+, gcc/g++ with OpenMP & BMI2 support)
pip install numpy scipy h5py torch pytest

# 2. Download official DeepSTARR Val/Test FASTA, activity files, and model weights
python3 prepare_data.py

# 3. Run all five audit tests (matched 4 CPU threads)
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 review/run_all.py

# Or run any individual test standalone (or via pytest):
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 review/test_1_two_strand_performance.py
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 review/test_2_cpu_runtime.py
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 review/test_3_architecture_and_params.py
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 review/test_4_leakage_audit.py
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 review/test_5_snail_vignette.py
```

---

## Summary of Tests and Verified Results

### Test 1 — Two-Strand Performance Comparison (`test_1_two_strand_performance.py`)
**Finding:** Official DeepSTARR `Val` (`N = 40,570`) and `Test` (`N = 41,186`) are exact reverse-complement paired datasets (`rc(seq[:N/2]) == seq[N/2:]`, identical labels). HL evaluates both strands (`seq + rc`) by construction, whereas the baseline DeepSTARR CNN was evaluated on 1 strand at a time. Simply averaging the exact same released 624,738-parameter DeepSTARR CNN over both strands (`0.5 * (f(s) + f(rc(s)))`, zero retraining, exact `0.0` strand discrepancy) **beats both Pure Parametric HL and Full HL on Val and Test**.

| Split | Method | Dev *r* ↑ | Hk *r* ↑ | Mean *r* ↑ | Mean MSE ↓ |
|---|---|---:|---:|---:|---:|
| **Val** (`N = 40,570`) | DeepSTARR CNN (1-strand) | `0.66988` | `0.73989` | `0.70488` | `1.2861` |
| **Val** (`N = 40,570`) | Pure Parametric HL (2-strand) | `0.67009` | `0.74738` | `0.70874` | `1.2702` |
| **Val** (`N = 40,570`) | Full HL (+Homology, 2-strand) | `0.67229` | `0.74921` | `0.71075` | `1.2629` |
| **Val** (`N = 40,570`) | **DeepSTARR CNN (2-strand avg)** | **`0.68947`** | **`0.75547`** | **`0.72247`** | **`1.2242`** |
| **Test** (`N = 41,186`) | DeepSTARR CNN (1-strand) | `0.67700` | `0.74464` | `0.71082` | `1.2823` |
| **Test** (`N = 41,186`) | Pure Parametric HL (2-strand) | `0.67335` | `0.76172` | `0.71753` | `1.2532` |
| **Test** (`N = 41,186`) | Full HL (+Homology, 2-strand) | `0.67354` | **`0.76223`** | `0.71789` | `1.2519` |
| **Test** (`N = 41,186`) | **DeepSTARR CNN (2-strand avg)** | **`0.69629`** | `0.75894` | **`0.72762`** | **`1.2220`** |

- **Val Δ (2-strand CNN − Full HL):** Mean *r* **`+0.01172`** (`Dev +0.01718`, `Hk +0.00625`), Mean MSE **`-0.0387`**.
- **Test Δ (2-strand CNN − Full HL):** Mean *r* **`+0.00973`** (`Dev +0.02275`, `Hk -0.00329`), Mean MSE **`-0.0299`**.

---

### Test 2 — Matched 4-Core CPU Runtime Benchmark (`test_2_cpu_runtime.py`)
**Finding:** The blog's `1.11×–1.29×` CPU speedup claim came from timing compiled OpenMP/AVX2/BMI2 C++ for HL against a hand-rolled NumPy `as_strided` + `np.tensordot` loop for DeepSTARR (`prepare_data.py`). Evaluated in PyTorch on the **same 4 CPU threads** (`OMP_NUM_THREADS=4`, `torch.set_num_threads(4)`) on Held-Out Test (`N = 41,186`), DeepSTARR CNN is substantially faster than HL—even in 2-strand RC-averaged mode.

| Model (4 CPU threads, Held-Out Test `N = 41,186`) | Wall Time | Speedup vs. Pure Param HL | Speedup vs. Full HL |
|---|---:|---:|---:|
| **PyTorch DeepSTARR CNN (1-strand)** | **`23.42 s`** | **`3.51×` faster** | **`3.87×` faster** |
| **PyTorch DeepSTARR CNN (2-strand RC-avg)** | **`49.19 s`** | **`1.67×` faster** | **`1.84×` faster** |
| Pure Parametric HL (OpenMP/BMI2 C++) | `82.25 s` | `1.00×` | `1.10×` |
| Full HL (+5-seed Homology) | `90.61 s` | `0.91×` | `1.00×` |

*(Exact wall times scale with host CPU microarchitecture; relative speedup consistently favors PyTorch CNN on matched threads.)*

---

### Test 3 — Parameter Count, Architecture, Blend Weights & Helical Ablation (`test_3_architecture_and_params.py`)
**Finding:** While the blog highlights ~3 biophysics-inspired steps inside Engine 1v2, `hl_deepstarr.py` is a **15-component, 3-stage stacked ensemble** dominated by unmentioned k-mer, convolutional, MLP, and K-means kernel neural networks:

| Model / Component | Parameters / Stored Data | Disk Size | Ratio vs. DeepSTARR |
|---|---:|---:|---:|
| **DeepSTARR CNN** (`DeepSTARR.model.h5`) | `624,738` (`622,722` trainable + `2,016` BN) | `2.56 MB` | `1.0×` |
| **Pure Parametric HL** (`hl_parametric.npz`) | `8,210,691` stored (`6,696,076` active non-LUT floats) | `28.64 MB` | **`13.1×` params (`10.7×` active), `11.2×` disk** |
| **Full HL** (`+ hl_homology.npz`) | `+ 201,148` memorized train sequences (`25.14M` nibble bytes + `804,592` float16 targets/residuals) | `40.65 MB` | **`15.9×` disk** |
| └ *4 Stage-2 K-means Kernel Nets (`M4a-2/4/5/7`)* | `5,245,606` floats (`30,088` K-means centroids) | — | **`8.4×` DeepSTARR alone** |

- **Hidden neural networks carry 100% of the final Stage-3 linear blend (`s4_W_blend`):**
  - `M4a-2/4/5/7` (4 K-means RBF/Laplace/Cauchy/Poly kernel neural networks): **`80.4%` Dev / `83.6%` Hk** of blend weight.
  - `M4a-1` (ReLU spline + sigmoid-GLU + quadratic MLP with a **`12,943`-unit hidden layer**, `50.6×` DeepSTARR's `256`-unit Dense layer): **`19.6%` Dev / `16.4%` Hk** of blend weight.
  - `P_anch` (linear Ridge anchor on Stage-1 heads): **`0.0000`** direct blend weight.
  - Stage-3 microsatellite veto (`s4_W_veto`): **`0.0`** identically (`max|w| = 0.0`).
  - Stage-1 `E3` is a 1-layer 1D Conv RBF/cubic prototype net (`576` K-means prototypes, `1,062` channels/window).
- **10.5-bp helical phase ablation (Engine 1v2, Held-Out Test):** Zeroing all `600` helical `cos`/`sin` Fourier features in `E1v2` changes Test Mean *r* from `0.65368` to **`0.65449` (`+0.00082`)**—slightly *improving* Test correlation.

---

### Test 4 — Cross-Fold CV Leakage, Live Counterfactual & Multi-Run Test Audit (`test_4_leakage_audit.py`)
**Finding:**
1. **12 global pre-split fitting steps in `hl_deepstarr.py`:** All 192 PWMs (`L3060`), all k-mer screens (`E2` `L3353`, `E6` `L3593`, `E9A` `L3681`), `E3`'s supervised `P_win` + 576 K-means centroids (`L3452`), `E6`'s 64 archetype K-means centroids (`L3619`), Stage-4 `cb` standardization (`L3769`), `M4a-1` `corr_d`/`corr_h` + `ep_idx`/`gate_idx` (`L3894`), unsupervised/correlation-weighted Stage-4 PCAs, and **all `30,088` Stage-4 K-means centroids** (`L3955`, `L4062`, `L4140`, `L4224`) are fit on all 4 training folds **before** cross-validation splits. *(Only a small slice of Stage-4's supervised subspace projections uses `_oof_sup_subspace` Procrustes OOF.)*
2. **Engine 6 10-mer screening counterfactual (`201,148` unique training loci, 4 contiguous folds):** Running `hl_deepstarr.py`'s exact `screen_10mers` + Ridge pipeline with leaky 4-fold screening vs. strict 3-fold screening:

| Protocol | Fold-0 "OOF" Dev *r* | Fold-0 "OOF" Mean *r* | Held-Out Test Dev *r* | Held-Out Test Mean *r* |
|---|---:|---:|---:|---:|
| **Leaky** (screen all 4 folds, as coded) | `0.37855` | `0.51797` | `0.35360` | `0.47223` |
| **Strict** (screen 3 train folds only) | `0.36427` | `0.50848` | `0.35305` | `0.47239` |
| **Δ (Leaky − Strict)** | **`+0.01428`** *(fake OOF gain)* | **`+0.00949`** | `+0.00055` | `-0.00016` |

   - `96%` of the apparent Fold-0 OOF Dev gain (`+0.01373` pure leakage mirage) disappears on Held-Out Test.
3. **Multiple documented Held-Out Test unlocks:** Contradicting the blog's claim of only touching Test once after freezing, `runs/trials.jsonl` and `artifacts_hl/verify_test.json` record **3 Test evaluations** across model generations:
   - `2026-12-30 00:50:48` — `v0_kmer_motif_baseline.py`: Test Mean *r* = `0.53225`
   - `2026-12-30 01:04:12` — `v5_decomposed_epistasis_veto.py`: Test Mean *r* = `0.68704`
   - Final `hl_deepstarr.py` (Full HL): Test Mean *r* = `0.71789`

---

### Test 5 — Flagship "Persian Cat" / Snail-vs-AP-1 Vignette Audit (`test_5_snail_vignette.py`)
**Finding:** Figure 2 presents training locus `#65638` (`bp 49–59 = CAGGTGACTCA`, true Dev `-1.0557`, blog reports in-sample `-0.71` vs. OOF `-0.8094`) as proof that explicit biophysical formulas (`1 + z_AP1 + g_2 · z_Snail` steric competition and `25-bp Quench`) silence an AP-1 activator via an overlapping Snail repressor. Both code inspection and causal mutagenesis contradict this narrative:

1. **Cross-motif steric denominator does not exist in code:** Both occurrences of `za[p] / (1.f + wz)` (`hl_deepstarr.py` `L436`, `L1186`) sum `za[p±3]` strictly inside a **single-motif** loop—AP-1 and Snail never enter each other's denominator.
2. **Causal mutagenesis on `#65638` (4 neutral Snail deletions keeping AP-1 intact + 1 AP-1 deletion keeping Snail intact):**

| Variant of `#65638` | `bp 49–59` | `Quench25bp` | Engine 1v2 Dev (Δ) | Pure Param HL Dev (Δ) | 2-Strand CNN Dev (Δ) |
|---|---|---:|---:|---:|---:|
| **WT** (Snail + AP-1) | `CAGGTGACTCA` | `12.798` | `-0.9719` (`+0.000`) | `-0.7143` (`+0.000`) | `-0.5742` (`+0.000`) |
| **Mut1** (no Snail) | `AAAGTGACTCA` | `12.822` | `-0.9073` (`+0.065`) | `-0.6453` (`+0.069`) | `-0.4237` (`+0.150`) |
| **Mut2** (no Snail) | `TCAATGACTCA` | `12.837` | `-0.6856` (`+0.286`) | `-0.4317` (`+0.283`) | `-0.3450` (`+0.229`) |
| **Mut3** (no Snail) | `CTTTTGACTCA` | `12.813` | `-1.2881` (`-0.316`) | `-0.9178` (`-0.204`) | `-0.7511` (`-0.177`) |
| **Mut4** (no Snail) | `ACGATGACTCA` | `12.813` | `-0.7495` (`+0.222`) | `-0.4718` (`+0.242`) | `-0.2148` (`+0.359`) |
| **Mut_AP1** (no AP-1) | `CAGGTGAAAAA` | `12.823` | **`-1.7503` (`-0.778`)** | **`-1.0747` (`-0.360`)** | `-0.8857` (`-0.312`) |

- `Quench25bp_DevAct_x_DevRep` **does not decrease** under any Snail deletion (`12.798 → 12.813–12.837`).
- Pure Parametric HL stays strongly silenced (`-0.43` to `-0.92`, nowhere near `+1.85`) with weak average Snail-ablation response (`+0.0976`, smaller than 2-strand CNN's `+0.1405`).
- Deleting AP-1 drops Engine 1v2 by **`-0.778`** and Pure Parametric HL by **`-0.360`**, proving HL scores AP-1 as actively bound rather than sterically vetoed by Snail.
