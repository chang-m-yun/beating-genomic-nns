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

# 3. From the repo root, run all five tests and write review/results.json
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python3 review/run_all.py

# Optional. Regenerate the per-edit table with Test 5 alone
python3 review/test_5_snail_vignette.py --tsv review/snail_scan.tsv
```

These tests target the [original v1 release](https://github.com/wenkaihan-n/beating-genomic-nns/tree/a704f736cb176794d780295587abc6c3939dac08). The later upstream v2 checkpoint and its different validation example are outside this comparison. Small differences in the last digits can occur across CPUs and numerical libraries.

---

## Summary of Tests and Verified Results

### Test 1 — Two-Strand Performance Comparison (`test_1_two_strand_performance.py`)

Both orientations of each locus occur in the official Val and Test FASTAs with identical labels. The baseline scored each row separately. HL combines strands internally. Averaging the released CNN predictions over each reverse-complement (RC) pair gives `0.5 * (f(s) + f(rc(s)))` without retraining or any extra forward passes on these paired datasets. **The averaged CNN beats both HL v1 models on mean Pearson correlation and mean MSE on Val and Test.** Full HL retains the higher Hk point estimate on Test.

| Split | Method | Dev *r* ↑ | Hk *r* ↑ | Mean *r* ↑ | Mean MSE ↓ |
|---|---|---:|---:|---:|---:|
| **Val** (`N = 40,570`) | DeepSTARR CNN (1-strand) | `0.66988` | `0.73989` | `0.70488` | `1.2861` |
| **Val** (`N = 40,570`) | Pure Parametric HL (2-strand) | `0.67009` | `0.74738` | `0.70874` | `1.2702` |
| **Val** (`N = 40,570`) | Full HL (+Homology, 2-strand) | `0.67229` | `0.74921` | `0.71075` | `1.2629` |
| **Val** (`N = 40,570`) | **DeepSTARR CNN (2-strand avg)** | **`0.68947`** | **`0.75547`** | **`0.72247`** | **`1.2242`** |
| **Test** (`N = 41,186`) | DeepSTARR CNN (1-strand) | `0.67700` | `0.74464` | `0.71082` | `1.2823` |
| **Test** (`N = 41,186`) | Pure Parametric HL (2-strand) | `0.67335` | `0.76172` | `0.71753` | `1.2532` |
| **Test** (`N = 41,186`) | Full HL (+Homology, 2-strand) | `0.67354` | **`0.76223`** | `0.71789` | `1.2519` |
| **Test** (`N = 41,186`) | **DeepSTARR CNN (2-strand avg)** | **`0.69629`** | `0.75895` | **`0.72762`** | **`1.2220`** |

- **Val Δ (2-strand CNN − Full HL):** Mean *r* **`+0.01172`** (`Dev +0.01718`, `Hk +0.00625`), Mean MSE **`-0.0387`**.
- **Test Δ (2-strand CNN − Full HL):** Mean *r* **`+0.00973`** (`Dev +0.02275`, `Hk -0.00329`), Mean MSE **`-0.0299`**.

**Uncertainty in the difference.** We resampled nonempty 100 kb blocks of chr2R by FASTA start position, keeping both orientations, tasks and predictors together. Each of 10,000 draws recomputes the pooled correlations and their mean. These paired 95% percentile intervals describe variation across genomic blocks conditional on the released checkpoints. They exclude retraining variability.

| CNN RC average minus Full HL | Loci | Blocks | Dev Δ*r* interval | Hk Δ*r* interval | Mean Δ*r* interval |
|---|---:|---:|---:|---:|---:|
| Val | 20,285 | 106 | +0.01085 to +0.02325 | +0.00062 to +0.01198 | +0.00703 to +0.01632 |
| Test | 20,593 | 107 | +0.01657 to +0.02886 | −0.00825 to +0.00180 | **+0.00558 to +0.01390** |

---

### Test 2 — Matched 4-Thread CPU Runtime Benchmark (`test_2_cpu_runtime.py`)

The blog's 1.11×–1.29× speedup used a saved CNN timing from `prepare_data.py`, which applies NumPy `as_strided` and `tensordot` in batches. HL uses compiled OpenMP C++ kernels and NumPy. With both models preloaded and four CPU threads each, **PyTorch DeepSTARR ran faster in the original review benchmark**. The RC benchmark explicitly scores both orientations of every row to measure the cost for arbitrary inputs.

| Model (4 CPU threads, Held-Out Test `N = 41,186`) | Wall Time | Speedup vs. Pure Param HL | Speedup vs. Full HL |
|---|---:|---:|---:|
| **PyTorch DeepSTARR CNN (1-strand)** | **`23.42 s`** | **`3.51×` faster** | **`3.87×` faster** |
| **PyTorch DeepSTARR CNN (2-strand RC-avg)** | **`49.19 s`** | **`1.67×` faster** | **`1.84×` faster** |
| Pure Parametric HL (OpenMP/BMI2 C++) | `82.25 s` | `1.00×` | `1.10×` |
| Full HL (+5-seed Homology) | `90.61 s` | `0.91×` | `1.00×` |

A repeat on a shared Xeon Gold 5117 took 53.11 s for the two-pass CNN, 87.63 s for parametric HL and 95.84 s for full HL (1.65× and 1.80×). The script checks agreement between explicit RC averaging and Test 1's paired calculation. It reports timing ratios without requiring a particular winner, since the host, load and numerical libraries affect them.

---

### Test 3 — Checkpoint Size, Blend Weights & Helical Ablation (`test_3_architecture_and_params.py`)

The highlighted biophysical features belong to Engine 1v2. The larger stack also uses k-mer screens, windowed prototype features, kernel heads and nonlinear feature expansions. Counting seven base views, the anchor, five other heads, the blend and an inactive veto gives 15 components.

| Model / component | Stored values | File size | Disk ratio vs. CNN |
|---|---|---:|---:|
| DeepSTARR CNN (`DeepSTARR.model.h5`) | 624,738 (622,722 trainable + 2,016 BN statistics) | 2.56 MB | 1.0× |
| Parametric HL (`hl_parametric.npz`) | 8,210,691 (8,155,302 floats + 55,389 integers) | 28.64 MB | 11.2× |
| Full HL (adds `hl_homology.npz`) | Adds 201,148 training rows plus targets and residuals | 40.65 MB | **15.9×** |

The NPZ stores lookup tables, indices, scaling constants, prototypes and weights. The script's estimate of 6,696,076 values substitutes the underlying mono/di/trinucleotide counts for the expanded PWM tables and excludes the veto. Neither count establishes the number of independently learned parameters. File formats and compression also differ.

- Four K-means kernel heads (`M4a-2/4/5/7`) store 5,245,606 values including 30,088 prototypes and receive 80.4% of the normalized non-intercept blend weights for Dev and 83.6% for Hk.
- `M4a-1` uses 12,943 linear, spline, gated and pairwise features and receives the remaining 19.6% and 16.4%. The direct anchor weight is zero, but the anchor still feeds the gates and splines. Blend weights alone cannot assign shares of predictive performance.
- `s4_W_veto` is identically zero. Engine 3 applies a shared window transform using 576 K-means prototypes.

**Sensitivity to the 10.5 bp pair terms.** We zeroed the weights for all 600 sine/cosine pair columns in E1 and propagated the change through the frozen stack. For the two stack comparisons, we used one row per verified RC pair in both conditions.

| Test mean *r* | Original | Masked | Change |
|---|---:|---:|---:|
| Engine 1v2 alone | 0.65368 | 0.65449 | +0.00082 |
| Parametric HL | 0.7175341 | 0.7175589 | +0.0000249 |
| Full HL | 0.7178869 | 0.7179270 | +0.0000402 |

The positive and negative cosine summaries (`o_g + 2` and `o_g + 3`) and other engines remain available. This measures sensitivity in the released model. Evaluating the value of helical features during training would require refitting.

---

### Test 4 — Cross-Fold Leakage & Prior Test Evaluations (`test_4_leakage_audit.py`)

**Which fits use information across training folds?** The chromosome folds already exist when fitting starts. The script locates 12 operations in `hl_deepstarr.py` that share fitted inputs across folds. Supervised examples include PWM discovery (L3060), k-mer screens (L3353, L3593, L3681), the Engine 3 window projection (L3452), archetype construction (L3619) and Stage 4 feature selection (L3894). Reusing features selected with held-out labels compromises the independence of the downstream out-of-fold (OOF) predictions. Global standardization, PCA and prototype construction can also share information about inputs. Purely unsupervised fits have a different risk from label-dependent selection.

**What does changing the screen do?** We held out the first 50,287 of 201,148 training rows by index and fit ridge regression on the remaining rows in both conditions. Only the 10-mer screen changed.

| Screening rows | Internal Dev *r* | Internal mean *r* | Official Test Dev *r* | Official Test mean *r* |
|---|---:|---:|---:|---:|
| All training rows | 0.37855 | 0.51797 | 0.35360 | 0.47223 |
| Ridge fit rows only | 0.36427 | 0.50848 | 0.35305 | 0.47239 |
| Global minus restricted | **+0.01428** | **+0.00949** | +0.00055 | −0.00016 |

**Same-size control.** We included all rows in the screen and shuffled the six screening targets together among held-out rows only. Training and evaluation labels stayed fixed. Across five seeds (0–4), internal mean *r* averaged 0.51113 (0.50627–0.51498), below the unshuffled 0.51797 in every run. Official Test mean *r* averaged 0.47398 (0.46971–0.47723). The ranges describe these five permutations.

The demo uses the C++ 10-mer routines, 2,800 features, two regression targets and rounded residuals from the final stack. Production Engine 6 uses chromosome folds, 10,000 features, 78 targets and earlier E1/E2 predictions. The restricted screen still uses inherited residuals. This demo shows sensitivity to screening the held-out rows and cannot estimate a leakage percentage for the full model.

**Prior Test access.** [Trial records](../runs/trials.jsonl) and [final verification](../artifacts_hl/verify_test.json) document Test results for v0 (0.53225), v5 (0.68704) and full v1 (0.71789). Test was consulted before the final model. The [blog explicitly acknowledges the earlier result](https://github.com/wenkaihann/wenkaihann.github.io/blob/58d11cfb5a311b0ada60451702204e73ae10a8d3/_posts/2026-12-30-beating-genomic-neural-nets-with-code.md#L291). The records cannot establish how often the frozen checkpoint ran or whether official Test labels affected fitting.

---

### Test 5 — "Persian Cat" Snail/AP-1 vignette (`test_5_snail_vignette.py`)

**What the code computes.** Figure 2 depicts `1 + z_AP1 + g_2 · z_Snail`. Both v1 implementations ([E1](../hl_deepstarr.py#L380-L436) and [E2](../hl_deepstarr.py#L1165-L1186)) fill `za` for one motif at a time. The denominator uses that motif's activity at the central position and neighboring positions within ±3 bp. It lacks the figure's cross-motif term. Other parts of HL can still combine different motifs.

**Original examples.** The blog's −0.71 matches parametric HL's in-sample prediction for training row #65638. The stored Dev measurement is approximately −1.0557 and the OOF prediction reconstructed from the stored residual is −0.8094. Coordinates below are zero-based. Δ is the prediction for an edit minus the same model's wild-type (WT) prediction.

| Variant of `#65638` | `bp 49–59` | `Quench25bp` | Engine 1v2 Dev (Δ) | Pure Param HL Dev (Δ) | 2-Strand CNN Dev (Δ) |
|---|---|---:|---:|---:|---:|
| **WT** (Snail + AP-1) | `CAGGTGACTCA` | `12.798` | `-0.9720` (`+0.000`) | `-0.7143` (`+0.000`) | `-0.5742` (`+0.000`) |
| **Mut1** | `AAAGTGACTCA` | `12.822` | `-0.9073` (`+0.065`) | `-0.6453` (`+0.069`) | `-0.4237` (`+0.150`) |
| **Mut2** | `TCAATGACTCA` | `12.837` | `-0.6857` (`+0.286`) | `-0.4317` (`+0.283`) | `-0.3450` (`+0.229`) |
| **Mut3** | `CTTTTGACTCA` | `12.813` | `-1.2881` (`-0.316`) | `-0.9178` (`-0.204`) | `-0.7511` (`-0.177`) |
| **Mut4** | `ACGATGACTCA` | `12.813` | `-0.7495` (`+0.222`) | `-0.4718` (`+0.242`) | `-0.2148` (`+0.359`) |
| **Mut_AP1** | `CAGGTGAAAAA` | `12.823` | **`-1.7503` (`-0.778`)** | **`-1.0747` (`-0.360`)** | `-0.8857` (`-0.312`) |

**All AP-1-preserving replacements.** The Snail and AP-1 sequences share `TG`. We replaced `CAGG` at positions 49–52 with all 255 other four-base strings, holding `TGACTCA` and the flanks fixed. The 12 single-base changes are a subset. Some edits can retain motif affinity or change other sequence features. We have no binding measurements for the edits.

| Predictor | Mean Δ, original four | Mean Δ, 12 singles | Singles increasing | Mean Δ, all 255 | All increasing | Range of Δ, all 255 |
|---|---:|---:|---:|---:|---:|---:|
| Engine 1v2 | +0.0643 | +0.0753 | 9/12 | +0.0348 | 164/255 | -0.3609 to +0.4045 |
| Parametric HL | +0.0976 | +0.0500 | 10/12 | +0.0344 | 152/255 | -0.2212 to +0.3175 |
| Full HL | +0.0808 | +0.0494 | 11/12 | +0.0506 | 190/255 | -0.1201 to +0.2050 |
| Two-strand CNN | +0.1405 | +0.0592 | 9/12 | +0.0488 | 151/255 | -0.1769 to +0.5109 |

The four original edits give a larger mean shift than the full scan. Parametric HL increases on 10 of 12 singles, yet its prediction stays below zero for **all 255 replacements**. The CNN predictions also stay below zero throughout. Full HL has access to this training row through its homology bank.

The pooled `Quench25bp` feature rises for the four original edits, but **falls for 76 of 255 replacements, including 7 of 12 singles**. Its mean change over the 255 is +0.00940. With an E1 Dev coefficient of −0.2970, the average direct contribution to E1 changes by −0.00279. This feature pools activator and repressor activity across 25 bp windows. It cannot identify a specific Snail/AP-1 pair.

**Does the response depend on the AP-1 sequence?** We crossed the 12 prefix singles with the 15 possible single-base changes in `ACTCA` at positions 55–59, keeping the shared `TG` fixed. For each pair we calculated `I = f(both) − f(prefix edit) − f(tail edit) + f(WT)`. A negative value means the prefix edit has a smaller signed effect after the tail edit.

| Predictor | Mean *I* | Median *I* | Range | Negative *I* |
|---|---:|---:|---:|---:|
| Engine 1v2 | +0.0101 | +0.0025 | -0.1437 to +0.2825 | 85/180 |
| Parametric HL | -0.0104 | -0.0120 | -0.1177 to +0.1673 | 127/180 |
| Full HL | +0.0030 | -0.0022 | -0.0914 to +0.1440 | 100/180 |
| Two-strand CNN | -0.0284 | -0.0243 | -0.1709 to +0.1587 | 117/180 |

There is nonadditivity of both signs at this locus. The 180 contrasts share single edits and one genetic background. They cannot establish physical competition or quantify general recognition of Snail.

[All 452 predictions](snail_scan.tsv) include WT, 255 prefix replacements, the original `AAAAA` tail control, 15 tail singles and 180 double edits. The TSV reports raw scores. `review/run_all.py` writes summaries to `review/results.json`.
