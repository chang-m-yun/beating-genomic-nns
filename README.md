# Beating Genomic Neural Nets with Code

**Blog Post:** [wenkaihann.github.io/blog/2026/12/30/beating-genomic-neural-nets-with-code](https://wenkaihann.github.io/blog/2026/12/30/beating-genomic-neural-nets-with-code/) · **Video Overview:** [beating_genomic_nns_twitter.mp4](beating_genomic_nns_twitter.mp4)

**Zero neural networks. Zero backpropagation. Zero GBDTs. Zero pretrained sequence models.**

![Beating Genomic Neural Nets with Code — Overview](figs/demo-overview.gif)

Inspired by Jiayi Weng's [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) (Dec 2026), this repository (developed with **Gemini 4 Carbon**) explores **Heuristic Learning (HL)** for quantitative regulatory genomics: revisiting the pre-deep-learning analytical sequence-kernel paradigm (`gkm-SVM`, *Ghandi et al., Nature Genetics* 2014) with explicit biophysical features, hardware `BMI2` spaced-seed kernels, exact reverse-complement ($\mathbb{Z}_2$) symmetry, multi-scale enhanceosome summit pooling, two-strand arc-cosine convolutional kernel networks (CKNs), and closed-form Cholesky / conjugate-gradient linear algebra on the **DeepSTARR** benchmark (*de Almeida et al., Nature Genetics* 2022; `249 bp` *Drosophila* DNA → Developmental `Dev` and Housekeeping `Hk` $\log_2$ UMI-STARR-seq enhancer activity).

---

## Headline Scorecard (Strict Chromosome-Holdout Protocol)

All `HL v2` feature views, kernel bandwidths, and regularization weights were developed strictly on **4-chromosome out-of-fold (`chr2L`, `chrX`, `chr3L`, `chr3R`)** cross-validation and **Official Validation (`chr2R` first half)**—with every attempted architecture (including negative trials) logged in [`runs/trials_v2.jsonl`](runs/trials_v2.jsonl)—before unlocking **Held-Out Test (`chr2R` second half)** once.

We compare against three single-model CNN baselines: (1) the released `624,738`-parameter DeepSTARR CNN evaluated on the forward strand, (2) the **released DeepSTARR CNN averaged across both forward and reverse-complement strands** ($\frac{1}{2}[f(s) + f(\operatorname{rc}(s))]$), and (3) a **modern retrained single DeepSTARR CNN** (mean of 5 random seeds; external reference benchmark).

| Split | Method | NN / SGD | Stored Train Seqs | Dev *r* ↑ | Hk *r* ↑ | Mean *r* ↑ | Mean MSE ↓ | RC Max \|Δ\| ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Official Val** (`chr2R`, *N* = 40,570) | Released DeepSTARR CNN (1-strand) | Yes | 0 | `0.66988` | `0.73989` | `0.70488` | `1.2861` | Non-exact |
| **Official Val** (`chr2R`, *N* = 40,570) | Released DeepSTARR CNN (**both strands avg**) | Yes | 0 | **`0.68947`** | `0.75547` | `0.72247` | `1.2242` | `0.0` (2× eval) |
| **Official Val** (`chr2R`, *N* = 40,570) | Retrained DeepSTARR Single CNN (5-seed mean)* | Yes | 0 | — | — | `~0.726` | — | — |
| **Official Val** (`chr2R`, *N* = 40,570) | **Pure Parametric HL v2** (`154.15 MiB`) | **No** | **0** | `0.68660` | **`0.76591`** | **`0.72626`** | **`1.2030`** | **`1.91e-6`** |
| **Official Val** (`chr2R`, *N* = 40,570) | **Full HL v2 (+6-Seed Dual-Res Homology)** | **No** | 201,148 | `0.68756` | **`0.76641`** | **`0.72698`** | **`1.2001`** | **`1.91e-6`** |
| **Held-Out Test** (`chr2R`, *N* = 41,186) | HL v1 (Initial Release, single-scale views) | No | 201,148 | `0.67354` | `0.76223` | `0.71789` | `1.2519` | `1.91e-6` |
| **Held-Out Test** (`chr2R`, *N* = 41,186) | Released DeepSTARR CNN (1-strand) | Yes | 0 | `0.67700` | `0.74464` | `0.71082` | `1.2823` | Non-exact |
| **Held-Out Test** (`chr2R`, *N* = 41,186) | Released DeepSTARR CNN (**both strands avg**) | Yes | 0 | **`0.69629`** | `0.75894` | `0.72762` | `1.2220` | `0.0` (2× eval) |
| **Held-Out Test** (`chr2R`, *N* = 41,186) | Retrained DeepSTARR Single CNN (5-seed mean)* | Yes | 0 | — | — | `~0.731` | — | — |
| **Held-Out Test** (`chr2R`, *N* = 41,186) | **Pure Parametric HL v2** (`154.15 MiB`) | **No** | **0** | `0.68784` | **`0.77964`** | **`0.73374`** | **`1.1871`** | **`1.91e-6`** |
| **Held-Out Test** (`chr2R`, *N* = 41,186) | **Full HL v2 (+6-Seed Dual-Res Homology)** | **No** | 201,148 | `0.68783` | **`0.77983`** | **`0.73383`** | **`1.1865`** | **`1.91e-6`** |

*\*Note on scope, ensembles, and model capacity:* A 5-model ensemble of modern retrained DeepSTARR CNNs reaches `~0.744` Val / `~0.748` Test Mean *r*, and on `Dev` specifically the two-strand averaged CNN retains a `+0.0085` edge (`0.6963` vs. `0.6878`), whereas `HL v2` leads on `Hk` by `+0.0209` (`0.7798` vs. `0.7589`) and on overall Mean *r* (`0.7338` vs. `0.7276` two-strand CNN and `~0.731` retrained single CNN) and Mean MSE (`1.1865` vs. `1.2220`). Unlike the compact `400`-rule sparse OMP formula (`0.6592` Test Mean *r*, `< 10 KB` of active weights), `Pure Parametric HL v2` (`154.15 MiB` across 7 compressed `.npz` shards, `0` stored training sequences) is a high-dimensional multi-view closed-form kernel/ridge model storing quantized *k*-mer ridge weights (`k = 3..11` + `BMI2` gapped masks), mismatch-diffused affinity tables, and Nyström/CKN enhanceosome prototypes.

---

## How the Zero-NN `HL v2 Core6` Grammar Works

![How Heuristic Learning v2 scores a 249-bp enhancer without a neural network](figs/fig1-hl-pipeline.png)

1. **Exact Reverse-Complement ($\mathbb{Z}_2$) Symmetry (`2-bit` C++ Engine):** Every linear and kernel view evaluates exact strand-symmetric pairs $\Phi(s) + \Phi(\operatorname{rc}(s))$ or even/odd palindrome decompositions $(E, O) \mapsto K(E, E') + K(O, O') + K(E, E') + K(O, -O')$, guaranteeing strand invariance to `1.91e-6` (`float32` precision) in a single pass.
2. **Shea–Ackers Competitive Steric Occupancy & `10.5-bp` Helical Phase:** Mines `192–256` dinucleotide/trinucleotide PWMs directly from training-fold contingency statistics (zero external motif databases), models competitive Boltzmann major-groove steric exclusion ($\pm 3\text{ bp}$), and computes explicit `10.5-bp` B-DNA helical Fourier cooperativity $\cos(2\pi d / 10.5)$, directional TF×TF pair syntax (`PWMPairs-Wide-Stereo`), and stiff `poly-A/T` nucleosome-exclusion tracts.
3. **Multi-Scale Enhanceosome Summit Max-Pooling & Two-Strand Arc-Cosine CKN (`Core6`):** Because `peak_849bp_region` validation/test windows contain localized ~50-bp enhancer cores shifted off-center inside 249-bp fragments, `HL v2` combines six complementary closed-form views:
   - **`HL v1` 7-View Base (`hl_v2_base.npz`, `4.55 MiB`):** Shea–Ackers PWM occupancy, 126-mask `BMI2` deconvolved fields, 15-window local epistasis, $\mathbb{Z}_2$ spatial DCT, and complete 7-mer / microsatellite repeat spectra.
   - **Multi-Scale Summit Max-Pooling (`hl_v2_eng_k.npz`, `30.11 MiB` & `hl_v2_eng_j.npz`, `22.72 MiB`):** Shift-invariant canonical `k = 3..11` + asymmetric wobble & `11..31 bp` helical-dimer gapped *k*-mers solved via preconditioned conjugate gradients (`PCG`), pooled across `45 × 29-bp`, `26 × 49-bp`, and `19 × 69-bp` sliding enhanceosome windows via two-strand Nyström summit max-pooling.
   - **Deconvolved Multi-Zone GKM & Two-Strand Arc-Cosine CKN (`hl_v2_eng_f.npz`, `31.86 MiB`, `hl_v2_eng_b.npz`, `43.34 MiB`, `hl_v2_eng_g.npz`, `9.78 MiB`):** 1-bp deconvolved binding-energy profiles, out-of-fold Kronecker mismatch-diffused `k = 6..11` affinity tables, and hierarchical `29 × 25-bp → 15 × 57-bp` two-strand order-2 arc-cosine CKNs.
   - **Closed-Form RKHS Epistasis & Optional Dual-Resolution Spaced Homology (`hl_v2_stage4.npz`, `11.80 MiB` & `hl_v2_homology.npz`, `11.72 MiB`):** Procrustes-aligned out-of-chromosome Cholesky kernel ridge regression (`ArcCos2 + RBF + Cauchy + Laplace`) with explicit pairwise epistasis, microsatellite repeat-collapse veto, and an optional 6-seed whole-sequence + `5 × 57-bp` sub-window homology lookup (`+0.0001` Test Mean *r* over `Pure Parametric HL v2`).

---

## Held-Out Validation (`chr2R`) Saturation ISM & Short-Range Repressor Audit

To verify that the closed-form policy captures genuine cis-regulatory silencing rather than training-set memorization, we ran full `249 × 3 = 747` single-nucleotide saturation *in silico* mutagenesis (ISM) and targeted motif knockouts strictly on **held-out Official Validation (`chr2R`)** enhancers through the released `hl_deepstarr.py` (`predict_parametric`):

![Held-Out Validation Enhancer ISM Audit (chr2R_4103501_4103749_+_Other_DHSs)](figs/fig2-snail-veto.png)

On held-out `chr2R` locus `chr2R_4103501_4103749_+_Other_DHSs` (`Sequences_Val.fa` index `14,461`), a canonical **GATA** activator (`CTTATC` at bp `134–139`) sits `17 bp` downstream of a **Snail** zinc-finger repressor (`CACCTG` at bp `117–122`, well inside CtBP's ~25-bp short-range quenching range). Living S2 cells measure the wild-type fragment as silenced (`-0.82` $\log_2$), and `Pure Parametric HL v2` predicts `-0.33` $\log_2$ (exact reverse-complement discrepancy `5.8e-6`). Across all `747` single-base substitutions, negative (repressive) attribution localizes sharply to `CACCTG` while positive (activating) attribution localizes to `CTTATC`:
- **Ablating the `Snail` repressor (`CACCTG → CAAATG`):** quantitatively **derepresses** predicted developmental activity by **`+1.32` $\log_2$** (`-0.33 → +0.99`, max single-bp ISM derepression `+2.29`).
- **Ablating the adjacent `GATA` activator (`CTTATC → CTGAGC`):** reduces predicted activity by **`-0.53` $\log_2$** (`-0.33 → -0.87`, max single-bp ISM loss `-0.64`).

Across the entire held-out `chr2R` validation chromosome, `132` enhancers containing co-occurring developmental activators and short-range `Snail` / `Tramtrack` repressors (`8–45 bp`) exhibit simultaneous quantitative derepression (`> +0.15` $\log_2$) upon repressor ablation and loss of activity (`< -0.15` $\log_2$) upon activator ablation.

---

## Interpretability–Accuracy Tradeoff: From 10 Named Rules to `HL v2`

Because the base biophysical dictionary (`Engine 1v2`) consists of named molecular formulas, closed-form Cholesky **Orthogonal Matching Pursuit** (`omp_rule_ladder.py`) traces the explicit tradeoff between human-readable sparsity (`10 → 400` named rules) and full multi-view closed-form kernel capacity (`HL v2 Core6`):

![Scaling explicit biophysical code against DeepSTARR CNN baselines](figs/hl-rule-ladder.jpg)

| Model / Rule Budget | Val Mean *r* | Test Dev *r* | Test Hk *r* | Test Mean *r* | Interpretable Biology / Architecture |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **OMP · 10 Named Rules** | `0.5385` | `0.5059` | `0.6062` | `0.5560` | `7mer_ATCGATA` (**Dref** `+0.41`), `5mer_GATAA` (**GATA** `+0.22`), `TGA.TCA` (**AP-1**), `8mer_GGTCACAC` (**Ohler1**), `5mer_AGGAC` (**Tramtrack silencer** `-0.11`) |
| **OMP · 25 Named Rules** | `0.5751` | `0.5419` | `0.6359` | `0.5889` | `ETS/Pnt` peak affinity (`+0.08`), `7mer_ACAGCTG` (**Daughterless E-box**), `5mer_AGGTG` (**Snail repressor** `-0.08`), tandem orientation |
| **OMP · 50 Named Rules** | `0.6017` | `0.5675` | `0.6612` | `0.6144` | `24-bp` local enhancer clustering & **sub-maximal medium-affinity** occupancy |
| **OMP · 100 Named Rules** | `0.6231` | `0.5901` | `0.6833` | `0.6367` | **10.5-bp helical in-phase `cos`** pairs, stiff `poly-A/T` nucleosome exclusion, `CpG` core enrichment |
| **OMP · 200 Named Rules** | `0.6376` | `0.6046` | `0.6951` | `0.6499` | Gapped heterodimers & `25-bp` short-range **activator × repressor quenching** |
| **OMP · 400 Named Rules** | `0.6497` | `0.6151` | `0.7034` | `0.6592` | 400 explicit named formulas (`92.7%` of 1-strand CNN Mean *r*, `90.6%` of 2-strand CNN Mean *r*) |
| Released DeepSTARR CNN (1-strand) | `0.7049` | `0.6770` | `0.7446` | `0.7108` | `624,738` SGD parameters (single forward pass) |
| Released DeepSTARR CNN (2-strand avg) | `0.7225` | **`0.6963`** | `0.7589` | `0.7276` | Forward + reverse-complement predictions averaged |
| Retrained Single CNN (5-seed mean) | `~0.726` | — | — | `~0.731` | Modern retrained single-model DeepSTARR CNN baseline |
| **Pure Parametric HL v2 (`0` Seqs)** | **`0.7263`** | `0.6878` | **`0.7796`** | **`0.7337`** | 6 zero-NN biophysical/CKN/summit views + closed-form RKHS (`154.15 MiB`, **0 stored training sequences**) |
| **Full HL v2 (`+Dual-Res Homology`)** | **`0.7270`** | `0.6878` | **`0.7798`** | **`0.7338`** | + 6-seed (`10/11/12-mer`) whole-sequence & `5 × 57-bp` sub-window `BMI2` spaced homology |

---

## Repository Structure & One-Command Verification

- `hl_deepstarr.py`: Standalone zero-gradient biophysical & closed-form kernel policy with embedded C++/OpenMP/`AVX2`/`BMI2` kernels (supports both inference from `artifacts_hl/` and full Train-only `--fit` closed-form solving).
- `verify.py`: Automated HL verification harness enforcing static AST audits (blocking `torch`, `tensorflow`, `keras`, `jax`, `xgboost`, `lightgbm`, `sklearn.ensemble`, and any CNN model/output reference), exact reverse-complement symmetry ($\le 10^{-4}$), artifact size accounting, and head-to-head evaluation against both 1-strand and 2-strand averaged Official DeepSTARR CNN baselines.
- `omp_rule_ladder.py`: Closed-form Cholesky Orthogonal Matching Pursuit extractor producing the `10 → 400` named rulebook (`artifacts_hl/omp_rule_ladder.json`).
- `prepare_data.py`: Downloads the official DeepSTARR dataset (`Zenodo 5502060`) and packs 2-bit DNA arrays + official 1-strand and 2-strand CNN reference evaluations into `data/`.
- `artifacts_hl/`: Sharded closed-form `HL v2 Core6` checkpoints (`hl_v2_base.npz`, `hl_v2_eng_{g,k,j,f,b}.npz`, `hl_v2_stage4.npz`, `hl_v2_homology.npz` — every file `< 44 MiB`) and recorded verification reports (`verify_val.json`, `verify_test.json`, `omp_rule_ladder.json`).
- `runs/trials_v2.jsonl`: Complete chronological log of all `HL v2` engine experiments (including negative trials) evaluated strictly on 4-chromosome OOF and Official Validation prior to the one-shot Test evaluation.
- `policies/`: Round-1 compact single-view linear prototypes (`v0` canonical 6-mer ridge → `v5` single-view biophysical ridge).

```bash
pip install -r requirements.txt
python3 prepare_data.py

# Run static AST audit, exact Z2 symmetry check, and evaluation vs 1-strand & 2-strand CNNs:
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 verify.py --split val
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 verify.py --split test

# Extract 10 -> 400 Named Biophysical Rules via Closed-Form Cholesky OMP:
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 omp_rule_ladder.py --splits val test
```

## Citation

```bibtex
@misc{han2026beating_genomic_neural_nets,
  title        = {{Beating Genomic Neural Nets with Code}},
  author       = {Han, Wenkai},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://wenkaihann.github.io/blog/2026/12/30/beating-genomic-neural-nets-with-code/}},
  note         = {Blog post and open-source code}
}
```
