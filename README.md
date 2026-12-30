# Beating Genomic Neural Nets with Code

**Blog Post:** [wenkaihann.github.io/blog/2026/12/30/beating-genomic-neural-nets-with-code](https://wenkaihann.github.io/blog/2026/12/30/beating-genomic-neural-nets-with-code/) · **Full 1080p 60fps Video:** [beating_genomic_nns_twitter.mp4](beating_genomic_nns_twitter.mp4)

**Zero neural networks. Zero backpropagation. Zero GBDTs. Zero pretrained sequence models.**

![Beating Genomic Neural Nets with Code — Overview](figs/demo-overview.gif)

Inspired by Jiayi Weng's [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) (Dec 2026), this repository (written with **Gemini 4 Carbon**) applies **Heuristic Learning (HL)** to quantitative regulatory genomics: resurrecting the pre-deep-learning sequence kernel paradigm (`gkm-SVM`, *Ghandi et al., Nature Genetics* 2014 — genomics' Fisher Vector) with explicit molecular biophysics, hardware `BMI2` spaced-seed kernels, exact reverse-complement ($\mathbb{Z}_2$) symmetry, and closed-form Cholesky linear algebra to match and surpass the official **DeepSTARR CNN** (*de Almeida et al., Nature Genetics* 2022, `624,738` SGD parameters) on *Drosophila* UMI-STARR-seq enhancer activity prediction (`249 bp` DNA → Developmental `Dev` and Housekeeping `Hk` $\log_2$ activity).

---

## Headline Scorecard (4-Core Xeon CPU, Strict Leak-Free Protocol)

| Split | Method | NN / SGD | Stored Train Seqs | Dev *r* ↑ | Hk *r* ↑ | Mean *r* ↑ | Mean MSE ↓ | RC Max Δ ↓ | 4-Core CPU ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Official Val** (`chr2R`, *N* = 40,570) | Official DeepSTARR CNN (`625k` SGD) | Yes | 0 | `0.66988` | `0.73989` | `0.70488` | `1.2861` | Non-exact | `50.59s` |
| **Official Val** (`chr2R`, *N* = 40,570) | **Pure Parametric HL** (`27.31 MiB`) | **No** | **0** | **`0.67009`** | **`0.74738`** | **`0.70874`** | **`1.2703`** | **`2.15e-6`** | **`47.63s` (`1.06×`)** |
| **Official Val** (`chr2R`, *N* = 40,570) | **Full HL (+5-Seed Spaced Homology)** | **No** | 201,148 | **`0.67229`** | **`0.74921`** | **`0.71075`** | **`1.2630`** | **`2.15e-6`** | `55.61s` |
| **Held-Out Test** (`chr2R`, *N* = 41,186) | Round-1 HL Prototype (`v5`, single linear solve) | No | 0 | `0.64305` | `0.73102` | `0.68704` | `1.3540` | `0.0` | **`11.40s`** |
| **Held-Out Test** (`chr2R`, *N* = 41,186) | Official DeepSTARR CNN (`625k` SGD) | Yes | 0 | **`0.67700`** | `0.74464` | `0.71082` | `1.2823` | Non-exact | `63.61s` |
| **Held-Out Test** (`chr2R`, *N* = 41,186) | **Pure Parametric HL** (`27.31 MiB`) | **No** | **0** | `0.67335` | **`0.76172`** | **`0.71753`** | **`1.2532`** | **`2.38e-6`** | **`49.36s` (`1.29×`)** |
| **Held-Out Test** (`chr2R`, *N* = 41,186) | **Full HL (+5-Seed Spaced Homology)** | **No** | 201,148 | `0.67354` | **`0.76223`** | **`0.71789`** | **`1.2519`** | **`1.91e-6`** | **`57.28s` (`1.11×`)** |

---

## How the Zero-NN Biophysical Policy Works

![How Heuristic Learning scores a 249-bp enhancer without a neural network](figs/fig1-hl-pipeline.png)

1. **Exact Reverse-Complement ($\mathbb{Z}_2$) Symmetry (`2-bit` C++ Engine):** Every feature evaluates the exact strand-symmetric sum $\Phi(s) + \Phi(\operatorname{rc}(s))$, guaranteeing strand invariance to `1.91e-6` (`float32` precision) without doubling inference cost.
2. **Shea–Ackers Competitive Steric Occupancy & `10.5-bp` B-DNA Helical Phase:** Mines `192` dinucleotide/trinucleotide PWMs directly from training-fold contingency statistics (zero external motif databases), replaces `ReLU` + `MaxPool` with competitive Boltzmann major-groove steric exclusion ($\pm 3\text{ bp}$), and computes explicit `10.5-bp` helical Fourier cooperativity $\cos(2\pi d / 10.5)$ plus stiff `poly-A/T` nucleosome-exclusion tracts.
3. **Hardware `BMI2` Gapped *k*-mers & Closed-Form Cholesky Solve:** Single-cycle x86 `_pext_u32` bit-extraction across `126` gapped masks and `32` wide helical dimer masks, `15` enhanceosome windows, exact-parity $\mathbb{Z}_2$ spatial DCT, microsatellite repeat-collapse filtering, and Procrustes-aligned out-of-chromosome Cholesky Ridge / Kernel Ridge solves (`scipy.linalg.cho_factor` / `cho_solve`, zero gradient steps).

---

## Case Study: The Genomic "Angora Rabbit" (`CAGGTGACTCA` Steric Veto)

In Jiayi Weng's ImageNet policy, fluffy white Angora rabbits triggered false-positive Persian cat scores until a second stage checked neighboring class patterns. Regulatory DNA exhibits an exact molecular counterpart—activator-packed decoy sequences silenced in vivo by overlapping short-range repressors:

![The Genomic Angora Rabbit (chr2L #65638): 5 activators vetoed by an overlapping Snail repressor](figs/fig2-snail-veto.png)

Training locus `chr2L #65638` carries **five** textbook developmental activators (two **Zelda** pioneer sites `CTACCTG`, **GATA** `TTATC`, and **AP-1** `TGACTCA`), tricking additive motif sums into predicting `+1.85`. Yet in living S2 cells it is strongly silenced (`-1.06`) because bp `49–59` forms **`CAGGTGACTCA`**: a **Snail** zinc-finger repressor (`CAGGTG`) colliding by 2 bp inside the major groove with **AP-1** (`TGACTCA`) and recruiting CtBP across a ~25-bp quenching zone. Explicit steric occupancy + 25-bp activator × repressor quenching predicts `-0.71`.

---

## From 10 Named Rules to Beating the CNN (Closed-Form Cholesky OMP)

Because every biophysical coordinate has an explicit molecular formula, closed-form Cholesky **Orthogonal Matching Pursuit** (`omp_rule_ladder.py`) extracts a human-readable rulebook straight from the training Gram matrix—rediscovering twenty years of *Drosophila* regulatory biology in seconds with zero motif databases:

![Scaling from 10 explicit biophysical rules to beating the DeepSTARR CNN](figs/hl-rule-ladder.jpg)

| Rule Budget | Val Mean *r* | Test Dev *r* | Test Hk *r* | Test Mean *r* | Textbook Biology Automatically Rediscovered |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **HL · 10 Rules** | `0.5385` | `0.5059` | `0.6062` | `0.5560` | `7mer_ATCGATA` (**Dref** `+0.41`), `5mer_GATAA` (**GATA** `+0.22`), `TGA.TCA` (**AP-1**), `8mer_GGTCACAC` (**Ohler1**), `5mer_AGGAC` (**Tramtrack silencer** `-0.11`) |
| **HL · 25 Rules** | `0.5751` | `0.5419` | `0.6359` | `0.5889` | `ETS/Pnt` peak affinity (`+0.08`), `7mer_ACAGCTG` (**Daughterless E-box**), `5mer_AGGTG` (**Snail repressor** `-0.08`), tandem orientation |
| **HL · 50 Rules** | `0.6017` | `0.5675` | `0.6612` | `0.6144` | `24-bp` local enhancer clustering & **sub-maximal medium-affinity** occupancy (Farley low-affinity syntax) |
| **HL · 100 Rules** | `0.6231` | `0.5901` | `0.6833` | `0.6367` | **10.5-bp helical in-phase `cos`** pairs, stiff `poly-A/T` nucleosome exclusion, `CpG` core enrichment |
| **HL · 200 Rules** | `0.6376` | `0.6046` | `0.6951` | `0.6499` | Gapped heterodimers & `25-bp` short-range **activator × repressor quenching** |
| **HL · 400 Rules** | `0.6497` | `0.6151` | `0.7034` | `0.6592` | 400 readable formulas recover **92.7%** of DeepSTARR CNN correlation in 14s on CPU |
| Official DeepSTARR CNN | `0.7049` | **`0.6770`** | `0.7446` | `0.7108` | `624,738` SGD parameters (opaque conv weights requiring post-hoc ISM + TF-MoDISco) |
| **Pure Parametric HL** | **`0.7087`** | `0.6734` | **`0.7617`** | **`0.7175`** | Full multi-view biophysical grammar, **0 stored training sequences**, **1.29× faster** |
| **Full HL** | **`0.7108`** | `0.6735` | **`0.7622`** | **`0.7179`** | + 5-seed (`11/12-mer`) palindromic `BMI2` spaced homology |

---

## Repository Structure & One-Command Reproduction

- `hl_deepstarr.py`: Standalone zero-gradient biophysical policy & multi-threaded C++/OpenMP/`BMI2` engine.
- `verify.py`: Automated HL verifier enforcing static AST rules (blocking `torch`, `tensorflow`, `keras`, `jax`, `xgboost`, `lightgbm`, `sklearn.ensemble`, and any CNN file access), exact reverse-complement symmetry ($\le 10^{-4}$), artifact footprint, and 4-core CPU wall-clock benchmarks.
- `omp_rule_ladder.py`: Closed-form Cholesky Orthogonal Matching Pursuit extractor producing the `10 → 400` named rulebook (`artifacts_hl/omp_rule_ladder.json`).
- `prepare_data.py`: Downloads the official DeepSTARR dataset (`Zenodo 5502060`) and packs 2-bit DNA arrays into `data/`.
- `artifacts_hl/`: Fitted closed-form checkpoints (`hl_parametric.npz`, `hl_homology.npz`) and recorded verification reports (`verify_val.json`, `verify_test.json`, `omp_rule_ladder.json`).
- `policies/`: Round-1 evolutionary history (`v0` canonical 6-mer baseline → `v5` compact single-view linear policy).

```bash
pip install -r requirements.txt
python3 prepare_data.py

# Run static AST audit, exact Z2 symmetry check, and 4-core CPU evaluation:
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
