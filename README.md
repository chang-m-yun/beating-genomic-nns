# Beating Genomic Neural Nets with Code: Heuristic Learning on DeepSTARR

**Blog Post:** [wenkaihann.github.io/blog/2026/12/30/beating-genomic-neural-nets-with-code](https://wenkaihann.github.io/blog/2026/12/30/beating-genomic-neural-nets-with-code/) · **Code:** [github.com/wenkaihan-n/beating-genomic-nns](https://github.com/wenkaihan-n/beating-genomic-nns)

Zero neural networks. Zero backpropagation. Zero GBDTs. Zero pretrained sequence models.

Inspired by Jiayi Weng's ([*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/), Dec 2026) **Heuristic Learning (HL)** paradigm, this repository (written with **Gemini 4 Carbon**) resurrects the pre-deep-learning genomic sequence paradigm (`gkm-SVM`, Ghandi et al., *Nature Genetics* 2014 — genomics' Fisher Vector) using explicit molecular biophysics, hardware BMI2 spaced-seed kernels, exact reverse-complement ($\mathbb{Z}_2$) symmetry, and closed-form Cholesky linear algebra to match and surpass the official **DeepSTARR CNN** (`de Almeida et al., Nature Genetics 2022`, 624,738 SGD parameters) on quantitative *Drosophila* enhancer activity prediction (`249 bp` DNA $\to$ Developmental `Dev` and Housekeeping `Hk` UMI-STARR-seq $\log_2$ activity).

## Headline Scorecard (4-Core Xeon CPU, Strict Leak-Free Protocol)

| Split | Method | Neural Nets / SGD | Stored Train Seqs | Dev PCC | Hk PCC | Mean PCC | Mean MSE | RC Symmetry $\max|\Delta|$ | 4-Core CPU Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Official Val** (`chr2R`, $N=40,570$) | Official DeepSTARR CNN (`625k` SGD) | Yes | 0 | `0.66988` | `0.73989` | `0.70488` | `1.2861` | Non-exact | `50.59s` |
| **Official Val** (`chr2R`, $N=40,570$) | **Pure Parametric HL** (`27.31 MiB`) | **0** | **0** | **`0.67009`** | **`0.74738`** | **`0.70874`** | **`1.2703`** | **`2.15e-6`** | **`47.63s`** |
| **Official Val** (`chr2R`, $N=40,570$) | **Full HL (+5-Seed Spaced Homology)** | **0** | 201,148 | **`0.67229`** | **`0.74921`** | **`0.71075`** | **`1.2630`** | **`2.15e-6`** | `55.61s` |
| **Held-Out Test** (`chr2R`, $N=41,186$) | Official DeepSTARR CNN (`625k` SGD) | Yes | 0 | **`0.67700`** | `0.74464` | `0.71082` | `1.2823` | Non-exact | `63.61s` |
| **Held-Out Test** (`chr2R`, $N=41,186$) | **Pure Parametric HL** (`27.31 MiB`) | **0** | **0** | `0.67335` | **`0.76172`** | **`0.71753`** | **`1.2532`** | **`2.38e-6`** | **`49.36s` (`1.29x`)** |
| **Held-Out Test** (`chr2R`, $N=41,186$) | **Full HL (+5-Seed Spaced Homology)** | **0** | 201,148 | `0.67354` | **`0.76223`** | **`0.71789`** | **`1.2519`** | **`1.91e-6`** | **`57.28s` (`1.11x`)** |

## Repository Structure & One-Command Reproduction

- `hl_deepstarr.py`: Standalone zero-gradient HL biophysical grammar & multi-threaded C++/OpenMP/BMI2 feature & kernel engine (Shea–Ackers competitive occupancy, 10.5-bp DNA helical phase cooperativity, 126-mask gapped $k$-mer Cholesky field, 15-window enhanceosome shift-invariant pooling, exact-parity $\mathbb{Z}_2$ spatial DCT, microsatellite repeat-collapse veto, Procrustes-aligned out-of-chromosome RKHS multi-kernel ensemble, and 5-seed exact-palindrome spaced-seed homology).
- `verify.py`: Standalone HL auditor & benchmark harness (static AST check forbidding all deep learning / autodiff / GBDT modules and CNN weights, exact reverse-complement symmetry assertion $\le 10^{-4}$, footprint & 4-core CPU latency benchmark).
- `omp_rule_ladder.py`: Closed-form Cholesky Orthogonal Matching Pursuit (OMP) extractor producing `10 -> 400` human-readable molecular biology rules (`artifacts_hl/omp_rule_ladder.json`).
- `prepare_data.py`: Downloads the official DeepSTARR dataset (`Zenodo 5502060`) and packs 2-bit DNA arrays into `data/`.
- `artifacts_hl/`: Fitted closed-form checkpoints (`hl_parametric.npz`, `hl_homology.npz`, `verify_val.json`, `verify_test.json`, `omp_rule_ladder.json`).

```bash
pip install -r requirements.txt
python3 prepare_data.py

# Audit & verify on Official Validation and Held-Out Test splits:
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 verify.py --split val
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 verify.py --split test

# Extract 10 -> 400 Named Biophysical Rules via Closed-Form Cholesky OMP:
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 omp_rule_ladder.py --splits val test
```
