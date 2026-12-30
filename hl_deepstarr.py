#!/usr/bin/env python3
"""
Heuristic Learning (HL) Biophysical Regulatory Grammar for DeepSTARR Enhancer Activity Prediction.
Zero Neural Networks, Zero Pretrained Features, Zero Gradient Descent, Exact Reverse-Complement (Z2) Symmetry.

Architecture Overview:
  - Engine 1v2: 192 Sign-Concordant 2nd-Order Markov (Trinucleotide) PWMs + Shea-Ackers Competitive Occupancy
                + Submaximal Developmental Affinity + 24-bp Local Cluster Max + 10.5-bp Helical Phase Syntax (D=10,152, D_Z=872).
  - Engine 2:   4-Zone 4/5/6-mers + 126-Mask Hardware BMI2 (10,6) Gapped k-mers + Cholesky-Deconvolved Base-Pair
                Free-Energy Field (D=22,712 linear -> 570-dim multi-scale field + 15 x 45-bp enhanceosome tensor).
  - Engine 3:   15 x 45-bp Palindrome Enhanceosome Convolutional Prototype & Local Epistasis Kernel (D=5,966 + 320 hotspots).
  - Engine 6:   32-Mask Hardware BMI2 (<=15,8) Helical-Turn & Composite-Dimer Gapped 8-mers + 10-mers solved across
                78 Cis-Regulatory Archetypes (D=10,000 -> 32 whitened archetype coordinates).
  - Engine 7:   15 x 15 Exact-Parity Z2 Spatial DCT Enhancer-Promoter Dipole & Quadrupole Cross-Spectrum (D=11,376).
  - Engine 9A:  100% Complete 8,192 Canonical 7-mer Non-Monotonic Functional Saturation Spectrum + Explicit Homopolymer
                (poly-A/T vs poly-C/G), Dinucleotide ((GT)n, (GA)n), and Trinucleotide ((AAC)n, (CAG)n) Microsatellite
                Collapse + Inward/Outward Strand Polarity (D=11,232, D_Z=352).
  - Stage 4a:   Closed-Form Multi-Kernel & Epistasis Combiner (7-View Consensus Anchor + Orthogonalized Pairwise Epistasis
                + 200D Whitened Multi-Scale RBF/Laplace/Poly3 KRR + 64D Multi-Quantile KRR + Dual-Task Dev/Hk Subspace KRR
                + Unsupervised Biophysical Hotspot/Repeat KRR + Microsatellite Collapse Veto) -> Pure Parametric HL.
  - Stage 4b:   5-Seed (11/12-mer) Exact-Palindrome Hardware BMI2 Spaced-Seed Enhancer Homology Index -> Full HL.
"""
import argparse
import ctypes as ct
import json
import os
import subprocess as sp
import sys
import time
from itertools import combinations
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve
from scipy.stats import pearsonr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CACHE_DIR = os.path.join(BASE_DIR, "runs", "cpp_cache")
FIT_CACHE_DIR = os.path.join(BASE_DIR, "runs", "hl_fit_cache")
N_REF = 146473.0

N_PWM = 192
TOP_K6Z, TOP_K7, TOP_K8, TOP_GKM = 320, 600, 500, 800


# ======================================================================================
# 1. EMBEDDED OPENMP / AVX2 / BMI2 C++ BIOPHYSICAL KERNELS (ZERO EXTERNAL DEPENDENCIES)
# ======================================================================================

CPP_HL_ALL = r"""
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <immintrin.h>
#include <omp.h>

static inline float bimod_e1(float r) {
    return 0.28f + 0.72f * expf(-0.5f * (r / 27.f) * (r / 27.f))
                 + 0.30f * expf(-0.5f * ((r - 98.f) / 15.f) * ((r - 98.f) / 15.f));
}

static inline float bimod_pwm(float r) {
    return 0.28f + 0.72f * expf(-0.5f * (r / 28.f) * (r / 28.f))
                 + 0.30f * expf(-0.5f * ((r - 98.f) / 15.f) * ((r - 98.f) / 15.f));
}

static inline float bimod_e2(float r) {
    return 0.30f + 0.70f * expf(-0.5f * (r / 26.f) * (r / 26.f))
                 + 0.32f * expf(-0.5f * ((r - 98.f) / 15.f) * ((r - 98.f) / 15.f));
}

static inline float fexp_fast(float x) {
    x = std::max(-14.f, std::min(14.f, x));
    float fx = x * 1.44269504f;
    int32_t k = (int32_t)(fx + (fx >= 0.f ? 0.5f : -0.5f));
    float r = x - k * 0.69314718f;
    float p = 1.f + r * (1.f + r * (0.5f + r * (0.16666667f + r * 0.04166667f)));
    float pw; int32_t ki = (k + 127) << 23; memcpy(&pw, &ki, 4);
    return p * pw;
}

static inline void rzones8(float r, float z[8]) {
    const float kn[8] = {0.f, 14.f, 30.f, 48.f, 68.f, 88.f, 106.f, 122.f};
    for (int k = 0; k < 8; ++k) z[k] = 0.f;
    if (r <= 0.f) { z[0] = 1.f; return; }
    if (r >= 122.f) { z[7] = 1.f; return; }
    for (int k = 0; k < 7; ++k) {
        if (r >= kn[k] && r <= kn[k+1]) {
            float t = (r - kn[k]) / (kn[k+1] - kn[k]);
            z[k] = 1.f - t; z[k+1] = t; return;
        }
    }
}

static inline void rzones4(float r, int& z0, float& w0, int& z1, float& w1) {
    const float kn[4] = {10.f, 40.f, 76.f, 114.f};
    if (r <= kn[0]) { z0 = 0; w0 = 1.f; z1 = 0; w1 = 0.f; return; }
    if (r >= kn[3]) { z0 = 3; w0 = 1.f; z1 = 3; w1 = 0.f; return; }
    for (int k = 0; k < 3; ++k) {
        if (r >= kn[k] && r <= kn[k+1]) {
            float t = (r - kn[k]) / (kn[k+1] - kn[k]);
            z0 = k; w0 = 1.f - t; z1 = k + 1; w1 = t; return;
        }
    }
    z0 = 3; w0 = 1.f; z1 = 3; w1 = 0.f;
}

// --- 1A. Sparse-Hit 2nd-Order Markov (Trinucleotide) PWM Builder ---
extern "C" void build_trinuc_pwms(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* rw, int n_roles, const int32_t* roles,
    const int32_t* h7_head, const int32_t* h7_mid, const float* h7_w,
    const int32_t* hg_head, const int32_t* hg_mid, const float* hg_w,
    int M,
    double* out_fg_tr, double* out_bg_tr
) {
    const int W = L - 11;
    float wp[256];
    for (int p = 0; p < W; ++p) wp[p] = bimod_pwm(fabsf((p + 5.5f) - 124.f));

    #pragma omp parallel
    {
        double* l_fg = new double[(size_t)M * 640]();
        double* l_bg = new double[(size_t)M * 640]();

        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            const float* w_seq = rw + (size_t)i * n_roles;
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = (st ? rc : seq) + (size_t)i * L;
                for (int p = 0; p < W; ++p) {
                    uint8_t oa = 0;
                    for (int j = 0; j < 12; ++j) oa |= s[p + j];
                    if (oa > 3) continue;

                    int tr_codes[10];
                    for (int j = 0; j < 10; ++j) tr_codes[j] = (s[p+j] << 4) | (s[p+j+1] << 2) | s[p+j+2];
                    float pos_w = wp[p];

                    uint32_t c7 = (s[p+2]<<12)|(s[p+3]<<10)|(s[p+4]<<8)|(s[p+5]<<6)|(s[p+6]<<4)|(s[p+7]<<2)|s[p+8];
                    for (int idx = h7_head[c7]; idx < h7_head[c7 + 1]; ++idx) {
                        int m = h7_mid[idx];
                        double mw = (double)(pos_w * h7_w[idx]);
                        double wf = mw * (double)w_seq[roles[m]];
                        double* b_bg = l_bg + (size_t)m * 640;
                        double* b_fg = l_fg + (size_t)m * 640;
                        for (int j = 0; j < 10; ++j) {
                            b_bg[j*64 + tr_codes[j]] += mw;
                            if (wf > 0.0) b_fg[j*64 + tr_codes[j]] += wf;
                        }
                    }

                    uint32_t gs[3] = {
                        (uint32_t)((s[p+2]<<10)|(s[p+3]<<8)|(s[p+4]<<6)|(s[p+7]<<4)|(s[p+8]<<2)|s[p+9]),
                        4096u + (uint32_t)((s[p+1]<<10)|(s[p+2]<<8)|(s[p+3]<<6)|(s[p+7]<<4)|(s[p+8]<<2)|s[p+9]),
                        8192u + (uint32_t)((s[p+1]<<10)|(s[p+2]<<8)|(s[p+7]<<6)|(s[p+8]<<4)|(s[p+9]<<2)|s[p+10])
                    };
                    for (int gi = 0; gi < 3; ++gi) {
                        uint32_t cg = gs[gi];
                        for (int idx = hg_head[cg]; idx < hg_head[cg + 1]; ++idx) {
                            int m = hg_mid[idx];
                            double mw = (double)(pos_w * hg_w[idx]);
                            double wf = mw * (double)w_seq[roles[m]];
                            double* b_bg = l_bg + (size_t)m * 640;
                            double* b_fg = l_fg + (size_t)m * 640;
                            for (int j = 0; j < 10; ++j) {
                                b_bg[j*64 + tr_codes[j]] += mw;
                                if (wf > 0.0) b_fg[j*64 + tr_codes[j]] += wf;
                            }
                        }
                    }
                }
            }
        }
        #pragma omp critical
        {
            for (size_t k = 0; k < (size_t)M * 640; ++k) {
                out_fg_tr[k] += l_fg[k];
                out_bg_tr[k] += l_bg[k];
            }
        }
        delete[] l_fg;
        delete[] l_bg;
    }
}

// --- 1B. Engine 1v2 Screener & Fused Single-Pass Extractor (X: 10,152 + Z: 872 in ONE pass!) ---
static inline int gkm_ls(uint32_t c, int vr, uint32_t g[8], int of[8]) {
    int n = 0;
    if (vr >= 7) { g[n] = ((c>>2)&0xFC0u)|(c&0x3Fu); of[n++] = 3; }
    if (vr >= 8) {
        g[n] = (1u<<12)|((c>>4)&0xFC0u)|(c&0x3Fu); of[n++] = 3;
        g[n] = (4u<<12)|((c>>4)&0xF00u)|((c>>2)&0x0F0u)|(c&0x00Fu); of[n++] = 3;
        g[n] = (5u<<12)|((c>>4)&0xC00u)|((c>>2)&0x3FCu)|(c&0x003u); of[n++] = 3;
        g[n] = (6u<<12)|((c>>4)&0xF00u)|((c>>2)&0x0FCu)|(c&0x003u); of[n++] = 3;
        g[n] = (7u<<12)|((c>>4)&0xC00u)|((c>>2)&0x3F0u)|(c&0x00Fu); of[n++] = 3;
    }
    if (vr >= 9)  { g[n] = (2u<<12)|((c>>6)&0xFC0u)|(c&0x3Fu); of[n++] = 4; }
    if (vr >= 10) { g[n] = (3u<<12)|((c>>8)&0xFC0u)|(c&0x3Fu); of[n++] = 5; }
    return n;
}

static inline void pool3(const float* tr, int W, float& m20, float& s20, float& m44) {
    float w20[245], cur = 0.f, bp, pm = 0.f;
    m20 = m44 = 0.f;
    for (int p = 0; p < W; ++p) {
        cur += tr[p];
        if (p >= 20) cur -= tr[p - 20];
        if (p >= 19) { w20[p - 19] = cur; if (cur > m20) m20 = cur; }
    }
    bp = m20;
    for (int p = 22; p < W - 19; ++p) {
        if (w20[p - 22] > pm) pm = w20[p - 22];
        if (pm + w20[p] > bp) bp = pm + w20[p];
    }
    s20 = std::max(0.f, bp - m20);
    cur = 0.f;
    for (int p = 0; p < W; ++p) {
        cur += tr[p];
        if (p >= 44) cur -= tr[p - 44];
        if (cur > m44) m44 = cur;
    }
}

extern "C" void screen_kmers_e1(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* yd, const float* yh, const float* ydh, const float* yhh,
    const int32_t* m6, int n6, const int32_t* m7, int n7, const int32_t* m8, int n8,
    double* o6, double* o7, double* o8, double* og
) {
    const int ng = 32768;
    double wp_odd[256], wp_even[256];
    for (int p = 0; p < L; ++p) {
        wp_odd[p]  = bimod_e1(fabsf((float)p - 124.f));
        wp_even[p] = bimod_e1(fabsf((float)p + 0.5f - 124.f));
    }
    #pragma omp parallel
    {
        double *l6 = new double[3*n6](), *l7 = new double[5*n7](), *l8 = new double[3*n8](), *lg = new double[3*ng]();
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            double vd = yd[i], vh = yh[i], vdh = ydh[i], vhh = yhh[i];
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = (st ? rc : seq) + (size_t)i * L;
                uint32_t c = 0, gs[8]; int vr = 0, of[8];
                for (int p = 0; p < L; ++p) {
                    if (s[p] > 3) { vr = 0; c = 0; continue; }
                    c = ((c << 2) | s[p]) & 0xFFFFFu; vr++;
                    if (vr >= 6) { int j = m6[c&0xFFFu];  double w = wp_even[p-3]; l6[j]+=w; l6[n6+j]+=w*vd; l6[2*n6+j]+=w*vh; }
                    if (vr >= 7) { int j = m7[c&0x3FFFu]; double w = wp_odd[p-3];  l7[j]+=w; l7[n7+j]+=w*vd; l7[2*n7+j]+=w*vh; l7[3*n7+j]+=w*vdh; l7[4*n7+j]+=w*vhh; }
                    if (vr >= 8) { int j = m8[c&0xFFFFu]; double w = wp_even[p-4]; l8[j]+=w; l8[2*n8+j]+=w*vh; l8[n8+j]+=w*vd; }
                    int m = gkm_ls(c, vr, gs, of);
                    for (int k = 0; k < m; ++k) { uint32_t j = gs[k]; double w = wp_odd[p-of[k]]; lg[j]+=w; lg[ng+j]+=w*vd; lg[2*ng+j]+=w*vh; }
                }
            }
        }
        #pragma omp critical
        {
            for (int k = 0; k < 3*n6; ++k) o6[k] += l6[k];
            for (int k = 0; k < 5*n7; ++k) o7[k] += l7[k];
            for (int k = 0; k < 3*n8; ++k) o8[k] += l8[k];
            for (int k = 0; k < 3*ng; ++k) og[k] += lg[k];
        }
        delete[] l6; delete[] l7; delete[] l8; delete[] lg;
    }
}

// Fused extractor: out_X (N, D_X=10152, nullable) and out_Z (N, D_Z=872, nullable) in ONE single scan!
extern "C" void extract_e1_fused(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* lL, const float* lM256, const float* lR,
    const int32_t* roles, int M,
    const uint8_t* at5, const int32_t* m5, int n5, const int32_t* m6, int n6,
    const int32_t* s6z, int k6z, const int32_t* s7, int k7, const int32_t* s8, int k8, const int32_t* sg,
    float* out_X, int D_X,
    float* out_Z, int D_Z
) {
    const int W = L - 11;
    const int np = 44, nd = 28, nh = 24;
    const int o_p = 140;
    const int o_x = o_p + M * 15;
    const int o_d = o_x + 990;
    const int o_c = o_d + 406;
    const int o_s = o_c + 300;
    const int o_g = o_s + 300;
    const int o5  = o_g + 4;
    const int o6  = o5 + n5;
    const int oz  = o6 + n6;
    const int o7  = oz + 2 * k6z;
    const int o8  = o7 + k7;
    const int og  = o8 + k8;

    float pz[256][8], pb[256], pc_w[256], cent_sign[256], bz[256][8], dz[256][8], znb[8] = {0}, znd[8] = {0};
    float wb_odd[256], wb_even[256], ws[256], wt[256], hc[64], hs[64], gw[4] = {1.f, 0.85f, 0.60f, 0.30f};

    for (int p = 0; p < W; ++p) {
        float sx = (p + 5.5f) - 124.f;
        float r = fabsf(sx);
        rzones8(r, pz[p]);
        pb[p] = bimod_e1(r);
        pc_w[p] = std::max(0.f, std::min(1.f, (58.f - r) / 28.f));
        cent_sign[p] = tanhf(sx / 24.f);
    }
    for (int p = 0; p < L; ++p) {
        float r = fabsf((float)p - 124.f);
        rzones8(r, bz[p]);
        for (int z = 0; z < 8; ++z) znb[z] += 2.f * bz[p][z];
        wb_odd[p]  = bimod_e1(r);
        wb_even[p] = bimod_e1(fabsf((float)p + 0.5f - 124.f));
    }
    for (int p = 0; p < L - 1; ++p) {
        float r = fabsf((float)p + 0.5f - 124.f);
        rzones8(r, dz[p]);
        for (int z = 0; z < 8; ++z) znd[z] += 2.f * dz[p][z];
    }
    for (int p = 0; p <= L - 6; ++p) {
        float r = fabsf((float)p + 2.5f - 124.f);
        ws[p] = expf(-0.5f * (r / 18.f) * (r / 18.f));
        wt[p] = expf(-0.5f * ((r - 52.f) / 18.f) * ((r - 52.f) / 18.f));
    }
    for (int d = 0; d < 64; ++d) {
        float e = expf(-d / 28.f);
        hc[d] = e * cosf(6.2831853f * d / 10.5f);
        hs[d] = e * sinf(6.2831853f * d / 10.5f);
    }

    const bool want_X = (out_X != nullptr);
    const bool want_Z = (out_Z != nullptr);

    #pragma omp parallel
    {
        constexpr int BT = 16;
        uint16_t lf_t[BT][240], mf_t[BT][240], rf_t[BT][240], lr_t[BT][240], mr_t[BT][240], rr_t[BT][240];
        auto npk_v = std::vector<int>(BT * 44);
        auto pkp_v = std::vector<int16_t>(BT * 44 * 128);
        auto pkv_v = std::vector<float>(BT * 44 * 128);
        auto prl_v = std::vector<float>(BT * 5 * 240);
        float zt_t[BT][8], rt_t[BT][5], dtf_t[BT], ttf_t[BT], cad_t[BT], cah_t[BT];
        float za[240], pa[240], oa[240];

        #pragma omp for schedule(static)
        for (int i0 = 0; i0 < N; i0 += BT) {
            int blk = std::min(BT, N - i0);
            std::fill(npk_v.begin(), npk_v.begin() + blk * 44, 0);
            std::fill(prl_v.begin(), prl_v.begin() + blk * 5 * 240, 0.f);
            memset(zt_t, 0, sizeof(float) * blk * 8);
            memset(rt_t, 0, sizeof(float) * blk * 5);
            for (int bi = 0; bi < blk; ++bi) {
                dtf_t[bi] = ttf_t[bi] = cad_t[bi] = cah_t[bi] = 0.f;
                int i = i0 + bi;
                if (want_X) memset(out_X + (size_t)i * D_X, 0, sizeof(float) * D_X);
                if (want_Z) memset(out_Z + (size_t)i * D_Z, 0, sizeof(float) * D_Z);
                const uint8_t* sf = seq + (size_t)i * L;
                const uint8_t* sr = rc  + (size_t)i * L;
                int16_t c6[2][250];
                for (int st = 0; st < 2; ++st) {
                    for (int p = 0; p <= L - 6; ++p) c6[st][p] = -1;
                    const uint8_t* s = st ? sr : sf;
                    int c = 0, v = 0;
                    for (int p = 0; p < L; ++p) {
                        if (s[p] > 3) { v = 0; c = 0; }
                        else { c = ((c << 2) | s[p]) & 0xFFF; if (++v >= 6) c6[st][p - 5] = c; }
                    }
                }
                for (int p = 0; p < W; ++p) {
                    int q = W - 1 - p;
                    int a = c6[0][p], b = c6[0][p+6], c = c6[1][q], d = c6[1][q+6];
                    if (a >= 0 && b >= 0 && c >= 0 && d >= 0) {
                        lf_t[bi][p] = (uint16_t)a; rf_t[bi][p] = (uint16_t)b; mf_t[bi][p] = (uint16_t)(((a & 15) << 4) | (b >> 8));
                        lr_t[bi][p] = (uint16_t)c; rr_t[bi][p] = (uint16_t)d; mr_t[bi][p] = (uint16_t)(((c & 15) << 4) | (d >> 8));
                    } else {
                        lf_t[bi][p] = rf_t[bi][p] = lr_t[bi][p] = rr_t[bi][p] = 4096;
                        mf_t[bi][p] = mr_t[bi][p] = 256;
                    }
                }
            }

            // Outer loop over motif m pins (tL, tM, tR) = 33.8 KB inside 48 KB L1d cache across all 16 sequences!
            for (int m = 0; m < M; ++m) {
                const float* tL = lL    + (size_t)m * 4097;
                const float* tM = lM256 + (size_t)m * 257;
                const float* tR = lR    + (size_t)m * 4097;
                int rl = roles[m];

                for (int bi = 0; bi < blk; ++bi) {
                    int i = i0 + bi;
                    float* r  = want_X ? (out_X + (size_t)i * D_X) : nullptr;
                    float* rz = want_Z ? (out_Z + (size_t)i * D_Z) : nullptr;
                    const uint16_t *lf = lf_t[bi], *mf = mf_t[bi], *rf = rf_t[bi];
                    const uint16_t *lr = lr_t[bi], *mr = mr_t[bi], *rr = rr_t[bi];
                    float* prl_rl = prl_v.data() + (bi * 5 + rl) * 240;

                    float olo_c = 0.f, olo_f = 0.f, mxe = -10.f, zo[8] = {0}, rs = 0.f, b_core = 0.f, b_flk = 0.f;
                    float tor = 0.f, ctd = 0.f, m24 = 0.f, cent_pol = 0.f;
                    float ef_buf[240], er_buf[240], em_buf[240];
                    uint8_t h14[240], h29[240];
                    int n14 = 0, n29 = 0;
                    for (int p = 0; p < W; ++p) {
                        float ef_p = tL[lf[p]] + tM[mf[p]] + tR[rf[p]];
                        float er_p = tL[lr[p]] + tM[mr[p]] + tR[rr[p]];
                        ef_buf[p] = ef_p;
                        er_buf[p] = er_p;
                        float em = (ef_p >= er_p) ? ef_p : er_p;
                        em_buf[p] = em;
                        float epb = em + 0.7f * pb[p];
                        if (em >= -20.f && epb > mxe) mxe = epb;
                        h14[n14] = (uint8_t)p; n14 += (em > 1.4f);
                        h29[n29] = (uint8_t)p; n29 += (em > 2.9f);
                    }
                    for (int hi = 0; hi < n14; ++hi) {
                        int p = h14[hi];
                        float u_om = 0.85f * (em_buf[p] - 3.9f);
                        float om = 0.5f + 0.5f * u_om / (1.f + fabsf(u_om));
                        float cw = pc_w[p];
                        olo_c += cw * om;
                        olo_f += (1.f - cw) * om;
                    }
                    bool ah = (n29 > 0);
                    if (ah) {
                        memset(za, 0, sizeof(float) * W);
                        for (int hi = 0; hi < n29; ++hi) {
                            int p = h29[hi];
                            float ef_p = ef_buf[p], er_p = er_buf[p];
                            float zf = (ef_p > 2.2f) ? fexp_fast(1.25f * (ef_p - 5.9f)) : 0.f;
                            float zr = (er_p > 2.2f) ? fexp_fast(1.25f * (er_p - 5.9f)) : 0.f;
                            za[p] = zf + zr;
                            pa[p] = (zf - zr) / (za[p] + 1e-6f);
                        }
                        double win24 = 0.0;
                        for (int p = 0; p < W; ++p) {
                            float op = 0.f;
                            if (za[p] > 0.f) {
                                float wz = za[p];
                                for (int k = 1; k <= 3; ++k) wz += gw[k] * (((p-k>=0)?za[p-k]:0.f) + ((p+k<W)?za[p+k]:0.f));
                                op = za[p] / (1.f + wz);
                            }
                            oa[p] = op;
                            win24 += (double)op;
                            if (p >= 24) win24 -= (double)oa[p - 24];
                            if ((float)win24 > m24) m24 = (float)win24;
                            if (op > 0.f) {
                                rs += op;
                                float cw = pc_w[p];
                                b_core += cw * op;
                                b_flk  += (1.f - cw) * op;
                                cent_pol += op * pa[p] * cent_sign[p];
                                prl_rl[p] += op;
                                for (int z = 0; z < 8; ++z) { float v = pz[p][z] * op; zo[z] += v; zt_t[bi][z] += v; }
                            }
                        }
                        if (want_X) {
                            int lp[240], nl = 0; float lv[240], lpl[240];
                            for (int p = 0; p < W; ++p) {
                                if (oa[p] > 0.11f && oa[p] >= ((p>0)?oa[p-1]:0.f) && oa[p] >= ((p+1<W)?oa[p+1]:0.f)) {
                                    lp[nl] = p; lv[nl] = oa[p]; lpl[nl] = pa[p]; nl++;
                                }
                            }
                            for (int a = 0; a < nl; ++a) {
                                for (int b = a + 1; b < nl; ++b) {
                                    int d = lp[b] - lp[a];
                                    if (d >= 4 && d <= 7) ctd += lv[a] * lv[b];
                                    if (d >= 5 && d <= 36) tor += lv[a] * lv[b] * lpl[a] * lpl[b];
                                }
                            }
                            if (m < np) {
                                int nkc = std::min(nl, 128);
                                npk_v[bi * 44 + m] = nkc;
                                int16_t* dst_p = pkp_v.data() + (bi * 44 + m) * 128;
                                float*   dst_v = pkv_v.data() + (bi * 44 + m) * 128;
                                for (int k = 0; k < nkc; ++k) { dst_p[k] = (int16_t)lp[k]; dst_v[k] = lv[k]; }
                            }
                        }
                    }
                    dtf_t[bi] += tanhf(rs + 0.25f * olo_c);
                    ttf_t[bi] += rs;
                    rt_t[bi][rl] += rs;
                    if (want_Z) {
                        float v0 = b_core + 0.30f * olo_c, v1 = b_flk + 0.20f * olo_f;
                        if (v0 > 0.f) rz[m] = log1pf(v0);
                        if (v1 > 0.f) rz[M + m] = log1pf(v1);
                        if (m24 > 0.f) rz[2*M + m] = log1pf(m24);
                        rz[3*M + m] = (mxe < -5.f) ? -5.f : mxe * 0.2f;
                        if (m < 64 && (olo_c > 0.f || b_core > 0.f)) rz[4*M + m] = log1pf(olo_c) - log1pf(b_core);
                    }
                    if (want_X) {
                        if (rl == 0) cad_t[bi] += zo[0] + zo[1] + zo[2];
                        else if (rl == 1) cah_t[bi] += zo[0] + zo[1] + zo[2];
                        int bi_x = o_p + m * 15;
                        if (ah) {
                            for (int z = 0; z < 8; ++z) if (zo[z] > 0.f) r[bi_x + z] = log1pf(zo[z]);
                            if (m24 > 0.f) r[bi_x + 10] = log1pf(m24);
                            if (rs > 0.8f) r[bi_x + 11] = log1pf(rs - 0.8f);
                            r[bi_x + 12] = tor;
                            if (ctd > 0.f) r[bi_x + 13] = log1pf(ctd);
                            r[bi_x + 14] = cent_pol;
                        }
                        float olo_t = olo_c + 0.5f * olo_f;
                        if (olo_t > 0.f) r[bi_x + 8] = log1pf(olo_t);
                        r[bi_x + 9] = (mxe < -5.f) ? -5.f : mxe * 0.2f;
                    }
                }
            }

            for (int bi = 0; bi < blk; ++bi) {
                int i = i0 + bi;
                float* r  = want_X ? (out_X + (size_t)i * D_X) : nullptr;
                float* rz = want_Z ? (out_Z + (size_t)i * D_Z) : nullptr;
                const uint8_t* sf = seq + (size_t)i * L;
                const uint8_t* sr = rc  + (size_t)i * L;
                const float* prl0 = prl_v.data() + (bi * 5 + 0) * 240;
                const float* prl1 = prl_v.data() + (bi * 5 + 1) * 240;
                const float* prl2 = prl_v.data() + (bi * 5 + 2) * 240;
                const float* prl3 = prl_v.data() + (bi * 5 + 3) * 240;
                const float* prl4 = prl_v.data() + (bi * 5 + 4) * 240;
                const float* zt = zt_t[bi];
                const float* rt = rt_t[bi];
                float dtf = dtf_t[bi], ttf = ttf_t[bi], cad = cad_t[bi], cah = cah_t[bi];
                const int* npk = npk_v.data() + bi * 44;
                const int16_t* pkp_b = pkp_v.data() + bi * 44 * 128;
                const float*   pkv_b = pkv_v.data() + bi * 44 * 128;

                int mac = 0, maf = 0, mgc = 0, cc = 0, cf = 0, cg = 0, p4c = 0, p8c = 0, p4f = 0, tda = 0, vk = 0, k3[64] = {0};
                int gfc = 0, gff = 0, gr4 = 0, gtc = 0, gtf = 0, opac = 0, opaf = 0, pas_cnt = 0, pas_cstf = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = sf[p];
                    bool ic = (p >= 78 && p <= 170);
                    if (b == 0 || b == 3) {
                        cg = 0;
                        if (ic) { if (++cc > mac) mac = cc; cf = 0; }
                        else    { if (++cf > maf) maf = cf; cc = 0; }
                    } else if (b == 1 || b == 2) {
                        cc = cf = 0;
                        if (++cg > mgc) mgc = cg;
                    } else cc = cf = cg = 0;

                    if (p >= 3 && (b | sf[p-1] | sf[p-2] | sf[p-3]) <= 3) {
                        bool a4 = (b==0||b==3)&&(sf[p-1]==0||sf[p-1]==3)&&(sf[p-2]==0||sf[p-2]==3)&&(sf[p-3]==0||sf[p-3]==3);
                        if (b == sf[p-1] && b == sf[p-2] && b == sf[p-3] && (b == 0 || b == 3)) {
                            if (fabsf(p - 125.5f) <= 46.f) p4c++; else p4f++;
                        }
                        if (a4 && b == sf[p-2] && sf[p-1] == sf[p-3] && b != sf[p-1]) tda++;
                    }
                    if (p >= 7 && (b == 0 || b == 3)) {
                        bool sm = true;
                        for (int u = 1; u <= 7; ++u) if (sf[p-u] != b) sm = false;
                        if (sm && fabsf(p - 127.5f) <= 48.f) p8c++;
                    }
                    if (p >= 2 && (b | sf[p-1] | sf[p-2]) <= 3) {
                        k3[(sf[p-2]<<4)|(sf[p-1]<<2)|b]++;
                        vk++;
                    }
                }
                for (int st = 0; st < 2; ++st) {
                    const uint8_t* s = st ? sr : sf;
                    for (int p = 0; p <= L - 5; ++p) {
                        uint8_t a=s[p], b=s[p+1], c=s[p+2], d=s[p+3], e=s[p+4];
                        if ((a|b|c|d|e) <= 3) {
                            if ((a==0||a==2)&&(b==0||b==2)&&(c==0||c==2)&&(d==0||d==2)&&(e==0||e==2)) {
                                int g = (a==2)+(b==2)+(c==2)+(d==2)+(e==2);
                                if (g >= 2 && g <= 4) { if (fabsf(p - 122.f) <= 50.f) gfc++; else gff++; }
                            }
                            if (a==2 && b==2 && c==2 && d==2) gr4++;
                        }
                        if (p <= L - 6 && (a|b|c|d|e|s[p+5]) <= 3) {
                            uint8_t f6 = s[p+5];
                            if (((a==2&&b==3)||(a==3&&b==2)) && c==a && d==b && e==a && f6==b) {
                                if (fabsf(p - 121.5f) <= 52.f) gtc++; else gtf++;
                            }
                            int tri1 = (a<<4)|(b<<2)|c, tri2 = (d<<4)|(e<<2)|f6;
                            if (tri1 == tri2 && (tri1 == 18 || tri1 == 9 || tri1 == 36)) {
                                if (fabsf(p - 121.5f) <= 52.f) opac++; else opaf++;
                            }
                            if (a==0 && (b==0||b==3) && c==3 && d==0 && e==0 && f6==0) {
                                pas_cnt++;
                                int gt_dn = 0, n_dn = 0;
                                for (int q = p + 6; q < std::min(L, p + 34); ++q) {
                                    if (s[q] <= 3) { n_dn++; if (s[q] == 2 || s[q] == 3) gt_dn++; }
                                }
                                if (n_dn >= 10 && gt_dn * 10 >= n_dn * 6) pas_cstf++;
                            }
                        }
                    }
                }
                float ent = 0.f;
                if (vk > 0) for (int c = 0; c < 64; ++c) if (k3[c] > 0) { float pr = (float)k3[c]/vk; ent -= pr * logf(pr); }

                double cd = 0.0, ch = 0.0, crd = 0.0, crh = 0.0, qd_d = 0.0, qh_d = 0.0;
                for (int p = 0; p < W; ++p) {
                    cd += (double)prl0[p] + 0.5*(double)prl2[p]; ch += (double)prl1[p] + 0.5*(double)prl2[p];
                    crd += (double)prl3[p]; crh += (double)prl4[p];
                    if (p >= 25) {
                        cd -= (double)prl0[p-25] + 0.5*(double)prl2[p-25]; ch -= (double)prl1[p-25] + 0.5*(double)prl2[p-25];
                        crd -= (double)prl3[p-25]; crh -= (double)prl4[p-25];
                    }
                    if (p >= 24) { qd_d += cd * crd; qh_d += ch * crh; }
                }
                float qd = (float)std::max(0.0, qd_d), qh = (float)std::max(0.0, qh_d);

                if (want_Z) {
                    int o = 4 * M + 64;
                    float a1, b1, c1, d1, e1, f1;
                    pool3(prl0, W, a1, b1, c1);
                    pool3(prl1, W, d1, e1, f1);
                    for (int z = 0; z < 8; ++z) rz[o + z] = log1pf(zt[z]);
                    rz[o+8]  = log1pf(rt[0]); rz[o+9]  = log1pf(rt[1]); rz[o+10] = log1pf(rt[2]); rz[o+11] = log1pf(rt[3]+rt[4]);
                    rz[o+12] = log1pf(a1); rz[o+13] = log1pf(b1); rz[o+14] = log1pf(c1);
                    rz[o+15] = log1pf(d1); rz[o+16] = log1pf(e1); rz[o+17] = log1pf(f1);
                    rz[o+18] = log1pf(qd); rz[o+19] = log1pf(qh);
                    rz[o+20] = log1pf(dtf); rz[o+21] = dtf / (ttf + 0.5f);
                    int gc1=0, n1=0, gc2=0, n2=0, cp=0, nd2=0;
                    for (int st = 0; st < 2; ++st) {
                        const uint8_t* s = st ? sr : sf;
                        for (int p = 0; p < L; ++p) {
                            if (s[p] <= 3) {
                                float u = fabsf((float)p - 124.f);
                                if (u <= 36.f) { n1++; if (s[p]==1||s[p]==2) gc1++; }
                                else if (u >= 75.f) { n2++; if (s[p]==1||s[p]==2) gc2++; }
                            }
                            if (p + 1 < L && (s[p]|s[p+1]) <= 3) { nd2++; if (s[p]==1 && s[p+1]==2) cp++; }
                        }
                    }
                    float fc = (float)gc1 / std::max(n1, 1), ff = (float)gc2 / std::max(n2, 1), fg = 0.5f*(fc+ff);
                    float gt = (float)(gfc + gff);
            rz[o+22] = fc; rz[o+23] = ff; rz[o+24] = ((float)cp / std::max(nd2, 1)) / (fg*fg + 0.02f);
            rz[o+25] = mac / 15.f; rz[o+26] = maf / 15.f; rz[o+27] = log1pf(p4c); rz[o+28] = log1pf(p8c);
            rz[o+29] = gfc / (gfc + 10.f); rz[o+30] = gt / (gt + 16.f);
            rz[o+31] = log1pf(gtc); rz[o+32] = log1pf(gtf);
            rz[o+33] = log1pf(opac); rz[o+34] = log1pf(opaf);
            rz[o+35] = log1pf(pas_cnt); rz[o+36] = log1pf(pas_cstf);
            rz[o+37] = log1pf(gr4); rz[o+38] = ent; rz[o+39] = mgc / 15.f;
        }

        if (!want_X) continue;

        r[0]  = mac / 15.f; r[1] = maf / 15.f; r[2] = mgc / 15.f;
        r[3]  = log1pf(p4c); r[4] = log1pf(p8c); r[5] = log1pf(p4f); r[6] = log1pf(tda);
        r[7]  = log1pf(gfc); r[8] = gfc / (gfc + 6.f); r[9] = gfc / (gfc + 18.f);
        r[10] = log1pf(gff); r[11] = gff / (gff + 12.f);
        r[12] = log1pf(gtc); r[13] = log1pf(gtf);
        r[14] = log1pf(opac); r[15] = log1pf(opaf);
        r[16] = log1pf(pas_cnt); r[17] = log1pf(pas_cstf);
        r[18] = log1pf(gr4); r[19] = ent;
        r[20] = (gfc > 0 && gtc > 0) ? log1pf(gfc * gtc) : 0.f;
        r[21] = (opac > 0) ? log1pf(opac * mgc) : 0.f;
        r[22] = std::max(0.f, mac - 8.f) / 10.f;

        for (int st = 0; st < 2; ++st) {
            const uint8_t* s = st ? sr : sf;
            for (int p = 0; p < L; ++p) {
                if (s[p] == 1 || s[p] == 2) for (int z = 0; z < 8; ++z) r[24 + z] += bz[p][z];
            }
            for (int p = 0; p < L - 1; ++p) {
                uint8_t u = s[p], v = s[p+1];
                if ((u | v) > 3) continue;
                int d2 = (u << 2) | v;
                if (d2 == 6)  for (int z = 0; z < 8; ++z) r[32 + z] += dz[p][z];
                if ((u==0||u==3) && (v==0||v==3)) for (int z = 0; z < 8; ++z) r[40 + z] += dz[p][z];
                if (d2 == 12) for (int z = 0; z < 8; ++z) r[48 + z] += dz[p][z];
                if (d2 == 9)  for (int z = 0; z < 8; ++z) r[56 + z] += dz[p][z];
                float rd = fabsf((float)p + 0.5f - 124.f);
                int rg = (rd < 34.f) ? 0 : ((rd < 78.f) ? 1 : 2);
                r[64 + rg*16 + d2] += (rg == 0) ? (0.5f / 68.f) : ((rg == 1) ? (0.5f / 88.f) : (0.5f / 92.f));
            }
        }
        for (int z = 0; z < 8; ++z) {
            r[24 + z] /= std::max(znb[z], 1.f);
            r[32 + z] /= std::max(znd[z], 1.f);
            r[40 + z] /= std::max(znd[z], 1.f);
            r[48 + z] /= std::max(znd[z], 1.f);
            r[56 + z] /= std::max(znd[z], 1.f);
        }
        float gcc = 0.5f*(r[24]+r[25]), cpc = 0.5f*(r[32]+r[33]), gcg = 0.f, cpg = 0.f;
        for (int z = 0; z < 8; ++z) { gcg += r[24+z]*0.125f; cpg += r[32+z]*0.125f; }
        r[112] = cpc / (gcc*gcc + 0.02f);
        r[113] = cpg / (gcg*gcg + 0.02f);
        r[114] = r[24] - r[27];
        r[115] = r[29] - r[26];
        for (int u = 0; u < 5; ++u) {
            float a1, b1, c1;
            pool3(prl_v.data() + (bi * 5 + u) * 240, W, a1, b1, c1);
            r[116 + u*3] = log1pf(a1);
            r[117 + u*3] = log1pf(b1);
            r[118 + u*3] = log1pf(c1);
        }
        float dzc = std::max(0.f, r[0] - 0.65f);
        r[131] = log1pf(qd); r[132] = log1pf(qh);
        r[133] = log1pf(cad * dzc); r[134] = log1pf(cah * dzc);
        r[135] = log1pf(dtf); r[136] = dtf / (ttf + 0.5f);
        r[137] = log1pf(rt[0] + rt[2]); r[138] = log1pf(rt[1] + rt[2]); r[139] = log1pf(rt[3] + rt[4]);

        int pp = 0, pd = 0, ph = 0;
        float hps = 0.f, het_d = 0.f, his = 0.f, h_anti = 0.f;
        for (int a = 0; a < np; ++a) {
            if (npk[a] == 0) {
                pp += (np - a);
                if (a < nd) pd += (nd - a);
                if (a < nh) ph += (nh - a);
                continue;
            }
            const int16_t* pa_p = pkp_b + a * 128;
            const float*   pa_v = pkv_b + a * 128;
            for (int b = a; b < np; ++b) {
                if (npk[b] == 0) {
                    pp++;
                    if (a < nd && b < nd) pd++;
                    if (a < nh && b < nh) ph++;
                    continue;
                }
                const int16_t* pb_p = pkp_b + b * 128;
                const float*   pb_v = pkv_b + b * 128;
                float sp = 0.f, sd = 0.f, vc = 0.f, vs = 0.f;
                for (int ia = 0; ia < npk[a]; ++ia) {
                    for (int ib = (a == b ? ia + 1 : 0); ib < npk[b]; ++ib) {
                        int d = abs((int)pa_p[ia] - (int)pb_p[ib]);
                        if (d < 5) continue;
                        float pr = pa_v[ia] * pb_v[ib];
                        if (d <= 28) sp += pr;
                        else if (d <= 130) sd += pr;
                        if (a < nh && b < nh && d >= 6 && d <= 46) {
                            vc += pr * hc[d];
                            vs += pr * hs[d];
                        }
                    }
                }
                if (sp > 0.f) r[o_x + pp] = log1pf(sp);
                pp++;
                if (a != b) { hps += sp; het_d += sd; }
                if (a < nd && b < nd) { if (sd > 0.f) r[o_d + pd] = log1pf(sd); pd++; }
                if (a < nh && b < nh) {
                    r[o_c + ph] = vc;
                    r[o_s + ph] = vs;
                    if (vc > 0.f) his += vc; else h_anti += -vc;
                    ph++;
                }
            }
        }
        if (hps > 0.f) r[o_g + 0] = log1pf(hps);
        if (het_d > 0.f) r[o_g + 1] = log1pf(het_d);
        if (his > 0.f) r[o_g + 2] = log1pf(his);
        if (h_anti > 0.f) r[o_g + 3] = log1pf(h_anti);

        int16_t ls[256];
        for (int st = 0; st < 2; ++st) {
            std::fill(ls, ls + 256, -10);
            const uint8_t* s = st ? sr : sf;
            uint32_t c = 0, gs[8]; int vr = 0, of[8];
            for (int p = 0; p < L; ++p) {
                if (s[p] > 3) { vr = 0; c = 0; continue; }
                c = ((c << 2) | s[p]) & 0xFFFFFu; vr++;
                if (vr >= 5) {
                    uint32_t c5 = c & 0x3FFu;
                    float dm = (p - ls[c5 & 255] < 4) ? (at5[c5] ? 0.18f : 0.82f) : 1.f;
                    ls[c5 & 255] = p;
                    r[o5 + m5[c5]] += dm * wb_odd[p - 2];
                    if (vr >= 6) {
                        uint32_t c6v = c & 0xFFFu;
                        r[o6 + m6[c6v]] += dm * wb_even[p - 3];
                        int iz = s6z[c6v];
                        if (iz >= 0) {
                            r[oz + iz]       += dm * ws[p - 5];
                            r[oz + k6z + iz] += dm * wt[p - 5];
                        }
                    }
                    if (vr >= 7) { int j = s7[c & 0x3FFFu]; if (j >= 0) r[o7 + j] += dm * wb_odd[p - 3]; }
                    if (vr >= 8) { int j = s8[c & 0xFFFFu]; if (j >= 0) r[o8 + j] += dm * wb_even[p - 4]; }
                    int m = gkm_ls(c, vr, gs, of);
                    for (int k = 0; k < m; ++k) { int j = sg[gs[k]]; if (j >= 0) r[og + j] += wb_odd[p - of[k]]; }
                }
            }
        }
        for (int d = o5; d < D_X; ++d) if (r[d] > 0.f) r[d] = log1pf(r[d]);
            }
        }
    }
}

// --- 1C. Engine 2 + Engine 3 + Engine 7 C++ Kernels ---
extern "C" void extract_dense_blockA(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const int32_t* m4, const int32_t* m5, const int32_t* m6,
    float* out, int D
) {
    int z4_0[256], z4_1[256], z5_0[256], z5_1[256], z6_0[256], z6_1[256];
    float w4_0[256], w4_1[256], w5_0[256], w5_1[256], w6_0[256], w6_1[256];
    for (int p = 0; p < L; ++p) {
        rzones4(fabsf((p - 1.5f) - 124.f), z4_0[p], w4_0[p], z4_1[p], w4_1[p]);
        rzones4(fabsf((p - 2.0f) - 124.f), z5_0[p], w5_0[p], z5_1[p], w5_1[p]);
        rzones4(fabsf((p - 2.5f) - 124.f), z6_0[p], w6_0[p], z6_1[p], w6_1[p]);
    }
    #pragma omp parallel
    {
        int touched[2400];
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            float* r = out + (size_t)i * D;
            memset(r, 0, sizeof(float) * D);
            int nt = 0;
            auto add_f = [&](int idx, float val) {
                if (val <= 0.f) return;
                if (r[idx] == 0.f) touched[nt++] = idx;
                r[idx] += val;
            };
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = (st ? rc : seq) + (size_t)i * L;
                uint32_t c = 0; int vr = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = s[p];
                    if (b > 3) { vr = 0; c = 0; continue; }
                    c = ((c << 2) | b) & 0xFFFu;
                    vr++;
                    if (vr >= 4) { int b4 = m4[c & 0xFFu]*4; add_f(b4+z4_0[p], w4_0[p]); add_f(b4+z4_1[p], w4_1[p]); }
                    if (vr >= 5) { int b5 = 544 + m5[c & 0x3FFu]*4; add_f(b5+z5_0[p], w5_0[p]); add_f(b5+z5_1[p], w5_1[p]); }
                    if (vr >= 6) { int b6 = 2592 + m6[c & 0xFFFu]*4; add_f(b6+z6_0[p], w6_0[p]); add_f(b6+z6_1[p], w6_1[p]); }
                }
            }
            for (int k = 0; k < nt; ++k) { int idx = touched[k]; r[idx] = log1pf(r[idx]); }
        }
    }
}

extern "C" void screen_full_spectrum(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* y4,
    const uint32_t* pext_masks, const int32_t* mask_span, int n_masks,
    const int32_t* gkm_canon, int n_gkm,
    const int32_t* m7, int n7, const int32_t* m8, int n8, const int32_t* m9, int n9,
    float* out_gkm, float* out_7, float* out_8, float* out_9
) {
    float wp2[512];
    for (int p2 = 0; p2 <= 2*(L-1); ++p2) wp2[p2] = bimod_e2(fabsf(0.5f * p2 - 124.f));

    #pragma omp parallel
    {
        float* lg = new float[5 * (size_t)n_gkm]();
        float* l7 = new float[5 * (size_t)n7]();
        float* l8 = new float[5 * (size_t)n8]();
        float* l9 = new float[5 * (size_t)n9]();

        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            float v0 = y4[i*4+0], v1 = y4[i*4+1], v2 = y4[i*4+2], v3 = y4[i*4+3];
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = (st ? rc : seq) + (size_t)i * L;
                uint32_t c = 0; int vr = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = s[p];
                    if (b > 3) { vr = 0; c = 0; continue; }
                    c = ((c << 2) | b) & 0xFFFFFu;
                    vr++;
                    if (vr >= 7) { int j7 = m7[c & 0x3FFFu]; float w = wp2[2*p-6]; l7[j7]+=w; l7[n7+j7]+=w*v0; l7[2*n7+j7]+=w*v1; l7[3*n7+j7]+=w*v2; l7[4*n7+j7]+=w*v3; }
                    if (vr >= 8) { int j8 = m8[c & 0xFFFFu]; float w = wp2[2*p-7]; l8[j8]+=w; l8[n8+j8]+=w*v0; l8[2*n8+j8]+=w*v1; l8[3*n8+j8]+=w*v2; l8[4*n8+j8]+=w*v3; }
                    if (vr >= 9) { int j9 = m9[c & 0x3FFFFu]; float w = wp2[2*p-8]; l9[j9]+=w; l9[n9+j9]+=w*v0; l9[2*n9+j9]+=w*v1; l9[3*n9+j9]+=w*v2; l9[4*n9+j9]+=w*v3; }
                    for (int m = 0; m < n_masks; ++m) {
                        int spn = mask_span[m];
                        if (vr >= spn) {
                            uint32_t k6 = _pext_u32(c, pext_masks[m]);
                            int jg = gkm_canon[(m << 12) | k6];
                            float w = wp2[2*p - (spn - 1)];
                            lg[jg]+=w; lg[n_gkm+jg]+=w*v0; lg[2*n_gkm+jg]+=w*v1; lg[3*n_gkm+jg]+=w*v2; lg[4*n_gkm+jg]+=w*v3;
                        }
                    }
                }
            }
        }
        #pragma omp critical
        {
            for (size_t k = 0; k < 5 * (size_t)n_gkm; ++k) out_gkm[k] += lg[k];
            for (size_t k = 0; k < 5 * (size_t)n7; ++k) out_7[k] += l7[k];
            for (size_t k = 0; k < 5 * (size_t)n8; ++k) out_8[k] += l8[k];
            for (size_t k = 0; k < 5 * (size_t)n9; ++k) out_9[k] += l9[k];
        }
        delete[] lg; delete[] l7; delete[] l8; delete[] l9;
    }
}

extern "C" void extract_dense_blockB(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const int32_t* s7, int k7, const int32_t* s8, int k8, const int32_t* s9, int k9,
    const uint32_t* pext_masks, const int32_t* mask_span, int n_masks, const int32_t* sgkm, int kgkm,
    float* out, int D
) {
    const int o7 = 0, o8 = 2*k7, o9 = o8 + 2*k8, og = o9 + 2*k9;
    float wc2[512];
    for (int p2 = 0; p2 <= 2*(L-1); ++p2) {
        float r = fabsf(0.5f * p2 - 124.f);
        wc2[p2] = std::max(0.f, std::min(1.f, (72.f - r) / 48.f));
    }
    #pragma omp parallel
    {
        int touched[4500];
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            float* r = out + (size_t)i * D;
            memset(r, 0, sizeof(float) * D);
            int nt = 0;
            auto add_f = [&](int idx, float val) {
                if (val <= 1e-6f) return;
                if (r[idx] == 0.f) touched[nt++] = idx;
                r[idx] += val;
            };
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = (st ? rc : seq) + (size_t)i * L;
                uint32_t c = 0; int vr = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = s[p];
                    if (b > 3) { vr = 0; c = 0; continue; }
                    c = ((c << 2) | b) & 0xFFFFFu;
                    vr++;
                    if (vr >= 7) { int j7 = s7[c & 0x3FFFu]; if (j7 >= 0) { float w = wc2[2*p-6]; add_f(o7+j7*2, w); add_f(o7+j7*2+1, 1.f-w); } }
                    if (vr >= 8) { int j8 = s8[c & 0xFFFFu]; if (j8 >= 0) { float w = wc2[2*p-7]; add_f(o8+j8*2, w); add_f(o8+j8*2+1, 1.f-w); } }
                    if (vr >= 9) { int j9 = s9[c & 0x3FFFFu]; if (j9 >= 0) { float w = wc2[2*p-8]; add_f(o9+j9*2, w); add_f(o9+j9*2+1, 1.f-w); } }
                    for (int m = 0; m < n_masks; ++m) {
                        int spn = mask_span[m];
                        if (vr >= spn) {
                            uint32_t k6 = _pext_u32(c, pext_masks[m]);
                            int jg = sgkm[(m << 12) | k6];
                            if (jg >= 0) {
                                float w = wc2[2*p - (spn - 1)];
                                add_f(og + jg*2, w); add_f(og + jg*2 + 1, 1.f - w);
                            }
                        }
                    }
                }
            }
            for (int k = 0; k < nt; ++k) { int idx = touched[k]; r[idx] = log1pf(r[idx]); }
        }
    }
}

extern "C" void extract_cholesky_field_and_15win(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const int32_t* m4, const int32_t* m5, const int32_t* m6,
    const int32_t* s7, int k7, const int32_t* s8, int k8, const int32_t* s9, int k9,
    const uint32_t* pext_masks, const int32_t* mask_span, int n_masks, const int32_t* sgkm, int kgkm,
    const float* WA, const float* WB,
    const float* lL, const float* lM256, const float* lR, const int32_t* roles, int M_top,
    float* out_field, int D_field,
    float* out_win15,
    const float* bA, const float* bB, float* out_pA, float* out_pB
) {
    const int C = 10;
    const int o7 = 0, o8 = 2*k7, o9 = o8 + 2*k8, og = o9 + 2*k9;
    const int D_B = 2 * (k7 + k8 + k9 + kgkm);
    const bool want_pAB = (out_pA != nullptr && out_pB != nullptr);
    int z4_0[256], z4_1[256], z5_0[256], z5_1[256], z6_0[256], z6_1[256];
    float w4_0[256], w4_1[256], w5_0[256], w5_1[256], w6_0[256], w6_1[256], wc2[512];

    for (int p = 0; p < L; ++p) {
        rzones4(fabsf((p - 1.5f) - 124.f), z4_0[p], w4_0[p], z4_1[p], w4_1[p]);
        rzones4(fabsf((p - 2.0f) - 124.f), z5_0[p], w5_0[p], z5_1[p], w5_1[p]);
        rzones4(fabsf((p - 2.5f) - 124.f), z6_0[p], w6_0[p], z6_1[p], w6_1[p]);
    }
    for (int p2 = 0; p2 <= 2*(L-1); ++p2) {
        float r = fabsf(0.5f * p2 - 124.f);
        wc2[p2] = std::max(0.f, std::min(1.f, (72.f - r) / 48.f));
    }
    float hc[48], hs[48];
    for (int d = 0; d < 48; ++d) {
        float e = expf(-d / 26.f);
        hc[d] = e * cosf(6.2831853f * d / 10.5f);
        hs[d] = e * sinf(6.2831853f * d / 10.5f);
    }
    const float gw[4] = {1.f, 0.85f, 0.60f, 0.30f};
    const int W_pwm = L - 11;

    #pragma omp parallel
    {
        std::vector<float> rA(want_pAB ? 10912 : 1, 0.f);
        std::vector<float> rB(want_pAB ? D_B : 1, 0.f);
        int tA[2400], tB[2400];

        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            const uint8_t* sf = seq + (size_t)i * L;
            const uint8_t* sr = rc  + (size_t)i * L;

            float E_st[2][256][10];
            memset(E_st, 0, sizeof(E_st));
            int ntA = 0, ntB = 0;

            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = st ? sr : sf;
                uint32_t c = 0; int vr = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = s[p];
                    if (b > 3) { vr = 0; c = 0; continue; }
                    c = ((c << 2) | b) & 0xFFFFFu;
                    vr++;
                    auto accum_A = [&](int end_p, int spn, int idxA, float scale) {
                        if (scale <= 0.f) return;
                        if (want_pAB) { if (rA[idxA] == 0.f) tA[ntA++] = idxA; rA[idxA] += scale; }
                        int p2 = 2 * end_p - (spn - 1);
                        int c1 = p2 >> 1, c2 = (p2 + 1) >> 1;
                        int q1 = st ? (L - 1 - c1) : c1;
                        int q2 = st ? (L - 1 - c2) : c2;
                        float hsc = 0.5f * scale;
                        const float* wvec = WA + (size_t)idxA * C;
                        for (int ch = 0; ch < C; ++ch) { float v = hsc * wvec[ch]; E_st[st][q1][ch] += v; E_st[st][q2][ch] += v; }
                    };
                    auto accum_B = [&](int end_p, int spn, int idxB, float scale) {
                        if (scale <= 0.f) return;
                        if (want_pAB) { if (rB[idxB] == 0.f) tB[ntB++] = idxB; rB[idxB] += scale; }
                        int p2 = 2 * end_p - (spn - 1);
                        int c1 = p2 >> 1, c2 = (p2 + 1) >> 1;
                        int q1 = st ? (L - 1 - c1) : c1;
                        int q2 = st ? (L - 1 - c2) : c2;
                        float hsc = 0.5f * scale;
                        const float* wvec = WB + (size_t)idxB * C;
                        for (int ch = 0; ch < C; ++ch) { float v = hsc * wvec[ch]; E_st[st][q1][ch] += v; E_st[st][q2][ch] += v; }
                    };
                    if (vr >= 4) { int b4 = m4[c&0xFFu]*4; accum_A(p,4,b4+z4_0[p],w4_0[p]); accum_A(p,4,b4+z4_1[p],w4_1[p]); }
                    if (vr >= 5) { int b5 = 544+m5[c&0x3FFu]*4; accum_A(p,5,b5+z5_0[p],w5_0[p]); accum_A(p,5,b5+z5_1[p],w5_1[p]); }
                    if (vr >= 6) { int b6 = 2592+m6[c&0xFFFu]*4; accum_A(p,6,b6+z6_0[p],w6_0[p]); accum_A(p,6,b6+z6_1[p],w6_1[p]); }
                    if (vr >= 7) { int j7 = s7[c&0x3FFFu]; if(j7>=0){float w=wc2[2*p-6]; accum_B(p,7,o7+j7*2,w); accum_B(p,7,o7+j7*2+1,1.f-w);} }
                    if (vr >= 8) { int j8 = s8[c&0xFFFFu]; if(j8>=0){float w=wc2[2*p-7]; accum_B(p,8,o8+j8*2,w); accum_B(p,8,o8+j8*2+1,1.f-w);} }
                    if (vr >= 9) { int j9 = s9[c&0x3FFFFu]; if(j9>=0){float w=wc2[2*p-8]; accum_B(p,9,o9+j9*2,w); accum_B(p,9,o9+j9*2+1,1.f-w);} }
                    for (int m = 0; m < n_masks; ++m) {
                        int spn = mask_span[m];
                        if (vr >= spn) {
                            uint32_t k6 = _pext_u32(c, pext_masks[m]);
                            int jg = sgkm[(m << 12) | k6];
                            if (jg >= 0) {
                                float w = wc2[2*p - (spn - 1)];
                                accum_B(p, spn, og + jg*2, w);
                                accum_B(p, spn, og + jg*2 + 1, 1.f - w);
                            }
                        }
                    }
                }
            }
            if (want_pAB) {
                float* pa = out_pA + (size_t)i * C;
                float* pb = out_pB + (size_t)i * C;
                for (int ch = 0; ch < C; ++ch) { pa[ch] = bA[ch]; pb[ch] = bB[ch]; }
                for (int t = 0; t < ntA; ++t) {
                    int idxA = tA[t]; float v = log1pf(rA[idxA]); rA[idxA] = 0.f;
                    const float* wv = WA + (size_t)idxA * C;
                    for (int ch = 0; ch < C; ++ch) pa[ch] += v * wv[ch];
                }
                for (int t = 0; t < ntB; ++t) {
                    int idxB = tB[t]; float v = log1pf(rB[idxB]); rB[idxB] = 0.f;
                    const float* wv = WB + (size_t)idxB * C;
                    for (int ch = 0; ch < C; ++ch) pb[ch] += v * wv[ch];
                }
            }
            float E[256][10];
            for (int p = 0; p < L; ++p) {
                for (int ch = 0; ch < C; ++ch) E[p][ch] = E_st[0][p][ch] + E_st[1][p][ch];
            }

            float* f = out_field + (size_t)i * D_field;
            int idx = 0;
            for (int ch = 0; ch < C; ++ch) {
                float ring_sum[8] = {0}, ring_pos[8] = {0}, ring_neg[8] = {0};
            float tot_abs = 0.f, tot_pos2 = 0.f;
            for (int p = 0; p <= L / 2; ++p) {
                int q = L - 1 - p;
                int rg = std::min(7, (int)(fabsf((float)p - 124.f) / 15.6f));
                if (p == q) {
                    float v = E[p][ch];
                    ring_sum[rg] += v;
                    if (v > 0.f) { ring_pos[rg] += v; tot_pos2 += v*v; } else ring_neg[rg] += -v;
                    tot_abs += fabsf(v);
                } else {
                    float vp = E[p][ch], vq = E[q][ch];
                    ring_sum[rg] += vp + vq;
                    float pp = (vp > 0.f ? vp : 0.f) + (vq > 0.f ? vq : 0.f);
                    float nn = (vp < 0.f ? -vp : 0.f) + (vq < 0.f ? -vq : 0.f);
                    ring_pos[rg] += pp; ring_neg[rg] += nn;
                    tot_pos2 += (vp > 0.f ? vp*vp : 0.f) + (vq > 0.f ? vq*vq : 0.f);
                    tot_abs += fabsf(vp) + fabsf(vq);
                }
            }
            for (int rg = 0; rg < 8; ++rg) { f[idx++] = ring_sum[rg]; f[idx++] = ring_pos[rg]; f[idx++] = ring_neg[rg]; }
            f[idx++] = sqrtf(tot_pos2);
            f[idx++] = tot_abs;

            const int ws[4] = {12, 24, 48, 84};
            for (int wi = 0; wi < 4; ++wi) {
                int W = ws[wi];
                float cur = 0.f, mx = -1e9f, mn = 1e9f, win[256];
                int nw = L - W + 1;
                for (int p = 0; p < L; ++p) {
                    cur += E[p][ch];
                    if (p >= W) cur -= E[p - W][ch];
                    if (p >= W - 1) {
                        win[p - (W - 1)] = cur;
                        if (cur > mx) mx = cur;
                        if (cur < mn) mn = cur;
                    }
                }
                float best_pair = mx, pref_mx = -1e9f, lse = 0.f, burst = 0.f;
                for (int q = 0; q < nw; ++q) {
                    if (q >= W && win[q - W] > pref_mx) pref_mx = win[q - W];
                    if (q >= W && pref_mx + win[q] > best_pair) best_pair = pref_mx + win[q];
                    lse += expf(std::min(10.f, std::max(-10.f, 2.5f * (win[q] - mx))));
                    if (win[q] > 0.f) burst += win[q] * win[q];
                }
                f[idx++] = mx; f[idx++] = mn; f[idx++] = best_pair - mx;
                f[idx++] = mx + 0.4f * logf(lse + 1e-6f); f[idx++] = log1pf(burst);
            }
        }
        float pos17[9][256] = {{0}}, neg17[9][256] = {{0}};
        for (int ch = 0; ch < 9; ++ch) {
            float cp = 0.f, cn = 0.f;
            for (int p = 0; p < L; ++p) {
                cp += std::max(0.f, E[p][ch]); cn += std::max(0.f, -E[p][ch]);
                if (p >= 17) { cp -= std::max(0.f, E[p-17][ch]); cn -= std::max(0.f, -E[p-17][ch]); }
                if (p >= 16) { pos17[ch][p-8] = cp; neg17[ch][p-8] = cn; }
            }
        }
        for (int a = 0; a < 9; ++a) {
            for (int b = a; b < 9; ++b) {
                float pp = 0.f, pn = 0.f;
                for (int p = 8; p <= L - 9; ++p) {
                    pp += pos17[a][p] * pos17[b][p];
                    pn += pos17[a][p] * neg17[b][p] + neg17[a][p] * pos17[b][p];
                }
                f[idx++] = log1pf(pp); f[idx++] = log1pf(pn);
            }
        }
        for (int a = 0; a < 4; ++a) {
            for (int b = a; b < 4; ++b) {
                float vc = 0.f, vs = 0.f;
                for (int p = 0; p < L; ++p) {
                    float ea = std::max(0.f, E[p][a]), eb = std::max(0.f, E[p][b]);
                    if (ea <= 1e-6f && eb <= 1e-6f) continue;
                    for (int d = 5; d < 46 && p + d < L; ++d) {
                        float prod = (a == b) ? (ea * std::max(0.f, E[p+d][a]))
                                              : 0.5f * (ea * std::max(0.f, E[p+d][b]) + eb * std::max(0.f, E[p+d][a]));
                        vc += prod * hc[d]; vs += prod * hs[d];
                    }
                }
                f[idx++] = vc; f[idx++] = vs;
            }
        }

        int16_t c6[2][250];
        int32_t lf[240], mf[240], rf[240], lr[240], mr[240], rr[240];
        for (int st = 0; st < 2; ++st) {
            for (int p = 0; p <= L - 6; ++p) c6[st][p] = -1;
            const uint8_t* s = st ? sr : sf;
            int c = 0, v = 0;
            for (int p = 0; p < L; ++p) {
                if (s[p] > 3) { v = 0; c = 0; }
                else { c = ((c << 2) | s[p]) & 0xFFF; if (++v >= 6) c6[st][p - 5] = c; }
            }
        }
        for (int p = 0; p < W_pwm; ++p) {
            int q = W_pwm - 1 - p;
            int a = c6[0][p], b = c6[0][p+6], c = c6[1][q], d = c6[1][q+6];
            if (a >= 0 && b >= 0 && c >= 0 && d >= 0) {
                lf[p] = a; rf[p] = b; mf[p] = ((a & 15) << 4) | (b >> 8);
                lr[p] = c; rr[p] = d; mr[p] = ((c & 15) << 4) | (d >> 8);
            } else {
                lf[p] = rf[p] = lr[p] = rr[p] = 4096;
                mf[p] = mr[p] = 256;
            }
        }

        float oa_comb[48][240];
        memset(oa_comb, 0, sizeof(oa_comb));
        float ef[240], er[240], za[240];
        for (int m = 0; m < M_top; ++m) {
            const float* tL = lL    + (size_t)m * 4097;
            const float* tM = lM256 + (size_t)m * 257;
            const float* tR = lR    + (size_t)m * 4097;
            bool ah = false;
            for (int p = 0; p < W_pwm; ++p) {
                ef[p] = tL[lf[p]] + tM[mf[p]] + tR[rf[p]];
                er[p] = tL[lr[p]] + tM[mr[p]] + tR[rr[p]];
                float em = std::max(ef[p], er[p]);
                if (em > 1.4f) oa_comb[m][p] = 0.30f / (1.f + fexp_fast(-0.95f * (em - 3.9f)));
                if (em > 2.9f) {
                    float zf = (ef[p] > 2.2f) ? fexp_fast(1.25f * (ef[p] - 5.9f)) : 0.f;
                    float zr = (er[p] > 2.2f) ? fexp_fast(1.25f * (er[p] - 5.9f)) : 0.f;
                    za[p] = zf + zr; ah = true;
                } else za[p] = 0.f;
            }
            if (ah) {
                for (int p = 0; p < W_pwm; ++p) {
                    if (za[p] > 0.f) {
                        float wz = za[p];
                        for (int k = 1; k <= 3; ++k) wz += gw[k] * (((p-k>=0)?za[p-k]:0.f) + ((p+k<W_pwm)?za[p+k]:0.f));
                        oa_comb[m][p] += za[p] / (1.f + wz);
                    }
                }
            }
        }

        float* U = out_win15 + (size_t)i * (15 * 80);
        memset(U, 0, sizeof(float) * 15 * 80);
        for (int w = 0; w < 15; ++w) {
            int s0 = 4 + 14 * w, e0 = s0 + 45;
            float* uw = U + w * 80;
            float pos_d = 0.f, neg_d = 0.f, pos_h = 0.f, neg_h = 0.f;
            float c15_d = 0.f, c15_h = 0.f, mx15_d = -1e9f, mx15_h = -1e9f;
            for (int p = s0; p < e0; ++p) {
                for (int ch = 0; ch < 10; ++ch) uw[ch] += E[p][ch];
                float ed = E[p][0], eh = E[p][1];
                if (ed > 0.f) pos_d += ed; else neg_d += -ed;
                if (eh > 0.f) pos_h += eh; else neg_h += -eh;
                c15_d += ed; c15_h += eh;
                if (p - s0 >= 15) { c15_d -= E[p - 15][0]; c15_h -= E[p - 15][1]; }
                if (p - s0 >= 14) {
                    if (c15_d > mx15_d) mx15_d = c15_d;
                    if (c15_h > mx15_h) mx15_h = c15_h;
                }
            }
            uw[10] = pos_d; uw[11] = neg_d; uw[12] = pos_h; uw[13] = neg_h; uw[14] = mx15_d; uw[15] = mx15_h;

            float r_sum[5] = {0}, dist_tf = 0.f;
            for (int m = 0; m < M_top; ++m) {
                float sm = 0.f;
                for (int p = s0; p <= e0 - 12; ++p) sm += oa_comb[m][p];
                uw[16 + m] = log1pf(sm);
                r_sum[roles[m]] += sm;
                dist_tf += tanhf(sm);
            }

            int gc = 0, nb = 0, cpg = 0, tpa = 0, nd2 = 0, at_run = 0, cur_at = 0, gaf = 0, gt_dec = 0, opa_dec = 0, pas = 0;
            for (int p = s0; p < e0; ++p) {
                uint8_t b = sf[p];
                if (b <= 3) {
                    nb++;
                    if (b == 1 || b == 2) { gc++; cur_at = 0; }
                    else { if (++cur_at > at_run) at_run = cur_at; }
                } else cur_at = 0;
                if (p + 1 < e0 && (sf[p] | sf[p+1]) <= 3) {
                    nd2++;
                    int d2 = (sf[p] << 2) | sf[p+1];
                    if (d2 == 6) cpg++;
                    if (d2 == 12) tpa++;
                }
            }
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = st ? sr : sf;
                int ws = st ? (L - e0) : s0, we = ws + 45;
                for (int p = ws; p <= we - 5; ++p) {
                    uint8_t a=s[p], b=s[p+1], c=s[p+2], d=s[p+3], e=s[p+4];
                    if ((a|b|c|d|e) <= 3 && (a==0||a==2)&&(b==0||b==2)&&(c==0||c==2)&&(d==0||d==2)&&(e==0||e==2)) {
                        int g = (a==2)+(b==2)+(c==2)+(d==2)+(e==2);
                        if (g >= 2 && g <= 4) gaf++;
                    }
                    if (p <= we - 6 && (a|b|c|d|e|s[p+5]) <= 3) {
                        uint8_t f6 = s[p+5];
                        if (((a==2&&b==3)||(a==3&&b==2)) && c==a && d==b && e==a && f6==b) gt_dec++;
                        int tri1 = (a<<4)|(b<<2)|c, tri2 = (d<<4)|(e<<2)|f6;
                        if (tri1 == tri2 && (tri1 == 18 || tri1 == 9 || tri1 == 36)) opa_dec++;
                        if (a==0 && (b==0||b==3) && c==3 && d==0 && e==0 && f6==0) pas++;
                    }
                }
            }
            float f_gc = (float)gc / std::max(nb, 1);
            float f_cpg = (float)cpg / std::max(nd2, 1);
            uw[64] = f_gc; uw[65] = f_cpg; uw[66] = f_cpg / (f_gc * f_gc + 0.02f);
            uw[67] = (float)tpa / std::max(nd2, 1); uw[68] = at_run / 12.f; uw[69] = gaf / (gaf + 6.f);
            uw[70] = log1pf(gt_dec); uw[71] = log1pf(opa_dec); uw[72] = log1pf(pas);
            uw[73] = log1pf(dist_tf); uw[74] = log1pf(r_sum[0]); uw[75] = log1pf(r_sum[1]);
            uw[76] = log1pf(r_sum[2]); uw[77] = log1pf(r_sum[3] + r_sum[4]);
            uw[78] = log1pf((r_sum[0] + r_sum[1] + r_sum[2]) * (r_sum[3] + r_sum[4]));
            uw[79] = log1pf(pos_d * neg_d + pos_h * neg_h);
        }
        }
    }
}

extern "C" void pool_15win_cpp(
    const float* Un, const float* d2, const float* cs,
    int B, float g1, float g2, const int32_t* sel_pair,
    float* out_X
) {
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        float psi[15][1062];
        for (int w = 0; w < 15; ++w) {
            const float* u_in = Un + ((size_t)b * 15 + w) * 80;
            const float* d_in = d2 + ((size_t)b * 15 + w) * 576;
            const float* c_in = cs + ((size_t)b * 15 + w) * 160;
            float* pw = psi[w];
            memcpy(pw, u_in, sizeof(float) * 80);
            for (int j = 0; j < 224; ++j) { float u = g1 * d_in[j];       pw[80 + j]  = 1.f / (1.f + u + 0.5f * u * u); }
            for (int j = 0; j < 192; ++j) { float u = g2 * d_in[224 + j]; pw[304 + j] = 1.f / (1.f + u + 0.5f * u * u); }
            for (int j = 0; j < 160; ++j) { float c = c_in[j];            pw[496 + j] = c * c * c + 0.75f * c * c; }
            float up[28];
            for (int a = 0; a < 28; ++a) up[a] = u_in[sel_pair[a]];
            int k = 656;
            for (int a = 0; a < 28; ++a) {
                float va = up[a];
                for (int c = a; c < 28; ++c) pw[k++] = va * up[c];
            }
        }
        float* ox = out_X + (size_t)b * 5966;
        for (int j = 0; j < 1062; ++j) {
            ox[j]        = 0.30f * (psi[6][j] + psi[8][j]) + 0.40f * psi[7][j];
            ox[1062 + j] = 0.25f * ((psi[4][j] + psi[10][j]) + (psi[5][j] + psi[9][j]));
            ox[2124 + j] = 0.25f * ((psi[2][j] + psi[12][j]) + (psi[3][j] + psi[11][j]));
            ox[3186 + j] = 0.25f * ((psi[0][j] + psi[14][j]) + (psi[1][j] + psi[13][j]));
            float mx = psi[0][j];
            for (int w = 1; w < 15; ++w) if (psi[w][j] > mx) mx = psi[w][j];
            ox[4248 + j] = mx;
        }
        for (int j = 0; j < 656; ++j) {
            float mL = psi[0][j], mR = psi[14][j];
            for (int w = 1; w < 7; ++w) {
                if (psi[w][j] > mL) mL = psi[w][j];
                if (psi[14 - w][j] > mR) mR = psi[14 - w][j];
            }
            ox[5310 + j] = std::min(mL, mR);
        }
    }
}

extern "C" void pool_15win_dot_cpp(
    const float* Un, const float* u_n2, const float* c_n2, const float* dot, const float* cs,
    int B, float g1, float g2, const int32_t* sel_pair,
    float* out_X
) {
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        float psi[15][1062];
        for (int w = 0; w < 15; ++w) {
            size_t bw = (size_t)b * 15 + w;
            const float* u_in = Un + bw * 80;
            const float* dot_in = dot + bw * 416;
            const float* c_in = cs + bw * 160;
            float un2 = u_n2[bw];
            float* pw = psi[w];
            memcpy(pw, u_in, sizeof(float) * 80);
            for (int j = 0; j < 224; ++j) { float d2 = std::max(0.f, un2 + c_n2[j] - 2.f * dot_in[j]); float u = g1 * d2; pw[80 + j] = 1.f / (1.f + u + 0.5f * u * u); }
            for (int j = 0; j < 192; ++j) { float d2 = std::max(0.f, un2 + c_n2[224 + j] - 2.f * dot_in[224 + j]); float u = g2 * d2; pw[304 + j] = 1.f / (1.f + u + 0.5f * u * u); }
            for (int j = 0; j < 160; ++j) { float c = c_in[j]; pw[496 + j] = c * c * c + 0.75f * c * c; }
            float up[28];
            for (int a = 0; a < 28; ++a) up[a] = u_in[sel_pair[a]];
            int k = 656;
            for (int a = 0; a < 28; ++a) {
                float va = up[a];
                for (int c = a; c < 28; ++c) pw[k++] = va * up[c];
            }
        }
        float* ox = out_X + (size_t)b * 5966;
        for (int j = 0; j < 1062; ++j) {
            ox[j]        = 0.30f * (psi[6][j] + psi[8][j]) + 0.40f * psi[7][j];
            ox[1062 + j] = 0.25f * ((psi[4][j] + psi[10][j]) + (psi[5][j] + psi[9][j]));
            ox[2124 + j] = 0.25f * ((psi[2][j] + psi[12][j]) + (psi[3][j] + psi[11][j]));
            ox[3186 + j] = 0.25f * ((psi[0][j] + psi[14][j]) + (psi[1][j] + psi[13][j]));
            float mx = psi[0][j];
            for (int w = 1; w < 15; ++w) if (psi[w][j] > mx) mx = psi[w][j];
            ox[4248 + j] = mx;
        }
        for (int j = 0; j < 656; ++j) {
            float mL = psi[0][j], mR = psi[14][j];
            for (int w = 1; w < 7; ++w) {
                if (psi[w][j] > mL) mL = psi[w][j];
                if (psi[14 - w][j] > mR) mR = psi[14 - w][j];
            }
            ox[5310 + j] = std::min(mL, mR);
        }
    }
}

extern "C" void extract_z2_dct_cross_cpp(const float* C, int B, float* out_X) {
    const int D = 11376;
    const int ev_modes[6] = {0, 2, 4, 6, 8, 10};
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        const float* cb = C + (size_t)b * (15 * 80);
        float* ox = out_X + (size_t)b * D;
        for (int mi = 0; mi < 6; ++mi) memcpy(ox + mi * 80, cb + ev_modes[mi] * 80, sizeof(float) * 80);
        const float *c1 = cb + 80, *c2 = cb + 160, *c3 = cb + 240, *c4 = cb + 320, *c5 = cb + 400, *c6 = cb + 480, *c7 = cb + 560;
        float *o_d1 = ox + 480, *o_om = ox + 480 + 3240, *o_q2 = ox + 480 + 6480, *o_em = ox + 480 + 9720;
        int k = 0;
        for (int i = 0; i < 80; ++i) {
            float v1i = c1[i], v2i = c2[i], v3i = c3[i], v5i = c5[i], v7i = c7[i];
            for (int j = i; j < 80; ++j) {
                o_d1[k] = v1i * c1[j];
                o_om[k] = 0.50f * (v3i * c3[j]) + 0.35f * (v5i * c5[j]) + 0.25f * (v7i * c7[j]);
                o_q2[k] = v2i * c2[j];
                k++;
            }
        }
        int km = 0;
        for (int i = 0; i < 48; ++i) {
            float v4i = c4[i], v6i = c6[i];
            for (int j = i; j < 48; ++j) o_em[km++] = 0.60f * (v4i * c4[j]) + 0.40f * (v6i * c6[j]);
        }
    }
}

// --- 1D. Engine 6: 32-Mask (<=15, 8) Helical-Turn & Composite-Dimer Gapped 8-mers + 10-mers ---
extern "C" void screen_32mask_gkm8(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* y6, const uint32_t* pext_masks, const int32_t* mask_span, int n_masks,
    float* out_cnt, float* out_sum
) {
    float wp2[512];
    for (int p2 = 0; p2 <= 2*(L-1); ++p2) wp2[p2] = bimod_pwm(fabsf(0.5f * p2 - 124.f));
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        for (int i = 0; i < N; ++i) {
            const float* y = y6 + (size_t)i * 6;
            float y0=y[0], y1=y[1], y2=y[2], y3=y[3], y4=y[4], y5=y[5];
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = (st ? rc : seq) + (size_t)i * L;
                uint32_t c = 0; int vr = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = s[p];
                    if (b > 3) { vr = 0; c = 0; continue; }
                    c = ((c << 2) | b) & 0x3FFFFFFFu;
                    vr++;
                    for (int m = tid; m < n_masks; m += 4) {
                        int spn = mask_span[m];
                        if (vr >= spn) {
                            uint32_t k8 = _pext_u32(c, pext_masks[m]);
                            uint32_t idx = ((uint32_t)m << 16) | k8;
                            float w = wp2[2*p - (spn - 1)];
                            out_cnt[idx] += w;
                            float* sm = out_sum + (size_t)idx * 6;
                            sm[0]+=w*y0; sm[1]+=w*y1; sm[2]+=w*y2; sm[3]+=w*y3; sm[4]+=w*y4; sm[5]+=w*y5;
                        }
                    }
                }
            }
        }
    }
}

extern "C" void screen_10mers(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* y6, float* cnt10, float* sum10
) {
    float wp[256];
    for (int p = 0; p < L; ++p) wp[p] = bimod_pwm(fabsf((float)p + 0.5f - 124.f));
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        for (int i = 0; i < N; ++i) {
            const float* y = y6 + (size_t)i * 6;
            float y0=y[0], y1=y[1], y2=y[2], y3=y[3], y4=y[4], y5=y[5];
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = (st ? rc : seq) + (size_t)i * L;
                uint32_t c = 0; int vr = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = s[p];
                    if (b > 3) { vr = 0; c = 0; continue; }
                    c = ((c << 2) | b) & 0xFFFFFu;
                    if (++vr >= 10 && (int)(c & 3) == tid) {
                        float w = wp[p - 5];
                        cnt10[c] += w;
                        float* sm = sum10 + (size_t)c * 6;
                        sm[0]+=w*y0; sm[1]+=w*y1; sm[2]+=w*y2; sm[3]+=w*y3; sm[4]+=w*y4; sm[5]+=w*y5;
                    }
                }
            }
        }
    }
}

extern "C" void extract_gkm8_and_10mer(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const uint32_t* pext_masks, const int32_t* mask_span, int n_masks,
    const int32_t* sgkm8, int kgkm8, const int32_t* s10, int k10,
    float* out, int D
) {
    const int o10 = 2 * kgkm8;
    float wc2[512];
    for (int p2 = 0; p2 <= 2*(L-1); ++p2) {
        float r = fabsf(0.5f * p2 - 124.f);
        wc2[p2] = std::max(0.f, std::min(1.f, (68.f - r) / 44.f));
    }
    #pragma omp parallel
    {
        int touched[6000];
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            float* r = out + (size_t)i * D;
            memset(r, 0, sizeof(float) * D);
            int nt = 0;
            auto add_f = [&](int idx, float val) {
                if (val <= 1e-6f) return;
                if (r[idx] == 0.f) touched[nt++] = idx;
                r[idx] += val;
            };
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = (st ? rc : seq) + (size_t)i * L;
                uint32_t c = 0; int vr = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = s[p];
                    if (b > 3) { vr = 0; c = 0; continue; }
                    c = ((c << 2) | b) & 0x3FFFFFFFu;
                    vr++;
                    if (vr >= 10) {
                        int j10 = s10[c & 0xFFFFFu];
                        if (j10 >= 0) { float w = wc2[2*p - 9]; add_f(o10 + j10*2, w); add_f(o10 + j10*2 + 1, 1.f - w); }
                    }
                    for (int m = 0; m < n_masks; ++m) {
                        int spn = mask_span[m];
                        if (vr >= spn) {
                            uint32_t k8 = _pext_u32(c, pext_masks[m]);
                            int jg = sgkm8[((uint32_t)m << 16) | k8];
                            if (jg >= 0) { float w = wc2[2*p - (spn - 1)]; add_f(jg*2, w); add_f(jg*2 + 1, 1.f - w); }
                        }
                    }
                }
            }
            for (int k = 0; k < nt; ++k) { int idx = touched[k]; r[idx] = log1pf(r[idx]); }
        }
    }
}

// --- 1E. Engine 9A: Complete 8,192 Canonical 7-mer Non-Monotonic Saturation + Microsatellite Repeat Collapse ---
extern "C" void extract_e9a_cpp(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const int32_t* m7, const int32_t* top7_slot, const int32_t* tri_rep_cls,
    float* out_X
) {
    const int D = 11232;
    float wc2[512];
    for (int p2 = 0; p2 <= 2 * (L - 1); ++p2) {
        float r = fabsf(0.5f * p2 - 124.f);
        wc2[p2] = std::max(0.f, std::min(1.f, (70.f - r) / 46.f));
    }

    #pragma omp parallel
    {
        float c_core[8192], c_flk[8192];
        int touched[1024];

        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            float* ox = out_X + (size_t)i * D;
            memset(ox, 0, sizeof(float) * D);
            memset(c_core, 0, sizeof(c_core));
            memset(c_flk,  0, sizeof(c_flk));
            int nt = 0;

            const uint8_t* sf = seq + (size_t)i * L;
            const uint8_t* sr = rc  + (size_t)i * L;

            int max_at_c = 0, max_at_f = 0, max_cg_c = 0, max_cg_f = 0;
            int max_mono_a_c = 0, max_mono_c_c = 0, max_mono_a_f = 0, max_mono_c_f = 0;
            int at4_c = 0, at7_c = 0, at10_c = 0, cg4_c = 0, cg6_c = 0, cg8_c = 0;
            int at4_f = 0, at7_f = 0, cg4_f = 0, cg6_f = 0;

            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = st ? sr : sf;
                int ra = 0, rc_r = 0, rw = 0, rs = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = s[p];
                    bool ic = (p >= 62 && p <= 186);
                    if (b == 0) ra++; else ra = 0;
                    if (b == 1) rc_r++; else rc_r = 0;
                    if (b == 0 || b == 3) { rw++; rs = 0; }
                    else if (b == 1 || b == 2) { rs++; rw = 0; }
                    else { ra = rc_r = rw = rs = 0; }

                    if (ic) {
                        if (rw > max_at_c) max_at_c = rw;
                        if (rs > max_cg_c) max_cg_c = rs;
                        if (ra > max_mono_a_c) max_mono_a_c = ra;
                        if (rc_r > max_mono_c_c) max_mono_c_c = rc_r;
                        if (ra >= 4) at4_c++;
                        if (ra >= 7) at7_c++;
                        if (ra >= 10) at10_c++;
                        if (rc_r >= 4) cg4_c++;
                        if (rc_r >= 6) cg6_c++;
                        if (rc_r >= 8) cg8_c++;
                    } else {
                        if (rw > max_at_f) max_at_f = rw;
                        if (rs > max_cg_f) max_cg_f = rs;
                        if (ra > max_mono_a_f) max_mono_a_f = ra;
                        if (rc_r > max_mono_c_f) max_mono_c_f = rc_r;
                        if (ra >= 4) at4_f++;
                        if (ra >= 7) at7_f++;
                        if (rc_r >= 4) cg4_f++;
                        if (rc_r >= 6) cg6_f++;
                    }
                }
            }
            int idx = 0;
            ox[idx++] = max_at_c / 15.f; ox[idx++] = max_at_f / 15.f;
            ox[idx++] = max_cg_c / 12.f; ox[idx++] = max_cg_f / 12.f;
            ox[idx++] = max_mono_a_c / 12.f; ox[idx++] = max_mono_a_f / 12.f;
            ox[idx++] = max_mono_c_c / 10.f; ox[idx++] = max_mono_c_f / 10.f;
            ox[idx++] = log1pf((float)at4_c); ox[idx++] = log1pf((float)at7_c); ox[idx++] = log1pf((float)at10_c);
            ox[idx++] = log1pf((float)cg4_c); ox[idx++] = log1pf((float)cg6_c); ox[idx++] = log1pf((float)cg8_c);
            ox[idx++] = log1pf((float)at4_f); ox[idx++] = log1pf((float)at7_f);
            ox[idx++] = log1pf((float)cg4_f); ox[idx++] = log1pf((float)cg6_f);

            int di_max_c[4] = {0}, di_max_f[4] = {0};
            int di_r6_c[4] = {0}, di_r8_c[4] = {0}, di_r12_c[4] = {0};
            int di_r6_f[4] = {0}, di_r8_f[4] = {0}, di_r12_f[4] = {0};
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = st ? sr : sf;
                int run = 2;
                for (int p = 2; p < L; ++p) {
                    if ((s[p] | s[p-1] | s[p-2]) <= 3 && s[p] == s[p-2] && s[p] != s[p-1]) {
                        run++;
                        uint8_t a = s[p-1], b = s[p];
                        int cls = 0;
                        if ((a==0 && b==3) || (a==3 && b==0)) cls = 0;
                        else if ((a==1 && b==2) || (a==2 && b==1)) cls = 3;
                        else if ((a==0 && b==2) || (a==2 && b==0) || (a==1 && b==3) || (a==3 && b==1)) cls = 2;
                        else cls = 1;
                        bool ic = (fabsf(0.5f * (2 * p - (run - 1)) - 124.f) <= 62.f);
                        if (ic) {
                            if (run > di_max_c[cls]) di_max_c[cls] = run;
                            if (run >= 6) di_r6_c[cls]++;
                            if (run >= 8) di_r8_c[cls]++;
                            if (run >= 12) di_r12_c[cls]++;
                        } else {
                            if (run > di_max_f[cls]) di_max_f[cls] = run;
                            if (run >= 6) di_r6_f[cls]++;
                            if (run >= 8) di_r8_f[cls]++;
                            if (run >= 12) di_r12_f[cls]++;
                        }
                    } else run = 2;
                }
            }
            for (int cls = 0; cls < 4; ++cls) {
                ox[idx++] = di_max_c[cls] / 14.f; ox[idx++] = di_max_f[cls] / 14.f;
                ox[idx++] = log1pf(0.5f * di_r6_c[cls]); ox[idx++] = log1pf(0.5f * di_r8_c[cls]); ox[idx++] = log1pf(0.5f * di_r12_c[cls]);
                ox[idx++] = log1pf(0.5f * di_r6_f[cls]); ox[idx++] = log1pf(0.5f * di_r8_f[cls]); ox[idx++] = log1pf(0.5f * di_r12_f[cls]);
            }

            int tri_max_c[10] = {0}, tri_max_f[10] = {0};
            int tri_r6_c[10] = {0}, tri_r9_c[10] = {0}, tri_r6_f[10] = {0}, tri_r9_f[10] = {0};
            int p4_c = 0, p4_f = 0, p5_c = 0, p5_f = 0, p6_c = 0, p6_f = 0;
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = st ? sr : sf;
                int run3 = 3;
                for (int p = 3; p < L; ++p) {
                    if ((s[p]|s[p-1]|s[p-2]|s[p-3]) <= 3 && s[p] == s[p-3]) {
                        run3++;
                        int cls = tri_rep_cls[(s[p-2]<<4) | (s[p-1]<<2) | s[p]];
                        if (cls >= 0) {
                            bool ic = (fabsf(0.5f * (2*p - (run3 - 1)) - 124.f) <= 62.f);
                            if (ic) {
                                if (run3 > tri_max_c[cls]) tri_max_c[cls] = run3;
                                if (run3 >= 6) tri_r6_c[cls]++;
                                if (run3 >= 9) tri_r9_c[cls]++;
                            } else {
                                if (run3 > tri_max_f[cls]) tri_max_f[cls] = run3;
                                if (run3 >= 6) tri_r6_f[cls]++;
                                if (run3 >= 9) tri_r9_f[cls]++;
                            }
                        }
                    } else run3 = 3;
                }
                for (int p = 8; p < L; ++p) {
                    bool ic = (p >= 64 && p <= 184);
                    if (s[p]<=3 && s[p]==s[p-4] && s[p-1]==s[p-5] && s[p-2]==s[p-6] && s[p-3]==s[p-7] && !(s[p]==s[p-2] && s[p-1]==s[p-3])) {
                        if (ic) p4_c++; else p4_f++;
                    }
                    if (p >= 10 && s[p]<=3 && s[p]==s[p-5] && s[p-1]==s[p-6] && s[p-2]==s[p-7] && s[p-3]==s[p-8] && s[p-4]==s[p-9]) {
                        if (ic) p5_c++; else p5_f++;
                    }
                    if (p >= 12 && s[p]<=3 && s[p]==s[p-6] && s[p-1]==s[p-7] && s[p-2]==s[p-8] && s[p-3]==s[p-9] && s[p-4]==s[p-10] && s[p-5]==s[p-11]) {
                        if (ic) p6_c++; else p6_f++;
                    }
                }
            }
            for (int cls = 0; cls < 10; ++cls) {
                ox[idx++] = tri_max_c[cls] / 15.f; ox[idx++] = tri_max_f[cls] / 15.f;
                ox[idx++] = log1pf(0.5f * tri_r6_c[cls]); ox[idx++] = log1pf(0.5f * tri_r9_c[cls]);
                ox[idx++] = log1pf(0.5f * tri_r6_f[cls]); ox[idx++] = log1pf(0.5f * tri_r9_f[cls]);
            }
            ox[idx++] = log1pf(0.5f * p4_c); ox[idx++] = log1pf(0.5f * p4_f);
            ox[idx++] = log1pf(0.5f * p5_c); ox[idx++] = log1pf(0.5f * p5_f);
            ox[idx++] = log1pf(0.5f * p6_c); ox[idx++] = log1pf(0.5f * p6_f);

            float min_ent2 = 10.f, max_ent2 = 0.f, sum_ent2 = 0.f, core_ent2 = 0.f;
            int low_ent_cnt_c = 0, low_ent_cnt_f = 0;
            for (int w = 0; w < 29; ++w) {
                int s0 = 8 * w, d2c[16] = {0}, tot2 = 0;
                for (int st = 0; st < 2; ++st) {
                    const uint8_t* s = st ? sr : sf;
                    int ws = st ? (L - (s0 + 25)) : s0;
                    for (int p = ws; p < ws + 24; ++p) {
                        if ((s[p] | s[p+1]) <= 3) { d2c[(s[p]<<2)|s[p+1]]++; tot2++; }
                    }
                }
                float ent = 0.f;
                if (tot2 > 0) {
                    float inv = 1.f / (float)tot2;
                    for (int k = 0; k < 16; ++k) if (d2c[k] > 0) { float pk = d2c[k] * inv; ent -= pk * logf(pk); }
                }
                if (ent < min_ent2) min_ent2 = ent;
                if (ent > max_ent2) max_ent2 = ent;
                sum_ent2 += ent;
                if (w >= 8 && w <= 20) { core_ent2 += ent; if (ent < 1.85f) low_ent_cnt_c++; }
                else { if (ent < 1.85f) low_ent_cnt_f++; }
            }
            ox[idx++] = min_ent2; ox[idx++] = max_ent2; ox[idx++] = sum_ent2 / 29.f;
            ox[idx++] = core_ent2 / 13.f; ox[idx++] = log1pf((float)low_ent_cnt_c); ox[idx++] = log1pf((float)low_ent_cnt_f);

            float in_tri[64] = {0}, out_tri[64] = {0}, mid_tri[64] = {0};
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = st ? sr : sf;
                for (int p = 0; p <= L - 3; ++p) {
                    if ((s[p]|s[p+1]|s[p+2]) <= 3) {
                        int tc = (s[p]<<4)|(s[p+1]<<2)|s[p+2];
                        if (p < 82) in_tri[tc] += 1.f;
                        else if (p <= 164) mid_tri[tc] += 1.f;
                        else out_tri[tc] += 1.f;
                    }
                }
            }
            for (int tc = 0; tc < 64; ++tc) {
                ox[idx++] = log1pf(mid_tri[tc]);
                ox[idx++] = log1pf(in_tri[tc]) - log1pf(out_tri[tc]);
            }
            for (int tc = 0; tc < 64; ++tc) ox[idx++] = log1pf(in_tri[tc] + out_tri[tc]);

            float tot_di_rep_c = (float)(di_r6_c[0] + di_r6_c[1] + di_r6_c[2] + di_r6_c[3]);
            float tot_tri_rep_c = 0.f;
            for (int cls = 0; cls < 10; ++cls) tot_tri_rep_c += (float)tri_r6_c[cls];
            ox[idx++] = log1pf(tot_di_rep_c);
            ox[idx++] = log1pf(tot_tri_rep_c);
            ox[idx++] = log1pf(tot_di_rep_c) * (3.0f - min_ent2);
            ox[idx++] = log1pf(tot_tri_rep_c) * (3.0f - min_ent2);
            ox[idx++] = log1pf((float)cg6_c) * (3.0f - min_ent2);
            ox[idx++] = log1pf((float)at7_c) * (3.0f - min_ent2);
            while (idx < 352) ox[idx++] = 0.f;

            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = st ? sr : sf;
                uint32_t c = 0; int vr = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = s[p];
                    if (b > 3) { vr = 0; c = 0; continue; }
                    c = ((c << 2) | b) & 0x3FFFu;
                    if (++vr >= 7) {
                        int j7 = m7[c];
                        if (c_core[j7] == 0.f && c_flk[j7] == 0.f) touched[nt++] = j7;
                        float w = wc2[2 * p - 6];
                        c_core[j7] += 0.5f * w;
                        c_flk[j7]  += 0.5f * (1.f - w);
                    }
                }
            }
            for (int u = 0; u < nt; ++u) {
                int j7 = touched[u];
                float cc = c_core[j7], cf = c_flk[j7];
                ox[352 + j7] = log1pf(std::min(cc, 2.2f) + 0.38f * std::min(cf, 2.2f));
                int sl = top7_slot[j7];
                if (sl >= 0) {
                    ox[8544 + 2 * sl]     = log1pf(std::max(0.f, (cc + cf) - 1.8f));
                    ox[8544 + 2 * sl + 1] = log1pf(cc) - log1pf(cf);
                }
            }
        }
    }
}

// --- 1F. Stage 4 Closed-Form Epistasis, Multi-Scale RKHS Mappers & Pre-Indexed 5-Seed Spaced Homology ---
extern "C" void build_ep_pairs_cpp(const float* E, int B, int M_ep, float* out_pairs) {
    const int P_ep = (M_ep * (M_ep + 1)) / 2;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        const float* eb = E + (size_t)b * M_ep;
        float* op = out_pairs + (size_t)b * P_ep;
        int k = 0;
        for (int i = 0; i < M_ep; ++i) {
            float vi = eb[i];
            #pragma omp simd
            for (int j = i; j < M_ep; ++j) op[k + (j - i)] = vi * eb[j];
            k += (M_ep - i);
        }
    }
}

extern "C" void ep_pairs_infer_cpp(const float* E, int B, int M_ep, const float* W_pairs, float* inout_pred) {
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        const float* eb = E + (size_t)b * M_ep;
        float s0 = 0.f, s1 = 0.f;
        int k = 0;
        for (int i = 0; i < M_ep; ++i) {
            float vi = eb[i];
            float t0 = 0.f, t1 = 0.f;
            #pragma omp simd reduction(+:t0,t1)
            for (int j = i; j < M_ep; ++j) {
                float p = vi * eb[j];
                int idx = (k + (j - i)) * 2;
                t0 += p * W_pairs[idx];
                t1 += p * W_pairs[idx + 1];
            }
            s0 += t0; s1 += t1;
            k += (M_ep - i);
        }
        inout_pred[b * 2]     += s0;
        inout_pred[b * 2 + 1] += s1;
    }
}

extern "C" void krr_map_cpp(
    const float* cb, int D_c,
    const float* zb, int D_m,
    const float* protos_lap, int K_lap,
    const float* d2, const float* cs,
    int B, float gb, float gm, float gs, float gu, float glap1, float glap2,
    float* out_X
) {
    const int P = D_c + 6144 + K_lap;
    const int K_lhalf = K_lap / 2;
    #pragma omp parallel for schedule(static)
    for (int b0 = 0; b0 < B; b0 += 16) {
        const int bt = std::min(16, B - b0);
        for (int bi = 0; bi < bt; ++bi) {
            int b = b0 + bi;
            float* ox = out_X + (size_t)b * P;
            memcpy(ox, cb + (size_t)b * D_c, sizeof(float) * D_c);
            const float* d_in = d2 + (size_t)b * 5376;
            const float* c_in = cs + (size_t)b * 768;
            float* ok = ox + D_c;
            for (int j = 0; j < 1536; ++j) ok[j]        = fexp_fast(-gb * std::max(0.f, d_in[j]));
            for (int j = 0; j < 1536; ++j) ok[1536 + j] = fexp_fast(-gm * std::max(0.f, d_in[1536 + j]));
            for (int j = 0; j < 1536; ++j) ok[3072 + j] = fexp_fast(-gs * std::max(0.f, d_in[3072 + j]));
            for (int j = 0; j < 768;  ++j) ok[4608 + j] = fexp_fast(-gu * std::max(0.f, d_in[4608 + j]));
            for (int j = 0; j < 768;  ++j) { float c = c_in[j]; ok[5376 + j] = c * c * c + 0.75f * c * c; }
        }
        for (int k = 0; k < K_lap; ++k) {
            const float* pk = protos_lap + (size_t)k * D_m;
            float gk = (k < K_lhalf ? glap1 : glap2);
            for (int bi = 0; bi < bt; ++bi) {
                int b = b0 + bi;
                const float* z_in = zb + (size_t)b * D_m;
                float l1 = 0.f;
                #pragma omp simd reduction(+:l1)
                for (int d = 0; d < D_m; ++d) l1 += fabsf(z_in[d] - pk[d]);
                out_X[(size_t)b * P + D_c + 6144 + k] = fexp_fast(-gk * l1);
            }
        }
    }
}

extern "C" void krr_infer_cpp(
    const float* zb, int D_m,
    const float* protos_lap, int K_lap,
    const float* z_n2, const float* p_n2, const float* dot, const float* cs,
    int B, float gb, float gm, float gs, float gu, float glap1, float glap2,
    const float* W_krr, float* inout_pred
) {
    const int K_lhalf = K_lap / 2;
    const float* W_lap = W_krr + 6144 * 2;
    #pragma omp parallel for schedule(static)
    for (int b0 = 0; b0 < B; b0 += 16) {
        const int bt = std::min(16, B - b0);
        float s0[16], s1[16];
        for (int bi = 0; bi < bt; ++bi) {
            int b = b0 + bi;
            const float* dot_in = dot + (size_t)b * 5376;
            const float* c_in   = cs  + (size_t)b * 768;
            float zn2 = z_n2[b];
            float a0 = 0.f, a1 = 0.f;
            for (int j = 0; j < 1536; ++j) { float d2 = std::max(0.f, zn2 + p_n2[j]        - 2.f * dot_in[j]);        float v = fexp_fast(-gb * d2); a0 += v * W_krr[j*2];        a1 += v * W_krr[j*2+1]; }
            for (int j = 0; j < 1536; ++j) { float d2 = std::max(0.f, zn2 + p_n2[1536 + j] - 2.f * dot_in[1536 + j]); float v = fexp_fast(-gm * d2); a0 += v * W_krr[(1536+j)*2]; a1 += v * W_krr[(1536+j)*2+1]; }
            for (int j = 0; j < 1536; ++j) { float d2 = std::max(0.f, zn2 + p_n2[3072 + j] - 2.f * dot_in[3072 + j]); float v = fexp_fast(-gs * d2); a0 += v * W_krr[(3072+j)*2]; a1 += v * W_krr[(3072+j)*2+1]; }
            for (int j = 0; j < 768;  ++j) { float d2 = std::max(0.f, zn2 + p_n2[4608 + j] - 2.f * dot_in[4608 + j]); float v = fexp_fast(-gu * d2); a0 += v * W_krr[(4608+j)*2]; a1 += v * W_krr[(4608+j)*2+1]; }
            for (int j = 0; j < 768;  ++j) { float c = c_in[j]; float v = c*c*c + 0.75f*c*c; a0 += v * W_krr[(5376+j)*2]; a1 += v * W_krr[(5376+j)*2+1]; }
            s0[bi] = a0; s1[bi] = a1;
        }
        for (int k = 0; k < K_lap; ++k) {
            const float* pk = protos_lap + (size_t)k * D_m;
            float gk = (k < K_lhalf ? glap1 : glap2);
            float wk0 = W_lap[k * 2], wk1 = W_lap[k * 2 + 1];
            for (int bi = 0; bi < bt; ++bi) {
                const float* z_in = zb + (size_t)(b0 + bi) * D_m;
                float l1 = 0.f;
                #pragma omp simd reduction(+:l1)
                for (int d = 0; d < D_m; ++d) l1 += fabsf(z_in[d] - pk[d]);
                float v = fexp_fast(-gk * l1);
                s0[bi] += v * wk0;
                s1[bi] += v * wk1;
            }
        }
        for (int bi = 0; bi < bt; ++bi) {
            int b = b0 + bi;
            inout_pred[b * 2]     += s0[bi];
            inout_pred[b * 2 + 1] += s1[bi];
        }
    }
}

extern "C" void dual_task_krr_cpp(
    const float* hb, int D_lin,
    const float* zd, int D_d, const float* lap_d, int K_lap_d,
    const float* zh, int D_h, const float* lap_h, int K_lap_h,
    const float* d2_d, int K_rbf_d, const float* cs_d, int K_poly_d,
    const float* d2_h, int K_rbf_h, const float* cs_h, int K_poly_h,
    int B,
    float gd1, float gd2, float gd3, float gld,
    float gh1, float gh2, float gh3, float glh,
    float* out_X
) {
    const int P = D_lin + K_rbf_d + K_poly_d + K_lap_d + K_rbf_h + K_poly_h + K_lap_h;
    const int kd1 = K_rbf_d / 3, kd2 = 2 * (K_rbf_d / 3);
    const int kh1 = K_rbf_h / 3, kh2 = 2 * (K_rbf_h / 3);
    const int off_ld = D_lin + K_rbf_d + K_poly_d;
    const int off_rh = off_ld + K_lap_d;
    const int off_lh = off_rh + K_rbf_h + K_poly_h;

    #pragma omp parallel for schedule(static)
    for (int b0 = 0; b0 < B; b0 += 16) {
        const int bt = std::min(16, B - b0);
        for (int bi = 0; bi < bt; ++bi) {
            int b = b0 + bi;
            float* ox = out_X + (size_t)b * P;
            memcpy(ox, hb + (size_t)b * D_lin, sizeof(float) * D_lin);
            int off = D_lin;
            const float* dd = d2_d + (size_t)b * K_rbf_d;
            const float* cd = cs_d + (size_t)b * K_poly_d;
            for (int j = 0; j < kd1; ++j)       ox[off + j] = 1.f / (1.f + gd1 * std::max(0.f, dd[j]));
            for (int j = kd1; j < kd2; ++j)     ox[off + j] = fexp_fast(-gd2 * std::max(0.f, dd[j]));
            for (int j = kd2; j < K_rbf_d; ++j) ox[off + j] = fexp_fast(-gd3 * std::max(0.f, dd[j]));
            off += K_rbf_d;
            for (int j = 0; j < K_poly_d; ++j) { float c = cd[j]; ox[off + j] = c*c*c + 0.75f*c*c + 0.25f*c; }

            off = off_rh;
            const float* dh = d2_h + (size_t)b * K_rbf_h;
            const float* ch = cs_h + (size_t)b * K_poly_h;
            for (int j = 0; j < kh1; ++j)       ox[off + j] = 1.f / (1.f + gh1 * std::max(0.f, dh[j]));
            for (int j = kh1; j < kh2; ++j)     ox[off + j] = fexp_fast(-gh2 * std::max(0.f, dh[j]));
            for (int j = kh2; j < K_rbf_h; ++j) ox[off + j] = fexp_fast(-gh3 * std::max(0.f, dh[j]));
            off += K_rbf_h;
            for (int j = 0; j < K_poly_h; ++j) { float c = ch[j]; ox[off + j] = c*c*c + 0.75f*c*c + 0.25f*c; }
        }
        for (int k = 0; k < K_lap_d; ++k) {
            const float* pk = lap_d + (size_t)k * D_d;
            for (int bi = 0; bi < bt; ++bi) {
                int b = b0 + bi;
                const float* zdb = zd + (size_t)b * D_d;
                float l1 = 0.f;
                #pragma omp simd reduction(+:l1)
                for (int d = 0; d < D_d; ++d) l1 += fabsf(zdb[d] - pk[d]);
                out_X[(size_t)b * P + off_ld + k] = fexp_fast(-gld * l1);
            }
        }
        for (int k = 0; k < K_lap_h; ++k) {
            const float* pk = lap_h + (size_t)k * D_h;
            for (int bi = 0; bi < bt; ++bi) {
                int b = b0 + bi;
                const float* zhb = zh + (size_t)b * D_h;
                float l1 = 0.f;
                #pragma omp simd reduction(+:l1)
                for (int d = 0; d < D_h; ++d) l1 += fabsf(zhb[d] - pk[d]);
                out_X[(size_t)b * P + off_lh + k] = fexp_fast(-glh * l1);
            }
        }
    }
}

extern "C" void dual_task_krr_infer_cpp(
    const float* zd, int D_d, const float* lap_d, int K_lap_d,
    const float* zh, int D_h, const float* lap_h, int K_lap_h,
    const float* zd_n2, const float* pd_n2, const float* dot_d, int K_rbf_d, const float* cs_d, int K_poly_d,
    const float* zh_n2, const float* ph_n2, const float* dot_h, int K_rbf_h, const float* cs_h, int K_poly_h,
    int B,
    float gd1, float gd2, float gd3, float gld,
    float gh1, float gh2, float gh3, float glh,
    const float* W_krr, float* inout_pred
) {
    const int kd1 = K_rbf_d / 3, kd2 = 2 * (K_rbf_d / 3);
    const int kh1 = K_rbf_h / 3, kh2 = 2 * (K_rbf_h / 3);
    const int off_ld = K_rbf_d + K_poly_d;
    const int off_rh = off_ld + K_lap_d;
    const int off_lh = off_rh + K_rbf_h + K_poly_h;

    #pragma omp parallel for schedule(static)
    for (int b0 = 0; b0 < B; b0 += 16) {
        const int bt = std::min(16, B - b0);
        float s0[16], s1[16];
        for (int bi = 0; bi < bt; ++bi) {
            int b = b0 + bi;
            float a0 = 0.f, a1 = 0.f;
            const float* dd = dot_d + (size_t)b * K_rbf_d;
            const float* cd = cs_d  + (size_t)b * K_poly_d;
            float zdn2 = zd_n2[b];
            for (int j = 0; j < kd1; ++j)       { float d2 = std::max(0.f, zdn2 + pd_n2[j] - 2.f * dd[j]); float v = 1.f / (1.f + gd1 * d2); a0 += v * W_krr[j*2];        a1 += v * W_krr[j*2+1]; }
            for (int j = kd1; j < kd2; ++j)     { float d2 = std::max(0.f, zdn2 + pd_n2[j] - 2.f * dd[j]); float v = fexp_fast(-gd2 * d2);   a0 += v * W_krr[j*2];        a1 += v * W_krr[j*2+1]; }
            for (int j = kd2; j < K_rbf_d; ++j) { float d2 = std::max(0.f, zdn2 + pd_n2[j] - 2.f * dd[j]); float v = fexp_fast(-gd3 * d2);   a0 += v * W_krr[j*2];        a1 += v * W_krr[j*2+1]; }
            for (int j = 0; j < K_poly_d; ++j)  { float c = cd[j]; float v = c*c*c + 0.75f*c*c + 0.25f*c; a0 += v * W_krr[(K_rbf_d+j)*2]; a1 += v * W_krr[(K_rbf_d+j)*2+1]; }
            s0[bi] = a0; s1[bi] = a1;
        }
        for (int k = 0; k < K_lap_d; ++k) {
            const float* pk = lap_d + (size_t)k * D_d;
            float wk0 = W_krr[(off_ld + k) * 2], wk1 = W_krr[(off_ld + k) * 2 + 1];
            for (int bi = 0; bi < bt; ++bi) {
                const float* zdb = zd + (size_t)(b0 + bi) * D_d;
                float l1 = 0.f;
                #pragma omp simd reduction(+:l1)
                for (int d = 0; d < D_d; ++d) l1 += fabsf(zdb[d] - pk[d]);
                float v = fexp_fast(-gld * l1);
                s0[bi] += v * wk0; s1[bi] += v * wk1;
            }
        }
        for (int bi = 0; bi < bt; ++bi) {
            int b = b0 + bi;
            float a0 = s0[bi], a1 = s1[bi];
            const float* dh = dot_h + (size_t)b * K_rbf_h;
            const float* ch = cs_h  + (size_t)b * K_poly_h;
            float zhn2 = zh_n2[b];
            for (int j = 0; j < kh1; ++j)       { float d2 = std::max(0.f, zhn2 + ph_n2[j] - 2.f * dh[j]); float v = 1.f / (1.f + gh1 * d2); a0 += v * W_krr[(off_rh+j)*2]; a1 += v * W_krr[(off_rh+j)*2+1]; }
            for (int j = kh1; j < kh2; ++j)     { float d2 = std::max(0.f, zhn2 + ph_n2[j] - 2.f * dh[j]); float v = fexp_fast(-gh2 * d2);   a0 += v * W_krr[(off_rh+j)*2]; a1 += v * W_krr[(off_rh+j)*2+1]; }
            for (int j = kh2; j < K_rbf_h; ++j) { float d2 = std::max(0.f, zhn2 + ph_n2[j] - 2.f * dh[j]); float v = fexp_fast(-gh3 * d2);   a0 += v * W_krr[(off_rh+j)*2]; a1 += v * W_krr[(off_rh+j)*2+1]; }
            for (int j = 0; j < K_poly_h; ++j)  { float c = ch[j]; float v = c*c*c + 0.75f*c*c + 0.25f*c; a0 += v * W_krr[(off_rh+K_rbf_h+j)*2]; a1 += v * W_krr[(off_rh+K_rbf_h+j)*2+1]; }
            s0[bi] = a0; s1[bi] = a1;
        }
        for (int k = 0; k < K_lap_h; ++k) {
            const float* pk = lap_h + (size_t)k * D_h;
            float wk0 = W_krr[(off_lh + k) * 2], wk1 = W_krr[(off_lh + k) * 2 + 1];
            for (int bi = 0; bi < bt; ++bi) {
                const float* zhb = zh + (size_t)(b0 + bi) * D_h;
                float l1 = 0.f;
                #pragma omp simd reduction(+:l1)
                for (int d = 0; d < D_h; ++d) l1 += fabsf(zhb[d] - pk[d]);
                float v = fexp_fast(-glh * l1);
                s0[bi] += v * wk0; s1[bi] += v * wk1;
            }
        }
        for (int bi = 0; bi < bt; ++bi) {
            int b = b0 + bi;
            inout_pred[b * 2]     += s0[bi];
            inout_pred[b * 2 + 1] += s1[bi];
        }
    }
}

// --- 1G. Pre-Indexed 5-Seed (11/12-mer) Exact-Palindrome Hardware BMI2 Spaced-Seed Homology ---
//   Zero high-df 10-mer collisions -> ~3.5s query latency on 40k sequences with exact 0-ULP RC symmetry!
static inline bool is_complex_kmer(uint32_t code, int k) {
    uint16_t seen = 0;
    int n_di = 0;
    for (int j = 0; j < k - 1; ++j) {
        uint16_t bit = (uint16_t)(1u << ((code >> (2 * j)) & 15));
        if (!(seen & bit)) { seen |= bit; n_di++; }
    }
    return n_di >= 4;
}

struct Hom5Index {
    int N_trn, L;
    uint32_t m16_a, m16_b, m15_a, m15_b;
    float wp2[512];
    std::vector<int32_t> head;
    std::vector<float> idf;
    std::vector<int32_t> post_idx;
    std::vector<uint8_t> post_w8;
    std::vector<float> trn_norm;
    std::vector<float> trn_y;
};

extern "C" void* hom5_build_index_cpp(
    const uint8_t* trn_seq, const uint8_t* trn_rc, int N_trn, int L,
    uint32_t m16_a, uint32_t m16_b, uint32_t m15_a, uint32_t m15_b,
    const float* trn_y_in
) {
    const uint32_t NB12 = 16777216u;
    const uint32_t NB11 = 4194304u;
    const uint32_t OFF0 = 0u;
    const uint32_t OFF1 = OFF0 + NB12;
    const uint32_t OFF2 = OFF1 + NB12;
    const uint32_t OFF3 = OFF2 + NB12;
    const uint32_t OFF4 = OFF3 + NB11;
    const uint32_t TOT_B = OFF4 + NB11; // 58,720,256 buckets

    Hom5Index* idx = new Hom5Index();
    idx->N_trn = N_trn; idx->L = L;
    idx->m16_a = m16_a; idx->m16_b = m16_b; idx->m15_a = m15_a; idx->m15_b = m15_b;
    idx->trn_y.assign(trn_y_in, trn_y_in + (size_t)N_trn * 4);
    for (int p2 = 0; p2 <= 2 * (L - 1); ++p2) {
        float r = fabsf(0.5f * p2 - 124.f);
        idx->wp2[p2] = 0.48f + 0.52f * expf(-0.5f * (r / 44.f) * (r / 44.f));
    }

    std::vector<int32_t> df(TOT_B, 0);
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        for (int i = 0; i < N_trn; ++i) {
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = (st ? trn_rc : trn_seq) + (size_t)i * L;
                uint32_t c = 0; int vr = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = s[p];
                    if (b > 3) { vr = 0; c = 0; continue; }
                    c = (c << 2) | b; vr++;
                    if (vr >= 12) { uint32_t k = c & 0xFFFFFFu; uint32_t bk = OFF0 + k; if ((int)((bk >> 14) & 3) == tid && is_complex_kmer(k, 12)) df[bk]++; }
                    if (vr >= 16) {
                        uint32_t ka = _pext_u32(c, m16_a); uint32_t bka = OFF1 + ka; if ((int)((bka >> 14) & 3) == tid && is_complex_kmer(ka, 12)) df[bka]++;
                        uint32_t kb = _pext_u32(c, m16_b); uint32_t bkb = OFF2 + kb; if ((int)((bkb >> 14) & 3) == tid && is_complex_kmer(kb, 12)) df[bkb]++;
                    }
                    if (vr >= 15) {
                        uint32_t c15 = c & 0x3FFFFFFFu;
                        uint32_t ka = _pext_u32(c15, m15_a); uint32_t bka = OFF3 + ka; if ((int)((bka >> 14) & 3) == tid && is_complex_kmer(ka, 11)) df[bka]++;
                        uint32_t kb = _pext_u32(c15, m15_b); uint32_t bkb = OFF4 + kb; if ((int)((bkb >> 14) & 3) == tid && is_complex_kmer(kb, 11)) df[bkb]++;
                    }
                }
            }
        }
    }

    idx->head.assign(TOT_B + 1, 0);
    idx->idf.assign(TOT_B, 0.f);
    int max_12 = std::max(72, N_trn / 2100);
    int max_16 = std::max(56, N_trn / 2600);
    int max_15 = std::max(28, N_trn / 5200);
    for (uint32_t k = 0; k < TOT_B; ++k) {
        int c = df[k];
        int max_c = (k < OFF1) ? max_12 : ((k < OFF3) ? max_16 : max_15);
        if (c >= 1 && c <= max_c) {
            idx->head[k + 1] = c;
            float sm = (k < OFF1) ? 1.0f : ((k < OFF3) ? 0.94f : 0.80f);
            idx->idf[k] = sm * logf((float)N_trn / (float)(c + 2));
        }
    }
    std::vector<int32_t>().swap(df);

    for (uint32_t k = 0; k < TOT_B; ++k) idx->head[k + 1] += idx->head[k];
    int32_t total_post = idx->head[TOT_B];
    idx->post_idx.resize(total_post);
    idx->post_w8.resize(total_post);
    std::vector<int32_t> cur = idx->head;

    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        for (int i = 0; i < N_trn; ++i) {
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = (st ? trn_rc : trn_seq) + (size_t)i * L;
                uint32_t c = 0; int vr = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = s[p];
                    if (b > 3) { vr = 0; c = 0; continue; }
                    c = (c << 2) | b; vr++;
                    auto add_p = [&](uint32_t bk, int spn) {
                        if ((int)((bk >> 14) & 3) == tid && idx->idf[bk] > 0.f) {
                            int32_t pos = cur[bk]++;
                            idx->post_idx[pos] = i;
                            idx->post_w8[pos]  = (uint8_t)std::min(255.f, idx->wp2[2*p - (spn - 1)] * 200.f);
                        }
                    };
                    if (vr >= 12) { uint32_t k = c & 0xFFFFFFu; add_p(OFF0 + k, 12); }
                    if (vr >= 16) {
                        add_p(OFF1 + _pext_u32(c, m16_a), 16);
                        add_p(OFF2 + _pext_u32(c, m16_b), 16);
                    }
                    if (vr >= 15) {
                        uint32_t c15 = c & 0x3FFFFFFFu;
                        add_p(OFF3 + _pext_u32(c15, m15_a), 15);
                        add_p(OFF4 + _pext_u32(c15, m15_b), 15);
                    }
                }
            }
        }
    }
    std::vector<int32_t>().swap(cur);

    idx->trn_norm.assign(N_trn, 1.f);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N_trn; ++i) {
        float nm2 = 42.f;
        for (int st = 0; st < 2; ++st) {
            const uint8_t* s = (st ? trn_rc : trn_seq) + (size_t)i * L;
            uint32_t c = 0; int vr = 0;
            for (int p = 0; p < L; ++p) {
                uint8_t b = s[p];
                if (b > 3) { vr = 0; c = 0; continue; }
                c = (c << 2) | b; vr++;
                if (vr >= 12) { float w = idx->idf[OFF0 + (c & 0xFFFFFFu)] * idx->wp2[2*p - 11]; nm2 += w * w; }
                if (vr >= 16) {
                    float wa = idx->idf[OFF1 + _pext_u32(c, m16_a)] * idx->wp2[2*p - 15];
                    float wb = idx->idf[OFF2 + _pext_u32(c, m16_b)] * idx->wp2[2*p - 15];
                    nm2 += wa * wa + wb * wb;
                }
                if (vr >= 15) {
                    uint32_t c15 = c & 0x3FFFFFFFu;
                    float wa = idx->idf[OFF3 + _pext_u32(c15, m15_a)] * idx->wp2[2*p - 14];
                    float wb = idx->idf[OFF4 + _pext_u32(c15, m15_b)] * idx->wp2[2*p - 14];
                    nm2 += wa * wa + wb * wb;
                }
            }
        }
        idx->trn_norm[i] = sqrtf(nm2);
    }
    return (void*)idx;
}

extern "C" void hom5_query_cpp(
    void* handle,
    const uint8_t* qry_seq, const uint8_t* qry_rc, int N_qry,
    float* qry_out
) {
    const Hom5Index* idx = (const Hom5Index*)handle;
    const int N_trn = idx->N_trn, L = idx->L;
    const uint32_t NB12 = 16777216u, NB11 = 4194304u;
    const uint32_t OFF0 = 0u, OFF1 = NB12, OFF2 = 2u*NB12, OFF3 = 3u*NB12, OFF4 = OFF3 + NB11;
    const uint32_t m16_a = idx->m16_a, m16_b = idx->m16_b, m15_a = idx->m15_a, m15_b = idx->m15_b;
    const float inv200 = 1.f / 200.f;

    #pragma omp parallel
    {
        std::vector<float> acc(N_trn, 0.f);
        std::vector<int32_t> touched;
        touched.reserve(16384);

        #pragma omp for schedule(dynamic, 128)
        for (int q = 0; q < N_qry; ++q) {
            touched.clear();
            float q_nm2 = 42.f;
            auto hit_bk = [&](uint32_t bk, int end_p, int spn) {
                float idf_v = idx->idf[bk];
                if (idf_v <= 0.f) return;
                float wq = idf_v * idx->wp2[2*end_p - (spn - 1)];
                q_nm2 += wq * wq;
                float bp = wq * idf_v * inv200;
                int32_t a = idx->head[bk], b_end = idx->head[bk + 1];
                for (int32_t pos = a; pos < b_end; ++pos) {
                    int32_t j = idx->post_idx[pos];
                    if (acc[j] == 0.f) touched.push_back(j);
                    acc[j] += bp * (float)idx->post_w8[pos];
                }
            };

            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = (st ? qry_rc : qry_seq) + (size_t)q * L;
                uint32_t c = 0; int vr = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = s[p];
                    if (b > 3) { vr = 0; c = 0; continue; }
                    c = (c << 2) | b; vr++;
                    if (vr >= 12) hit_bk(OFF0 + (c & 0xFFFFFFu), p, 12);
                    if (vr >= 16) { hit_bk(OFF1 + _pext_u32(c, m16_a), p, 16); hit_bk(OFF2 + _pext_u32(c, m16_b), p, 16); }
                    if (vr >= 15) {
                        uint32_t c15 = c & 0x3FFFFFFFu;
                        hit_bk(OFF3 + _pext_u32(c15, m15_a), p, 15);
                        hit_bk(OFF4 + _pext_u32(c15, m15_b), p, 15);
                    }
                }
            }

            float inv_qn = 1.f / sqrtf(q_nm2);
            struct Pair { float sim; int32_t j; };
            std::vector<Pair> cand;
            cand.reserve(touched.size());
            for (int32_t j : touched) {
                float sim = acc[j] * inv_qn / idx->trn_norm[j];
                acc[j] = 0.f;
                if (sim > 0.024f) cand.push_back({sim, j});
            }

            float mx1 = 0.f, mx2 = 0.f, sw1 = 0.f, sw2 = 0.f, sw3 = 0.f;
            float y1[4] = {0}, y2[4] = {0}, y3[4] = {0};
            if (!cand.empty()) {
                int kk = std::min((int)cand.size(), 56);
                std::partial_sort(cand.begin(), cand.begin() + kk, cand.end(),
                                  [](const Pair& a, const Pair& b) { return a.sim > b.sim; });
                cand.resize(kk);
                mx1 = cand[0].sim;
                mx2 = (kk >= 2) ? cand[1].sim : 0.f;
                for (const auto& pr : cand) {
                    float w1 = pr.sim * pr.sim;
                    float w2 = fexp_fast(10.f * (pr.sim - mx1)) * (pr.sim * pr.sim);
                    float w3 = fexp_fast(22.f * (pr.sim - mx1)) * (pr.sim * pr.sim * pr.sim);
                    sw1 += w1; sw2 += w2; sw3 += w3;
                    const float* ty = idx->trn_y.data() + (size_t)pr.j * 4;
                    for (int c = 0; c < 4; ++c) { y1[c] += w1 * ty[c]; y2[c] += w2 * ty[c]; y3[c] += w3 * ty[c]; }
                }
            }
            float* out = qry_out + (size_t)q * 18;
            for (int c = 0; c < 4; ++c) {
                out[c]     = y1[c] / (sw1 + 0.05f);
                out[4 + c] = y2[c] / (sw2 + 0.03f);
                out[8 + c] = y3[c] / (sw3 + 0.02f);
            }
            out[12] = mx1; out[13] = mx2;
            out[14] = log1pf(sw1); out[15] = log1pf(sw2); out[16] = log1pf(sw3);
            out[17] = log1pf((float)cand.size());
        }
    }
}

extern "C" void hom5_free_index_cpp(void* handle) {
    if (handle) delete (Hom5Index*)handle;
}
"""


def compile_hl_lib():
    os.makedirs(CACHE_DIR, exist_ok=True)
    so = os.path.join(CACHE_DIR, "libhl_deepstarr_prod.so")
    cp = os.path.join(CACHE_DIR, "hl_deepstarr_prod.cpp")
    if not os.path.exists(so) or not os.path.exists(cp) or open(cp, "r").read() != CPP_HL_ALL:
        with open(cp, "w") as f:
            f.write(CPP_HL_ALL)
        sp.check_call(["g++", "-O3", "-march=native", "-mbmi2", "-fopenmp", "-shared", "-fPIC", cp, "-o", so])
    lib = ct.CDLL(so)
    lib.hom5_build_index_cpp.restype = ct.c_void_p
    lib.hom5_query_cpp.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
    lib.hom5_free_index_cpp.argtypes = [ct.c_void_p]
    return lib


class _HomologyIndexHandle:
    def __init__(self, lib, handle):
        self.lib = lib
        self.handle = ct.c_void_p(handle)

    def __del__(self):
        if getattr(self, "handle", None) and self.handle.value:
            self.lib.hom5_free_index_cpp(self.handle)
            self.handle = ct.c_void_p(0)


# ======================================================================================
# 2. CLOSED-FORM LINEAR ALGEBRA, CLUSTERING & CANONICAL SEQUENCE TABLES
# ======================================================================================

def _ptr(a):
    return a.ctypes.data_as(ct.c_void_p)


def _rc(c, k):
    r = 0
    for _ in range(k):
        r = (r << 2) | (3 - (c & 3))
        c >>= 2
    return r


def _c2s(c, k):
    return "".join("ACGT"[(c >> (2 * (k - 1 - i))) & 3] for i in range(k))


def _cmap(k):
    mp, d, cnt = np.zeros(4**k, dtype=np.int32), {}, 0
    for c in range(4**k):
        cn = min(c, _rc(c, k))
        if cn not in d:
            d[cn] = cnt
            cnt += 1
        mp[c] = d[cn]
    return mp, cnt


def pack_sparse_lut(lut_arr):
    idx = np.where(lut_arr >= 0)[0].astype(np.int32)
    val = lut_arr[idx].astype(np.int16)
    return np.array([len(lut_arr)], dtype=np.int32), idx, val


def unpack_sparse_lut(n_arr, idx, val):
    out = np.full(int(n_arr[0]), -1, dtype=np.int32)
    out[idx] = val.astype(np.int32)
    return np.ascontiguousarray(out, dtype=np.int32)


def pack_nibbles(seq_u8):
    N, L = seq_u8.shape
    pad = (L + 1) // 2 * 2
    buf = np.zeros((N, pad), dtype=np.uint8)
    buf[:, :L] = seq_u8
    return ((buf[:, 0::2] << 4) | (buf[:, 1::2] & 0x0F)).astype(np.uint8)


def unpack_nibbles(packed, L=249):
    N = len(packed)
    buf = np.empty((N, packed.shape[1] * 2), dtype=np.uint8)
    buf[:, 0::2] = packed >> 4
    buf[:, 1::2] = packed & 0x0F
    seq_u8 = np.ascontiguousarray(buf[:, :L], dtype=np.uint8)
    rc_map = np.array([3, 2, 1, 0, 4], dtype=np.uint8)
    rc_u8 = np.ascontiguousarray(rc_map[seq_u8[:, ::-1]], dtype=np.uint8)
    return seq_u8, rc_u8


def pext_mask_from_str(pat):
    assert pat == pat[::-1], f"Spaced seed must be palindrome: {pat}"
    S = len(pat)
    pm = 0
    for j, ch in enumerate(pat):
        if ch == "X":
            pm |= (3 << (2 * (S - 1 - j)))
    return np.uint32(pm)


def fast_kmeans(X, K, n_iter=10, seed=42):
    """Closed-form hierarchical K-means++ using BLAS sgemv/sgemm (zero gradient descent)."""
    rng = np.random.default_rng(seed)
    X = np.ascontiguousarray(X, dtype=np.float32)
    N, D = X.shape
    if N <= K:
        out = np.zeros((K, D), dtype=np.float32)
        out[:N] = X
        return out
    sub = X if N <= 44000 else X[rng.choice(N, size=44000, replace=False)]
    M = len(sub)
    s_norm2 = (sub * sub).sum(axis=1, keepdims=True)
    s_n1 = s_norm2[:, 0]

    if K <= 1024:
        cents = np.empty((K, D), dtype=np.float32)
        ck = sub[rng.integers(M)]
        cents[0] = ck
        d2 = np.maximum(np.float32(0.0), s_n1 + np.float32(np.dot(ck, ck)) - np.float32(2.0) * (sub @ ck))
        for k in range(1, K):
            p = d2 / (float(d2.sum()) + 1e-8)
            ck = sub[rng.choice(M, p=p)]
            cents[k] = ck
            d2 = np.minimum(d2, np.maximum(np.float32(0.0), s_n1 + np.float32(np.dot(ck, ck)) - np.float32(2.0) * (sub @ ck)))
    else:
        Kc = 128
        coarse = np.empty((Kc, D), dtype=np.float32)
        ck = sub[rng.integers(M)]
        coarse[0] = ck
        d2 = np.maximum(np.float32(0.0), s_n1 + np.float32(np.dot(ck, ck)) - np.float32(2.0) * (sub @ ck))
        for k in range(1, Kc):
            p = d2 / (float(d2.sum()) + 1e-8)
            ck = sub[rng.choice(M, p=p)]
            coarse[k] = ck
            d2 = np.minimum(d2, np.maximum(np.float32(0.0), s_n1 + np.float32(np.dot(ck, ck)) - np.float32(2.0) * (sub @ ck)))
        cn2 = (coarse * coarse).sum(axis=1)[None, :]
        dist_c = np.maximum(np.float32(0.0), s_norm2 + cn2 - np.float32(2.0) * (sub @ coarse.T))
        a_c = np.argmin(dist_c, axis=1)
        min_dc = dist_c[np.arange(M), a_c]
        cnt_c = np.maximum(np.bincount(a_c, minlength=Kc), 1)
        w_pt = (cnt_c[a_c] ** (-0.35)) * (1.0 + np.sqrt(min_dc / (np.median(min_dc) + 1e-6)))
        w_pt /= w_pt.sum()
        cents = sub[rng.choice(M, size=K, replace=False, p=w_pt)].copy()

    assign = np.empty(M, dtype=np.int32)
    for _ in range(n_iter):
        c_norm2 = (cents * cents).sum(axis=1)[None, :]
        cT = np.ascontiguousarray(cents.T, dtype=np.float32)
        for a0 in range(0, M, 10000):
            e0 = min(a0 + 10000, M)
            assign[a0:e0] = np.argmin(s_norm2[a0:e0] + c_norm2 - np.float32(2.0) * (sub[a0:e0] @ cT), axis=1)
        order = np.argsort(assign, kind="mergesort")
        a_sorted = assign[order]
        uniq, starts, counts = np.unique(a_sorted, return_index=True, return_counts=True)
        valid = counts > 3
        if np.any(valid):
            sums = np.add.reduceat(sub[order], starts, axis=0)
            cents[uniq[valid]] = (sums[valid] / counts[valid, None]).astype(np.float32)
    return cents


def build_static_e1_maps():
    m5, n5 = _cmap(5)
    m6, n6 = _cmap(6)
    m7, n7 = _cmap(7)
    m8, n8 = _cmap(8)
    at5 = np.array([all(x in "AT" for x in _c2s(c, 5)) for c in range(1024)], dtype=np.uint8)
    rm = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 7, 7: 6}
    mg, gc, ngc = np.zeros(32768, dtype=np.int32), {}, 0
    for m in range(8):
        for c in range(4096):
            g, rg = (m << 12) | c, (rm[m] << 12) | _rc(c, 6)
            cn = min(g, rg)
            if cn not in gc:
                gc[cn] = ngc
                ngc += 1
            mg[g] = gc[cn]
    return at5, m5, n5, m6, n6, m7, n7, m8, n8, mg, ngc


def build_126_gkm_maps():
    masks_pos = [(0,) + comb for comb in combinations(range(1, 10), 5)]
    pos_to_id = {m: idx for idx, m in enumerate(masks_pos)}
    rc_mask_id = np.zeros(126, dtype=np.int32)
    pext_masks = np.zeros(126, dtype=np.uint32)
    mask_span = np.zeros(126, dtype=np.int32)
    for idx, m in enumerate(masks_pos):
        S = m[-1]
        mask_span[idx] = S + 1
        rc_mask_id[idx] = pos_to_id[tuple(sorted(S - p for p in m))]
        pm = 0
        for j in m:
            pm |= (3 << (2 * (S - j)))
        pext_masks[idx] = np.uint32(pm)
    rc6 = np.array([_rc(c, 6) for c in range(4096)], dtype=np.int32)
    codes = np.arange(4096, dtype=np.int32)
    raw_pair = np.empty(126 * 4096, dtype=np.int32)
    for m in range(126):
        rm = int(rc_mask_id[m])
        raw_pair[m * 4096:(m + 1) * 4096] = np.minimum((m << 12) | codes, (rm << 12) | rc6)
    uniq, inv = np.unique(raw_pair, return_inverse=True)
    return pext_masks, mask_span, inv.astype(np.int32), len(uniq)


def build_32_helical_dimer_gkm8_masks():
    sym_pats = [
        "XXXXXXXX", "XXXX.XXXX", "XXXX..XXXX", "XXXX...XXXX",
        "XXXX....XXXX", "XXXX.....XXXX", "XXXX......XXXX", "XXXX.......XXXX",
        "XXX.XX.XXX", "XXX..XX..XXX", "XXX...XX...XXX",
        "XX.XXXX.XX", "XX..XXXX..XX", "XX...XXXX...XX",
        "X.XXXXXX.X", "X..XXXXXX..X",
    ]
    asym_bases = [
        "XXX.XXX.XX", "XXX..XXX..XX", "XXXX.XX.XX", "XXXX..XX..XX",
        "XXX.XXXX.X", "XXX..XXXX..X", "XXXXX..XXX", "XXXXX...XXX",
    ]
    pats = list(sym_pats)
    for a in asym_bases:
        pats.extend([a, a[::-1]])
    pat_to_id = {p: i for i, p in enumerate(pats)}
    rc_mask_id = np.zeros(32, dtype=np.int32)
    pext_masks = np.zeros(32, dtype=np.uint32)
    mask_span = np.zeros(32, dtype=np.int32)
    for idx, p in enumerate(pats):
        S = len(p)
        mask_span[idx] = S
        rc_mask_id[idx] = pat_to_id[p[::-1]]
        pm = 0
        for j, ch in enumerate(p):
            if ch == "X":
                pm |= (3 << (2 * (S - 1 - j)))
        pext_masks[idx] = np.uint32(pm)
    rc8 = np.array([_rc(c, 8) for c in range(65536)], dtype=np.int32)
    codes = np.arange(65536, dtype=np.int32)
    raw_pair = np.empty(32 * 65536, dtype=np.int32)
    for m in range(32):
        rm = int(rc_mask_id[m])
        raw_pair[m * 65536:(m + 1) * 65536] = np.minimum((m << 16) | codes, (rm << 16) | rc8)
    uniq, inv = np.unique(raw_pair, return_inverse=True)
    return pext_masks, mask_span, inv.astype(np.int32), len(uniq)


def build_exact_parity_dct15():
    F = np.zeros((15, 15), dtype=np.float64)
    w = np.arange(15, dtype=np.float64)
    F[0, :] = 1.0 / np.sqrt(15.0)
    for k in range(1, 15):
        F[k, :] = np.sqrt(2.0 / 15.0) * np.cos(np.pi * k * (w + 0.5) / 15.0)
        F[k, :] = 0.5 * (F[k, :] + F[k, ::-1]) if (k % 2 == 0) else 0.5 * (F[k, :] - F[k, ::-1])
    return np.ascontiguousarray(F, dtype=np.float32)


def build_e9a_static_tables():
    m7, _ = _cmap(7)
    tri_rep_cls = np.full(64, -1, dtype=np.int32)
    cls_map, n_cls = {}, 0
    for c in range(64):
        b0, b1, b2 = (c >> 4) & 3, (c >> 2) & 3, c & 3
        if b0 == b1 == b2:
            continue
        rots = [(b0 << 4) | (b1 << 2) | b2, (b1 << 4) | (b2 << 2) | b0, (b2 << 4) | (b0 << 2) | b1]
        cn = min(rots + [_rc(x, 3) for x in rots])
        if cn not in cls_map:
            cls_map[cn] = n_cls
            n_cls += 1
        tri_rep_cls[c] = cls_map[cn]
    return m7, tri_rep_cls


def extract_z3_win(Uw):
    U = Uw.astype(np.float32)
    mx = U.max(axis=1)
    best2 = mx.copy()
    pref = U[:, 0, :].copy()
    for w in range(3, 15):
        pref = np.maximum(pref, U[:, w - 3, :])
        best2 = np.maximum(best2, pref + U[:, w, :])
    mod2 = best2 - mx
    cf = (U[:, 6, :] + U[:, 7, :] + U[:, 8, :]) * (1.0 / 3.0) - 0.25 * (U[:, 0, :] + U[:, 1, :] + U[:, 13, :] + U[:, 14, :])
    lr_min = np.minimum(U[:, :7, :].max(axis=1), U[:, 8:, :].max(axis=1))
    return np.hstack([mx, mod2, cf, lr_min]).astype(np.float32)


# ======================================================================================
# 3. SIGN-CONCORDANT 2ND-ORDER MARKOV TRINUCLEOTIDE PWM & ARCHETYPE DISCOVERY
# ======================================================================================

def _screen_7mer_and_3gap6(seq_u8, rc_u8, targets_mat):
    N = len(seq_u8)
    C_t = targets_mat.shape[1]
    tc = (targets_mat - targets_mat.mean(0, keepdims=True)).astype(np.float64)
    t_std = tc.std(0) + 1e-8
    cnt7 = np.zeros(16384, dtype=np.float64)
    sum7 = np.zeros((C_t, 16384), dtype=np.float64)
    cntg = np.zeros(12288, dtype=np.float64)
    sumg = np.zeros((C_t, 12288), dtype=np.float64)

    for s0 in range(0, N, 32768):
        e0 = min(s0 + 32768, N)
        t_chunk = tc[s0:e0]
        for arr in (seq_u8[s0:e0, 48:201], rc_u8[s0:e0, 48:201]):
            v = (arr <= 3)
            a32 = arr.astype(np.int32)
            ok7 = v[:, :-6] & v[:, 1:-5] & v[:, 2:-4] & v[:, 3:-3] & v[:, 4:-2] & v[:, 5:-1] & v[:, 6:]
            c7 = (a32[:, :-6] << 12) | (a32[:, 1:-5] << 10) | (a32[:, 2:-4] << 8) | (a32[:, 3:-3] << 6) | (a32[:, 4:-2] << 4) | (a32[:, 5:-1] << 2) | a32[:, 6:]
            fk7 = c7[ok7]
            cnt7 += np.bincount(fk7, minlength=16384)
            for ch in range(C_t):
                sum7[ch] += np.bincount(fk7, weights=np.broadcast_to(t_chunk[:, ch:ch + 1], c7.shape)[ok7], minlength=16384)

            ok0 = v[:, :-7] & v[:, 1:-6] & v[:, 2:-5] & v[:, 5:-2] & v[:, 6:-1] & v[:, 7:]
            cg0 = (a32[:, :-7] << 10) | (a32[:, 1:-6] << 8) | (a32[:, 2:-5] << 6) | (a32[:, 5:-2] << 4) | (a32[:, 6:-1] << 2) | a32[:, 7:]
            fk0 = cg0[ok0]
            cntg[:4096] += np.bincount(fk0, minlength=4096)
            for ch in range(C_t):
                sumg[ch, :4096] += np.bincount(fk0, weights=np.broadcast_to(t_chunk[:, ch:ch + 1], cg0.shape)[ok0], minlength=4096)

            ok1 = v[:, :-8] & v[:, 1:-7] & v[:, 2:-6] & v[:, 6:-2] & v[:, 7:-1] & v[:, 8:]
            cg1 = (a32[:, :-8] << 10) | (a32[:, 1:-7] << 8) | (a32[:, 2:-6] << 6) | (a32[:, 6:-2] << 4) | (a32[:, 7:-1] << 2) | a32[:, 8:]
            fk1 = cg1[ok1]
            cntg[4096:8192] += np.bincount(fk1, minlength=4096)
            for ch in range(C_t):
                sumg[ch, 4096:8192] += np.bincount(fk1, weights=np.broadcast_to(t_chunk[:, ch:ch + 1], cg1.shape)[ok1], minlength=4096)

            ok2 = v[:, :-9] & v[:, 1:-8] & v[:, 6:-3] & v[:, 7:-2] & v[:, 8:-1] & v[:, 9:]
            cg2 = (a32[:, :-9] << 10) | (a32[:, 1:-8] << 8) | (a32[:, 6:-3] << 6) | (a32[:, 7:-2] << 4) | (a32[:, 8:-1] << 2) | a32[:, 9:]
            fk2 = cg2[ok2]
            cntg[8192:12288] += np.bincount(fk2, minlength=4096)
            for ch in range(C_t):
                sumg[ch, 8192:12288] += np.bincount(fk2, weights=np.broadcast_to(t_chunk[:, ch:ch + 1], cg2.shape)[ok2], minlength=4096)

    return cnt7, sum7 / (np.sqrt(cnt7 + 25.0)[None, :] * t_std[:, None]), cntg, sumg / (np.sqrt(cntg + 25.0)[None, :] * t_std[:, None])


def discover_sign_concordant_trinuc_pwms(lib, seq_u8, rc_u8, y_trn, p1_oof=None, M_total=N_PWM):
    N, L = seq_u8.shape
    d, h = y_trn[:, 0].astype(np.float32), y_trn[:, 1].astype(np.float32)
    dh, hh = np.maximum(0.0, d - 1.2), np.maximum(0.0, h - 1.2)
    if p1_oof is not None:
        rd, rh = d - p1_oof[:, 0], h - p1_oof[:, 1]
        cr_d = (d > 1.8).astype(np.float32) - ((p1_oof[:, 0] > 0.35) & (d < -0.3)).astype(np.float32)
        cr_h = (h > 1.8).astype(np.float32) - ((p1_oof[:, 1] > 0.35) & (h < -0.3)).astype(np.float32)
    else:
        rd, rh = d, h
        cr_d = (d > 1.8).astype(np.float32) - (d < -1.0).astype(np.float32)
        cr_h = (h > 1.8).astype(np.float32) - (h < -1.0).astype(np.float32)

    cnt7, z7, cntg, zg = _screen_7mer_and_3gap6(seq_u8, rc_u8, np.column_stack([d, h, dh, hh, rd, rh, cr_d, cr_h]))
    rc7 = np.array([_rc(c, 7) for c in range(16384)], dtype=np.int32)
    rc6 = np.array([_rc(c, 6) for c in range(4096)], dtype=np.int32)
    rc_g = np.arange(12288, dtype=np.int32)
    rc_g[:4096] = rc6
    rc_g[4096:8192] = 4096 + rc6

    s7_str = [_c2s(c, 7) for c in range(16384)]
    sg_str = [_c2s(c & 4095, 6) for c in range(12288)]
    is_homopoly = lambda s: any(b * 6 in s for b in "ACGT")

    def shares_5mer(a, b):
        b_rc = b.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        sub_a = {a[j:j + 5] for j in range(len(a) - 4)}
        return any(t[i:i + 5] in sub_a for t in (b, b_rc) for i in range(len(t) - 4))

    zd, zh, zdh, zhh, zrd, zrh, zcrd, zcrh = z7[0], z7[1], z7[2], z7[3], z7[4], z7[5], z7[6], z7[7]
    buckets_7 = [
        (0, -(np.maximum(zd, zdh) - 0.45 * zh), 18, zd, +1.0),
        (1, -(np.maximum(zh, zhh) - 0.45 * zd), 18, zh, +1.0),
        (3, np.minimum(zd, zcrd), 18, zcrd, -1.0),
        (4, np.minimum(zh, zcrh), 14, zcrh, -1.0),
        (2, -0.71 * (zd + zh), 14, 0.71 * (zd + zh), +1.0),
        (0, -zdh, 22, zdh, +1.0),
        (1, -zhh, 22, zhh, +1.0),
        (0, -zd, 18, zd, +1.0),
        (1, -zh, 18, zh, +1.0),
        (5, -np.maximum(zrd, zcrd), 14, zrd, +1.0),
        (6, -np.maximum(zrh, zcrh), 12, zrh, +1.0),
    ]

    seeds, roles, stypes, s_zvec, s_sdir = [], [], [], [], []
    kept_by_sign = {+1.0: [], -1.0: []}
    used_c7 = set()
    gaf_7_kept = False
    n_gapped_budget = 32
    for rl, sc_v, qt, zv, sdir in buckets_7:
        ad = 0
        for c in np.argsort(sc_v):
            c = int(c)
            cn = min(c, int(rc7[c]))
            s7c = s7_str[c]
            if (sdir, cn) in used_c7 or cnt7[c] < 45 or is_homopoly(s7c):
                continue
            if len({s7c[j:j + 2] for j in range(6)}) <= 2:
                if sdir > 0 and (set(s7c) == {"G", "A"} or set(s7c) == {"C", "T"}) and not gaf_7_kept:
                    gaf_7_kept = True
                else:
                    continue
            if any(shares_5mer(s7c, p) for p in kept_by_sign[sdir]):
                continue
            used_c7.add((sdir, cn))
            kept_by_sign[sdir].append(s7c)
            seeds.append(c); roles.append(rl); stypes.append(0); s_zvec.append(zv); s_sdir.append(sdir)
            ad += 1
            if ad >= qt or len(seeds) >= M_total - n_gapped_budget:
                break
        if len(seeds) >= M_total - n_gapped_budget:
            break

    zgd, zgh, zgcrd, zgcrh = zg[0], zg[1], zg[6], zg[7]
    buckets_g = [
        (0, -np.maximum(zgd, zgcrd), 12, zgd, +1.0),
        (1, -np.maximum(zgh, zgcrh), 10, zgh, +1.0),
        (3, zgcrd, 6, zgcrd, -1.0),
        (4, zgcrh, 4, zgcrh, -1.0),
    ]
    used_cg = set()
    for rl, sc_v, qt, zv, sdir in buckets_g:
        ad = 0
        for c in np.argsort(sc_v):
            c = int(c)
            cn = min(c, int(rc_g[c]))
            s6c = sg_str[c]
            if cn in used_cg or cntg[c] < 45 or len({s6c[j:j + 2] for j in range(5)}) <= 2 or is_homopoly(s6c):
                continue
            if any(shares_5mer(s6c, p) for p in kept_by_sign[sdir]):
                continue
            gm = c >> 12
            if any((old >> 12) == gm and bin((((c ^ old) | ((c ^ old) >> 1)) & 0x0555)).count("1") <= 1 for old in used_cg):
                continue
            used_cg.add(cn)
            seeds.append(c); roles.append(rl); stypes.append(1); s_zvec.append(zv); s_sdir.append(sdir)
            ad += 1
            if ad >= qt or len(seeds) >= M_total:
                break
        if len(seeds) >= M_total:
            break

    M = len(seeds)
    strength = np.array([
        float(s_sdir[m] * s_zvec[m][seeds[m]]) if stypes[m] == 0 else 0.92 * float(s_sdir[m] * s_zvec[m][seeds[m]])
        for m in range(M)
    ])
    role_groups = {0: [], 1: [], 2: [], 3: [], 4: []}
    for m in range(M):
        rg = 0 if roles[m] == 5 else (1 if roles[m] == 6 else roles[m])
        role_groups[rg].append(m)
    for rg in role_groups:
        role_groups[rg].sort(key=lambda m: -strength[m])

    rr_sched = [0, 1, 0, 3, 1, 2, 4]
    ptr_rg = {rg: 0 for rg in role_groups}
    perm = []
    while len(perm) < M:
        prog = False
        for rg in rr_sched:
            if ptr_rg[rg] < len(role_groups[rg]):
                perm.append(role_groups[rg][ptr_rg[rg]])
                ptr_rg[rg] += 1
                prog = True
                if len(perm) == M:
                    break
        if not prog:
            break
    seeds = [seeds[i] for i in perm]
    roles = [roles[i] for i in perm]
    stypes = [stypes[i] for i in perm]
    s_zvec = [s_zvec[i] for i in perm]
    s_sdir = [s_sdir[i] for i in perm]

    adj7 = [[] for _ in range(16384)]
    adjg = [[] for _ in range(12288)]
    c7_all = np.arange(16384, dtype=np.uint32)
    cg_all = np.arange(4096, dtype=np.uint32)
    for m in range(M):
        zv, sdir = s_zvec[m], s_sdir[m]
        if stypes[m] == 0:
            sd0 = np.uint32(seeds[m])
            df = c7_all ^ sd0
            bdiff = (df | (df >> 1)) & np.uint32(0x1555)
            mm = sum(((bdiff >> (2 * j)) & 1) for j in range(7))
            signed_z = sdir * zv
            adj7[int(sd0)].append((m, 1.0))
            for nb in np.where((mm == 1) & (signed_z >= -0.6))[0]:
                adj7[int(nb)].append((m, 0.88 if signed_z[nb] >= 2.0 else 0.78))
            for nb in np.where((mm == 2) & (signed_z >= 0.85))[0]:
                adj7[int(nb)].append((m, 0.20))
        else:
            cg0 = seeds[m]
            gm_off = (cg0 >> 12) * 4096
            df = cg_all ^ np.uint32(cg0 & 4095)
            bdiff = (df | (df >> 1)) & np.uint32(0x0555)
            mm = sum(((bdiff >> (2 * j)) & 1) for j in range(6))
            signed_z = sdir * zv[gm_off:gm_off + 4096]
            adjg[cg0].append((m, 1.0))
            for nb in np.where((mm == 1) & (signed_z >= 0.5))[0]:
                adjg[gm_off + int(nb)].append((m, 0.55))

    def pack_csr(adj):
        head = np.zeros(len(adj) + 1, dtype=np.int32)
        mids, ws = [], []
        for k, lst in enumerate(adj):
            head[k + 1] = head[k] + len(lst)
            for mid, w in lst:
                mids.append(mid); ws.append(w)
        if not mids:
            mids, ws = [0], [0.0]
        return head, np.array(mids, dtype=np.int32), np.array(ws, dtype=np.float32)

    h7_head, h7_mid, h7_w = pack_csr(adj7)
    hg_head, hg_mid, hg_w = pack_csr(adjg)

    yds = (d - d.mean()) / (d.std() + 1e-8)
    yhs = (h - h.mean()) / (h.std() + 1e-8)
    rds = (rd - rd.mean()) / (rd.std() + 1e-8)
    rhs = (rh - rh.mean()) / (rh.std() + 1e-8)
    rw = np.ascontiguousarray(np.column_stack([
        np.maximum(0.0, yds - 0.30 * yhs - 0.65),
        np.maximum(0.0, yhs - 0.30 * yds - 0.65),
        np.maximum(0.0, 0.71 * (yds + yhs) - 0.70),
        np.maximum(0.0, np.maximum(-yds - 0.65, -1.5 * cr_d)),
        np.maximum(0.0, np.maximum(-yhs - 0.65, -1.5 * cr_h)),
        np.maximum(0.0, rds - 0.65),
        np.maximum(0.0, rhs - 0.65),
    ]), dtype=np.float32)
    roles_arr = np.array(roles, dtype=np.int32)

    fg_tr = np.zeros((M, 10, 64), dtype=np.float64)
    bg_tr = np.zeros((M, 10, 64), dtype=np.float64)
    lib.build_trinuc_pwms(
        _ptr(np.ascontiguousarray(seq_u8, np.uint8)), _ptr(np.ascontiguousarray(rc_u8, np.uint8)), N, L,
        _ptr(rw), rw.shape[1], _ptr(roles_arr),
        _ptr(h7_head), _ptr(h7_mid), _ptr(h7_w), _ptr(hg_head), _ptr(hg_mid), _ptr(hg_w),
        M, _ptr(fg_tr), _ptr(bg_tr)
    )

    bf = np.array([(seq_u8 == b).mean() for b in range(4)], dtype=np.float64)
    bf /= bf.sum()
    dp2 = (bf[:, None] * bf[None, :]).reshape(4, 4)
    tp3 = (bf[:, None, None] * bf[None, :, None] * bf[None, None, :]).reshape(4, 4, 4)

    lL = np.full((M, 4097), -50.0, dtype=np.float32)
    lM = np.full((M, 257), -50.0, dtype=np.float32)
    lR = np.full((M, 4097), -50.0, dtype=np.float32)
    cd6 = np.arange(4096)
    b6 = np.stack([(cd6 >> (2 * (5 - j))) & 3 for j in range(6)], axis=1)
    cd4 = np.arange(256)
    b4 = np.stack([(cd4 >> (2 * (3 - j))) & 3 for j in range(4)], axis=1)

    for m in range(M):
        ft = fg_tr[m].reshape(10, 4, 4, 4)
        bt = bg_tr[m].reshape(10, 4, 4, 4)
        fm, bm = np.zeros((12, 4)), np.zeros((12, 4))
        for j in range(10):
            fm[j] = ft[j].sum(axis=(1, 2)); bm[j] = bt[j].sum(axis=(1, 2))
        fm[10] = ft[9].sum(axis=(0, 2)); bm[10] = bt[9].sum(axis=(0, 2))
        fm[11] = ft[9].sum(axis=(0, 1)); bm[11] = bt[9].sum(axis=(0, 1))

        fd, bd = np.zeros((11, 4, 4)), np.zeros((11, 4, 4))
        for j in range(10):
            fd[j] = ft[j].sum(axis=2); bd[j] = bt[j].sum(axis=2)
        fd[10] = ft[9].sum(axis=0); bd[10] = bt[9].sum(axis=0)

        p1 = (fm + 12.0 * bf[None, :]) / (fm + 12.0 * bf[None, :]).sum(1, keepdims=True)
        q1 = 0.25 * ((bm + 20.0 * bf[None, :]) / (bm + 20.0 * bf[None, :]).sum(1, keepdims=True)) + 0.75 * bf[None, :]
        L1 = np.log(p1 / q1)
        L1 -= (L1 * bf[None, :]).sum(1, keepdims=True)

        p2 = (fd + 20.0 * dp2[None, :, :]) / (fd + 20.0 * dp2[None, :, :]).sum(axis=(1, 2), keepdims=True)
        q2 = 0.25 * ((bd + 28.0 * dp2[None, :, :]) / (bd + 28.0 * dp2[None, :, :]).sum(axis=(1, 2), keepdims=True)) + 0.75 * dp2[None, :, :]
        D2 = 0.35 * (np.log(p2 / np.maximum(p1[:-1, :, None] * p1[1:, None, :], 1e-8)) - np.log(q2 / np.maximum(q1[:-1, :, None] * q1[1:, None, :], 1e-8)))
        D2 -= (D2 * dp2[None, :, :]).sum(axis=(1, 2), keepdims=True)

        p3 = (ft + 36.0 * tp3[None, :, :, :]) / (ft + 36.0 * tp3[None, :, :, :]).sum(axis=(1, 2, 3), keepdims=True)
        q3 = 0.25 * ((bt + 48.0 * tp3[None, :, :, :]) / (bt + 48.0 * tp3[None, :, :, :]).sum(axis=(1, 2, 3), keepdims=True)) + 0.75 * tp3[None, :, :, :]
        p3_m1 = np.maximum(p2[:-1, :, :, None] * p2[1:, None, :, :] / np.maximum(p1[1:-1, None, :, None], 1e-8), 1e-8)
        q3_m1 = np.maximum(q2[:-1, :, :, None] * q2[1:, None, :, :] / np.maximum(q1[1:-1, None, :, None], 1e-8), 1e-8)
        T3 = 0.24 * (np.log(p3 / p3_m1) - np.log(q3 / q3_m1))
        T3 -= (T3 * tp3[None, :, :, :]).sum(axis=(1, 2, 3), keepdims=True)

        dp_v = L1[0, :, None] + L1[1, None, :] + D2[0]
        for j in range(10):
            dp_v = (dp_v[:, :, None] + L1[j + 2, None, None, :] + D2[j + 1, None, :, :] + T3[j]).max(axis=0)
        sf_v = 9.6 / max(float(dp_v.max()), 1.0)
        L1 *= sf_v; D2 *= sf_v; T3 *= sf_v

        lL[m, :4096] = sum(L1[j, b6[:, j]] for j in range(6)) + sum(D2[j, b6[:, j], b6[:, j + 1]] for j in range(5)) + sum(T3[j, b6[:, j], b6[:, j + 1], b6[:, j + 2]] for j in range(4))
        lM[m, :256] = D2[5, b4[:, 1], b4[:, 2]] + T3[4, b4[:, 0], b4[:, 1], b4[:, 2]] + T3[5, b4[:, 1], b4[:, 2], b4[:, 3]]
        lR[m, :4096] = sum(L1[j + 6, b6[:, j]] for j in range(6)) + sum(D2[j + 6, b6[:, j], b6[:, j + 1]] for j in range(5)) + sum(T3[j + 6, b6[:, j], b6[:, j + 1], b6[:, j + 2]] for j in range(4))

    roles_5 = np.where(roles_arr == 5, 0, np.where(roles_arr == 6, 1, roles_arr)).astype(np.int32)
    return lL, lM, lR, np.ascontiguousarray(roles_5, np.int32), M


def build_cis_regulatory_archetypes(seq_u8, rc_u8, y, n_per_group=16, seed=42):
    N = len(seq_u8)
    k3_core = np.zeros((N, 64), dtype=np.float32)
    k3_full = np.zeros((N, 64), dtype=np.float32)
    for arr in (seq_u8, rc_u8):
        v = (arr <= 3)
        ok = v[:, :-2] & v[:, 1:-1] & v[:, 2:]
        c3 = (arr[:, :-2].astype(np.int32) << 4) | (arr[:, 1:-1].astype(np.int32) << 2) | arr[:, 2:].astype(np.int32)
        c3_m = np.where(ok, c3, 64)
        for s in range(0, N, 32768):
            e = min(s + 32768, N)
            cm = c3_m[s:e]
            cc = cm[:, 68:179]
            for code in range(64):
                k3_full[s:e, code] += (cm == code).sum(axis=1)
                k3_core[s:e, code] += (cc == code).sum(axis=1)

    desc = np.hstack([np.log1p(k3_core), np.log1p(k3_full)])
    desc = (desc - desc.mean(0, keepdims=True)) / (desc.std(0, keepdims=True) + 1e-5)
    ew, ev = np.linalg.eigh((desc.T @ desc) / N + 1e-4 * np.eye(desc.shape[1], dtype=np.float32))
    top16 = np.argsort(-ew)[:16]
    U16 = ((desc @ ev[:, top16]) / np.sqrt(np.maximum(ew[top16], 1e-4))[None, :]).astype(np.float32)

    d, h = y[:, 0].astype(np.float32), y[:, 1].astype(np.float32)
    base_t = [
        d, h,
        (d > 0.5).astype(np.float32), (h > 0.5).astype(np.float32),
        (d > 1.5).astype(np.float32), (h > 1.5).astype(np.float32),
        np.maximum(0.0, d - 0.8), np.maximum(0.0, h - 0.8),
        np.maximum(0.0, d - 2.0), np.maximum(0.0, h - 2.0),
        np.minimum(0.0, d + 0.6), np.minimum(0.0, h + 0.6),
        d - 0.55 * h, np.maximum(d, h),
    ]
    u_norm2 = (U16**2).sum(axis=1, keepdims=True)
    arch_cols = []
    groups = [
        (d > 1.1, np.maximum(0.0, d - 0.3)),
        (h > 1.1, np.maximum(0.0, h - 0.3)),
        ((d > 1.8) | (h > 1.8), np.maximum(0.0, np.maximum(d, h) - 0.8)),
        ((d < -0.25) & (h < -0.25) & (U16[:, 0] > np.median(U16[:, 0]) - 0.5), np.maximum(0.0, -0.1 - np.maximum(d, h))),
    ]
    for gi, (mask, weight) in enumerate(groups):
        cents = fast_kmeans(U16[np.where(mask)[0]], n_per_group, n_iter=10, seed=seed + gi)
        dist2 = np.maximum(0.0, u_norm2 + (cents**2).sum(1)[None, :] - 2.0 * (U16 @ cents.T))
        rbf = np.exp(-0.08 * dist2)
        rbf /= (rbf.sum(axis=1, keepdims=True) + 1e-6)
        arch_cols.append((rbf * weight[:, None]).astype(np.float32))
    return np.ascontiguousarray(np.hstack([np.column_stack(base_t)] + arch_cols), dtype=np.float32)


# ======================================================================================
# 4. SAMPLE-SIZE SCALE-INVARIANT 4-CHROMOSOME GRAM RIDGE SOLVERS
# ======================================================================================

def _load_train_unique():
    tr = np.load(os.path.join(DATA_DIR, "train_packed.npz"))
    half = len(tr["seq_u8"]) // 2
    return (
        np.ascontiguousarray(tr["seq_u8"][:half], np.uint8),
        np.ascontiguousarray(tr["rc_u8"][:half], np.uint8),
        np.ascontiguousarray(tr["y"][:half], np.float32),
        np.ascontiguousarray(tr["folds"][:half], np.int32),
    )


def solve_scaled_gram(G, H, sx, sy, nr, lambdas, pen_vec=None, var_floor=1e-10):
    """Closed-form Cholesky Ridge solver scaling lambda proportionally to nr / N_REF for exact OOF/Full scale parity."""
    D = G.shape[0]
    mu = (sx / nr).astype(np.float64)
    my = (sy / nr).astype(np.float64)
    Gc = 0.5 * (G + G.T)
    Gc -= nr * np.outer(mu, mu)
    Hc = H - np.outer(mu, sy)
    vr = np.maximum(np.diag(Gc) / nr, 0.0)
    isd = 1.0 / np.sqrt(vr + var_floor) if var_floor >= 1e-4 else (1.0 / np.sqrt(np.maximum(vr, var_floor)))
    Gc *= isd[:, None]
    Gc *= isd[None, :]
    Hn = Hc * isd[:, None]
    di = np.arange(D)
    bd = np.maximum(Gc[di, di].copy(), 0.0)
    pm = np.ones(D, dtype=np.float64) if pen_vec is None else pen_vec.astype(np.float64)
    scale = float(nr) / N_REF
    out = {}
    try:
        Gn32_base = np.asarray(Gc, dtype=np.float32, order="F")
        Gn32 = np.empty((D, D), dtype=np.float32, order="F")
        Hn32 = np.asarray(Hn, dtype=np.float32, order="F")
        bd32 = bd.astype(np.float32)
        pm32 = pm.astype(np.float32)
        for l in lambdas:
            np.copyto(Gn32, Gn32_base)
            Gn32[di, di] = bd32 + np.float32(float(l) * scale) * pm32
            c_fac, low = cho_factor(Gn32, lower=False, overwrite_a=True, check_finite=False)
            Wn = cho_solve((c_fac, low), Hn32, overwrite_b=False, check_finite=False).astype(np.float64)
            Wr = (Wn * isd[:, None]).astype(np.float32)
            out[l] = (Wr, (my - mu @ Wr).astype(np.float32))
    except np.linalg.LinAlgError:
        Gn_f = np.empty((D, D), dtype=np.float64, order="F")
        Hn_f = np.asarray(Hn, dtype=np.float64, order="F")
        for l in lambdas:
            np.copyto(Gn_f, Gc)
            Gn_f[di, di] = bd + (float(l) * scale) * pm
            c_fac, low = cho_factor(Gn_f, lower=False, overwrite_a=True, check_finite=False)
            Wn = cho_solve((c_fac, low), Hn_f, overwrite_b=False, check_finite=False)
            Wr = (Wn * isd[:, None]).astype(np.float32)
            out[l] = (Wr, (my - mu @ Wr).astype(np.float32))
    return out


def solve_4chr_rkhs_cv(build_batch_fn, N_trn, y_trn, folds, lambdas, pen_fn=None, label="", chunk=8192):
    t_s = time.time()
    sub_i = np.linspace(0, N_trn - 1, min(4096, N_trn), dtype=np.int32)
    Ph_sub = build_batch_fn(sub_i).copy()
    P = Ph_sub.shape[1]
    mu0 = Ph_sub.mean(0, keepdims=True).astype(np.float32)
    isd0 = (np.float32(1.0) / np.sqrt(Ph_sub.var(0, keepdims=True) + np.float32(0.004))).astype(np.float32)
    del Ph_sub

    def norm_batch(idx):
        Ph = build_batch_fn(idx)
        np.subtract(Ph, mu0, out=Ph)
        np.multiply(Ph, isd0, out=Ph)
        return Ph

    pen = np.ones(P, np.float32) if pen_fn is None else pen_fn(P)
    Gs, Hs, sxs, sys_l, ns = [], [], [], [], []
    G_all = np.zeros((P, P), np.float64)
    G_fold = np.zeros((P, P), np.float64)
    G_f32 = np.zeros((P, P), np.float32)
    for fid in (0, 1, 2, 3):
        ms = np.where(folds == fid)[0]
        G_fold.fill(0.0); H = np.zeros((P, 2), np.float64); sx = np.zeros(P, np.float64)
        for a in range(0, len(ms), chunk):
            idx = ms[a:a + chunk]
            Ph = norm_batch(idx)
            G_f32[:] = Ph.T @ Ph
            G_fold += G_f32
            H += (y_trn[idx].astype(np.float32).T @ Ph).T.astype(np.float64)
            sx += Ph.sum(0, dtype=np.float64)
        G_all += G_fold
        Gs.append(G_fold.astype(np.float32)); Hs.append(H); sxs.append(sx); sys_l.append(y_trn[ms].sum(0, dtype=np.float64)); ns.append(len(ms))
    del G_fold, G_f32
    H_all, sx_all, sy_all, N_all = sum(Hs), sum(sxs), sum(sys_l), sum(ns)

    oof_by_l = {l: np.empty((N_all, 2), np.float32) for l in lambdas}
    for fid in (0, 1, 2, 3):
        ms = np.where(folds == fid)[0]
        mk = solve_scaled_gram(G_all - Gs[fid], H_all - Hs[fid], sx_all - sxs[fid], sy_all - sys_l[fid], N_all - ns[fid], lambdas, pen, var_floor=0.025)
        Wc = np.ascontiguousarray(np.hstack([mk[l][0] for l in lambdas]), np.float32)
        bc = np.concatenate([mk[l][1] for l in lambdas])
        for a in range(0, len(ms), chunk):
            idx = ms[a:a + chunk]
            pr = norm_batch(idx) @ Wc + bc
            for li, l in enumerate(lambdas):
                oof_by_l[l][idx] = pr[:, 2 * li:2 * li + 2]
    del Gs

    best_l = [max(lambdas, key=lambda l: pearsonr(oof_by_l[l][:, c], y_trn[:, c])[0]) for c in range(2)]
    oof_best = np.column_stack([oof_by_l[best_l[0]][:, 0], oof_by_l[best_l[1]][:, 1]]).astype(np.float32)
    fm = solve_scaled_gram(G_all, H_all, sx_all, sy_all, N_all, sorted(set(best_l)), pen, var_floor=0.025)
    W_norm = np.column_stack([fm[best_l[0]][0][:, 0], fm[best_l[1]][0][:, 1]]).astype(np.float64)
    b_norm = np.array([fm[best_l[0]][1][0], fm[best_l[1]][1][1]], np.float64)
    # Fold (mu0, isd0) directly into raw weights so inference does one clean Ph @ W_raw + b_raw!
    W_raw = np.ascontiguousarray((W_norm * isd0.T.astype(np.float64)).astype(np.float32))
    b_raw = (b_norm - (mu0.ravel().astype(np.float64) * isd0.ravel().astype(np.float64)) @ W_norm).astype(np.float32)

    rd, rh = pearsonr(oof_best[:, 0], y_trn[:, 0])[0], pearsonr(oof_best[:, 1], y_trn[:, 1])[0]
    print(f"  [{label} (P={P}, lam={best_l}, {time.time()-t_s:.1f}s)] 4-Chr Train OOF=({rd:.5f}, {rh:.5f}, Mean={0.5*(rd+rh):.5f})")
    return oof_best, W_raw, b_raw


# ======================================================================================
# 5. FOUR-STAGE CLOSED-FORM FITTING PIPELINE ACROSS ALL 201,148 UNIQUE TRAIN LOCI
# ======================================================================================

def _discover_e1_dict(lib, maps, seq_u8, rc_u8, y_trn, p1_prev_oof=None, wave2=False):
    at5, m5, n5, m6, n6, m7, n7, m8, n8, mg, ngc = maps
    N, L = seq_u8.shape
    lL, lM256, lR, roles5, M = discover_sign_concordant_trinuc_pwms(lib, seq_u8, rc_u8, y_trn, p1_oof=p1_prev_oof, M_total=N_PWM)

    yd = (y_trn[:, 0] - y_trn[:, 0].mean()).astype(np.float32)
    yh = (y_trn[:, 1] - y_trn[:, 1].mean()).astype(np.float32)
    if wave2 and p1_prev_oof is not None:
        ydh = np.maximum(0., y_trn[:, 0] - p1_prev_oof[:, 0]); ydh = (ydh - ydh.mean()).astype(np.float32)
        yhh = np.maximum(0., y_trn[:, 1] - p1_prev_oof[:, 1]); yhh = (yhh - yhh.mean()).astype(np.float32)
        r_dev = 0.58
    else:
        ydh = np.maximum(0., y_trn[:, 0] - 1.2); ydh = (ydh - ydh.mean()).astype(np.float32)
        yhh = np.maximum(0., y_trn[:, 1] - 1.2); yhh = (yhh - yhh.mean()).astype(np.float32)
        r_dev = 0.50

    o6, o7, o8, og = np.zeros((3, n6)), np.zeros((5, n7)), np.zeros((3, n8)), np.zeros((3, 32768))
    lib.screen_kmers_e1(_ptr(seq_u8), _ptr(rc_u8), N, L, _ptr(yd), _ptr(yh), _ptr(ydh), _ptr(yhh),
                        _ptr(m6), n6, _ptr(m7), n7, _ptr(m8), n8, _ptr(o6), _ptr(o7), _ptr(o8), _ptr(og))

    def ptop(sx, d1, d2, k, h1=None, h2=None):
        d0 = np.sqrt(sx + 20.)
        z1, z2 = np.abs(d1) / d0 / (yd.std() + 1e-8), np.abs(d2) / d0 / (yh.std() + 1e-8)
        if h1 is not None:
            z1 = np.maximum(z1, np.abs(h1) / d0 / (ydh.std() + 1e-8))
            z2 = np.maximum(z2, np.abs(h2) / d0 / (yhh.std() + 1e-8))
        kd = int(r_dev * k)
        ch = list(dict.fromkeys(list(np.argsort(-z1)[:kd]) + list(np.argsort(-z2)[:k - kd])))
        st = set(ch)
        for j in np.argsort(-np.maximum(z1, z2)):
            if len(ch) >= k:
                break
            if int(j) not in st:
                ch.append(int(j)); st.add(int(j))
        return np.array(ch[:k], np.int32)

    t6z = ptop(o6[0], o6[1], o6[2], TOP_K6Z)
    t7 = ptop(o7[0], o7[1], o7[2], TOP_K7, o7[3], o7[4])
    t8 = ptop(o8[0], o8[1], o8[2], TOP_K8)
    tgk = ptop(np.bincount(mg, og[0], ngc), np.bincount(mg, og[1], ngc), np.bincount(mg, og[2], ngc), TOP_GKM)

    def lmp(na, tp, mp):
        lt = np.full(na, -1, np.int32)
        lt[tp] = np.arange(len(tp), dtype=np.int32)
        return np.ascontiguousarray(lt[mp], np.int32)

    b0 = 140
    b1 = b0 + M * 15
    b2 = b1 + 990 + 406 + 600 + 4
    b3 = b2 + n5 + n6 + 2 * len(t6z)
    b4 = b3 + len(t7) + len(t8) + len(tgk)
    pen = np.ones(b4, np.float32)
    pen[:b0] = 0.15; pen[b0:b1] = 0.34; pen[b1:b2] = 1.15; pen[b2:b3] = 1.60; pen[b3:b4] = 2.00

    return {
        "lL": lL, "lM256": lM256, "lR": lR, "roles": roles5, "M": M,
        "at5": at5, "m5": m5, "n5": n5, "m6": m6, "n6": n6,
        "t6z": t6z, "t7": t7, "t8": t8, "tgk": tgk,
        "s6z": lmp(n6, t6z, m6), "k6z": len(t6z),
        "s7": lmp(n7, t7, m7), "k7": len(t7),
        "s8": lmp(n8, t8, m8), "k8": len(t8),
        "sg": lmp(ngc, tgk, mg),
        "D": b4, "D_Z": 4 * M + 64 + 40, "pen": pen,
        "slices": [(0, b0), (b0, b1), (b1, b2), (b2, b3), (b3, b4)],
    }


def _solve_e1_wb(st, G, H, sx, sy, nr):
    lams = [2500., 7500., 22000., 65000.]
    models = solve_scaled_gram(G, H, sx, sy, nr, lams, st["pen"], var_floor=1e-11)
    mu = sx / nr
    D, C = G.shape[0], H.shape[1]
    slices = st["slices"]
    W_ref = np.column_stack([models[22000.][0][:, 0], models[7500.][0][:, 1]])
    W_sb = np.zeros((D, 2 * len(slices)), np.float32)
    b_sb = np.zeros(2 * len(slices), np.float32)
    for kb, (sb, eb) in enumerate(slices):
        W_sb[sb:eb, 2 * kb] = W_ref[sb:eb, 0]
        b_sb[2 * kb] = -float(mu[sb:eb] @ W_ref[sb:eb, 0])
        W_sb[sb:eb, 2 * kb + 1] = W_ref[sb:eb, 1]
        b_sb[2 * kb + 1] = -float(mu[sb:eb] @ W_ref[sb:eb, 1])
    lam_per_c = [22000., 7500., 65000., 65000., 65000., 65000., 22000., 2500., 22000., 7500., 65000., 65000., 22000., 7500.]
    Wf = np.ascontiguousarray(np.hstack([np.column_stack([models[lam_per_c[c]][0][:, c] for c in range(C)]), W_sb]), np.float32)
    bf = np.concatenate([np.array([models[lam_per_c[c]][1][c] for c in range(C)], np.float32), b_sb])
    return Wf, bf


def fit_stage_e1(lib):
    t0 = time.time()
    os.makedirs(FIT_CACHE_DIR, exist_ok=True)
    seq_tr, rc_tr, y_tr, folds = _load_train_unique()
    N, L = seq_tr.shape
    maps = build_static_e1_maps()
    d, h = y_tr[:, 0], y_tr[:, 1]
    y_aug = np.column_stack([
        d, h,
        (d > 0.5).astype(np.float32), (h > 0.5).astype(np.float32),
        (d > 1.6).astype(np.float32), (h > 1.6).astype(np.float32),
        np.maximum(0., d - 0.8), np.maximum(0., h - 0.8),
        np.maximum(0., d - 2.0), np.maximum(0., h - 2.0),
        np.minimum(0., d + 0.6), np.minimum(0., h + 0.6),
        d - 0.55 * h, np.maximum(d, h),
    ]).astype(np.float32)

    # Pass 1: Ultra-fast 4/5/6-mer BlockA 4-fold linear OOF (~10s) for decoy-aware Wave-2 PWM discovery
    m4_w1, _ = _cmap(4); m5_w1 = maps[1]; m6_w1 = maps[3]
    D_A1 = 10912
    pen_A1 = np.ones(D_A1, np.float32); pen_A1[:544] = 0.4; pen_A1[544:2592] = 0.8; pen_A1[2592:] = 1.4
    XA_f16 = np.empty((N, D_A1), np.float16)
    XA_buf = np.empty((16384, D_A1), np.float32)
    GA_all = np.zeros((D_A1, D_A1), np.float64)
    GA_fold = np.zeros((D_A1, D_A1), np.float64)
    GA_f32 = np.zeros((D_A1, D_A1), np.float32)
    Gs_A, Hs_A, sxs_A, sys_A, ns_A = [], [], [], [], []
    for fid in (0, 1, 2, 3):
        ms = np.where(folds == fid)[0]
        GA_fold.fill(0.0); Hf = np.zeros((D_A1, 2), np.float64); sxf = np.zeros(D_A1, np.float64)
        for a in range(0, len(ms), 16384):
            idx = ms[a:a + 16384]
            Xb = XA_buf[:len(idx)]
            sb, rb = np.ascontiguousarray(seq_tr[idx]), np.ascontiguousarray(rc_tr[idx])
            lib.extract_dense_blockA(_ptr(sb), _ptr(rb), len(idx), L, _ptr(m4_w1), _ptr(m5_w1), _ptr(m6_w1), _ptr(Xb), D_A1)
            XA_f16[idx] = Xb
            GA_f32[:] = Xb.T @ Xb
            GA_fold += GA_f32; Hf += (y_tr[idx].T @ Xb).T.astype(np.float64); sxf += Xb.sum(0, dtype=np.float64)
        GA_all += GA_fold
        Gs_A.append(GA_fold.astype(np.float32)); Hs_A.append(Hf); sxs_A.append(sxf); sys_A.append(y_tr[ms].sum(0, dtype=np.float64)); ns_A.append(len(ms))
    del GA_fold, GA_f32, XA_buf
    HA_all, sxA_all, syA_all = sum(Hs_A), sum(sxs_A), sum(sys_A)
    p1_w1_oof = np.empty((N, 2), np.float32)
    for fid in (0, 1, 2, 3):
        ms = np.where(folds == fid)[0]
        WkA, bkA = solve_scaled_gram(GA_all - Gs_A[fid], HA_all - Hs_A[fid], sxA_all - sxs_A[fid], syA_all - sys_A[fid], N - ns_A[fid], [25000.], pen_A1)[25000.]
        for a in range(0, len(ms), 16384):
            idx = ms[a:a + 16384]
            p1_w1_oof[idx] = XA_f16[idx].astype(np.float32) @ WkA + bkA
    del XA_f16, GA_all, Gs_A
    print(f"[Stage E1] Fast BlockA Wave-1 4-Chr OOF=({pearsonr(p1_w1_oof[:,0], y_tr[:,0])[0]:.5f}, {pearsonr(p1_w1_oof[:,1], y_tr[:,1])[0]:.5f}) in {time.time()-t0:.1f}s")

    # Pass 2: Single-Pass Clean Wave-2 Engine 1v2 + fused Z1v2 (872-dim)
    t2 = time.time()
    st2 = _discover_e1_dict(lib, maps, seq_tr, rc_tr, y_tr, p1_prev_oof=p1_w1_oof, wave2=True)
    D, C, D_Z = st2["D"], y_aug.shape[1], st2["D_Z"]
    X1_f16 = np.empty((N, D), np.float16)
    Z1v2_trn = np.empty((N, D_Z), np.float32)
    Xb_buf = np.empty((16384, D), np.float32)
    G_all = np.zeros((D, D), np.float64)
    G_fold = np.zeros((D, D), np.float64)
    G_f32 = np.zeros((D, D), np.float32)
    Gs, Hs, sxs, sys_l, ns = [], [], [], [], []
    for fid in (0, 1, 2, 3):
        ms = np.where(folds == fid)[0]
        G_fold.fill(0.0); Hf = np.zeros((D, C), np.float64); sxf = np.zeros(D, np.float64)
        for a in range(0, len(ms), 16384):
            idx = ms[a:a + 16384]
            Xb = Xb_buf[:len(idx)]
            Zb = np.empty((len(idx), D_Z), np.float32)
            sb, rb = np.ascontiguousarray(seq_tr[idx]), np.ascontiguousarray(rc_tr[idx])
            lib.extract_e1_fused(_ptr(sb), _ptr(rb), len(idx), L, _ptr(st2["lL"]), _ptr(st2["lM256"]), _ptr(st2["lR"]), _ptr(st2["roles"]), st2["M"],
                                 _ptr(st2["at5"]), _ptr(st2["m5"]), st2["n5"], _ptr(st2["m6"]), st2["n6"],
                                 _ptr(st2["s6z"]), st2["k6z"], _ptr(st2["s7"]), st2["k7"], _ptr(st2["s8"]), st2["k8"], _ptr(st2["sg"]),
                                 _ptr(Xb), D, _ptr(Zb), D_Z)
            X1_f16[idx] = Xb
            Z1v2_trn[idx] = Zb
            G_f32[:] = Xb.T @ Xb
            G_fold += G_f32; Hf += (y_aug[idx].T @ Xb).T.astype(np.float64); sxf += Xb.sum(0, dtype=np.float64)
        G_all += G_fold
        Gs.append(G_fold.astype(np.float32)); Hs.append(Hf); sxs.append(sxf); sys_l.append(y_aug[ms].sum(0, dtype=np.float64)); ns.append(len(ms))
    del G_fold, G_f32, Xb_buf
    H_all, sx_all, sy_all = sum(Hs), sum(sxs), sum(sys_l)

    s1v2_oof = np.empty((N, C + 10), np.float32)
    for fid in (0, 1, 2, 3):
        ms = np.where(folds == fid)[0]
        Wk, bk = _solve_e1_wb(st2, G_all - Gs[fid], H_all - Hs[fid], sx_all - sxs[fid], sy_all - sys_l[fid], N - ns[fid])
        for a in range(0, len(ms), 16384):
            idx = ms[a:a + 16384]
            s1v2_oof[idx] = X1_f16[idx].astype(np.float32) @ Wk + bk
    del X1_f16, Gs

    W1_full, b1_full = _solve_e1_wb(st2, G_all, H_all, sx_all, sy_all, N)
    print(f"[Stage E1v2] Clean Wave-2 4-Chr OOF=({pearsonr(s1v2_oof[:,0], y_tr[:,0])[0]:.5f}, {pearsonr(s1v2_oof[:,1], y_tr[:,1])[0]:.5f}) in {time.time()-t2:.1f}s (total {time.time()-t0:.1f}s)")

    # Save OMP standardized Gram cache in runs/ for omp_rule_ladder.py
    mu_g = sx_all / N
    Gc_omp = 0.5 * (G_all + G_all.T) - N * np.outer(mu_g, mu_g)
    Hc_omp = H_all[:, :2] - np.outer(mu_g, sy_all[:2])
    sd_g = np.sqrt(np.maximum(np.diag(Gc_omp) / N, 1e-11))
    isd_g = 1.0 / sd_g
    Gn_omp = ((Gc_omp * isd_g[:, None]) * isd_g[None, :]).astype(np.float32)
    Hn_omp = (Hc_omp * isd_g[:, None]).astype(np.float64)
    np.savez(
        os.path.join(BASE_DIR, "runs", "omp_gram_cache.npz"),
        Gn=Gn_omp, Hn=Hn_omp, mu=mu_g.astype(np.float64), isd=isd_g.astype(np.float64),
        mean_y=(sy_all[:2] / N).astype(np.float64), N=np.int32(N),
        lL=st2["lL"], lM256=st2["lM256"], lR=st2["lR"], roles=st2["roles"],
        t6z=st2["t6z"], t7=st2["t7"], t8=st2["t8"], tgk=st2["tgk"],
    )

    np.savez(
        os.path.join(FIT_CACHE_DIR, "stage_e1.npz"),
        s1v2_oof=s1v2_oof, Z1v2_trn=Z1v2_trn,
        W1=W1_full, b1=b1_full,
        lL=st2["lL"], lM256=st2["lM256"], lR=st2["lR"], roles=st2["roles"],
        t6z=st2["t6z"], t7=st2["t7"], t8=st2["t8"], tgk=st2["tgk"],
    )


def fit_stage_e2(lib):
    t0 = time.time()
    seq_tr, rc_tr, y_tr, folds = _load_train_unique()
    N, L = seq_tr.shape
    c1 = np.load(os.path.join(FIT_CACHE_DIR, "stage_e1.npz"))
    s1_oof = c1["s1v2_oof"]
    lL_raw, lM_raw, lR_raw, roles_raw = c1["lL"], c1["lM256"], c1["lR"], c1["roles"]

    # Pick 48 non-redundant top PWMs for the 15 x 45-bp enhanceosome window tensor
    s6_a = [_c2s(c, 6) for c in range(4096)]
    kept48, seen48, gk, ak = [], [], False, False
    for m in range(len(roles_raw)):
        c12 = s6_a[int(np.argmax(lL_raw[m, :4096]))] + s6_a[int(np.argmax(lR_raw[m, :4096]))]
        ndi = len({c12[j:j + 2] for j in range(11)})
        if set(c12) <= {"A", "G"} or set(c12) <= {"C", "T"}:
            if gk: continue
            gk = True
        elif set(c12) <= {"A", "T"} and ndi <= 2:
            if ak: continue
            ak = True
        rc12 = c12.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        crs = {c12[j:j + 6] for j in range(7)} | {rc12[j:j + 6] for j in range(7)}
        if any((roles_raw[m] == ro) and bool(crs & co) for ro, co in seen48):
            continue
        seen48.append((int(roles_raw[m]), crs)); kept48.append(m)
        if len(kept48) == 48:
            break
    idx48 = np.array(kept48, np.int32)
    lL48 = np.ascontiguousarray(lL_raw[idx48])
    lM48 = np.ascontiguousarray(lM_raw[idx48])
    lR48 = np.ascontiguousarray(lR_raw[idx48])
    rl48 = np.ascontiguousarray(roles_raw[idx48])

    m4, _ = _cmap(4); m5, _ = _cmap(5); m6, _ = _cmap(6); m7, n7 = _cmap(7); m8, n8 = _cmap(8); m9, n9 = _cmap(9)
    pext_masks, mask_span, gkm_canon, n_gkm = build_126_gkm_maps()

    d, h = y_tr[:, 0], y_tr[:, 1]
    cr_d = (d > 1.8).astype(np.float32) - ((s1_oof[:, 0] > 0.35) & (d < -0.3)).astype(np.float32)
    cr_h = (h > 1.8).astype(np.float32) - ((s1_oof[:, 1] > 0.35) & (h < -0.3)).astype(np.float32)
    Y10 = np.column_stack([
        d, h,
        np.maximum(0., d - 0.9), np.maximum(0., h - 0.9),
        np.minimum(0., d + 0.6), np.minimum(0., h + 0.6),
        d - 0.55 * h, 0.5 * (d + h),
        cr_d, cr_h,
    ]).astype(np.float32)

    def stream_4chr(ext_fn, Y_t, D_f, lam_ref, pen_vec=None):
        Gs, Hs, sxs, sys_l, ns = [], [], [], [], []
        X_f16 = np.empty((N, D_f), np.float16)
        Xb_buf = np.empty((16384, D_f), np.float32)
        G_all = np.zeros((D_f, D_f), np.float64)
        G_fold = np.zeros((D_f, D_f), np.float64)
        G_f32 = np.zeros((D_f, D_f), np.float32)
        for fid in (0, 1, 2, 3):
            ms = np.where(folds == fid)[0]
            G_fold.fill(0.0); H = np.zeros((D_f, Y_t.shape[1]), np.float64); sx = np.zeros(D_f, np.float64)
            for a in range(0, len(ms), 16384):
                idx = ms[a:a + 16384]
                Xb = Xb_buf[:len(idx)]
                ext_fn(np.ascontiguousarray(seq_tr[idx]), np.ascontiguousarray(rc_tr[idx]), Xb)
                X_f16[idx] = Xb
                G_f32[:] = Xb.T @ Xb
                G_fold += G_f32; H += (Y_t[idx].T @ Xb).T.astype(np.float64); sx += Xb.sum(0, dtype=np.float64)
            G_all += G_fold
            Gs.append(G_fold.astype(np.float32)); Hs.append(H); sxs.append(sx); sys_l.append(Y_t[ms].sum(0, dtype=np.float64)); ns.append(len(ms))
        del G_fold, G_f32, Xb_buf
        H_all, sx_all, sy_all = sum(Hs), sum(sxs), sum(sys_l)
        W_full, b_full = solve_scaled_gram(G_all, H_all, sx_all, sy_all, N, [lam_ref], pen_vec)[lam_ref]
        sub_m, oof = {}, np.empty_like(Y_t)
        for fid in (0, 1, 2, 3):
            ms = np.where(folds == fid)[0]
            Wk, bk = solve_scaled_gram(G_all - Gs[fid], H_all - Hs[fid], sx_all - sxs[fid], sy_all - sys_l[fid], N - ns[fid], [lam_ref], pen_vec)[lam_ref]
            sub_m[fid] = (Wk, bk)
            for a in range(0, len(ms), 16384):
                idx = ms[a:a + 16384]
                oof[idx] = X_f16[idx].astype(np.float32) @ Wk + bk
        del X_f16, Gs, G_all
        return W_full, b_full, sub_m, oof

    D_A = 10912
    pen_A = np.ones(D_A, np.float32); pen_A[:544] = 0.4; pen_A[544:2592] = 0.8; pen_A[2592:] = 1.4
    extA = lambda s, r, out: lib.extract_dense_blockA(_ptr(s), _ptr(r), len(s), L, _ptr(m4), _ptr(m5), _ptr(m6), _ptr(out), D_A)
    WA_full, bA_full, sub_A, pA_oof = stream_4chr(extA, Y10, D_A, 25000., pen_A)

    resA = Y10 - pA_oof
    y4_sc = np.ascontiguousarray(np.column_stack([d - d.mean(), h - h.mean(), resA[:, 0] - resA[:, 0].mean(), resA[:, 1] - resA[:, 1].mean()]), np.float32)
    out_gkm, out_7, out_8, out_9 = np.zeros((5, n_gkm), np.float32), np.zeros((5, n7), np.float32), np.zeros((5, n8), np.float32), np.zeros((5, n9), np.float32)
    lib.screen_full_spectrum(_ptr(seq_tr), _ptr(rc_tr), N, L, _ptr(y4_sc), _ptr(pext_masks), _ptr(mask_span), 126, _ptr(gkm_canon), n_gkm,
                             _ptr(m7), n7, _ptr(m8), n8, _ptr(m9), n9, _ptr(out_gkm), _ptr(out_7), _ptr(out_8), _ptr(out_9))

    def pick_top(stats, k, prior=20.0):
        dn = np.sqrt(stats[0] + prior)
        z = [np.abs(stats[c + 1]) / dn / (y4_sc[:, c].std() + 1e-8) for c in range(4)]
        zd, zh = np.maximum(0.75 * z[0], z[2]), np.maximum(0.75 * z[1], z[3])
        ch = list(dict.fromkeys(list(np.argsort(-zd)[:k // 2]) + list(np.argsort(-zh)[:k // 2])))
        st = set(ch)
        for j in np.argsort(-np.maximum(zd, zh)):
            if len(ch) >= k:
                break
            if int(j) not in st:
                ch.append(int(j)); st.add(int(j))
        return np.array(ch[:k], dtype=np.int32)

    def make_lut(nc, tp, mp):
        lt = np.full(nc, -1, np.int32)
        lt[tp] = np.arange(len(tp), dtype=np.int32)
        return np.ascontiguousarray(lt[mp], np.int32)

    k7, k8, k9, kgkm = 1400, 1400, 800, 2300
    s7_lut = make_lut(n7, pick_top(out_7, k7, 20.), m7)
    s8_lut = make_lut(n8, pick_top(out_8, k8, 15.), m8)
    s9_lut = make_lut(n9, pick_top(out_9, k9, 12.), m9)
    sg_lut = make_lut(n_gkm, pick_top(out_gkm, kgkm, 25.), gkm_canon)
    del out_gkm, out_7, out_8, out_9
    D_B = 2 * (k7 + k8 + k9 + kgkm)
    extB = lambda s, r, out: lib.extract_dense_blockB(_ptr(s), _ptr(r), len(s), L, _ptr(s7_lut), k7, _ptr(s8_lut), k8, _ptr(s9_lut), k9,
                                                      _ptr(pext_masks), _ptr(mask_span), 126, _ptr(sg_lut), kgkm, _ptr(out), D_B)
    WB_full, bB_full, sub_B, pB_oof = stream_4chr(extB, resA, D_B, 45000.)
    print(f"[Stage E2] Block A+B 4-Chr OOF=({pearsonr((pA_oof+pB_oof)[:,0], y_tr[:,0])[0]:.5f}, {pearsonr((pA_oof+pB_oof)[:,1], y_tr[:,1])[0]:.5f}) in {time.time()-t0:.1f}s")

    # Extract 4-fold OOF Cholesky Base-Pair Free-Energy Field (570D) + 15 x 45-bp Enhanceosome Window Tensor
    D_field = 570
    X_field_trn = np.empty((N, D_field), np.float32)
    U_win_trn = np.empty((N, 15, 80), np.float32)
    for fid in (0, 1, 2, 3):
        mf = (folds == fid)
        bf_f = np.empty((mf.sum(), D_field), np.float32)
        bf_u = np.empty((mf.sum(), 15, 80), np.float32)
        lib.extract_cholesky_field_and_15win(
            _ptr(np.ascontiguousarray(seq_tr[mf])), _ptr(np.ascontiguousarray(rc_tr[mf])), int(mf.sum()), L,
            _ptr(m4), _ptr(m5), _ptr(m6), _ptr(s7_lut), k7, _ptr(s8_lut), k8, _ptr(s9_lut), k9,
            _ptr(pext_masks), _ptr(mask_span), 126, _ptr(sg_lut), kgkm,
            _ptr(np.ascontiguousarray(sub_A[fid][0], np.float32)), _ptr(np.ascontiguousarray(sub_B[fid][0], np.float32)),
            _ptr(lL48), _ptr(lM48), _ptr(lR48), _ptr(rl48), 48,
            _ptr(bf_f), D_field, _ptr(bf_u),
            ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0)
        )
        X_field_trn[mf] = bf_f
        U_win_trn[mf] = bf_u
    Z3_trn = extract_z3_win(U_win_trn)

    s7_n, s7_i, s7_v = pack_sparse_lut(s7_lut)
    s8_n, s8_i, s8_v = pack_sparse_lut(s8_lut)
    s9_n, s9_i, s9_v = pack_sparse_lut(s9_lut)
    sg_n, sg_i, sg_v = pack_sparse_lut(sg_lut)
    np.savez(
        os.path.join(FIT_CACHE_DIR, "stage_e2_tmp.npz"),
        pA_oof=pA_oof, pB_oof=pB_oof, X_field_trn=X_field_trn, Z3_trn=Z3_trn, U_win_trn=U_win_trn,
        WA=WA_full, bA=bA_full, WB=WB_full, bB=bB_full, idx48=idx48,
        s7_n=s7_n, s7_i=s7_i, s7_v=s7_v,
        s8_n=s8_n, s8_i=s8_i, s8_v=s8_v,
        s9_n=s9_n, s9_i=s9_i, s9_v=s9_v,
        sg_n=sg_n, sg_i=sg_i, sg_v=sg_v,
    )
    print(f"[Stage E2] Saved Cholesky field + 15-win tensor cache in {time.time()-t0:.1f}s")


def fit_stage_e37(lib):
    t0 = time.time()
    _, _, y_tr, folds = _load_train_unique()
    N = len(y_tr)
    d, h = y_tr[:, 0], y_tr[:, 1]
    e2_tmp_path = os.path.join(FIT_CACHE_DIR, "stage_e2_tmp.npz")
    c2t = {k: v for k, v in np.load(e2_tmp_path).items()}
    U_win_trn = c2t.pop("U_win_trn")

    # Engine 3: 15-Window Convolutional Prototype & Local Epistasis Kernel (D=5,966)
    t3 = time.time()
    mu_u3 = U_win_trn[::2].mean(axis=(0, 1), keepdims=True).astype(np.float32)
    sd_u3 = np.maximum(U_win_trn[::2].std(axis=(0, 1), keepdims=True), np.float32(1e-4)).astype(np.float32)
    U_core_sub = np.clip((U_win_trn[::2, 4:11, :] - mu_u3) / sd_u3, np.float32(-4.5), np.float32(4.5)).reshape(-1, 80).astype(np.float32)
    Y_core_sub = np.repeat(y_tr[::2], 7, axis=0)
    Yt_c = (Y_core_sub - Y_core_sub.mean(0, keepdims=True)) / (Y_core_sub.std(0, keepdims=True) + 1e-6)
    Cov_u = (U_core_sub.T @ U_core_sub) / len(U_core_sub) + 1e-3 * np.eye(80, dtype=np.float32)
    W_sup_u = solve(Cov_u, (U_core_sub.T @ Yt_c) / len(U_core_sub), assume_a="pos")
    ew_u, ev_u = np.linalg.eigh(Cov_u)
    top44 = np.argsort(-ew_u)[:44]
    P_win = np.ascontiguousarray(np.hstack([
        W_sup_u / (np.linalg.norm(W_sup_u, axis=0, keepdims=True) + 1e-6) * 2.4,
        ev_u[:, top44] / np.sqrt(np.maximum(ew_u[top44], 1e-3))[None, :]
    ]), dtype=np.float32)
    Um_sub = U_core_sub @ P_win
    act_w = (np.abs(Y_core_sub[:, 0]) > 1.1) | (np.abs(Y_core_sub[:, 1]) > 1.1)
    rng = np.random.default_rng(77)
    ia_w, ib_w = np.where(act_w)[0], np.where(~act_w)[0]
    sel_w = np.concatenate([rng.choice(ia_w, min(36000, len(ia_w)), replace=False), rng.choice(ib_w, min(22000, len(ib_w)), replace=False)])
    C_win = fast_kmeans(Um_sub[sel_w], 576, n_iter=10, seed=77).astype(np.float32)
    c_unit = (C_win / (np.linalg.norm(C_win, axis=1, keepdims=True) + np.float32(1e-6))).astype(np.float32)
    med_d2_3 = float(np.median(np.maximum(np.float32(0.0), (Um_sub[:2048]**2).sum(1, keepdims=True) + (C_win**2).sum(1)[None, :] - np.float32(2.0) * (Um_sub[:2048] @ C_win.T))))
    g1_3, g2_3 = np.float32(0.7 / max(med_d2_3, 1.0)), np.float32(2.4 / max(med_d2_3, 1.0))
    del U_core_sub, Y_core_sub, Um_sub

    sel_pair_arr = np.ascontiguousarray([*range(20), 64, 66, 68, 69, 70, 71, 72, 78], dtype=np.int32)
    c_n2_2d = (C_win**2).sum(axis=1)[None, :].astype(np.float32)
    C_win_T = np.ascontiguousarray(C_win.T, np.float32)
    c_unit_T = np.ascontiguousarray(c_unit[416:].T, np.float32)
    D3 = 5966
    X3_buf = np.empty((8192, D3), np.float32)

    def map_15win(Ub):
        B = len(Ub)
        Un = np.ascontiguousarray(np.clip((Ub - mu_u3) / sd_u3, np.float32(-4.5), np.float32(4.5)), np.float32)
        Um2 = Un.reshape(B * 15, 80) @ P_win
        d2 = np.ascontiguousarray(np.maximum(np.float32(0.0), (Um2 * Um2).sum(1, keepdims=True) + c_n2_2d - np.float32(2.0) * (Um2 @ C_win_T)), np.float32)
        cs = np.ascontiguousarray((Um2 / (np.linalg.norm(Um2, axis=1, keepdims=True) + np.float32(1e-5))) @ c_unit_T, np.float32)
        out = X3_buf[:B]
        lib.pool_15win_cpp(_ptr(Un), _ptr(d2), _ptr(cs), B, ct.c_float(float(g1_3)), ct.c_float(float(g2_3)), _ptr(sel_pair_arr), _ptr(out))
        return out

    Y6 = np.column_stack([d, h, np.maximum(0., d - 0.9), np.maximum(0., h - 0.9), d - 0.55 * h, 0.5 * (d + h)]).astype(np.float32)
    Gs, Hs, sxs, sys_l, ns = [], [], [], [], []
    X3_f16 = np.empty((N, D3), np.float16)
    G_all = np.zeros((D3, D3), np.float64)
    G_fold = np.zeros((D3, D3), np.float64)
    G3_f32 = np.zeros((D3, D3), np.float32)
    for fid in (0, 1, 2, 3):
        ms = np.where(folds == fid)[0]
        G_fold.fill(0.0); H = np.zeros((D3, 6), np.float64); sx = np.zeros(D3, np.float64)
        for a in range(0, len(ms), 8192):
            idx = ms[a:a + 8192]
            Xb = map_15win(U_win_trn[idx])
            X3_f16[idx] = Xb
            G3_f32[:] = Xb.T @ Xb
            G_fold += G3_f32; H += (Y6[idx].T @ Xb).T.astype(np.float64); sx += Xb.sum(0, dtype=np.float64)
        G_all += G_fold
        Gs.append(G_fold.astype(np.float32)); Hs.append(H); sxs.append(sx); sys_l.append(Y6[ms].sum(0, dtype=np.float64)); ns.append(len(ms))
    del G_fold, G3_f32, X3_buf
    H_all, sx_all, sy_all = sum(Hs), sum(sxs), sum(sys_l)
    e3_oof = np.empty((N, 12), np.float32)
    for fid in (0, 1, 2, 3):
        ms = np.where(folds == fid)[0]
        mk = solve_scaled_gram(G_all - Gs[fid], H_all - Hs[fid], sx_all - sxs[fid], sy_all - sys_l[fid], N - ns[fid], [2500., 8000.])
        Wc = np.ascontiguousarray(np.hstack([mk[8000.][0], mk[2500.][0]]), np.float32)
        bc = np.concatenate([mk[8000.][1], mk[2500.][1]])
        for a in range(0, len(ms), 8192):
            idx = ms[a:a + 8192]
            e3_oof[idx] = X3_f16[idx].astype(np.float32) @ Wc + bc
    fm3 = solve_scaled_gram(G_all, H_all, sx_all, sy_all, N, [2500., 8000.])
    del X3_f16, Gs, G_all
    W3_full = np.ascontiguousarray(np.hstack([fm3[8000.][0], fm3[2500.][0]]), np.float32)
    b3_full = np.concatenate([fm3[8000.][1], fm3[2500.][1]])
    print(f"[Stage E3] 15-Win Conv Kernel 4-Chr OOF=({pearsonr(e3_oof[:,0], y_tr[:,0])[0]:.5f}, {pearsonr(e3_oof[:,1], y_tr[:,1])[0]:.5f}) in {time.time()-t3:.1f}s")

    # Engine 7: 15x15 Exact-Parity Z2 Spatial DCT Cross-Spectrum (D=11,376)
    t7s = time.time()
    F15 = build_exact_parity_dct15()
    D7 = 11376
    pen7 = np.ones(D7, np.float32); pen7[:480] = 0.25; pen7[480:] = 1.6
    X7_buf = np.empty((8192, D7), np.float32)

    def map_dct(Ub):
        B = len(Ub)
        Un = np.clip((Ub - mu_u3) / sd_u3, np.float32(-4.5), np.float32(4.5))
        C_dct = np.ascontiguousarray(np.matmul(F15[None, :, :], Un), np.float32)
        out = X7_buf[:B]
        lib.extract_z2_dct_cross_cpp(_ptr(C_dct), B, _ptr(out))
        return out

    Gs, Hs, sxs, sys_l, ns = [], [], [], [], []
    X7_f16 = np.empty((N, D7), np.float16)
    G_all = np.zeros((D7, D7), np.float64)
    G_fold = np.zeros((D7, D7), np.float64)
    G7_f32 = np.zeros((D7, D7), np.float32)
    for fid in (0, 1, 2, 3):
        ms = np.where(folds == fid)[0]
        G_fold.fill(0.0); H = np.zeros((D7, 6), np.float64); sx = np.zeros(D7, np.float64)
        for a in range(0, len(ms), 8192):
            idx = ms[a:a + 8192]
            Xb = map_dct(U_win_trn[idx])
            X7_f16[idx] = Xb
            G7_f32[:] = Xb.T @ Xb
            G_fold += G7_f32; H += (Y6[idx].T @ Xb).T.astype(np.float64); sx += Xb.sum(0, dtype=np.float64)
        G_all += G_fold
        Gs.append(G_fold.astype(np.float32)); Hs.append(H); sxs.append(sx); sys_l.append(Y6[ms].sum(0, dtype=np.float64)); ns.append(len(ms))
    del G_fold, G7_f32, X7_buf, U_win_trn
    H_all, sx_all, sy_all = sum(Hs), sum(sxs), sum(sys_l)
    e7_oof = np.empty((N, 12), np.float32)
    for fid in (0, 1, 2, 3):
        ms = np.where(folds == fid)[0]
        mk = solve_scaled_gram(G_all - Gs[fid], H_all - Hs[fid], sx_all - sxs[fid], sy_all - sys_l[fid], N - ns[fid], [25000., 75000.], pen7, var_floor=1e-8)
        Wc = np.ascontiguousarray(np.hstack([mk[25000.][0], mk[75000.][0]]), np.float32)
        bc = np.concatenate([mk[25000.][1], mk[75000.][1]])
        for a in range(0, len(ms), 8192):
            idx = ms[a:a + 8192]
            e7_oof[idx] = X7_f16[idx].astype(np.float32) @ Wc + bc
    fm7 = solve_scaled_gram(G_all, H_all, sx_all, sy_all, N, [25000., 75000.], pen7, var_floor=1e-8)
    del X7_f16, Gs, G_all
    W7_full = np.ascontiguousarray(np.hstack([fm7[25000.][0], fm7[75000.][0]]), np.float32)
    b7_full = np.concatenate([fm7[25000.][1], fm7[75000.][1]])
    print(f"[Stage E7] Z2 Spatial DCT 4-Chr OOF=({pearsonr(e7_oof[:,0], y_tr[:,0])[0]:.5f}, {pearsonr(e7_oof[:,1], y_tr[:,1])[0]:.5f}) in {time.time()-t7s:.1f}s (total {time.time()-t0:.1f}s)")

    np.savez(
        os.path.join(FIT_CACHE_DIR, "stage_e237.npz"),
        **c2t,
        e3_oof=e3_oof, e7_oof=e7_oof,
        mu_u3=mu_u3, sd_u3=sd_u3, P_win=P_win, C_win=C_win, g1_3=np.float32(g1_3), g2_3=np.float32(g2_3),
        W3=W3_full, b3=b3_full, W7=W7_full, b7=b7_full,
    )
    if os.path.exists(e2_tmp_path):
        os.remove(e2_tmp_path)


def fit_stage_e69a(lib):
    t0 = time.time()
    seq_tr, rc_tr, y_tr, folds = _load_train_unique()
    N, L = seq_tr.shape
    c1 = np.load(os.path.join(FIT_CACHE_DIR, "stage_e1.npz"))
    c2 = np.load(os.path.join(FIT_CACHE_DIR, "stage_e237.npz"))
    p_base_oof = 0.50 * c1["s1v2_oof"][:, :2] + 0.50 * (c2["pA_oof"][:, :2] + c2["pB_oof"][:, :2])

    # --- Engine 6: 32-Mask (<=15,8) Helical-Turn & Composite-Dimer Gapped 8-mers + 10-mers ---
    pext8, span8, gkm8_canon, n_canon8 = build_32_helical_dimer_gkm8_masks()
    rc10 = np.array([_rc(c, 10) for c in range(1048576)], np.int32)
    _, m10 = np.unique(np.minimum(np.arange(1048576, dtype=np.int32), rc10), return_inverse=True)
    m10 = m10.astype(np.int32); n10 = int(m10.max() + 1)

    d, h = y_tr[:, 0], y_tr[:, 1]
    rd_res, rh_res = d - p_base_oof[:, 0], h - p_base_oof[:, 1]
    crd = (d > 1.8).astype(np.float32) - ((p_base_oof[:, 0] > 0.35) & (d < -0.3)).astype(np.float32)
    crh = (h > 1.8).astype(np.float32) - ((p_base_oof[:, 1] > 0.35) & (h < -0.3)).astype(np.float32)
    y6_sc = np.ascontiguousarray(np.column_stack([
        d - d.mean(), h - h.mean(), rd_res - rd_res.mean(), rh_res - rh_res.mean(), crd - crd.mean(), crh - crh.mean()
    ]), np.float32)

    cnt_raw = np.zeros(32 * 65536, np.float32); sum_raw = np.zeros((32 * 65536, 6), np.float32)
    lib.screen_32mask_gkm8(_ptr(seq_tr), _ptr(rc_tr), N, L, _ptr(y6_sc), _ptr(pext8), _ptr(span8), 32, _ptr(cnt_raw), _ptr(sum_raw))
    cnt10 = np.zeros(1048576, np.float32); sum10 = np.zeros((1048576, 6), np.float32)
    lib.screen_10mers(_ptr(seq_tr), _ptr(rc_tr), N, L, _ptr(y6_sc), _ptr(cnt10), _ptr(sum10))

    def sel_can(canon_map, n_can, cnt_r, sum_r, k_keep, prior):
        c_can = np.bincount(canon_map, weights=cnt_r, minlength=n_can)
        dn = np.sqrt(c_can + prior)
        ysd = y6_sc.std(0) + 1e-8
        zs = [np.abs(np.bincount(canon_map, weights=sum_r[:, ch], minlength=n_can)) / dn / ysd[ch] for ch in range(6)]
        z_dev = np.maximum(0.70 * zs[0], np.maximum(zs[2], 0.90 * zs[4]))
        z_hk = np.maximum(0.70 * zs[1], np.maximum(zs[3], 0.90 * zs[5]))
        kd = int(0.60 * k_keep)
        ch = list(dict.fromkeys(list(np.argsort(-z_dev)[:kd]) + list(np.argsort(-z_hk)[:k_keep - kd])))
        st = set(ch)
        for j in np.argsort(-np.maximum(z_dev, z_hk)):
            if len(ch) >= k_keep:
                break
            if int(j) not in st:
                ch.append(int(j)); st.add(int(j))
        tp = np.array(ch[:k_keep], np.int32)
        lt = np.full(n_can, -1, np.int32)
        lt[tp] = np.arange(len(tp), dtype=np.int32)
        return np.ascontiguousarray(lt[canon_map], np.int32), len(tp)

    sgkm8_lut, kg8 = sel_can(gkm8_canon, n_canon8, cnt_raw, sum_raw, 3600, 14.0)
    s10_lut, k10 = sel_can(m10, n10, cnt10, sum10, 1400, 10.0)
    del cnt_raw, sum_raw, cnt10, sum10
    D6 = 2 * (kg8 + k10)
    Y78 = build_cis_regulatory_archetypes(seq_tr, rc_tr, y_tr, n_per_group=16)

    ext6 = lambda s, r, out: lib.extract_gkm8_and_10mer(_ptr(s), _ptr(r), len(s), L, _ptr(pext8), _ptr(span8), 32, _ptr(sgkm8_lut), kg8, _ptr(s10_lut), k10, _ptr(out), D6)
    Gs, Hs, sxs, sys_l, ns = [], [], [], [], []
    X6_f16 = np.empty((N, D6), np.float16)
    X6_buf = np.empty((16384, D6), np.float32)
    G_all = np.zeros((D6, D6), np.float64)
    G_fold = np.zeros((D6, D6), np.float64)
    G6_f32 = np.zeros((D6, D6), np.float32)
    for fid in (0, 1, 2, 3):
        ms = np.where(folds == fid)[0]
        G_fold.fill(0.0); H = np.zeros((D6, 78), np.float64); sx = np.zeros(D6, np.float64)
        for a in range(0, len(ms), 16384):
            idx = ms[a:a + 16384]
            Xb = X6_buf[:len(idx)]
            ext6(np.ascontiguousarray(seq_tr[idx]), np.ascontiguousarray(rc_tr[idx]), Xb)
            X6_f16[idx] = Xb
            G6_f32[:] = Xb.T @ Xb
            G_fold += G6_f32; H += (Y78[idx].T @ Xb).T.astype(np.float64); sx += Xb.sum(0, dtype=np.float64)
        G_all += G_fold
        Gs.append(G_fold.astype(np.float32)); Hs.append(H); sxs.append(sx); sys_l.append(Y78[ms].sum(0, dtype=np.float64)); ns.append(len(ms))
    del G_fold, G6_f32, X6_buf
    H_all, sx_all, sy_all = sum(Hs), sum(sxs), sum(sys_l)

    raw6_oof = np.empty((N, 78), np.float32)
    for fid in (0, 1, 2, 3):
        ms = np.where(folds == fid)[0]
        Wk, bk = solve_scaled_gram(G_all - Gs[fid], H_all - Hs[fid], sx_all - sxs[fid], sy_all - sys_l[fid], N - ns[fid], [38000.])[38000.]
        for a in range(0, len(ms), 16384):
            idx = ms[a:a + 16384]
            raw6_oof[idx] = X6_f16[idx].astype(np.float32) @ Wk + bk
    W6_78, b6_78 = solve_scaled_gram(G_all, H_all, sx_all, sy_all, N, [38000.])[38000.]
    del X6_f16, Gs, G_all

    a6_mu = raw6_oof[:, 14:].mean(0, keepdims=True)
    a6_sd = np.maximum(raw6_oof[:, 14:].std(0, keepdims=True), 1e-5)
    A6_n = (raw6_oof[:, 14:] - a6_mu) / a6_sd
    ew6, ev6 = np.linalg.eigh((A6_n.T @ A6_n) / N + 1e-4 * np.eye(64))
    P6_18 = ev6[:, np.argsort(-ew6)[:18]].astype(np.float32)
    e6_oof = np.hstack([raw6_oof[:, :14], A6_n @ P6_18]).astype(np.float32)
    # Fold 78 -> 32 projection directly into W6_32, b6_32 for single-SGEMM inference!
    M6_proj = (P6_18 / a6_sd.T).astype(np.float32)
    W6_32 = np.ascontiguousarray(np.hstack([W6_78[:, :14], W6_78[:, 14:] @ M6_proj]), np.float32)
    b6_32 = np.concatenate([b6_78[:14], b6_78[14:] @ M6_proj - (a6_mu @ M6_proj).ravel()]).astype(np.float32)
    print(f"[Stage E6] (<=15,8) Helical Dimers + 10-mers 4-Chr OOF=({pearsonr(e6_oof[:,0], y_tr[:,0])[0]:.5f}, {pearsonr(e6_oof[:,1], y_tr[:,1])[0]:.5f}) in {time.time()-t0:.1f}s")

    # --- Engine 9A: Complete 8,192 Canonical 7-mer Non-Monotonic Saturation + Microsatellite Collapse ---
    t9 = time.time()
    m7_9a, tri_rep_cls = build_e9a_static_tables()
    cnt7 = np.zeros(8192, np.float64); sd7 = np.zeros(8192, np.float64); sh7 = np.zeros(8192, np.float64)
    yd_c, yh_c = (d - d.mean()).astype(np.float64), (h - h.mean()).astype(np.float64)
    for a0 in range(0, N, 32768):
        e0 = min(a0 + 32768, N)
        for arr in (seq_tr[a0:e0], rc_tr[a0:e0]):
            v = (arr <= 3); a32 = arr.astype(np.int32)
            ok = v[:, :-6] & v[:, 1:-5] & v[:, 2:-4] & v[:, 3:-3] & v[:, 4:-2] & v[:, 5:-1] & v[:, 6:]
            raw7 = (a32[:, :-6] << 12) | (a32[:, 1:-5] << 10) | (a32[:, 2:-4] << 8) | (a32[:, 3:-3] << 6) | (a32[:, 4:-2] << 4) | (a32[:, 5:-1] << 2) | a32[:, 6:]
            fk = m7_9a[raw7[ok]]
            cnt7 += np.bincount(fk, minlength=8192)
            sd7 += np.bincount(fk, weights=np.broadcast_to(yd_c[a0:e0, None], raw7.shape)[ok], minlength=8192)
            sh7 += np.bincount(fk, weights=np.broadcast_to(yh_c[a0:e0, None], raw7.shape)[ok], minlength=8192)
    z7_sc = np.maximum(np.abs(sd7) / (np.sqrt(cnt7 + 20.) * yd_c.std()), np.abs(sh7) / (np.sqrt(cnt7 + 20.) * yh_c.std()))
    top1344 = np.argsort(-(z7_sc + 0.35 * np.log1p(cnt7 / 100.0)))[:1344]
    top7_slot = np.full(8192, -1, dtype=np.int32)
    top7_slot[top1344] = np.arange(1344, dtype=np.int32)

    D9 = 11232
    X9_buf = np.empty((8192, D9), np.float32)

    def ext9_batch(sb, rb):
        B = len(sb)
        out = X9_buf[:B]
        lib.extract_e9a_cpp(_ptr(sb), _ptr(rb), B, L, _ptr(m7_9a), _ptr(top7_slot), _ptr(tri_rep_cls), _ptr(out))
        return out

    sub_i = np.linspace(0, N - 1, 4096, dtype=np.int32)
    X9_sub = ext9_batch(np.ascontiguousarray(seq_tr[sub_i]), np.ascontiguousarray(rc_tr[sub_i])).copy()
    mu0_9 = X9_sub.mean(0, keepdims=True).astype(np.float32)
    isd0_9 = (np.float32(1.0) / np.sqrt(X9_sub.var(0, keepdims=True) + np.float32(0.002))).astype(np.float32)
    del X9_sub

    Y10_9 = np.column_stack([
        d, h,
        np.maximum(0., d - 0.9), np.maximum(0., h - 0.9),
        np.maximum(0., d - 2.0), np.maximum(0., h - 2.0),
        np.minimum(0., d + 0.6), np.minimum(0., h + 0.6),
        d - 0.55 * h, 0.5 * (d + h),
    ]).astype(np.float32)
    pen9 = np.ones(D9, np.float32); pen9[:352] = 0.28; pen9[352:8544] = 1.00; pen9[8544:] = 1.15

    Gs, Hs, sxs, sys_l, ns = [], [], [], [], []
    X9_f16 = np.empty((N, D9), np.float16)
    G_all = np.zeros((D9, D9), np.float64)
    G_fold = np.zeros((D9, D9), np.float64)
    G9_f32 = np.zeros((D9, D9), np.float32)
    Z9a_trn = np.empty((N, 352), np.float32)
    for fid in (0, 1, 2, 3):
        ms = np.where(folds == fid)[0]
        G_fold.fill(0.0); H = np.zeros((D9, 10), np.float64); sx = np.zeros(D9, np.float64)
        for a in range(0, len(ms), 8192):
            idx = ms[a:a + 8192]
            Xb = ext9_batch(np.ascontiguousarray(seq_tr[idx]), np.ascontiguousarray(rc_tr[idx]))
            Z9a_trn[idx] = Xb[:, :352]
            np.subtract(Xb, mu0_9, out=Xb); np.multiply(Xb, isd0_9, out=Xb)
            X9_f16[idx] = Xb
            G9_f32[:] = Xb.T @ Xb
            G_fold += G9_f32; H += (Y10_9[idx].T @ Xb).T.astype(np.float64); sx += Xb.sum(0, dtype=np.float64)
        G_all += G_fold
        Gs.append(G_fold.astype(np.float32)); Hs.append(H); sxs.append(sx); sys_l.append(Y10_9[ms].sum(0, dtype=np.float64)); ns.append(len(ms))
    del G_fold, G9_f32, X9_buf
    H_all, sx_all, sy_all = sum(Hs), sum(sxs), sum(sys_l)

    lams9 = [14000., 40000.]
    e9a_oof = np.empty((N, 20), np.float32)
    for fid in (0, 1, 2, 3):
        ms = np.where(folds == fid)[0]
        mk = solve_scaled_gram(G_all - Gs[fid], H_all - Hs[fid], sx_all - sxs[fid], sy_all - sys_l[fid], N - ns[fid], lams9, pen9, var_floor=0.015)
        Wc = np.ascontiguousarray(np.hstack([mk[l][0] for l in lams9]), np.float32)
        bc = np.concatenate([mk[l][1] for l in lams9])
        for a in range(0, len(ms), 8192):
            idx = ms[a:a + 8192]
            e9a_oof[idx] = X9_f16[idx].astype(np.float32) @ Wc + bc

    fm9 = solve_scaled_gram(G_all, H_all, sx_all, sy_all, N, lams9, pen9, var_floor=0.015)
    del X9_f16, Gs, G_all
    W9_norm = np.hstack([fm9[l][0] for l in lams9]).astype(np.float64)
    b9_norm = np.concatenate([fm9[l][1] for l in lams9]).astype(np.float64)
    W9_raw = np.ascontiguousarray((W9_norm * isd0_9.T.astype(np.float64)).astype(np.float32))
    b9_raw = (b9_norm - (mu0_9.ravel().astype(np.float64) * isd0_9.ravel().astype(np.float64)) @ W9_norm).astype(np.float32)
    print(f"[Stage E9A] Complete 8192 7-mer + Repeat Collapse 4-Chr OOF=({pearsonr(e9a_oof[:,10], y_tr[:,0])[0]:.5f}, {pearsonr(e9a_oof[:,11], y_tr[:,1])[0]:.5f}) in {time.time()-t9:.1f}s (total {time.time()-t0:.1f}s)")

    sg8_n, sg8_i, sg8_v = pack_sparse_lut(sgkm8_lut)
    s10_n, s10_i, s10_v = pack_sparse_lut(s10_lut)
    np.savez(
        os.path.join(FIT_CACHE_DIR, "stage_e69a.npz"),
        e6_oof=e6_oof, e9a_oof=e9a_oof, Z9a_trn=Z9a_trn,
        sg8_n=sg8_n, sg8_i=sg8_i, sg8_v=sg8_v, kg8=np.int32(kg8),
        s10_n=s10_n, s10_i=s10_i, s10_v=s10_v, k10=np.int32(k10),
        W6_32=W6_32, b6_32=b6_32,
        top7_slot=top7_slot, W9a=W9_raw, b9a=b9_raw,
    )


def _assemble_cn_train():
    c1 = np.load(os.path.join(FIT_CACHE_DIR, "stage_e1.npz"))
    c2 = np.load(os.path.join(FIT_CACHE_DIR, "stage_e237.npz"))
    c69 = np.load(os.path.join(FIT_CACHE_DIR, "stage_e69a.npz"))
    H_t = np.hstack([c1["s1v2_oof"], c2["pA_oof"], c2["pB_oof"], c2["e3_oof"], c69["e6_oof"], c2["e7_oof"], c69["e9a_oof"]]).astype(np.float32)
    head_lim = H_t.shape[1]  # 120
    C_raw = np.hstack([H_t, c1["Z1v2_trn"], c2["X_field_trn"], c2["Z3_trn"], c69["Z9a_trn"]]).astype(np.float32)
    cmu = C_raw.mean(0, keepdims=True).astype(np.float32)
    csd = np.maximum(C_raw.std(0, keepdims=True), np.float32(1e-5)).astype(np.float32)
    Cn_t = np.ascontiguousarray(np.clip((C_raw - cmu) / csd, np.float32(-5.0), np.float32(5.0)), np.float32)
    return Cn_t, cmu, csd, head_lim, c69["e9a_oof"], c69["Z9a_trn"], c2["Z3_trn"], c1["Z1v2_trn"], c2["X_field_trn"]


def _precompute_cn_grams(Cn_t, folds):
    D_c = Cn_t.shape[1]
    G_all = np.zeros((D_c, D_c), dtype=np.float64)
    G_folds = []
    for fid in (0, 1, 2, 3):
        idx = np.where(folds == fid)[0]
        Cb = np.ascontiguousarray(Cn_t[idx], np.float32)
        Gf = (Cb.T @ Cb).astype(np.float64)
        G_folds.append(Gf)
        G_all += Gf
    return G_all, G_folds


def _oof_sup_subspace(Cn_t, y_tr, target_fn, folds, ridge_alpha, col_scale, svd_rank=None, G_all=None, G_folds=None):
    """100% pure-target leak-free out-of-chromosome supervised projection with Orthogonal Procrustes basis alignment."""
    N, D_c = Cn_t.shape
    if G_all is None or G_folds is None:
        G_all, G_folds = _precompute_cn_grams(Cn_t, folds)
    eye_d = float(ridge_alpha) * np.eye(D_c, dtype=np.float64)

    Y_raw_full = target_fn(y_tr)
    Yn_full = ((Y_raw_full - Y_raw_full.mean(0, keepdims=True)) / (Y_raw_full.std(0, keepdims=True) + 1e-6)).astype(np.float32)
    W_full = solve(G_all / float(N) + eye_d, (Cn_t.T @ Yn_full).astype(np.float64) / float(N), assume_a="pos")
    if svd_rank is None:
        P_full = (W_full / (np.linalg.norm(W_full, axis=0, keepdims=True) + 1e-6) * float(col_scale)).astype(np.float32)
    else:
        Uw, sw, _ = np.linalg.svd(W_full, full_matrices=False)
        P_full = (Uw[:, :svd_rank] * (np.sqrt(np.maximum(sw[:svd_rank], 1e-4)) * float(col_scale))[None, :]).astype(np.float32)

    Z_oof = np.empty((N, P_full.shape[1]), dtype=np.float32)
    for fid in (0, 1, 2, 3):
        idx_val = np.where(folds == fid)[0]
        idx_tr = np.where(folds != fid)[0]
        N_tr = len(idx_tr)
        Yr_tr = target_fn(y_tr[idx_tr])
        Yn_tr = ((Yr_tr - Yr_tr.mean(0, keepdims=True)) / (Yr_tr.std(0, keepdims=True) + 1e-6)).astype(np.float32)
        G_tr = G_all - G_folds[fid]
        Cb_tr = np.ascontiguousarray(Cn_t[idx_tr], np.float32)
        W_tr = solve(G_tr / float(N_tr) + eye_d, (Cb_tr.T @ Yn_tr).astype(np.float64) / float(N_tr), assume_a="pos")
        if svd_rank is None:
            Pk = (W_tr / (np.linalg.norm(W_tr, axis=0, keepdims=True) + 1e-6) * float(col_scale)).astype(np.float32)
        else:
            Uk, sk, _ = np.linalg.svd(W_tr, full_matrices=False)
            Bk = Uk[:, :svd_rank] * (np.sqrt(np.maximum(sk[:svd_rank], 1e-4)) * float(col_scale))[None, :]
            Up, _, Vpt = np.linalg.svd(Bk.T @ P_full.astype(np.float64), full_matrices=False)
            Pk = (Bk @ (Up @ Vpt)).astype(np.float32)
        Z_oof[idx_val] = np.ascontiguousarray(Cn_t[idx_val], np.float32) @ Pk
    return P_full, Z_oof


def fit_stage_4a(lib, reuse_m1=False):
    t0 = time.time()
    _, _, y_tr, folds = _load_train_unique()
    N = len(y_tr)
    Cn_t, cmu, csd, head_lim, _, _, _, _, _ = _assemble_cn_train()
    D_c = Cn_t.shape[1]
    d, h = y_tr[:, 0], y_tr[:, 1]
    s4a_path = os.path.join(FIT_CACHE_DIR, "stage_4a.npz")

    if reuse_m1 and os.path.exists(s4a_path):
        prev = {k: v for k, v in np.load(s4a_path).items()}
        P_anch_t, Wa_anch = prev["P_anch_t"], prev["Wa_anch"]
        corr_d, corr_h, sel_p = prev["corr_d"], prev["corr_h"], prev["sel_p"]
        ep_idx_arr, gate_col_idx = prev["ep_idx_arr"], prev["gate_col_idx"]
        p_m1_oof, W_m1, b_m1 = prev["p_m1_oof"], prev["W_m1"], prev["b_m1"]
        print(f"[Stage 4a] Reused cached Anchor + Model 4a-1 OOF=({pearsonr(p_m1_oof[:,0], d)[0]:.5f}, {pearsonr(p_m1_oof[:,1], h)[0]:.5f})")
    else:
        # 1. Clean 7-View Multi-Head Ridge Consensus Anchor
        Xa_t = np.hstack([Cn_t[:, :head_lim], np.ones((N, 1), np.float32)]).astype(np.float64)
        anch_lams = [400.0, 1800.0, 7000.0]
        anch_oofs = {lm: np.empty((N, 2), np.float32) for lm in anch_lams}
        eye_a = np.eye(Xa_t.shape[1]); eye_a[-1, -1] = 0.0
        for fid in (0, 1, 2, 3):
            mf = (folds == fid)
            sc = float((~mf).sum()) / N_REF
            Ga = Xa_t[~mf].T @ Xa_t[~mf]; Ha = Xa_t[~mf].T @ y_tr[~mf].astype(np.float64)
            for lm in anch_lams:
                anch_oofs[lm][mf] = (Xa_t[mf] @ solve(Ga + (lm * sc) * eye_a, Ha, assume_a="pos")).astype(np.float32)
        best_la = [max(anch_lams, key=lambda lm: pearsonr(anch_oofs[lm][:, c], y_tr[:, c])[0]) for c in range(2)]
        P_anch_t = np.column_stack([anch_oofs[best_la[0]][:, 0], anch_oofs[best_la[1]][:, 1]]).astype(np.float32)
        Ga_all = Xa_t.T @ Xa_t; Ha_all = Xa_t.T @ y_tr.astype(np.float64)
        sc_all = float(N) / N_REF
        Wa_anch = np.column_stack([
            solve(Ga_all + (best_la[0] * sc_all) * eye_a, Ha_all[:, 0], assume_a="pos"),
            solve(Ga_all + (best_la[1] * sc_all) * eye_a, Ha_all[:, 1], assume_a="pos"),
        ]).astype(np.float32)
        print(f"[Stage 4a] 7-View Clean Anchor (D={head_lim}, lam={best_la}) 4-Chr OOF=({pearsonr(P_anch_t[:,0], y_tr[:,0])[0]:.5f}, {pearsonr(P_anch_t[:,1], y_tr[:,1])[0]:.5f})")

        # 2. Model 4a-1: Diversity-Promoting TF + Shift-Invariant Hotspot + Microsatellite-Veto Pairwise Epistasis
        yd_c = (d - d.mean()) / (d.std() + 1e-6)
        yh_c = (h - h.mean()) / (h.std() + 1e-6)
        rd_c = (d - P_anch_t[:, 0]); rd_c = (rd_c - rd_c.mean()) / (rd_c.std() + 1e-6)
        rh_c = (h - P_anch_t[:, 1]); rh_c = (rh_c - rh_c.mean()) / (rh_c.std() + 1e-6)
        tail_d = (d > 1.8).astype(np.float32); tail_d = (tail_d - tail_d.mean()) / (tail_d.std() + 1e-6)
        corr_d = np.abs((Cn_t.T @ yd_c) / N) + 0.85 * np.abs((Cn_t.T @ rd_c) / N) + 0.55 * np.abs((Cn_t.T @ tail_d) / N)
        corr_h = np.abs((Cn_t.T @ yh_c) / N) + 0.85 * np.abs((Cn_t.T @ rh_c) / N)

        Cn_sub = Cn_t[::8]
        Cn_sub_u = Cn_sub / (np.linalg.norm(Cn_sub, axis=0, keepdims=True) + 1e-6)

        def greedy_diverse_pick(pool_indices, scores, k_pick, max_cos=0.78):
            cand = sorted(pool_indices, key=lambda j: -scores[j])[:min(len(pool_indices), k_pick * 6)]
            picked = []
            for j in cand:
                if not picked or float(np.abs(Cn_sub_u[:, picked].T @ Cn_sub_u[:, j]).max()) < max_cos:
                    picked.append(j)
                if len(picked) >= k_pick:
                    break
            for j in cand:
                if len(picked) >= k_pick:
                    break
                if j not in picked:
                    picked.append(j)
            return picked

        base_ep = greedy_diverse_pick(list(range(head_lim)), 1.25 * corr_d + corr_h, 52, max_cos=0.92)
        rem_pool = list(range(head_lim, D_c))
        rem_d = greedy_diverse_pick(rem_pool, corr_d, 56, max_cos=0.74)
        rem_h = greedy_diverse_pick([j for j in rem_pool if j not in set(rem_d)], corr_h, 32, max_cos=0.76)
        ep_idx_arr = np.array(list(dict.fromkeys(base_ep + rem_d + rem_h))[:140], dtype=np.int32)
        M_ep = len(ep_idx_arr)
        P_pairs = (M_ep * (M_ep + 1)) // 2
        gate_col_idx = np.array(sorted(rem_pool, key=lambda j: -max(1.20 * corr_d[j], corr_h[j]))[:384], dtype=np.int32)
        pairs_buf = np.empty((8192, P_pairs), np.float32)
        knots17 = np.linspace(-1.8, 3.8, 17, dtype=np.float32)

        def build_m1_batch(idx):
            pab, cb = P_anch_t[idx], Cn_t[idx]
            B = len(cb)
            sd, sh = pab[:, 0], pab[:, 1]
            cols = [pab, (sd - sh)[:, None], cb]
            f0 = np.float32(0.0)
            for k in knots17:
                cols += [np.maximum(f0, sd - k)[:, None], np.maximum(f0, sh - k)[:, None], np.maximum(f0, k - sd)[:, None], np.maximum(f0, k - sh)[:, None]]
            gd = (1. / (1. + np.exp(-np.clip(1.6 * (sd - 0.25), -12., 12.)))).astype(np.float32)
            gh = (1. / (1. + np.exp(-np.clip(1.6 * (sh - 0.20), -12., 12.)))).astype(np.float32)
            gc = cb[:, gate_col_idx]
            cols += [gd[:, None] * gc, gh[:, None] * gc]
            E = np.ascontiguousarray(cb[:, ep_idx_arr], np.float32)
            pr = pairs_buf[:B]
            lib.build_ep_pairs_cpp(_ptr(E), B, M_ep, _ptr(pr))
            cols.append(pr)
            return np.ascontiguousarray(np.hstack(cols), np.float32)

        def pen_m1(P):
            p = np.ones(P, np.float32)
            p[:3 + D_c + 68] = 0.16
            p[-P_pairs:] = 3.0
            return p

        p_m1_oof, W_m1, b_m1 = solve_4chr_rkhs_cv(build_m1_batch, N, y_tr, folds, [11000., 32000.], pen_m1, "Model 4a-1 Multi-View Epistasis")

        rng = np.random.default_rng(2026)
        act_m = (np.abs(d) > 1.0) | (np.abs(h) > 1.0) | (np.abs(d - p_m1_oof[:, 0]) > 1.25)
        ia, ib = np.where(act_m)[0], np.where(~act_m)[0]
        sel_p = np.concatenate([rng.choice(ia, min(42000, len(ia)), replace=False), rng.choice(ib, min(24000, len(ib)), replace=False)])

    # 3. Model 4a-2: Leak-Free Out-of-Chromosome 200-Dim Supervised + Tempered-Whitened RBF + L1-Laplace + Poly3 KRR (K=7,680)
    G_all, G_folds = _precompute_cn_grams(Cn_t, folds)
    def target_m2(yb):
        db, hb = yb[:, 0], yb[:, 1]
        return np.column_stack([
            db, hb,
            np.maximum(0., db - 1.2), np.maximum(0., hb - 1.2),
            np.maximum(0., db - 2.2), np.maximum(0., hb - 2.2),
            np.minimum(0., db + 0.7), np.minimum(0., hb + 0.7),
            db - 0.55 * hb, 0.5 * (db + hb),
        ]).astype(np.float32)

    W_sup_n, Z_sup2_oof = _oof_sup_subspace(Cn_t, y_tr, target_m2, folds, ridge_alpha=0.15, col_scale=2.6, svd_rank=None, G_all=G_all, G_folds=G_folds)
    Cov_c = (G_all / float(N)).astype(np.float32) + 0.10 * np.eye(D_c, dtype=np.float32)
    ew, ev = np.linalg.eigh(Cov_c)
    top190 = np.argsort(-ew)[:190]
    P_unsup2 = (ev[:, top190] * ((ew[top190] + 0.04) ** (-0.35))[None, :]).astype(np.float32)
    P_met2 = np.ascontiguousarray(np.hstack([W_sup_n, P_unsup2]), np.float32)
    D_m2 = P_met2.shape[1]
    Zm2 = np.ascontiguousarray(np.hstack([Z_sup2_oof, Cn_t @ P_unsup2]), np.float32)
    del G_all, G_folds, Cov_c

    K_lap2 = 1536
    protos2 = fast_kmeans(Zm2[sel_p], 6144 + K_lap2, n_iter=10, seed=2026).astype(np.float32)
    p2_rbf_T = np.ascontiguousarray(protos2[:5376].T, np.float32)
    p2_n2 = (protos2[:5376]**2).sum(1)[None, :].astype(np.float32)
    p2_poly_T = np.ascontiguousarray((protos2[5376:6144] / (np.linalg.norm(protos2[5376:6144], axis=1, keepdims=True) + np.float32(1e-6))).T, np.float32)
    p2_lap = np.ascontiguousarray(protos2[6144:], np.float32)
    md2_2 = float(np.median(np.maximum(np.float32(0.), (Zm2[:4096]**2).sum(1, keepdims=True) + p2_n2 - np.float32(2.0) * (Zm2[:4096] @ p2_rbf_T))))
    ml1_2 = float(np.median(np.abs(Zm2[:512, None, :] - p2_lap[None, :256, :]).sum(axis=2)))
    g2_params = np.array([0.38 / md2_2, 1.15 / md2_2, 2.80 / md2_2, 5.40 / md2_2, 1.00 / max(ml1_2, 1.0), 2.30 / max(ml1_2, 1.0)], dtype=np.float32)
    m2_buf = np.empty((8192, D_c + 6144 + K_lap2), np.float32)

    def build_m2_batch(idx):
        cb = np.ascontiguousarray(Cn_t[idx], np.float32)
        zb = np.ascontiguousarray(Zm2[idx], np.float32)
        B = len(zb)
        d2 = np.ascontiguousarray((zb * zb).sum(1, keepdims=True) + p2_n2 - np.float32(2.0) * (zb @ p2_rbf_T), np.float32)
        cs = np.ascontiguousarray((zb / (np.linalg.norm(zb, axis=1, keepdims=True) + np.float32(1e-6))) @ p2_poly_T, np.float32)
        out = m2_buf[:B]
        lib.krr_map_cpp(_ptr(cb), D_c, _ptr(zb), D_m2, _ptr(p2_lap), K_lap2, _ptr(d2), _ptr(cs), B,
                        ct.c_float(g2_params[0]), ct.c_float(g2_params[1]), ct.c_float(g2_params[2]), ct.c_float(g2_params[3]),
                        ct.c_float(g2_params[4]), ct.c_float(g2_params[5]), _ptr(out))
        return out

    p_m2_oof, W_m2, b_m2 = solve_4chr_rkhs_cv(
        build_m2_batch, N, y_tr, folds, [16000., 48000.],
        lambda P: np.where(np.arange(P) < D_c, np.float32(0.25), np.float32(1.0)),
        "Model 4a-2 200D Procrustes-OOF Whitened RBF+Laplace+Poly3 KRR"
    )

    np.savez(
        s4a_path,
        cmu=cmu, csd=csd, head_lim=np.int32(head_lim),
        P_anch_t=P_anch_t, Wa_anch=Wa_anch,
        corr_d=corr_d, corr_h=corr_h, sel_p=sel_p,
        ep_idx_arr=ep_idx_arr, gate_col_idx=gate_col_idx, p_m1_oof=p_m1_oof, W_m1=W_m1, b_m1=b_m1,
        P_met2=P_met2, protos2=protos2, g2_params=g2_params, p_m2_oof=p_m2_oof, W_m2=W_m2, b_m2=b_m2,
    )
    print(f"[Stage 4a] Saved checkpoints in {time.time()-t0:.1f}s")


def _build_veto_features(p_b, z9a_n, e9a_p):
    p_c = np.clip(p_b, np.float32(-3.5), np.float32(6.5))
    z9c = np.clip(z9a_n, np.float32(-4.5), np.float32(4.5))
    e9c = np.clip(e9a_p, np.float32(-4.0), np.float32(6.5))
    gd = np.maximum(np.float32(0.0), p_c[:, 0:1] + np.float32(0.35))
    gh = np.maximum(np.float32(0.0), p_c[:, 1:2] + np.float32(0.35))
    rep = z9c[:, :122]
    return np.hstack([p_c, e9c, z9c, gd * rep, gh * rep, gd * e9c[:, :6], gh * e9c[:, :6]]).astype(np.float32)


def _build_hom_meta(p_par, hm):
    s1 = hm[:, 12:13]
    g0 = np.maximum(np.float32(0.0), s1 - np.float32(0.024))
    g1 = np.maximum(np.float32(0.0), s1 - np.float32(0.06))
    g2 = np.maximum(np.float32(0.0), s1 - np.float32(0.14))
    g3 = np.maximum(np.float32(0.0), s1 - np.float32(0.26))
    p_c = np.clip(p_par, np.float32(-3.5), np.float32(6.5))
    sd, sh = p_c[:, 0:1], p_c[:, 1:2]
    return np.hstack([
        hm,
        g1 * hm[:, :12], g2 * hm[:, :12], g3 * hm[:, :12],
        g0 * p_c, g1 * p_c, g2 * p_c, g3 * p_c,
        g0 * (sd - sh), g1 * (sd - sh),
    ]).astype(np.float32)


def fit_stage_4b(lib, reuse_m7=False):
    t0 = time.time()
    _, _, y_tr, folds = _load_train_unique()
    N = len(y_tr)
    Cn_t, _, _, head_lim, _, _, _, _, _ = _assemble_cn_train()
    D_c = Cn_t.shape[1]
    s4a = np.load(os.path.join(FIT_CACHE_DIR, "stage_4a.npz"))
    P_anch_t = s4a["P_anch_t"]
    corr_d, corr_h, sel_p = s4a["corr_d"], s4a["corr_h"], s4a["sel_p"]
    d, h = y_tr[:, 0], y_tr[:, 1]
    s4b_path = os.path.join(FIT_CACHE_DIR, "stage_4b.npz")
    G_all, G_folds = _precompute_cn_grams(Cn_t, folds)

    # 1. Model 4a-4: Leak-Free Procrustes-OOF 64-Dim Multi-Quantile & Differential Enhanceosome KRR (K=7,168)
    def target_m4(yb):
        db, hb = yb[:, 0], yb[:, 1]
        qc = [
            1.35 * db, hb, 1.30 * (db - 0.55 * hb), 0.5 * (db + hb),
            1.25 * (db - hb),
            1.25 * np.maximum(0., db) * (hb < 0.0).astype(np.float32),
            np.maximum(0., hb) * (db < 0.0).astype(np.float32),
            np.maximum(0., db) * np.maximum(0., hb),
            1.20 * np.minimum(0., db + 0.8), np.minimum(0., hb + 0.8),
            1.20 * np.minimum(0., db + 1.4), np.minimum(0., hb + 1.4),
        ]
        for qt in (-0.6, 0.0, 0.6, 1.2, 1.8, 2.5):
            qc += [1.25 * (db > qt).astype(np.float32), (hb > qt).astype(np.float32), 1.25 * np.maximum(0., db - qt), np.maximum(0., hb - qt)]
        return np.column_stack(qc).astype(np.float32)

    P_sup28, Z_sup28_oof = _oof_sup_subspace(Cn_t, y_tr, target_m4, folds, ridge_alpha=0.40, col_scale=2.1, svd_rank=28, G_all=G_all, G_folds=G_folds)
    rel_db = np.sqrt(0.10 + 3.2 * corr_d + 1.8 * corr_h).astype(np.float32)
    rel_db /= np.sqrt((rel_db * rel_db).mean())
    Cd_sub = Cn_t[::4] * rel_db[None, :]
    ew_d, ev_d = np.linalg.eigh((Cd_sub.T @ Cd_sub) / len(Cd_sub) + 0.03 * np.eye(D_c, dtype=np.float32))
    top36 = np.argsort(-ew_d)[:36]
    P_unsup36 = ((rel_db[:, None] * ev_d[:, top36]) * ((ew_d[top36] + 0.08) ** (-0.35))[None, :]).astype(np.float32)
    P_q64 = np.ascontiguousarray(np.hstack([P_sup28, P_unsup36]), np.float32)
    D_q = P_q64.shape[1]
    Zq = np.ascontiguousarray(np.hstack([Z_sup28_oof, Cn_t @ P_unsup36]), np.float32)
    del Cd_sub, Z_sup28_oof

    Kq_lap = 1024
    protos4 = fast_kmeans(Zq[sel_p], 6144 + Kq_lap, n_iter=10, seed=404).astype(np.float32)
    p4_rbf_T = np.ascontiguousarray(protos4[:5376].T, np.float32)
    p4_n2 = (protos4[:5376]**2).sum(1)[None, :].astype(np.float32)
    p4_poly_T = np.ascontiguousarray((protos4[5376:6144] / (np.linalg.norm(protos4[5376:6144], axis=1, keepdims=True) + np.float32(1e-6))).T, np.float32)
    p4_lap = np.ascontiguousarray(protos4[6144:], np.float32)
    md2_4 = float(np.median(np.maximum(np.float32(0.), (Zq[:4096]**2).sum(1, keepdims=True) + p4_n2 - np.float32(2.0) * (Zq[:4096] @ p4_rbf_T))))
    ml1_4 = float(np.median(np.abs(Zq[:512, None, :] - p4_lap[None, :256, :]).sum(axis=2)))
    g4_params = np.array([0.35 / md2_4, 1.10 / md2_4, 2.70 / md2_4, 5.20 / md2_4, 0.95 / max(ml1_4, 1.0), 2.20 / max(ml1_4, 1.0)], dtype=np.float32)
    m4_buf = np.empty((8192, head_lim + 6144 + Kq_lap), np.float32)

    def build_m4_batch(idx):
        hb = np.ascontiguousarray(Cn_t[idx, :head_lim], np.float32)
        zb = np.ascontiguousarray(Zq[idx], np.float32)
        B = len(zb)
        d2 = np.ascontiguousarray((zb * zb).sum(1, keepdims=True) + p4_n2 - np.float32(2.0) * (zb @ p4_rbf_T), np.float32)
        cs = np.ascontiguousarray((zb / (np.linalg.norm(zb, axis=1, keepdims=True) + np.float32(1e-6))) @ p4_poly_T, np.float32)
        out = m4_buf[:B]
        lib.krr_map_cpp(_ptr(hb), head_lim, _ptr(zb), D_q, _ptr(p4_lap), Kq_lap, _ptr(d2), _ptr(cs), B,
                        ct.c_float(g4_params[0]), ct.c_float(g4_params[1]), ct.c_float(g4_params[2]), ct.c_float(g4_params[3]),
                        ct.c_float(g4_params[4]), ct.c_float(g4_params[5]), _ptr(out))
        return out

    p_m4_oof, W_m4, b_m4 = solve_4chr_rkhs_cv(
        build_m4_batch, N, y_tr, folds, [15000., 45000.],
        lambda P: np.where(np.arange(P) < head_lim, np.float32(0.20), np.float32(1.0)),
        "Model 4a-4 64D Procrustes-OOF Multi-Quantile Enhanceosome KRR"
    )
    del Zq

    # 2. Model 4a-5: Leak-Free Out-of-Chromosome Dual-Subspace Shift-Invariant Enhanceosome KRR (Z_dev 58D + Z_hk 46D, K=7,560)
    w_dev_f = np.sqrt(np.maximum(0.02, 3.6 * corr_d - 0.85 * np.maximum(0.0, corr_h - 1.15 * corr_d))).astype(np.float32)
    w_dev_f /= np.sqrt((w_dev_f**2).mean())
    w_hk_f = np.sqrt(np.maximum(0.02, 3.2 * corr_h - 0.55 * np.maximum(0.0, corr_d - 1.15 * corr_h))).astype(np.float32)
    w_hk_f /= np.sqrt((w_hk_f**2).mean())

    def target_m5_d(yb):
        db, hb = yb[:, 0], yb[:, 1]
        return np.column_stack([
            db, np.maximum(0., db - 0.8), np.maximum(0., db - 2.0),
            np.minimum(0., db + 0.7), db - 0.55 * hb, np.maximum(0., db) * (hb < 0.0).astype(np.float32),
        ]).astype(np.float32)

    def target_m5_h(yb):
        hb = yb[:, 1]
        return np.column_stack([
            hb, np.maximum(0., hb - 0.8), np.maximum(0., hb - 2.0), np.minimum(0., hb + 0.7),
        ]).astype(np.float32)

    Wd_s5, Zd_sup_oof = _oof_sup_subspace(Cn_t, y_tr, target_m5_d, folds, ridge_alpha=0.65, col_scale=2.0, svd_rank=None, G_all=G_all, G_folds=G_folds)
    Cd5 = Cn_t[::4] * w_dev_f[None, :]
    ew5d, ev5d = np.linalg.eigh((Cd5.T @ Cd5) / len(Cd5) + 0.04 * np.eye(D_c, dtype=np.float32))
    top52_d = np.argsort(-ew5d)[:52]
    Pd_unsup52 = ((w_dev_f[:, None] * ev5d[:, top52_d]) * ((ew5d[top52_d] + 0.08) ** (-0.35))[None, :]).astype(np.float32)
    Pd_58 = np.ascontiguousarray(np.hstack([Wd_s5, Pd_unsup52]), np.float32)

    Wh_s5, Zh_sup_oof = _oof_sup_subspace(Cn_t, y_tr, target_m5_h, folds, ridge_alpha=0.65, col_scale=2.0, svd_rank=None, G_all=G_all, G_folds=G_folds)
    Ch5 = Cn_t[::4] * w_hk_f[None, :]
    ew5h, ev5h = np.linalg.eigh((Ch5.T @ Ch5) / len(Ch5) + 0.04 * np.eye(D_c, dtype=np.float32))
    top42_h = np.argsort(-ew5h)[:42]
    Ph_unsup42 = ((w_hk_f[:, None] * ev5h[:, top42_h]) * ((ew5h[top42_h] + 0.08) ** (-0.35))[None, :]).astype(np.float32)
    Ph_46 = np.ascontiguousarray(np.hstack([Wh_s5, Ph_unsup42]), np.float32)
    del Cd5, Ch5, G_all, G_folds

    Zd5 = np.ascontiguousarray(np.hstack([Zd_sup_oof, Cn_t @ Pd_unsup52]), np.float32)
    Zh5 = np.ascontiguousarray(np.hstack([Zh_sup_oof, Cn_t @ Ph_unsup42]), np.float32)
    del Zd_sup_oof, Zh_sup_oof
    D_d5, D_h5 = Pd_58.shape[1], Ph_46.shape[1]

    rng5 = np.random.default_rng(2027)
    act_d5 = (d > 0.9) | (d < -1.1) | (np.abs(d - P_anch_t[:, 0]) > 1.2)
    iad, ibd = np.where(act_d5)[0], np.where(~act_d5)[0]
    sel_d5 = np.concatenate([rng5.choice(iad, min(36000, len(iad)), replace=False), rng5.choice(ibd, min(16000, len(ibd)), replace=False)])
    act_h5 = (h > 0.9) | (h < -1.1)
    iah, ibh = np.where(act_h5)[0], np.where(~act_h5)[0]
    sel_h5 = np.concatenate([rng5.choice(iah, min(30000, len(iah)), replace=False), rng5.choice(ibh, min(16000, len(ibh)), replace=False)])

    K_rbf_d, K_poly_d, K_lap_d = 3300, 440, 880
    K_rbf_h, K_poly_h, K_lap_h = 2100, 280, 560
    pr_d5 = fast_kmeans(Zd5[sel_d5], K_rbf_d + K_poly_d + K_lap_d, n_iter=10, seed=505).astype(np.float32)
    pr_h5 = fast_kmeans(Zh5[sel_h5], K_rbf_h + K_poly_h + K_lap_h, n_iter=10, seed=606).astype(np.float32)

    pd_rbf_T = np.ascontiguousarray(pr_d5[:K_rbf_d].T, np.float32)
    pd_n2 = (pr_d5[:K_rbf_d]**2).sum(1)[None, :].astype(np.float32)
    pd_poly_T = np.ascontiguousarray((pr_d5[K_rbf_d:K_rbf_d + K_poly_d] / (np.linalg.norm(pr_d5[K_rbf_d:K_rbf_d + K_poly_d], axis=1, keepdims=True) + 1e-6)).T, np.float32)
    pd_lap = np.ascontiguousarray(pr_d5[K_rbf_d + K_poly_d:], np.float32)

    ph_rbf_T = np.ascontiguousarray(pr_h5[:K_rbf_h].T, np.float32)
    ph_n2 = (pr_h5[:K_rbf_h]**2).sum(1)[None, :].astype(np.float32)
    ph_poly_T = np.ascontiguousarray((pr_h5[K_rbf_h:K_rbf_h + K_poly_h] / (np.linalg.norm(pr_h5[K_rbf_h:K_rbf_h + K_poly_h], axis=1, keepdims=True) + 1e-6)).T, np.float32)
    ph_lap = np.ascontiguousarray(pr_h5[K_rbf_h + K_poly_h:], np.float32)

    md2_d5 = float(np.median(np.maximum(0., (Zd5[:4096]**2).sum(1, keepdims=True) + pd_n2 - 2.0 * (Zd5[:4096] @ pd_rbf_T))))
    ml1_d5 = float(np.median(np.abs(Zd5[:512, None, :] - pd_lap[None, :256, :]).sum(2)))
    md2_h5 = float(np.median(np.maximum(0., (Zh5[:4096]**2).sum(1, keepdims=True) + ph_n2 - 2.0 * (Zh5[:4096] @ ph_rbf_T))))
    ml1_h5 = float(np.median(np.abs(Zh5[:512, None, :] - ph_lap[None, :256, :]).sum(2)))
    g5_params = np.array([
        0.75 / md2_d5, 1.35 / md2_d5, 3.40 / md2_d5, 1.35 / max(ml1_d5, 1.0),
        0.75 / md2_h5, 1.35 / md2_h5, 3.40 / md2_h5, 1.35 / max(ml1_h5, 1.0),
    ], dtype=np.float32)
    P_m5 = head_lim + K_rbf_d + K_poly_d + K_lap_d + K_rbf_h + K_poly_h + K_lap_h
    m5_buf = np.empty((8192, P_m5), np.float32)

    def build_m5_batch(idx):
        hb = np.ascontiguousarray(Cn_t[idx, :head_lim], np.float32)
        zdb = np.ascontiguousarray(Zd5[idx], np.float32)
        zhb = np.ascontiguousarray(Zh5[idx], np.float32)
        B = len(zdb)
        d2_d = np.ascontiguousarray((zdb * zdb).sum(1, keepdims=True) + pd_n2 - np.float32(2.0) * (zdb @ pd_rbf_T), np.float32)
        cs_d = np.ascontiguousarray((zdb / (np.linalg.norm(zdb, axis=1, keepdims=True) + np.float32(1e-6))) @ pd_poly_T, np.float32)
        d2_h = np.ascontiguousarray((zhb * zhb).sum(1, keepdims=True) + ph_n2 - np.float32(2.0) * (zhb @ ph_rbf_T), np.float32)
        cs_h = np.ascontiguousarray((zhb / (np.linalg.norm(zhb, axis=1, keepdims=True) + np.float32(1e-6))) @ ph_poly_T, np.float32)
        out = m5_buf[:B]
        lib.dual_task_krr_cpp(
            _ptr(hb), head_lim, _ptr(zdb), D_d5, _ptr(pd_lap), K_lap_d, _ptr(zhb), D_h5, _ptr(ph_lap), K_lap_h,
            _ptr(d2_d), K_rbf_d, _ptr(cs_d), K_poly_d, _ptr(d2_h), K_rbf_h, _ptr(cs_h), K_poly_h, B,
            ct.c_float(g5_params[0]), ct.c_float(g5_params[1]), ct.c_float(g5_params[2]), ct.c_float(g5_params[3]),
            ct.c_float(g5_params[4]), ct.c_float(g5_params[5]), ct.c_float(g5_params[6]), ct.c_float(g5_params[7]),
            _ptr(out)
        )
        return out

    p_m5_oof, W_m5, b_m5 = solve_4chr_rkhs_cv(
        build_m5_batch, N, y_tr, folds, [15000., 45000.],
        lambda P: np.where(np.arange(P) < head_lim, np.float32(0.20), np.float32(1.0)),
        "Model 4a-5 Procrustes-OOF Dual-Task Shift-Invariant Enhanceosome KRR"
    )
    del Zd5, Zh5

    if reuse_m7 and os.path.exists(s4b_path):
        prev7 = {k: v for k, v in np.load(s4b_path).items()}
        P_unsup, lin7_cols = prev7["P_unsup"], prev7["lin7_cols"]
        protos7, g7_params = prev7["protos7"], prev7["g7_params"]
        p_m7_oof, W_m7, b_m7 = prev7["p_m7_oof"], prev7["W_m7"], prev7["b_m7"]
        print(f"[Stage 4b] Reused cached 100%-Unsupervised Model 4a-7 OOF=({pearsonr(p_m7_oof[:,0], d)[0]:.5f}, {pearsonr(p_m7_oof[:,1], h)[0]:.5f})")
    else:
        # 3. Model 4a-7: 100% Unsupervised Biophysical Hotspot + Non-Monotonic Repeat + Cholesky Field KRR (K=7,680)
        def whiten_cn_slice(sl_a, sl_b, k_keep):
            sub = Cn_t[::4, sl_a:sl_b]
            ew_s, ev_s = np.linalg.eigh((sub.T @ sub) / len(sub) + 0.04 * np.eye(sl_b - sl_a, dtype=np.float32))
            tk = np.argsort(-ew_s)[:k_keep]
            return (ev_s[:, tk] * ((ew_s[tk] + 0.08) ** (-0.35))[None, :]).astype(np.float32)

        o_z1 = head_lim
        o_xf = o_z1 + 872
        o_z3 = o_xf + 570
        o_z9 = o_z3 + 320
        P_u_z1 = whiten_cn_slice(o_z1, o_xf, 56)
        P_u_xf = whiten_cn_slice(o_xf, o_z3, 44)
        P_u_z3 = whiten_cn_slice(o_z3, o_z9, 48)
        P_u_z9 = whiten_cn_slice(o_z9, D_c, 52)
        P_unsup = np.zeros((D_c - head_lim, 200), dtype=np.float32)
        P_unsup[:872, :56] = P_u_z1
        P_unsup[872:872 + 570, 56:100] = P_u_xf
        P_unsup[1442:1442 + 320, 100:148] = P_u_z3
        P_unsup[1762:, 148:200] = P_u_z9
        P_unsup = np.ascontiguousarray(P_unsup, np.float32)
        Zunsup = np.ascontiguousarray(Cn_t[:, head_lim:] @ P_unsup, np.float32)
        D_u7 = 200

        lin7_cols = np.array([*range(head_lim), *range(o_z3, D_c)], dtype=np.int32)  # 120 + 320 + 352 = 792
        D_lin7 = len(lin7_cols)
        K_lap7 = 1536
        protos7 = fast_kmeans(Zunsup[sel_p], 6144 + K_lap7, n_iter=10, seed=909).astype(np.float32)
        p7_rbf_T = np.ascontiguousarray(protos7[:5376].T, np.float32)
        p7_n2 = (protos7[:5376]**2).sum(1)[None, :].astype(np.float32)
        p7_poly_T = np.ascontiguousarray((protos7[5376:6144] / (np.linalg.norm(protos7[5376:6144], axis=1, keepdims=True) + np.float32(1e-6))).T, np.float32)
        p7_lap = np.ascontiguousarray(protos7[6144:], np.float32)
        md2_7 = float(np.median(np.maximum(np.float32(0.), (Zunsup[:4096]**2).sum(1, keepdims=True) + p7_n2 - np.float32(2.0) * (Zunsup[:4096] @ p7_rbf_T))))
        ml1_7 = float(np.median(np.abs(Zunsup[:512, None, :] - p7_lap[None, :256, :]).sum(2)))
        g7_params = np.array([0.38 / md2_7, 1.15 / md2_7, 2.75 / md2_7, 5.20 / md2_7, 1.00 / max(ml1_7, 1.0), 2.25 / max(ml1_7, 1.0)], dtype=np.float32)
        m7_buf = np.empty((8192, D_lin7 + 6144 + K_lap7), np.float32)

        def build_m7_batch(idx):
            lb = np.ascontiguousarray(Cn_t[idx][:, lin7_cols], np.float32)
            zb = np.ascontiguousarray(Zunsup[idx], np.float32)
            B = len(zb)
            d2 = np.ascontiguousarray((zb * zb).sum(1, keepdims=True) + p7_n2 - np.float32(2.0) * (zb @ p7_rbf_T), np.float32)
            cs = np.ascontiguousarray((zb / (np.linalg.norm(zb, axis=1, keepdims=True) + np.float32(1e-6))) @ p7_poly_T, np.float32)
            out = m7_buf[:B]
            lib.krr_map_cpp(_ptr(lb), D_lin7, _ptr(zb), D_u7, _ptr(p7_lap), K_lap7, _ptr(d2), _ptr(cs), B,
                            ct.c_float(g7_params[0]), ct.c_float(g7_params[1]), ct.c_float(g7_params[2]), ct.c_float(g7_params[3]),
                            ct.c_float(g7_params[4]), ct.c_float(g7_params[5]), _ptr(out))
            return out

        p_m7_oof, W_m7, b_m7 = solve_4chr_rkhs_cv(
            build_m7_batch, N, y_tr, folds, [16000., 50000.],
            lambda P: np.where(np.arange(P) < D_lin7, np.float32(0.24), np.float32(1.0)),
            "Model 4a-7 Unsupervised Biophysical+Repeat+Hotspot KRR"
        )
        del Zunsup

    np.savez(
        s4b_path,
        P_q64=P_q64, protos4=protos4, g4_params=g4_params, p_m4_oof=p_m4_oof, W_m4=W_m4, b_m4=b_m4,
        Pd_58=Pd_58, Ph_46=Ph_46, pr_d5=pr_d5, pr_h5=pr_h5, g5_params=g5_params, p_m5_oof=p_m5_oof, W_m5=W_m5, b_m5=b_m5,
        P_unsup=P_unsup, lin7_cols=lin7_cols, protos7=protos7, g7_params=g7_params, p_m7_oof=p_m7_oof, W_m7=W_m7, b_m7=b_m7,
    )
    print(f"[Stage 4b] Saved KRR 4a-4/5/7 checkpoints in {time.time()-t0:.1f}s")


def _solve_nn_meta_ridge(G7, rhs7, lpk, eye_p, w_prior):
    """Closed-form active-set Cholesky solver enforcing non-negative model weights w[:6] >= 0 (free intercept w[6])."""
    active = list(range(7))
    w_full = np.zeros(7, dtype=np.float64)
    for _ in range(7):
        idx_a = np.array(active, dtype=np.int32)
        Ga = G7[np.ix_(idx_a, idx_a)] + lpk * eye_p[np.ix_(idx_a, idx_a)]
        ra = rhs7[idx_a] + lpk * (eye_p[np.ix_(idx_a, idx_a)] @ w_prior[idx_a])
        wa = solve(Ga, ra, assume_a="pos")
        w_full.fill(0.0)
        w_full[idx_a] = wa
        neg_models = [j for j in active if j < 6 and w_full[j] < -1e-9]
        if not neg_models:
            w_full[:6] = np.maximum(0.0, w_full[:6])
            return w_full
        active.remove(min(neg_models, key=lambda j: w_full[j]))
    return w_full


def fit_stage_4c_and_package(lib, checkpoint_dir):
    t0 = time.time()
    os.makedirs(checkpoint_dir, exist_ok=True)
    seq_tr, rc_tr, y_tr, folds = _load_train_unique()
    N, L = seq_tr.shape
    Cn_t, cmu, csd, head_lim, e9a_oof, _, _, _, _ = _assemble_cn_train()
    D_c = Cn_t.shape[1]
    o_z9 = head_lim + 872 + 570 + 320
    Z9a_nt = Cn_t[:, o_z9:D_c].copy()
    del Cn_t

    s4a = np.load(os.path.join(FIT_CACHE_DIR, "stage_4a.npz"))
    s4b = np.load(os.path.join(FIT_CACHE_DIR, "stage_4b.npz"))
    P_anch_t = s4a["P_anch_t"]
    p_m1_oof, p_m2_oof = s4a["p_m1_oof"], s4a["p_m2_oof"]
    p_m4_oof, p_m5_oof, p_m7_oof = s4b["p_m4_oof"], s4b["p_m5_oof"], s4b["p_m7_oof"]

    def mean_chr_pcc(p_1d, y_1d):
        return 0.25 * sum(float(pearsonr(p_1d[folds == f], y_1d[folds == f])[0]) for f in (0, 1, 2, 3))

    # 1. OOF-Tuned Non-Negative Active-Set Simplex-Shrunk Closed-Form Meta-Blend
    p_base_oof = np.empty_like(y_tr, np.float32)
    w_prior = np.array([0.02, 0.17, 0.21, 0.22, 0.22, 0.16, 0.0], dtype=np.float64)
    lam_p_grid = [18000.0, 35000.0, 65000.0, 140000.0]
    W_blend = np.zeros((7, 2), dtype=np.float32)
    eye_p = np.eye(7); eye_p[-1, -1] = 0.0
    for c in range(2):
        Xp_t = np.column_stack([P_anch_t[:, c], p_m1_oof[:, c], p_m2_oof[:, c], p_m4_oof[:, c], p_m5_oof[:, c], p_m7_oof[:, c], np.ones(N, np.float32)])
        best_lp, best_r, best_oof_c = None, -1.0, None
        for lp_ref in lam_p_grid:
            lam_p = lp_ref * (float(N) / N_REF)
            oof_c = np.empty(N, np.float32)
            for fid in (0, 1, 2, 3):
                mf = (folds == fid)
                lpk = lam_p * (float((~mf).sum()) / float(N))
                wk = _solve_nn_meta_ridge((Xp_t[~mf].T @ Xp_t[~mf]).astype(np.float64),
                                          (Xp_t[~mf].T @ y_tr[~mf, c]).astype(np.float64), lpk, eye_p, w_prior)
                oof_c[mf] = Xp_t[mf] @ wk
            rc_val = mean_chr_pcc(oof_c, y_tr[:, c])
            if rc_val > best_r:
                best_r, best_lp, best_oof_c = rc_val, lp_ref, oof_c
        p_base_oof[:, c] = best_oof_c
        lam_p_best = best_lp * (float(N) / N_REF)
        w_bl = _solve_nn_meta_ridge((Xp_t.T @ Xp_t).astype(np.float64),
                                    (Xp_t.T @ y_tr[:, c]).astype(np.float64), lam_p_best, eye_p, w_prior)
        W_blend[:, c] = w_bl.astype(np.float32)
        print(f"  [Parametric Non-Negative Simplex Weights task {c} (lam={best_lp})]: {np.round(w_bl, 4)} -> Mean-Chr OOF={best_r:.5f}")
    f0 = (folds == 0)
    print(f"  [Pre-Veto Parametric] Mean-Chr OOF=({mean_chr_pcc(p_base_oof[:,0], y_tr[:,0]):.5f}, {mean_chr_pcc(p_base_oof[:,1], y_tr[:,1]):.5f}) | Fold0=({pearsonr(p_base_oof[f0,0], y_tr[f0,0])[0]:.5f}, {pearsonr(p_base_oof[f0,1], y_tr[f0,1])[0]:.5f})")

    # 2. Clipped & Zero-Harm-Guarded Microsatellite Repeat-Collapse Veto
    Xv_t = _build_veto_features(p_base_oof, Z9a_nt, e9a_oof)
    mv_v = Xv_t.mean(0, keepdims=True).astype(np.float32)
    sv_v = np.maximum(Xv_t.std(0, keepdims=True), np.float32(1e-5)).astype(np.float32)
    Xvt_n = np.clip((Xv_t - mv_v) / sv_v, np.float32(-4.5), np.float32(4.5))
    res_b = (y_tr - p_base_oof).astype(np.float64)
    lams_v = [20000., 60000., 180000., 500000.]
    oof_v = {lv: np.empty_like(y_tr) for lv in lams_v}
    for fid in (0, 1, 2, 3):
        mf = (folds == fid)
        sc = float((~mf).sum()) / N_REF
        rm = res_b[~mf].mean(0, keepdims=True)
        Gv = (Xvt_n[~mf].T @ Xvt_n[~mf]).astype(np.float64)
        Hv = (Xvt_n[~mf].T @ (res_b[~mf] - rm)).astype(np.float64)
        for lv in lams_v:
            Wk = solve(Gv + (lv * sc) * np.eye(Xvt_n.shape[1]), Hv, assume_a="pos")
            oof_v[lv][mf] = p_base_oof[mf] + (Xvt_n[mf] @ Wk + rm).astype(np.float32)

    Gv_all = (Xvt_n.T @ Xvt_n).astype(np.float64); rm_b = res_b.mean(0, keepdims=True)
    sc_all = float(N) / N_REF
    p_param_oof = p_base_oof.copy()
    W_veto = np.zeros((Xvt_n.shape[1], 2), dtype=np.float32)
    b_veto = np.zeros(2, dtype=np.float32)
    for c in range(2):
        r0 = mean_chr_pcc(p_base_oof[:, c], y_tr[:, c])
        bl_c = max(lams_v, key=lambda lv: mean_chr_pcc(oof_v[lv][:, c], y_tr[:, c]))
        rv = mean_chr_pcc(oof_v[bl_c][:, c], y_tr[:, c])
        if rv > r0 + 1e-5:
            p_param_oof[:, c] = oof_v[bl_c][:, c]
            W_veto[:, c] = solve(Gv_all + (bl_c * sc_all) * np.eye(Xvt_n.shape[1]), (Xvt_n.T @ (res_b[:, c] - rm_b[0, c])).astype(np.float64), assume_a="pos").astype(np.float32)
            b_veto[c] = np.float32(rm_b[0, c])
            print(f"  [Veto task {c} activated (lam={bl_c})]: Mean-Chr OOF {r0:.5f} -> {rv:.5f}")
    rd_po, rh_po = mean_chr_pcc(p_param_oof[:, 0], y_tr[:, 0]), mean_chr_pcc(p_param_oof[:, 1], y_tr[:, 1])
    print(f"\n>>> [PURE PARAMETRIC HL MEAN-4CHR OOF (N={N})] Dev={rd_po:.5f} | Hk={rh_po:.5f} | Mean={0.5*(rd_po+rh_po):.5f} | Fold0=({pearsonr(p_param_oof[f0,0], y_tr[f0,0])[0]:.5f}, {pearsonr(p_param_oof[f0,1], y_tr[f0,1])[0]:.5f}) <<<")

    # 3. Pre-Indexed 5-Seed (11/12-mer) Exact-Palindrome Spaced-Seed Homology OOF & Zero-Origin Meta-Blender
    t_h = time.time()
    m16_a = pext_mask_from_str("XXX.X.XXXX.X.XXX")
    m16_b = pext_mask_from_str("XX.XX.XXXX.XX.XX")
    m15_a = pext_mask_from_str("XXX.XX.X.XX.XXX")
    m15_b = pext_mask_from_str("XX.XXX...XXX.XX")
    ty4_trn = np.ascontiguousarray(np.hstack([y_tr, y_tr - p_param_oof]), np.float32)

    hom_oof = np.zeros((N, 18), np.float32)
    for fid in (0, 1, 2, 3):
        mf = (folds == fid)
        s_in, r_in, y_in = np.ascontiguousarray(seq_tr[~mf]), np.ascontiguousarray(rc_tr[~mf]), np.ascontiguousarray(ty4_trn[~mf])
        s_out, r_out = np.ascontiguousarray(seq_tr[mf]), np.ascontiguousarray(rc_tr[mf])
        hdl = lib.hom5_build_index_cpp(_ptr(s_in), _ptr(r_in), len(s_in), L, ct.c_uint32(m16_a), ct.c_uint32(m16_b), ct.c_uint32(m15_a), ct.c_uint32(m15_b), _ptr(y_in))
        buf = np.zeros((mf.sum(), 18), np.float32)
        lib.hom5_query_cpp(ct.c_void_p(hdl), _ptr(s_out), _ptr(r_out), int(mf.sum()), _ptr(buf))
        lib.hom5_free_index_cpp(ct.c_void_p(hdl))
        hom_oof[mf] = buf
    print(f"[Stage 4c] 5-Seed (11/12-mer) Spaced Homology 4-Chr OOF computed in {time.time()-t_h:.1f}s")

    Xm_t = _build_hom_meta(p_param_oof, hom_oof)
    mm_h = np.zeros((1, Xm_t.shape[1]), dtype=np.float32)
    sm_h = np.maximum(np.sqrt((Xm_t * Xm_t).mean(0, keepdims=True)), np.float32(1e-4)).astype(np.float32)
    Xnt = np.clip(Xm_t / sm_h, np.float32(-6.0), np.float32(6.0))
    res_h = (y_tr - p_param_oof).astype(np.float64)
    lams_m = [300., 900., 2800., 8500., 25000.]
    oof_m = {lm: np.empty_like(y_tr) for lm in lams_m}
    for fid in (0, 1, 2, 3):
        mf = (folds == fid)
        sc = float((~mf).sum()) / N_REF
        Gm = (Xnt[~mf].T @ Xnt[~mf]).astype(np.float64)
        Hm = (Xnt[~mf].T @ res_h[~mf]).astype(np.float64)
        for lm in lams_m:
            Wk = solve(Gm + (lm * sc) * np.eye(Xnt.shape[1]), Hm, assume_a="pos")
            oof_m[lm][mf] = p_param_oof[mf] + (Xnt[mf] @ Wk).astype(np.float32)
    best_lm_d = max(lams_m, key=lambda lm: mean_chr_pcc(oof_m[lm][:, 0], y_tr[:, 0]))
    best_lm_h = max(lams_m, key=lambda lm: mean_chr_pcc(oof_m[lm][:, 1], y_tr[:, 1]))
    p_full_oof = np.column_stack([oof_m[best_lm_d][:, 0], oof_m[best_lm_h][:, 1]]).astype(np.float32)
    Gm_all = (Xnt.T @ Xnt).astype(np.float64)
    W_hom = np.column_stack([
        solve(Gm_all + (best_lm_d * sc_all) * np.eye(Xnt.shape[1]), (Xnt.T @ res_h[:, 0]).astype(np.float64), assume_a="pos"),
        solve(Gm_all + (best_lm_h * sc_all) * np.eye(Xnt.shape[1]), (Xnt.T @ res_h[:, 1]).astype(np.float64), assume_a="pos"),
    ]).astype(np.float32)
    b_hom = np.zeros(2, dtype=np.float32)
    rd_fo, rh_fo = mean_chr_pcc(p_full_oof[:, 0], y_tr[:, 0]), mean_chr_pcc(p_full_oof[:, 1], y_tr[:, 1])
    print(f">>> [FULL HL MEAN-4CHR OOF (N={N}, lam={[best_lm_d, best_lm_h]})] Dev={rd_fo:.5f} (+{rd_fo-rd_po:.5f}) | Hk={rh_fo:.5f} (+{rh_fo-rh_po:.5f}) | Fold0=({pearsonr(p_full_oof[f0,0], y_tr[f0,0])[0]:.5f}, {pearsonr(p_full_oof[f0,1], y_tr[f0,1])[0]:.5f}) <<<\n")

    # 4. Serialize Compact Checkpoints into checkpoint_dir
    c1 = np.load(os.path.join(FIT_CACHE_DIR, "stage_e1.npz"))
    c2 = np.load(os.path.join(FIT_CACHE_DIR, "stage_e237.npz"))
    c69 = np.load(os.path.join(FIT_CACHE_DIR, "stage_e69a.npz"))

    param_path = os.path.join(checkpoint_dir, "hl_parametric.npz")
    np.savez_compressed(
        param_path,
        # Engine 1v2
        e1_lL=c1["lL"], e1_lM256=c1["lM256"], e1_lR=c1["lR"], e1_roles=c1["roles"],
        e1_t6z=c1["t6z"], e1_t7=c1["t7"], e1_t8=c1["t8"], e1_tgk=c1["tgk"],
        e1_W1=c1["W1"], e1_b1=c1["b1"],
        # Engine 2 + 3 + 7
        e2_WA=c2["WA"], e2_bA=c2["bA"], e2_WB=c2["WB"], e2_bB=c2["bB"], e2_idx48=c2["idx48"],
        e2_s7_n=c2["s7_n"], e2_s7_i=c2["s7_i"], e2_s7_v=c2["s7_v"],
        e2_s8_n=c2["s8_n"], e2_s8_i=c2["s8_i"], e2_s8_v=c2["s8_v"],
        e2_s9_n=c2["s9_n"], e2_s9_i=c2["s9_i"], e2_s9_v=c2["s9_v"],
        e2_sg_n=c2["sg_n"], e2_sg_i=c2["sg_i"], e2_sg_v=c2["sg_v"],
        e3_mu_u=c2["mu_u3"], e3_sd_u=c2["sd_u3"], e3_P_win=c2["P_win"], e3_C_win=c2["C_win"],
        e3_g1=c2["g1_3"], e3_g2=c2["g2_3"], e3_W3=c2["W3"], e3_b3=c2["b3"],
        e7_W7=c2["W7"], e7_b7=c2["b7"],
        # Engine 6 + 9A
        e6_sg8_n=c69["sg8_n"], e6_sg8_i=c69["sg8_i"], e6_sg8_v=c69["sg8_v"], e6_kg8=c69["kg8"],
        e6_s10_n=c69["s10_n"], e6_s10_i=c69["s10_i"], e6_s10_v=c69["s10_v"], e6_k10=c69["k10"],
        e6_W6=c69["W6_32"], e6_b6=c69["b6_32"],
        e9_top7_slot=c69["top7_slot"], e9_W9a=c69["W9a"], e9_b9a=c69["b9a"],
        # Stage 4 Parametric
        s4_cmu=cmu, s4_csd=csd, s4_head_lim=np.int32(head_lim), s4_Wa_anch=s4a["Wa_anch"],
        s4_ep_idx=s4a["ep_idx_arr"], s4_gate_idx=s4a["gate_col_idx"], s4_W_m1=s4a["W_m1"], s4_b_m1=s4a["b_m1"],
        s4_P_met2=s4a["P_met2"], s4_protos2=s4a["protos2"], s4_g2=s4a["g2_params"], s4_W_m2=s4a["W_m2"], s4_b_m2=s4a["b_m2"],
        s4_P_q64=s4b["P_q64"], s4_protos4=s4b["protos4"], s4_g4=s4b["g4_params"], s4_W_m4=s4b["W_m4"], s4_b_m4=s4b["b_m4"],
        s4_Pd_58=s4b["Pd_58"], s4_Ph_46=s4b["Ph_46"], s4_pr_d5=s4b["pr_d5"], s4_pr_h5=s4b["pr_h5"], s4_g5=s4b["g5_params"], s4_W_m5=s4b["W_m5"], s4_b_m5=s4b["b_m5"],
        s4_P_unsup=s4b["P_unsup"], s4_lin7_cols=s4b["lin7_cols"], s4_protos7=s4b["protos7"], s4_g7=s4b["g7_params"], s4_W_m7=s4b["W_m7"], s4_b_m7=s4b["b_m7"],
        s4_W_blend=W_blend, s4_mv_v=mv_v, s4_sv_v=sv_v, s4_W_veto=W_veto, s4_b_veto=b_veto,
    )

    hom_path = os.path.join(checkpoint_dir, "hl_homology.npz")
    np.savez_compressed(
        hom_path,
        seq_nibbles=pack_nibbles(seq_tr),
        ty4_f16=ty4_trn.astype(np.float16),
        mm_h=mm_h, sm_h=sm_h, W_hom=W_hom, b_hom=b_hom,
    )

    p_mib = os.path.getsize(param_path) / (1024.0 * 1024.0)
    f_mib = p_mib + os.path.getsize(hom_path) / (1024.0 * 1024.0)
    meta = {
        "n_train_unique_loci": int(N),
        "n_chromosome_folds": 4,
        "D_cn": int(D_c),
        "head_lim": int(head_lim),
        "parametric_mib": round(p_mib, 3),
        "full_mib": round(f_mib, 3),
        "train_4chr_oof": {
            "parametric_dev_pcc": float(rd_po),
            "parametric_hk_pcc": float(rh_po),
            "full_dev_pcc": float(rd_fo),
            "full_hk_pcc": float(rh_fo),
        },
    }
    with open(os.path.join(checkpoint_dir, "hl_meta.json"), "w") as jf:
        json.dump(meta, jf, indent=2)
    print(f"[PACKAGED] Saved {param_path} ({p_mib:.2f} MiB) & {hom_path} (Full={f_mib:.2f} MiB) in {time.time()-t0:.1f}s")


def fit_and_save(checkpoint_dir, stage="all"):
    lib = compile_hl_lib()
    if stage in ("all", "e1"):
        fit_stage_e1(lib)
    if stage in ("all", "e2", "e237"):
        fit_stage_e2(lib)
    if stage in ("all", "e37", "e237"):
        fit_stage_e37(lib)
    if stage in ("all", "e69a"):
        fit_stage_e69a(lib)
    if stage in ("all", "stage4a"):
        fit_stage_4a(lib)
    if stage in ("all", "stage4b"):
        fit_stage_4b(lib)
    if stage == "stage4_sup_ab":
        fit_stage_4a(lib, reuse_m1=True)
        fit_stage_4b(lib, reuse_m7=True)
    if stage in ("all", "stage4c"):
        fit_stage_4c_and_package(lib, checkpoint_dir)


# ======================================================================================
# 6. FAST MULTI-THREADED CPU INFERENCE (PURE PARAMETRIC HL & FULL HL)
# ======================================================================================

def load_checkpoint(checkpoint_dir):
    lib = compile_hl_lib()
    param_path = os.path.join(checkpoint_dir, "hl_parametric.npz")
    hom_path = os.path.join(checkpoint_dir, "hl_homology.npz")
    p_mib = os.path.getsize(param_path) / (1024.0 * 1024.0)
    f_mib = p_mib + os.path.getsize(hom_path) / (1024.0 * 1024.0)

    cp = {k: v for k, v in np.load(param_path).items()}
    ch = {k: v for k, v in np.load(hom_path).items()}

    at5, m5, n5, m6, n6, m7, n7, m8, n8, mg, ngc = build_static_e1_maps()
    m4, _ = _cmap(4)

    def lmp(na, tp, mp):
        lt = np.full(na, -1, np.int32)
        lt[tp] = np.arange(len(tp), dtype=np.int32)
        return np.ascontiguousarray(lt[mp], np.int32)

    pext126, span126, _, _ = build_126_gkm_maps()
    pext32, span32, _, _ = build_32_helical_dimer_gkm8_masks()
    m7_9a, tri_rep_cls = build_e9a_static_tables()
    F15 = build_exact_parity_dct15()

    idx48 = cp["e2_idx48"]
    lL, lM256, lR, roles = (
        np.ascontiguousarray(cp["e1_lL"]),
        np.ascontiguousarray(cp["e1_lM256"]),
        np.ascontiguousarray(cp["e1_lR"]),
        np.ascontiguousarray(cp["e1_roles"]),
    )

    C_win = cp["e3_C_win"].astype(np.float32)
    c_unit = C_win / (np.linalg.norm(C_win, axis=1, keepdims=True) + np.float32(1e-6))

    def prep_krr(protos, k_rbf=5376, k_tot_rp=6144):
        pr_T = np.ascontiguousarray(protos[:k_rbf].T, np.float32)
        pn2 = np.ascontiguousarray((protos[:k_rbf]**2).sum(1), np.float32)
        pp_T = np.ascontiguousarray((protos[k_rbf:k_tot_rp] / (np.linalg.norm(protos[k_rbf:k_tot_rp], axis=1, keepdims=True) + np.float32(1e-6))).T, np.float32)
        plap = np.ascontiguousarray(protos[k_tot_rp:], np.float32)
        return pr_T, pn2, pp_T, plap

    s_trn, r_trn = unpack_nibbles(ch["seq_nibbles"], L=249)
    ty4 = np.ascontiguousarray(ch["ty4_f16"], np.float32)
    m16_a = pext_mask_from_str("XXX.X.XXXX.X.XXX")
    m16_b = pext_mask_from_str("XX.XX.XXXX.XX.XX")
    m15_a = pext_mask_from_str("XXX.XX.X.XX.XXX")
    m15_b = pext_mask_from_str("XX.XXX...XXX.XX")
    raw_hdl = lib.hom5_build_index_cpp(_ptr(s_trn), _ptr(r_trn), len(s_trn), 249,
                                       ct.c_uint32(m16_a), ct.c_uint32(m16_b), ct.c_uint32(m15_a), ct.c_uint32(m15_b), _ptr(ty4))

    return {
        "lib": lib,
        "parametric_mib": p_mib,
        "full_mib": f_mib,
        "cp": cp,
        "ch": ch,
        # Static & unpacked lookup tables
        "at5": at5, "m4": m4, "m5": m5, "n5": n5, "m6": m6, "n6": n6,
        "lL": lL, "lM256": lM256, "lR": lR, "roles": roles, "M": len(roles),
        "lL48": np.ascontiguousarray(lL[idx48]), "lM48": np.ascontiguousarray(lM256[idx48]),
        "lR48": np.ascontiguousarray(lR[idx48]), "rl48": np.ascontiguousarray(roles[idx48]),
        "e1_s6z": lmp(n6, cp["e1_t6z"], m6), "e1_k6z": len(cp["e1_t6z"]),
        "e1_s7": lmp(n7, cp["e1_t7"], m7), "e1_k7": len(cp["e1_t7"]),
        "e1_s8": lmp(n8, cp["e1_t8"], m8), "e1_k8": len(cp["e1_t8"]),
        "e1_sg": lmp(ngc, cp["e1_tgk"], mg),
        "pext126": pext126, "span126": span126,
        "e2_s7": unpack_sparse_lut(cp["e2_s7_n"], cp["e2_s7_i"], cp["e2_s7_v"]),
        "e2_s8": unpack_sparse_lut(cp["e2_s8_n"], cp["e2_s8_i"], cp["e2_s8_v"]),
        "e2_s9": unpack_sparse_lut(cp["e2_s9_n"], cp["e2_s9_i"], cp["e2_s9_v"]),
        "e2_sg": unpack_sparse_lut(cp["e2_sg_n"], cp["e2_sg_i"], cp["e2_sg_v"]),
        "C_win_416_T": np.ascontiguousarray(C_win[:416].T, np.float32),
        "c_n2_1d": np.ascontiguousarray((C_win[:416]**2).sum(1), np.float32),
        "c_unit_T": np.ascontiguousarray(c_unit[416:].T, np.float32),
        "sel_pair_arr": np.ascontiguousarray([*range(20), 64, 66, 68, 69, 70, 71, 72, 78], dtype=np.int32),
        "F15": F15,
        "pext32": pext32, "span32": span32,
        "e6_sg8": unpack_sparse_lut(cp["e6_sg8_n"], cp["e6_sg8_i"], cp["e6_sg8_v"]),
        "e6_s10": unpack_sparse_lut(cp["e6_s10_n"], cp["e6_s10_i"], cp["e6_s10_v"]),
        "m7_9a": m7_9a, "tri_rep_cls": tri_rep_cls,
        "krr2": prep_krr(cp["s4_protos2"]),
        "krr4": prep_krr(cp["s4_protos4"]),
        "krr5_d": prep_krr(cp["s4_pr_d5"], k_rbf=3300, k_tot_rp=3740),
        "krr5_h": prep_krr(cp["s4_pr_h5"], k_rbf=2100, k_tot_rp=2380),
        "krr7": prep_krr(cp["s4_protos7"]),
        "hom_handle": _HomologyIndexHandle(lib, raw_hdl),
    }


def predict_parametric(model, seq_u8, rc_u8):
    lib = model["lib"]
    cp = model["cp"]
    seq_u8 = np.ascontiguousarray(seq_u8, np.uint8)
    rc_u8 = np.ascontiguousarray(rc_u8, np.uint8)
    N, L = seq_u8.shape
    head_lim = int(cp["s4_head_lim"])
    cmu, csd = cp["s4_cmu"], cp["s4_csd"]
    D_c = cmu.shape[1]

    D_e1 = cp["e1_W1"].shape[0]
    D_Z1 = 4 * model["M"] + 64 + 40
    knots17 = np.linspace(-1.8, 3.8, 17, dtype=np.float32)
    ep_idx = cp["s4_ep_idx"]
    M_ep = len(ep_idx)
    P_pairs = (M_ep * (M_ep + 1)) // 2
    gate_idx = cp["s4_gate_idx"]

    chunk = 2048
    pred_out = np.empty((N, 2), dtype=np.float32)

    X1_b = np.empty((chunk, D_e1), np.float32)
    Z1_b = np.empty((chunk, D_Z1), np.float32)
    pA_b = np.empty((chunk, 10), np.float32)
    pB_b = np.empty((chunk, 10), np.float32)
    Xf_b = np.empty((chunk, 570), np.float32)
    Uw_b = np.empty((chunk, 15, 80), np.float32)
    X3_b = np.empty((chunk, 5966), np.float32)
    X7_b = np.empty((chunk, 11376), np.float32)
    X6_b = np.empty((chunk, 10000), np.float32)
    X9_b = np.empty((chunk, 11232), np.float32)

    dot3_b = np.empty((chunk * 15, 416), np.float32)
    cs3_b = np.empty((chunk * 15, 160), np.float32)
    dot_krr_b = np.empty((chunk, 5376), np.float32)
    cs_krr_b = np.empty((chunk, 768), np.float32)
    dot5d_b = np.empty((chunk, 3300), np.float32)
    cs5d_b = np.empty((chunk, 440), np.float32)
    dot5h_b = np.empty((chunk, 2100), np.float32)
    cs5h_b = np.empty((chunk, 280), np.float32)

    p2_rbf_T, p2_n2, p2_poly_T, p2_lap = model["krr2"]
    p4_rbf_T, p4_n2, p4_poly_T, p4_lap = model["krr4"]
    pd5_rbf_T, pd5_n2, pd5_poly_T, pd5_lap = model["krr5_d"]
    ph5_rbf_T, ph5_n2, ph5_poly_T, ph5_lap = model["krr5_h"]
    p7_rbf_T, p7_n2, p7_poly_T, p7_lap = model["krr7"]
    lin7_cols = cp["s4_lin7_cols"]
    D_lin7 = len(lin7_cols)

    WA_c = np.ascontiguousarray(cp["e2_WA"], np.float32)
    bA_c = np.ascontiguousarray(cp["e2_bA"], np.float32)
    WB_c = np.ascontiguousarray(cp["e2_WB"], np.float32)
    bB_c = np.ascontiguousarray(cp["e2_bB"], np.float32)
    W_m1_c = np.ascontiguousarray(cp["s4_W_m1"], np.float32)
    W_m1_base = W_m1_c[:-P_pairs]
    W_m1_pairs = np.ascontiguousarray(W_m1_c[-P_pairs:], np.float32)
    W_m2_c = np.ascontiguousarray(cp["s4_W_m2"], np.float32)
    W_m2_krr = np.ascontiguousarray(W_m2_c[D_c:], np.float32)
    W_m4_c = np.ascontiguousarray(cp["s4_W_m4"], np.float32)
    W_m4_krr = np.ascontiguousarray(W_m4_c[head_lim:], np.float32)
    W_m5_c = np.ascontiguousarray(cp["s4_W_m5"], np.float32)
    W_m5_krr = np.ascontiguousarray(W_m5_c[head_lim:], np.float32)
    W_m7_c = np.ascontiguousarray(cp["s4_W_m7"], np.float32)
    W_m7_krr = np.ascontiguousarray(W_m7_c[D_lin7:], np.float32)
    o_z9 = head_lim + 872 + 570 + 320

    def run_krr_infer(zb, p_rbf_T, p_n2, p_poly_T, p_lap, g, W_krr, p_out, B):
        z_n2 = np.ascontiguousarray((zb * zb).sum(1), np.float32)
        dot_k = dot_krr_b[:B]
        cs_k = cs_krr_b[:B]
        np.matmul(zb, p_rbf_T, out=dot_k)
        np.matmul(zb / (np.sqrt(z_n2)[:, None] + np.float32(1e-6)), p_poly_T, out=cs_k)
        lib.krr_infer_cpp(
            _ptr(zb), zb.shape[1], _ptr(p_lap), len(p_lap),
            _ptr(z_n2), _ptr(p_n2), _ptr(dot_k), _ptr(cs_k), B,
            ct.c_float(g[0]), ct.c_float(g[1]), ct.c_float(g[2]), ct.c_float(g[3]), ct.c_float(g[4]), ct.c_float(g[5]),
            _ptr(W_krr), _ptr(p_out)
        )

    for a in range(0, N, chunk):
        e = min(a + chunk, N)
        B = e - a
        sb = np.ascontiguousarray(seq_u8[a:e])
        rb = np.ascontiguousarray(rc_u8[a:e])

        # 1. Engine 1v2 fused X + Z1v2 in ONE pass (L1d-pinned 16-seq motif tiling)
        x1, z1 = X1_b[:B], Z1_b[:B]
        lib.extract_e1_fused(
            _ptr(sb), _ptr(rb), B, L, _ptr(model["lL"]), _ptr(model["lM256"]), _ptr(model["lR"]), _ptr(model["roles"]), model["M"],
            _ptr(model["at5"]), _ptr(model["m5"]), model["n5"], _ptr(model["m6"]), model["n6"],
            _ptr(model["e1_s6z"]), model["e1_k6z"], _ptr(model["e1_s7"]), model["e1_k7"], _ptr(model["e1_s8"]), model["e1_k8"], _ptr(model["e1_sg"]),
            _ptr(x1), D_e1, _ptr(z1), D_Z1
        )
        s1v2 = x1 @ cp["e1_W1"] + cp["e1_b1"]

        # 2. Engine 2 (single fused scan for pA, pB, field, 15win!) + Engine 3 + Engine 7
        pA, pB, xf, uw = pA_b[:B], pB_b[:B], Xf_b[:B], Uw_b[:B]
        lib.extract_cholesky_field_and_15win(
            _ptr(sb), _ptr(rb), B, L, _ptr(model["m4"]), _ptr(model["m5"]), _ptr(model["m6"]),
            _ptr(model["e2_s7"]), 1400, _ptr(model["e2_s8"]), 1400, _ptr(model["e2_s9"]), 800,
            _ptr(model["pext126"]), _ptr(model["span126"]), 126, _ptr(model["e2_sg"]), 2300,
            _ptr(WA_c), _ptr(WB_c),
            _ptr(model["lL48"]), _ptr(model["lM48"]), _ptr(model["lR48"]), _ptr(model["rl48"]), 48,
            _ptr(xf), 570, _ptr(uw),
            _ptr(bA_c), _ptr(bB_c), _ptr(pA), _ptr(pB)
        )
        z3 = extract_z3_win(uw)

        Un = np.ascontiguousarray(np.clip((uw - cp["e3_mu_u"]) / cp["e3_sd_u"], np.float32(-4.5), np.float32(4.5)), np.float32)
        Um2 = Un.reshape(B * 15, 80) @ cp["e3_P_win"]
        u_n2 = np.ascontiguousarray((Um2 * Um2).sum(1), np.float32)
        dot_3 = dot3_b[:B * 15]
        cs_3 = cs3_b[:B * 15]
        np.matmul(Um2, model["C_win_416_T"], out=dot_3)
        np.matmul(Um2 / (np.sqrt(u_n2)[:, None] + np.float32(1e-5)), model["c_unit_T"], out=cs_3)
        x3 = X3_b[:B]
        lib.pool_15win_dot_cpp(_ptr(Un), _ptr(u_n2), _ptr(model["c_n2_1d"]), _ptr(dot_3), _ptr(cs_3),
                               B, ct.c_float(float(cp["e3_g1"])), ct.c_float(float(cp["e3_g2"])), _ptr(model["sel_pair_arr"]), _ptr(x3))
        e3 = x3 @ cp["e3_W3"] + cp["e3_b3"]

        C_dct = np.ascontiguousarray(np.matmul(model["F15"][None, :, :], Un), np.float32)
        x7 = X7_b[:B]
        lib.extract_z2_dct_cross_cpp(_ptr(C_dct), B, _ptr(x7))
        e7 = x7 @ cp["e7_W7"] + cp["e7_b7"]

        # 3. Engine 6 + Engine 9A
        x6 = X6_b[:B]
        lib.extract_gkm8_and_10mer(_ptr(sb), _ptr(rb), B, L, _ptr(model["pext32"]), _ptr(model["span32"]), 32,
                                   _ptr(model["e6_sg8"]), int(cp["e6_kg8"]), _ptr(model["e6_s10"]), int(cp["e6_k10"]), _ptr(x6), 10000)
        e6 = x6 @ cp["e6_W6"] + cp["e6_b6"]

        x9 = X9_b[:B]
        lib.extract_e9a_cpp(_ptr(sb), _ptr(rb), B, L, _ptr(model["m7_9a"]), _ptr(cp["e9_top7_slot"]), _ptr(model["tri_rep_cls"]), _ptr(x9))
        z9a = x9[:, :352].copy()
        e9a = x9 @ cp["e9_W9a"] + cp["e9_b9a"]

        # 4. Stage 4 Zero-Allocation Register-Fused Parametric Multi-Kernel & Epistasis Evaluation
        C_raw = np.hstack([s1v2, pA, pB, e3, e6, e7, e9a, z1, xf, z3, z9a]).astype(np.float32)
        cb = np.ascontiguousarray(np.clip((C_raw - cmu) / csd, np.float32(-5.0), np.float32(5.0)), np.float32)
        hb = np.ascontiguousarray(cb[:, :head_lim], np.float32)

        P_anch = np.hstack([hb, np.ones((B, 1), np.float32)]) @ cp["s4_Wa_anch"]

        # Model 4a-1 (zero-hstack register-fused pairwise epistasis)
        sd, sh = P_anch[:, 0], P_anch[:, 1]
        f0 = np.float32(0.0)
        sp68 = np.empty((B, 68), np.float32)
        for ki, k in enumerate(knots17):
            sp68[:, 4 * ki] = np.maximum(f0, sd - k)
            sp68[:, 4 * ki + 1] = np.maximum(f0, sh - k)
            sp68[:, 4 * ki + 2] = np.maximum(f0, k - sd)
            sp68[:, 4 * ki + 3] = np.maximum(f0, k - sh)
        gd = (1. / (1. + np.exp(-np.clip(1.6 * (sd - 0.25), -12., 12.)))).astype(np.float32)
        gh = (1. / (1. + np.exp(-np.clip(1.6 * (sh - 0.20), -12., 12.)))).astype(np.float32)
        gc = cb[:, gate_idx]
        o_sp = 3 + D_c
        o_g1 = o_sp + 68
        o_g2 = o_g1 + len(gate_idx)
        p_m1 = np.ascontiguousarray(
            P_anch @ W_m1_base[:2]
            + (sd - sh)[:, None] * W_m1_base[2:3]
            + cb @ W_m1_base[3:o_sp]
            + sp68 @ W_m1_base[o_sp:o_g1]
            + gd[:, None] * (gc @ W_m1_base[o_g1:o_g2])
            + gh[:, None] * (gc @ W_m1_base[o_g2:])
            + cp["s4_b_m1"],
            np.float32,
        )
        E_ep = np.ascontiguousarray(cb[:, ep_idx], np.float32)
        lib.ep_pairs_infer_cpp(_ptr(E_ep), B, M_ep, _ptr(W_m1_pairs), _ptr(p_m1))

        # Model 4a-2 (register-fused KRR)
        zb2 = np.ascontiguousarray(cb @ cp["s4_P_met2"], np.float32)
        p_m2 = np.ascontiguousarray(cb @ W_m2_c[:D_c] + cp["s4_b_m2"], np.float32)
        run_krr_infer(zb2, p2_rbf_T, p2_n2, p2_poly_T, p2_lap, cp["s4_g2"], W_m2_krr, p_m2, B)

        # Model 4a-4 (register-fused KRR)
        zb4 = np.ascontiguousarray(cb @ cp["s4_P_q64"], np.float32)
        p_m4 = np.ascontiguousarray(hb @ W_m4_c[:head_lim] + cp["s4_b_m4"], np.float32)
        run_krr_infer(zb4, p4_rbf_T, p4_n2, p4_poly_T, p4_lap, cp["s4_g4"], W_m4_krr, p_m4, B)

        # Model 4a-5 (register-fused Dual-Task KRR)
        zdb = np.ascontiguousarray(cb @ cp["s4_Pd_58"], np.float32)
        zhb = np.ascontiguousarray(cb @ cp["s4_Ph_46"], np.float32)
        zd_n2 = np.ascontiguousarray((zdb * zdb).sum(1), np.float32)
        zh_n2 = np.ascontiguousarray((zhb * zhb).sum(1), np.float32)
        dot_d5, cs_d5 = dot5d_b[:B], cs5d_b[:B]
        dot_h5, cs_h5 = dot5h_b[:B], cs5h_b[:B]
        np.matmul(zdb, pd5_rbf_T, out=dot_d5)
        np.matmul(zdb / (np.sqrt(zd_n2)[:, None] + np.float32(1e-6)), pd5_poly_T, out=cs_d5)
        np.matmul(zhb, ph5_rbf_T, out=dot_h5)
        np.matmul(zhb / (np.sqrt(zh_n2)[:, None] + np.float32(1e-6)), ph5_poly_T, out=cs_h5)
        g5 = cp["s4_g5"]
        p_m5 = np.ascontiguousarray(hb @ W_m5_c[:head_lim] + cp["s4_b_m5"], np.float32)
        lib.dual_task_krr_infer_cpp(
            _ptr(zdb), zdb.shape[1], _ptr(pd5_lap), len(pd5_lap),
            _ptr(zhb), zhb.shape[1], _ptr(ph5_lap), len(ph5_lap),
            _ptr(zd_n2), _ptr(pd5_n2), _ptr(dot_d5), 3300, _ptr(cs_d5), 440,
            _ptr(zh_n2), _ptr(ph5_n2), _ptr(dot_h5), 2100, _ptr(cs_h5), 280, B,
            ct.c_float(g5[0]), ct.c_float(g5[1]), ct.c_float(g5[2]), ct.c_float(g5[3]),
            ct.c_float(g5[4]), ct.c_float(g5[5]), ct.c_float(g5[6]), ct.c_float(g5[7]),
            _ptr(W_m5_krr), _ptr(p_m5)
        )

        # Model 4a-7 (register-fused Unsupervised KRR)
        lb7 = np.ascontiguousarray(cb[:, lin7_cols], np.float32)
        zb7 = np.ascontiguousarray(cb[:, head_lim:] @ cp["s4_P_unsup"], np.float32)
        p_m7 = np.ascontiguousarray(lb7 @ W_m7_c[:D_lin7] + cp["s4_b_m7"], np.float32)
        run_krr_infer(zb7, p7_rbf_T, p7_n2, p7_poly_T, p7_lap, cp["s4_g7"], W_m7_krr, p_m7, B)

        W_bl = cp["s4_W_blend"]
        ones_b = np.ones(B, np.float32)
        p_base = np.column_stack([
            np.column_stack([P_anch[:, 0], p_m1[:, 0], p_m2[:, 0], p_m4[:, 0], p_m5[:, 0], p_m7[:, 0], ones_b]) @ W_bl[:, 0],
            np.column_stack([P_anch[:, 1], p_m1[:, 1], p_m2[:, 1], p_m4[:, 1], p_m5[:, 1], p_m7[:, 1], ones_b]) @ W_bl[:, 1],
        ]).astype(np.float32)

        Xv = np.clip((_build_veto_features(p_base, cb[:, o_z9:D_c], e9a) - cp["s4_mv_v"]) / cp["s4_sv_v"], np.float32(-4.5), np.float32(4.5))
        pred_out[a:e] = p_base + (Xv @ cp["s4_W_veto"] + cp["s4_b_veto"])

    return pred_out


def predict_both(model, seq_u8, rc_u8, precomputed_param=None):
    seq_u8 = np.ascontiguousarray(seq_u8, np.uint8)
    rc_u8 = np.ascontiguousarray(rc_u8, np.uint8)
    pred_param = predict_parametric(model, seq_u8, rc_u8) if precomputed_param is None else precomputed_param
    N = len(seq_u8)
    hom_q = np.zeros((N, 18), dtype=np.float32)
    model["lib"].hom5_query_cpp(model["hom_handle"].handle, _ptr(seq_u8), _ptr(rc_u8), N, _ptr(hom_q))
    ch = model["ch"]
    Xm = np.clip((_build_hom_meta(pred_param, hom_q) - ch["mm_h"]) / ch["sm_h"], np.float32(-6.0), np.float32(6.0))
    pred_full = (pred_param + (Xm @ ch["W_hom"] + ch["b_hom"])).astype(np.float32)
    return pred_param, pred_full


def main():
    parser = argparse.ArgumentParser(description="Fit and package HL DeepSTARR Regulatory Grammar.")
    parser.add_argument("--checkpoint-dir", default=os.path.join(BASE_DIR, "artifacts_hl"))
    parser.add_argument("--stage", choices=["all", "e1", "e2", "e37", "e237", "e69a", "stage4a", "stage4b", "stage4_sup_ab", "stage4c"], default="all")
    args = parser.parse_args()
    fit_and_save(args.checkpoint_dir, stage=args.stage)


if __name__ == "__main__":
    main()
