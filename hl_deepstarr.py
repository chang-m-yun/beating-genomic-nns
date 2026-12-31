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



# ======================================================================================
# 7. HEURISTIC LEARNING v2 (CORE6 MULTI-SCALE SUMMIT MAXPOOL + CKN + RKHS + DUAL HOMOLOGY)
# ======================================================================================
# Preserves legacy v1 entrypoints as *_v1 while upgrading default load_checkpoint,
# predict_parametric, predict_both, and fit_and_save to the Zero-NN HL v2 Core6 grammar.

import zipfile as _zipfile

fit_and_save_v1 = fit_and_save
load_checkpoint_v1 = load_checkpoint
predict_parametric_v1 = predict_parametric
predict_both_v1 = predict_both

CPP_HL_V2 = r"""
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <immintrin.h>
#include <omp.h>

static inline float fexp_v2(float x) {
    x = std::max(-14.f, std::min(14.f, x));
    float fx = x * 1.44269504f;
    int32_t k = (int32_t)(fx + (fx >= 0.f ? 0.5f : -0.5f));
    float r = x - k * 0.69314718f;
    float p = 1.f + r * (1.f + r * (0.5f + r * (0.16666667f + r * 0.04166667f)));
    float pw; int32_t ki = (k + 127) << 23; memcpy(&pw, &ki, 4);
    return p * pw;
}

static inline float facos_v2(float x) {
    x = std::max(-1.f, std::min(1.f, x));
    float ax = fabsf(x);
    float ret = ((-0.0187293f * ax + 0.0742610f) * ax - 0.2121144f) * ax + 1.5707288f;
    ret *= sqrtf(std::max(0.f, 1.f - ax));
    return (x < 0.f) ? (3.14159265f - ret) : ret;
}

static inline float arccos_j1_poly(float c) {
    c = std::max(-0.999999f, std::min(0.999999f, c));
    float th = facos_v2(c);
    float sn = sqrtf(std::max(0.f, 1.f - c * c));
    return 0.318309886f * (sn + (3.14159265f - th) * c);
}

static float G_V2_AC1[4097];
static float G_V2_AC2[4097];
struct V2ArcCosLUT {
    V2ArcCosLUT() {
        auto j1_d = [](double c) {
            c = std::max(-1.0, std::min(1.0, c));
            double th = acos(c);
            return (sqrt(std::max(0.0, 1.0 - c * c)) + (3.14159265358979323846 - th) * c) * 0.31830988618379067;
        };
        for (int i = 0; i <= 4096; ++i) {
            double c = -1.0 + (2.0 * (double)i) / 4096.0;
            double v1 = j1_d(c);
            G_V2_AC1[i] = (float)v1;
            G_V2_AC2[i] = (float)j1_d(v1);
        }
    }
} g_v2_ac_lut;

static inline float arccos1_lut_fast(float c) {
    c = std::max(-1.f, std::min(1.f, c));
    float u = (c + 1.f) * 2048.f;
    int i = std::min(4095, (int)u);
    return G_V2_AC1[i] + (u - (float)i) * (G_V2_AC1[i + 1] - G_V2_AC1[i]);
}

static inline float arccos2_lut_fast(float c) {
    c = std::max(-1.f, std::min(1.f, c));
    float u = (c + 1.f) * 2048.f;
    int i = std::min(4095, (int)u);
    return G_V2_AC2[i] + (u - (float)i) * (G_V2_AC2[i + 1] - G_V2_AC2[i]);
}

struct HashEntryColVal { int32_t col; float val; };

static inline void dot_quant16_sorted(
    std::vector<HashEntryColVal>& row_e, double nm2_init,
    const float* W16, const float* b16, float* out_h16
) {
    double nm2 = nm2_init;
    for (size_t k = 0; k < row_e.size(); ++k) nm2 += (double)row_e[k].val * (double)row_e[k].val;
    std::sort(row_e.begin(), row_e.end(), [](const HashEntryColVal& a, const HashEntryColVal& b) { return a.col < b.col; });
    float inv_n = (float)(1.0 / sqrt(nm2));
    const float inv65k = 1.f / 65535.f;
    __m256 acc0 = _mm256_loadu_ps(b16);
    __m256 acc1 = _mm256_loadu_ps(b16 + 8);
    for (size_t k = 0; k < row_e.size(); ++k) {
        int q = (int)lrintf(row_e[k].val * inv_n * 65535.f);
        uint16_t qu = (uint16_t)std::max(0, std::min(65535, q));
        __m256 vx = _mm256_set1_ps((float)qu * inv65k);
        const float* wp = W16 + (size_t)row_e[k].col * 16;
        acc0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp), acc0);
        acc1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wp + 8), acc1);
    }
    _mm256_storeu_ps(out_h16, acc0);
    _mm256_storeu_ps(out_h16 + 8, acc1);
}

// ============================================================================
// A. SHARED CKN & 2-STRAND ARCCOS2 SPATIAL KERNELS (Engines B, F, G)
// ============================================================================
extern "C" void eval_dual_ckn_cpp(
    const float* dot_E, const float* dot_O, const float* norm,
    int M_rows, int K, float a_broad, float a_sharp, float* out_psi
) {
    const int k1 = K / 3, k2 = 2 * (K / 3);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M_rows; ++r) {
        float nm = norm[r];
        float inv_n = 1.f / (nm + 1e-6f);
        const float* de = dot_E + (size_t)r * K;
        const float* do_ = dot_O + (size_t)r * K;
        float* op = out_psi + (size_t)r * K;
        for (int k = 0; k < k1; ++k) {
            float cp = (de[k] + do_[k]) * inv_n, cm = (de[k] - do_[k]) * inv_n;
            float vp = fexp_v2(-a_broad * (1.f - cp)), vm = fexp_v2(-a_broad * (1.f - cm));
            op[k] = nm * (0.55f * std::max(vp, vm) + 0.45f * 0.5f * (vp + vm));
        }
        for (int k = k1; k < k2; ++k) {
            float cp = (de[k] + do_[k]) * inv_n, cm = (de[k] - do_[k]) * inv_n;
            float vp = fexp_v2(-a_sharp * (1.f - cp)), vm = fexp_v2(-a_sharp * (1.f - cm));
            op[k] = nm * (0.60f * std::max(vp, vm) + 0.40f * 0.5f * (vp + vm));
        }
        for (int k = k2; k < K; ++k) {
            float cp = (de[k] + do_[k]) * inv_n, cm = (de[k] - do_[k]) * inv_n;
            op[k] = 0.5f * nm * (arccos_j1_poly(cp) + arccos_j1_poly(cm));
        }
    }
}

extern "C" void readout_palindrome_map_cpp(
    const float* S, int B, int W, int K, int min_sep, float* out_feat
) {
    const int half_w = W / 2;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        const float* sb = S + (size_t)b * W * K;
        float* ox = out_feat + (size_t)b * 6 * K;
        float col[64];
        for (int k = 0; k < K; ++k) {
            float mx = -1e9f;
            for (int w = 0; w < W; ++w) {
                float v = sb[w * K + k];
                col[w] = v;
                if (v > mx) mx = v;
            }
            float lse = 0.f, r_core = 0.f, r_mid = 0.f, r_flk = 0.f;
            int n_core = 0, n_mid = 0, n_flk = 0;
            for (int w = 0; w < half_w; ++w) {
                int q = W - 1 - w;
                float vsum = col[w] + col[q];
                lse += fexp_v2(2.5f * (col[w] - mx)) + fexp_v2(2.5f * (col[q] - mx));
                float frac = (float)w / (float)half_w;
                if (frac < 0.34f)      { r_flk  += vsum; n_flk  += 2; }
                else if (frac < 0.67f) { r_mid  += vsum; n_mid  += 2; }
                else                   { r_core += vsum; n_core += 2; }
            }
            if (W & 1) {
                float vc = col[half_w];
                lse += fexp_v2(2.5f * (vc - mx));
                r_core += vc; n_core += 1;
            }
            float best2 = mx, pref = col[0];
            for (int w = min_sep; w < W; ++w) {
                if (col[w - min_sep] > pref) pref = col[w - min_sep];
                if (pref + col[w] > best2) best2 = pref + col[w];
            }
            ox[k]         = mx;
            ox[K + k]     = mx + 0.4f * logf(lse + 1e-6f);
            ox[2 * K + k] = std::max(0.f, best2 - mx);
            ox[3 * K + k] = r_core / (float)std::max(n_core, 1);
            ox[4 * K + k] = r_mid  / (float)std::max(n_mid, 1);
            ox[5 * K + k] = r_flk  / (float)std::max(n_flk, 1);
        }
    }
}

extern "C" void eval_z2_dense_krr_cpp(
    const float* dot_E, const float* dot_O, const float* x_n2, const float* c_n2,
    int B, int K4, float g_rbf1, float g_rbf2, float g_cauchy, float* out_K
) {
    const int k_ac2 = K4 / 3, k_ac1 = (K4 * 5) / 9, k_rb1 = (K4 * 7) / 9, k_rb2 = (K4 * 8) / 9;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        float xn2 = x_n2[b], xn = sqrtf(xn2 + 1e-8f);
        const float* de = dot_E + (size_t)b * K4;
        const float* do_ = dot_O + (size_t)b * K4;
        float* ok = out_K + (size_t)b * K4;
        for (int k = 0; k < k_ac2; ++k) {
            float cn = sqrtf(c_n2[k] + 1e-8f), inv = 1.f / (xn * cn + 1e-6f);
            ok[k] = 0.5f * xn * cn * (arccos_j1_poly(arccos_j1_poly((de[k] + do_[k]) * inv)) + arccos_j1_poly(arccos_j1_poly((de[k] - do_[k]) * inv)));
        }
        for (int k = k_ac2; k < k_ac1; ++k) {
            float cn = sqrtf(c_n2[k] + 1e-8f), inv = 1.f / (xn * cn + 1e-6f);
            ok[k] = 0.5f * xn * cn * (arccos_j1_poly((de[k] + do_[k]) * inv) + arccos_j1_poly((de[k] - do_[k]) * inv));
        }
        for (int k = k_ac1; k < k_rb1; ++k) {
            float dp2 = std::max(0.f, xn2 + c_n2[k] - 2.f * (de[k] + do_[k]));
            float dm2 = std::max(0.f, xn2 + c_n2[k] - 2.f * (de[k] - do_[k]));
            ok[k] = 0.5f * (fexp_v2(-g_rbf1 * dp2) + fexp_v2(-g_rbf1 * dm2));
        }
        for (int k = k_rb1; k < k_rb2; ++k) {
            float dp2 = std::max(0.f, xn2 + c_n2[k] - 2.f * (de[k] + do_[k]));
            float dm2 = std::max(0.f, xn2 + c_n2[k] - 2.f * (de[k] - do_[k]));
            ok[k] = 0.5f * (fexp_v2(-g_rbf2 * dp2) + fexp_v2(-g_rbf2 * dm2));
        }
        for (int k = k_rb2; k < K4; ++k) {
            float dp2 = std::max(0.f, xn2 + c_n2[k] - 2.f * (de[k] + do_[k]));
            float dm2 = std::max(0.f, xn2 + c_n2[k] - 2.f * (de[k] - do_[k]));
            ok[k] = 0.5f * (1.f / (1.f + g_cauchy * dp2) + 1.f / (1.f + g_cauchy * dm2));
        }
    }
}

// ============================================================================
// B. SHARED CENTERED JACOBI-PCG CSR SOLVER KERNELS (Training)
// ============================================================================
extern "C" void compute_diag_mean_and_rhs8_cpp(
    const int64_t* indptr, const int32_t* indices, const uint16_t* data_u16,
    const int32_t* active_rows, int N_rows, int D_act,
    const float* Y8_centered, float* out_diag_c, float* out_mu_x, float* out_rhs8
) {
    const float inv65k = 1.f / 65535.f;
    memset(out_diag_c, 0, sizeof(float) * D_act);
    memset(out_mu_x, 0, sizeof(float) * D_act);
    memset(out_rhs8, 0, sizeof(float) * (size_t)D_act * 8);
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num(), n_th = omp_get_num_threads();
        int c_lo = (int)(((int64_t)tid * D_act) / n_th);
        int c_hi = (int)(((int64_t)(tid + 1) * D_act) / n_th);
        if (tid > 0) c_lo = (c_lo + 15) & ~15;
        if (tid + 1 < n_th) c_hi = (c_hi + 15) & ~15;
        if (c_lo < c_hi) {
            for (int r = 0; r < N_rows; ++r) {
                int i = active_rows[r];
                int64_t a = indptr[i], b = indptr[i + 1];
                int64_t pos = a + (std::lower_bound(indices + a, indices + b, c_lo) - (indices + a));
                if (pos < b && indices[pos] < c_hi) {
                    __m256 vy = _mm256_loadu_ps(Y8_centered + (size_t)i * 8);
                    for (; pos < b; ++pos) {
                        int32_t col = indices[pos];
                        if (col >= c_hi) break;
                        float x = (float)data_u16[pos] * inv65k;
                        out_diag_c[col] += x * x;
                        out_mu_x[col] += x;
                        float* dst = out_rhs8 + (size_t)col * 8;
                        _mm256_storeu_ps(dst, _mm256_fmadd_ps(_mm256_set1_ps(x), vy, _mm256_loadu_ps(dst)));
                    }
                }
            }
            float invN = 1.f / (float)N_rows;
            for (int c = c_lo; c < c_hi; ++c) {
                float mu = out_mu_x[c] * invN;
                out_mu_x[c] = mu;
                out_diag_c[c] = std::max(0.f, out_diag_c[c] - (float)N_rows * mu * mu);
            }
        }
    }
}

extern "C" void csr_ata8_centered_cpp(
    const int64_t* indptr, const int32_t* indices, const uint16_t* data_u16,
    const int32_t* active_rows, int N_rows, int D_act,
    const float* mu_x, const float* P8, const float* lam_pen, float* U8_buf, float* out_AP8
) {
    const float inv65k = 1.f / 65535.f;
    double pbar_d[8] = {0};
    #pragma omp parallel num_threads(4)
    {
        double lp[8] = {0};
        #pragma omp for schedule(static)
        for (int c = 0; c < D_act; ++c) {
            double m = (double)mu_x[c];
            const float* p = P8 + (size_t)c * 8;
            for (int k = 0; k < 8; ++k) lp[k] += m * (double)p[k];
        }
        #pragma omp critical
        { for (int k = 0; k < 8; ++k) pbar_d[k] += lp[k]; }
    }
    alignas(32) float pbar_f[8];
    for (int k = 0; k < 8; ++k) pbar_f[k] = (float)pbar_d[k];
    __m256 vpbar = _mm256_load_ps(pbar_f);

    double usum_d[8] = {0};
    #pragma omp parallel num_threads(4)
    {
        double lu[8] = {0};
        alignas(32) float tmp_u[8];
        #pragma omp for schedule(static)
        for (int r = 0; r < N_rows; ++r) {
            int i = active_rows[r];
            __m256 acc = _mm256_sub_ps(_mm256_setzero_ps(), vpbar);
            for (int64_t pos = indptr[i]; pos < indptr[i + 1]; ++pos) {
                float x = (float)data_u16[pos] * inv65k;
                acc = _mm256_fmadd_ps(_mm256_set1_ps(x), _mm256_loadu_ps(P8 + (size_t)indices[pos] * 8), acc);
            }
            _mm256_storeu_ps(U8_buf + (size_t)r * 8, acc);
            _mm256_store_ps(tmp_u, acc);
            for (int k = 0; k < 8; ++k) lu[k] += (double)tmp_u[k];
        }
        #pragma omp critical
        { for (int k = 0; k < 8; ++k) usum_d[k] += lu[k]; }
    }
    alignas(32) float usum_f[8];
    for (int k = 0; k < 8; ++k) usum_f[k] = (float)usum_d[k];
    __m256 vusum = _mm256_load_ps(usum_f);

    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num(), n_th = omp_get_num_threads();
        int c_lo = (int)(((int64_t)tid * D_act) / n_th);
        int c_hi = (int)(((int64_t)(tid + 1) * D_act) / n_th);
        if (tid > 0) c_lo = (c_lo + 15) & ~15;
        if (tid + 1 < n_th) c_hi = (c_hi + 15) & ~15;
        if (c_lo < c_hi) {
            for (int c = c_lo; c < c_hi; ++c) {
                __m256 vp = _mm256_loadu_ps(P8 + (size_t)c * 8);
                _mm256_storeu_ps(out_AP8 + (size_t)c * 8, _mm256_fnmadd_ps(_mm256_set1_ps(mu_x[c]), vusum, _mm256_mul_ps(_mm256_set1_ps(lam_pen[c]), vp)));
            }
            for (int r = 0; r < N_rows; ++r) {
                int i = active_rows[r];
                int64_t a = indptr[i], b = indptr[i + 1];
                int64_t pos = a + (std::lower_bound(indices + a, indices + b, c_lo) - (indices + a));
                if (pos < b && indices[pos] < c_hi) {
                    __m256 vu = _mm256_loadu_ps(U8_buf + (size_t)r * 8);
                    for (; pos < b; ++pos) {
                        int32_t col = indices[pos];
                        if (col >= c_hi) break;
                        float x = (float)data_u16[pos] * inv65k;
                        float* dst = out_AP8 + (size_t)col * 8;
                        _mm256_storeu_ps(dst, _mm256_fmadd_ps(_mm256_set1_ps(x), vu, _mm256_loadu_ps(dst)));
                    }
                }
            }
        }
    }
}

extern "C" void csr_matvec8_cpp(
    const int64_t* indptr, const int32_t* indices, const uint16_t* data_u16,
    const int32_t* rows, int N_rows, const float* W8, const float* bias8, float* out_pred8
) {
    const float inv65k = 1.f / 65535.f;
    __m256 vb = _mm256_loadu_ps(bias8);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < N_rows; ++r) {
        int i = rows[r];
        __m256 acc = vb;
        for (int64_t pos = indptr[i]; pos < indptr[i + 1]; ++pos) {
            float x = (float)data_u16[pos] * inv65k;
            acc = _mm256_fmadd_ps(_mm256_set1_ps(x), _mm256_loadu_ps(W8 + (size_t)indices[pos] * 8), acc);
        }
        _mm256_storeu_ps(out_pred8 + (size_t)r * 8, acc);
    }
}

// ============================================================================
// C. ENGINE K: Mega11-DualSummitMaxPool-v2
// ============================================================================
struct LocalHash32K_MK {
    uint32_t keys[32768];
    int32_t  vals[32768];
    int      used[32768];
    int      n_used;
    void init() { memset(keys, 0xFF, sizeof(keys)); n_used = 0; }
    inline void add(uint32_t fid, int32_t w_fp) {
        if (w_fp <= 0) return;
        uint32_t h = (fid * 2654435761u) & 32767u;
        while (true) {
            uint32_t k = keys[h];
            if (k == fid) { vals[h] += w_fp; return; }
            if (k == 0xFFFFFFFFu) { keys[h] = fid; vals[h] = w_fp; used[n_used++] = (int)h; return; }
            h = (h + 1u) & 32767u;
        }
    }
    void clear_fast() { for (int i = 0; i < n_used; ++i) keys[used[i]] = 0xFFFFFFFFu; n_used = 0; }
};

struct MKTables {
    const int32_t *c3, *c4, *c5, *c6, *c7, *c8, *c9, *c10, *c11;
    const uint64_t *m6, *m7, *m8;
    const int32_t  *s6, *s7, *s8;
};

static inline void scan_seq_mk(const uint8_t* sf, const uint8_t* sr, int L, const MKTables& tb, LocalHash32K_MK& ht) {
    const uint32_t O_3 = 0u, O_4 = 32u, O_5 = 168u, O_6 = 680u, O_7 = 2760u, O_8 = 10952u, O_9 = 43848u;
    const uint32_t O_10 = 174920u, O_11 = 699720u, O_G6 = 2796872u, O_G7 = 2809352u, O_G8 = 2850312u;
    for (int st = 0; st < 2; ++st) {
        const uint8_t* s = st ? sr : sf;
        uint64_t c = 0ULL; int vr = 0;
        for (int p = 0; p < L; ++p) {
            uint8_t b = s[p];
            if (b > 3) { vr = 0; c = 0ULL; continue; }
            c = (c << 2) | (uint64_t)b; vr++;
            if (vr >= 3)  ht.add(O_3 + (uint32_t)tb.c3[c & 0x3FULL], 16384);
            if (vr >= 4)  ht.add(O_4 + (uint32_t)tb.c4[c & 0xFFULL], 16384);
            if (vr >= 5)  ht.add(O_5 + (uint32_t)tb.c5[c & 0x3FFULL], 16384);
            if (vr >= 6)  ht.add(O_6 + (uint32_t)tb.c6[c & 0xFFFULL], 16384);
            if (vr >= 7)  ht.add(O_7 + (uint32_t)tb.c7[c & 0x3FFFULL], 16384);
            if (vr >= 8)  ht.add(O_8 + (uint32_t)tb.c8[c & 0xFFFFULL], 16384);
            if (vr >= 9)  ht.add(O_9 + (uint32_t)tb.c9[c & 0x3FFFFULL], 16384);
            if (vr >= 10) { int id10 = tb.c10[c & 0xFFFFFULL];  if (id10 >= 0) ht.add(O_10 + (uint32_t)id10, 16384); }
            if (vr >= 11) { int id11 = tb.c11[c & 0x3FFFFFULL]; if (id11 >= 0) ht.add(O_11 + (uint32_t)id11, 16384); }
            for (int m = 0; m < 6; ++m) if (vr >= tb.s6[m]) ht.add(O_G6 + (uint32_t)m * 2080u + (uint32_t)tb.c6[_pext_u64(c, tb.m6[m])], 16384);
            for (int m = 0; m < 5; ++m) if (vr >= tb.s7[m]) ht.add(O_G7 + (uint32_t)m * 8192u + (uint32_t)tb.c7[_pext_u64(c, tb.m7[m])], 16384);
            for (int m = 0; m < 7; ++m) if (vr >= tb.s8[m]) { int id8 = tb.c8[_pext_u64(c, tb.m8[m])]; if (id8 >= 0) ht.add(O_G8 + (uint32_t)m * 32896u + (uint32_t)id8, 16384); }
        }
    }
}

extern "C" void mk_eval_lin16_cpp(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const int32_t* c3, const int32_t* c4, const int32_t* c5, const int32_t* c6, const int32_t* c7,
    const int32_t* c8, const int32_t* c9, const int32_t* c10, const int32_t* c11,
    const uint64_t* m6, const int32_t* s6, const uint64_t* m7, const int32_t* s7, const uint64_t* m8, const int32_t* s8,
    const int32_t* remap, const float* feat_scale, const float* W16, const float* b16, float* out_H16
) {
    MKTables tb = {c3, c4, c5, c6, c7, c8, c9, c10, c11, m6, m7, m8, s6, s7, s8};
    const float inv16k = 1.f / 16384.f;
    #pragma omp parallel
    {
        LocalHash32K_MK* ht = new LocalHash32K_MK();
        ht->init();
        std::vector<HashEntryColVal> row_e;
        row_e.reserve(6000);
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            ht->clear_fast();
            row_e.clear();
            scan_seq_mk(seq + (size_t)i * L, rc + (size_t)i * L, L, tb, *ht);
            for (int u = 0; u < ht->n_used; ++u) {
                int sl = ht->used[u];
                int32_t col = remap[ht->keys[sl]];
                if (col >= 0) row_e.push_back({col, log1pf((float)ht->vals[sl] * inv16k) * feat_scale[col]});
            }
            dot_quant16_sorted(row_e, 16.0, W16, b16, out_H16 + (size_t)i * 16);
        }
        delete ht;
    }
}

extern "C" void mk_build_csr_cpp(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const int32_t* c3, const int32_t* c4, const int32_t* c5, const int32_t* c6, const int32_t* c7,
    const int32_t* c8, const int32_t* c9, const int32_t* c10, const int32_t* c11,
    const uint64_t* m6, const int32_t* s6, const uint64_t* m7, const int32_t* s7, const uint64_t* m8, const int32_t* s8,
    int mode, int32_t* out_arr, const int32_t* remap, const float* feat_scale,
    const int64_t* indptr, int32_t* indices, uint16_t* data_u16, int V_raw
) {
    MKTables tb = {c3, c4, c5, c6, c7, c8, c9, c10, c11, m6, m7, m8, s6, s7, s8};
    const float inv16k = 1.f / 16384.f;
    #pragma omp parallel
    {
        LocalHash32K_MK* ht = new LocalHash32K_MK();
        ht->init();
        std::vector<int32_t> l_df;
        if (mode == 0) l_df.assign(V_raw, 0);
        std::vector<HashEntryColVal> row_e;
        if (mode == 2) row_e.reserve(6000);
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            ht->clear_fast();
            scan_seq_mk(seq + (size_t)i * L, rc + (size_t)i * L, L, tb, *ht);
            if (mode == 0) {
                for (int u = 0; u < ht->n_used; ++u) l_df[ht->keys[ht->used[u]]] += 1;
            } else if (mode == 1) {
                int cnt = 0;
                for (int u = 0; u < ht->n_used; ++u) if (remap[ht->keys[ht->used[u]]] >= 0) cnt++;
                out_arr[i] = cnt;
            } else {
                row_e.clear();
                double nm2 = 16.0;
                for (int u = 0; u < ht->n_used; ++u) {
                    int sl = ht->used[u];
                    int32_t col = remap[ht->keys[sl]];
                    if (col >= 0) {
                        float v = log1pf((float)ht->vals[sl] * inv16k) * feat_scale[col];
                        row_e.push_back({col, v});
                        nm2 += (double)v * (double)v;
                    }
                }
                std::sort(row_e.begin(), row_e.end(), [](const HashEntryColVal& a, const HashEntryColVal& b) { return a.col < b.col; });
                float inv_n = (float)(1.0 / sqrt(nm2));
                int64_t off = indptr[i];
                for (size_t k = 0; k < row_e.size(); ++k) {
                    indices[off + k] = row_e[k].col;
                    int q = (int)lrintf(row_e[k].val * inv_n * 65535.f);
                    data_u16[off + k] = (uint16_t)std::max(0, std::min(65535, q));
                }
            }
        }
        if (mode == 0) {
            #pragma omp critical
            { for (int c = 0; c < V_raw; ++c) out_arr[c] += l_df[c]; }
        }
        delete ht;
    }
}

extern "C" void extract_dual_29_69_cpp(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const int32_t* c3, const int32_t* c4, const int32_t* c5, const int32_t* c6, const int32_t* c7,
    const int32_t* c8, const int32_t* c9, const int32_t* c10, const int32_t* c11,
    const uint64_t* m6, const int32_t* s6, const uint64_t* m7, const int32_t* s7, const uint64_t* m8, const int32_t* s8,
    const int32_t* remap, const float* feat_scale, const float* W8,
    const float* lL, const float* lM256, const float* lR, const float* mu_pot, int M_pwm,
    const float* P_pwm12,
    float* out_F256, float* out_E45, float* out_O45, float* out_E19, float* out_O19
) {
    const uint32_t O_3 = 0u, O_4 = 32u, O_5 = 168u, O_6 = 680u, O_7 = 2760u, O_8 = 10952u, O_9 = 43848u;
    const uint32_t O_10 = 174920u, O_11 = 699720u, O_G6 = 2796872u, O_G7 = 2809352u, O_G8 = 2850312u;
    const int Wp = L - 11;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        const uint8_t* sf = seq + (size_t)i * L;
        const uint8_t* sr = rc  + (size_t)i * L;
        double Ed[8][256];
        memset(Ed, 0, sizeof(Ed));
        for (int st = 0; st < 2; ++st) {
            const uint8_t* s = st ? sr : sf;
            uint64_t c = 0ULL; int vr = 0;
            for (int p = 0; p < L; ++p) {
                uint8_t b = s[p];
                if (b > 3) { vr = 0; c = 0ULL; continue; }
                c = (c << 2) | (uint64_t)b; vr++;
                auto add_bp = [&](uint32_t raw_id, int spn) {
                    int32_t col = remap[raw_id];
                    if (col < 0) return;
                    const float* wv = W8 + (size_t)col * 8;
                    int p2 = 2 * p - (spn - 1);
                    int c1 = p2 >> 1, c2 = (p2 + 1) >> 1;
                    int q1 = st ? (L - 1 - c1) : c1, q2 = st ? (L - 1 - c2) : c2;
                    if (spn >= 10) {
                        double sc = 0.25 * (double)feat_scale[col] * 22.0;
                        int aL = p - spn + 2, aR = p - 1;
                        int qL = st ? (L - 1 - aL) : aL, qR = st ? (L - 1 - aR) : aR;
                        for (int ch = 0; ch < 8; ++ch) {
                            double v = sc * (double)wv[ch];
                            Ed[ch][qL] += v; Ed[ch][q1] += v; Ed[ch][q2] += v; Ed[ch][qR] += v;
                        }
                    } else {
                        double sc = 0.5 * (double)feat_scale[col] * 22.0;
                        for (int ch = 0; ch < 8; ++ch) {
                            double v = sc * (double)wv[ch];
                            Ed[ch][q1] += v; Ed[ch][q2] += v;
                        }
                    }
                };
                if (vr >= 3)  add_bp(O_3 + (uint32_t)c3[c & 0x3FULL], 3);
                if (vr >= 4)  add_bp(O_4 + (uint32_t)c4[c & 0xFFULL], 4);
                if (vr >= 5)  add_bp(O_5 + (uint32_t)c5[c & 0x3FFULL], 5);
                if (vr >= 6)  add_bp(O_6 + (uint32_t)c6[c & 0xFFFULL], 6);
                if (vr >= 7)  add_bp(O_7 + (uint32_t)c7[c & 0x3FFFULL], 7);
                if (vr >= 8)  add_bp(O_8 + (uint32_t)c8[c & 0xFFFFULL], 8);
                if (vr >= 9)  add_bp(O_9 + (uint32_t)c9[c & 0x3FFFFULL], 9);
                if (vr >= 10) { int id10 = c10[c & 0xFFFFFULL];  if (id10 >= 0) add_bp(O_10 + (uint32_t)id10, 10); }
                if (vr >= 11) { int id11 = c11[c & 0x3FFFFFULL]; if (id11 >= 0) add_bp(O_11 + (uint32_t)id11, 11); }
                for (int m = 0; m < 6; ++m) if (vr >= s6[m]) add_bp(O_G6 + (uint32_t)m * 2080u + (uint32_t)c6[_pext_u64(c, m6[m])], s6[m]);
                for (int m = 0; m < 5; ++m) if (vr >= s7[m]) add_bp(O_G7 + (uint32_t)m * 8192u + (uint32_t)c7[_pext_u64(c, m7[m])], s7[m]);
                for (int m = 0; m < 7; ++m) if (vr >= s8[m]) { int id8 = c8[_pext_u64(c, m8[m])]; if (id8 >= 0) add_bp(O_G8 + (uint32_t)m * 32896u + (uint32_t)id8, s8[m]); }
            }
        }

        uint16_t lf[240], mf[240], rf[240], lr[240], mr[240], rr[240];
        int16_t c6_s[2][250];
        for (int st = 0; st < 2; ++st) {
            for (int p = 0; p <= L - 6; ++p) c6_s[st][p] = -1;
            const uint8_t* s = st ? sr : sf;
            int cc = 0, vv = 0;
            for (int p = 0; p < L; ++p) {
                if (s[p] > 3) { vv = 0; cc = 0; }
                else { cc = ((cc << 2) | s[p]) & 0xFFF; if (++vv >= 6) c6_s[st][p - 5] = (int16_t)cc; }
            }
        }
        for (int p = 0; p < Wp; ++p) {
            int q = Wp - 1 - p;
            int a = c6_s[0][p], b = c6_s[0][p+6], cv = c6_s[1][q], dv = c6_s[1][q+6];
            if (a >= 0 && b >= 0 && cv >= 0 && dv >= 0) {
                lf[p] = (uint16_t)a; rf[p] = (uint16_t)b; mf[p] = (uint16_t)(((a & 15) << 4) | (b >> 8));
                lr[p] = (uint16_t)cv; rr[p] = (uint16_t)dv; mr[p] = (uint16_t)(((cv & 15) << 4) | (dv >> 8));
            } else {
                lf[p] = rf[p] = lr[p] = rr[p] = 4096; mf[p] = mr[p] = 256;
            }
        }

        double Occ[12][256], Pol[12][256];
        memset(Occ, 0, sizeof(Occ)); memset(Pol, 0, sizeof(Pol));
        for (int m = 0; m < M_pwm; ++m) {
            const float* tL = lL + (size_t)m * 4097;
            const float* tM = lM256 + (size_t)m * 257;
            const float* tR = lR + (size_t)m * 4097;
            const float* pm = P_pwm12 + (size_t)m * 12;
            const float pot = mu_pot[m], thr = pot - 1.75f;
            for (int p = 0; p < Wp; ++p) {
                float efp = tL[lf[p]] + tM[mf[p]] + tR[rf[p]];
                float erp = tL[lr[p]] + tM[mr[p]] + tR[rr[p]];
                if (efp > thr || erp > thr) {
                    float zf = (efp > thr) ? fexp_v2(1.15f * (efp - pot)) : 0.f;
                    float zr = (erp > thr) ? fexp_v2(1.15f * (erp - pot)) : 0.f;
                    double tot = 0.5 * (double)(zf + zr) / (1.0 + (double)(zf + zr));
                    double dif = 0.5 * (double)(zf - zr) / (1.0 + (double)(zf + zr));
                    int c1 = p + 5, c2 = p + 6;
                    for (int ch = 0; ch < 12; ++ch) {
                        double wc = (double)pm[ch];
                        Occ[ch][c1] += tot * wc; Occ[ch][c2] += tot * wc;
                        Pol[ch][c1] += dif * wc; Pol[ch][c2] += dif * wc;
                    }
                }
            }
        }

        double GC_bp[256] = {0}, PAT_bp[256] = {0};
        for (int p = 0; p < L; ++p) if (sf[p] == 1 || sf[p] == 2) GC_bp[p] = 1.0;
        for (int p = 0; p <= L - 4; ++p) {
            bool allA = (sf[p]==0 && sf[p+1]==0 && sf[p+2]==0 && sf[p+3]==0);
            bool allT = (sf[p]==3 && sf[p+1]==3 && sf[p+2]==3 && sf[p+3]==3);
            if (allA || allT) for (int d = 0; d < 4; ++d) PAT_bp[p + d] += 0.25;
        }

        float* f256 = out_F256 + (size_t)i * 256;
        memset(f256, 0, sizeof(float) * 256);
        int fi = 0;
        const int ws4[4] = {15, 29, 53, 91};
        for (int ch = 0; ch < 8; ++ch) {
            for (int wi = 0; wi < 4; ++wi) {
                int W = ws4[wi], hw = W / 2, nw = L - W + 1;
                float win[256], mx = -1e9f, mn = 1e9f;
                for (int q = 0; q < nw; ++q) {
                    double sw = Ed[ch][q + hw];
                    for (int k = 0; k < hw; ++k) sw += Ed[ch][q + k] + Ed[ch][q + W - 1 - k];
                    win[q] = (float)sw;
                    if (win[q] > mx) mx = win[q];
                    if (win[q] < mn) mn = win[q];
                }
                int hc = nw / 2;
                double lse_s = (nw & 1) ? exp(std::max(-14.0, std::min(14.0, 3.0 * (double)(win[hc] - mx)))) : 0.0;
                double lse_m = (nw & 1) ? exp(std::max(-14.0, std::min(14.0, 1.2 * (double)(win[hc] - mx)))) : 0.0;
                double tot_s = (nw & 1) ? (double)win[hc] : 0.0;
                for (int q = 0; q < hc; ++q) {
                    float v1 = win[q], v2 = win[nw - 1 - q];
                    tot_s += (double)v1 + (double)v2;
                    lse_s += exp(std::max(-14.0, std::min(14.0, 3.0 * (double)(v1 - mx)))) + exp(std::max(-14.0, std::min(14.0, 3.0 * (double)(v2 - mx))));
                    lse_m += exp(std::max(-14.0, std::min(14.0, 1.2 * (double)(v1 - mx)))) + exp(std::max(-14.0, std::min(14.0, 1.2 * (double)(v2 - mx))));
                }
                float best2 = mx, pref = -1e9f;
                for (int q = 0; q < nw; ++q) {
                    if (q >= W && win[q - W] > pref) pref = win[q - W];
                    if (q >= W && pref + win[q] > best2) best2 = pref + win[q];
                }
                int c_lo = nw / 4, c_hi = nw - c_lo;
                double sc_c = 0.0;
                for (int q = c_lo; q < c_hi; ++q) sc_c += (double)win[q];
                f256[fi++] = mx; f256[fi++] = mn; f256[fi++] = std::max(0.f, best2 - mx);
                f256[fi++] = mx + (float)(log(lse_s + 1e-8) / 3.0);
                f256[fi++] = mx + (float)(log(lse_m + 1e-8) / 1.2);
                f256[fi++] = (float)(tot_s / (double)nw);
                f256[fi++] = (float)(sc_c / (double)std::max(1, c_hi - c_lo) - (tot_s - sc_c) / (double)std::max(1, nw - (c_hi - c_lo)));
                f256[fi++] = mx - (float)(tot_s / (double)nw);
            }
        }

        for (int u = 0; u < 45; ++u) {
            int s0 = 5 * u;
            float* eo = out_E45 + ((size_t)i * 45 + u) * 48;
            float* oo = out_O45 + ((size_t)i * 45 + u) * 32;
            for (int ch = 0; ch < 8; ++ch) {
                double vc = Ed[ch][s0 + 14];
                double stot = vc, spos = (vc > 0.0 ? vc : 0.0), sneg = (vc < 0.0 ? -vc : 0.0), sc11 = vc, dip = 0.0;
                for (int k = 0; k < 14; ++k) {
                    double a = Ed[ch][s0 + k], b = Ed[ch][s0 + 28 - k];
                    stot += a + b;
                    spos += (a > 0.0 ? a : 0.0) + (b > 0.0 ? b : 0.0);
                    sneg += (a < 0.0 ? -a : 0.0) + (b < 0.0 ? -b : 0.0);
                    if (k >= 9) sc11 += a + b;
                    dip += a - b;
                }
                eo[ch] = (float)(stot * (1.0 / 29.0) * 10.0);
                eo[8 + ch] = (float)(spos * (1.0 / 29.0) * 10.0);
                eo[16 + ch] = (float)(sneg * (1.0 / 29.0) * 10.0);
                eo[24 + ch] = (float)(sc11 * (1.0 / 11.0) * 10.0);
                oo[ch] = (float)(dip * (1.0 / 14.0) * 10.0);
            }
            for (int k = 0; k < 12; ++k) {
                double oc = Occ[k][s0 + 14], od_v = 0.0, pl = Pol[k][s0 + 14];
                for (int d = 0; d < 14; ++d) {
                    oc += Occ[k][s0 + d] + Occ[k][s0 + 28 - d];
                    od_v += Occ[k][s0 + d] - Occ[k][s0 + 28 - d];
                    pl += Pol[k][s0 + d] + Pol[k][s0 + 28 - d];
                }
                eo[32 + k] = (float)(oc * (1.0 / 29.0) * 6.0);
                oo[8 + k] = (float)(od_v * (1.0 / 14.0) * 6.0);
                oo[20 + k] = (float)(pl * (1.0 / 29.0) * 6.0);
            }
            double gc_s = GC_bp[s0 + 14], pat_s = PAT_bp[s0 + 14], cpg_s = 0.0, at_s = 0.0;
            for (int d = 0; d < 14; ++d) { gc_s += GC_bp[s0 + d] + GC_bp[s0 + 28 - d]; pat_s += PAT_bp[s0 + d] + PAT_bp[s0 + 28 - d]; }
            for (int d = 0; d < 28; ++d) {
                uint8_t b0 = sf[s0 + d], b1 = sf[s0 + d + 1];
                if (b0 == 1 && b1 == 2) cpg_s += 1.0;
                if ((b0 == 0 && b1 == 3) || (b0 == 3 && b1 == 0)) at_s += 1.0;
            }
            eo[44] = (float)(gc_s / 29.0); eo[45] = (float)(pat_s / 29.0); eo[46] = (float)(cpg_s / 28.0); eo[47] = (float)(at_s / 28.0);
        }

        for (int v = 0; v < 19; ++v) {
            int s0 = 10 * v;
            float* eo = out_E19 + ((size_t)i * 19 + v) * 64;
            float* oo = out_O19 + ((size_t)i * 19 + v) * 40;
            for (int ch = 0; ch < 8; ++ch) {
                double vc = Ed[ch][s0 + 34];
                double stot = vc, spos = (vc > 0.0 ? vc : 0.0), sneg = (vc < 0.0 ? -vc : 0.0), sc25 = vc;
                double d_out = 0.0, d_in = 0.0;
                for (int k = 0; k < 34; ++k) {
                    double a = Ed[ch][s0 + k], b = Ed[ch][s0 + 68 - k];
                    stot += a + b;
                    spos += (a > 0.0 ? a : 0.0) + (b > 0.0 ? b : 0.0);
                    sneg += (a < 0.0 ? -a : 0.0) + (b < 0.0 ? -b : 0.0);
                    if (k >= 22) sc25 += a + b;
                    if (k < 22)  d_out += a - b;
                    else         d_in  += a - b;
                }
                double s109 = vc; int n109 = 1;
                for (int d = 1; d <= 54; ++d) {
                    int pL = s0 + 34 - d, pR = s0 + 34 + d;
                    bool okL = (pL >= 0 && pL < L), okR = (pR >= 0 && pR < L);
                    if (okL && okR) { s109 += Ed[ch][pL] + Ed[ch][pR]; n109 += 2; }
                    else if (okL)   { s109 += Ed[ch][pL]; n109 += 1; }
                    else if (okR)   { s109 += Ed[ch][pR]; n109 += 1; }
                }
                eo[ch] = (float)(stot * (1.0 / 69.0) * 10.0);
                eo[8 + ch] = (float)(spos * (1.0 / 69.0) * 10.0);
                eo[16 + ch] = (float)(sneg * (1.0 / 69.0) * 10.0);
                eo[24 + ch] = (float)(sc25 * (1.0 / 25.0) * 10.0);
                eo[32 + ch] = (float)(s109 / (double)n109 * 10.0);
                oo[ch] = (float)(d_out * (1.0 / 22.0) * 10.0);
                oo[8 + ch] = (float)(d_in * (1.0 / 12.0) * 10.0);
            }
            for (int ch = 0; ch < 4; ++ch) {
                double pL = 0.0, pR = 0.0, nL = 0.0, nR = 0.0;
                for (int k = 0; k < 34; ++k) {
                    double a = Ed[ch][s0 + k], b = Ed[ch][s0 + 68 - k];
                    if (a > 0.0) pL += a; else nL += -a;
                    if (b > 0.0) pR += b; else nR += -b;
                }
                eo[40 + 2 * ch] = (float)log1p(pL * pR);
                eo[40 + 2 * ch + 1] = (float)log1p((pL + pR) * (nL + nR));
            }
            for (int k = 0; k < 12; ++k) {
                double oc = Occ[k][s0 + 34], od_v = 0.0, pl = Pol[k][s0 + 34];
                for (int d = 0; d < 34; ++d) {
                    oc += Occ[k][s0 + d] + Occ[k][s0 + 68 - d];
                    od_v += Occ[k][s0 + d] - Occ[k][s0 + 68 - d];
                    pl += Pol[k][s0 + d] + Pol[k][s0 + 68 - d];
                }
                eo[48 + k] = (float)(oc * (1.0 / 69.0) * 6.0);
                oo[16 + k] = (float)(od_v * (1.0 / 34.0) * 6.0);
                oo[28 + k] = (float)(pl * (1.0 / 69.0) * 6.0);
            }
            double gc_s = GC_bp[s0 + 34], pat_s = PAT_bp[s0 + 34], cpg_s = 0.0, at_s = 0.0;
            for (int d = 0; d < 34; ++d) { gc_s += GC_bp[s0 + d] + GC_bp[s0 + 68 - d]; pat_s += PAT_bp[s0 + d] + PAT_bp[s0 + 68 - d]; }
            for (int d = 0; d < 68; ++d) {
                uint8_t b0 = sf[s0 + d], b1 = sf[s0 + d + 1];
                if (b0 == 1 && b1 == 2) cpg_s += 1.0;
                if ((b0 == 0 && b1 == 3) || (b0 == 3 && b1 == 0)) at_s += 1.0;
            }
            eo[60] = (float)(gc_s / 69.0); eo[61] = (float)(pat_s / 69.0); eo[62] = (float)(cpg_s / 68.0); eo[63] = (float)(at_s / 68.0);
        }
    }
}

extern "C" void pool_oddwin_summit_cpp(
    const float* dot_E, const float* dot_O, const float* w_n2, const float* c_n2,
    int B, int W_cnt, int K, float g_r1, float g_r2, int mode_2way, float* out_feat
) {
    const int k_ac2 = (K * 7) / 12, k_rb1 = (K * 19) / 24;
    const float b1 = (mode_2way ? 10.0f : 9.0f), ib1 = 1.0f / b1;
    const float b2 = 2.6f, ib2 = 1.0f / 2.6f;
    const double lw = log((double)W_cnt);
    const int hc = W_cnt / 2, c_lo = W_cnt / 3;
    const int n_core = W_cnt - 2 * c_lo, n_flnk = 2 * c_lo;
    const int stride_out = (mode_2way ? 2 : 4) * K;

    #pragma omp parallel
    {
        std::vector<float> act((size_t)W_cnt * K);
        #pragma omp for schedule(static)
        for (int b = 0; b < B; ++b) {
            for (int w = 0; w < W_cnt; ++w) {
                int idx = b * W_cnt + w;
                float x2 = w_n2[idx], xn = sqrtf(x2 + 1e-8f);
                const float* de = dot_E + (size_t)idx * K;
                const float* d_o = dot_O + (size_t)idx * K;
                float* aw = act.data() + w * K;
                for (int k = 0; k < k_ac2; ++k) {
                    float cn = sqrtf(c_n2[k] + 1e-8f), inv = 1.f / (xn * cn + 1e-6f);
                    aw[k] = 0.5f * xn * cn * (arccos2_lut_fast((de[k] + d_o[k]) * inv) + arccos2_lut_fast((de[k] - d_o[k]) * inv));
                }
                for (int k = k_ac2; k < K; ++k) {
                    float g = (k < k_rb1) ? g_r1 : g_r2;
                    float df2 = std::max(0.f, x2 + c_n2[k] - 2.f * (de[k] + d_o[k]));
                    float dr2 = std::max(0.f, x2 + c_n2[k] - 2.f * (de[k] - d_o[k]));
                    aw[k] = 0.5f * (fexp_v2(-g * df2) + fexp_v2(-g * dr2));
                }
            }
            float* o1 = out_feat + (size_t)b * stride_out;
            float* o2 = o1 + K; float* o3 = o1 + 2 * K; float* o4 = o1 + 3 * K;
            for (int k = 0; k < K; ++k) {
                float mx = -1e30f;
                for (int w = 0; w < W_cnt; ++w) if (act[w * K + k] > mx) mx = act[w * K + k];
                float vc = act[hc * K + k];
                double e1 = (double)fexp_v2(b1 * (vc - mx));
                double e2s = mode_2way ? 0.0 : (double)fexp_v2(b2 * (vc - mx));
                double s_core = (double)vc, s_flnk = 0.0;
                for (int w = 0; w < hc; ++w) {
                    float vL = act[w * K + k], vR = act[(W_cnt - 1 - w) * K + k];
                    double pr_s = (double)vL + (double)vR;
                    e1 += ((double)fexp_v2(b1 * (vL - mx)) + (double)fexp_v2(b1 * (vR - mx)));
                    if (!mode_2way) e2s += ((double)fexp_v2(b2 * (vL - mx)) + (double)fexp_v2(b2 * (vR - mx)));
                    if (w >= c_lo) s_core += pr_s; else s_flnk += pr_s;
                }
                o1[k] = mx + ib1 * (float)(log(e1) - lw);
                if (mode_2way) {
                    o2[k] = (float)((s_core + s_flnk) / (double)W_cnt);
                } else {
                    o2[k] = mx + ib2 * (float)(log(e2s) - lw);
                    o3[k] = (float)((s_core + s_flnk) / (double)W_cnt);
                    o4[k] = (float)(s_core / (double)n_core - s_flnk / (double)n_flnk);
                }
            }
        }
    }
}

// ============================================================================
// D. ENGINE J: Helical32-SummitMaxPool-v2
// ============================================================================
struct LocalHash64K {
    uint32_t keys[65536];
    int32_t  vals[65536];
    int      used[65536];
    int      n_used;
    void init() { memset(keys, 0xFF, sizeof(keys)); n_used = 0; }
    inline void add(uint32_t fid, int32_t w_fp) {
        if (w_fp <= 0) return;
        uint32_t h = (fid * 2654435761u) & 65535u;
        while (true) {
            uint32_t k = keys[h];
            if (k == fid) { vals[h] += w_fp; return; }
            if (k == 0xFFFFFFFFu) { keys[h] = fid; vals[h] = w_fp; used[n_used++] = (int)h; return; }
            h = (h + 1u) & 65535u;
        }
    }
    void clear_fast() { for (int i = 0; i < n_used; ++i) keys[used[i]] = 0xFFFFFFFFu; n_used = 0; }
};

struct HJTables {
    const int32_t *c4, *c5, *c6, *c7, *c8, *c9, *c10;
    const uint64_t *m6s, *m6a, *m7s, *m7a, *m8s, *m8a;
    const int32_t  *s6s, *s6a, *s7s, *s7a, *s8s, *s8a;
};

static inline void scan_seq_hj(const uint8_t* sf, const uint8_t* sr, int L, const HJTables& tb, LocalHash64K& ht) {
    const uint32_t O_4 = 0u, O_5 = 136u, O_6 = 648u, O_7 = 2728u, O_8 = 10920u, O_9 = 43816u, O_10 = 174888u;
    const uint32_t O_G6S = 699688u, O_G6A = 708008u, O_G7S = 724392u, O_G7A = 740776u, O_G8S = 839080u, O_G8A = 1168040u;
    for (int st = 0; st < 2; ++st) {
        const uint8_t* s = st ? sr : sf;
        uint64_t c = 0ULL; int vr = 0;
        for (int p = 0; p < L; ++p) {
            uint8_t b = s[p];
            if (b > 3) { vr = 0; c = 0ULL; continue; }
            c = (c << 2) | (uint64_t)b; vr++;
            if (vr >= 4)  ht.add(O_4 + (uint32_t)tb.c4[c & 0xFFULL], 16384);
            if (vr >= 5)  ht.add(O_5 + (uint32_t)tb.c5[c & 0x3FFULL], 16384);
            if (vr >= 6)  ht.add(O_6 + (uint32_t)tb.c6[c & 0xFFFULL], 16384);
            if (vr >= 7)  ht.add(O_7 + (uint32_t)tb.c7[c & 0x3FFFULL], 16384);
            if (vr >= 8)  ht.add(O_8 + (uint32_t)tb.c8[c & 0xFFFFULL], 16384);
            if (vr >= 9)  ht.add(O_9 + (uint32_t)tb.c9[c & 0x3FFFFULL], 16384);
            if (vr >= 10) { int id10 = tb.c10[c & 0xFFFFFULL]; if (id10 >= 0) ht.add(O_10 + (uint32_t)id10, 16384); }
            for (int m = 0; m < 4; ++m)  if (vr >= tb.s6s[m]) ht.add(O_G6S + (uint32_t)m * 2080u + (uint32_t)tb.c6[_pext_u64(c, tb.m6s[m])], 16384);
            for (int m = 0; m < 4; ++m)  if (vr >= tb.s6a[m]) ht.add(O_G6A + (uint32_t)m * 4096u + (uint32_t)_pext_u64(c, tb.m6a[m]), 16384);
            for (int m = 0; m < 2; ++m)  if (vr >= tb.s7s[m]) ht.add(O_G7S + (uint32_t)m * 8192u + (uint32_t)tb.c7[_pext_u64(c, tb.m7s[m])], 16384);
            for (int m = 0; m < 6; ++m)  if (vr >= tb.s7a[m]) ht.add(O_G7A + (uint32_t)m * 16384u + (uint32_t)_pext_u64(c, tb.m7a[m]), 16384);
            for (int m = 0; m < 10; ++m) if (vr >= tb.s8s[m]) { int id8 = tb.c8[_pext_u64(c, tb.m8s[m])]; if (id8 >= 0) ht.add(O_G8S + (uint32_t)m * 32896u + (uint32_t)id8, 16384); }
            for (int m = 0; m < 6; ++m)  if (vr >= tb.s8a[m]) ht.add(O_G8A + (uint32_t)m * 65536u + (uint32_t)_pext_u64(c, tb.m8a[m]), 16384);
        }
    }
}

extern "C" void hj_eval_lin16_cpp(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const int32_t* c4, const int32_t* c5, const int32_t* c6, const int32_t* c7,
    const int32_t* c8, const int32_t* c9, const int32_t* c10,
    const uint64_t* m6s, const int32_t* s6s, const uint64_t* m6a, const int32_t* s6a,
    const uint64_t* m7s, const int32_t* s7s, const uint64_t* m7a, const int32_t* s7a,
    const uint64_t* m8s, const int32_t* s8s, const uint64_t* m8a, const int32_t* s8a,
    const int32_t* remap, const float* feat_scale, const float* W16, const float* b16, float* out_H16
) {
    HJTables tb = {c4, c5, c6, c7, c8, c9, c10, m6s, m6a, m7s, m7a, m8s, m8a, s6s, s6a, s7s, s7a, s8s, s8a};
    const float inv16k = 1.f / 16384.f;
    #pragma omp parallel
    {
        LocalHash64K* ht = new LocalHash64K();
        ht->init();
        std::vector<HashEntryColVal> row_e;
        row_e.reserve(10000);
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            ht->clear_fast();
            row_e.clear();
            scan_seq_hj(seq + (size_t)i * L, rc + (size_t)i * L, L, tb, *ht);
            for (int u = 0; u < ht->n_used; ++u) {
                int sl = ht->used[u];
                int32_t col = remap[ht->keys[sl]];
                if (col >= 0) row_e.push_back({col, log1pf((float)ht->vals[sl] * inv16k) * feat_scale[col]});
            }
            dot_quant16_sorted(row_e, 16.0, W16, b16, out_H16 + (size_t)i * 16);
        }
        delete ht;
    }
}

extern "C" void hj_build_csr_cpp(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const int32_t* c4, const int32_t* c5, const int32_t* c6, const int32_t* c7,
    const int32_t* c8, const int32_t* c9, const int32_t* c10,
    const uint64_t* m6s, const int32_t* s6s, const uint64_t* m6a, const int32_t* s6a,
    const uint64_t* m7s, const int32_t* s7s, const uint64_t* m7a, const int32_t* s7a,
    const uint64_t* m8s, const int32_t* s8s, const uint64_t* m8a, const int32_t* s8a,
    int mode, int32_t* out_arr, const int32_t* remap, const float* feat_scale,
    const int64_t* indptr, int32_t* indices, uint16_t* data_u16, int V_raw
) {
    HJTables tb = {c4, c5, c6, c7, c8, c9, c10, m6s, m6a, m7s, m7a, m8s, m8a, s6s, s6a, s7s, s7a, s8s, s8a};
    const float inv16k = 1.f / 16384.f;
    #pragma omp parallel
    {
        LocalHash64K* ht = new LocalHash64K();
        ht->init();
        std::vector<int32_t> l_df;
        if (mode == 0) l_df.assign(V_raw, 0);
        std::vector<HashEntryColVal> row_e;
        if (mode == 2) row_e.reserve(10000);
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            ht->clear_fast();
            scan_seq_hj(seq + (size_t)i * L, rc + (size_t)i * L, L, tb, *ht);
            if (mode == 0) {
                for (int u = 0; u < ht->n_used; ++u) l_df[ht->keys[ht->used[u]]] += 1;
            } else if (mode == 1) {
                int cnt = 0;
                for (int u = 0; u < ht->n_used; ++u) if (remap[ht->keys[ht->used[u]]] >= 0) cnt++;
                out_arr[i] = cnt;
            } else {
                row_e.clear();
                double nm2 = 16.0;
                for (int u = 0; u < ht->n_used; ++u) {
                    int sl = ht->used[u];
                    int32_t col = remap[ht->keys[sl]];
                    if (col >= 0) {
                        float v = log1pf((float)ht->vals[sl] * inv16k) * feat_scale[col];
                        row_e.push_back({col, v});
                        nm2 += (double)v * (double)v;
                    }
                }
                std::sort(row_e.begin(), row_e.end(), [](const HashEntryColVal& a, const HashEntryColVal& b) { return a.col < b.col; });
                float inv_n = (float)(1.0 / sqrt(nm2));
                int64_t off = indptr[i];
                for (size_t k = 0; k < row_e.size(); ++k) {
                    indices[off + k] = row_e[k].col;
                    int q = (int)lrintf(row_e[k].val * inv_n * 65535.f);
                    data_u16[off + k] = (uint16_t)std::max(0, std::min(65535, q));
                }
            }
        }
        if (mode == 0) {
            #pragma omp critical
            { for (int c = 0; c < V_raw; ++c) out_arr[c] += l_df[c]; }
        }
        delete ht;
    }
}

extern "C" void extract_26x49_helical_cpp(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const int32_t* c4, const int32_t* c5, const int32_t* c6, const int32_t* c7,
    const int32_t* c8, const int32_t* c9, const int32_t* c10,
    const uint64_t* m6s, const int32_t* s6s, const uint64_t* m6a, const int32_t* s6a,
    const uint64_t* m7s, const int32_t* s7s, const uint64_t* m7a, const int32_t* s7a,
    const uint64_t* m8s, const int32_t* s8s, const uint64_t* m8a, const int32_t* s8a,
    const int32_t* remap, const float* feat_scale, const float* W8,
    const float* lL, const float* lM256, const float* lR, const float* mu_pot, int M_pwm,
    const float* P_pwm12, float* out_F256, float* out_E26, float* out_O26
) {
    const uint32_t O_4 = 0u, O_5 = 136u, O_6 = 648u, O_7 = 2728u, O_8 = 10920u, O_9 = 43816u, O_10 = 174888u;
    const uint32_t O_G6S = 699688u, O_G6A = 708008u, O_G7S = 724392u, O_G7A = 740776u, O_G8S = 839080u, O_G8A = 1168040u;
    const int Wp = L - 11;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        const uint8_t* sf = seq + (size_t)i * L;
        const uint8_t* sr = rc  + (size_t)i * L;
        double Ed[8][256];
        memset(Ed, 0, sizeof(Ed));
        for (int st = 0; st < 2; ++st) {
            const uint8_t* s = st ? sr : sf;
            uint64_t c = 0ULL; int vr = 0;
            for (int p = 0; p < L; ++p) {
                uint8_t b = s[p];
                if (b > 3) { vr = 0; c = 0ULL; continue; }
                c = (c << 2) | (uint64_t)b; vr++;
                auto add_bp = [&](uint32_t raw_id, int spn) {
                    int32_t col = remap[raw_id];
                    if (col < 0) return;
                    const float* wv = W8 + (size_t)col * 8;
                    int p2 = 2 * p - (spn - 1);
                    int c1 = p2 >> 1, c2 = (p2 + 1) >> 1;
                    int q1 = st ? (L - 1 - c1) : c1, q2 = st ? (L - 1 - c2) : c2;
                    if (spn >= 11) {
                        double sc = 0.25 * (double)feat_scale[col] * 22.0;
                        int aL = p - spn + 2, aR = p - 1;
                        int qL = st ? (L - 1 - aL) : aL, qR = st ? (L - 1 - aR) : aR;
                        for (int ch = 0; ch < 8; ++ch) {
                            double v = sc * (double)wv[ch];
                            Ed[ch][qL] += v; Ed[ch][q1] += v; Ed[ch][q2] += v; Ed[ch][qR] += v;
                        }
                    } else {
                        double sc = 0.5 * (double)feat_scale[col] * 22.0;
                        for (int ch = 0; ch < 8; ++ch) {
                            double v = sc * (double)wv[ch];
                            Ed[ch][q1] += v; Ed[ch][q2] += v;
                        }
                    }
                };
                if (vr >= 4)  add_bp(O_4 + (uint32_t)c4[c & 0xFFULL], 4);
                if (vr >= 5)  add_bp(O_5 + (uint32_t)c5[c & 0x3FFULL], 5);
                if (vr >= 6)  add_bp(O_6 + (uint32_t)c6[c & 0xFFFULL], 6);
                if (vr >= 7)  add_bp(O_7 + (uint32_t)c7[c & 0x3FFFULL], 7);
                if (vr >= 8)  add_bp(O_8 + (uint32_t)c8[c & 0xFFFFULL], 8);
                if (vr >= 9)  add_bp(O_9 + (uint32_t)c9[c & 0x3FFFFULL], 9);
                if (vr >= 10) { int id10 = c10[c & 0xFFFFFULL]; if (id10 >= 0) add_bp(O_10 + (uint32_t)id10, 10); }
                for (int m = 0; m < 4; ++m)  if (vr >= s6s[m]) add_bp(O_G6S + (uint32_t)m * 2080u + (uint32_t)c6[_pext_u64(c, m6s[m])], s6s[m]);
                for (int m = 0; m < 4; ++m)  if (vr >= s6a[m]) add_bp(O_G6A + (uint32_t)m * 4096u + (uint32_t)_pext_u64(c, m6a[m]), s6a[m]);
                for (int m = 0; m < 2; ++m)  if (vr >= s7s[m]) add_bp(O_G7S + (uint32_t)m * 8192u + (uint32_t)c7[_pext_u64(c, m7s[m])], s7s[m]);
                for (int m = 0; m < 6; ++m)  if (vr >= s7a[m]) add_bp(O_G7A + (uint32_t)m * 16384u + (uint32_t)_pext_u64(c, m7a[m]), s7a[m]);
                for (int m = 0; m < 10; ++m) if (vr >= s8s[m]) { int id8 = c8[_pext_u64(c, m8s[m])]; if (id8 >= 0) add_bp(O_G8S + (uint32_t)m * 32896u + (uint32_t)id8, s8s[m]); }
                for (int m = 0; m < 6; ++m)  if (vr >= s8a[m]) add_bp(O_G8A + (uint32_t)m * 65536u + (uint32_t)_pext_u64(c, m8a[m]), s8a[m]);
            }
        }

        uint16_t lf[240], mf[240], rf[240], lr[240], mr[240], rr[240];
        int16_t c6_s[2][250];
        for (int st = 0; st < 2; ++st) {
            for (int p = 0; p <= L - 6; ++p) c6_s[st][p] = -1;
            const uint8_t* s = st ? sr : sf;
            int cc = 0, vv = 0;
            for (int p = 0; p < L; ++p) {
                if (s[p] > 3) { vv = 0; cc = 0; }
                else { cc = ((cc << 2) | s[p]) & 0xFFF; if (++vv >= 6) c6_s[st][p - 5] = (int16_t)cc; }
            }
        }
        for (int p = 0; p < Wp; ++p) {
            int q = Wp - 1 - p;
            int a = c6_s[0][p], b = c6_s[0][p+6], c_v = c6_s[1][q], d_v = c6_s[1][q+6];
            if (a >= 0 && b >= 0 && c_v >= 0 && d_v >= 0) {
                lf[p] = (uint16_t)a; rf[p] = (uint16_t)b; mf[p] = (uint16_t)(((a & 15) << 4) | (b >> 8));
                lr[p] = (uint16_t)c_v; rr[p] = (uint16_t)d_v; mr[p] = (uint16_t)(((c_v & 15) << 4) | (d_v >> 8));
            } else {
                lf[p] = rf[p] = lr[p] = rr[p] = 4096; mf[p] = mr[p] = 256;
            }
        }

        double Occ[12][256], Pol[12][256];
        memset(Occ, 0, sizeof(Occ)); memset(Pol, 0, sizeof(Pol));
        for (int m = 0; m < M_pwm; ++m) {
            const float* tL = lL + (size_t)m * 4097;
            const float* tM = lM256 + (size_t)m * 257;
            const float* tR = lR + (size_t)m * 4097;
            const float* pm = P_pwm12 + (size_t)m * 12;
            const float pot = mu_pot[m], thr = pot - 1.75f;
            for (int p = 0; p < Wp; ++p) {
                float efp = tL[lf[p]] + tM[mf[p]] + tR[rf[p]];
                float erp = tL[lr[p]] + tM[mr[p]] + tR[rr[p]];
                if (efp > thr || erp > thr) {
                    float zf = (efp > thr) ? fexp_v2(1.15f * (efp - pot)) : 0.f;
                    float zr = (erp > thr) ? fexp_v2(1.15f * (erp - pot)) : 0.f;
                    double tot = 0.5 * (double)(zf + zr) / (1.0 + (double)(zf + zr));
                    double dif = 0.5 * (double)(zf - zr) / (1.0 + (double)(zf + zr));
                    int c1 = p + 5, c2 = p + 6;
                    for (int ch = 0; ch < 12; ++ch) {
                        double wc = (double)pm[ch];
                        Occ[ch][c1] += tot * wc; Occ[ch][c2] += tot * wc;
                        Pol[ch][c1] += dif * wc; Pol[ch][c2] += dif * wc;
                    }
                }
            }
        }

        double GC_bp[256] = {0}, PAT_bp[256] = {0};
        for (int p = 0; p < L; ++p) if (sf[p] == 1 || sf[p] == 2) GC_bp[p] = 1.0;
        for (int p = 0; p <= L - 4; ++p) {
            bool allA = (sf[p]==0 && sf[p+1]==0 && sf[p+2]==0 && sf[p+3]==0);
            bool allT = (sf[p]==3 && sf[p+1]==3 && sf[p+2]==3 && sf[p+3]==3);
            if (allA || allT) for (int d = 0; d < 4; ++d) PAT_bp[p + d] += 0.25;
        }

        float* f256 = out_F256 + (size_t)i * 256;
        memset(f256, 0, sizeof(float) * 256);
        int fi = 0;
        const int ws4[4] = {17, 33, 57, 97};
        for (int ch = 0; ch < 8; ++ch) {
            for (int wi = 0; wi < 4; ++wi) {
                int W = ws4[wi], hw = W / 2, nw = L - W + 1;
                float win[256], mx = -1e9f, mn = 1e9f;
                for (int q = 0; q < nw; ++q) {
                    double sw = Ed[ch][q + hw];
                    for (int k = 0; k < hw; ++k) sw += Ed[ch][q + k] + Ed[ch][q + W - 1 - k];
                    win[q] = (float)sw;
                    if (win[q] > mx) mx = win[q];
                    if (win[q] < mn) mn = win[q];
                }
                int hc = nw / 2;
                double lse_s = (nw & 1) ? exp(std::max(-14.0, std::min(14.0, 2.8 * (double)(win[hc] - mx)))) : 0.0;
                double lse_m = (nw & 1) ? exp(std::max(-14.0, std::min(14.0, 1.1 * (double)(win[hc] - mx)))) : 0.0;
                double tot_s = (nw & 1) ? (double)win[hc] : 0.0;
                for (int q = 0; q < hc; ++q) {
                    float v1 = win[q], v2 = win[nw - 1 - q];
                    tot_s += (double)v1 + (double)v2;
                    lse_s += exp(std::max(-14.0, std::min(14.0, 2.8 * (double)(v1 - mx)))) + exp(std::max(-14.0, std::min(14.0, 2.8 * (double)(v2 - mx))));
                    lse_m += exp(std::max(-14.0, std::min(14.0, 1.1 * (double)(v1 - mx)))) + exp(std::max(-14.0, std::min(14.0, 1.1 * (double)(v2 - mx))));
                }
                float best2 = mx, pref = -1e9f;
                for (int q = 0; q < nw; ++q) {
                    if (q >= W && win[q - W] > pref) pref = win[q - W];
                    if (q >= W && pref + win[q] > best2) best2 = pref + win[q];
                }
                int c_lo = nw / 4, c_hi = nw - c_lo;
                double sc_c = 0.0;
                for (int q = c_lo; q < c_hi; ++q) sc_c += (double)win[q];
                f256[fi++] = mx; f256[fi++] = mn; f256[fi++] = std::max(0.f, best2 - mx);
                f256[fi++] = mx + (float)(log(lse_s + 1e-8) / 2.8);
                f256[fi++] = mx + (float)(log(lse_m + 1e-8) / 1.1);
                f256[fi++] = (float)(tot_s / (double)nw);
                f256[fi++] = (float)(sc_c / (double)std::max(1, c_hi - c_lo) - (tot_s - sc_c) / (double)std::max(1, nw - (c_hi - c_lo)));
                f256[fi++] = mx - (float)(tot_s / (double)nw);
            }
        }

        for (int w = 0; w < 26; ++w) {
            int s0 = 8 * w;
            float* eo = out_E26 + ((size_t)i * 26 + w) * 64;
            float* oo = out_O26 + ((size_t)i * 26 + w) * 40;
            for (int ch = 0; ch < 8; ++ch) {
                double vc = Ed[ch][s0 + 24];
                double stot = vc, spos = (vc > 0.0 ? vc : 0.0), sneg = (vc < 0.0 ? -vc : 0.0), score17 = vc;
                for (int k = 0; k < 24; ++k) {
                    double a = Ed[ch][s0 + k], b = Ed[ch][s0 + 48 - k];
                    stot += a + b;
                    spos += (a > 0.0 ? a : 0.0) + (b > 0.0 ? b : 0.0);
                    sneg += (a < 0.0 ? -a : 0.0) + (b < 0.0 ? -b : 0.0);
                    if (k >= 16) score17 += a + b;
                }
                double s81 = vc; int n81 = 1;
                for (int d = 1; d <= 40; ++d) {
                    int pL = s0 + 24 - d, pR = s0 + 24 + d;
                    bool okL = (pL >= 0 && pL < L), okR = (pR >= 0 && pR < L);
                    if (okL && okR) { s81 += Ed[ch][pL] + Ed[ch][pR]; n81 += 2; }
                    else if (okL)   { s81 += Ed[ch][pL]; n81 += 1; }
                    else if (okR)   { s81 += Ed[ch][pR]; n81 += 1; }
                }
                double d_out = 0.0, d_in = 0.0;
                for (int k = 0; k < 16; ++k) d_out += Ed[ch][s0 + k] - Ed[ch][s0 + 48 - k];
                for (int k = 12; k < 24; ++k) d_in += Ed[ch][s0 + k] - Ed[ch][s0 + 48 - k];
                eo[ch] = (float)(stot * (1.0 / 49.0) * 10.0);
                eo[8 + ch] = (float)(spos * (1.0 / 49.0) * 10.0);
                eo[16 + ch] = (float)(sneg * (1.0 / 49.0) * 10.0);
                eo[24 + ch] = (float)(score17 * (1.0 / 17.0) * 10.0);
                eo[32 + ch] = (float)(s81 / (double)n81 * 10.0);
                oo[ch] = (float)(d_out * (1.0 / 16.0) * 10.0);
                oo[8 + ch] = (float)(d_in * (1.0 / 12.0) * 10.0);
            }
            for (int ch = 0; ch < 4; ++ch) {
                double pL = 0.0, pR = 0.0, nL = 0.0, nR = 0.0;
                for (int k = 0; k < 24; ++k) {
                    double a = Ed[ch][s0 + k], b = Ed[ch][s0 + 48 - k];
                    if (a > 0.0) pL += a; else nL += -a;
                    if (b > 0.0) pR += b; else nR += -b;
                }
                eo[40 + 2 * ch] = (float)log1p(pL * pR);
                eo[40 + 2 * ch + 1] = (float)log1p((pL + pR) * (nL + nR));
            }
            for (int k = 0; k < 12; ++k) {
                double oc_tot = Occ[k][s0 + 24], oc_dip = 0.0, pl_tot = Pol[k][s0 + 24];
                for (int d = 0; d < 24; ++d) {
                    oc_tot += Occ[k][s0 + d] + Occ[k][s0 + 48 - d];
                    oc_dip += Occ[k][s0 + d] - Occ[k][s0 + 48 - d];
                    pl_tot += Pol[k][s0 + d] + Pol[k][s0 + 48 - d];
                }
                eo[48 + k] = (float)(oc_tot * (1.0 / 49.0) * 6.0);
                oo[16 + k] = (float)(oc_dip * (1.0 / 24.0) * 6.0);
                oo[28 + k] = (float)(pl_tot * (1.0 / 49.0) * 6.0);
            }
            double gc_s = GC_bp[s0 + 24], pat_s = PAT_bp[s0 + 24], cpg_s = 0.0, at_s = 0.0;
            for (int d = 0; d < 24; ++d) { gc_s += GC_bp[s0 + d] + GC_bp[s0 + 48 - d]; pat_s += PAT_bp[s0 + d] + PAT_bp[s0 + 48 - d]; }
            for (int d = 0; d < 48; ++d) {
                uint8_t b0 = sf[s0 + d], b1 = sf[s0 + d + 1];
                if (b0 == 1 && b1 == 2) cpg_s += 1.0;
                if ((b0 == 0 && b1 == 3) || (b0 == 3 && b1 == 0)) at_s += 1.0;
            }
            eo[60] = (float)(gc_s * (1.0 / 49.0)); eo[61] = (float)(pat_s * (1.0 / 49.0));
            eo[62] = (float)(cpg_s * (1.0 / 48.0)); eo[63] = (float)(at_s * (1.0 / 48.0));
        }
    }
}

extern "C" void pool_26x49_summit_cpp(
    const float* Ew, const float* win_energy, const float* dot_E, const float* dot_O,
    const float* w_n2, const float* c_n2, int B, int DE, int K2, float g_r1, float g_r2,
    float* out_feat, float* out_zpeak
) {
    const int k_ac2 = (K2 * 7) / 12, k_rb1 = (K2 * 19) / 24;
    const float b1 = 9.0f, ib1 = 1.0f / 9.0f, b2 = 2.8f, ib2 = 1.0f / 2.8f;
    const double l26 = log(26.0);
    #pragma omp parallel
    {
        std::vector<float> act(26 * K2);
        #pragma omp for schedule(static)
        for (int b = 0; b < B; ++b) {
            for (int w = 0; w < 26; ++w) {
                int idx = b * 26 + w;
                float x2 = w_n2[idx], xn = sqrtf(x2 + 1e-8f);
                const float* de = dot_E + (size_t)idx * K2;
                const float* d_o = dot_O + (size_t)idx * K2;
                float* aw = act.data() + w * K2;
                for (int k = 0; k < k_ac2; ++k) {
                    float cn = sqrtf(c_n2[k] + 1e-8f), inv = 1.f / (xn * cn + 1e-6f);
                    aw[k] = 0.5f * xn * cn * (arccos2_lut_fast((de[k] + d_o[k]) * inv) + arccos2_lut_fast((de[k] - d_o[k]) * inv));
                }
                for (int k = k_ac2; k < K2; ++k) {
                    float g = (k < k_rb1) ? g_r1 : g_r2;
                    float df2 = std::max(0.f, x2 + c_n2[k] - 2.f * (de[k] + d_o[k]));
                    float dr2 = std::max(0.f, x2 + c_n2[k] - 2.f * (de[k] - d_o[k]));
                    aw[k] = 0.5f * (fexp_v2(-g * df2) + fexp_v2(-g * dr2));
                }
            }
            float* o1 = out_feat + (size_t)b * (4 * K2);
            float* o2 = o1 + K2; float* o3 = o1 + 2 * K2; float* o4 = o1 + 3 * K2;
            for (int k = 0; k < K2; ++k) {
                float mx = -1e30f;
                for (int w = 0; w < 26; ++w) if (act[w * K2 + k] > mx) mx = act[w * K2 + k];
                double e1 = 0.0, e2s = 0.0, s_core = 0.0, s_flnk = 0.0;
                for (int w = 0; w < 13; ++w) {
                    float vL = act[w * K2 + k], vR = act[(25 - w) * K2 + k];
                    double pr_sum = (double)vL + (double)vR;
                    e1 += ((double)fexp_v2(b1 * (vL - mx)) + (double)fexp_v2(b1 * (vR - mx)));
                    e2s += ((double)fexp_v2(b2 * (vL - mx)) + (double)fexp_v2(b2 * (vR - mx)));
                    if (w >= 8) s_core += pr_sum; else s_flnk += pr_sum;
                }
                o1[k] = mx + ib1 * (float)(log(e1) - l26);
                o2[k] = mx + ib2 * (float)(log(e2s) - l26);
                o3[k] = (float)((s_core + s_flnk) * (1.0 / 26.0));
                o4[k] = (float)(s_core * (1.0 / 10.0) - s_flnk * (1.0 / 16.0));
            }
            const float* we = win_energy + (size_t)b * 26;
            float emx = -1e30f;
            for (int w = 0; w < 26; ++w) if (we[w] > emx) emx = we[w];
            double wt[26], wsum = 0.0;
            for (int w = 0; w < 13; ++w) {
                wt[w] = (double)fexp_v2(6.0f * (we[w] - emx));
                wt[25 - w] = (double)fexp_v2(6.0f * (we[25 - w] - emx));
                wsum += (wt[w] + wt[25 - w]);
            }
            double inv_ws = 1.0 / std::max(wsum, 1e-12);
            float* zp = out_zpeak + (size_t)b * DE;
            for (int d = 0; d < DE; ++d) {
                double acc = 0.0;
                for (int w = 0; w < 13; ++w) {
                    const float* eL = Ew + (size_t)(b * 26 + w) * DE;
                    const float* eR = Ew + (size_t)(b * 26 + (25 - w)) * DE;
                    acc += (wt[w] * (double)eL[d] + wt[25 - w] * (double)eR[d]);
                }
                zp[d] = (float)(acc * inv_ws);
            }
        }
    }
}

// ============================================================================
// E. ENGINE F: MegaGKM-DeconvField-v2
// ============================================================================
static inline void rzones4_m_v2(float r, int& z0, int32_t& w0_fp, int& z1, int32_t& w1_fp) {
    const float kn[4] = {12.f, 44.f, 80.f, 114.f};
    if (r <= kn[0]) { z0 = 0; w0_fp = 16384; z1 = 0; w1_fp = 0; return; }
    if (r >= kn[3]) { z0 = 3; w0_fp = 16384; z1 = 3; w1_fp = 0; return; }
    for (int k = 0; k < 3; ++k) {
        if (r >= kn[k] && r <= kn[k+1]) {
            float t = (r - kn[k]) / (kn[k+1] - kn[k]);
            w1_fp = (int32_t)lrintf(t * 16384.f);
            w0_fp = 16384 - w1_fp;
            z0 = k; z1 = k + 1;
            return;
        }
    }
    z0 = 3; w0_fp = 16384; z1 = 3; w1_fp = 0;
}

struct VocabTables_MG {
    const int32_t *c3, *c4, *c5, *c6, *c7, *c8, *c9, *c10, *c11;
    const uint32_t *pext6; const int32_t *spn6;
    const uint32_t *pext7; const int32_t *spn7;
    const uint32_t *pext8; const int32_t *spn8;
};

static inline void precompute_zone_tables_mg(int L, int* z0_t, int32_t* w0_t, int* z1_t, int32_t* w1_t, int32_t* w_core_t) {
    for (int p2 = 0; p2 <= 2 * (L - 1); ++p2) {
        float r = fabsf(0.5f * p2 - 124.f);
        rzones4_m_v2(r, z0_t[p2], w0_t[p2], z1_t[p2], w1_t[p2]);
        float wc = std::max(0.f, std::min(1.f, (66.f - r) / 38.f));
        w_core_t[p2] = (int32_t)lrintf(wc * 16384.f);
    }
}

static inline void emit_seq_raw_features_mg(
    const uint8_t* sf, const uint8_t* sr, int L, const VocabTables_MG& vt,
    const int* z0_t, const int32_t* w0_t, const int* z1_t, const int32_t* w1_t, const int32_t* w_core_t,
    LocalHash32K_MK& ht
) {
    const uint32_t O_3 = 0u, O_4 = 128u, O_5 = 672u, O_6 = 2720u, O_7 = 11040u, O_8 = 43808u;
    const uint32_t O_9 = 109600u, O_10 = 371744u, O_11 = 896544u, O_G6 = 2993696u, O_G7 = 3010336u, O_G8 = 3043104u;
    for (int st = 0; st < 2; ++st) {
        const uint8_t* s = st ? sr : sf;
        uint32_t c = 0; int vr = 0;
        for (int p = 0; p < L; ++p) {
            uint8_t b = s[p];
            if (b > 3) { vr = 0; c = 0; continue; }
            c = (c << 2) | b; vr++;
            auto add_z4 = [&](uint32_t base_id, int spn) {
                int p2 = 2 * p - (spn - 1);
                ht.add(base_id + (uint32_t)z0_t[p2], w0_t[p2]);
                if (w1_t[p2] > 0) ht.add(base_id + (uint32_t)z1_t[p2], w1_t[p2]);
            };
            auto add_z2 = [&](uint32_t base_id, int spn) {
                int p2 = 2 * p - (spn - 1);
                ht.add(base_id, 16384);
                if (w_core_t[p2] > 0) ht.add(base_id + 1u, w_core_t[p2]);
            };
            if (vr >= 3)  add_z4(O_3 + (uint32_t)vt.c3[c & 0x3Fu] * 4u, 3);
            if (vr >= 4)  add_z4(O_4 + (uint32_t)vt.c4[c & 0xFFu] * 4u, 4);
            if (vr >= 5)  add_z4(O_5 + (uint32_t)vt.c5[c & 0x3FFu] * 4u, 5);
            if (vr >= 6)  add_z4(O_6 + (uint32_t)vt.c6[c & 0xFFFu] * 4u, 6);
            if (vr >= 7)  add_z4(O_7 + (uint32_t)vt.c7[c & 0x3FFFu] * 4u, 7);
            if (vr >= 8)  add_z2(O_8 + (uint32_t)vt.c8[c & 0xFFFFu] * 2u, 8);
            if (vr >= 9)  add_z2(O_9 + (uint32_t)vt.c9[c & 0x3FFFFu] * 2u, 9);
            if (vr >= 10) { int id10 = vt.c10[c & 0xFFFFFu]; if (id10 >= 0) ht.add(O_10 + (uint32_t)id10, 16384); }
            if (vr >= 11) { int id11 = vt.c11[c & 0x3FFFFFu]; if (id11 >= 0) ht.add(O_11 + (uint32_t)id11, 16384); }
            for (int m = 0; m < 4; ++m) { int spn = vt.spn6[m]; if (vr >= spn) add_z2(O_G6 + ((uint32_t)m * 2080u + (uint32_t)vt.c6[_pext_u32(c, vt.pext6[m])]) * 2u, spn); }
            for (int m = 0; m < 4; ++m) { int spn = vt.spn7[m]; if (vr >= spn) ht.add(O_G7 + ((uint32_t)m * 8192u + (uint32_t)vt.c7[_pext_u32(c, vt.pext7[m])]), 16384); }
            for (int m = 0; m < 6; ++m) { int spn = vt.spn8[m]; if (vr >= spn) { int id8 = vt.c8[_pext_u32(c, vt.pext8[m])]; if (id8 >= 0) ht.add(O_G8 + ((uint32_t)m * 32896u + (uint32_t)id8), 16384); } }
        }
    }
}

extern "C" void mg_eval_lin16_cpp(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const int32_t* c3, const int32_t* c4, const int32_t* c5, const int32_t* c6, const int32_t* c7,
    const int32_t* c8, const int32_t* c9, const int32_t* c10, const int32_t* c11,
    const uint32_t* pext6, const int32_t* spn6, const uint32_t* pext7, const int32_t* spn7, const uint32_t* pext8, const int32_t* spn8,
    const int32_t* remap, const float* feat_scale, const float* W16, const float* b16, float* out_H16
) {
    VocabTables_MG vt{c3, c4, c5, c6, c7, c8, c9, c10, c11, pext6, spn6, pext7, spn7, pext8, spn8};
    int z0_t[512], z1_t[512];
    int32_t w0_t[512], w1_t[512], w_core_t[512];
    precompute_zone_tables_mg(L, z0_t, w0_t, z1_t, w1_t, w_core_t);
    const float inv16k = 1.f / 16384.f;
    #pragma omp parallel
    {
        LocalHash32K_MK* ht = new LocalHash32K_MK();
        ht->init();
        std::vector<HashEntryColVal> row_e;
        row_e.reserve(8192);
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            ht->clear_fast();
            row_e.clear();
            emit_seq_raw_features_mg(seq + (size_t)i * L, rc + (size_t)i * L, L, vt, z0_t, w0_t, z1_t, w1_t, w_core_t, *ht);
            for (int u = 0; u < ht->n_used; ++u) {
                int sl = ht->used[u];
                int32_t col = remap[ht->keys[sl]];
                if (col >= 0) row_e.push_back({col, log1pf((float)ht->vals[sl] * inv16k) * feat_scale[col]});
            }
            dot_quant16_sorted(row_e, 16.0, W16, b16, out_H16 + (size_t)i * 16);
        }
        delete ht;
    }
}

extern "C" void mg_build_csr_cpp(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const int32_t* c3, const int32_t* c4, const int32_t* c5, const int32_t* c6, const int32_t* c7,
    const int32_t* c8, const int32_t* c9, const int32_t* c10, const int32_t* c11,
    const uint32_t* pext6, const int32_t* spn6, const uint32_t* pext7, const int32_t* spn7, const uint32_t* pext8, const int32_t* spn8,
    int mode, int32_t* out_arr, const int32_t* remap, const float* feat_scale,
    const int64_t* indptr, int32_t* indices, uint16_t* data_u16, int V_raw
) {
    VocabTables_MG vt{c3, c4, c5, c6, c7, c8, c9, c10, c11, pext6, spn6, pext7, spn7, pext8, spn8};
    int z0_t[512], z1_t[512];
    int32_t w0_t[512], w1_t[512], w_core_t[512];
    precompute_zone_tables_mg(L, z0_t, w0_t, z1_t, w1_t, w_core_t);
    const float inv16k = 1.f / 16384.f;
    #pragma omp parallel
    {
        LocalHash32K_MK* ht = new LocalHash32K_MK();
        ht->init();
        std::vector<int32_t> l_df;
        if (mode == 0) l_df.assign(V_raw, 0);
        std::vector<HashEntryColVal> row_e;
        if (mode == 2) row_e.reserve(8192);
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            ht->clear_fast();
            emit_seq_raw_features_mg(seq + (size_t)i * L, rc + (size_t)i * L, L, vt, z0_t, w0_t, z1_t, w1_t, w_core_t, *ht);
            if (mode == 0) {
                for (int u = 0; u < ht->n_used; ++u) l_df[ht->keys[ht->used[u]]] += 1;
            } else if (mode == 1) {
                int cnt = 0;
                for (int u = 0; u < ht->n_used; ++u) if (remap[ht->keys[ht->used[u]]] >= 0) cnt++;
                out_arr[i] = cnt;
            } else {
                row_e.clear();
                double nm2 = 16.0;
                for (int u = 0; u < ht->n_used; ++u) {
                    int sl = ht->used[u];
                    int32_t col = remap[ht->keys[sl]];
                    if (col >= 0) {
                        float v = log1pf((float)ht->vals[sl] * inv16k) * feat_scale[col];
                        row_e.push_back({col, v});
                        nm2 += (double)v * (double)v;
                    }
                }
                std::sort(row_e.begin(), row_e.end(), [](const HashEntryColVal& a, const HashEntryColVal& b) { return a.col < b.col; });
                float inv_n = (float)(1.0 / sqrt(nm2));
                int64_t off = indptr[i];
                for (size_t k = 0; k < row_e.size(); ++k) {
                    indices[off + k] = row_e[k].col;
                    int q = (int)lrintf(row_e[k].val * inv_n * 65535.f);
                    data_u16[off + k] = (uint16_t)std::max(0, std::min(65535, q));
                }
            }
        }
        if (mode == 0) {
            #pragma omp critical
            { for (int c = 0; c < V_raw; ++c) out_arr[c] += l_df[c]; }
        }
        delete ht;
    }
}

extern "C" void extract_deconv_field_cpp(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const int32_t* c3, const int32_t* c4, const int32_t* c5, const int32_t* c6, const int32_t* c7,
    const int32_t* c8, const int32_t* c9, const int32_t* c10, const int32_t* c11,
    const uint32_t* pext6, const int32_t* spn6, const uint32_t* pext7, const int32_t* spn7, const uint32_t* pext8, const int32_t* spn8,
    const int32_t* remap, const float* feat_scale, const float* W8,
    float* out_field, float* out_S15
) {
    const uint32_t O_3 = 0u, O_4 = 128u, O_5 = 672u, O_6 = 2720u, O_7 = 11040u, O_8 = 43808u;
    const uint32_t O_9 = 109600u, O_10 = 371744u, O_11 = 896544u, O_G6 = 2993696u, O_G7 = 3010336u, O_G8 = 3043104u;
    int z0_t[512], z1_t[512];
    int32_t w0_t[512], w1_t[512], w_core_t[512];
    precompute_zone_tables_mg(L, z0_t, w0_t, z1_t, w1_t, w_core_t);
    const double inv16k = 1.0 / 16384.0;
    double hc[48], hs[48];
    for (int d = 0; d < 48; ++d) {
        double e = exp(-(double)d / 26.0);
        hc[d] = e * cos(6.283185307179586 * d / 10.5);
        hs[d] = e * sin(6.283185307179586 * d / 10.5);
    }

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        const uint8_t* sf = seq + (size_t)i * L;
        const uint8_t* sr = rc  + (size_t)i * L;
        double Ed[8][256];
        memset(Ed, 0, sizeof(Ed));
        for (int st = 0; st < 2; ++st) {
            const uint8_t* s = st ? sr : sf;
            uint32_t c = 0; int vr = 0;
            for (int p = 0; p < L; ++p) {
                uint8_t b = s[p];
                if (b > 3) { vr = 0; c = 0; continue; }
                c = (c << 2) | b; vr++;
                auto add_bp = [&](uint32_t raw_id, int32_t w_fp, int spn) {
                    if (w_fp <= 0) return;
                    int32_t col = remap[raw_id];
                    if (col < 0) return;
                    double sc = 0.5 * ((double)w_fp * inv16k) * (double)feat_scale[col];
                    int p2 = 2 * p - (spn - 1);
                    int c1 = p2 >> 1, c2 = (p2 + 1) >> 1;
                    int q1 = st ? (L - 1 - c1) : c1, q2 = st ? (L - 1 - c2) : c2;
                    const float* wv = W8 + (size_t)col * 8;
                    for (int ch = 0; ch < 8; ++ch) {
                        double v = sc * (double)wv[ch];
                        Ed[ch][q1] += v; Ed[ch][q2] += v;
                    }
                };
                auto emit_z4 = [&](uint32_t base_id, int spn) {
                    int p2 = 2 * p - (spn - 1);
                    add_bp(base_id + (uint32_t)z0_t[p2], w0_t[p2], spn);
                    if (w1_t[p2] > 0) add_bp(base_id + (uint32_t)z1_t[p2], w1_t[p2], spn);
                };
                auto emit_z2 = [&](uint32_t base_id, int spn) {
                    int p2 = 2 * p - (spn - 1);
                    add_bp(base_id, 16384, spn);
                    if (w_core_t[p2] > 0) add_bp(base_id + 1u, w_core_t[p2], spn);
                };
                if (vr >= 3)  emit_z4(O_3 + (uint32_t)c3[c & 0x3Fu] * 4u, 3);
                if (vr >= 4)  emit_z4(O_4 + (uint32_t)c4[c & 0xFFu] * 4u, 4);
                if (vr >= 5)  emit_z4(O_5 + (uint32_t)c5[c & 0x3FFu] * 4u, 5);
                if (vr >= 6)  emit_z4(O_6 + (uint32_t)c6[c & 0xFFFu] * 4u, 6);
                if (vr >= 7)  emit_z4(O_7 + (uint32_t)c7[c & 0x3FFFu] * 4u, 7);
                if (vr >= 8)  emit_z2(O_8 + (uint32_t)c8[c & 0xFFFFu] * 2u, 8);
                if (vr >= 9)  emit_z2(O_9 + (uint32_t)c9[c & 0x3FFFFu] * 2u, 9);
                if (vr >= 10) { int id10 = c10[c & 0xFFFFFu]; if (id10 >= 0) add_bp(O_10 + (uint32_t)id10, 16384, 10); }
                if (vr >= 11) { int id11 = c11[c & 0x3FFFFFu]; if (id11 >= 0) add_bp(O_11 + (uint32_t)id11, 16384, 11); }
                for (int m = 0; m < 4; ++m) { int sp = spn6[m]; if (vr >= sp) emit_z2(O_G6 + ((uint32_t)m * 2080u + (uint32_t)c6[_pext_u32(c, pext6[m])]) * 2u, sp); }
                for (int m = 0; m < 4; ++m) { int sp = spn7[m]; if (vr >= sp) add_bp(O_G7 + ((uint32_t)m * 8192u + (uint32_t)c7[_pext_u32(c, pext7[m])]), 16384, sp); }
                for (int m = 0; m < 6; ++m) { int sp = spn8[m]; if (vr >= sp) { int id8 = c8[_pext_u32(c, pext8[m])]; if (id8 >= 0) add_bp(O_G8 + ((uint32_t)m * 32896u + (uint32_t)id8), 16384, sp); } }
            }
        }

        float E[8][256];
        for (int ch = 0; ch < 8; ++ch) for (int p = 0; p < 256; ++p) E[ch][p] = (float)(Ed[ch][p] * 25.0);

        float* S15 = out_S15 + (size_t)i * (15 * 24);
        for (int w = 0; w < 15; ++w) {
            int s0 = 15 * w;
            float* sw = S15 + w * 24;
            for (int ch = 0; ch < 8; ++ch) {
                const float* et = E[ch];
                double stot = et[s0 + 19], spos = (et[s0 + 19] > 0.f ? et[s0 + 19] : 0.f), sneg = (et[s0 + 19] < 0.f ? -et[s0 + 19] : 0.f);
                for (int k = 0; k < 19; ++k) {
                    float a = et[s0 + k], b = et[s0 + 38 - k];
                    stot += (double)a + b;
                    spos += (a > 0.f ? a : 0.f) + (b > 0.f ? b : 0.f);
                    sneg += (a < 0.f ? -a : 0.f) + (b < 0.f ? -b : 0.f);
                }
                sw[3 * ch + 0] = (float)stot; sw[3 * ch + 1] = (float)spos; sw[3 * ch + 2] = (float)sneg;
            }
        }

        float* f = out_field + (size_t)i * 520;
        memset(f, 0, sizeof(float) * 520);
        int idx = 0;
        const int ws[4] = {13, 25, 49, 89};
        for (int ch = 0; ch < 8; ++ch) {
            const float* tr = E[ch];
            double rg_s[8] = {0}, rg_p[8] = {0}, rg_n[8] = {0};
            for (int p = 0; p <= L / 2; ++p) {
                int q = L - 1 - p;
                int rg = std::min(7, (int)(fabsf((float)p - 124.f) / 15.6f));
                if (p == q) {
                    float v = tr[p];
                    rg_s[rg] += v; if (v > 0.f) rg_p[rg] += v; else rg_n[rg] += -v;
                } else {
                    float vp = tr[p], vq = tr[q];
                    rg_s[rg] += (double)vp + vq;
                    rg_p[rg] += (vp > 0.f ? vp : 0.f) + (vq > 0.f ? vq : 0.f);
                    rg_n[rg] += (vp < 0.f ? -vp : 0.f) + (vq < 0.f ? -vq : 0.f);
                }
            }
            for (int r = 0; r < 8; ++r) { f[idx++] = (float)rg_s[r]; f[idx++] = (float)rg_p[r]; f[idx++] = (float)rg_n[r]; }
            for (int wi = 0; wi < 4; ++wi) {
                int W = ws[wi], hw = W / 2, nw = L - W + 1;
                float win[256], mx = -1e9f, mn = 1e9f;
                for (int q = 0; q < nw; ++q) {
                    double sw = tr[q + hw];
                    for (int k = 0; k < hw; ++k) sw += (double)tr[q + k] + tr[q + W - 1 - k];
                    win[q] = (float)sw;
                    if (win[q] > mx) mx = win[q];
                    if (win[q] < mn) mn = win[q];
                }
                float best2 = mx, pref = -1e9f;
                double lse = 0.0, burst = 0.0;
                for (int q = 0; q < nw; ++q) {
                    if (q >= W && win[q - W] > pref) pref = win[q - W];
                    if (q >= W && pref + win[q] > best2) best2 = pref + win[q];
                    lse += exp(std::max(-14.0, std::min(14.0, 2.2 * (double)(win[q] - mx))));
                    if (win[q] > 0.f) burst += (double)win[q] * win[q];
                }
                f[idx++] = mx; f[idx++] = mn; f[idx++] = std::max(0.f, best2 - mx);
                f[idx++] = mx + (float)(log(lse + 1e-6) / 2.2); f[idx++] = (float)log1p(burst);
            }
        }
        for (int a = 0; a < 8; ++a) {
            for (int b = a; b < 8; ++b) {
                double pp17 = 0.0, pn17 = 0.0, vc = 0.0, vs = 0.0;
                for (int p = 0; p < L; ++p) {
                    float ea = std::max(0.f, E[a][p]), eb = std::max(0.f, E[b][p]);
                    float na = std::max(0.f, -E[a][p]), nb = std::max(0.f, -E[b][p]);
                    if (ea > 1e-5f || eb > 1e-5f || na > 1e-5f || nb > 1e-5f) {
                        for (int d = 1; d < 46 && p + d < L; ++d) {
                            float ea2 = std::max(0.f, E[a][p+d]), eb2 = std::max(0.f, E[b][p+d]);
                            float na2 = std::max(0.f, -E[a][p+d]), nb2 = std::max(0.f, -E[b][p+d]);
                            double pr = (a == b) ? ((double)ea * ea2) : 0.5 * ((double)ea * eb2 + (double)eb * ea2);
                            if (d <= 18) {
                                pp17 += pr;
                                pn17 += (a == b) ? ((double)ea * na2 + (double)na * ea2)
                                                 : 0.5 * ((double)ea * nb2 + (double)na * eb2 + (double)eb * na2 + (double)nb * ea2);
                            }
                            if (d >= 5) { vc += pr * hc[d]; vs += pr * hs[d]; }
                        }
                    }
                }
                if (idx + 4 <= 520) {
                    f[idx++] = (float)log1p(pp17); f[idx++] = (float)log1p(pn17);
                    f[idx++] = (float)vc; f[idx++] = (float)vs;
                }
            }
        }
    }
}

// ============================================================================
// F. ENGINE B: Biophy-CKN-v2
// ============================================================================
static inline float wide_pos_w_v2(float center_bp) {
    float r = fabsf(center_bp - 124.f);
    return 0.72f + 0.28f * expf(-0.5f * (r / 68.f) * (r / 68.f));
}

extern "C" void accum_k6_to_11_wide_cpp(
    const uint8_t* seq, const uint8_t* rc, int N, int L, const float* Y8,
    float* c6, float* s6, float* c7, float* s7, float* c8, float* s8,
    float* c9, float* s9, float* c10, float* s10, float* c11, float* s11
) {
    float wp2[512];
    for (int p2 = 0; p2 <= 2 * (L - 1); ++p2) wp2[p2] = wide_pos_w_v2(0.5f * p2);
    #pragma omp parallel num_threads(4)
    {
        int tid = omp_get_thread_num();
        for (int i = 0; i < N; ++i) {
            const float* y = Y8 + (size_t)i * 8;
            float y0=y[0], y1=y[1], y2=y[2], y3=y[3], y4=y[4], y5=y[5], y6=y[6], y7=y[7];
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = (st ? rc : seq) + (size_t)i * L;
                uint32_t c = 0; int vr = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = s[p];
                    if (b > 3) { vr = 0; c = 0; continue; }
                    c = ((c << 2) | b) & 0x3FFFFFu; vr++;
                    auto add_k = [&](uint32_t k, int spn, float* ck, float* sk) {
                        if ((int)(k & 3) == tid) {
                            float w = wp2[2 * p - (spn - 1)];
                            ck[k] += w;
                            float* dst = sk + (size_t)k * 8;
                            dst[0]+=w*y0; dst[1]+=w*y1; dst[2]+=w*y2; dst[3]+=w*y3;
                            dst[4]+=w*y4; dst[5]+=w*y5; dst[6]+=w*y6; dst[7]+=w*y7;
                        }
                    };
                    if (vr >= 6)  add_k(c & 0xFFFu,   6,  c6,  s6);
                    if (vr >= 7)  add_k(c & 0x3FFFu,  7,  c7,  s7);
                    if (vr >= 8)  add_k(c & 0xFFFFu,  8,  c8,  s8);
                    if (vr >= 9)  add_k(c & 0x3FFFFu, 9,  c9,  s9);
                    if (vr >= 10) add_k(c & 0xFFFFFu, 10, c10, s10);
                    if (vr >= 11) add_k(c & 0x3FFFFFu,11, c11, s11);
                }
            }
        }
    }
}

extern "C" void build_trinuc_pwms_wide_cpp(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* rw, int n_roles, const int32_t* roles,
    const int32_t* h7_head, const int32_t* h7_mid, const float* h7_w,
    const int32_t* hg_head, const int32_t* hg_mid, const float* hg_w,
    int M, double* out_fg_tr, double* out_bg_tr
) {
    const int W = L - 11;
    float wp[256];
    for (int p = 0; p < W; ++p) wp[p] = wide_pos_w_v2(p + 5.5f);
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
                        double mw = (double)(pos_w * h7_w[idx]), wf = mw * (double)w_seq[roles[m]];
                        double* b_bg = l_bg + (size_t)m * 640; double* b_fg = l_fg + (size_t)m * 640;
                        for (int j = 0; j < 10; ++j) { b_bg[j*64 + tr_codes[j]] += mw; if (wf > 0.0) b_fg[j*64 + tr_codes[j]] += wf; }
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
                            double mw = (double)(pos_w * hg_w[idx]), wf = mw * (double)w_seq[roles[m]];
                            double* b_bg = l_bg + (size_t)m * 640; double* b_fg = l_fg + (size_t)m * 640;
                            for (int j = 0; j < 10; ++j) { b_bg[j*64 + tr_codes[j]] += mw; if (wf > 0.0) b_fg[j*64 + tr_codes[j]] += wf; }
                        }
                    }
                }
            }
        }
        #pragma omp critical
        { for (size_t k = 0; k < (size_t)M * 640; ++k) { out_fg_tr[k] += l_fg[k]; out_bg_tr[k] += l_bg[k]; } }
        delete[] l_fg; delete[] l_bg;
    }
}

extern "C" void extract_u29_and_kmd_cpp(
    const uint8_t* seq, const uint8_t* rc, int B, int L,
    const float* lL, const float* lM256, const float* lR, const int32_t* roles, int M,
    const float* tab6, const float* tab7, const float* tab8,
    const float* tab9, const float* tab10, const float* tab11,
    float* out_U29, float* out_F
) {
    const int W_pwm = L - 11;
    const float gw[4] = {1.f, 0.85f, 0.60f, 0.30f};
    float hc[48], hs[48];
    for (int d = 0; d < 48; ++d) {
        float e = expf(-d / 28.f);
        hc[d] = e * cosf(6.2831853f * d / 10.5f);
        hs[d] = e * sinf(6.2831853f * d / 10.5f);
    }

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < B; ++i) {
        const uint8_t* sf = seq + (size_t)i * L;
        const uint8_t* sr = rc  + (size_t)i * L;
        double Ed[12][256];
        memset(Ed, 0, sizeof(Ed));
        for (int st = 0; st < 2; ++st) {
            const uint8_t* s = st ? sr : sf;
            uint32_t c = 0; int vr = 0;
            for (int p = 0; p < L; ++p) {
                uint8_t b = s[p];
                if (b > 3) { vr = 0; c = 0; continue; }
                c = ((c << 2) | b) & 0x3FFFFFu; vr++;
                auto add_e = [&](int spn, const float* wv, float sc, bool hi_ord) {
                    int p2 = 2 * p - (spn - 1);
                    int c1 = p2 >> 1, c2 = (p2 + 1) >> 1;
                    int q1 = st ? (L - 1 - c1) : c1, q2 = st ? (L - 1 - c2) : c2;
                    double h = 0.5 * (double)sc;
                    for (int ch = 0; ch < 8; ++ch) {
                        double v = h * (double)wv[ch];
                        Ed[ch][q1] += v; Ed[ch][q2] += v;
                    }
                    if (!hi_ord) {
                        Ed[8][q1] += h * (double)wv[0]; Ed[8][q2] += h * (double)wv[0];
                        Ed[9][q1] += h * (double)wv[1]; Ed[9][q2] += h * (double)wv[1];
                    } else {
                        Ed[10][q1] += h * (double)wv[0]; Ed[10][q2] += h * (double)wv[0];
                        Ed[11][q1] += h * (double)wv[1]; Ed[11][q2] += h * (double)wv[1];
                    }
                };
                if (vr >= 6)  add_e(6,  tab6  + (size_t)(c & 0xFFFu)    * 8, 0.55f, false);
                if (vr >= 7)  add_e(7,  tab7  + (size_t)(c & 0x3FFFu)   * 8, 0.80f, false);
                if (vr >= 8)  add_e(8,  tab8  + (size_t)(c & 0xFFFFu)   * 8, 1.00f, false);
                if (vr >= 9)  add_e(9,  tab9  + (size_t)(c & 0x3FFFFu)  * 8, 1.15f, true);
                if (vr >= 10) add_e(10, tab10 + (size_t)(c & 0xFFFFFu)  * 8, 1.25f, true);
                if (vr >= 11) add_e(11, tab11 + (size_t)(c & 0x3FFFFFu) * 8, 1.30f, true);
            }
        }
        float E[12][256];
        for (int ch = 0; ch < 12; ++ch) for (int p = 0; p < 256; ++p) E[ch][p] = (float)Ed[ch][p];

        float* f_out = out_F + (size_t)i * 720;
        memset(f_out, 0, sizeof(float) * 720);
        int f_idx = 0;
        const int ws[4] = {15, 31, 55, 95};
        for (int t = 0; t < 12; ++t) {
            const float* tr = E[t];
            float rg_s[6] = {0}, rg_p[6] = {0}, rg_n[6] = {0};
            for (int p = 0; p <= L / 2; ++p) {
                int q = L - 1 - p;
                int rg = std::min(5, (int)(fabsf((float)p - 124.f) / 21.f));
                if (p == q) {
                    float v = tr[p];
                    rg_s[rg] += v; if (v > 0.f) rg_p[rg] += v; else rg_n[rg] += -v;
                } else {
                    float vp = tr[p], vq = tr[q];
                    rg_s[rg] += vp + vq;
                    rg_p[rg] += (vp > 0.f ? vp : 0.f) + (vq > 0.f ? vq : 0.f);
                    rg_n[rg] += (vp < 0.f ? -vp : 0.f) + (vq < 0.f ? -vq : 0.f);
                }
            }
            for (int r = 0; r < 6; ++r) { f_out[f_idx++] = rg_s[r]; f_out[f_idx++] = rg_p[r]; f_out[f_idx++] = rg_n[r]; }
            for (int wi = 0; wi < 4; ++wi) {
                int W = ws[wi], hw = W / 2, nw = L - W + 1;
                float win[256], mx = -1e9f, mn = 1e9f;
                for (int q = 0; q < nw; ++q) {
                    float s_w = tr[q + hw];
                    for (int k = 0; k < hw; ++k) s_w += (tr[q + k] + tr[q + W - 1 - k]);
                    win[q] = s_w;
                    if (s_w > mx) mx = s_w;
                    if (s_w < mn) mn = s_w;
                }
                float best2 = mx, pref = -1e9f, lse1 = 0.f, lse2 = 0.f, burst = 0.f;
                int hnw = nw / 2;
                for (int q = 0; q < hnw; ++q) {
                    int qr = nw - 1 - q;
                    lse1 += fexp_v2(1.5f * (win[q] - mx)) + fexp_v2(1.5f * (win[qr] - mx));
                    lse2 += fexp_v2(3.5f * (win[q] - mx)) + fexp_v2(3.5f * (win[qr] - mx));
                    burst += (win[q] > 0.f ? win[q]*win[q] : 0.f) + (win[qr] > 0.f ? win[qr]*win[qr] : 0.f);
                }
                if (nw & 1) {
                    float vc = win[hnw];
                    lse1 += fexp_v2(1.5f * (vc - mx)); lse2 += fexp_v2(3.5f * (vc - mx));
                    if (vc > 0.f) burst += vc * vc;
                }
                for (int q = W; q < nw; ++q) {
                    if (win[q - W] > pref) pref = win[q - W];
                    if (pref + win[q] > best2) best2 = pref + win[q];
                }
                f_out[f_idx++] = mx; f_out[f_idx++] = mn; f_out[f_idx++] = std::max(0.f, best2 - mx);
                f_out[f_idx++] = mx + (1.f / 1.5f) * logf(lse1 + 1e-6f);
                f_out[f_idx++] = mx + (1.f / 3.5f) * logf(lse2 + 1e-6f);
                f_out[f_idx++] = log1pf(burst);
            }
        }
        for (int a = 0; a < 6; ++a) {
            for (int b = a; b < 6; ++b) {
                double vc = 0.0, vs = 0.0, pn21 = 0.0;
                for (int p = 0; p < L; ++p) {
                    float ea = std::max(0.f, E[a][p]), eb = std::max(0.f, E[b][p]);
                    float na = std::max(0.f, -E[a][p]), nb = std::max(0.f, -E[b][p]);
                    if (ea > 1e-5f || eb > 1e-5f || na > 1e-5f || nb > 1e-5f) {
                        for (int d = 5; d < 46 && p + d < L; ++d) {
                            float ea2 = std::max(0.f, E[a][p+d]), eb2 = std::max(0.f, E[b][p+d]);
                            float na2 = std::max(0.f, -E[a][p+d]), nb2 = std::max(0.f, -E[b][p+d]);
                            double pr = (a == b) ? ((double)ea * ea2) : 0.5 * ((double)ea * eb2 + (double)eb * ea2);
                            vc += pr * hc[d]; vs += pr * hs[d];
                            if (d <= 22) {
                                pn21 += (a == b) ? ((double)ea * na2 + (double)na * ea2)
                                                 : 0.5 * ((double)ea * nb2 + (double)na * eb2 + (double)eb * na2 + (double)nb * ea2);
                            }
                        }
                    }
                }
                if (f_idx + 3 <= 720) {
                    f_out[f_idx++] = (float)vc; f_out[f_idx++] = (float)vs; f_out[f_idx++] = (float)log1p(pn21);
                }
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
                lf[p] = rf[p] = lr[p] = rr[p] = 4096; mf[p] = mr[p] = 256;
            }
        }

        float oa[256][240];
        float ef[240], er[240], za[240];
        for (int m = 0; m < M; ++m) {
            const float* tL = lL + (size_t)m * 4097;
            const float* tM = lM256 + (size_t)m * 257;
            const float* tR = lR + (size_t)m * 4097;
            float* oam = oa[m];
            bool ah = false;
            for (int p = 0; p < W_pwm; ++p) {
                float vf = tL[lf[p]] + tM[mf[p]] + tR[rf[p]];
                float vr = tL[lr[p]] + tM[mr[p]] + tR[rr[p]];
                ef[p] = vf; er[p] = vr;
                float em = (vf >= vr) ? vf : vr;
                if (em > 1.4f) {
                    float u = 0.85f * (em - 3.8f);
                    oam[p] = 0.28f * (0.5f + 0.5f * u / (1.f + fabsf(u)));
                } else oam[p] = 0.f;
                if (em > 2.8f) {
                    float zf = (vf > 2.1f) ? fexp_v2(1.25f * (vf - 5.8f)) : 0.f;
                    float zr = (vr > 2.1f) ? fexp_v2(1.25f * (vr - 5.8f)) : 0.f;
                    za[p] = zf + zr; ah = true;
                } else za[p] = 0.f;
            }
            if (ah) {
                for (int p = 0; p < W_pwm; ++p) {
                    if (za[p] > 0.f) {
                        float wz = za[p];
                        for (int k = 1; k <= 3; ++k) wz += gw[k] * (((p-k>=0)?za[p-k]:0.f) + ((p+k<W_pwm)?za[p+k]:0.f));
                        oam[p] += za[p] / (1.f + wz);
                    }
                }
            }
        }

        float* U = out_U29 + (size_t)i * (29 * 320);
        memset(U, 0, sizeof(float) * 29 * 320);
        for (int w = 0; w < 29; ++w) {
            int s0 = 8 * w, e0 = s0 + 25;
            float* uw = U + w * 320;
            float r_sum[5] = {0}, r_sq[5] = {0};
            float dist_dev = 0.f, dist_hk = 0.f, dist_rep = 0.f, mx_dev = 0.f, mx_hk = 0.f;
            for (int m = 0; m < M; ++m) {
                const float* oam = oa[m];
                float sm = 0.f;
                for (int k = 0; k < 7; ++k) sm += (oam[s0 + k] + oam[s0 + 13 - k]);
                float lsm = log1pf(sm);
                uw[m] = lsm;
                int rl = roles[m];
                r_sum[rl] += lsm; r_sq[rl] += lsm * lsm;
                float th = tanhf(1.6f * sm);
                if (rl == 0 || rl == 2) { dist_dev += th; if (lsm > mx_dev) mx_dev = lsm; }
                if (rl == 1 || rl == 2) { dist_hk += th; if (lsm > mx_hk) mx_hk = lsm; }
                if (rl == 3 || rl == 4) { dist_rep += th; }
            }
            int e_off = 256;
            for (int t = 0; t < 8; ++t) {
                const float* et = E[t];
                float s_tot = et[s0 + 12], s_pos = (et[s0 + 12] > 0.f ? et[s0 + 12] : 0.f), s_neg = (et[s0 + 12] < 0.f ? -et[s0 + 12] : 0.f);
                for (int k = 0; k < 12; ++k) {
                    float a = et[s0 + k], b = et[e0 - 1 - k];
                    s_tot += a + b;
                    s_pos += (a > 0.f ? a : 0.f) + (b > 0.f ? b : 0.f);
                    s_neg += (a < 0.f ? -a : 0.f) + (b < 0.f ? -b : 0.f);
                }
                float mx9 = -1e9f, mn9 = 1e9f;
                for (int q = 0; q < 17; ++q) {
                    float s9 = et[s0 + q + 4];
                    for (int k = 0; k < 4; ++k) s9 += et[s0 + q + k] + et[s0 + q + 8 - k];
                    if (s9 > mx9) mx9 = s9;
                    if (s9 < mn9) mn9 = s9;
                }
                uw[e_off + 5*t + 0] = s_tot; uw[e_off + 5*t + 1] = s_pos; uw[e_off + 5*t + 2] = s_neg;
                uw[e_off + 5*t + 3] = mx9;   uw[e_off + 5*t + 4] = mn9;
            }
            float dev_tot = r_sum[0] + 0.7f * r_sum[2], dev_sq = r_sq[0] + 0.49f * r_sq[2];
            float hk_tot = r_sum[1] + 0.7f * r_sum[2], hk_sq = r_sq[1] + 0.49f * r_sq[2];
            float het_dev = std::max(0.f, dev_tot * dev_tot - dev_sq);
            float het_hk = std::max(0.f, hk_tot * hk_tot - hk_sq);
            int gc = 0, nb = 0, cpg = 0, tpa = 0, nd2 = 0, at_run = 0, cur_at = 0, gc_run = 0, cur_gc = 0;
            for (int p = s0; p < e0; ++p) {
                uint8_t b = sf[p];
                if (b <= 3) {
                    nb++;
                    if (b == 1 || b == 2) { gc++; cur_at = 0; if (++cur_gc > gc_run) gc_run = cur_gc; }
                    else { cur_gc = 0; if (++cur_at > at_run) at_run = cur_at; }
                } else { cur_at = cur_gc = 0; }
                if (p + 1 < e0 && (sf[p] | sf[p+1]) <= 3) {
                    nd2++;
                    int d2 = (sf[p] << 2) | sf[p+1];
                    if (d2 == 6) cpg++;
                    if (d2 == 12) tpa++;
                }
            }
            int gaf = 0, gt_dec = 0, opa_dec = 0, pas = 0;
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = st ? sr : sf;
                int ws_i = st ? (L - e0) : s0, we_i = ws_i + 25;
                for (int p = ws_i; p <= we_i - 5; ++p) {
                    uint8_t a=s[p], b=s[p+1], c=s[p+2], d=s[p+3], e=s[p+4];
                    if ((a|b|c|d|e) <= 3 && (a==0||a==2)&&(b==0||b==2)&&(c==0||c==2)&&(d==0||d==2)&&(e==0||e==2)) {
                        int g = (a==2)+(b==2)+(c==2)+(d==2)+(e==2);
                        if (g >= 2 && g <= 4) gaf++;
                    }
                    if (p <= we_i - 6 && (a|b|c|d|e|s[p+5]) <= 3) {
                        uint8_t f6 = s[p+5];
                        if (((a==2&&b==3)||(a==3&&b==2)) && c==a && d==b && e==a && f6==b) gt_dec++;
                        int tri1 = (a<<4)|(b<<2)|c, tri2 = (d<<4)|(e<<2)|f6;
                        if (tri1 == tri2 && (tri1 == 18 || tri1 == 9 || tri1 == 36)) opa_dec++;
                        if (a==0 && (b==0||b==3) && c==3 && d==0 && e==0 && f6==0) pas++;
                    }
                }
            }
            float f_gc = (float)gc / std::max(nb, 1), f_cpg = (float)cpg / std::max(nd2, 1);
            uw[296] = f_gc; uw[297] = f_cpg; uw[298] = f_cpg / (f_gc * f_gc + 0.02f);
            uw[299] = (float)tpa / std::max(nd2, 1); uw[300] = at_run / 10.f; uw[301] = gc_run / 10.f;
            uw[302] = gaf / (gaf + 4.f); uw[303] = log1pf((float)gt_dec); uw[304] = log1pf((float)opa_dec);
            uw[305] = log1pf((float)pas); uw[306] = log1pf(r_sum[0]); uw[307] = log1pf(r_sum[1]);
            uw[308] = log1pf(r_sum[2]); uw[309] = log1pf(r_sum[3]); uw[310] = log1pf(r_sum[4]);
            uw[311] = log1pf(dist_dev); uw[312] = log1pf(dist_hk); uw[313] = log1pf(dist_rep);
            uw[314] = mx_dev; uw[315] = mx_hk; uw[316] = log1pf(het_dev); uw[317] = log1pf(het_hk);
            uw[318] = log1pf((r_sum[0] + r_sum[2]) * r_sum[3] + uw[257] * uw[258]);
            uw[319] = (E[10][s0+12] + E[10][s0+6] + E[10][s0+18]) - (E[8][s0+12] + E[8][s0+6] + E[8][s0+18]);
        }
    }
}

extern "C" void build_eo_patches5_29to15_cpp(
    const float* S_in, int B, int D_in, float* out_E, float* out_O, float* out_norm
) {
    const float s2 = 0.70710678f;
    const int DE = 3 * D_in, DO = 2 * D_in;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        const float* sb = S_in + (size_t)b * 29 * D_in;
        for (int m = 0; m < 15; ++m) {
            int c = 2 * m;
            int im2 = std::max(0, c - 2), im1 = std::max(0, c - 1);
            int ip1 = std::min(28, c + 1), ip2 = std::min(28, c + 2);
            const float *pm2 = sb + im2*D_in, *pm1 = sb + im1*D_in, *p0 = sb + c*D_in, *pp1 = sb + ip1*D_in, *pp2 = sb + ip2*D_in;
            size_t row = (size_t)b * 15 + m;
            float* e = out_E + row * DE; float* o = out_O + row * DO;
            float nm2 = 0.f;
            for (int d = 0; d < D_in; ++d) {
                float e0 = p0[d], e1 = (pm1[d] + pp1[d]) * s2, e2 = (pm2[d] + pp2[d]) * s2;
                float o1 = (pp1[d] - pm1[d]) * s2, o2 = (pp2[d] - pm2[d]) * s2;
                e[d] = e0; e[D_in + d] = e1; e[2*D_in + d] = e2;
                o[d] = o1; o[D_in + d] = o2;
                nm2 += e0*e0 + e1*e1 + e2*e2 + o1*o1 + o2*o2;
            }
            out_norm[row] = sqrtf(nm2 + 1e-8f);
        }
    }
}

// ============================================================================
// G. ENGINE G: PWMPairs-Wide-Stereo-PCG-v2
// ============================================================================
static inline void rzones8_pw_v2(float r, float z[8]) {
    const float kn[8] = {0.f, 16.f, 34.f, 52.f, 70.f, 88.f, 106.f, 122.f};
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

struct SparseAcc_PW {
    std::vector<int32_t> vals;
    std::vector<uint32_t> used;
    void init(int V_raw) { vals.assign(V_raw, 0); used.reserve(8192); }
    inline void add(uint32_t fid, int32_t w_fp) {
        if (w_fp <= 0) return;
        if (vals[fid] == 0) used.push_back(fid);
        int64_t nv = (int64_t)vals[fid] + (int64_t)w_fp;
        vals[fid] = (nv > 1000000000LL) ? 1000000000 : (int32_t)nv;
    }
    inline void clear_fast() { for (uint32_t fid : used) vals[fid] = 0; used.clear(); }
};

struct PeakEvt_PW { int16_t p; uint16_t m; float v, vp, vm; };

static inline void init_pwm_geom_v2(int W, float pz[240][8], float cent_sign[240], float hcos_pos[48], float hcos_neg[48]) {
    for (int p = 0; p < W / 2; ++p) {
        int q = W - 1 - p;
        float sx = (float)p + 5.5f - 124.f;
        rzones8_pw_v2(fabsf(sx), pz[p]);
        for (int z = 0; z < 8; ++z) pz[q][z] = pz[p][z];
        cent_sign[p] = tanhf(sx / 24.f);
        cent_sign[q] = -cent_sign[p];
    }
    for (int d = 0; d < 48; ++d) {
        float c = expf(-(float)d / 26.f) * cosf(6.2831853f * (float)d / 10.5f);
        hcos_pos[d] = (c > 0.f) ? c : 0.f;
        hcos_neg[d] = (c < 0.f) ? (-c) : 0.f;
    }
}

static inline void emit_pwmpairs_seq_v2(
    const uint8_t* sf, const uint8_t* sr, int L,
    const float* lL, const float* lM256, const float* lR, const float* mu_pot, int M,
    const float pz[240][8], const float cent_sign[240], const float hcos_pos[48], const float hcos_neg[48],
    std::vector<PeakEvt_PW>& evts, SparseAcc_PW& ht, float* out_S15_log1p
) {
    const int W = L - 11;
    uint16_t lf[240], mf[240], rf[240], lr[240], mr[240], rr[240];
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
            lf[p] = (uint16_t)a; rf[p] = (uint16_t)b; mf[p] = (uint16_t)(((a & 15) << 4) | (b >> 8));
            lr[p] = (uint16_t)c; rr[p] = (uint16_t)d; mr[p] = (uint16_t)(((c & 15) << 4) | (d >> 8));
        } else {
            lf[p] = rf[p] = lr[p] = rr[p] = 4096; mf[p] = mr[p] = 256;
        }
    }

    const float gw[4] = {1.f, 0.85f, 0.60f, 0.30f};
    evts.clear();
    double s15_d[15 * 20];
    if (out_S15_log1p) memset(s15_d, 0, sizeof(s15_d));

    for (int m = 0; m < M; ++m) {
        const float* tL = lL + (size_t)m * 4097;
        const float* tM = lM256 + (size_t)m * 257;
        const float* tR = lR + (size_t)m * 4097;
        const float pot = mu_pot[m], thr_hi = pot - 2.6f, thr_lo = pot - 4.2f;

        float ef[240], er[240], em[240], zf_a[240], zr_a[240], za[240], oa[240], pa[240];
        float bin17[17];
        for (int b = 0; b < 17; ++b) bin17[b] = -25.f;
        int64_t olo_fp = 0; int n_hi = 0;
        for (int p = 0; p < W; ++p) {
            float efp = tL[lf[p]] + tM[mf[p]] + tR[rf[p]];
            float erp = tL[lr[p]] + tM[mr[p]] + tR[rr[p]];
            ef[p] = efp; er[p] = erp;
            float emp = (efp >= erp) ? efp : erp;
            em[p] = emp;
            int b17 = p / 14;
            if (emp > bin17[b17]) bin17[b17] = emp;
            if (emp > thr_lo) {
                float u = 0.85f * (emp - (pot - 1.8f));
                float om = 0.5f + 0.5f * u / (1.f + fabsf(u));
                olo_fp += (int64_t)(om * 16384.f + 0.5f);
            }
            if (emp > thr_hi) n_hi++;
        }
        std::sort(bin17, bin17 + 17);
        float mxe = bin17[16] - (pot - 5.5f), e2 = bin17[15] - (pot - 5.5f), e3 = bin17[14] - (pot - 5.5f);
        double lse = 0.0;
        if (bin17[16] > -15.f) {
            float mx_raw = bin17[16];
            for (int p = 0; p < W / 2; ++p) {
                int q = W - 1 - p;
                lse += (double)fexp_v2(1.2f * (em[p] - mx_raw)) + (double)fexp_v2(1.2f * (em[q] - mx_raw));
            }
        }
        float lse_e = (bin17[16] > -15.f) ? (mxe + (float)(log(lse + 1e-6) / 1.2)) : -15.f;

        uint32_t base_m = (uint32_t)m * 24u;
        if (olo_fp > 0) ht.add(base_m + 9u, (int32_t)std::min<int64_t>(olo_fp, 1000000000LL));
        if (mxe > 1.5f) ht.add(base_m + 10u, (int32_t)((mxe - 1.5f) * 4096.f + 0.5f));
        if (e2  > 1.5f) ht.add(base_m + 11u, (int32_t)((e2  - 1.5f) * 4096.f + 0.5f));
        if (e3  > 1.5f) ht.add(base_m + 12u, (int32_t)((e3  - 1.5f) * 4096.f + 0.5f));
        if (lse_e > 2.2f) ht.add(base_m + 16u, (int32_t)((lse_e - 2.2f) * 4096.f + 0.5f));

        if (n_hi > 0) {
            int32_t oa_fp[240]; int64_t pref_oa[241]; pref_oa[0] = 0;
            for (int p = 0; p < W; ++p) {
                float zf = (ef[p] > thr_hi) ? fexp_v2(1.25f * (ef[p] - pot)) : 0.f;
                float zr = (er[p] > thr_hi) ? fexp_v2(1.25f * (er[p] - pot)) : 0.f;
                zf_a[p] = zf; zr_a[p] = zr; za[p] = zf + zr;
                pa[p] = (za[p] > 0.f) ? ((zf - zr) / (za[p] + 1e-6f)) : 0.f;
            }
            for (int p = 0; p < W; ++p) {
                if (za[p] > 0.f) {
                    double wz = (double)za[p];
                    for (int k = 1; k <= 3; ++k) wz += (double)gw[k] * (((p - k >= 0) ? (double)za[p - k] : 0.0) + ((p + k < W) ? (double)za[p + k] : 0.0));
                    oa[p] = (float)((double)za[p] / (1.0 + wz));
                    oa_fp[p] = (int32_t)(oa[p] * 16384.f + 0.5f);
                } else { oa[p] = 0.f; oa_fp[p] = 0; }
                pref_oa[p + 1] = pref_oa[p] + oa_fp[p];
            }

            int64_t zo_fp[8] = {0}, tot_fp = pref_oa[W], flk_fp = 0, cpol_fp = 0;
            for (int p = 0; p < W / 2; ++p) {
                int q = W - 1 - p;
                int32_t ip = oa_fp[p], iq = oa_fp[q];
                if (ip > 0 || iq > 0) {
                    float op = oa[p], oq = oa[q];
                    if (fabsf((float)p + 5.5f - 124.f) >= 48.f) flk_fp += (int64_t)ip + (int64_t)iq;
                    cpol_fp += (int64_t)lrintf(op * pa[p] * cent_sign[p] * 16384.f) + (int64_t)lrintf(oq * pa[q] * cent_sign[q] * 16384.f);
                    for (int z = 0; z < 8; ++z) zo_fp[z] += (int64_t)(pz[p][z] * op * 16384.f + 0.5f) + (int64_t)(pz[q][z] * oq * 16384.f + 0.5f);
                }
            }

            int64_t m28_fp = 0, m64_fp = 0, w28_fp[240];
            const int nw28 = W - 28 + 1;
            for (int s0 = 0; s0 < nw28; ++s0) {
                int64_t sw_i = pref_oa[s0 + 28] - pref_oa[s0];
                w28_fp[s0] = sw_i;
                if (sw_i > m28_fp) m28_fp = sw_i;
            }
            int64_t best2_28_fp = m28_fp, pref_mx = 0;
            for (int s0 = 28; s0 < nw28; ++s0) {
                if (w28_fp[s0 - 28] > pref_mx) pref_mx = w28_fp[s0 - 28];
                if (pref_mx + w28_fp[s0] > best2_28_fp) best2_28_fp = pref_mx + w28_fp[s0];
            }
            const int nw64 = W - 64 + 1;
            for (int s0 = 0; s0 < nw64; ++s0) {
                int64_t sw_i = pref_oa[s0 + 64] - pref_oa[s0];
                if (sw_i > m64_fp) m64_fp = sw_i;
            }
            if (out_S15_log1p) {
                int bucket = m % 20;
                for (int w = 0; w < 15; ++w) s15_d[w * 20 + bucket] += (double)w28_fp[15 * w] * (1.0 / 16384.0);
            }
            for (int z = 0; z < 8; ++z) if (zo_fp[z] > 0) ht.add(base_m + (uint32_t)z, (int32_t)zo_fp[z]);
            if (tot_fp > 0) ht.add(base_m + 8u, (int32_t)tot_fp);
            if (m28_fp > 0) ht.add(base_m + 13u, (int32_t)m28_fp);
            if (m64_fp > 0) ht.add(base_m + 14u, (int32_t)m64_fp);
            if (best2_28_fp > m28_fp) ht.add(base_m + 15u, (int32_t)(best2_28_fp - m28_fp));
            if (tot_fp > 12288) ht.add(base_m + 17u, (int32_t)(tot_fp - 12288));
            if (cpol_fp > 0) ht.add(base_m + 21u, (int32_t)cpol_fp);
            else if (cpol_fp < 0) ht.add(base_m + 22u, (int32_t)(-cpol_fp));
            if (flk_fp > 0) ht.add(base_m + 23u, (int32_t)flk_fp);

            int lp[240], nl = 0; float lv[240], lpl[240];
            for (int p = 0; p < W; ++p) {
                float v = oa[p];
                if (v > 0.24f && v >= ((p > 0) ? oa[p - 1] : 0.f) && v >= ((p + 1 < W) ? oa[p + 1] : 0.f)) {
                    lp[nl] = p; lv[nl] = v; lpl[nl] = pa[p]; nl++;
                    float inv_z = 1.f / (za[p] + 1e-6f);
                    evts.push_back({(int16_t)p, (uint16_t)m, v, v * (zf_a[p] * inv_z), v * (zr_a[p] * inv_z)});
                }
            }
            int64_t ctd_fp = 0, tor_fp = 0;
            for (int a = 0; a < nl; ++a) {
                for (int b = a + 1; b < nl; ++b) {
                    int d = lp[b] - lp[a];
                    if (d >= 4 && d <= 10) ctd_fp += (int64_t)(lv[a] * lv[b] * 16384.f + 0.5f);
                    if (d >= 5 && d <= 38) tor_fp += (int64_t)lrintf(lv[a] * lv[b] * lpl[a] * lpl[b] * 16384.f);
                }
            }
            if (ctd_fp > 0) ht.add(base_m + 18u, (int32_t)ctd_fp);
            if (tor_fp > 0) ht.add(base_m + 19u, (int32_t)tor_fp);
            else if (tor_fp < 0) ht.add(base_m + 20u, (int32_t)(-tor_fp));
        }
    }

    if (out_S15_log1p) {
        for (int k = 0; k < 15 * 20; ++k) out_S15_log1p[k] = log1pf(std::max(0.f, (float)s15_d[k]));
    }

    std::sort(evts.begin(), evts.end(), [](const PeakEvt_PW& a, const PeakEvt_PW& b) {
        return (a.p != b.p) ? (a.p < b.p) : (a.m < b.m);
    });
    const int n_evts = (int)evts.size();
    const uint32_t O_PAIR = (uint32_t)M * 24u;
    for (int i = 0; i < n_evts; ++i) {
        const PeakEvt_PW& e1 = evts[i];
        for (int j = i + 1; j < n_evts; ++j) {
            const PeakEvt_PW& e2 = evts[j];
            int d = (int)e2.p - (int)e1.p;
            if (d > 74) break;
            if (d < 1) continue;
            int m1 = e1.m, m2 = e2.m;
            if (m1 > m2) std::swap(m1, m2);
            uint32_t pid = (uint32_t)(m1 * M - (m1 * (m1 - 1)) / 2 + (m2 - m1));
            uint32_t base_p = O_PAIR + pid * 8u;
            float pr = e1.v * e2.v;
            if (d <= 12) {
                ht.add(base_p + 0u, (int32_t)((e1.vp * e2.vm) * 16384.f + 0.5f));
                ht.add(base_p + 1u, (int32_t)((e1.vm * e2.vp) * 16384.f + 0.5f));
                ht.add(base_p + 2u, (int32_t)((e1.vp * e2.vp) * 16384.f + 0.5f) + (int32_t)((e1.vm * e2.vm) * 16384.f + 0.5f));
            } else if (d <= 34) {
                int32_t qv = (int32_t)(pr * 16384.f + 0.5f);
                ht.add(base_p + 3u, qv);
                if (abs(((int)e1.p + (int)e2.p) - (W - 1)) <= 124) ht.add(base_p + 4u, qv);
            } else {
                ht.add(base_p + 5u, (int32_t)(pr * 16384.f + 0.5f));
            }
            if (d >= 6 && d <= 44) {
                if (hcos_pos[d] > 0.f) ht.add(base_p + 6u, (int32_t)(pr * hcos_pos[d] * 16384.f + 0.5f));
                if (hcos_neg[d] > 0.f) ht.add(base_p + 7u, (int32_t)(pr * hcos_neg[d] * 16384.f + 0.5f));
            }
        }
    }
}

extern "C" void pw_eval_lin16_and_s15_cpp(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* lL, const float* lM256, const float* lR, const float* mu_pot, int M,
    const int32_t* remap, const float* feat_scale, int V_raw,
    const float* W16, const float* b16, float* out_H16, float* out_S15
) {
    float pz[240][8], cent_sign[240], hcos_pos[48], hcos_neg[48];
    init_pwm_geom_v2(L - 11, pz, cent_sign, hcos_pos, hcos_neg);
    const float inv16k = 1.f / 16384.f;
    #pragma omp parallel
    {
        SparseAcc_PW ht;
        ht.init(V_raw);
        std::vector<PeakEvt_PW> evts;
        evts.reserve(256);
        std::vector<HashEntryColVal> row_e;
        row_e.reserve(4096);
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            ht.clear_fast();
            row_e.clear();
            emit_pwmpairs_seq_v2(
                seq + (size_t)i * L, rc + (size_t)i * L, L,
                lL, lM256, lR, mu_pot, M, pz, cent_sign, hcos_pos, hcos_neg,
                evts, ht, out_S15 + (size_t)i * 300
            );
            for (uint32_t fid : ht.used) {
                int32_t col = remap[fid];
                if (col >= 0) row_e.push_back({col, log1pf((float)ht.vals[fid] * inv16k) * feat_scale[col]});
            }
            dot_quant16_sorted(row_e, 12.0, W16, b16, out_H16 + (size_t)i * 16);
        }
    }
}

extern "C" void mine_uniform_trinuc_pwms_cpp(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* role_w, int n_roles, const int32_t* seed_c7, const int32_t* seed_role, int K_seeds,
    double* out_fg, double* out_bg_global
) {
    const int W = L - 11;
    std::vector<int32_t> head(16385, 0);
    for (int k = 0; k < K_seeds; ++k) head[seed_c7[k] + 1]++;
    for (int c = 0; c < 16384; ++c) head[c + 1] += head[c];
    std::vector<int32_t> s_id(K_seeds), cur = head;
    for (int k = 0; k < K_seeds; ++k) s_id[cur[seed_c7[k]]++] = k;
    #pragma omp parallel num_threads(4)
    {
        std::vector<double> l_fg((size_t)K_seeds * 640, 0.0);
        double l_bg[64] = {0.0};
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            const float* rw = role_w + (size_t)i * n_roles;
            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = (st ? rc : seq) + (size_t)i * L;
                for (int p = 0; p <= L - 3; ++p) if (s[p] <= 3 && s[p+1] <= 3 && s[p+2] <= 3) l_bg[(s[p]<<4)|(s[p+1]<<2)|s[p+2]] += 1.0;
                for (int p = 0; p < W; ++p) {
                    uint8_t oa = 0;
                    for (int j = 0; j < 12; ++j) oa |= s[p + j];
                    if (oa > 3) continue;
                    uint32_t c7 = (s[p+2]<<12)|(s[p+3]<<10)|(s[p+4]<<8)|(s[p+5]<<6)|(s[p+6]<<4)|(s[p+7]<<2)|s[p+8];
                    int a = head[c7], b = head[c7 + 1];
                    if (a == b) continue;
                    int tr_c[10];
                    for (int j = 0; j < 10; ++j) tr_c[j] = (s[p+j]<<4)|(s[p+j+1]<<2)|s[p+j+2];
                    for (int idx = a; idx < b; ++idx) {
                        int m = s_id[idx];
                        double wf = (double)rw[seed_role[m]];
                        if (wf <= 0.0) continue;
                        double* b_fg = l_fg.data() + (size_t)m * 640;
                        for (int j = 0; j < 10; ++j) b_fg[j * 64 + tr_c[j]] += wf;
                    }
                }
            }
        }
        #pragma omp critical
        {
            for (size_t k = 0; k < (size_t)K_seeds * 640; ++k) out_fg[k] += l_fg[k];
            for (int t = 0; t < 64; ++t) out_bg_global[t] += l_bg[t];
        }
    }
}

extern "C" void pw_build_csr_cpp(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* lL, const float* lM256, const float* lR, const float* mu_pot, int M,
    int mode, int32_t* out_arr, float* out_S15_log1p, const int32_t* remap, const float* feat_scale,
    const int64_t* indptr, int32_t* indices, uint16_t* data_u16, int V_raw
) {
    float pz[240][8], cent_sign[240], hcos_pos[48], hcos_neg[48];
    init_pwm_geom_v2(L - 11, pz, cent_sign, hcos_pos, hcos_neg);
    const float inv16k = 1.f / 16384.f;
    #pragma omp parallel num_threads(4)
    {
        SparseAcc_PW ht;
        ht.init(V_raw);
        std::vector<PeakEvt_PW> evts;
        evts.reserve(256);
        std::vector<int32_t> l_df;
        if (mode == 0) l_df.assign(V_raw, 0);
        std::vector<HashEntryColVal> row_e;
        if (mode == 2) row_e.reserve(4096);
        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            ht.clear_fast();
            float* s15 = (mode == 1 && out_S15_log1p) ? (out_S15_log1p + (size_t)i * 300) : nullptr;
            emit_pwmpairs_seq_v2(seq + (size_t)i * L, rc + (size_t)i * L, L, lL, lM256, lR, mu_pot, M, pz, cent_sign, hcos_pos, hcos_neg, evts, ht, s15);
            if (mode == 0) {
                for (uint32_t fid : ht.used) l_df[fid]++;
            } else if (mode == 1) {
                int cnt = 0;
                for (uint32_t fid : ht.used) if (remap[fid] >= 0) cnt++;
                out_arr[i] = cnt;
            } else {
                row_e.clear();
                double nm2 = 12.0;
                for (uint32_t fid : ht.used) {
                    int32_t col = remap[fid];
                    if (col >= 0) {
                        float v = log1pf((float)ht.vals[fid] * inv16k) * feat_scale[col];
                        row_e.push_back({col, v});
                        nm2 += (double)v * (double)v;
                    }
                }
                std::sort(row_e.begin(), row_e.end(), [](const HashEntryColVal& a, const HashEntryColVal& b) { return a.col < b.col; });
                float inv_n = (float)(1.0 / sqrt(nm2));
                int64_t off = indptr[i];
                for (size_t k = 0; k < row_e.size(); ++k) {
                    indices[off + k] = row_e[k].col;
                    int q = (int)lrintf(row_e[k].val * inv_n * 65535.f);
                    data_u16[off + k] = (uint16_t)std::max(0, std::min(65535, q));
                }
            }
        }
        if (mode == 0) {
            #pragma omp critical
            { for (int k = 0; k < V_raw; ++k) out_arr[k] += l_df[k]; }
        }
    }
}

// ============================================================================
// H. STAGE-4/5 RKHS & DUAL-RESOLUTION SPACED-SEED HOMOLOGY
// ============================================================================
extern "C" void eval_hybrid_arccos_rbf_lap_cpp(
    const float* zb, int D_z,
    const float* dot_main, const float* zn2, const float* cn2, int K_main,
    const float* p_lap, int K_lap, int B,
    int k_ac2, int k_ac1, int k_rb1, int k_rb2,
    float g_rb1, float g_rb2, float g_cau, float g_lap1, float g_lap2,
    float* out_K
) {
    const int K_tot = K_main + K_lap, K_lhalf = K_lap / 2;
    #pragma omp parallel for schedule(static)
    for (int b0 = 0; b0 < B; b0 += 16) {
        const int bt = std::min(16, B - b0);
        for (int bi = 0; bi < bt; ++bi) {
            int b = b0 + bi;
            float x2 = zn2[b], xn = sqrtf(x2 + 1e-8f);
            const float* dm = dot_main + (size_t)b * K_main;
            float* ok = out_K + (size_t)b * K_tot;
            for (int k = 0; k < k_ac2; ++k) {
                float cn = sqrtf(cn2[k] + 1e-8f);
                ok[k] = xn * cn * arccos2_lut_fast(dm[k] / (xn * cn + 1e-6f));
            }
            for (int k = k_ac2; k < k_ac1; ++k) {
                float cn = sqrtf(cn2[k] + 1e-8f);
                ok[k] = xn * cn * arccos1_lut_fast(dm[k] / (xn * cn + 1e-6f));
            }
            for (int k = k_ac1; k < k_rb1; ++k) ok[k] = fexp_v2(-g_rb1 * std::max(0.f, x2 + cn2[k] - 2.f * dm[k]));
            for (int k = k_rb1; k < k_rb2; ++k) ok[k] = fexp_v2(-g_rb2 * std::max(0.f, x2 + cn2[k] - 2.f * dm[k]));
            for (int k = k_rb2; k < K_main; ++k) ok[k] = 1.f / (1.f + g_cau * std::max(0.f, x2 + cn2[k] - 2.f * dm[k]));
        }
        for (int k = 0; k < K_lap; ++k) {
            const float* pk = p_lap + (size_t)k * D_z;
            float gk = (k < K_lhalf) ? g_lap1 : g_lap2;
            for (int bi = 0; bi < bt; ++bi) {
                int b = b0 + bi;
                const float* z_in = zb + (size_t)b * D_z;
                float l1 = 0.f;
                #pragma omp simd reduction(+:l1)
                for (int d = 0; d < D_z; ++d) l1 += fabsf(z_in[d] - pk[d]);
                out_K[(size_t)b * K_tot + K_main + k] = fexp_v2(-gk * l1);
            }
        }
    }
}

extern "C" void build_upper_pairs_cpp(const float* E, int B, int M, float* out_P) {
    const int P = (M * (M + 1)) / 2;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        const float* e = E + (size_t)b * M;
        float* o = out_P + (size_t)b * P;
        int k = 0;
        for (int i = 0; i < M; ++i) {
            float ei = e[i];
            for (int j = i; j < M; ++j) {
                float v = ei * e[j];
                if (v > 18.f) v = 18.f;
                else if (v < -18.f) v = -18.f;
                o[k++] = v;
            }
        }
    }
}

static inline bool is_complex_k_v2(uint32_t code, int k) {
    uint16_t seen = 0; int n_di = 0;
    for (int j = 0; j < k - 1; ++j) {
        uint16_t bit = (uint16_t)(1u << ((code >> (2 * j)) & 15));
        if (!(seen & bit)) { seen |= bit; n_di++; }
    }
    return n_di >= 4;
}

struct HomWideIndex {
    int N_trn, L;
    uint32_t m16_a, m16_b, m16_c, m15_a, m14_a;
    std::vector<int32_t> head, post_idx, w_head, w_post_doc;
    std::vector<float> idf, trn_norm, trn_y4, w_norm;
};

extern "C" void* hom_wide_build_cpp(
    const uint8_t* trn_seq, const uint8_t* trn_rc, int N_trn, int L,
    uint32_t m16_a, uint32_t m16_b, uint32_t m16_c, uint32_t m15_a, uint32_t m14_a,
    const float* trn_y4_in
) {
    const uint32_t NB12 = 16777216u, NB11 = 4194304u, NB10 = 1048576u;
    const uint32_t OFF0 = 0u, OFF1 = NB12, OFF2 = 2u*NB12, OFF3 = 3u*NB12, OFF4 = 4u*NB12, OFF5 = OFF4 + NB11, TOT_B = OFF5 + NB10;

    HomWideIndex* idx = new HomWideIndex();
    idx->N_trn = N_trn; idx->L = L;
    idx->m16_a = m16_a; idx->m16_b = m16_b; idx->m16_c = m16_c; idx->m15_a = m15_a; idx->m14_a = m14_a;
    idx->trn_y4.assign(trn_y4_in, trn_y4_in + (size_t)N_trn * 4);

    std::vector<int32_t> df(TOT_B, 0), w_df(TOT_B, 0);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N_trn; ++i) {
        for (int st = 0; st < 2; ++st) {
            const uint8_t* s = (st ? trn_rc : trn_seq) + (size_t)i * L;
            uint32_t c = 0; int vr = 0;
            for (int p = 0; p < L; ++p) {
                uint8_t b = s[p];
                if (b > 3) { vr = 0; c = 0; continue; }
                c = (c << 2) | b; vr++;
                auto cnt_bk = [&](uint32_t bk, int klen, int spn) {
                    uint32_t msk = (klen == 12) ? 0xFFFFFFu : ((klen == 11) ? 0x3FFFFFu : 0xFFFFFu);
                    if (!is_complex_k_v2(bk & msk, klen)) return;
                    __atomic_fetch_add(&df[bk], 1, __ATOMIC_RELAXED);
                    if (bk < OFF4) {
                        int w_lo = (p > 56) ? ((p - 56 + 47) / 48) : 0;
                        int w_hi = std::min(4, (p - spn + 1) / 48);
                        if (w_hi >= w_lo) __atomic_fetch_add(&w_df[bk], w_hi - w_lo + 1, __ATOMIC_RELAXED);
                    }
                };
                if (vr >= 12) cnt_bk(OFF0 + (c & 0xFFFFFFu), 12, 12);
                if (vr >= 16) { cnt_bk(OFF1 + _pext_u32(c, m16_a), 12, 16); cnt_bk(OFF2 + _pext_u32(c, m16_b), 12, 16); cnt_bk(OFF3 + _pext_u32(c, m16_c), 12, 16); }
                if (vr >= 15) cnt_bk(OFF4 + _pext_u32(c & 0x3FFFFFFFu, m15_a), 11, 15);
                if (vr >= 14) cnt_bk(OFF5 + _pext_u32(c & 0x0FFFFFFFu, m14_a), 10, 14);
            }
        }
    }

    idx->head.assign(TOT_B + 1, 0); idx->w_head.assign(TOT_B + 1, 0); idx->idf.assign(TOT_B, 0.f);
    int max_12 = std::max(22, N_trn / 6800), max_16 = std::max(18, N_trn / 7800), max_15 = std::max(11, N_trn / 13500), max_14 = std::max(7, N_trn / 21000);
    #pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < (int64_t)TOT_B; ++k) {
        int c = df[k];
        int max_c = (k < OFF1) ? max_12 : ((k < OFF4) ? max_16 : ((k < OFF5) ? max_15 : max_14));
        if (c >= 1 && c <= max_c) {
            idx->head[k + 1] = c;
            if (k < OFF4 && w_df[k] <= 22) idx->w_head[k + 1] = w_df[k];
            float sm = (k < OFF1) ? 1.0f : ((k < OFF4) ? 0.94f : ((k < OFF5) ? 0.80f : 0.68f));
            idx->idf[k] = sm * logf((float)N_trn / (float)(c + 2));
        }
    }
    std::vector<int32_t>().swap(df); std::vector<int32_t>().swap(w_df);
    for (uint32_t k = 0; k < TOT_B; ++k) { idx->head[k + 1] += idx->head[k]; idx->w_head[k + 1] += idx->w_head[k]; }
    idx->post_idx.resize(idx->head[TOT_B]); idx->w_post_doc.resize(idx->w_head[TOT_B]);
    std::vector<int32_t> cur = idx->head, w_cur = idx->w_head;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N_trn; ++i) {
        for (int st = 0; st < 2; ++st) {
            const uint8_t* s = (st ? trn_rc : trn_seq) + (size_t)i * L;
            uint32_t c = 0; int vr = 0;
            for (int p = 0; p < L; ++p) {
                uint8_t b = s[p];
                if (b > 3) { vr = 0; c = 0; continue; }
                c = (c << 2) | b; vr++;
                auto add_p = [&](uint32_t bk, int spn) {
                    if (idx->idf[bk] <= 0.f) return;
                    idx->post_idx[__atomic_fetch_add(&cur[bk], 1, __ATOMIC_RELAXED)] = i;
                    if (idx->w_head[bk + 1] > idx->w_head[bk]) {
                        int w_lo = (p > 56) ? ((p - 56 + 47) / 48) : 0;
                        int w_hi = std::min(4, (p - spn + 1) / 48);
                        int nw = w_hi - w_lo + 1;
                        if (nw > 0) {
                            int32_t wp = __atomic_fetch_add(&w_cur[bk], nw, __ATOMIC_RELAXED);
                            for (int w = w_lo; w <= w_hi; ++w) idx->w_post_doc[wp++] = i * 5 + (st ? (4 - w) : w);
                        }
                    }
                };
                if (vr >= 12) add_p(OFF0 + (c & 0xFFFFFFu), 12);
                if (vr >= 16) { add_p(OFF1 + _pext_u32(c, m16_a), 16); add_p(OFF2 + _pext_u32(c, m16_b), 16); add_p(OFF3 + _pext_u32(c, m16_c), 16); }
                if (vr >= 15) add_p(OFF4 + _pext_u32(c & 0x3FFFFFFFu, m15_a), 15);
                if (vr >= 14) add_p(OFF5 + _pext_u32(c & 0x0FFFFFFFu, m14_a), 14);
            }
        }
    }
    std::vector<int32_t>().swap(cur); std::vector<int32_t>().swap(w_cur);

    idx->trn_norm.assign(N_trn, 1.f); idx->w_norm.assign((size_t)N_trn * 5, 1.f);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N_trn; ++i) {
        float nm2 = 48.f, wn2[5] = {16.f, 16.f, 16.f, 16.f, 16.f};
        for (int st = 0; st < 2; ++st) {
            const uint8_t* s = (st ? trn_rc : trn_seq) + (size_t)i * L;
            uint32_t c = 0; int vr = 0;
            for (int p = 0; p < L; ++p) {
                uint8_t b = s[p];
                if (b > 3) { vr = 0; c = 0; continue; }
                c = (c << 2) | b; vr++;
                auto acc_n = [&](uint32_t bk, int spn) {
                    float w = idx->idf[bk];
                    if (w <= 0.f) return;
                    float w2 = w * w; nm2 += w2;
                    if (idx->w_head[bk + 1] > idx->w_head[bk]) {
                        int w_lo = (p > 56) ? ((p - 56 + 47) / 48) : 0;
                        int w_hi = std::min(4, (p - spn + 1) / 48);
                        for (int wi = w_lo; wi <= w_hi; ++wi) wn2[st ? (4 - wi) : wi] += w2;
                    }
                };
                if (vr >= 12) acc_n(OFF0 + (c & 0xFFFFFFu), 12);
                if (vr >= 16) { acc_n(OFF1 + _pext_u32(c, m16_a), 16); acc_n(OFF2 + _pext_u32(c, m16_b), 16); acc_n(OFF3 + _pext_u32(c, m16_c), 16); }
                if (vr >= 15) acc_n(OFF4 + _pext_u32(c & 0x3FFFFFFFu, m15_a), 15);
                if (vr >= 14) acc_n(OFF5 + _pext_u32(c & 0x0FFFFFFFu, m14_a), 14);
            }
        }
        idx->trn_norm[i] = sqrtf(nm2);
        for (int w = 0; w < 5; ++w) idx->w_norm[(size_t)i * 5 + w] = sqrtf(wn2[w]);
    }
    return (void*)idx;
}

extern "C" void hom_wide_query_cpp(
    void* handle, const uint8_t* qry_seq, const uint8_t* qry_rc, int N_qry, float* qry_out
) {
    const HomWideIndex* idx = (const HomWideIndex*)handle;
    const int N_trn = idx->N_trn, L = idx->L, N_wdoc = N_trn * 5;
    const uint32_t NB12 = 16777216u, NB11 = 4194304u;
    const uint32_t OFF0 = 0u, OFF1 = NB12, OFF2 = 2u*NB12, OFF3 = 3u*NB12, OFF4 = 4u*NB12, OFF5 = OFF4 + NB11;
    const uint32_t m16_a = idx->m16_a, m16_b = idx->m16_b, m16_c = idx->m16_c, m15_a = idx->m15_a, m14_a = idx->m14_a;
    struct Pair { float sim; int32_t j; };

    #pragma omp parallel
    {
        std::vector<uint32_t> acc(N_trn, 0u), w_acc(N_wdoc, 0u);
        std::vector<int32_t> touched, w_touched;
        touched.reserve(8192); w_touched.reserve(8192);
        constexpr double SCALE_Q = 1024.0, INV_SCALE_Q = 1.0 / 1024.0;
        auto pair_cmp = [](const Pair& a, const Pair& b) { return (a.sim != b.sim) ? (a.sim > b.sim) : (a.j < b.j); };

        #pragma omp for schedule(dynamic, 64)
        for (int q = 0; q < N_qry; ++q) {
            float* out = qry_out + (size_t)q * 36;
            memset(out, 0, sizeof(float) * 36);
            touched.clear();
            uint32_t q_nm2_u = (uint32_t)(48.0 * SCALE_Q), qw_nm2_u[5];
            std::vector<uint32_t> win_bks[5];
            for (int w = 0; w < 5; ++w) { qw_nm2_u[w] = (uint32_t)(16.0 * SCALE_Q); win_bks[w].reserve(160); }

            auto hit_bk = [&](uint32_t bk, int p, int spn, int st) {
                float idf_v = idx->idf[bk];
                if (idf_v <= 0.f) return;
                uint32_t w2u = (uint32_t)lrint((double)idf_v * (double)idf_v * SCALE_Q);
                if (w2u == 0u) return;
                q_nm2_u += w2u;
                for (int32_t pos = idx->head[bk]; pos < idx->head[bk + 1]; ++pos) {
                    int32_t j = idx->post_idx[pos];
                    if (acc[j] == 0u) touched.push_back(j);
                    acc[j] += w2u;
                }
                if (idx->w_head[bk + 1] > idx->w_head[bk]) {
                    int w_lo = (p > 56) ? ((p - 56 + 47) / 48) : 0;
                    int w_hi = std::min(4, (p - spn + 1) / 48);
                    for (int wi = w_lo; wi <= w_hi; ++wi) {
                        int wo = st ? (4 - wi) : wi;
                        qw_nm2_u[wo] += w2u;
                        win_bks[wo].push_back(bk);
                    }
                }
            };

            for (int st = 0; st < 2; ++st) {
                const uint8_t* s = (st ? qry_rc : qry_seq) + (size_t)q * L;
                uint32_t c = 0; int vr = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = s[p];
                    if (b > 3) { vr = 0; c = 0; continue; }
                    c = (c << 2) | b; vr++;
                    if (vr >= 12) hit_bk(OFF0 + (c & 0xFFFFFFu), p, 12, st);
                    if (vr >= 16) { hit_bk(OFF1 + _pext_u32(c, m16_a), p, 16, st); hit_bk(OFF2 + _pext_u32(c, m16_b), p, 16, st); hit_bk(OFF3 + _pext_u32(c, m16_c), p, 16, st); }
                    if (vr >= 15) hit_bk(OFF4 + _pext_u32(c & 0x3FFFFFFFu, m15_a), p, 15, st);
                    if (vr >= 14) hit_bk(OFF5 + _pext_u32(c & 0x0FFFFFFFu, m14_a), p, 14, st);
                }
            }

            double inv_qn = INV_SCALE_Q / sqrt((double)q_nm2_u * INV_SCALE_Q);
            std::vector<Pair> cand;
            cand.reserve(touched.size());
            for (int32_t j : touched) {
                float sim = (float)(((double)acc[j] * inv_qn) / (double)idx->trn_norm[j]);
                acc[j] = 0u;
                if (sim > 0.024f) cand.push_back({sim, j});
            }
            if (!cand.empty()) {
                int kk = std::min((int)cand.size(), 56);
                std::partial_sort(cand.begin(), cand.begin() + kk, cand.end(), pair_cmp);
                cand.resize(kk);
                float mx1 = cand[0].sim, mx2 = (kk >= 2) ? cand[1].sim : 0.f;
                double sw1 = 0.0, sw2 = 0.0, sw3 = 0.0;
                double y1[4] = {0}, y2[4] = {0}, y3[4] = {0};
                for (const auto& pr : cand) {
                    double w1 = (double)pr.sim * (double)pr.sim;
                    double w2 = (double)fexp_v2(10.f * (pr.sim - mx1)) * w1;
                    double w3 = (double)fexp_v2(22.f * (pr.sim - mx1)) * (w1 * pr.sim);
                    sw1 += w1; sw2 += w2; sw3 += w3;
                    const float* ty = idx->trn_y4.data() + (size_t)pr.j * 4;
                    for (int c = 0; c < 4; ++c) { y1[c] += w1 * ty[c]; y2[c] += w2 * ty[c]; y3[c] += w3 * ty[c]; }
                }
                for (int c = 0; c < 4; ++c) {
                    out[c] = (float)(y1[c] / (sw1 + 0.05)); out[4 + c] = (float)(y2[c] / (sw2 + 0.03)); out[8 + c] = (float)(y3[c] / (sw3 + 0.02));
                }
                out[12] = mx1; out[13] = mx2;
                out[14] = (float)log1p(sw1); out[15] = (float)log1p(sw2); out[16] = (float)log1p(sw3);
                out[17] = log1pf((float)cand.size());
            }

            double win_pred[5][4] = {{0}}, win_sim[5] = {0}, win_sw[5] = {0};
            for (int wo = 0; wo < 5; ++wo) {
                w_touched.clear();
                for (uint32_t bk : win_bks[wo]) {
                    uint32_t w2u = (uint32_t)lrint((double)idx->idf[bk] * (double)idx->idf[bk] * SCALE_Q);
                    for (int32_t pos = idx->w_head[bk]; pos < idx->w_head[bk + 1]; ++pos) {
                        int32_t doc = idx->w_post_doc[pos];
                        if (w_acc[doc] == 0u) w_touched.push_back(doc);
                        w_acc[doc] += w2u;
                    }
                }
                double inv_wqn = INV_SCALE_Q / sqrt((double)qw_nm2_u[wo] * INV_SCALE_Q);
                std::vector<Pair> wcand;
                wcand.reserve(w_touched.size());
                for (int32_t doc : w_touched) {
                    float sim = (float)(((double)w_acc[doc] * inv_wqn) / (double)idx->w_norm[doc]);
                    w_acc[doc] = 0u;
                    if (sim > 0.045f) wcand.push_back({sim, doc});
                }
                if (!wcand.empty()) {
                    int kk = std::min((int)wcand.size(), 40);
                    std::partial_sort(wcand.begin(), wcand.begin() + kk, wcand.end(), pair_cmp);
                    wcand.resize(kk);
                    float mx = wcand[0].sim;
                    win_sim[wo] = (double)mx;
                    double sw = 0.0;
                    for (const auto& pr : wcand) {
                        double wt = (double)fexp_v2(13.f * (pr.sim - mx)) * ((double)pr.sim * (double)pr.sim);
                        sw += wt;
                        const float* wy = idx->trn_y4.data() + (size_t)(pr.j / 5) * 4;
                        for (int c = 0; c < 4; ++c) win_pred[wo][c] += wt * (double)wy[c];
                    }
                    win_sw[wo] = sw;
                    for (int c = 0; c < 4; ++c) win_pred[wo][c] /= (sw + 0.04);
                }
            }
            double mx_ws = 0.0;
            for (int w = 0; w < 5; ++w) if (win_sim[w] > mx_ws) mx_ws = win_sim[w];
            double ew[5];
            for (int w = 0; w < 5; ++w) ew[w] = (win_sim[w] > 0.0) ? (double)fexp_v2(15.f * (float)(win_sim[w] - mx_ws)) * win_sim[w] : 0.0;
            double sew = (ew[0] + ew[4]) + (ew[1] + ew[3]) + ew[2] + 1e-4;
            double ssw = (win_sim[0] + win_sim[4]) + (win_sim[1] + win_sim[3]) + win_sim[2] + 1e-4;
            for (int c = 0; c < 4; ++c) {
                double p_uni = (win_pred[0][c] + win_pred[4][c]) + (win_pred[1][c] + win_pred[3][c]) + win_pred[2][c];
                double p_sim = (win_sim[0]*win_pred[0][c] + win_sim[4]*win_pred[4][c]) + (win_sim[1]*win_pred[1][c] + win_sim[3]*win_pred[3][c]) + win_sim[2]*win_pred[2][c];
                double p_top = (ew[0]*win_pred[0][c] + ew[4]*win_pred[4][c]) + (ew[1]*win_pred[1][c] + ew[3]*win_pred[3][c]) + ew[2]*win_pred[2][c];
                out[18 + c] = (float)(p_uni * 0.20); out[22 + c] = (float)(p_sim / ssw); out[26 + c] = (float)(p_top / sew);
            }
            out[30] = (float)mx_ws; out[31] = (float)ssw;
            out[32] = (float)std::max(win_sim[0], win_sim[4]);
            out[33] = (float)std::max(win_sim[1], win_sim[3]);
            out[34] = (float)win_sim[2];
            out[35] = (float)log1p((win_sw[0] + win_sw[4]) + (win_sw[1] + win_sw[3]) + win_sw[2]);
        }
    }
}

extern "C" void hom_wide_free_cpp(void* handle) {
    if (handle) delete (HomWideIndex*)handle;
}
"""


def compile_hl_v2_lib():
    so_path = os.path.join(CACHE_DIR, "libhl_v2_core6.so")
    cpp_path = os.path.join(CACHE_DIR, "hl_v2_core6.cpp")
    need_build = True
    if os.path.exists(so_path) and os.path.exists(cpp_path):
        with open(cpp_path, "r") as f:
            if f.read() == CPP_HL_V2:
                need_build = False
    if need_build:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(cpp_path, "w") as f:
            f.write(CPP_HL_V2)
        sp.check_call([
            "g++", "-O3", "-march=native", "-mbmi2", "-fopenmp",
            "-shared", "-fPIC", cpp_path, "-o", so_path,
        ])
    lib = ct.CDLL(so_path)
    lib.hom_wide_build_cpp.restype = ct.c_void_p
    lib.hom_wide_build_cpp.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int,
        ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint32,
        ct.c_void_p,
    ]
    lib.hom_wide_query_cpp.restype = None
    lib.hom_wide_query_cpp.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
    lib.hom_wide_free_cpp.restype = None
    lib.hom_wide_free_cpp.argtypes = [ct.c_void_p]
    return lib


class _HomWideHandle:
    def __init__(self, lib, raw_ptr):
        self.lib = lib
        self.handle = ct.c_void_p(raw_ptr)

    def __del__(self):
        if getattr(self, "handle", None) and self.handle.value:
            self.lib.hom_wide_free_cpp(self.handle)
            self.handle = ct.c_void_p(0)


def _v2_fast_savez(path, **arrays):
    with _zipfile.ZipFile(path, mode="w", compression=_zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for k, v in arrays.items():
            va = np.asarray(v)
            if va.ndim > 0:
                va = np.ascontiguousarray(va)
            with zf.open(f"{k}.npy", mode="w", force_zip64=True) as fp:
                np.lib.format.write_array(fp, va)


def _v2_quantize_rows_i8(W_f32, keep_frac=1.0, weight_vec=None):
    W = np.asarray(W_f32, dtype=np.float32)
    rmax = np.abs(W).max(axis=1)
    if keep_frac < 0.9999:
        imp = rmax * weight_vec if weight_vec is not None else rmax
        thr = float(np.quantile(imp, 1.0 - keep_frac))
        W = W.copy()
        W[imp < thr] = 0.0
        rmax = np.abs(W).max(axis=1)
    sc = (rmax / 127.0).astype(np.float16)
    sc32 = np.maximum(sc.astype(np.float32), 1e-12)
    q8 = np.clip(np.rint(W / sc32[:, None]), -127, 127).astype(np.int8)
    q8[sc == 0] = 0
    return sc, q8


def _v2_dequantize_rows_i8(sc_f16, q8_i8):
    return np.ascontiguousarray(q8_i8.astype(np.float32) * sc_f16.astype(np.float32)[:, None], dtype=np.float32)


def _v2_pack_active_mask(remap, V_raw):
    return np.packbits((remap[:V_raw] >= 0).astype(np.uint8)), np.int32(V_raw)


def _v2_unpack_active_mask(pack_mask, V_raw):
    v_n = int(np.asarray(V_raw).item())
    keep = np.unpackbits(pack_mask)[:v_n].astype(bool)
    remap = np.full(v_n, -1, dtype=np.int32)
    remap[keep] = np.arange(int(keep.sum()), dtype=np.int32)
    return np.ascontiguousarray(remap, np.int32)


def _v2_canon_map_vec(k, filter_low_di=False):
    n = 1 << (2 * k)
    codes = np.arange(n, dtype=np.uint32)
    rc = np.zeros(n, dtype=np.uint32)
    tmp = codes.copy()
    for _ in range(k):
        rc = (rc << np.uint32(2)) | (np.uint32(3) - (tmp & np.uint32(3)))
        tmp >>= np.uint32(2)
    can = np.minimum(codes, rc)
    valid = np.ones(n, dtype=bool)
    if filter_low_di:
        seen = np.zeros(n, dtype=np.uint16)
        for j in range(k - 1):
            d2 = (codes >> np.uint32(2 * j)) & np.uint32(15)
            seen |= (np.uint16(1) << d2.astype(np.uint16))
        x = seen.astype(np.uint32)
        x = x - ((x >> 1) & 0x5555)
        x = (x & 0x3333) + ((x >> 2) & 0x3333)
        n_di = (((x + (x >> 4)) & 0x0F0F) * 0x0101 >> 8) & 0xFF
        valid = (n_di >= 3)
    uniq = np.unique(can[valid])
    lut = np.full(n, -1, dtype=np.int32)
    lut[valid] = np.searchsorted(uniq, can[valid]).astype(np.int32)
    return np.ascontiguousarray(lut, np.int32), len(uniq)


def _v2_build_pext32_masks(pats):
    pext = np.zeros(len(pats), dtype=np.uint32)
    spn = np.zeros(len(pats), dtype=np.int32)
    for m, pat in enumerate(pats):
        S = len(pat)
        spn[m] = S
        pm = 0
        for j, ch in enumerate(pat):
            if ch == "X":
                pm |= (3 << (2 * (S - 1 - j)))
        pext[m] = np.uint32(pm)
    return np.ascontiguousarray(pext, np.uint32), np.ascontiguousarray(spn, np.int32)


def _v2_build_pext64_masks(pats, expect_palindrome=True):
    pext = np.zeros(len(pats), dtype=np.uint64)
    spn = np.zeros(len(pats), dtype=np.int32)
    for m, pat in enumerate(pats):
        S = len(pat)
        if expect_palindrome:
            assert pat == pat[::-1]
        else:
            assert pat != pat[::-1]
        spn[m] = S
        pm = np.uint64(0)
        for j, ch in enumerate(pat):
            if ch == "X":
                pm |= (np.uint64(3) << np.uint64(2 * (S - 1 - j)))
        pext[m] = pm
    return np.ascontiguousarray(pext, np.uint64), np.ascontiguousarray(spn, np.int32)


def _v2_pool_fe15(Un_3d):
    fe = Un_3d[:, :, 256:320]
    out15 = np.empty((len(fe), 15, 64), np.float32)
    for m_i in range(15):
        c = 2 * m_i
        out15[:, m_i, :] = (
            0.32 * fe[:, c, :]
            + 0.22 * (fe[:, max(0, c - 1), :] + fe[:, min(28, c + 1), :])
            + 0.12 * (fe[:, max(0, c - 2), :] + fe[:, min(28, c + 2), :])
        )
    return out15


def _v2_build_hom36_meta(p_par, hm36):
    p_c = np.clip(p_par, np.float32(-3.5), np.float32(6.5))
    sd, sh = p_c[:, 0:1], p_c[:, 1:2]
    s_whole = hm36[:, 12:13]
    s_win = hm36[:, 30:31]
    s_flk = hm36[:, 32:33]
    gw1 = np.maximum(np.float32(0.0), s_whole - np.float32(0.05))
    gw2 = np.maximum(np.float32(0.0), s_whole - np.float32(0.13))
    gw3 = np.maximum(np.float32(0.0), s_whole - np.float32(0.24))
    gs1 = np.maximum(np.float32(0.0), s_win - np.float32(0.08))
    gs2 = np.maximum(np.float32(0.0), s_win - np.float32(0.18))
    gs3 = np.maximum(np.float32(0.0), s_win - np.float32(0.30))
    gfl = np.maximum(np.float32(0.0), s_flk - np.float32(0.10))
    return np.hstack([
        hm36,
        gw1 * hm36[:, :12], gw2 * hm36[:, :12], gw3 * hm36[:, :12],
        gs1 * hm36[:, 18:30], gs2 * hm36[:, 18:30], gs3 * hm36[:, 18:30],
        gfl * hm36[:, 18:30],
        gw1 * p_c, gw2 * p_c, gs1 * p_c, gs2 * p_c, gfl * p_c,
        gw1 * (sd - sh), gs1 * (sd - sh),
    ]).astype(np.float32)


def load_checkpoint(checkpoint_dir):
    s4_path = os.path.join(checkpoint_dir, "hl_v2_stage4.npz")
    if not os.path.exists(s4_path):
        return load_checkpoint_v1(checkpoint_dir)

    lib_v1 = compile_hl_lib()
    lib_v2 = compile_hl_v2_lib()

    param_shards = [
        "hl_v2_base.npz", "hl_v2_eng_k.npz", "hl_v2_eng_j.npz",
        "hl_v2_eng_f.npz", "hl_v2_eng_b.npz", "hl_v2_eng_g.npz", "hl_v2_stage4.npz",
    ]
    hom_path = os.path.join(checkpoint_dir, "hl_v2_homology.npz")
    p_mib = sum(os.path.getsize(os.path.join(checkpoint_dir, fn)) for fn in param_shards) / (1024.0 * 1024.0)
    f_mib = p_mib + os.path.getsize(hom_path) / (1024.0 * 1024.0)

    cb = {k: v for k, v in np.load(os.path.join(checkpoint_dir, "hl_v2_base.npz")).items()}
    ck = {k: v for k, v in np.load(os.path.join(checkpoint_dir, "hl_v2_eng_k.npz")).items()}
    cj = {k: v for k, v in np.load(os.path.join(checkpoint_dir, "hl_v2_eng_j.npz")).items()}
    cf = {k: v for k, v in np.load(os.path.join(checkpoint_dir, "hl_v2_eng_f.npz")).items()}
    cbp = {k: v for k, v in np.load(os.path.join(checkpoint_dir, "hl_v2_eng_b.npz")).items()}
    cg = {k: v for k, v in np.load(os.path.join(checkpoint_dir, "hl_v2_eng_g.npz")).items()}
    cs4 = {k: v for k, v in np.load(s4_path).items()}
    ch = {k: v for k, v in np.load(hom_path).items()}

    # 1. HL v1 7-view base static maps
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
    lL1 = np.ascontiguousarray(cb["e1_lL"], np.float32)
    lM1 = np.ascontiguousarray(cb["e1_lM256"], np.float32)
    lR1 = np.ascontiguousarray(cb["e1_lR"], np.float32)
    rl1 = np.ascontiguousarray(cb["e1_roles"], np.int32)
    idx48 = cb["e2_idx48"]
    C_win = cb["e3_C_win"].astype(np.float32)
    c_unit = C_win / (np.linalg.norm(C_win, axis=1, keepdims=True) + np.float32(1e-6))

    # 2. Shared canonical k-mer maps (k=3..11) and 256 Wide PWMs
    c3, _ = _v2_canon_map_vec(3); c4, _ = _v2_canon_map_vec(4); c5, _ = _v2_canon_map_vec(5)
    c6, _ = _v2_canon_map_vec(6); c7, _ = _v2_canon_map_vec(7); c8, _ = _v2_canon_map_vec(8)
    c9, _ = _v2_canon_map_vec(9); c10, _ = _v2_canon_map_vec(10, True); c11, _ = _v2_canon_map_vec(11, True)
    lL_256 = np.ascontiguousarray(cg["lL_256"].astype(np.float32))
    lM_256 = np.ascontiguousarray(cg["lM_256"].astype(np.float32))
    lR_256 = np.ascontiguousarray(cg["lR_256"].astype(np.float32))
    mu_pot_256 = np.ascontiguousarray(cg["mu_pot_256"], np.float32)

    # 3. Engine K unpacked tables
    mk_m6, mk_s6 = _v2_build_pext64_masks(["XXX.XXX", "XXX..XXX", "XXX...XXX", "XXX.....XXX", "XX..XX..XX", "X.XXXX.X"], True)
    mk_m7, mk_s7 = _v2_build_pext64_masks(["XXX.X.XXX", "XXX..X..XXX", "XX.XXX.XX", "XX..XXX..XX", "XX...XXX...XX"], True)
    mk_m8, mk_s8 = _v2_build_pext64_masks(["XXXX.XXXX", "XXXX..XXXX", "XXXX....XXXX", "XXXX......XXXX", "XXXX.........XXXX", "XXX..XX..XXX", "XX..XXXX..XX"], True)
    mk_remap = _v2_unpack_active_mask(ck["pack_mask"], ck["V_raw"])
    mk_fs = np.ascontiguousarray(ck["feat_scale"].astype(np.float32))
    mk_W16 = _v2_dequantize_rows_i8(ck["w_sc16"], ck["w_q16"])
    mk_W8 = np.ascontiguousarray(mk_W16[:, :8], np.float32)
    C45 = ck["C45"].astype(np.float32)
    C19 = ck["C19"].astype(np.float32)

    # 4. Engine J unpacked tables
    hj_m6s, hj_s6s = _v2_build_pext64_masks(["XXX.XXX", "XXX..XXX", "XXX...XXX", "XXX.....XXX"], True)
    hj_m6a, hj_s6a = _v2_build_pext64_masks(["XXXXX.X", "XXXX.XX", "XXXX..XX", "XXX.X.XX"], False)
    hj_m7s, hj_s7s = _v2_build_pext64_masks(["XXX.X.XXX", "XX..XXX..XX"], True)
    hj_m7a, hj_s7a = _v2_build_pext64_masks(["XXXXXX.X", "XXXXX.XX", "XXXX.XXX", "XXXXX..XX", "XXXX..XXX", "XXXX.X.XX"], False)
    hj_m8s, hj_s8s = _v2_build_pext64_masks([
        "XXXX...XXXX", "XXXX.....XXXX", "XXXX........XXXX", "XXXX..........XXXX", "XXXX.............XXXX",
        "XXXX................XXXX", "XXXX..................XXXX", "XXXX....................XXXX", "XXXX.......................XXXX", "XXX.X.........X.XXX",
    ], True)
    hj_m8a, hj_s8a = _v2_build_pext64_masks([
        "XXXXX....XXX", "XXXXX........XXX", "XXXXX.............XXX", "XXXXX................XXX", "XXXXX...................XXX", "XXXXX......................XXX",
    ], False)
    hj_remap = _v2_unpack_active_mask(cj["pack_mask"], cj["V_raw"])
    hj_fs = np.ascontiguousarray(cj["feat_scale"].astype(np.float32))
    hj_W16 = _v2_dequantize_rows_i8(cj["w_sc16"], cj["w_q16"])
    hj_W8 = np.ascontiguousarray(hj_W16[:, :8], np.float32)
    C2_j = cj["C2"].astype(np.float32)

    # 5. Engine F unpacked tables
    mg_p6, mg_s6 = _v2_build_pext32_masks(["XXX.XXX", "XXX..XXX", "XXX....XXX", "XX..XX..XX"])
    mg_p7, mg_s7 = _v2_build_pext32_masks(["XXX.X.XXX", "XXX..X..XXX", "XX.XXX.XX", "XX..XXX..XX"])
    mg_p8, mg_s8 = _v2_build_pext32_masks(["XXXX.XXXX", "XXXX..XXXX", "XXXX....XXXX", "XXXX......XXXX", "XXX..XX..XXX", "XX..XXXX..XX"])
    mg_remap = _v2_unpack_active_mask(cf["pack_mask"], cf["V_raw"])
    mg_fs = np.ascontiguousarray(cf["feat_scale"].astype(np.float32))
    mg_W16 = _v2_dequantize_rows_i8(cf["w_sc16"], cf["w_q16"])
    mg_W8 = np.ascontiguousarray(mg_W16[:, :8], np.float32)
    Cf2 = cf["C_f2"].astype(np.float32)

    # 6. Engine B unpacked mismatch-diffused tables (0 stored sequences)
    bp_tabs = {}
    for k_len in (6, 7, 8, 9, 10, 11):
        cm_k, _ = _v2_canon_map_vec(k_len, filter_low_di=False)
        bp_tabs[k_len] = np.ascontiguousarray(_v2_dequantize_rows_i8(cbp[f"tab{k_len}_sc"], cbp[f"tab{k_len}_q8"])[cm_k], np.float32)
    C_meso = cbp["C_meso"].astype(np.float32)
    C4_bp = cbp["C4"].astype(np.float32)

    # 7. Engine G unpacked tables
    pw_remap = _v2_unpack_active_mask(cg["pack_mask"], cg["V_raw"])
    pw_fs = np.ascontiguousarray(cg["feat_scale"].astype(np.float32))
    pw_W16 = _v2_dequantize_rows_i8(cg["w_sc16"], cg["w_q16"])
    Cg2 = cg["C_g2"].astype(np.float32)

    # 8. Stage 4+5 RKHS prototype preparation
    def prep_s4(P_f16, pr_f16, g_vec, W_f16, b_f32, K_main, K_lap):
        pr = pr_f16.astype(np.float32)
        return {
            "Pz": P_f16.astype(np.float32),
            "Pm_T": np.ascontiguousarray(pr[:K_main].T, np.float32),
            "cn2": np.ascontiguousarray((pr[:K_main] ** 2).sum(1), np.float32),
            "Plap": np.ascontiguousarray(pr[K_main:], np.float32),
            "g": g_vec.astype(np.float32),
            "W": W_f16.astype(np.float32),
            "b": b_f32.astype(np.float32),
            "K_main": K_main, "K_lap": K_lap,
            "k_ac2": (K_main * 3) // 8, "k_ac1": (K_main * 4) // 8,
            "k_rb1": (K_main * 6) // 8, "k_rb2": (K_main * 7) // 8,
        }

    # 9. Build 6-Seed Dual-Resolution Homology Index
    s_trn, r_trn = unpack_nibbles(ch["seq_nibbles"], L=249)
    ty4 = np.ascontiguousarray(ch["ty4_f16"], np.float32)
    raw_hom = lib_v2.hom_wide_build_cpp(
        _ptr(s_trn), _ptr(r_trn), len(s_trn), 249,
        ct.c_uint32(pext_mask_from_str("XXX.X.XXXX.X.XXX")),
        ct.c_uint32(pext_mask_from_str("XX.XX.XXXX.XX.XX")),
        ct.c_uint32(pext_mask_from_str("XXX..XXXXXX..XXX")),
        ct.c_uint32(pext_mask_from_str("XXX.XX.X.XX.XXX")),
        ct.c_uint32(pext_mask_from_str("XXX..XXXX..XXX")),
        _ptr(ty4),
    )

    return {
        "version": "v2",
        "lib_v1": lib_v1,
        "lib_v2": lib_v2,
        "parametric_mib": p_mib,
        "full_mib": f_mib,
        # Base v1
        "cb": cb, "at5": at5, "m4": m4, "m5": m5, "n5": n5, "m6": m6, "n6": n6,
        "lL1": lL1, "lM1": lM1, "lR1": lR1, "rl1": rl1, "M1": len(rl1),
        "lL48": np.ascontiguousarray(lL1[idx48]), "lM48": np.ascontiguousarray(lM1[idx48]),
        "lR48": np.ascontiguousarray(lR1[idx48]), "rl48": np.ascontiguousarray(rl1[idx48]),
        "e1_s6z": lmp(n6, cb["e1_t6z"], m6), "e1_k6z": len(cb["e1_t6z"]),
        "e1_s7": lmp(n7, cb["e1_t7"], m7), "e1_k7": len(cb["e1_t7"]),
        "e1_s8": lmp(n8, cb["e1_t8"], m8), "e1_k8": len(cb["e1_t8"]),
        "e1_sg": lmp(ngc, cb["e1_tgk"], mg),
        "pext126": pext126, "span126": span126,
        "e2_s7": unpack_sparse_lut(cb["e2_s7_n"], cb["e2_s7_i"], cb["e2_s7_v"]),
        "e2_s8": unpack_sparse_lut(cb["e2_s8_n"], cb["e2_s8_i"], cb["e2_s8_v"]),
        "e2_s9": unpack_sparse_lut(cb["e2_s9_n"], cb["e2_s9_i"], cb["e2_s9_v"]),
        "e2_sg": unpack_sparse_lut(cb["e2_sg_n"], cb["e2_sg_i"], cb["e2_sg_v"]),
        "C_win_416_T": np.ascontiguousarray(C_win[:416].T, np.float32),
        "c_n2_1d": np.ascontiguousarray((C_win[:416] ** 2).sum(1), np.float32),
        "c_unit_T": np.ascontiguousarray(c_unit[416:].T, np.float32),
        "sel_pair_arr": np.ascontiguousarray([*range(20), 64, 66, 68, 69, 70, 71, 72, 78], dtype=np.int32),
        "F15": F15, "pext32": pext32, "span32": span32,
        "e6_sg8": unpack_sparse_lut(cb["e6_sg8_n"], cb["e6_sg8_i"], cb["e6_sg8_v"]),
        "e6_s10": unpack_sparse_lut(cb["e6_s10_n"], cb["e6_s10_i"], cb["e6_s10_v"]),
        "m7_9a": m7_9a, "tri_rep_cls": tri_rep_cls,
        # Shared v2 maps
        "c3": c3, "c4": c4, "c5": c5, "c6": c6, "c7": c7, "c8": c8, "c9": c9, "c10": c10, "c11": c11,
        "lL_256": lL_256, "lM_256": lM_256, "lR_256": lR_256, "mu_pot_256": mu_pot_256,
        # Engine K
        "ck": ck, "mk_m6": mk_m6, "mk_s6": mk_s6, "mk_m7": mk_m7, "mk_s7": mk_s7, "mk_m8": mk_m8, "mk_s8": mk_s8,
        "mk_remap": mk_remap, "mk_fs": mk_fs, "mk_W16": mk_W16, "mk_W8": mk_W8,
        "C45_ET": np.ascontiguousarray(C45[:, :38].T, np.float32), "C45_OT": np.ascontiguousarray(C45[:, 38:].T, np.float32), "c45_n2": np.ascontiguousarray((C45 ** 2).sum(1), np.float32),
        "C19_ET": np.ascontiguousarray(C19[:, :52].T, np.float32), "C19_OT": np.ascontiguousarray(C19[:, 52:].T, np.float32), "c19_n2": np.ascontiguousarray((C19 ** 2).sum(1), np.float32),
        # Engine J
        "cj": cj, "hj_m6s": hj_m6s, "hj_s6s": hj_s6s, "hj_m6a": hj_m6a, "hj_s6a": hj_s6a,
        "hj_m7s": hj_m7s, "hj_s7s": hj_s7s, "hj_m7a": hj_m7a, "hj_s7a": hj_s7a,
        "hj_m8s": hj_m8s, "hj_s8s": hj_s8s, "hj_m8a": hj_m8a, "hj_s8a": hj_s8a,
        "hj_remap": hj_remap, "hj_fs": hj_fs, "hj_W16": hj_W16, "hj_W8": hj_W8,
        "C2j_ET": np.ascontiguousarray(C2_j[:, :52].T, np.float32), "C2j_OT": np.ascontiguousarray(C2_j[:, 52:].T, np.float32), "c2j_n2": np.ascontiguousarray((C2_j ** 2).sum(1), np.float32),
        # Engine F
        "cf": cf, "mg_p6": mg_p6, "mg_s6": mg_s6, "mg_p7": mg_p7, "mg_s7": mg_s7, "mg_p8": mg_p8, "mg_s8": mg_s8,
        "mg_remap": mg_remap, "mg_fs": mg_fs, "mg_W16": mg_W16, "mg_W8": mg_W8,
        "Cf2_ET": np.ascontiguousarray(Cf2[:, :264].T, np.float32), "Cf2_OT": np.ascontiguousarray(Cf2[:, 264:].T, np.float32), "cf2_n2": np.ascontiguousarray((Cf2 ** 2).sum(1), np.float32),
        # Engine B
        "cbp": cbp, "bp_tabs": bp_tabs,
        "bp_lL": np.ascontiguousarray(cbp["lL"].astype(np.float32)),
        "bp_lM": np.ascontiguousarray(cbp["lM256"].astype(np.float32)),
        "bp_lR": np.ascontiguousarray(cbp["lR"].astype(np.float32)),
        "bp_rl": np.ascontiguousarray(cbp["roles"], np.int32),
        "Cm_ET": np.ascontiguousarray(C_meso[:, :288].T, np.float32), "Cm_OT": np.ascontiguousarray(C_meso[:, 288:].T, np.float32),
        "C4b_ET": np.ascontiguousarray(C4_bp[:, :800].T, np.float32), "C4b_OT": np.ascontiguousarray(C4_bp[:, 800:].T, np.float32), "c4b_n2": np.ascontiguousarray((C4_bp ** 2).sum(1), np.float32),
        # Engine G
        "cg": cg, "pw_remap": pw_remap, "pw_fs": pw_fs, "pw_W16": pw_W16,
        "Cg2_ET": np.ascontiguousarray(Cg2[:, :176].T, np.float32), "Cg2_OT": np.ascontiguousarray(Cg2[:, 176:].T, np.float32), "cg2_n2": np.ascontiguousarray((Cg2 ** 2).sum(1), np.float32),
        # Stage 4+5 & Homology
        "cs4": cs4,
        "s4_m2": prep_s4(cs4["P_m2"], cs4["pr_m2"], cs4["g_m2"], cs4["W_m2_eff"], cs4["b_m2_eff"], 6656, 1280),
        "s4_m3d": prep_s4(cs4["P_m3d"], cs4["pr_m3d"], cs4["g_m3d"], cs4["W_m3d_eff"], cs4["b_m3d_eff"], 5120, 1024),
        "s4_m3h": prep_s4(cs4["P_m3h"], cs4["pr_m3h"], cs4["g_m3h"], cs4["W_m3h_eff"], cs4["b_m3h_eff"], 4096, 1024),
        "s4_m5": prep_s4(cs4["P_m5"], cs4["pr_m5"], cs4["g_m5"], cs4["W_m5_eff"], cs4["b_m5_eff"], 5120, 1024),
        "ch": ch,
        "hom_handle": _HomWideHandle(lib_v2, raw_hom),
    }


def predict_parametric(model, seq_u8, rc_u8):
    if model.get("version") != "v2":
        return predict_parametric_v1(model, seq_u8, rc_u8)

    lib1 = model["lib_v1"]
    lib2 = model["lib_v2"]
    cb = model["cb"]; ck = model["ck"]; cj = model["cj"]; cf = model["cf"]; cbp = model["cbp"]; cg = model["cg"]; cs4 = model["cs4"]

    seq_u8 = np.ascontiguousarray(seq_u8, np.uint8)
    rc_u8 = np.ascontiguousarray(rc_u8, np.uint8)
    N, L = seq_u8.shape
    pred_out = np.empty((N, 2), dtype=np.float32)

    W1_1 = cb["e1_W1"].astype(np.float32); b1_1 = cb["e1_b1"].astype(np.float32)
    WA = np.ascontiguousarray(cb["e2_WA"], np.float32); bA = np.ascontiguousarray(cb["e2_bA"], np.float32)
    WB = np.ascontiguousarray(cb["e2_WB"], np.float32); bB = np.ascontiguousarray(cb["e2_bB"], np.float32)
    W3 = cb["e3_W3"].astype(np.float32); b3 = cb["e3_b3"].astype(np.float32)
    W6 = cb["e6_W6"].astype(np.float32); b6 = cb["e6_b6"].astype(np.float32)
    W7 = cb["e7_W7"].astype(np.float32); b7 = cb["e7_b7"].astype(np.float32)
    W9 = cb["e9_W9a"].astype(np.float32); b9 = cb["e9_b9a"].astype(np.float32)
    cmu1 = cb["v1_cmu"].astype(np.float32); csd1 = cb["v1_csd"].astype(np.float32)
    D_e1 = W1_1.shape[0]; D_Z1 = 4 * model["M1"] + 64 + 40

    H_lim = int(np.asarray(cs4["H_lim"]).item())
    ep_idx = cs4["ep_idx"]; M_ep = len(ep_idx); P_pairs = (M_ep * (M_ep + 1)) // 2
    gate_idx = cs4["gate_idx"]
    lin_m1_idx = cs4["lin_m1_idx"]
    lin_m2_idx = cs4["lin_m2_idx"]
    W_m1_eff = cs4["W_m1_eff"].astype(np.float32); b_m1_eff = cs4["b_m1_eff"].astype(np.float32)
    knots19 = np.linspace(-1.8, 4.0, 19, dtype=np.float32)
    s2 = np.float32(0.70710678)

    def eval_s4_krr(Mb, Lin_b, cfg):
        B = len(Mb)
        zb = np.ascontiguousarray(Mb @ cfg["Pz"], np.float32)
        zn2 = np.ascontiguousarray((zb * zb).sum(1), np.float32)
        dm = np.ascontiguousarray(zb @ cfg["Pm_T"], np.float32)
        ok = np.empty((B, cfg["K_main"] + cfg["K_lap"]), np.float32)
        g = cfg["g"]
        lib2.eval_hybrid_arccos_rbf_lap_cpp(
            _ptr(zb), zb.shape[1], _ptr(dm), _ptr(zn2), _ptr(cfg["cn2"]), cfg["K_main"],
            _ptr(cfg["Plap"]), cfg["K_lap"], B,
            cfg["k_ac2"], cfg["k_ac1"], cfg["k_rb1"], cfg["k_rb2"],
            ct.c_float(g[0]), ct.c_float(g[1]), ct.c_float(g[2]), ct.c_float(g[3]), ct.c_float(g[4]),
            _ptr(ok),
        )
        return np.hstack([Lin_b, ok]) @ cfg["W"] + cfg["b"]

    chunk = 1024
    for a in range(0, N, chunk):
        e = min(a + chunk, N); B = e - a
        sb = np.ascontiguousarray(seq_u8[a:e]); rb = np.ascontiguousarray(rc_u8[a:e])

        # --- 1. HL v1 7-View Base ---
        x1, z1 = np.empty((B, D_e1), np.float32), np.empty((B, D_Z1), np.float32)
        lib1.extract_e1_fused(
            _ptr(sb), _ptr(rb), B, L, _ptr(model["lL1"]), _ptr(model["lM1"]), _ptr(model["lR1"]), _ptr(model["rl1"]), model["M1"],
            _ptr(model["at5"]), _ptr(model["m5"]), model["n5"], _ptr(model["m6"]), model["n6"],
            _ptr(model["e1_s6z"]), model["e1_k6z"], _ptr(model["e1_s7"]), model["e1_k7"], _ptr(model["e1_s8"]), model["e1_k8"], _ptr(model["e1_sg"]),
            _ptr(x1), D_e1, _ptr(z1), D_Z1,
        )
        s1v2 = x1 @ W1_1 + b1_1
        pA, pB, xf, uw = np.empty((B, 10), np.float32), np.empty((B, 10), np.float32), np.empty((B, 570), np.float32), np.empty((B, 15, 80), np.float32)
        lib1.extract_cholesky_field_and_15win(
            _ptr(sb), _ptr(rb), B, L, _ptr(model["m4"]), _ptr(model["m5"]), _ptr(model["m6"]),
            _ptr(model["e2_s7"]), 1400, _ptr(model["e2_s8"]), 1400, _ptr(model["e2_s9"]), 800,
            _ptr(model["pext126"]), _ptr(model["span126"]), 126, _ptr(model["e2_sg"]), 2300,
            _ptr(WA), _ptr(WB), _ptr(model["lL48"]), _ptr(model["lM48"]), _ptr(model["lR48"]), _ptr(model["rl48"]), 48,
            _ptr(xf), 570, _ptr(uw), _ptr(bA), _ptr(bB), _ptr(pA), _ptr(pB),
        )
        z3 = extract_z3_win(uw)
        Un1 = np.ascontiguousarray(np.clip((uw - cb["e3_mu_u"]) / cb["e3_sd_u"], -4.5, 4.5), np.float32)
        Um2 = Un1.reshape(B * 15, 80) @ cb["e3_P_win"]
        u_n2 = np.ascontiguousarray((Um2 * Um2).sum(1), np.float32)
        dot_3 = np.ascontiguousarray(Um2 @ model["C_win_416_T"], np.float32)
        cs_3 = np.ascontiguousarray((Um2 / (np.sqrt(u_n2)[:, None] + 1e-5)) @ model["c_unit_T"], np.float32)
        x3 = np.empty((B, 5966), np.float32)
        lib1.pool_15win_dot_cpp(_ptr(Un1), _ptr(u_n2), _ptr(model["c_n2_1d"]), _ptr(dot_3), _ptr(cs_3), B, ct.c_float(float(np.asarray(cb["e3_g1"]).item())), ct.c_float(float(np.asarray(cb["e3_g2"]).item())), _ptr(model["sel_pair_arr"]), _ptr(x3))
        e3 = x3 @ W3 + b3
        C_dct = np.ascontiguousarray(np.matmul(model["F15"][None, :, :], Un1), np.float32)
        x7 = np.empty((B, 11376), np.float32); lib1.extract_z2_dct_cross_cpp(_ptr(C_dct), B, _ptr(x7))
        e7 = x7 @ W7 + b7
        x6 = np.empty((B, 10000), np.float32)
        lib1.extract_gkm8_and_10mer(_ptr(sb), _ptr(rb), B, L, _ptr(model["pext32"]), _ptr(model["span32"]), 32, _ptr(model["e6_sg8"]), int(np.asarray(cb["e6_kg8"]).item()), _ptr(model["e6_s10"]), int(np.asarray(cb["e6_k10"]).item()), _ptr(x6), 10000)
        e6 = x6 @ W6 + b6
        x9 = np.empty((B, 11232), np.float32)
        lib1.extract_e9a_cpp(_ptr(sb), _ptr(rb), B, L, _ptr(model["m7_9a"]), _ptr(cb["e9_top7_slot"]), _ptr(model["tri_rep_cls"]), _ptr(x9))
        z9a = x9[:, :352].copy(); e9a = x9 @ W9 + b9
        Cn = np.clip((np.hstack([s1v2, pA, pB, e3, e6, e7, e9a, z1, xf, z3, z9a]).astype(np.float32) - cmu1) / csd1, -5.0, 5.0)

        # --- 2. Engine K: Mega11-DualSummitMaxPool ---
        Hk_lin = np.empty((B, 16), np.float32)
        lib2.mk_eval_lin16_cpp(
            _ptr(sb), _ptr(rb), B, L, _ptr(model["c3"]), _ptr(model["c4"]), _ptr(model["c5"]), _ptr(model["c6"]), _ptr(model["c7"]),
            _ptr(model["c8"]), _ptr(model["c9"]), _ptr(model["c10"]), _ptr(model["c11"]),
            _ptr(model["mk_m6"]), _ptr(model["mk_s6"]), _ptr(model["mk_m7"]), _ptr(model["mk_s7"]), _ptr(model["mk_m8"]), _ptr(model["mk_s8"]),
            _ptr(model["mk_remap"]), _ptr(model["mk_fs"]), _ptr(model["mk_W16"]), _ptr(np.ascontiguousarray(ck["b16"], np.float32)), _ptr(Hk_lin),
        )
        Fk256 = np.empty((B, 256), np.float32)
        E45, O45 = np.empty((B, 45, 48), np.float32), np.empty((B, 45, 32), np.float32)
        E19, O19 = np.empty((B, 19, 64), np.float32), np.empty((B, 19, 40), np.float32)
        lib2.extract_dual_29_69_cpp(
            _ptr(sb), _ptr(rb), B, L, _ptr(model["c3"]), _ptr(model["c4"]), _ptr(model["c5"]), _ptr(model["c6"]), _ptr(model["c7"]),
            _ptr(model["c8"]), _ptr(model["c9"]), _ptr(model["c10"]), _ptr(model["c11"]),
            _ptr(model["mk_m6"]), _ptr(model["mk_s6"]), _ptr(model["mk_m7"]), _ptr(model["mk_s7"]), _ptr(model["mk_m8"]), _ptr(model["mk_s8"]),
            _ptr(model["mk_remap"]), _ptr(model["mk_fs"]), _ptr(model["mk_W8"]),
            _ptr(model["lL_256"]), _ptr(model["lM_256"]), _ptr(model["lR_256"]), _ptr(model["mu_pot_256"]), 256, _ptr(ck["P_pwm12"]),
            _ptr(Fk256), _ptr(E45), _ptr(O45), _ptr(E19), _ptr(O19),
        )
        E45 = E45.astype(np.float16).astype(np.float32); O45 = O45.astype(np.float16).astype(np.float32)
        E19 = E19.astype(np.float16).astype(np.float32); O19 = O19.astype(np.float16).astype(np.float32)
        ew45 = np.ascontiguousarray(np.clip((E45 - ck["mu_e45"]) / ck["sd_e45"], -5., 5.).reshape(B * 45, 48) @ ck["Pe45"], np.float32)
        ow45 = np.ascontiguousarray(np.clip(O45 / ck["sd_o45"], -5., 5.).reshape(B * 45, 32) @ ck["Po45"], np.float32)
        wn45 = np.ascontiguousarray((ew45 ** 2).sum(1) + (ow45 ** 2).sum(1), np.float32)
        fo45 = np.empty((B, 2 * 768), np.float32)
        lib2.pool_oddwin_summit_cpp(_ptr(np.ascontiguousarray(ew45 @ model["C45_ET"])), _ptr(np.ascontiguousarray(ow45 @ model["C45_OT"])), _ptr(wn45), _ptr(model["c45_n2"]), B, 45, 768, ct.c_float(ck["g45"][0]), ct.c_float(ck["g45"][1]), 1, _ptr(fo45))
        ew19 = np.ascontiguousarray(np.clip((E19 - ck["mu_e19"]) / ck["sd_e19"], -5., 5.).reshape(B * 19, 64) @ ck["Pe19"], np.float32)
        ow19 = np.ascontiguousarray(np.clip(O19 / ck["sd_o19"], -5., 5.).reshape(B * 19, 40) @ ck["Po19"], np.float32)
        wn19 = np.ascontiguousarray((ew19 ** 2).sum(1) + (ow19 ** 2).sum(1), np.float32)
        fo19 = np.empty((B, 4 * 1792), np.float32)
        lib2.pool_oddwin_summit_cpp(_ptr(np.ascontiguousarray(ew19 @ model["C19_ET"])), _ptr(np.ascontiguousarray(ow19 @ model["C19_OT"])), _ptr(wn19), _ptr(model["c19_n2"]), B, 19, 1792, ct.c_float(ck["g19"][0]), ct.c_float(ck["g19"][1]), 0, _ptr(fo19))
        Hk_ln = ((Hk_lin - ck["hl_mu"]) / ck["hl_sd"]).astype(np.float32)
        Fk_n = np.clip((Fk256 - ck["f_mu"]) / ck["f_sd"], -5., 5.).astype(np.float32)
        Xk2 = np.ascontiguousarray(np.hstack([Hk_ln, Fk_n, fo45, fo19]), np.float32)
        Zk_raw = ((Xk2[:, 16:] - ck["sb_mu"]) / ck["sb_sd"]) @ ck["Pz256"].astype(np.float32) + ck["bz256"]
        Hk_raw = np.hstack([Hk_lin, Xk2 @ ck["Wk2_eff"].astype(np.float32) + ck["bk2_eff"]]).astype(np.float32)
        K_H = np.clip((Hk_raw - ck["norm_H_mu"]) / ck["norm_H_sd"], -5., 5.)
        K_F = np.clip((Fk_n - ck["norm_F_mu"]) / ck["norm_F_sd"], -5., 5.)
        K_Z = np.clip((Zk_raw - ck["norm_Z_mu"]) / ck["norm_Z_sd"], -5., 5.)

        # --- 3. Engine J: Helical32-SummitMaxPool ---
        Hj_lin = np.empty((B, 16), np.float32)
        lib2.hj_eval_lin16_cpp(
            _ptr(sb), _ptr(rb), B, L, _ptr(model["c4"]), _ptr(model["c5"]), _ptr(model["c6"]), _ptr(model["c7"]),
            _ptr(model["c8"]), _ptr(model["c9"]), _ptr(model["c10"]),
            _ptr(model["hj_m6s"]), _ptr(model["hj_s6s"]), _ptr(model["hj_m6a"]), _ptr(model["hj_s6a"]),
            _ptr(model["hj_m7s"]), _ptr(model["hj_s7s"]), _ptr(model["hj_m7a"]), _ptr(model["hj_s7a"]),
            _ptr(model["hj_m8s"]), _ptr(model["hj_s8s"]), _ptr(model["hj_m8a"]), _ptr(model["hj_s8a"]),
            _ptr(model["hj_remap"]), _ptr(model["hj_fs"]), _ptr(model["hj_W16"]), _ptr(np.ascontiguousarray(cj["b16"], np.float32)), _ptr(Hj_lin),
        )
        Fj256 = np.empty((B, 256), np.float32)
        E26, O26 = np.empty((B, 26, 64), np.float32), np.empty((B, 26, 40), np.float32)
        lib2.extract_26x49_helical_cpp(
            _ptr(sb), _ptr(rb), B, L, _ptr(model["c4"]), _ptr(model["c5"]), _ptr(model["c6"]), _ptr(model["c7"]),
            _ptr(model["c8"]), _ptr(model["c9"]), _ptr(model["c10"]),
            _ptr(model["hj_m6s"]), _ptr(model["hj_s6s"]), _ptr(model["hj_m6a"]), _ptr(model["hj_s6a"]),
            _ptr(model["hj_m7s"]), _ptr(model["hj_s7s"]), _ptr(model["hj_m7a"]), _ptr(model["hj_s7a"]),
            _ptr(model["hj_m8s"]), _ptr(model["hj_s8s"]), _ptr(model["hj_m8a"]), _ptr(model["hj_s8a"]),
            _ptr(model["hj_remap"]), _ptr(model["hj_fs"]), _ptr(model["hj_W8"]),
            _ptr(model["lL_256"]), _ptr(model["lM_256"]), _ptr(model["lR_256"]), _ptr(model["mu_pot_256"]), 256, _ptr(cj["P_pwm12"]),
            _ptr(Fj256), _ptr(E26), _ptr(O26),
        )
        E26 = E26.astype(np.float16).astype(np.float32); O26 = O26.astype(np.float16).astype(np.float32)
        mue_j, sde_j = cj["mu_e"], cj["sd_e"]
        en_j = np.ascontiguousarray(
            ((E26[:, :, 8] - mue_j[0, 0, 8]) / sde_j[0, 0, 8]) + ((E26[:, :, 9] - mue_j[0, 0, 9]) / sde_j[0, 0, 9])
            + 0.5 * ((E26[:, :, 24] - mue_j[0, 0, 24]) / sde_j[0, 0, 24]) + 0.5 * ((E26[:, :, 25] - mue_j[0, 0, 25]) / sde_j[0, 0, 25]),
            np.float32,
        )
        ew26 = np.ascontiguousarray(np.clip((E26 - mue_j) / sde_j, -5., 5.).reshape(B * 26, 64) @ cj["Pe52"], np.float32)
        ow26 = np.ascontiguousarray(np.clip(O26 / cj["sd_o"], -5., 5.).reshape(B * 26, 40) @ cj["Po32"], np.float32)
        wn26 = np.ascontiguousarray((ew26 ** 2).sum(1) + (ow26 ** 2).sum(1), np.float32)
        fj2, zp_j = np.empty((B, 4 * 2176), np.float32), np.empty((B, 52), np.float32)
        lib2.pool_26x49_summit_cpp(
            _ptr(ew26), _ptr(en_j), _ptr(np.ascontiguousarray(ew26 @ model["C2j_ET"])), _ptr(np.ascontiguousarray(ow26 @ model["C2j_OT"])),
            _ptr(wn26), _ptr(model["c2j_n2"]), B, 52, 2176, ct.c_float(cj["g2"][0]), ct.c_float(cj["g2"][1]), _ptr(fj2), _ptr(zp_j),
        )
        Hj_ln = ((Hj_lin - cj["hl_mu"]) / cj["hl_sd"]).astype(np.float32)
        Fj_n = np.clip((Fj256 - cj["f_mu"]) / cj["f_sd"], -5., 5.).astype(np.float32)
        Xj2 = np.ascontiguousarray(np.hstack([Hj_ln, Fj_n, fj2]), np.float32)
        Zj_raw = np.hstack([(Xj2[:, 16:] - cj["sb_mu"]) / cj["sb_sd"], zp_j]) @ cj["Pz256"].astype(np.float32) + cj["bz256"]
        Hj_raw = np.hstack([Hj_lin, Xj2 @ cj["Wj2_eff"].astype(np.float32) + cj["bj2_eff"]]).astype(np.float32)
        J_H = np.clip((Hj_raw - cj["norm_H_mu"]) / cj["norm_H_sd"], -5., 5.)
        J_F = np.clip((Fj_n - cj["norm_F_mu"]) / cj["norm_F_sd"], -5., 5.)
        J_Z = np.clip((Zj_raw - cj["norm_Z_mu"]) / cj["norm_Z_sd"], -5., 5.)

        # --- 4. Engine F: MegaGKM-DeconvField ---
        Hf_lin = np.empty((B, 16), np.float32)
        lib2.mg_eval_lin16_cpp(
            _ptr(sb), _ptr(rb), B, L, _ptr(model["c3"]), _ptr(model["c4"]), _ptr(model["c5"]), _ptr(model["c6"]), _ptr(model["c7"]),
            _ptr(model["c8"]), _ptr(model["c9"]), _ptr(model["c10"]), _ptr(model["c11"]),
            _ptr(model["mg_p6"]), _ptr(model["mg_s6"]), _ptr(model["mg_p7"]), _ptr(model["mg_s7"]), _ptr(model["mg_p8"]), _ptr(model["mg_s8"]),
            _ptr(model["mg_remap"]), _ptr(model["mg_fs"]), _ptr(model["mg_W16"]), _ptr(np.ascontiguousarray(cf["b16"], np.float32)), _ptr(Hf_lin),
        )
        Xfld, S15f = np.empty((B, 520), np.float32), np.empty((B, 15, 24), np.float32)
        lib2.extract_deconv_field_cpp(
            _ptr(sb), _ptr(rb), B, L, _ptr(model["c3"]), _ptr(model["c4"]), _ptr(model["c5"]), _ptr(model["c6"]), _ptr(model["c7"]),
            _ptr(model["c8"]), _ptr(model["c9"]), _ptr(model["c10"]), _ptr(model["c11"]),
            _ptr(model["mg_p6"]), _ptr(model["mg_s6"]), _ptr(model["mg_p7"]), _ptr(model["mg_s7"]), _ptr(model["mg_p8"]), _ptr(model["mg_s8"]),
            _ptr(model["mg_remap"]), _ptr(model["mg_fs"]), _ptr(model["mg_W8"]), _ptr(Xfld), _ptr(S15f),
        )
        Ff_n = np.clip((Xfld - cf["mu_f"]) / cf["sd_f"], -5., 5.).astype(np.float32)
        Sf_n = np.clip((S15f - cf["mu_s"]) / cf["sd_s"], -5., 5.).astype(np.float32)
        Ef15 = np.concatenate([(Sf_n[:, :7, :] + Sf_n[:, 14:7:-1, :]) * s2, Sf_n[:, 7:8, :]], axis=1).reshape(B, 192)
        Of15 = np.ascontiguousarray(((Sf_n[:, 14:7:-1, :] - Sf_n[:, :7, :]) * s2).reshape(B, 168), np.float32)
        Ef_full = np.ascontiguousarray(np.hstack([Ef15, Ff_n @ cf["P_f72"]]), np.float32)
        xnf2 = np.ascontiguousarray((Ef_full ** 2).sum(1) + (Of15 ** 2).sum(1), np.float32)
        xkf = np.empty((B, 6144), np.float32)
        gf = cf["g_params"]
        lib2.eval_z2_dense_krr_cpp(_ptr(np.ascontiguousarray(Ef_full @ model["Cf2_ET"])), _ptr(np.ascontiguousarray(Of15 @ model["Cf2_OT"])), _ptr(xnf2), _ptr(model["cf2_n2"]), B, 6144, ct.c_float(gf[0]), ct.c_float(gf[1]), ct.c_float(gf[2]), _ptr(xkf))
        Hf_ln = ((Hf_lin - cf["H_l_mu"]) / cf["H_l_sd"]).astype(np.float32)
        Hf_raw = np.hstack([Hf_lin, np.hstack([Hf_ln, Ff_n, xkf]) @ cf["Wf2_eff"].astype(np.float32) + cf["bf2_eff"]]).astype(np.float32)
        Zf_raw = np.hstack([Ff_n, Ef15]).astype(np.float32)
        F_H = np.clip((Hf_raw - cf["norm_H_mu"]) / cf["norm_H_sd"], -5., 5.)
        F_Z = np.clip((Zf_raw - cf["norm_Z_mu"]) / cf["norm_Z_sd"], -5., 5.)

        # --- 5. Engine B: Biophy-CKN ---
        U29, Fkmd = np.empty((B, 29, 320), np.float32), np.empty((B, 720), np.float32)
        bt = model["bp_tabs"]
        lib2.extract_u29_and_kmd_cpp(
            _ptr(sb), _ptr(rb), B, L, _ptr(model["bp_lL"]), _ptr(model["bp_lM"]), _ptr(model["bp_lR"]), _ptr(model["bp_rl"]), len(model["bp_rl"]),
            _ptr(bt[6]), _ptr(bt[7]), _ptr(bt[8]), _ptr(bt[9]), _ptr(bt[10]), _ptr(bt[11]),
            _ptr(U29), _ptr(Fkmd),
        )
        Un_b = np.ascontiguousarray(np.clip((U29 - cbp["mu_u"]) / cbp["sd_u"], -5., 5.), np.float32)
        fkn_b = np.ascontiguousarray(np.clip((Fkmd - cbp["fk_mu"]) / cbp["fk_sd"], -5., 5.), np.float32)
        Um_b = np.ascontiguousarray(Un_b @ cbp["P_u96"], np.float32)
        Em_b, Om_b, nm_b = np.empty((B * 15, 288), np.float32), np.empty((B * 15, 192), np.float32), np.empty(B * 15, np.float32)
        lib2.build_eo_patches5_29to15_cpp(_ptr(Um_b), B, 96, _ptr(Em_b), _ptr(Om_b), _ptr(nm_b))
        S15_b = np.empty((B, 15, 768), np.float32)
        lib2.eval_dual_ckn_cpp(_ptr(np.ascontiguousarray(Em_b @ model["Cm_ET"])), _ptr(np.ascontiguousarray(Om_b @ model["Cm_OT"])), _ptr(nm_b), B * 15, 768, ct.c_float(3.2), ct.c_float(6.2), _ptr(S15_b))
        ro29, ro15 = np.empty((B, 6 * 320), np.float32), np.empty((B, 6 * 768), np.float32)
        lib2.readout_palindrome_map_cpp(_ptr(Un_b), B, 29, 320, 3, _ptr(ro29))
        lib2.readout_palindrome_map_cpp(_ptr(S15_b), B, 15, 768, 3, _ptr(ro15))
        X_ro = np.hstack([fkn_b, ro29, ro15])
        S15_cb = np.concatenate([((S15_b - cbp["mu15"]) @ cbp["P15_c"]).astype(np.float32), ((_v2_pool_fe15(Un_b) - cbp["mu_fe15"]) @ cbp["P_fe24"]).astype(np.float32)], axis=2)
        E15_b = np.concatenate([(S15_cb[:, :7, :] + S15_cb[:, 14:7:-1, :]) * s2, S15_cb[:, 7:8, :]], axis=1).reshape(B, 8 * 88)
        O4_b = np.ascontiguousarray(((S15_cb[:, 14:7:-1, :] - S15_cb[:, :7, :]) * s2).reshape(B, 7 * 88), np.float32)
        E4_b = np.ascontiguousarray(np.hstack([E15_b, fkn_b @ cbp["P_fk96"]]), np.float32)
        xnb2 = np.ascontiguousarray((E4_b ** 2).sum(1) + (O4_b ** 2).sum(1), np.float32)
        X_k4 = np.empty((B, 8192), np.float32)
        gb = cbp["g_params"]
        lib2.eval_z2_dense_krr_cpp(_ptr(np.ascontiguousarray(E4_b @ model["C4b_ET"])), _ptr(np.ascontiguousarray(O4_b @ model["C4b_OT"])), _ptr(xnb2), _ptr(model["c4b_n2"]), B, 8192, ct.c_float(gb[0]), ct.c_float(gb[1]), ct.c_float(gb[2]), _ptr(X_k4))
        Hb_raw = np.hstack([X_ro @ cbp["W1_eff"].astype(np.float32) + cbp["b1_eff"], X_k4 @ cbp["W2_eff"].astype(np.float32) + cbp["b2_eff"]]).astype(np.float32)
        Zb_raw = np.hstack([ro29[:, :320], E4_b[:, :256] @ cbp["Az_e4"].astype(np.float32) + cbp["bz_e4"]]).astype(np.float32)
        B_H = np.clip((Hb_raw - cbp["norm_H_mu"]) / cbp["norm_H_sd"], -5., 5.)
        B_F = np.clip((Fkmd - cbp["norm_F_mu"]) / cbp["norm_F_sd"], -5., 5.)
        B_Z = np.clip((Zb_raw - cbp["norm_Z_mu"]) / cbp["norm_Z_sd"], -5., 5.)

        # --- 6. Engine G: PWMPairs-Wide-Stereo ---
        Hg_lin = np.empty((B, 16), np.float32)
        S15g = np.empty((B, 15, 20), np.float32)
        lib2.pw_eval_lin16_and_s15_cpp(
            _ptr(sb), _ptr(rb), B, L,
            _ptr(model["lL_256"]), _ptr(model["lM_256"]), _ptr(model["lR_256"]), _ptr(model["mu_pot_256"]), 256,
            _ptr(model["pw_remap"]), _ptr(model["pw_fs"]), int(np.asarray(cg["V_raw"]).item()),
            _ptr(model["pw_W16"]), _ptr(np.ascontiguousarray(cg["b16"], np.float32)), _ptr(Hg_lin), _ptr(S15g),
        )
        Sg_n = np.clip((S15g - cg["mu_s"]) / cg["sd_s"], -5.0, 5.0).astype(np.float32)
        Hg_ln = ((Hg_lin - cg["H_mu"]) / cg["H_sd"]).astype(np.float32)
        Eg15 = np.concatenate([(Sg_n[:, :7, :] + Sg_n[:, 14:7:-1, :]) * s2, Sg_n[:, 7:8, :]], axis=1).reshape(B, 160)
        Og15 = np.ascontiguousarray(((Sg_n[:, 14:7:-1, :] - Sg_n[:, :7, :]) * s2).reshape(B, 140), np.float32)
        Eg_full = np.ascontiguousarray(np.hstack([Hg_ln * 1.4, Eg15]), np.float32)
        xng2 = np.ascontiguousarray((Eg_full ** 2).sum(1) + (Og15 ** 2).sum(1), np.float32)
        xkg = np.empty((B, 4096), np.float32)
        gg = cg["g_params"]
        lib2.eval_z2_dense_krr_cpp(_ptr(np.ascontiguousarray(Eg_full @ model["Cg2_ET"])), _ptr(np.ascontiguousarray(Og15 @ model["Cg2_OT"])), _ptr(xng2), _ptr(model["cg2_n2"]), B, 4096, ct.c_float(gg[0]), ct.c_float(gg[1]), ct.c_float(gg[2]), _ptr(xkg))
        Hg_raw = np.hstack([Hg_lin, np.hstack([Hg_ln, Eg_full, xkg]) @ cg["Wg2_eff"].astype(np.float32) + cg["bg2_eff"]]).astype(np.float32)
        G_H = np.clip((Hg_raw - cg["norm_H_mu"]) / cg["norm_H_sd"], -5., 5.)
        G_Z = np.clip((Eg_full - cg["norm_Z_mu"]) / cg["norm_Z_sd"], -5., 5.)

        # --- 7. Stage 4+5 Core6 Multi-View RKHS + Pairwise Epistasis + Simplex + Veto ---
        Mb = np.ascontiguousarray(np.hstack([
            Cn[:, :104], K_H, J_H, F_H, B_H, G_H,
            K_F, K_Z, J_F, J_Z, F_Z, B_F, B_Z, G_Z, Cn[:, 104:],
        ]), np.float32)

        ones_b = np.ones((B, 1), np.float32)
        p_anch = np.hstack([Mb[:, :H_lim], ones_b]) @ cs4["Wa_anch"]

        sd, sh = p_anch[:, 0], p_anch[:, 1]
        cols_m1 = [p_anch, (sd - sh)[:, None], Mb[:, lin_m1_idx]]
        f0 = np.float32(0.0)
        for k_v in knots19:
            cols_m1 += [np.maximum(f0, sd - k_v)[:, None], np.maximum(f0, sh - k_v)[:, None], np.maximum(f0, k_v - sd)[:, None], np.maximum(f0, k_v - sh)[:, None]]
        gd = (1. / (1. + np.exp(-np.clip(1.6 * (sd - 0.25), -12., 12.)))).astype(np.float32)
        gh = (1. / (1. + np.exp(-np.clip(1.6 * (sh - 0.20), -12., 12.)))).astype(np.float32)
        gc = Mb[:, gate_idx]
        cols_m1 += [gd[:, None] * gc, gh[:, None] * gc]
        E_ep = np.ascontiguousarray(Mb[:, ep_idx], np.float32)
        pr_ep = np.empty((B, P_pairs), np.float32)
        lib2.build_upper_pairs_cpp(_ptr(E_ep), B, M_ep, _ptr(pr_ep))
        cols_m1.append(pr_ep)
        p_m1 = np.hstack(cols_m1) @ W_m1_eff + b_m1_eff

        p_m2 = eval_s4_krr(Mb, Mb[:, lin_m2_idx], model["s4_m2"])
        p_m3d = eval_s4_krr(Mb, Mb[:, :H_lim], model["s4_m3d"])
        p_m3h = eval_s4_krr(Mb, Mb[:, :H_lim], model["s4_m3h"])
        p_prior4 = (0.45 * p_m1 + 0.15 * p_m2 + 0.20 * p_m3d + 0.20 * p_m3h).astype(np.float32)
        p_m5 = p_prior4 + eval_s4_krr(Mb, Mb[:, :H_lim], model["s4_m5"])

        Ws = cs4["W_simplex"]
        p_base = np.column_stack([
            np.column_stack([p_anch[:, 0], p_m1[:, 0], p_m2[:, 0], p_m3d[:, 0], p_m3h[:, 0], p_m5[:, 0], ones_b[:, 0]]) @ Ws[:, 0],
            np.column_stack([p_anch[:, 1], p_m1[:, 1], p_m2[:, 1], p_m3d[:, 1], p_m3h[:, 1], p_m5[:, 1], ones_b[:, 0]]) @ Ws[:, 1],
        ]).astype(np.float32)

        Z9a = Cn[:, 104 + 872 + 570 + 320:]
        Xv = np.clip((_build_veto_features(p_base, Z9a, e9a) - cs4["mv_v"]) / cs4["sv_v"], np.float32(-4.5), np.float32(4.5))
        pred_out[a:e] = p_base + (Xv @ cs4["W_veto"] + cs4["b_veto"])

    return pred_out


def predict_both(model, seq_u8, rc_u8, precomputed_param=None):
    if model.get("version") != "v2":
        return predict_both_v1(model, seq_u8, rc_u8, precomputed_param=precomputed_param)

    seq_u8 = np.ascontiguousarray(seq_u8, np.uint8)
    rc_u8 = np.ascontiguousarray(rc_u8, np.uint8)
    pred_param = predict_parametric(model, seq_u8, rc_u8) if precomputed_param is None else precomputed_param
    N = len(seq_u8)
    hom_q = np.zeros((N, 36), dtype=np.float32)
    model["lib_v2"].hom_wide_query_cpp(model["hom_handle"].handle, _ptr(seq_u8), _ptr(rc_u8), N, _ptr(hom_q))
    ch = model["ch"]
    Xm = np.clip((_v2_build_hom36_meta(pred_param, hom_q) - ch["mm_h"]) / ch["sm_h"], np.float32(-6.0), np.float32(6.0))
    pred_full = (pred_param + (Xm @ ch["W_hom"] + ch["b_hom"])).astype(np.float32)
    return pred_param, pred_full

from scipy.linalg import blas as _v2_blas


def _v2_spherical_kmeans(X, K, n_iter=8, seed=42):
    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(X, axis=1)
    valid = norms > 1e-5
    Xv, nv = X[valid], norms[valid]
    Xu = (Xv / nv[:, None]).astype(np.float32)
    M, D = Xu.shape
    if M > 48000:
        w = (nv ** 1.5).astype(np.float64); w /= w.sum()
        Xu = np.ascontiguousarray(Xu[rng.choice(M, size=48000, replace=False, p=w)], np.float32)
        M = len(Xu)
    Kc = min(96, K)
    coarse = np.empty((Kc, D), dtype=np.float32)
    coarse[0] = Xu[rng.integers(M)]
    d2 = np.maximum(np.float32(0.0), np.float32(2.0) - np.float32(2.0) * (Xu @ coarse[0]))
    for k in range(1, Kc):
        p = d2.astype(np.float64); p /= (p.sum() + 1e-12)
        coarse[k] = Xu[rng.choice(M, p=p)]
        d2 = np.minimum(d2, np.maximum(np.float32(0.0), np.float32(2.0) - np.float32(2.0) * (Xu @ coarse[k])))
    sim_c = Xu @ coarse.T
    ac = np.argmax(sim_c, axis=1)
    max_s = sim_c[np.arange(M), ac]
    cnt_c = np.maximum(np.bincount(ac, minlength=Kc), 1)
    wp = ((cnt_c[ac] ** (-0.40)) * (1.0 + np.sqrt(np.maximum(0.0, 1.0 - max_s)))).astype(np.float64)
    wp /= wp.sum()
    cents = Xu[rng.choice(M, size=K, replace=False, p=wp)].copy()
    assign = np.empty(M, dtype=np.int32)
    for _ in range(n_iter):
        cT = np.ascontiguousarray(cents.T, np.float32)
        for a0 in range(0, M, 12000):
            e0 = min(a0 + 12000, M)
            assign[a0:e0] = np.argmax(Xu[a0:e0] @ cT, axis=1)
        order = np.argsort(assign, kind="mergesort")
        uniq, starts, counts = np.unique(assign[order], return_index=True, return_counts=True)
        ok = counts >= 2
        if np.any(ok):
            sums = np.add.reduceat(Xu[order], starts, axis=0)[ok]
            cents[uniq[ok]] = (sums / (np.linalg.norm(sums, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
    return np.ascontiguousarray(cents, np.float32)


def _v2_euclidean_kmeans(X, K, n_iter=8, seed=42):
    rng = np.random.default_rng(seed)
    X = np.ascontiguousarray(X, np.float32)
    M, D = X.shape
    if M > 48000:
        nm = np.linalg.norm(X, axis=1).astype(np.float64)
        w = nm + 0.5 * np.median(nm); w /= w.sum()
        X = np.ascontiguousarray(X[rng.choice(M, size=48000, replace=False, p=w)], np.float32)
        M = len(X)
    sn2 = (X * X).sum(1, keepdims=True)
    Kc = 128
    coarse = np.empty((Kc, D), np.float32)
    coarse[0] = X[rng.integers(M)]
    d2 = np.maximum(np.float32(0.0), sn2[:, 0] + np.dot(coarse[0], coarse[0]) - np.float32(2.0) * (X @ coarse[0]))
    for k in range(1, Kc):
        p = d2.astype(np.float64); p /= (p.sum() + 1e-12)
        coarse[k] = X[rng.choice(M, p=p)]
        d2 = np.minimum(d2, np.maximum(np.float32(0.0), sn2[:, 0] + np.dot(coarse[k], coarse[k]) - np.float32(2.0) * (X @ coarse[k])))
    dc = np.maximum(np.float32(0.0), sn2 + (coarse * coarse).sum(1)[None, :] - np.float32(2.0) * (X @ coarse.T))
    ac = np.argmin(dc, axis=1)
    mdc = dc[np.arange(M), ac]
    cnt = np.maximum(np.bincount(ac, minlength=Kc), 1)
    wp = ((cnt[ac] ** (-0.35)) * (1.0 + np.sqrt(mdc / (np.median(mdc) + 1e-6)))).astype(np.float64)
    wp /= wp.sum()
    cents = X[rng.choice(M, size=K, replace=False, p=wp)].copy()
    assign = np.empty(M, np.int32)
    for _ in range(n_iter):
        cn2 = (cents * cents).sum(1)[None, :]
        cT = np.ascontiguousarray(cents.T, np.float32)
        for a0 in range(0, M, 12000):
            e0 = min(a0 + 12000, M)
            assign[a0:e0] = np.argmin(sn2[a0:e0] + cn2 - np.float32(2.0) * (X[a0:e0] @ cT), axis=1)
        order = np.argsort(assign, kind="mergesort")
        uniq, starts, counts = np.unique(assign[order], return_index=True, return_counts=True)
        ok = counts >= 3
        if np.any(ok):
            sums = np.add.reduceat(X[order], starts, axis=0)[ok]
            cents[uniq[ok]] = (sums / counts[ok, None]).astype(np.float32)
    return np.ascontiguousarray(cents, np.float32)


def _v2_solve_gram_multi(G_up, H, sx, sy, nr, lams, pen, eps_var=0.015):
    D_loc = G_up.shape[0]
    mu = (sx / float(nr)).astype(np.float64)
    my = (sy / float(nr)).astype(np.float64)
    Hc = H - np.outer(mu, sy)
    di = np.arange(D_loc)
    vr = np.maximum((G_up[di, di].astype(np.float64) - float(nr) * (mu * mu)) / float(nr), 0.0)
    isd = (1.0 / np.sqrt(vr + eps_var)).astype(np.float32)
    Hn = (Hc * isd[:, None].astype(np.float64)).astype(np.float32)
    mu32, pen32 = mu.astype(np.float32), pen.astype(np.float32)
    work = np.empty((D_loc, D_loc), dtype=np.float32, order="F")
    out = {}
    for l in lams:
        np.copyto(work, G_up)
        for a0 in range(0, D_loc, 2048):
            e0 = min(a0 + 2048, D_loc)
            work[a0:e0, :] -= np.float32(nr) * np.outer(mu32[a0:e0], mu32)
            work[a0:e0, :] *= isd[a0:e0, None]
            work[a0:e0, :] *= isd[None, :]
        work[di, di] = np.maximum(work[di, di].copy(), np.float32(0.0)) + np.float32(l) * pen32
        Wn = solve(work, Hn.copy(order="F"), assume_a="pos", lower=False, overwrite_a=True, overwrite_b=True, check_finite=False)
        Wr = (Wn.astype(np.float64) * isd[:, None].astype(np.float64)).astype(np.float32)
        out[l] = (Wr, (my - mu @ Wr.astype(np.float64)).astype(np.float32))
    del work
    return out


def _v2_fast_top_eigh(Cov_f64, k_top, seed=2026):
    D = Cov_f64.shape[0]
    if D <= 600 or k_top + 64 >= D:
        ew, ev = np.linalg.eigh(Cov_f64)
        idx = np.argsort(-ew)[:k_top]
        return ew[idx], ev[:, idx]
    C32 = np.ascontiguousarray(Cov_f64, dtype=np.float32)
    q = min(D, k_top + 48)
    Q = np.random.default_rng(seed).standard_normal((D, q), dtype=np.float32)
    Q, _ = np.linalg.qr(Q)
    for _ in range(4):
        Q, _ = np.linalg.qr(C32 @ Q)
    Qd = Q.astype(np.float64)
    B = 0.5 * (Qd.T @ (Cov_f64 @ Qd))
    B = B + B.T
    ew_b, ev_b = np.linalg.eigh(B)
    idx = np.argsort(-ew_b)[:k_top]
    return ew_b[idx], Qd @ ev_b[:, idx]


def _v2_solve_nn_simplex_ridge(G, rhs, lam, eye_m, w_prior):
    K = len(rhs)
    active = list(range(K))
    w_full = np.zeros(K, dtype=np.float64)
    for _ in range(K):
        ia = np.array(active, dtype=np.int32)
        Ga = G[np.ix_(ia, ia)] + lam * eye_m[np.ix_(ia, ia)]
        ra = rhs[ia] + lam * (eye_m[np.ix_(ia, ia)] @ w_prior[ia])
        wa = solve(Ga, ra, assume_a="pos")
        w_full.fill(0.0); w_full[ia] = wa
        neg = [j for j in active if j < K - 1 and w_full[j] < -1e-9]
        if not neg:
            w_full[:K - 1] = np.maximum(0.0, w_full[:K - 1])
            return w_full
        active.remove(min(neg, key=lambda j: w_full[j]))
    return w_full


def _v2_solve_pcg_multi_lam(lib, indptr, indices, data_u16, active_rows, D_act, Y8_full, base_pen, lams_sorted_desc):
    N_rows = len(active_rows)
    mu_y = Y8_full[active_rows].mean(0, keepdims=True).astype(np.float32)
    Y_cent = np.ascontiguousarray(Y8_full - mu_y, np.float32)
    diag_c = np.zeros(D_act, dtype=np.float32)
    mu_x = np.zeros(D_act, dtype=np.float32)
    B_rhs = np.zeros((D_act, 8), dtype=np.float32)
    lib.compute_diag_mean_and_rhs8_cpp(_ptr(indptr), _ptr(indices), _ptr(data_u16), _ptr(active_rows), N_rows, D_act, _ptr(Y_cent), _ptr(diag_c), _ptr(mu_x), _ptr(B_rhs))
    U8_buf = np.empty((N_rows, 8), dtype=np.float32)
    AP = np.empty((D_act, 8), dtype=np.float32)
    W_prev = None
    results = {}
    for lam_scalar in lams_sorted_desc:
        lam_vec = np.ascontiguousarray(np.float32(lam_scalar) * base_pen, np.float32)
        inv_M = (1.0 / np.maximum(diag_c + lam_vec, 1e-4)).astype(np.float32)[:, None]
        if W_prev is None:
            W = np.zeros((D_act, 8), dtype=np.float32)
            R = B_rhs.copy()
            n_it = 13
        else:
            W = W_prev.copy()
            lib.csr_ata8_centered_cpp(_ptr(indptr), _ptr(indices), _ptr(data_u16), _ptr(active_rows), N_rows, D_act, _ptr(mu_x), _ptr(W), _ptr(lam_vec), _ptr(U8_buf), _ptr(AP))
            R = B_rhs - AP
            n_it = 10
        Z = R * inv_M
        P = Z.copy()
        rz = (R * Z).sum(0, dtype=np.float64)
        for _ in range(n_it):
            lib.csr_ata8_centered_cpp(_ptr(indptr), _ptr(indices), _ptr(data_u16), _ptr(active_rows), N_rows, D_act, _ptr(mu_x), _ptr(P), _ptr(lam_vec), _ptr(U8_buf), _ptr(AP))
            pAp = np.maximum((P * AP).sum(0, dtype=np.float64), 1e-18)
            alpha = (rz / pAp).astype(np.float32)[None, :]
            W += alpha * P
            R -= alpha * AP
            Z = R * inv_M
            rz_new = (R * Z).sum(0, dtype=np.float64)
            P = Z + (rz_new / np.maximum(rz, 1e-18)).astype(np.float32)[None, :] * P
            rz = rz_new
        W_prev = W
        bias = (mu_y[0].astype(np.float64) - (mu_x.astype(np.float64) @ W.astype(np.float64))).astype(np.float32)
        results[lam_scalar] = (W.copy(), bias)
    return results


def _v2_kronecker_diffuse(arr, k, alpha):
    if alpha <= 0.0:
        return arr.copy()
    orig_shape = arr.shape
    C = 1 if arr.ndim == 1 else arr.shape[1]
    T = arr.astype(np.float32, copy=True).reshape((4,) * k + (C,))
    oma, a32 = np.float32(1.0 - alpha), np.float32(alpha)
    for ax in range(k):
        T = oma * T + a32 * T.sum(axis=ax, keepdims=True)
    return np.ascontiguousarray(T.reshape(orig_shape), dtype=np.float32)


def _v2_build_eb_diffused_tables(cnt_dict, sum_dict, y_std8):
    cfg = [(6, 35.0, 0.06, 0.12), (7, 24.0, 0.10, 0.18), (8, 16.0, 0.15, 0.25), (9, 10.0, 0.20, 0.35), (10, 7.0, 0.24, 0.45), (11, 5.0, 0.27, 0.55)]
    tabs = {}
    for k, prior, alpha, blend_diff in cfg:
        cnt = cnt_dict[k].astype(np.float32)
        sm = sum_dict[k].astype(np.float32)
        eb_exact = sm / ((cnt + prior)[:, None] * y_std8[None, :])
        z_mag = np.abs(sm) / (np.sqrt(cnt + prior)[:, None] * y_std8[None, :])
        eb_gated = eb_exact * np.clip((z_mag - (0.75 if k >= 9 else 0.35)) / 1.25, 0.0, 1.0)
        c_diff = _v2_kronecker_diffuse(cnt[:, None], k, alpha)[:, 0]
        s_diff = _v2_kronecker_diffuse(sm, k, alpha)
        eb_diff = s_diff / ((c_diff + prior * (1.8 ** k * 0.05 + 1.0))[:, None] * y_std8[None, :])
        w_ex = cnt / (cnt + prior * 1.5)
        tab = ((1.0 - blend_diff) * w_ex[:, None] * eb_gated + (blend_diff + (1.0 - blend_diff) * (1.0 - w_ex[:, None])) * eb_diff).astype(np.float32)
        c_idx = np.arange(4 ** k, dtype=np.uint32)
        rc_idx = np.zeros(4 ** k, dtype=np.uint32)
        tmp = c_idx.copy()
        for _ in range(k):
            rc_idx = (rc_idx << np.uint32(2)) | (np.uint32(3) - (tmp & np.uint32(3)))
            tmp >>= np.uint32(2)
        tabs[k] = np.ascontiguousarray(0.5 * (tab + tab[rc_idx]), dtype=np.float32)
    return tabs


def _v2_discover_wide_256_trinuc_pwms(lib2, seq_u8, rc_u8, y_trn, M_total=256):
    N, L = seq_u8.shape
    d, h = y_trn[:, 0].astype(np.float32), y_trn[:, 1].astype(np.float32)
    targets = np.column_stack([d, h, np.maximum(0.0, d - 1.1), np.maximum(0.0, h - 1.1), np.maximum(0.0, d - 2.3), np.maximum(0.0, h - 2.3), np.minimum(0.0, d + 0.7), np.minimum(0.0, h + 0.7)])
    tc = (targets - targets.mean(0, keepdims=True)).astype(np.float64)
    t_std = tc.std(0) + 1e-8
    cnt7, sum7 = np.zeros(16384, np.float64), np.zeros((8, 16384), np.float64)
    cntg, sumg = np.zeros(12288, np.float64), np.zeros((8, 12288), np.float64)
    for s0 in range(0, N, 32768):
        e0 = min(s0 + 32768, N); t_ch = tc[s0:e0]
        for arr in (seq_u8[s0:e0, 10:239], rc_u8[s0:e0, 10:239]):
            v = (arr <= 3); a32 = arr.astype(np.int32)
            ok7 = v[:, :-6] & v[:, 1:-5] & v[:, 2:-4] & v[:, 3:-3] & v[:, 4:-2] & v[:, 5:-1] & v[:, 6:]
            c7 = (a32[:, :-6]<<12)|(a32[:, 1:-5]<<10)|(a32[:, 2:-4]<<8)|(a32[:, 3:-3]<<6)|(a32[:, 4:-2]<<4)|(a32[:, 5:-1]<<2)|a32[:, 6:]
            fk7 = c7[ok7]; cnt7 += np.bincount(fk7, minlength=16384)
            for ch in range(8):
                sum7[ch] += np.bincount(fk7, weights=np.broadcast_to(t_ch[:, ch:ch+1], c7.shape)[ok7], minlength=16384)
            for gi in range(3):
                if gi == 0:
                    ok = v[:, :-7]&v[:, 1:-6]&v[:, 2:-5]&v[:, 5:-2]&v[:, 6:-1]&v[:, 7:]
                    cg = (a32[:, :-7]<<10)|(a32[:, 1:-6]<<8)|(a32[:, 2:-5]<<6)|(a32[:, 5:-2]<<4)|(a32[:, 6:-1]<<2)|a32[:, 7:]
                elif gi == 1:
                    ok = v[:, :-8]&v[:, 1:-7]&v[:, 2:-6]&v[:, 6:-2]&v[:, 7:-1]&v[:, 8:]
                    cg = (a32[:, :-8]<<10)|(a32[:, 1:-7]<<8)|(a32[:, 2:-6]<<6)|(a32[:, 6:-2]<<4)|(a32[:, 7:-1]<<2)|a32[:, 8:]
                else:
                    ok = v[:, :-9]&v[:, 1:-8]&v[:, 6:-3]&v[:, 7:-2]&v[:, 8:-1]&v[:, 9:]
                    cg = (a32[:, :-9]<<10)|(a32[:, 1:-8]<<8)|(a32[:, 6:-3]<<6)|(a32[:, 7:-2]<<4)|(a32[:, 8:-1]<<2)|a32[:, 9:]
                fk = cg[ok]; off = gi * 4096
                cntg[off:off+4096] += np.bincount(fk, minlength=4096)
                for ch in range(8):
                    sumg[ch, off:off+4096] += np.bincount(fk, weights=np.broadcast_to(t_ch[:, ch:ch+1], cg.shape)[ok], minlength=4096)
    z7 = sum7 / (np.sqrt(cnt7 + 25.0)[None, :] * t_std[:, None])
    zg = sumg / (np.sqrt(cntg + 25.0)[None, :] * t_std[:, None])
    rc7 = np.array([_rc(c, 7) for c in range(16384)], np.int32)
    rc6 = np.array([_rc(c, 6) for c in range(4096)], np.int32)
    rc_g = np.arange(12288, dtype=np.int32); rc_g[:4096] = rc6; rc_g[4096:8192] = 4096 + rc6
    s7_str = [_c2s(c, 7) for c in range(16384)]
    sg_str = [_c2s(c & 4095, 6) for c in range(12288)]
    is_homopoly = lambda s: any(b * 6 in s for b in "ACGT")

    def shares_6mer(a, b):
        b_rc = b.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        sub_a = {a[j:j + 6] for j in range(len(a) - 5)}
        return any(t[i:i + 6] in sub_a for t in (b, b_rc) for i in range(len(t) - 5))

    zd, zh, zdh1, zhh1, zdh2, zhh2, zdn, zhn = z7
    buckets_7 = [
        (0, -(np.maximum(zd, zdh1) - 0.45 * zh), 28, zd, +1.0),
        (1, -(np.maximum(zh, zhh1) - 0.45 * zd), 26, zh, +1.0),
        (0, -zdh2, 30, zdh2, +1.0), (1, -zhh2, 24, zhh2, +1.0),
        (3, np.minimum(zd, zdn), 26, zdn, -1.0), (4, np.minimum(zh, zhn), 20, zhn, -1.0),
        (2, -0.71 * (zd + zh), 22, 0.71 * (zd + zh), +1.0),
        (0, -zd, 24, zd, +1.0), (1, -zh, 20, zh, +1.0),
    ]
    seeds, roles, stypes, s_zvec, s_sdir = [], [], [], [], []
    kept_by_role = {r: [] for r in range(5)}
    used_c7, gaf_kept, n_gapped = set(), False, 44
    for rl, sc_v, qt, zv, sdir in buckets_7:
        ad = 0
        for c in np.argsort(sc_v):
            c = int(c); cn = min(c, int(rc7[c])); s7c = s7_str[c]
            if (rl, cn) in used_c7 or cnt7[c] < 40 or is_homopoly(s7c):
                continue
            if len({s7c[j:j+2] for j in range(6)}) <= 2:
                if sdir > 0 and (set(s7c) == {"G", "A"} or set(s7c) == {"C", "T"}) and not gaf_kept:
                    gaf_kept = True
                else:
                    continue
            if any(shares_6mer(s7c, p) for p in kept_by_role[rl]):
                continue
            used_c7.add((rl, cn)); kept_by_role[rl].append(s7c)
            seeds.append(c); roles.append(rl); stypes.append(0); s_zvec.append(zv); s_sdir.append(sdir)
            ad += 1
            if ad >= qt or len(seeds) >= M_total - n_gapped:
                break
        if len(seeds) >= M_total - n_gapped:
            break

    zgd, zgh, zgdh2, zghh2, zgdn, zghn = zg[0], zg[1], zg[4], zg[5], zg[6], zg[7]
    used_cg = set()
    for rl, sc_v, qt, zv, sdir in [(0, -np.maximum(zgd, zgdh2), 18, zgd, +1.0), (1, -np.maximum(zgh, zghh2), 14, zgh, +1.0), (3, zgdn, 7, zgdn, -1.0), (4, zghn, 5, zghn, -1.0)]:
        ad = 0
        for c in np.argsort(sc_v):
            c = int(c); cn = min(c, int(rc_g[c])); s6c = sg_str[c]
            if cn in used_cg or cntg[c] < 40 or len({s6c[j:j+2] for j in range(5)}) <= 2 or is_homopoly(s6c):
                continue
            gm = c >> 12
            if any((old >> 12) == gm and bin((((c ^ old) | ((c ^ old) >> 1)) & 0x0555)).count("1") <= 1 for old in used_cg):
                continue
            used_cg.add(cn); seeds.append(c); roles.append(rl); stypes.append(1); s_zvec.append(zv); s_sdir.append(sdir)
            ad += 1
            if ad >= qt or len(seeds) >= M_total:
                break
        if len(seeds) >= M_total:
            break

    M = len(seeds)
    adj7, adjg = [[] for _ in range(16384)], [[] for _ in range(12288)]
    c7_all, cg_all = np.arange(16384, dtype=np.uint32), np.arange(4096, dtype=np.uint32)
    for m in range(M):
        zv, sdir = s_zvec[m], s_sdir[m]
        if stypes[m] == 0:
            sd0 = np.uint32(seeds[m])
            df = c7_all ^ sd0; bdiff = (df | (df >> 1)) & np.uint32(0x1555)
            mm = sum(((bdiff >> (2 * j)) & 1) for j in range(7))
            sz = sdir * zv
            adj7[int(sd0)].append((m, 1.0))
            for nb in np.where((mm == 1) & (sz >= -0.5))[0]:
                adj7[int(nb)].append((m, 0.86 if sz[nb] >= 2.0 else 0.72))
            for nb in np.where((mm == 2) & (sz >= 1.0))[0]:
                adj7[int(nb)].append((m, 0.18))
        else:
            cg0 = seeds[m]; gm_off = (cg0 >> 12) * 4096
            df = cg_all ^ np.uint32(cg0 & 4095); bdiff = (df | (df >> 1)) & np.uint32(0x0555)
            mm = sum(((bdiff >> (2 * j)) & 1) for j in range(6))
            sz = sdir * zv[gm_off:gm_off + 4096]
            adjg[cg0].append((m, 1.0))
            for nb in np.where((mm == 1) & (sz >= 0.5))[0]:
                adjg[gm_off + int(nb)].append((m, 0.55))

    def pack_csr(adj):
        head = np.zeros(len(adj) + 1, np.int32); mids, ws = [], []
        for k, lst in enumerate(adj):
            head[k + 1] = head[k] + len(lst)
            for mid, w in lst: mids.append(mid); ws.append(w)
        if not mids: mids, ws = [0], [0.0]
        return head, np.array(mids, np.int32), np.array(ws, np.float32)

    h7_head, h7_mid, h7_w = pack_csr(adj7)
    hg_head, hg_mid, hg_w = pack_csr(adjg)
    yds, yhs = (d - d.mean()) / (d.std() + 1e-8), (h - h.mean()) / (h.std() + 1e-8)
    rw = np.ascontiguousarray(np.column_stack([
        np.maximum(0.0, yds - 0.25 * yhs - 0.60), np.maximum(0.0, yhs - 0.25 * yds - 0.60),
        np.maximum(0.0, 0.71 * (yds + yhs) - 0.65), np.maximum(0.0, -yds - 0.65), np.maximum(0.0, -yhs - 0.65),
    ]), np.float32)
    roles_arr = np.array(roles, np.int32)
    fg_tr, bg_tr = np.zeros((M, 10, 64), np.float64), np.zeros((M, 10, 64), np.float64)
    lib2.build_trinuc_pwms_wide_cpp(_ptr(seq_u8), _ptr(rc_u8), N, L, _ptr(rw), 5, _ptr(roles_arr), _ptr(h7_head), _ptr(h7_mid), _ptr(h7_w), _ptr(hg_head), _ptr(hg_mid), _ptr(hg_w), M, _ptr(fg_tr), _ptr(bg_tr))
    bf = np.array([(seq_u8 == b).mean() for b in range(4)], np.float64); bf /= bf.sum()
    dp2 = (bf[:, None] * bf[None, :]).reshape(4, 4)
    tp3 = (bf[:, None, None] * bf[None, :, None] * bf[None, None, :]).reshape(4, 4, 4)
    lL, lM, lR = np.full((M, 4097), -50.0, np.float32), np.full((M, 257), -50.0, np.float32), np.full((M, 4097), -50.0, np.float32)
    cd6, cd4 = np.arange(4096), np.arange(256)
    b6 = np.stack([(cd6 >> (2 * (5 - j))) & 3 for j in range(6)], axis=1)
    b4 = np.stack([(cd4 >> (2 * (3 - j))) & 3 for j in range(4)], axis=1)
    for m in range(M):
        ft, bt = fg_tr[m].reshape(10, 4, 4, 4), bg_tr[m].reshape(10, 4, 4, 4)
        fm, bm = np.zeros((12, 4)), np.zeros((12, 4))
        for j in range(10): fm[j] = ft[j].sum(axis=(1, 2)); bm[j] = bt[j].sum(axis=(1, 2))
        fm[10], bm[10] = ft[9].sum(axis=(0, 2)), bt[9].sum(axis=(0, 2))
        fm[11], bm[11] = ft[9].sum(axis=(0, 1)), bt[9].sum(axis=(0, 1))
        fd, bd = np.zeros((11, 4, 4)), np.zeros((11, 4, 4))
        for j in range(10): fd[j] = ft[j].sum(axis=2); bd[j] = bt[j].sum(axis=2)
        fd[10], bd[10] = ft[9].sum(axis=0), bt[9].sum(axis=0)
        p1 = (fm + 12.0 * bf[None, :]) / (fm + 12.0 * bf[None, :]).sum(1, keepdims=True)
        q1 = 0.25 * ((bm + 20.0 * bf[None, :]) / (bm + 20.0 * bf[None, :]).sum(1, keepdims=True)) + 0.75 * bf[None, :]
        L1 = np.log(p1 / q1); L1 -= (L1 * bf[None, :]).sum(1, keepdims=True)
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
        for j in range(10): dp_v = (dp_v[:, :, None] + L1[j+2, None, None, :] + D2[j+1, None, :, :] + T3[j]).max(axis=0)
        sf_v = 9.6 / max(float(dp_v.max()), 1.0)
        L1 *= sf_v; D2 *= sf_v; T3 *= sf_v
        lL[m, :4096] = sum(L1[j, b6[:, j]] for j in range(6)) + sum(D2[j, b6[:, j], b6[:, j+1]] for j in range(5)) + sum(T3[j, b6[:, j], b6[:, j+1], b6[:, j+2]] for j in range(4))
        lM[m, :256] = D2[5, b4[:, 1], b4[:, 2]] + T3[4, b4[:, 0], b4[:, 1], b4[:, 2]] + T3[5, b4[:, 1], b4[:, 2], b4[:, 3]]
        lR[m, :4096] = sum(L1[j+6, b6[:, j]] for j in range(6)) + sum(D2[j+6, b6[:, j], b6[:, j+1]] for j in range(5)) + sum(T3[j+6, b6[:, j], b6[:, j+1], b6[:, j+2]] for j in range(4))
    return np.ascontiguousarray(lL), np.ascontiguousarray(lM), np.ascontiguousarray(lR), np.ascontiguousarray(roles_arr), M


def _v2_build_256_wide_pwms(lib2, lL_0, lM_0, lR_0, seq_tr, rc_tr, y_tr):
    N_tr, L = seq_tr.shape
    d, h = y_tr[:, 0], y_tr[:, 1]
    role_w = np.ascontiguousarray(np.column_stack([
        np.maximum(0.0, d - 1.1) * (h < 0.4), np.maximum(0.0, h - 1.1) * (d < 0.4),
        np.maximum(0.0, 0.5 * (d + h) - 1.3), np.maximum(0.0, -d - 0.85), np.maximum(0.0, -h - 0.95),
    ]), np.float32)
    s_sub = seq_tr[::2, 10:239]
    valid = (s_sub <= 3)
    v7 = valid[:, :-6].copy()
    for j in range(1, 7): v7 &= valid[:, j:s_sub.shape[1] - 6 + j]
    c7 = np.zeros_like(s_sub[:, :-6], dtype=np.int32)
    for j in range(7): c7 = (c7 << 2) | (s_sub[:, j:s_sub.shape[1] - 6 + j].astype(np.int32) & 3)
    codes = np.arange(16384, dtype=np.int32); rc7 = np.zeros(16384, dtype=np.int32); tmp = codes.copy()
    for _ in range(7): rc7 = (rc7 << 2) | (3 - (tmp & 3)); tmp >>= 2
    can7 = np.minimum(codes, rc7)
    rw_sub = role_w[::2]
    cnt7 = np.bincount(c7[v7].ravel(), minlength=16384).astype(np.float64)
    cnt7 = cnt7 + cnt7[rc7] + 20.0
    seeds, s_roles, used_can = [], [], set()
    for rl in range(5):
        fg7 = np.bincount(c7[v7].ravel(), weights=np.broadcast_to(rw_sub[:, rl:rl+1], c7.shape)[v7].ravel(), minlength=16384)
        fg7 = fg7 + fg7[rc7]
        mu_r = float(rw_sub[:, rl].mean()) + 1e-6
        order = np.argsort(-((fg7 - cnt7 * mu_r) / np.sqrt(cnt7 * mu_r)))
        picked_r = 0
        for code in order:
            if cnt7[code] < 120 or int(can7[code]) in used_can or len({((code >> (2*j)) & 15) for j in range(6)}) < 3:
                continue
            used_can.add(int(can7[code])); seeds.append(int(code)); s_roles.append(rl); picked_r += 1
            if picked_r >= (36 if rl in (0, 3) else 24):
                break
    seed_c7, seed_rl = np.array(seeds, dtype=np.int32), np.array(s_roles, dtype=np.int32)
    K_s = len(seed_c7)
    fg_tr, bg_glob = np.zeros((K_s, 640), dtype=np.float64), np.zeros(64, dtype=np.float64)
    lib2.mine_uniform_trinuc_pwms_cpp(_ptr(seq_tr), _ptr(rc_tr), N_tr, L, _ptr(role_w), 5, _ptr(seed_c7), _ptr(seed_rl), K_s, _ptr(fg_tr), _ptr(bg_glob))
    fg3, bg3 = fg_tr.reshape(K_s, 10, 16, 4), bg_glob.reshape(1, 1, 16, 4)
    p_fg0 = fg_tr.reshape(K_s, 10, 64)[:, 0, :] + 1.5; p_fg0 /= p_fg0.sum(1, keepdims=True)
    p_bg0 = bg_glob[None, :] + 1.5; p_bg0 /= p_bg0.sum(1, keepdims=True)
    llo0 = np.log2(p_fg0 / p_bg0)
    cond_fg = fg3[:, 1:, :, :] + 0.8; cond_fg /= cond_fg.sum(3, keepdims=True)
    cond_bg = bg3 + 0.8; cond_bg /= cond_bg.sum(3, keepdims=True)
    llo_c = np.log2(cond_fg / cond_bg)
    c6_all = np.arange(4096, dtype=np.int32)
    b6 = [(c6_all >> (2 * (5 - u))) & 3 for u in range(6)]
    lL_cand = llo0[:, (b6[0] << 4) | (b6[1] << 2) | b6[2]].copy()
    for j_step in (1, 2, 3):
        lL_cand += llo_c[:, j_step - 1, (b6[j_step] << 2) | b6[j_step + 1], b6[j_step + 2]]
    c4_all = np.arange(256, dtype=np.int32)
    b4 = [(c4_all >> (2 * (3 - u))) & 3 for u in range(4)]
    lM_cand = llo_c[:, 3, (b4[0] << 2) | b4[1], b4[2]] + llo_c[:, 4, (b4[1] << 2) | b4[2], b4[3]]
    lR_cand = np.zeros((K_s, 4096), dtype=np.float64)
    for u_r, j_step in enumerate((6, 7, 8, 9)):
        lR_cand += llo_c[:, j_step - 1, (b6[u_r] << 2) | b6[u_r + 1], b6[u_r + 2]]
    sig_exist = np.hstack([lL_0[:, :4096], lR_0[:, :4096]]).astype(np.float32)
    sig_exist -= sig_exist.mean(1, keepdims=True); sig_exist /= (np.linalg.norm(sig_exist, axis=1, keepdims=True) + 1e-6)
    sig_cand = np.hstack([lL_cand, lR_cand]).astype(np.float32)
    sig_cand -= sig_cand.mean(1, keepdims=True)
    info_cand = lL_cand.var(1) + lM_cand.var(1) + lR_cand.var(1)
    sig_cand_n = sig_cand / (np.linalg.norm(sig_cand, axis=1, keepdims=True) + 1e-6)
    order_c = np.argsort(-info_cand)
    keep_c, cur_sigs = [], list(sig_exist)
    for idx in order_c:
        v = sig_cand_n[idx]
        if max(float(abs(np.dot(v, u))) for u in cur_sigs) < 0.78:
            keep_c.append(idx); cur_sigs.append(v)
        if len(keep_c) == 64: break
    for idx in order_c:
        if len(keep_c) == 64: break
        if idx not in keep_c: keep_c.append(idx)
    lL_new, lM_new, lR_new = np.full((64, 4097), -30.0, np.float32), np.full((64, 257), -30.0, np.float32), np.full((64, 4097), -30.0, np.float32)
    lL_new[:, :4096], lM_new[:, :256], lR_new[:, :4096] = lL_cand[keep_c].astype(np.float32), lM_cand[keep_c].astype(np.float32), lR_cand[keep_c].astype(np.float32)
    lL_256 = np.ascontiguousarray(np.vstack([lL_0, lL_new]), np.float32)
    lM_256 = np.ascontiguousarray(np.vstack([lM_0, lM_new]), np.float32)
    lR_256 = np.ascontiguousarray(np.vstack([lR_0, lR_new]), np.float32)
    W = L - 11
    p_grid = np.arange(0, W, 6, dtype=np.int32); q_grid = (W - 1) - p_grid
    sf_c, sr_c = seq_tr[::128], rc_tr[::128]
    c6f_L = np.zeros((len(sf_c), len(p_grid)), np.int32); c4f_M = np.zeros_like(c6f_L); c6f_R = np.zeros_like(c6f_L)
    c6r_L = np.zeros_like(c6f_L); c4r_M = np.zeros_like(c6f_L); c6r_R = np.zeros_like(c6f_L)
    vf = np.ones((len(sf_c), len(p_grid)), dtype=bool)
    for j in range(12):
        bf, br = sf_c[:, p_grid + j].astype(np.int32), sr_c[:, q_grid + j].astype(np.int32)
        vf &= (bf <= 3) & (br <= 3); bf &= 3; br &= 3
        if j < 6: c6f_L = (c6f_L << 2) | bf; c6r_L = (c6r_L << 2) | br
        if 4 <= j < 8: c4f_M = (c4f_M << 2) | bf; c4r_M = (c4r_M << 2) | br
        if j >= 6: c6f_R = (c6f_R << 2) | bf; c6r_R = (c6r_R << 2) | br
    em_cal = np.maximum(lL_256[:, c6f_L[vf]] + lM_256[:, c4f_M[vf]] + lR_256[:, c6f_R[vf]], lL_256[:, c6r_L[vf]] + lM_256[:, c4r_M[vf]] + lR_256[:, c6r_R[vf]])
    mu_pot_256 = np.ascontiguousarray(np.quantile(em_cal, 0.9982, axis=1).astype(np.float32) + np.float32(1.65), np.float32)
    return lL_256, lM_256, lR_256, mu_pot_256


def fit_and_save(checkpoint_dir, stage="all"):
    """
    Closed-form zero-gradient fit of HL v2 Core6 strictly on Train (data/train_packed.npz).
    Never reads Validation or Test splits.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(FIT_CACHE_DIR, exist_ok=True)
    lib1 = compile_hl_lib()
    lib2 = compile_hl_v2_lib()
    seq_tr, rc_tr, y_tr, folds = _load_train_unique()
    N_tr, L = seq_tr.shape
    d, h = y_tr[:, 0], y_tr[:, 1]

    # 1. Fit HL v1 7-View Base -> hl_v2_base.npz
    if stage in ("all", "base"):
        fit_stage_e1(lib1); fit_stage_e2(lib1); fit_stage_e37(lib1); fit_stage_e69a(lib1)
        c1 = np.load(os.path.join(FIT_CACHE_DIR, "stage_e1.npz"))
        c2 = np.load(os.path.join(FIT_CACHE_DIR, "stage_e237.npz"))
        c69 = np.load(os.path.join(FIT_CACHE_DIR, "stage_e69a.npz"))
        W7_6 = (0.5 * (c2["W7"][:, :6].astype(np.float32) + c2["W7"][:, 6:].astype(np.float32))).astype(np.float16)
        b7_6 = (0.5 * (c2["b7"][:6] + c2["b7"][6:])).astype(np.float32)
        W9_10 = (0.5 * (c69["W9a"][:, :10].astype(np.float32) + c69["W9a"][:, 10:].astype(np.float32))).astype(np.float16)
        b9_10 = (0.5 * (c69["b9a"][:10] + c69["b9a"][10:])).astype(np.float32)
        e7_oof = 0.5 * (c2["oof_7"][:, :6] + c2["oof_7"][:, 6:])
        e9_oof = 0.5 * (c69["oof_9a"][:, :10] + c69["oof_9a"][:, 10:])
        C_tr_raw = np.hstack([c1["oof_1v2"], c2["pA_oof"], c2["pB_oof"], c2["oof_3"], c69["oof_6_32"], e7_oof, e9_oof, c1["Z1v2"], c2["X_field"], c2["Z3_win"], c69["Z9a"]]).astype(np.float32)
        v1_cmu = C_tr_raw.mean(0, keepdims=True, dtype=np.float64).astype(np.float32)
        v1_csd = np.maximum(C_tr_raw.std(0, keepdims=True, dtype=np.float64), 1e-5).astype(np.float32)
        Cn_tr = np.clip((C_tr_raw - v1_cmu) / v1_csd, -5.0, 5.0).astype(np.float32)
        _v2_fast_savez(
            os.path.join(checkpoint_dir, "hl_v2_base.npz"),
            e1_lL=c1["lL"], e1_lM256=c1["lM256"], e1_lR=c1["lR"], e1_roles=c1["roles"],
            e1_t6z=c1["t6z"], e1_t7=c1["t7"], e1_t8=c1["t8"], e1_tgk=c1["tgk"], e1_W1=c1["W1"], e1_b1=c1["b1"],
            e2_WA=c2["WA"], e2_bA=c2["bA"], e2_WB=c2["WB"], e2_bB=c2["bB"], e2_idx48=c2["idx48"],
            e2_s7_n=c2["s7_n"], e2_s7_i=c2["s7_i"], e2_s7_v=c2["s7_v"],
            e2_s8_n=c2["s8_n"], e2_s8_i=c2["s8_i"], e2_s8_v=c2["s8_v"],
            e2_s9_n=c2["s9_n"], e2_s9_i=c2["s9_i"], e2_s9_v=c2["s9_v"],
            e2_sg_n=c2["sg_n"], e2_sg_i=c2["sg_i"], e2_sg_v=c2["sg_v"],
            e3_mu_u=c2["mu_u3"], e3_sd_u=c2["sd_u3"], e3_P_win=c2["P_win"], e3_C_win=c2["C_win"],
            e3_g1=c2["g1_3"], e3_g2=c2["g2_3"], e3_W3=c2["W3"], e3_b3=c2["b3"],
            e6_sg8_n=c69["sg8_n"], e6_sg8_i=c69["sg8_i"], e6_sg8_v=c69["sg8_v"], e6_kg8=c69["kg8"],
            e6_s10_n=c69["s10_n"], e6_s10_i=c69["s10_i"], e6_s10_v=c69["s10_v"], e6_k10=c69["k10"], e6_W6=c69["W6_32"], e6_b6=c69["b6_32"],
            e9_top7_slot=c69["top7_slot"], e7_W7=W7_6, e7_b7=b7_6, e9_W9a=W9_10, e9_b9a=b9_10,
            v1_cmu=v1_cmu, v1_csd=v1_csd, v1_head_lim=np.int32(104),
        )
        np.savez(os.path.join(FIT_CACHE_DIR, "v2_base_oof.npz"), Cn_tr=Cn_tr, e9a_tr=e9_oof)

    cb = np.load(os.path.join(checkpoint_dir, "hl_v2_base.npz"))
    s2 = np.float32(0.70710678)
    c3, _ = _v2_canon_map_vec(3); c4, _ = _v2_canon_map_vec(4); c5, _ = _v2_canon_map_vec(5)
    c6, _ = _v2_canon_map_vec(6); c7, _ = _v2_canon_map_vec(7); c8, _ = _v2_canon_map_vec(8)
    c9, _ = _v2_canon_map_vec(9); c10, _ = _v2_canon_map_vec(10, True); c11, _ = _v2_canon_map_vec(11, True)

    def nm_st(arr):
        a32 = arr.astype(np.float32)
        return a32.mean(0, keepdims=True, dtype=np.float64).astype(np.float32), np.maximum(a32.std(0, keepdims=True, dtype=np.float64), 1e-5).astype(np.float32)

    # 2. Fit Engine G -> hl_v2_eng_g.npz
    if stage in ("all", "g"):
        lL_256, lM_256, lR_256, mu_pot_256 = _v2_build_256_wide_pwms(lib2, cb["e1_lL"].astype(np.float32), cb["e1_lM256"].astype(np.float32), cb["e1_lR"].astype(np.float32), seq_tr, rc_tr, y_tr)
        lL_256 = np.ascontiguousarray(lL_256.astype(np.float16).astype(np.float32))
        lM_256 = np.ascontiguousarray(lM_256.astype(np.float16).astype(np.float32))
        lR_256 = np.ascontiguousarray(lR_256.astype(np.float16).astype(np.float32))
        V_raw_g = 256 * 24 + (256 * 257 // 2) * 8
        df_g = np.zeros(V_raw_g, np.int32)
        lib2.pw_build_csr_cpp(_ptr(np.ascontiguousarray(seq_tr[::4])), _ptr(np.ascontiguousarray(rc_tr[::4])), len(seq_tr[::4]), L, _ptr(lL_256), _ptr(lM_256), _ptr(lR_256), _ptr(mu_pot_256), 256, 0, _ptr(df_g), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), V_raw_g)
        keep_g = (df_g >= 2); D_act_g = int(keep_g.sum())
        remap_g = np.full(V_raw_g, -1, np.int32); remap_g[keep_g] = np.arange(D_act_g, dtype=np.int32)
        df_act_g = df_g[keep_g].astype(np.float32) * 4.0; rids_g = np.where(keep_g)[0]
        fs_g = (0.50 + 0.20 * np.log(float(N_tr) / (df_act_g + 15.0))).astype(np.float16).astype(np.float32)
        pen_g = np.where(rids_g < 256 * 24, 0.55, 1.15).astype(np.float32)
        rnnz_g = np.zeros(N_tr, np.int32); S15_g = np.zeros((N_tr, 15, 20), np.float32)
        lib2.pw_build_csr_cpp(_ptr(seq_tr), _ptr(rc_tr), N_tr, L, _ptr(lL_256), _ptr(lM_256), _ptr(lR_256), _ptr(mu_pot_256), 256, 1, _ptr(rnnz_g), _ptr(S15_g), _ptr(remap_g), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), V_raw_g)
        indptr_g = np.zeros(N_tr + 1, np.int64); np.cumsum(rnnz_g, out=indptr_g[1:])
        idx_g = np.memmap(os.path.join(FIT_CACHE_DIR, "g_idx.bin"), mode="w+", dtype=np.int32, shape=(int(indptr_g[-1]),))
        dat_g = np.memmap(os.path.join(FIT_CACHE_DIR, "g_dat.bin"), mode="w+", dtype=np.uint16, shape=(int(indptr_g[-1]),))
        lib2.pw_build_csr_cpp(_ptr(seq_tr), _ptr(rc_tr), N_tr, L, _ptr(lL_256), _ptr(lM_256), _ptr(lR_256), _ptr(mu_pot_256), 256, 2, ct.c_void_p(0), ct.c_void_p(0), _ptr(remap_g), _ptr(fs_g), _ptr(indptr_g), _ptr(idx_g), _ptr(dat_g), V_raw_g)
        Y8_g = np.ascontiguousarray(np.column_stack([d, h, np.maximum(0., d - 0.9), np.maximum(0., h - 0.9), np.maximum(0., d - 2.1), np.maximum(0., h - 2.1), np.minimum(0., d + 0.7), np.minimum(0., h + 0.7)]), np.float32)
        lams_g = [0.50, 1.80]
        Hlin_g = np.empty((N_tr, 16), np.float32)
        for fid in range(4):
            tr_r, va_r = np.where(folds != fid)[0].astype(np.int32), np.where(folds == fid)[0].astype(np.int32)
            scf = float(len(tr_r)) / float(N_tr)
            rf = _v2_solve_pcg_multi_lam(lib2, indptr_g, idx_g, dat_g, tr_r, D_act_g, Y8_g, pen_g, sorted([l * scf for l in lams_g], reverse=True))
            for li, ld in enumerate(lams_g):
                Wf, bf = rf[ld * scf]; buf = np.empty((len(va_r), 8), np.float32)
                lib2.csr_matvec8_cpp(_ptr(indptr_g), _ptr(idx_g), _ptr(dat_g), _ptr(va_r), len(va_r), _ptr(Wf), _ptr(bf), _ptr(buf))
                Hlin_g[va_r, 8*li:8*(li+1)] = buf
        rall_g = _v2_solve_pcg_multi_lam(lib2, indptr_g, idx_g, dat_g, np.arange(N_tr, dtype=np.int32), D_act_g, Y8_g, pen_g, sorted(lams_g, reverse=True))
        W16_g = np.hstack([rall_g[ld][0] for ld in lams_g]).astype(np.float32)
        b16_g = np.concatenate([rall_g[ld][1] for ld in lams_g]).astype(np.float32)
        wsc_g, wq_g = _v2_quantize_rows_i8(W16_g, keep_frac=1.0)
        del idx_g, dat_g
        os.remove(os.path.join(FIT_CACHE_DIR, "g_idx.bin")); os.remove(os.path.join(FIT_CACHE_DIR, "g_dat.bin"))
        mu_sg, sd_sg = S15_g.mean(axis=(0, 1), keepdims=True).astype(np.float32), np.maximum(S15_g.std(axis=(0, 1), keepdims=True), 1e-4).astype(np.float32)
        Sn_g = np.clip((S15_g - mu_sg) / sd_sg, -5., 5.).astype(np.float32)
        Hmu_g, Hsd_g = Hlin_g.mean(0, keepdims=True), np.maximum(Hlin_g.std(0, keepdims=True), 1e-5)
        Hln_g = ((Hlin_g - Hmu_g) / Hsd_g).astype(np.float32)
        Eg = np.ascontiguousarray(np.hstack([Hln_g * 1.4, np.concatenate([(Sn_g[:, :7, :] + Sn_g[:, 14:7:-1, :]) * s2, Sn_g[:, 7:8, :]], axis=1).reshape(N_tr, 160)]), np.float32)
        Og = np.ascontiguousarray(((Sn_g[:, 14:7:-1, :] - Sn_g[:, :7, :]) * s2).reshape(N_tr, 140), np.float32)
        Cg2 = _v2_euclidean_kmeans(np.vstack([np.hstack([Eg[::4], Og[::4]]), np.hstack([Eg[::4], -Og[::4]])]), 4096, n_iter=8, seed=717).astype(np.float16).astype(np.float32)
        Cg_ET, Cg_OT, cg_n2 = np.ascontiguousarray(Cg2[:, :176].T, np.float32), np.ascontiguousarray(Cg2[:, 176:].T, np.float32), np.ascontiguousarray((Cg2 ** 2).sum(1), np.float32)
        med_g = float(np.median(np.maximum(0.0, ((Eg[:2048]**2).sum(1)+(Og[:2048]**2).sum(1))[:, None] + cg_n2[None, :] - 2.0*(Eg[:2048]@Cg_ET + Og[:2048]@Cg_OT))))
        gg_p = np.array([0.60 / max(med_g, 1.0), 1.85 / max(med_g, 1.0), 1.20 / max(med_g, 1.0)], np.float32)

        def b_g2(idx):
            eb, ob = Eg[idx], Og[idx]; xn2 = np.ascontiguousarray((eb**2).sum(1)+(ob**2).sum(1), np.float32); xk = np.empty((len(idx), 4096), np.float32)
            lib2.eval_z2_dense_krr_cpp(_ptr(np.ascontiguousarray(eb@Cg_ET)), _ptr(np.ascontiguousarray(ob@Cg_OT)), _ptr(xn2), _ptr(cg_n2), len(idx), 4096, ct.c_float(gg_p[0]), ct.c_float(gg_p[1]), ct.c_float(gg_p[2]), _ptr(xk))
            return np.hstack([Hln_g[idx], eb, xk])

        xb0 = b_g2(np.arange(2048)); mu2_g, isd2_g = xb0.mean(0, keepdims=True).astype(np.float32), (np.float32(1.0) / np.sqrt(xb0.var(0, keepdims=True) + 0.008)).astype(np.float32)
        Dg2 = 4288; pen2_g = np.ones(Dg2, np.float32); pen2_g[:16] = 0.15; pen2_g[16:192] = 0.55
        Gall_g = np.zeros((Dg2, Dg2), np.float32, order="F"); Gfb_g = np.zeros((Dg2, Dg2), np.float32, order="F")
        Hf_g, sxf_g, syf_g, nsf_g = [], [], [], []
        for fid in range(4):
            ms = np.where(folds == fid)[0]; Gfb_g.fill(0.0); Hf = np.zeros((Dg2, 8), np.float64); sxf = np.zeros(Dg2, np.float64)
            for a0 in range(0, len(ms), 4096):
                Xb = b_g2(ms[a0:a0+4096]); np.subtract(Xb, mu2_g, out=Xb); np.multiply(Xb, isd2_g, out=Xb)
                _v2_blas.ssyrk(alpha=1.0, a=Xb.T, beta=1.0, c=Gfb_g, lower=0, trans=0, overwrite_c=1)
                Hf += (Y8_g[ms[a0:a0+4096]].T @ Xb).T.astype(np.float64); sxf += Xb.sum(0, dtype=np.float64)
            Gall_g += Gfb_g; np.save(os.path.join(FIT_CACHE_DIR, f"gg_{fid}.npy"), Gfb_g)
            Hf_g.append(Hf); sxf_g.append(sxf); syf_g.append(Y8_g[ms].sum(0, dtype=np.float64)); nsf_g.append(len(ms))
        lams2_g = [4000., 14000., 42000.]; oof2_g = np.empty((N_tr, 24), np.float32)
        Hall_g, sxall_g, syall_g = sum(Hf_g), sum(sxf_g), sum(syf_g)
        for fid in range(4):
            ms = np.where(folds == fid)[0]; np.subtract(Gall_g, np.load(os.path.join(FIT_CACHE_DIR, f"gg_{fid}.npy")), out=Gfb_g); os.remove(os.path.join(FIT_CACHE_DIR, f"gg_{fid}.npy"))
            mk = _v2_solve_gram_multi(Gfb_g, Hall_g - Hf_g[fid], sxall_g - sxf_g[fid], syall_g - syf_g[fid], N_tr - nsf_g[fid], lams2_g, pen2_g, 0.020)
            Wc, bc = np.hstack([mk[l][0] for l in lams2_g]).astype(np.float32), np.concatenate([mk[l][1] for l in lams2_g]).astype(np.float32)
            for a0 in range(0, len(ms), 4096):
                Xb = (b_g2(ms[a0:a0+4096]) - mu2_g) * isd2_g; oof2_g[ms[a0:a0+4096]] = Xb @ Wc + bc
        fm2_g = _v2_solve_gram_multi(Gall_g, Hall_g, sxall_g, syall_g, N_tr, lams2_g, pen2_g, 0.020); del Gall_g, Gfb_g
        Wg_r, bg_r = np.hstack([fm2_g[l][0] for l in lams2_g]).astype(np.float32), np.concatenate([fm2_g[l][1] for l in lams2_g]).astype(np.float32)
        H_g_tr = np.hstack([Hlin_g, oof2_g]).astype(np.float32)
        nhm_g, nhs_g = nm_st(H_g_tr); nzm_g, nzs_g = nm_st(Eg)
        pk_g, vr_g = _v2_pack_active_mask(remap_g, V_raw_g)
        _v2_fast_savez(
            os.path.join(checkpoint_dir, "hl_v2_eng_g.npz"),
            lL_256=lL_256.astype(np.float16), lM_256=lM_256.astype(np.float16), lR_256=lR_256.astype(np.float16), mu_pot_256=mu_pot_256,
            pack_mask=pk_g, V_raw=vr_g, feat_scale=fs_g.astype(np.float16), w_sc16=wsc_g, w_q16=wq_g, b16=b16_g,
            mu_s=mu_sg, sd_s=sd_sg, H_mu=Hmu_g, H_sd=Hsd_g, C_g2=Cg2.astype(np.float16), g_params=gg_p,
            Wg2_eff=(Wg_r * isd2_g.T).astype(np.float16), bg2_eff=(bg_r - (mu2_g * isd2_g) @ Wg_r).ravel().astype(np.float32),
            norm_H_mu=nhm_g, norm_H_sd=nhs_g, norm_Z_mu=nzm_g, norm_Z_sd=nzs_g,
        )
        np.savez(os.path.join(FIT_CACHE_DIR, "v2_g_oof.npz"), H_tr=np.clip((H_g_tr - nhm_g)/nhs_g, -5., 5.), Z_tr=np.clip((Eg - nzm_g)/nzs_g, -5., 5.))

    cg = np.load(os.path.join(checkpoint_dir, "hl_v2_eng_g.npz"))
    lL_256 = np.ascontiguousarray(cg["lL_256"].astype(np.float32))
    lM_256 = np.ascontiguousarray(cg["lM_256"].astype(np.float32))
    lR_256 = np.ascontiguousarray(cg["lR_256"].astype(np.float32))
    mu_pot_256 = np.ascontiguousarray(cg["mu_pot_256"], np.float32)
    sig256 = np.hstack([lL_256[:, :4096], lM_256[:, :256], lR_256[:, :4096]]).astype(np.float32)
    sig256 -= sig256.mean(1, keepdims=True); sig256 /= (np.linalg.norm(sig256, axis=1, keepdims=True) + 1e-6)
    Up_s, sp_s, _ = np.linalg.svd(sig256, full_matrices=False)
    P_pwm12 = np.ascontiguousarray(Up_s[:, :12] * np.sqrt(np.maximum(sp_s[:12], 1e-3))[None, :], np.float32)

    # 3. Fit Engine K -> hl_v2_eng_k.npz
    if stage in ("all", "k"):
        m6_k, s6_k = _v2_build_pext64_masks(["XXX.XXX", "XXX..XXX", "XXX...XXX", "XXX.....XXX", "XX..XX..XX", "X.XXXX.X"], True)
        m7_k, s7_k = _v2_build_pext64_masks(["XXX.X.XXX", "XXX..X..XXX", "XX.XXX.XX", "XX..XXX..XX", "XX...XXX...XX"], True)
        m8_k, s8_k = _v2_build_pext64_masks(["XXXX.XXXX", "XXXX..XXXX", "XXXX....XXXX", "XXXX......XXXX", "XXXX.........XXXX", "XXX..XX..XXX", "XX..XXXX..XX"], True)
        V_raw_k = 3080584; df_k = np.zeros(V_raw_k, np.int32)
        lib2.mk_build_csr_cpp(_ptr(seq_tr), _ptr(rc_tr), N_tr, L, _ptr(c3), _ptr(c4), _ptr(c5), _ptr(c6), _ptr(c7), _ptr(c8), _ptr(c9), _ptr(c10), _ptr(c11), _ptr(m6_k), _ptr(s6_k), _ptr(m7_k), _ptr(s7_k), _ptr(m8_k), _ptr(s8_k), 0, _ptr(df_k), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), V_raw_k)
        rids_k = np.arange(V_raw_k); keep_k = np.where((rids_k >= 699720) & (rids_k < 2796872), df_k >= 10, df_k >= 5)
        D_act_k = int(keep_k.sum()); remap_k = np.full(V_raw_k, -1, np.int32); remap_k[keep_k] = np.arange(D_act_k, dtype=np.int32)
        df_act_k = df_k[keep_k].astype(np.float32); act_k = rids_k[keep_k]
        fs_k = (0.45 + 0.22 * np.log(float(N_tr) / (df_act_k + 10.0))).astype(np.float16).astype(np.float32)
        pen_k = np.where(act_k < 43848, 0.70, np.where(act_k < 699720, 1.00, 1.35)).astype(np.float32)
        rnnz_k = np.zeros(N_tr, np.int32)
        lib2.mk_build_csr_cpp(_ptr(seq_tr), _ptr(rc_tr), N_tr, L, _ptr(c3), _ptr(c4), _ptr(c5), _ptr(c6), _ptr(c7), _ptr(c8), _ptr(c9), _ptr(c10), _ptr(c11), _ptr(m6_k), _ptr(s6_k), _ptr(m7_k), _ptr(s7_k), _ptr(m8_k), _ptr(s8_k), 1, _ptr(rnnz_k), _ptr(remap_k), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), V_raw_k)
        indptr_k = np.zeros(N_tr + 1, np.int64); np.cumsum(rnnz_k, out=indptr_k[1:])
        idx_k = np.memmap(os.path.join(FIT_CACHE_DIR, "k_idx.bin"), mode="w+", dtype=np.int32, shape=(int(indptr_k[-1]),))
        dat_k = np.memmap(os.path.join(FIT_CACHE_DIR, "k_dat.bin"), mode="w+", dtype=np.uint16, shape=(int(indptr_k[-1]),))
        lib2.mk_build_csr_cpp(_ptr(seq_tr), _ptr(rc_tr), N_tr, L, _ptr(c3), _ptr(c4), _ptr(c5), _ptr(c6), _ptr(c7), _ptr(c8), _ptr(c9), _ptr(c10), _ptr(c11), _ptr(m6_k), _ptr(s6_k), _ptr(m7_k), _ptr(s7_k), _ptr(m8_k), _ptr(s8_k), 2, ct.c_void_p(0), _ptr(remap_k), _ptr(fs_k), _ptr(indptr_k), _ptr(idx_k), _ptr(dat_k), V_raw_k)
        Y8_k = np.ascontiguousarray(np.column_stack([d, h, d - 0.55*h, h - 0.45*d, np.maximum(0., d - 1.0), np.maximum(0., h - 1.0), np.minimum(0., d + 0.6), (d > 1.8).astype(np.float32)]), np.float32)
        lams_k = [0.85, 3.10]; Hlin_k = np.empty((N_tr, 16), np.float32); F256_k = np.empty((N_tr, 256), np.float32)
        E45_k, O45_k = np.empty((N_tr, 45, 48), np.float16), np.empty((N_tr, 45, 32), np.float16)
        E19_k, O19_k = np.empty((N_tr, 19, 64), np.float16), np.empty((N_tr, 19, 40), np.float16)
        for fid in range(4):
            tr_r, va_r = np.where(folds != fid)[0].astype(np.int32), np.where(folds == fid)[0].astype(np.int32)
            scf = float(len(tr_r)) / float(N_tr)
            rf = _v2_solve_pcg_multi_lam(lib2, indptr_k, idx_k, dat_k, tr_r, D_act_k, Y8_k, pen_k, sorted([l * scf for l in lams_k], reverse=True))
            for li, ld in enumerate(lams_k):
                Wf, bf = rf[ld * scf]; buf = np.empty((len(va_r), 8), np.float32)
                lib2.csr_matvec8_cpp(_ptr(indptr_k), _ptr(idx_k), _ptr(dat_k), _ptr(va_r), len(va_r), _ptr(Wf), _ptr(bf), _ptr(buf))
                Hlin_k[va_r, 8*li:8*(li+1)] = buf
            W0 = np.ascontiguousarray(rf[lams_k[0] * scf][0], np.float32); Bv = len(va_r)
            fb, e45, o45, e19, o19 = np.empty((Bv, 256), np.float32), np.empty((Bv, 45, 48), np.float32), np.empty((Bv, 45, 32), np.float32), np.empty((Bv, 19, 64), np.float32), np.empty((Bv, 19, 40), np.float32)
            lib2.extract_dual_29_69_cpp(_ptr(np.ascontiguousarray(seq_tr[va_r])), _ptr(np.ascontiguousarray(rc_tr[va_r])), Bv, L, _ptr(c3), _ptr(c4), _ptr(c5), _ptr(c6), _ptr(c7), _ptr(c8), _ptr(c9), _ptr(c10), _ptr(c11), _ptr(m6_k), _ptr(s6_k), _ptr(m7_k), _ptr(s7_k), _ptr(m8_k), _ptr(s8_k), _ptr(remap_k), _ptr(fs_k), _ptr(W0), _ptr(lL_256), _ptr(lM_256), _ptr(lR_256), _ptr(mu_pot_256), 256, _ptr(P_pwm12), _ptr(fb), _ptr(e45), _ptr(o45), _ptr(e19), _ptr(o19))
            F256_k[va_r] = fb; E45_k[va_r] = e45.astype(np.float16); O45_k[va_r] = o45.astype(np.float16); E19_k[va_r] = e19.astype(np.float16); O19_k[va_r] = o19.astype(np.float16)
        rall_k = _v2_solve_pcg_multi_lam(lib2, indptr_k, idx_k, dat_k, np.arange(N_tr, dtype=np.int32), D_act_k, Y8_k, pen_k, sorted(lams_k, reverse=True))
        W16_k, b16_k = np.hstack([rall_k[ld][0] for ld in lams_k]).astype(np.float32), np.concatenate([rall_k[ld][1] for ld in lams_k]).astype(np.float32)
        wsc_k, wq_k = _v2_quantize_rows_i8(W16_k, keep_frac=0.55, weight_vec=np.sqrt(df_act_k))
        del idx_k, dat_k
        os.remove(os.path.join(FIT_CACHE_DIR, "k_idx.bin")); os.remove(os.path.join(FIT_CACHE_DIR, "k_dat.bin"))

        def fit_sc_k(E_s, O_s, dek, dok, Kp, sd_i):
            Es, Os = E_s[::4].astype(np.float32), O_s[::4].astype(np.float32)
            mu_e = Es.mean(axis=(0, 1), keepdims=True).astype(np.float32); sd_e = np.maximum(Es.std(axis=(0, 1), keepdims=True), 1e-4).astype(np.float32)
            sd_o = np.maximum(np.sqrt((Os**2).mean(axis=(0, 1), keepdims=True)), 1e-4).astype(np.float32)
            Ef = np.clip((Es - mu_e)/sd_e, -5., 5.).reshape(-1, Es.shape[2]); Of = np.clip(Os / sd_o, -5., 5.).reshape(-1, Os.shape[2])
            ewe, eve = np.linalg.eigh((Ef.T @ Ef).astype(np.float64)/len(Ef) + 0.05*np.eye(Es.shape[2]))
            te = np.argsort(-ewe)[:dek]; Pe = np.ascontiguousarray(eve[:, te] * ((ewe[te]+0.04)**(-0.30))[None, :], np.float32)
            ewo, evo = np.linalg.eigh((Of.T @ Of).astype(np.float64)/len(Of) + 0.05*np.eye(Os.shape[2]))
            to = np.argsort(-ewo)[:dok]; Po = np.ascontiguousarray(evo[:, to] * ((ewo[to]+0.04)**(-0.30))[None, :], np.float32)
            rng_k = np.random.default_rng(sd_i)
            act_m = (np.abs(d) > 1.0) | (np.abs(h) > 1.0) | (np.abs(d - Hlin_k[:, 0]) > 1.25)
            ia, ib = np.where(act_m)[0], np.where(~act_m)[0]
            sel_s = np.sort(np.concatenate([rng_k.choice(ia, min(18000, len(ia)), replace=False), rng_k.choice(ib, min(4000, len(ib)), replace=False)]))
            E_sel, O_sel = E_s[sel_s].astype(np.float32), O_s[sel_s].astype(np.float32)
            top2 = np.argsort(-(E_sel[:, :, 8] + E_sel[:, :, 9] + 0.8*(E_sel[:, :, 16] + E_sel[:, :, 17])), axis=1)[:, :2]
            rr = np.arange(len(sel_s))[:, None]
            E_pk = np.clip((E_sel[rr, top2] - mu_e)/sd_e, -5., 5.).reshape(-1, Es.shape[2]) @ Pe
            O_pk = np.clip(O_sel[rr, top2] / sd_o, -5., 5.).reshape(-1, Os.shape[2]) @ Po
            C = _v2_euclidean_kmeans(np.vstack([np.hstack([E_pk, O_pk]), np.hstack([E_pk, -O_pk])]), Kp, n_iter=7, seed=sd_i+7).astype(np.float16).astype(np.float32)
            CET, COT, cn2 = np.ascontiguousarray(C[:, :dek].T, np.float32), np.ascontiguousarray(C[:, dek:].T, np.float32), np.ascontiguousarray((C**2).sum(1), np.float32)
            med = float(np.median(np.maximum(0.0, ((E_pk[:2048]**2).sum(1)+(O_pk[:2048]**2).sum(1))[:, None] + cn2[None, :] - 2.0*(E_pk[:2048]@CET + O_pk[:2048]@COT))))
            return mu_e, sd_e, sd_o, Pe, Po, C, CET, COT, cn2, 0.62/max(med, 1.0), 1.90/max(med, 1.0)

        sc45 = fit_sc_k(E45_k, O45_k, 38, 24, 768, 6101); sc19 = fit_sc_k(E19_k, O19_k, 52, 32, 1792, 6202)
        hlmu_k, hlsd_k = Hlin_k.mean(0, keepdims=True), np.maximum(Hlin_k.std(0, keepdims=True), 1e-5)
        fmu_k, fsd_k = F256_k.mean(0, keepdims=True), np.maximum(F256_k.std(0, keepdims=True), 1e-4)
        Hln_k, Fn_k = ((Hlin_k - hlmu_k)/hlsd_k).astype(np.float32), np.clip((F256_k - fmu_k)/fsd_k, -5., 5.).astype(np.float32)

        def b_k2(idx):
            def evs(E_s, O_s, Wc, Kp, sc, m2w):
                mu_e, sd_e, sd_o, Pe, Po, _, CET, COT, cn2, g1, g2 = sc
                B = len(idx); eb, ob = E_s[idx].astype(np.float32), O_s[idx].astype(np.float32)
                ew = np.ascontiguousarray(np.clip((eb - mu_e)/sd_e, -5., 5.).reshape(B*Wc, eb.shape[2]) @ Pe, np.float32)
                ow = np.ascontiguousarray(np.clip(ob / sd_o, -5., 5.).reshape(B*Wc, ob.shape[2]) @ Po, np.float32)
                wn = np.ascontiguousarray((ew**2).sum(1)+(ow**2).sum(1), np.float32); fo = np.empty((B, (2 if m2w else 4)*Kp), np.float32)
                lib2.pool_oddwin_summit_cpp(_ptr(np.ascontiguousarray(ew@CET)), _ptr(np.ascontiguousarray(ow@COT)), _ptr(wn), _ptr(cn2), B, Wc, Kp, ct.c_float(g1), ct.c_float(g2), m2w, _ptr(fo))
                return fo
            return np.ascontiguousarray(np.hstack([Hln_k[idx], Fn_k[idx], evs(E45_k, O45_k, 45, 768, sc45, 1), evs(E19_k, O19_k, 19, 1792, sc19, 0)]), np.float32)

        sub_k = b_k2(np.linspace(0, N_tr-1, 2048, dtype=np.int32))
        mu0_k, isd0_k = sub_k.mean(0, keepdims=True).astype(np.float32), (np.float32(1.0)/np.sqrt(sub_k.var(0, keepdims=True)+0.008)).astype(np.float32)
        sbmu_k, sbsd_k = sub_k[:, 16:].mean(0, keepdims=True).astype(np.float32), (sub_k[:, 16:].std(0, keepdims=True)+1e-4).astype(np.float32)
        Xsub_k = ((b_k2(np.linspace(0, N_tr-1, 8192, dtype=np.int32))[:, 16:] - sbmu_k) / sbsd_k).astype(np.float64)
        ewz_k, evz_k = _v2_fast_top_eigh((Xsub_k.T @ Xsub_k)/len(Xsub_k) + 0.05*np.eye(Xsub_k.shape[1]), 256, seed=6303)
        Pz_k = (evz_k * ((ewz_k + 0.04)**(-0.30))[None, :]).astype(np.float16); bz_k = np.zeros(256, np.float32)
        Y14_k = np.column_stack([d, h, d - 0.55*h, 0.5*(d+h), np.maximum(0., d-0.8), np.maximum(0., h-0.8), np.maximum(0., d-1.9), np.maximum(0., h-1.9), np.minimum(0., d+0.6), np.minimum(0., h+0.6), (d>0.6).astype(np.float32), (h>0.6).astype(np.float32), (d>1.8).astype(np.float32), (h>1.8).astype(np.float32)]).astype(np.float32)
        Dk2 = 8976; pen2_k = np.ones(Dk2, np.float32); pen2_k[:16] = 0.20; pen2_k[16:272] = 0.55; pen2_k[272 + 2*768 + 3*1792:] = 1.30
        Gall_k, Gfb_k = np.zeros((Dk2, Dk2), np.float32, order="F"), np.zeros((Dk2, Dk2), np.float32, order="F")
        Hf_k, sxf_k, syf_k, nsf_k = [], [], [], []; Z_k_tr = np.empty((N_tr, 256), np.float32)
        for fid in range(4):
            ms = np.where(folds == fid)[0]; Gfb_k.fill(0.0); Hf = np.zeros((Dk2, 14), np.float64); sxf = np.zeros(Dk2, np.float64)
            for a0 in range(0, len(ms), 4096):
                Xb = b_k2(ms[a0:a0+4096]); Z_k_tr[ms[a0:a0+4096]] = ((Xb[:, 16:] - sbmu_k)/sbsd_k) @ Pz_k.astype(np.float32)
                np.subtract(Xb, mu0_k, out=Xb); np.multiply(Xb, isd0_k, out=Xb)
                _v2_blas.ssyrk(alpha=1.0, a=Xb.T, beta=1.0, c=Gfb_k, lower=0, trans=0, overwrite_c=1)
                Hf += (Y14_k[ms[a0:a0+4096]].T @ Xb).T.astype(np.float64); sxf += Xb.sum(0, dtype=np.float64)
            Gall_k += Gfb_k; np.save(os.path.join(FIT_CACHE_DIR, f"gk_{fid}.npy"), Gfb_k)
            Hf_k.append(Hf); sxf_k.append(sxf); syf_k.append(Y14_k[ms].sum(0, dtype=np.float64)); nsf_k.append(len(ms))
        lams2_k = [16000., 52000.]; oof2_k = np.empty((N_tr, 28), np.float32)
        Hall_k, sxall_k, syall_k = sum(Hf_k), sum(sxf_k), sum(syf_k)
        for fid in range(4):
            ms = np.where(folds == fid)[0]; np.subtract(Gall_k, np.load(os.path.join(FIT_CACHE_DIR, f"gk_{fid}.npy")), out=Gfb_k); os.remove(os.path.join(FIT_CACHE_DIR, f"gk_{fid}.npy"))
            mk = _v2_solve_gram_multi(Gfb_k, Hall_k - Hf_k[fid], sxall_k - sxf_k[fid], syall_k - syf_k[fid], N_tr - nsf_k[fid], lams2_k, pen2_k)
            Wc, bc = np.hstack([mk[l][0] for l in lams2_k]).astype(np.float32), np.concatenate([mk[l][1] for l in lams2_k]).astype(np.float32)
            for a0 in range(0, len(ms), 4096):
                oof2_k[ms[a0:a0+4096]] = ((b_k2(ms[a0:a0+4096]) - mu0_k) * isd0_k) @ Wc + bc
        fm2_k = _v2_solve_gram_multi(Gall_k, Hall_k, sxall_k, syall_k, N_tr, lams2_k, pen2_k); del Gall_k, Gfb_k
        Wk_r, bk_r = np.hstack([fm2_k[l][0] for l in lams2_k]).astype(np.float32), np.concatenate([fm2_k[l][1] for l in lams2_k]).astype(np.float32)
        H_k_tr = np.hstack([Hlin_k, oof2_k]).astype(np.float32)
        nhm_k, nhs_k = nm_st(H_k_tr); nfm_k, nfs_k = nm_st(Fn_k); nzm_k, nzs_k = nm_st(Z_k_tr)
        pk_k, vr_k = _v2_pack_active_mask(remap_k, V_raw_k)
        _v2_fast_savez(
            os.path.join(checkpoint_dir, "hl_v2_eng_k.npz"),
            P_pwm12=P_pwm12, pack_mask=pk_k, V_raw=vr_k, feat_scale=fs_k.astype(np.float16), w_sc16=wsc_k, w_q16=wq_k, b16=b16_k,
            hl_mu=hlmu_k, hl_sd=hlsd_k, f_mu=fmu_k, f_sd=fsd_k,
            mu_e45=sc45[0], sd_e45=sc45[1], sd_o45=sc45[2], Pe45=sc45[3], Po45=sc45[4], C45=sc45[5].astype(np.float16), g45=np.array([sc45[9], sc45[10]], np.float32),
            mu_e19=sc19[0], sd_e19=sc19[1], sd_o19=sc19[2], Pe19=sc19[3], Po19=sc19[4], C19=sc19[5].astype(np.float16), g19=np.array([sc19[9], sc19[10]], np.float32),
            sb_mu=sbmu_k, sb_sd=sbsd_k, Pz256=Pz_k, bz256=bz_k,
            Wk2_eff=(Wk_r * isd0_k.T).astype(np.float16), bk2_eff=(bk_r - (mu0_k * isd0_k) @ Wk_r).ravel().astype(np.float32),
            norm_H_mu=nhm_k, norm_H_sd=nhs_k, norm_F_mu=nfm_k, norm_F_sd=nfs_k, norm_Z_mu=nzm_k, norm_Z_sd=nzs_k,
        )
        np.savez(os.path.join(FIT_CACHE_DIR, "v2_k_oof.npz"), H_tr=np.clip((H_k_tr - nhm_k)/nhs_k, -5., 5.), F_tr=np.clip((Fn_k - nfm_k)/nfs_k, -5., 5.), Z_tr=np.clip((Z_k_tr - nzm_k)/nzs_k, -5., 5.))

    # 4. Fit Engine J -> hl_v2_eng_j.npz
    if stage in ("all", "j"):
        m6s_j, s6s_j = _v2_build_pext64_masks(["XXX.XXX", "XXX..XXX", "XXX...XXX", "XXX.....XXX"], True)
        m6a_j, s6a_j = _v2_build_pext64_masks(["XXXXX.X", "XXXX.XX", "XXXX..XX", "XXX.X.XX"], False)
        m7s_j, s7s_j = _v2_build_pext64_masks(["XXX.X.XXX", "XX..XXX..XX"], True)
        m7a_j, s7a_j = _v2_build_pext64_masks(["XXXXXX.X", "XXXXX.XX", "XXXX.XXX", "XXXXX..XX", "XXXX..XXX", "XXXX.X.XX"], False)
        m8s_j, s8s_j = _v2_build_pext64_masks(["XXXX...XXXX", "XXXX.....XXXX", "XXXX........XXXX", "XXXX..........XXXX", "XXXX.............XXXX", "XXXX................XXXX", "XXXX..................XXXX", "XXXX....................XXXX", "XXXX.......................XXXX", "XXX.X.........X.XXX"], True)
        m8a_j, s8a_j = _v2_build_pext64_masks(["XXXXX....XXX", "XXXXX........XXX", "XXXXX.............XXX", "XXXXX................XXX", "XXXXX...................XXX", "XXXXX......................XXX"], False)
        V_raw_j = 1561256; df_j = np.zeros(V_raw_j, np.int32)
        lib2.hj_build_csr_cpp(_ptr(seq_tr), _ptr(rc_tr), N_tr, L, _ptr(c4), _ptr(c5), _ptr(c6), _ptr(c7), _ptr(c8), _ptr(c9), _ptr(c10), _ptr(m6s_j), _ptr(s6s_j), _ptr(m6a_j), _ptr(s6a_j), _ptr(m7s_j), _ptr(s7s_j), _ptr(m7a_j), _ptr(s7a_j), _ptr(m8s_j), _ptr(s8s_j), _ptr(m8a_j), _ptr(s8a_j), 0, _ptr(df_j), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), V_raw_j)
        rids_j = np.arange(V_raw_j)
        keep_j = np.where(rids_j >= 839080, (df_j >= 8) & (df_j <= 2500), np.where(rids_j >= 724392, (df_j >= 10) & (df_j <= 3500), np.where(rids_j >= 699688, (df_j >= 10) & (df_j <= 8000), df_j >= 5)))
        D_act_j = int(keep_j.sum()); remap_j = np.full(V_raw_j, -1, np.int32); remap_j[keep_j] = np.arange(D_act_j, dtype=np.int32)
        df_act_j = df_j[keep_j].astype(np.float32); act_j = rids_j[keep_j]
        fs_j = (0.45 + 0.22 * np.log(float(N_tr) / (df_act_j + 10.0))).astype(np.float16).astype(np.float32)
        pen_j = np.where(act_j < 43816, 0.70, np.where(act_j < 839080, 1.00, 1.35)).astype(np.float32)
        rnnz_j = np.zeros(N_tr, np.int32)
        lib2.hj_build_csr_cpp(_ptr(seq_tr), _ptr(rc_tr), N_tr, L, _ptr(c4), _ptr(c5), _ptr(c6), _ptr(c7), _ptr(c8), _ptr(c9), _ptr(c10), _ptr(m6s_j), _ptr(s6s_j), _ptr(m6a_j), _ptr(s6a_j), _ptr(m7s_j), _ptr(s7s_j), _ptr(m7a_j), _ptr(s7a_j), _ptr(m8s_j), _ptr(s8s_j), _ptr(m8a_j), _ptr(s8a_j), 1, _ptr(rnnz_j), _ptr(remap_j), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), V_raw_j)
        indptr_j = np.zeros(N_tr + 1, np.int64); np.cumsum(rnnz_j, out=indptr_j[1:])
        idx_j = np.memmap(os.path.join(FIT_CACHE_DIR, "j_idx.bin"), mode="w+", dtype=np.int32, shape=(int(indptr_j[-1]),))
        dat_j = np.memmap(os.path.join(FIT_CACHE_DIR, "j_dat.bin"), mode="w+", dtype=np.uint16, shape=(int(indptr_j[-1]),))
        lib2.hj_build_csr_cpp(_ptr(seq_tr), _ptr(rc_tr), N_tr, L, _ptr(c4), _ptr(c5), _ptr(c6), _ptr(c7), _ptr(c8), _ptr(c9), _ptr(c10), _ptr(m6s_j), _ptr(s6s_j), _ptr(m6a_j), _ptr(s6a_j), _ptr(m7s_j), _ptr(s7s_j), _ptr(m7a_j), _ptr(s7a_j), _ptr(m8s_j), _ptr(s8s_j), _ptr(m8a_j), _ptr(s8a_j), 2, ct.c_void_p(0), _ptr(remap_j), _ptr(fs_j), _ptr(indptr_j), _ptr(idx_j), _ptr(dat_j), V_raw_j)
        Y8_j = np.ascontiguousarray(np.column_stack([d, h, d - 0.55*h, h - 0.45*d, np.maximum(0., d - 1.2), np.maximum(0., h - 1.2), np.minimum(0., d + 0.5), (d > 1.8).astype(np.float32)]), np.float32)
        lams_j = [0.95, 3.40]; Hlin_j = np.empty((N_tr, 16), np.float32); F256_j = np.empty((N_tr, 256), np.float32)
        E26_j, O26_j = np.empty((N_tr, 26, 64), np.float16), np.empty((N_tr, 26, 40), np.float16)
        for fid in range(4):
            tr_r, va_r = np.where(folds != fid)[0].astype(np.int32), np.where(folds == fid)[0].astype(np.int32)
            scf = float(len(tr_r)) / float(N_tr)
            rf = _v2_solve_pcg_multi_lam(lib2, indptr_j, idx_j, dat_j, tr_r, D_act_j, Y8_j, pen_j, sorted([l * scf for l in lams_j], reverse=True))
            for li, ld in enumerate(lams_j):
                Wf, bf = rf[ld * scf]; buf = np.empty((len(va_r), 8), np.float32)
                lib2.csr_matvec8_cpp(_ptr(indptr_j), _ptr(idx_j), _ptr(dat_j), _ptr(va_r), len(va_r), _ptr(Wf), _ptr(bf), _ptr(buf))
                Hlin_j[va_r, 8*li:8*(li+1)] = buf
            W0 = np.ascontiguousarray(rf[lams_j[0] * scf][0], np.float32); Bv = len(va_r)
            fb, eb, ob = np.empty((Bv, 256), np.float32), np.empty((Bv, 26, 64), np.float32), np.empty((Bv, 26, 40), np.float32)
            lib2.extract_26x49_helical_cpp(_ptr(np.ascontiguousarray(seq_tr[va_r])), _ptr(np.ascontiguousarray(rc_tr[va_r])), Bv, L, _ptr(c4), _ptr(c5), _ptr(c6), _ptr(c7), _ptr(c8), _ptr(c9), _ptr(c10), _ptr(m6s_j), _ptr(s6s_j), _ptr(m6a_j), _ptr(s6a_j), _ptr(m7s_j), _ptr(s7s_j), _ptr(m7a_j), _ptr(s7a_j), _ptr(m8s_j), _ptr(s8s_j), _ptr(m8a_j), _ptr(s8a_j), _ptr(remap_j), _ptr(fs_j), _ptr(W0), _ptr(lL_256), _ptr(lM_256), _ptr(lR_256), _ptr(mu_pot_256), 256, _ptr(P_pwm12), _ptr(fb), _ptr(eb), _ptr(ob))
            F256_j[va_r] = fb; E26_j[va_r] = eb.astype(np.float16); O26_j[va_r] = ob.astype(np.float16)
        rall_j = _v2_solve_pcg_multi_lam(lib2, indptr_j, idx_j, dat_j, np.arange(N_tr, dtype=np.int32), D_act_j, Y8_j, pen_j, sorted(lams_j, reverse=True))
        W16_j, b16_j = np.hstack([rall_j[ld][0] for ld in lams_j]).astype(np.float32), np.concatenate([rall_j[ld][1] for ld in lams_j]).astype(np.float32)
        wsc_j, wq_j = _v2_quantize_rows_i8(W16_j, keep_frac=0.70, weight_vec=np.sqrt(df_act_j))
        del idx_j, dat_j
        os.remove(os.path.join(FIT_CACHE_DIR, "j_idx.bin")); os.remove(os.path.join(FIT_CACHE_DIR, "j_dat.bin"))

        Es_j, Os_j = E26_j[::4].astype(np.float32), O26_j[::4].astype(np.float32)
        mue_j, sde_j = Es_j.mean(axis=(0, 1), keepdims=True).astype(np.float32), np.maximum(Es_j.std(axis=(0, 1), keepdims=True), 1e-4).astype(np.float32)
        sdo_j = np.maximum(np.sqrt((Os_j**2).mean(axis=(0, 1), keepdims=True)), 1e-4).astype(np.float32)
        Ef_j = np.clip((Es_j - mue_j)/sde_j, -5., 5.).reshape(-1, 64); Of_j = np.clip(Os_j / sdo_j, -5., 5.).reshape(-1, 40)
        ewe_j, eve_j = np.linalg.eigh((Ef_j.T @ Ef_j).astype(np.float64)/len(Ef_j) + 0.05*np.eye(64)); t52 = np.argsort(-ewe_j)[:52]; Pe52 = np.ascontiguousarray(eve_j[:, t52]*((ewe_j[t52]+0.04)**(-0.30))[None, :], np.float32)
        ewo_j, evo_j = np.linalg.eigh((Of_j.T @ Of_j).astype(np.float64)/len(Of_j) + 0.05*np.eye(40)); t32 = np.argsort(-ewo_j)[:32]; Po32 = np.ascontiguousarray(evo_j[:, t32]*((ewo_j[t32]+0.04)**(-0.30))[None, :], np.float32)
        rng_j = np.random.default_rng(2051)
        act_m = (np.abs(d) > 1.0) | (np.abs(h) > 1.0) | (np.abs(d - Hlin_j[:, 0]) > 1.25)
        ia, ib = np.where(act_m)[0], np.where(~act_m)[0]
        sel_j = np.sort(np.concatenate([rng_j.choice(ia, min(18000, len(ia)), replace=False), rng_j.choice(ib, min(4000, len(ib)), replace=False)]))
        Esel_j, Osel_j = E26_j[sel_j].astype(np.float32), O26_j[sel_j].astype(np.float32)
        top2_j = np.argsort(-(Esel_j[:, :, 8] + Esel_j[:, :, 9] + 0.8*(Esel_j[:, :, 16] + Esel_j[:, :, 17]) + 0.6*(Esel_j[:, :, 40] + Esel_j[:, :, 41])), axis=1)[:, :2]
        rr_j = np.arange(len(sel_j))[:, None]
        Epk_j = np.clip((Esel_j[rr_j, top2_j] - mue_j)/sde_j, -5., 5.).reshape(-1, 64) @ Pe52
        Opk_j = np.clip(Osel_j[rr_j, top2_j] / sdo_j, -5., 5.).reshape(-1, 40) @ Po32
        C2_j = _v2_euclidean_kmeans(np.vstack([np.hstack([Epk_j, Opk_j]), np.hstack([Epk_j, -Opk_j])]), 2176, n_iter=8, seed=5102).astype(np.float16).astype(np.float32)
        C2_ET, C2_OT, c2_n2 = np.ascontiguousarray(C2_j[:, :52].T, np.float32), np.ascontiguousarray(C2_j[:, 52:].T, np.float32), np.ascontiguousarray((C2_j**2).sum(1), np.float32)
        med2_j = float(np.median(np.maximum(0.0, ((Epk_j[:2048]**2).sum(1)+(Opk_j[:2048]**2).sum(1))[:, None] + c2_n2[None, :] - 2.0*(Epk_j[:2048]@C2_ET + Opk_j[:2048]@C2_OT))))
        gj_p = np.array([0.62/max(med2_j, 1.0), 1.90/max(med2_j, 1.0)], np.float32)
        hlmu_j, hlsd_j = Hlin_j.mean(0, keepdims=True), np.maximum(Hlin_j.std(0, keepdims=True), 1e-5)
        fmu_j, fsd_j = F256_j.mean(0, keepdims=True), np.maximum(F256_j.std(0, keepdims=True), 1e-4)
        Hln_j, Fn_j = ((Hlin_j - hlmu_j)/hlsd_j).astype(np.float32), np.clip((F256_j - fmu_j)/fsd_j, -5., 5.).astype(np.float32)

        def b_j2(idx):
            B = len(idx); eb, ob = E26_j[idx].astype(np.float32), O26_j[idx].astype(np.float32)
            en = np.ascontiguousarray(((eb[:, :, 8]-mue_j[0,0,8])/sde_j[0,0,8]) + ((eb[:, :, 9]-mue_j[0,0,9])/sde_j[0,0,9]) + 0.5*((eb[:, :, 24]-mue_j[0,0,24])/sde_j[0,0,24]) + 0.5*((eb[:, :, 25]-mue_j[0,0,25])/sde_j[0,0,25]), np.float32)
            ew = np.ascontiguousarray(np.clip((eb - mue_j)/sde_j, -5., 5.).reshape(B*26, 64) @ Pe52, np.float32)
            ow = np.ascontiguousarray(np.clip(ob / sdo_j, -5., 5.).reshape(B*26, 40) @ Po32, np.float32)
            wn = np.ascontiguousarray((ew**2).sum(1)+(ow**2).sum(1), np.float32); f2 = np.empty((B, 4*2176), np.float32); zp = np.empty((B, 52), np.float32)
            lib2.pool_26x49_summit_cpp(_ptr(ew), _ptr(en), _ptr(np.ascontiguousarray(ew@C2_ET)), _ptr(np.ascontiguousarray(ow@C2_OT)), _ptr(wn), _ptr(c2_n2), B, 52, 2176, ct.c_float(gj_p[0]), ct.c_float(gj_p[1]), _ptr(f2), _ptr(zp))
            return np.ascontiguousarray(np.hstack([Hln_j[idx], Fn_j[idx], f2]), np.float32), zp

        sub_j, _ = b_j2(np.linspace(0, N_tr-1, 2048, dtype=np.int32))
        mu0_j, isd0_j = sub_j.mean(0, keepdims=True).astype(np.float32), (np.float32(1.0)/np.sqrt(sub_j.var(0, keepdims=True)+0.008)).astype(np.float32)
        sbmu_j, sbsd_j = sub_j[:, 16:].mean(0, keepdims=True).astype(np.float32), (sub_j[:, 16:].std(0, keepdims=True)+1e-4).astype(np.float32)
        Xj_c, zp_c = b_j2(np.linspace(0, N_tr-1, 8192, dtype=np.int32))
        Xsub_j = np.hstack([(Xj_c[:, 16:] - sbmu_j)/sbsd_j, zp_c]).astype(np.float64)
        ewz_j, evz_j = _v2_fast_top_eigh((Xsub_j.T @ Xsub_j)/len(Xsub_j) + 0.05*np.eye(Xsub_j.shape[1]), 256, seed=5303)
        Pz_j = (evz_j * ((ewz_j + 0.04)**(-0.30))[None, :]).astype(np.float16); bz_j = np.zeros(256, np.float32)
        Y14_j = np.column_stack([d, h, d - 0.55*h, 0.5*(d+h), np.maximum(0., d-0.8), np.maximum(0., h-0.8), np.maximum(0., d-1.9), np.maximum(0., h-1.9), np.minimum(0., d+0.6), np.minimum(0., h+0.6), (d>0.6).astype(np.float32), (h>0.6).astype(np.float32), (d>1.8).astype(np.float32), (h>1.8).astype(np.float32)]).astype(np.float32)
        Dj2 = 8976; pen2_j = np.ones(Dj2, np.float32); pen2_j[:16] = 0.20; pen2_j[16:272] = 0.55; pen2_j[272 + 3*2176:] = 1.30
        Gall_j, Gfb_j = np.zeros((Dj2, Dj2), np.float32, order="F"), np.zeros((Dj2, Dj2), np.float32, order="F")
        Hf_j, sxf_j, syf_j, nsf_j = [], [], [], []; Z_j_tr = np.empty((N_tr, 256), np.float32)
        for fid in range(4):
            ms = np.where(folds == fid)[0]; Gfb_j.fill(0.0); Hf = np.zeros((Dj2, 14), np.float64); sxf = np.zeros(Dj2, np.float64)
            for a0 in range(0, len(ms), 4096):
                Xb, zpb = b_j2(ms[a0:a0+4096]); Z_j_tr[ms[a0:a0+4096]] = np.hstack([(Xb[:, 16:] - sbmu_j)/sbsd_j, zpb]) @ Pz_j.astype(np.float32)
                np.subtract(Xb, mu0_j, out=Xb); np.multiply(Xb, isd0_j, out=Xb)
                _v2_blas.ssyrk(alpha=1.0, a=Xb.T, beta=1.0, c=Gfb_j, lower=0, trans=0, overwrite_c=1)
                Hf += (Y14_j[ms[a0:a0+4096]].T @ Xb).T.astype(np.float64); sxf += Xb.sum(0, dtype=np.float64)
            Gall_j += Gfb_j; np.save(os.path.join(FIT_CACHE_DIR, f"gj_{fid}.npy"), Gfb_j)
            Hf_j.append(Hf); sxf_j.append(sxf); syf_j.append(Y14_j[ms].sum(0, dtype=np.float64)); nsf_j.append(len(ms))
        lams2_j = [16000., 52000.]; oof2_j = np.empty((N_tr, 28), np.float32)
        Hall_j, sxall_j, syall_j = sum(Hf_j), sum(sxf_j), sum(syf_j)
        for fid in range(4):
            ms = np.where(folds == fid)[0]; np.subtract(Gall_j, np.load(os.path.join(FIT_CACHE_DIR, f"gj_{fid}.npy")), out=Gfb_j); os.remove(os.path.join(FIT_CACHE_DIR, f"gj_{fid}.npy"))
            mk = _v2_solve_gram_multi(Gfb_j, Hall_j - Hf_j[fid], sxall_j - sxf_j[fid], syall_j - syf_j[fid], N_tr - nsf_j[fid], lams2_j, pen2_j)
            Wc, bc = np.hstack([mk[l][0] for l in lams2_j]).astype(np.float32), np.concatenate([mk[l][1] for l in lams2_j]).astype(np.float32)
            for a0 in range(0, len(ms), 4096):
                Xb, _ = b_j2(ms[a0:a0+4096]); oof2_j[ms[a0:a0+4096]] = ((Xb - mu0_j) * isd0_j) @ Wc + bc
        fm2_j = _v2_solve_gram_multi(Gall_j, Hall_j, sxall_j, syall_j, N_tr, lams2_j, pen2_j); del Gall_j, Gfb_j
        Wj_r, bj_r = np.hstack([fm2_j[l][0] for l in lams2_j]).astype(np.float32), np.concatenate([fm2_j[l][1] for l in lams2_j]).astype(np.float32)
        H_j_tr = np.hstack([Hlin_j, oof2_j]).astype(np.float32)
        nhm_j, nhs_j = nm_st(H_j_tr); nfm_j, nfs_j = nm_st(Fn_j); nzm_j, nzs_j = nm_st(Z_j_tr)
        pk_j, vr_j = _v2_pack_active_mask(remap_j, V_raw_j)
        _v2_fast_savez(
            os.path.join(checkpoint_dir, "hl_v2_eng_j.npz"),
            P_pwm12=P_pwm12, pack_mask=pk_j, V_raw=vr_j, feat_scale=fs_j.astype(np.float16), w_sc16=wsc_j, w_q16=wq_j, b16=b16_j,
            hl_mu=hlmu_j, hl_sd=hlsd_j, f_mu=fmu_j, f_sd=fsd_j,
            mu_e=mue_j, sd_e=sde_j, sd_o=sdo_j, Pe52=Pe52, Po32=Po32, C2=C2_j.astype(np.float16), g2=gj_p,
            sb_mu=sbmu_j, sb_sd=sbsd_j, Pz256=Pz_j, bz256=bz_j,
            Wj2_eff=(Wj_r * isd0_j.T).astype(np.float16), bj2_eff=(bj_r - (mu0_j * isd0_j) @ Wj_r).ravel().astype(np.float32),
            norm_H_mu=nhm_j, norm_H_sd=nhs_j, norm_F_mu=nfm_j, norm_F_sd=nfs_j, norm_Z_mu=nzm_j, norm_Z_sd=nzs_j,
        )
        np.savez(os.path.join(FIT_CACHE_DIR, "v2_j_oof.npz"), H_tr=np.clip((H_j_tr - nhm_j)/nhs_j, -5., 5.), F_tr=np.clip((Fn_j - nfm_j)/nfs_j, -5., 5.), Z_tr=np.clip((Z_j_tr - nzm_j)/nzs_j, -5., 5.))

    # 5. Fit Engine F -> hl_v2_eng_f.npz
    if stage in ("all", "f"):
        p6_f, s6_f = _v2_build_pext32_masks(["XXX.XXX", "XXX..XXX", "XXX....XXX", "XX..XX..XX"])
        p7_f, s7_f = _v2_build_pext32_masks(["XXX.X.XXX", "XXX..X..XXX", "XX.XXX.XX", "XX..XXX..XX"])
        p8_f, s8_f = _v2_build_pext32_masks(["XXXX.XXXX", "XXXX..XXXX", "XXXX....XXXX", "XXXX......XXXX", "XXX..XX..XXX", "XX..XXXX..XX"])
        V_raw_f = 3240480; df_f = np.zeros(V_raw_f, np.int32)
        lib2.mg_build_csr_cpp(_ptr(seq_tr), _ptr(rc_tr), N_tr, L, _ptr(c3), _ptr(c4), _ptr(c5), _ptr(c6), _ptr(c7), _ptr(c8), _ptr(c9), _ptr(c10), _ptr(c11), _ptr(p6_f), _ptr(s6_f), _ptr(p7_f), _ptr(s7_f), _ptr(p8_f), _ptr(s8_f), 0, _ptr(df_f), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), V_raw_f)
        rids_f = np.arange(V_raw_f); keep_f = np.where((rids_f >= 896544) & (rids_f < 2993696), df_f >= 10, df_f >= 5)
        D_act_f = int(keep_f.sum()); remap_f = np.full(V_raw_f, -1, np.int32); remap_f[keep_f] = np.arange(D_act_f, dtype=np.int32)
        df_act_f = df_f[keep_f].astype(np.float32); act_f = rids_f[keep_f]
        fs_f = (0.45 + 0.22 * np.log(float(N_tr) / (df_act_f + 10.0))).astype(np.float16).astype(np.float32)
        pen_f = np.where(act_f < 109600, 0.70, np.where(act_f < 896544, 1.00, 1.35)).astype(np.float32)
        rnnz_f = np.zeros(N_tr, np.int32)
        lib2.mg_build_csr_cpp(_ptr(seq_tr), _ptr(rc_tr), N_tr, L, _ptr(c3), _ptr(c4), _ptr(c5), _ptr(c6), _ptr(c7), _ptr(c8), _ptr(c9), _ptr(c10), _ptr(c11), _ptr(p6_f), _ptr(s6_f), _ptr(p7_f), _ptr(s7_f), _ptr(p8_f), _ptr(s8_f), 1, _ptr(rnnz_f), _ptr(remap_f), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), ct.c_void_p(0), V_raw_f)
        indptr_f = np.zeros(N_tr + 1, np.int64); np.cumsum(rnnz_f, out=indptr_f[1:])
        idx_f = np.memmap(os.path.join(FIT_CACHE_DIR, "f_idx.bin"), mode="w+", dtype=np.int32, shape=(int(indptr_f[-1]),))
        dat_f = np.memmap(os.path.join(FIT_CACHE_DIR, "f_dat.bin"), mode="w+", dtype=np.uint16, shape=(int(indptr_f[-1]),))
        lib2.mg_build_csr_cpp(_ptr(seq_tr), _ptr(rc_tr), N_tr, L, _ptr(c3), _ptr(c4), _ptr(c5), _ptr(c6), _ptr(c7), _ptr(c8), _ptr(c9), _ptr(c10), _ptr(c11), _ptr(p6_f), _ptr(s6_f), _ptr(p7_f), _ptr(s7_f), _ptr(p8_f), _ptr(s8_f), 2, ct.c_void_p(0), _ptr(remap_f), _ptr(fs_f), _ptr(indptr_f), _ptr(idx_f), _ptr(dat_f), V_raw_f)
        Y8_f = np.ascontiguousarray(np.column_stack([d, h, np.maximum(0., d - 0.9), np.maximum(0., h - 0.9), np.maximum(0., d - 2.1), np.maximum(0., h - 2.1), np.minimum(0., d + 0.7), np.minimum(0., h + 0.7)]), np.float32)
        lams_f = [0.85, 3.20]; Hlin_f = np.empty((N_tr, 16), np.float32); Xfld_f = np.empty((N_tr, 520), np.float32); S15_f = np.empty((N_tr, 15, 24), np.float32)
        for fid in range(4):
            tr_r, va_r = np.where(folds != fid)[0].astype(np.int32), np.where(folds == fid)[0].astype(np.int32)
            scf = float(len(tr_r)) / float(N_tr)
            rf = _v2_solve_pcg_multi_lam(lib2, indptr_f, idx_f, dat_f, tr_r, D_act_f, Y8_f, pen_f, sorted([l * scf for l in lams_f], reverse=True))
            for li, ld in enumerate(lams_f):
                Wf, bf = rf[ld * scf]; buf = np.empty((len(va_r), 8), np.float32)
                lib2.csr_matvec8_cpp(_ptr(indptr_f), _ptr(idx_f), _ptr(dat_f), _ptr(va_r), len(va_r), _ptr(Wf), _ptr(bf), _ptr(buf))
                Hlin_f[va_r, 8*li:8*(li+1)] = buf
            W0 = np.ascontiguousarray(rf[lams_f[0] * scf][0], np.float32); fb, sb_f = np.empty((len(va_r), 520), np.float32), np.empty((len(va_r), 15, 24), np.float32)
            lib2.extract_deconv_field_cpp(_ptr(np.ascontiguousarray(seq_tr[va_r])), _ptr(np.ascontiguousarray(rc_tr[va_r])), len(va_r), L, _ptr(c3), _ptr(c4), _ptr(c5), _ptr(c6), _ptr(c7), _ptr(c8), _ptr(c9), _ptr(c10), _ptr(c11), _ptr(p6_f), _ptr(s6_f), _ptr(p7_f), _ptr(s7_f), _ptr(p8_f), _ptr(s8_f), _ptr(remap_f), _ptr(fs_f), _ptr(W0), _ptr(fb), _ptr(sb_f))
            Xfld_f[va_r] = fb; S15_f[va_r] = sb_f
        rall_f = _v2_solve_pcg_multi_lam(lib2, indptr_f, idx_f, dat_f, np.arange(N_tr, dtype=np.int32), D_act_f, Y8_f, pen_f, sorted(lams_f, reverse=True))
        W16_f, b16_f = np.hstack([rall_f[ld][0] for ld in lams_f]).astype(np.float32), np.concatenate([rall_f[ld][1] for ld in lams_f]).astype(np.float32)
        wsc_f, wq_f = _v2_quantize_rows_i8(W16_f, keep_frac=0.55, weight_vec=np.sqrt(df_act_f))
        del idx_f, dat_f
        os.remove(os.path.join(FIT_CACHE_DIR, "f_idx.bin")); os.remove(os.path.join(FIT_CACHE_DIR, "f_dat.bin"))

        muf_f, sdf_f = Xfld_f.mean(0, keepdims=True).astype(np.float32), np.maximum(Xfld_f.std(0, keepdims=True), 1e-4).astype(np.float32)
        mus_f, sds_f = S15_f.mean(axis=(0, 1), keepdims=True).astype(np.float32), np.maximum(S15_f.std(axis=(0, 1), keepdims=True), 1e-4).astype(np.float32)
        Fn_f, Sn_f = np.clip((Xfld_f - muf_f)/sdf_f, -5., 5.).astype(np.float32), np.clip((S15_f - mus_f)/sds_f, -5., 5.).astype(np.float32)
        ew_f, ev_f = np.linalg.eigh((Fn_f[::4].T @ Fn_f[::4]).astype(np.float64)/len(Fn_f[::4]) + 0.05*np.eye(520))
        tf72 = np.argsort(-ew_f)[:72]; P_f72 = np.ascontiguousarray(ev_f[:, tf72] * ((ew_f[tf72]+0.04)**(-0.32))[None, :], np.float32)
        E15_f = np.concatenate([(Sn_f[:, :7, :] + Sn_f[:, 14:7:-1, :]) * s2, Sn_f[:, 7:8, :]], axis=1).reshape(N_tr, 192)
        O_f = np.ascontiguousarray(((Sn_f[:, 14:7:-1, :] - Sn_f[:, :7, :]) * s2).reshape(N_tr, 168), np.float32)
        E_f = np.ascontiguousarray(np.hstack([E15_f, Fn_f @ P_f72]), np.float32)
        Cf2 = _v2_euclidean_kmeans(np.vstack([np.hstack([E_f[::4], O_f[::4]]), np.hstack([E_f[::4], -O_f[::4]])]), 6144, n_iter=8, seed=919).astype(np.float16).astype(np.float32)
        Cf_ET, Cf_OT, cf_n2 = np.ascontiguousarray(Cf2[:, :264].T, np.float32), np.ascontiguousarray(Cf2[:, 264:].T, np.float32), np.ascontiguousarray((Cf2**2).sum(1), np.float32)
        med_f = float(np.median(np.maximum(0.0, ((E_f[:2048]**2).sum(1)+(O_f[:2048]**2).sum(1))[:, None] + cf_n2[None, :] - 2.0*(E_f[:2048]@Cf_ET + O_f[:2048]@Cf_OT))))
        gf_p = np.array([0.60/max(med_f, 1.0), 1.85/max(med_f, 1.0), 1.20/max(med_f, 1.0)], np.float32)
        Hlmu_f, Hlsd_f = Hlin_f.mean(0, keepdims=True), np.maximum(Hlin_f.std(0, keepdims=True), 1e-5)
        Hln_f = ((Hlin_f - Hlmu_f)/Hlsd_f).astype(np.float32)

        def b_f2(idx):
            eb, ob = E_f[idx], O_f[idx]; xn2 = np.ascontiguousarray((eb**2).sum(1)+(ob**2).sum(1), np.float32); xk = np.empty((len(idx), 6144), np.float32)
            lib2.eval_z2_dense_krr_cpp(_ptr(np.ascontiguousarray(eb@Cf_ET)), _ptr(np.ascontiguousarray(ob@Cf_OT)), _ptr(xn2), _ptr(cf_n2), len(idx), 6144, ct.c_float(gf_p[0]), ct.c_float(gf_p[1]), ct.c_float(gf_p[2]), _ptr(xk))
            return np.hstack([Hln_f[idx], Fn_f[idx], xk])

        xb0 = b_f2(np.arange(2048)); mu2_f, isd2_f = xb0.mean(0, keepdims=True).astype(np.float32), (np.float32(1.0)/np.sqrt(xb0.var(0, keepdims=True)+0.008)).astype(np.float32)
        Df2 = 6680; pen2_f = np.ones(Df2, np.float32); pen2_f[:16] = 0.15; pen2_f[16:536] = 0.55
        Gall_f, Gfb_f = np.zeros((Df2, Df2), np.float32, order="F"), np.zeros((Df2, Df2), np.float32, order="F")
        Hf_f, sxf_f, syf_f, nsf_f = [], [], [], []
        for fid in range(4):
            ms = np.where(folds == fid)[0]; Gfb_f.fill(0.0); Hf = np.zeros((Df2, 8), np.float64); sxf = np.zeros(Df2, np.float64)
            for a0 in range(0, len(ms), 4096):
                Xb = b_f2(ms[a0:a0+4096]); np.subtract(Xb, mu2_f, out=Xb); np.multiply(Xb, isd2_f, out=Xb)
                _v2_blas.ssyrk(alpha=1.0, a=Xb.T, beta=1.0, c=Gfb_f, lower=0, trans=0, overwrite_c=1)
                Hf += (Y8_f[ms[a0:a0+4096]].T @ Xb).T.astype(np.float64); sxf += Xb.sum(0, dtype=np.float64)
            Gall_f += Gfb_f; np.save(os.path.join(FIT_CACHE_DIR, f"gf_{fid}.npy"), Gfb_f)
            Hf_f.append(Hf); sxf_f.append(sxf); syf_f.append(Y8_f[ms].sum(0, dtype=np.float64)); nsf_f.append(len(ms))
        lams2_f = [4500., 15000., 45000.]; oof2_f = np.empty((N_tr, 24), np.float32)
        Hall_f, sxall_f, syall_f = sum(Hf_f), sum(sxf_f), sum(syf_f)
        for fid in range(4):
            ms = np.where(folds == fid)[0]; np.subtract(Gall_f, np.load(os.path.join(FIT_CACHE_DIR, f"gf_{fid}.npy")), out=Gfb_f); os.remove(os.path.join(FIT_CACHE_DIR, f"gf_{fid}.npy"))
            mk = _v2_solve_gram_multi(Gfb_f, Hall_f - Hf_f[fid], sxall_f - sxf_f[fid], syall_f - syf_f[fid], N_tr - nsf_f[fid], lams2_f, pen2_f)
            Wc, bc = np.hstack([mk[l][0] for l in lams2_f]).astype(np.float32), np.concatenate([mk[l][1] for l in lams2_f]).astype(np.float32)
            for a0 in range(0, len(ms), 4096):
                oof2_f[ms[a0:a0+4096]] = ((b_f2(ms[a0:a0+4096]) - mu2_f) * isd2_f) @ Wc + bc
        fm2_f = _v2_solve_gram_multi(Gall_f, Hall_f, sxall_f, syall_f, N_tr, lams2_f, pen2_f); del Gall_f, Gfb_f
        Wf_r, bf_r = np.hstack([fm2_f[l][0] for l in lams2_f]).astype(np.float32), np.concatenate([fm2_f[l][1] for l in lams2_f]).astype(np.float32)
        H_f_tr = np.hstack([Hlin_f, oof2_f]).astype(np.float32); Z_f_tr = np.hstack([Fn_f, E15_f]).astype(np.float32)
        nhm_f, nhs_f = nm_st(H_f_tr); nzm_f, nzs_f = nm_st(Z_f_tr)
        pk_f, vr_f = _v2_pack_active_mask(remap_f, V_raw_f)
        _v2_fast_savez(
            os.path.join(checkpoint_dir, "hl_v2_eng_f.npz"),
            pack_mask=pk_f, V_raw=vr_f, feat_scale=fs_f.astype(np.float16), w_sc16=wsc_f, w_q16=wq_f, b16=b16_f,
            H_l_mu=Hlmu_f, H_l_sd=Hlsd_f, mu_f=muf_f, sd_f=sdf_f, mu_s=mus_f, sd_s=sds_f, P_f72=P_f72,
            C_f2=Cf2.astype(np.float16), g_params=gf_p,
            Wf2_eff=(Wf_r * isd2_f.T).astype(np.float16), bf2_eff=(bf_r - (mu2_f * isd2_f) @ Wf_r).ravel().astype(np.float32),
            norm_H_mu=nhm_f, norm_H_sd=nhs_f, norm_Z_mu=nzm_f, norm_Z_sd=nzs_f,
        )
        np.savez(os.path.join(FIT_CACHE_DIR, "v2_f_oof.npz"), H_tr=np.clip((H_f_tr - nhm_f)/nhs_f, -5., 5.), Z_tr=np.clip((Z_f_tr - nzm_f)/nzs_f, -5., 5.))

    # 6. Fit Engine B -> hl_v2_eng_b.npz
    if stage in ("all", "b"):
        Y8_b = np.column_stack([d, h, np.maximum(0., d - 1.2), np.maximum(0., h - 1.2), np.maximum(0., d - 2.4), np.minimum(0., d + 0.8), np.minimum(0., h + 0.8), d - 0.55 * h]).astype(np.float32)
        ks_b = [6, 7, 8, 9, 10, 11]
        cnt_f = {fid: {k: np.zeros(4**k, np.float32) for k in ks_b} for fid in range(4)}
        sum_f = {fid: {k: np.zeros((4**k, 8), np.float32) for k in ks_b} for fid in range(4)}
        for fid in range(4):
            mf = (folds == fid); cf_i, sf_i = cnt_f[fid], sum_f[fid]
            lib2.accum_k6_to_11_wide_cpp(_ptr(np.ascontiguousarray(seq_tr[mf])), _ptr(np.ascontiguousarray(rc_tr[mf])), int(mf.sum()), L, _ptr(np.ascontiguousarray(Y8_b[mf])), _ptr(cf_i[6]), _ptr(sf_i[6]), _ptr(cf_i[7]), _ptr(sf_i[7]), _ptr(cf_i[8]), _ptr(sf_i[8]), _ptr(cf_i[9]), _ptr(sf_i[9]), _ptr(cf_i[10]), _ptr(sf_i[10]), _ptr(cf_i[11]), _ptr(sf_i[11]))
        cnt_a = {k: sum(cnt_f[fid][k] for fid in range(4)) for k in ks_b}
        sum_a = {k: sum(sum_f[fid][k] for fid in range(4)) for k in ks_b}
        lLb, lMb, lRb, rlb, Mb_p = _v2_discover_wide_256_trinuc_pwms(lib2, seq_tr, rc_tr, y_tr, 256)
        lLb = np.ascontiguousarray(lLb.astype(np.float16).astype(np.float32))
        lMb = np.ascontiguousarray(lMb.astype(np.float16).astype(np.float32))
        lRb = np.ascontiguousarray(lRb.astype(np.float16).astype(np.float32))
        u29_p = os.path.join(FIT_CACHE_DIR, "u29_tr.npy")
        U29_m = np.lib.format.open_memmap(u29_p, mode="w+", dtype=np.float16, shape=(N_tr, 29, 320))
        Fkmd_tr = np.empty((N_tr, 720), np.float32); u_buf = np.empty((4096, 29, 320), np.float32)
        for fid in range(4):
            m_in = (folds != fid); mu8f, sd8f = Y8_b[m_in].mean(0).astype(np.float32), (Y8_b[m_in].std(0) + 1e-6).astype(np.float32)
            cdf = {k: cnt_a[k] - cnt_f[fid][k] for k in ks_b}
            tabs_f = _v2_build_eb_diffused_tables(cdf, {k: (sum_a[k] - sum_f[fid][k]) - cdf[k][:, None]*mu8f[None, :] for k in ks_b}, sd8f)
            ms = np.where(folds == fid)[0]
            for a0 in range(0, len(ms), 4096):
                idx = ms[a0:a0+4096]; B = len(idx); ub = u_buf[:B]; fb = np.empty((B, 720), np.float32)
                lib2.extract_u29_and_kmd_cpp(_ptr(np.ascontiguousarray(seq_tr[idx])), _ptr(np.ascontiguousarray(rc_tr[idx])), B, L, _ptr(lLb), _ptr(lMb), _ptr(lRb), _ptr(rlb), Mb_p, _ptr(tabs_f[6]), _ptr(tabs_f[7]), _ptr(tabs_f[8]), _ptr(tabs_f[9]), _ptr(tabs_f[10]), _ptr(tabs_f[11]), _ptr(ub), _ptr(fb))
                U29_m[idx] = ub; Fkmd_tr[idx] = fb
        mu8a, sd8a = Y8_b.mean(0).astype(np.float32), (Y8_b.std(0) + 1e-6).astype(np.float32)
        tabs_r = _v2_build_eb_diffused_tables(cnt_a, {k: sum_a[k] - cnt_a[k][:, None]*mu8a[None, :] for k in ks_b}, sd8a)
        tab_save = {}
        for k in ks_b:
            cm_k, n_can = _v2_canon_map_vec(k, False); f_i = np.zeros(n_can, np.int32); f_i[cm_k] = np.arange(4**k, dtype=np.int32)
            kf = 0.55 if k == 11 else (0.75 if k == 10 else 1.0)
            sck, q8k = _v2_quantize_rows_i8(tabs_r[k][f_i], keep_frac=kf, weight_vec=np.sqrt(cnt_a[k][f_i] + 1.0))
            tab_save[f"tab{k}_sc"], tab_save[f"tab{k}_q8"] = sck, q8k
        del cnt_f, sum_f, cnt_a, sum_a, tabs_r, u_buf

        gw320 = np.ones((1, 320), np.float32); gw320[0, :256] = 0.55; gw320[0, 256:296] = 2.15; gw320[0, 296:320] = 1.65
        sub_u = U29_m[::6].astype(np.float32)
        mu_u, sd_u = sub_u.mean(axis=(0, 1), keepdims=True).astype(np.float32), np.maximum(sub_u.std(axis=(0, 1), keepdims=True), 0.04).astype(np.float32)
        Un_s3 = np.clip((sub_u - mu_u)/sd_u, -5., 5.); Uw_fl = (Un_s3 * gw320[None, :, :]).reshape(-1, 320)
        ew_u, ev_u = np.linalg.eigh((Uw_fl.T @ Uw_fl).astype(np.float64)/len(Uw_fl)); top_u = np.argsort(-ew_u)[:96]
        P_u96 = np.ascontiguousarray(gw320.T * (ev_u[:, top_u]*((ew_u[top_u]+0.06)**(-0.34))[None, :]).astype(np.float32), np.float32)
        Um_s = (Un_s3 @ P_u96).astype(np.float32)
        fe15_s = _v2_pool_fe15(Un_s3).reshape(-1, 64); mu_fe15 = fe15_s.mean(0, keepdims=True).astype(np.float32)
        ew_fe, ev_fe = np.linalg.eigh(((fe15_s - mu_fe15).T @ (fe15_s - mu_fe15)).astype(np.float64)/len(fe15_s)); t_fe = np.argsort(-ew_fe)[:24]
        P_fe24 = np.ascontiguousarray(ev_fe[:, t_fe]*((ew_fe[t_fe]+0.03)**(-0.30))[None, :], np.float32) * np.float32(1.25)
        fe15_sc = ((fe15_s - mu_fe15) @ P_fe24).reshape(len(Un_s3), 15, 24).astype(np.float32)
        Ms = len(Um_s) * 15; Em_s, Om_s, nm_s = np.empty((Ms, 288), np.float32), np.empty((Ms, 192), np.float32), np.empty(Ms, np.float32)
        lib2.build_eo_patches5_29to15_cpp(_ptr(Um_s), len(Um_s), 96, _ptr(Em_s), _ptr(Om_s), _ptr(nm_s))
        C_meso = _v2_spherical_kmeans(np.vstack([np.hstack([Em_s[::2], Om_s[::2]]), np.hstack([Em_s[1::2], -Om_s[1::2]])]), 768, n_iter=8, seed=555).astype(np.float16).astype(np.float32)
        Cm_ET, Cm_OT = np.ascontiguousarray(C_meso[:, :288].T, np.float32), np.ascontiguousarray(C_meso[:, 288:].T, np.float32)
        S15_s = np.empty((Ms//15, 15, 768), np.float32)
        lib2.eval_dual_ckn_cpp(_ptr(np.ascontiguousarray(Em_s@Cm_ET)), _ptr(np.ascontiguousarray(Om_s@Cm_OT)), _ptr(nm_s), Ms, 768, ct.c_float(3.2), ct.c_float(6.2), _ptr(S15_s))
        X15_fl = S15_s.reshape(-1, 768); mu15 = X15_fl.mean(0, keepdims=True).astype(np.float32)
        ew15, ev15 = np.linalg.eigh(((X15_fl - mu15).T @ (X15_fl - mu15)).astype(np.float64)/len(X15_fl)); t15 = np.argsort(-ew15)[:64]
        P15_c = np.ascontiguousarray(ev15[:, t15]*((ew15[t15]+0.04)**(-0.36))[None, :], np.float32)
        S15_sc = np.concatenate([((S15_s - mu15) @ P15_c).astype(np.float32), fe15_sc], axis=2)
        fk_mu, fk_sd = Fkmd_tr.mean(0, keepdims=True).astype(np.float32), np.maximum(Fkmd_tr.std(0, keepdims=True), 1e-4).astype(np.float32)
        Fkn_s = np.clip((Fkmd_tr[::6] - fk_mu)/fk_sd, -5., 5.)
        ewf, evf = np.linalg.eigh((Fkn_s.T @ Fkn_s).astype(np.float64)/len(Fkn_s)); tf96 = np.argsort(-ewf)[:96]
        P_fk96 = np.ascontiguousarray(evf[:, tf96]*((ewf[tf96]+0.04)**(-0.35))[None, :], np.float32)
        E4_s = np.ascontiguousarray(np.hstack([np.concatenate([(S15_sc[:, :7, :] + S15_sc[:, 14:7:-1, :]) * s2, S15_sc[:, 7:8, :]], axis=1).reshape(len(S15_sc), 8*88), Fkn_s @ P_fk96]), np.float32)
        O4_s = np.ascontiguousarray(((S15_sc[:, 14:7:-1, :] - S15_sc[:, :7, :]) * s2).reshape(len(S15_sc), 7*88), np.float32)
        C4_b = _v2_euclidean_kmeans(np.vstack([np.hstack([E4_s, O4_s]), np.hstack([E4_s, -O4_s])]), 8192, n_iter=8, seed=777).astype(np.float16).astype(np.float32)
        C4_ET, C4_OT, c4_n2 = np.ascontiguousarray(C4_b[:, :800].T, np.float32), np.ascontiguousarray(C4_b[:, 800:].T, np.float32), np.ascontiguousarray((C4_b**2).sum(1), np.float32)
        med_b = float(np.median(np.maximum(0.0, ((E4_s[:2048]**2).sum(1)+(O4_s[:2048]**2).sum(1))[:, None] + c4_n2[None, :] - 2.0*(E4_s[:2048]@C4_ET + O4_s[:2048]@C4_OT))))
        gb_p = np.array([0.65/max(med_b, 1.0), 1.90/max(med_b, 1.0), 1.15/max(med_b, 1.0)], np.float32)

        def map_b(u29_i, fk_i):
            B = len(u29_i); Un = np.ascontiguousarray(np.clip((u29_i.astype(np.float32) - mu_u)/sd_u, -5., 5.), np.float32); fkn = np.ascontiguousarray(np.clip((fk_i - fk_mu)/fk_sd, -5., 5.), np.float32)
            Um = np.ascontiguousarray(Un @ P_u96, np.float32); Em, Om, nm = np.empty((B*15, 288), np.float32), np.empty((B*15, 192), np.float32), np.empty(B*15, np.float32)
            lib2.build_eo_patches5_29to15_cpp(_ptr(Um), B, 96, _ptr(Em), _ptr(Om), _ptr(nm)); S15 = np.empty((B, 15, 768), np.float32)
            lib2.eval_dual_ckn_cpp(_ptr(np.ascontiguousarray(Em@Cm_ET)), _ptr(np.ascontiguousarray(Om@Cm_OT)), _ptr(nm), B*15, 768, ct.c_float(3.2), ct.c_float(6.2), _ptr(S15))
            ro29, ro15 = np.empty((B, 1920), np.float32), np.empty((B, 4608), np.float32)
            lib2.readout_palindrome_map_cpp(_ptr(Un), B, 29, 320, 3, _ptr(ro29)); lib2.readout_palindrome_map_cpp(_ptr(S15), B, 15, 768, 3, _ptr(ro15))
            S15_cb = np.concatenate([((S15 - mu15) @ P15_c).astype(np.float32), ((_v2_pool_fe15(Un) - mu_fe15) @ P_fe24).astype(np.float32)], axis=2)
            E4 = np.ascontiguousarray(np.hstack([np.concatenate([(S15_cb[:, :7, :] + S15_cb[:, 14:7:-1, :]) * s2, S15_cb[:, 7:8, :]], axis=1).reshape(B, 8*88), fkn @ P_fk96]), np.float32)
            O4 = np.ascontiguousarray(((S15_cb[:, 14:7:-1, :] - S15_cb[:, :7, :]) * s2).reshape(B, 7*88), np.float32)
            xn2 = np.ascontiguousarray((E4**2).sum(1)+(O4**2).sum(1), np.float32); Xk4 = np.empty((B, 8192), np.float32)
            lib2.eval_z2_dense_krr_cpp(_ptr(np.ascontiguousarray(E4@C4_ET)), _ptr(np.ascontiguousarray(O4@C4_OT)), _ptr(xn2), _ptr(c4_n2), B, 8192, ct.c_float(gb_p[0]), ct.c_float(gb_p[1]), ct.c_float(gb_p[2]), _ptr(Xk4))
            return np.hstack([fkn, ro29, ro15]), Xk4, np.hstack([ro29[:, :320], E4[:, :256]]).astype(np.float32)

        ros, k4s, _ = map_b(U29_m[:2048], Fkmd_tr[:2048])
        mu_ro, isd_ro = ros.mean(0, keepdims=True).astype(np.float32), (np.float32(1.0)/np.sqrt(ros.var(0, keepdims=True)+0.01)).astype(np.float32)
        mu_k4, isd_k4 = k4s.mean(0, keepdims=True).astype(np.float32), (np.float32(1.0)/np.sqrt(k4s.var(0, keepdims=True)+0.005)).astype(np.float32)
        Y10_b = np.column_stack([d, h, np.maximum(0., d-0.8), np.maximum(0., h-0.8), np.maximum(0., d-2.0), np.maximum(0., h-2.0), np.minimum(0., d+0.6), np.minimum(0., h+0.6), d-0.55*h, 0.5*(d+h)]).astype(np.float32)
        Dro = 7248
        Gro_a, Gro_f = np.zeros((Dro, Dro), np.float32, order="F"), np.zeros((Dro, Dro), np.float32, order="F")
        Gk4_a, Gk4_f = np.zeros((8192, 8192), np.float32, order="F"), np.zeros((8192, 8192), np.float32, order="F")
        Hro_l, sxro_l, Hk4_l, sxk4_l, sy_b_l, ns_b_l = [], [], [], [], [], []; Z_b_tr = np.empty((N_tr, 576), np.float32)
        for fid in range(4):
            ms = np.where(folds == fid)[0]; Gro_f.fill(0.0); Gk4_f.fill(0.0)
            Hro, sxro = np.zeros((Dro, 10), np.float64), np.zeros(Dro, np.float64)
            Hk4, sxk4 = np.zeros((8192, 10), np.float64), np.zeros(8192, np.float64)
            for a0 in range(0, len(ms), 4096):
                rob, k4b, zb = map_b(U29_m[ms[a0:a0+4096]], Fkmd_tr[ms[a0:a0+4096]]); Z_b_tr[ms[a0:a0+4096]] = zb
                np.subtract(rob, mu_ro, out=rob); np.multiply(rob, isd_ro, out=rob)
                np.subtract(k4b, mu_k4, out=k4b); np.multiply(k4b, isd_k4, out=k4b)
                _v2_blas.ssyrk(alpha=1.0, a=rob.T, beta=1.0, c=Gro_f, lower=0, trans=0, overwrite_c=1)
                _v2_blas.ssyrk(alpha=1.0, a=k4b.T, beta=1.0, c=Gk4_f, lower=0, trans=0, overwrite_c=1)
                Hro += (Y10_b[ms[a0:a0+4096]].T @ rob).T.astype(np.float64); sxro += rob.sum(0, dtype=np.float64)
                Hk4 += (Y10_b[ms[a0:a0+4096]].T @ k4b).T.astype(np.float64); sxk4 += k4b.sum(0, dtype=np.float64)
            Gro_a += Gro_f; Gk4_a += Gk4_f
            np.save(os.path.join(FIT_CACHE_DIR, f"gro_{fid}.npy"), Gro_f); np.save(os.path.join(FIT_CACHE_DIR, f"gk4_{fid}.npy"), Gk4_f)
            Hro_l.append(Hro); sxro_l.append(sxro); Hk4_l.append(Hk4); sxk4_l.append(sxk4); sy_b_l.append(Y10_b[ms].sum(0, dtype=np.float64)); ns_b_l.append(len(ms))
        lams_ro, lams_k4 = [5000., 16000., 48000.], [4000., 14000., 42000.]
        H_b_tr = np.empty((N_tr, 60), np.float32)
        Hro_a, sxro_a, Hk4_a, sxk4_a, sy_ba = sum(Hro_l), sum(sxro_l), sum(Hk4_l), sum(sxk4_l), sum(sy_b_l)
        for fid in range(4):
            ms = np.where(folds == fid)[0]
            np.subtract(Gro_a, np.load(os.path.join(FIT_CACHE_DIR, f"gro_{fid}.npy")), out=Gro_f); os.remove(os.path.join(FIT_CACHE_DIR, f"gro_{fid}.npy"))
            np.subtract(Gk4_a, np.load(os.path.join(FIT_CACHE_DIR, f"gk4_{fid}.npy")), out=Gk4_f); os.remove(os.path.join(FIT_CACHE_DIR, f"gk4_{fid}.npy"))
            mro = _v2_solve_gram_multi(Gro_f, Hro_a - Hro_l[fid], sxro_a - sxro_l[fid], sy_ba - sy_b_l[fid], N_tr - ns_b_l[fid], lams_ro, np.ones(Dro, np.float32))
            mk4 = _v2_solve_gram_multi(Gk4_f, Hk4_a - Hk4_l[fid], sxk4_a - sxk4_l[fid], sy_ba - sy_b_l[fid], N_tr - ns_b_l[fid], lams_k4, np.ones(8192, np.float32))
            Wro, bro = np.hstack([mro[l][0] for l in lams_ro]).astype(np.float32), np.concatenate([mro[l][1] for l in lams_ro]).astype(np.float32)
            Wk4, bk4 = np.hstack([mk4[l][0] for l in lams_k4]).astype(np.float32), np.concatenate([mk4[l][1] for l in lams_k4]).astype(np.float32)
            for a0 in range(0, len(ms), 4096):
                rob, k4b, _ = map_b(U29_m[ms[a0:a0+4096]], Fkmd_tr[ms[a0:a0+4096]])
                H_b_tr[ms[a0:a0+4096], :30] = ((rob - mu_ro)*isd_ro) @ Wro + bro
                H_b_tr[ms[a0:a0+4096], 30:] = ((k4b - mu_k4)*isd_k4) @ Wk4 + bk4
        del U29_m, Gro_f, Gk4_f; os.remove(u29_p)
        fm_ro = _v2_solve_gram_multi(Gro_a, Hro_a, sxro_a, sy_ba, N_tr, lams_ro, np.ones(Dro, np.float32)); del Gro_a
        fm_k4 = _v2_solve_gram_multi(Gk4_a, Hk4_a, sxk4_a, sy_ba, N_tr, lams_k4, np.ones(8192, np.float32)); del Gk4_a
        W1_r, b1_r = np.hstack([fm_ro[l][0] for l in lams_ro]).astype(np.float32), np.concatenate([fm_ro[l][1] for l in lams_ro]).astype(np.float32)
        W2_r, b2_r = np.hstack([fm_k4[l][0] for l in lams_k4]).astype(np.float32), np.concatenate([fm_k4[l][1] for l in lams_k4]).astype(np.float32)
        nhm_b, nhs_b = nm_st(H_b_tr); nfm_b, nfs_b = nm_st(Fkmd_tr); nzm_b, nzs_b = nm_st(Z_b_tr)
        _v2_fast_savez(
            os.path.join(checkpoint_dir, "hl_v2_eng_b.npz"),
            lL=lLb.astype(np.float16), lM256=lMb.astype(np.float16), lR=lRb.astype(np.float16), roles=rlb,
            mu_u=mu_u, sd_u=sd_u, P_u96=P_u96, mu_fe15=mu_fe15, P_fe24=P_fe24,
            C_meso=C_meso.astype(np.float16), mu15=mu15, P15_c=P15_c, fk_mu=fk_mu, fk_sd=fk_sd, P_fk96=P_fk96,
            C4=C4_b.astype(np.float16), g_params=gb_p,
            W1_eff=(W1_r * isd_ro.T).astype(np.float16), b1_eff=(b1_r - (mu_ro * isd_ro) @ W1_r).ravel().astype(np.float32),
            W2_eff=(W2_r * isd_k4.T).astype(np.float16), b2_eff=(b2_r - (mu_k4 * isd_k4) @ W2_r).ravel().astype(np.float32),
            Az_e4=np.eye(256, dtype=np.float16), bz_e4=np.zeros(256, np.float32),
            norm_H_mu=nhm_b, norm_H_sd=nhs_b, norm_F_mu=nfm_b, norm_F_sd=nfs_b, norm_Z_mu=nzm_b, norm_Z_sd=nzs_b,
            **tab_save,
        )
        np.savez(os.path.join(FIT_CACHE_DIR, "v2_b_oof.npz"), H_tr=np.clip((H_b_tr - nhm_b)/nhs_b, -5., 5.), F_tr=np.clip((Fkmd_tr - nfm_b)/nfs_b, -5., 5.), Z_tr=np.clip((Z_b_tr - nzm_b)/nzs_b, -5., 5.))

    # 7. Fit Stage 4+5 Core6 RKHS + Simplex + Veto + Dual-Res Homology
    if stage in ("all", "stage4"):
        zb0 = np.load(os.path.join(FIT_CACHE_DIR, "v2_base_oof.npz"))
        zk0 = np.load(os.path.join(FIT_CACHE_DIR, "v2_k_oof.npz"))
        zj0 = np.load(os.path.join(FIT_CACHE_DIR, "v2_j_oof.npz"))
        zf0 = np.load(os.path.join(FIT_CACHE_DIR, "v2_f_oof.npz"))
        zbp0 = np.load(os.path.join(FIT_CACHE_DIR, "v2_b_oof.npz"))
        zg0 = np.load(os.path.join(FIT_CACHE_DIR, "v2_g_oof.npz"))
        Cn_tr, e9a_tr = zb0["Cn_tr"], zb0["e9a_tr"]
        H_tr = np.hstack([Cn_tr[:, :104], zk0["H_tr"], zj0["H_tr"], zf0["H_tr"], zbp0["H_tr"], zg0["H_tr"]])
        H_lim = H_tr.shape[1]
        M_tr = np.ascontiguousarray(np.hstack([H_tr, zk0["F_tr"], zk0["Z_tr"], zj0["F_tr"], zj0["Z_tr"], zf0["Z_tr"], zbp0["F_tr"], zbp0["Z_tr"], zg0["Z_tr"], Cn_tr[:, 104:]]), np.float32)
        D_tot = M_tr.shape[1]
        Gm_all = np.zeros((D_tot, D_tot), np.float64); Gm_folds = []
        for fid in range(4):
            Mb = np.ascontiguousarray(M_tr[folds == fid], np.float32)
            Gfu = _v2_blas.ssyrk(alpha=1.0, a=Mb.T, lower=0, trans=0).astype(np.float64)
            Gf = Gfu + np.triu(Gfu, 1).T; Gm_folds.append(Gf); Gm_all += Gf

        Xa_t = np.hstack([M_tr[:, :H_lim], np.ones((N_tr, 1), np.float32)]).astype(np.float64)
        eye_a = np.eye(H_lim + 1); eye_a[-1, -1] = 0.0
        anch_lams = [600.0, 2200.0, 7500.0]; anch_oofs = {lm: np.empty((N_tr, 2), np.float32) for lm in anch_lams}
        for fid in range(4):
            mf = (folds == fid); Ga = Xa_t[~mf].T @ Xa_t[~mf]; Ha = Xa_t[~mf].T @ y_tr[~mf].astype(np.float64)
            for lm in anch_lams: anch_oofs[lm][mf] = (Xa_t[mf] @ solve(Ga + lm * eye_a, Ha, assume_a="pos")).astype(np.float32)
        best_la = [max(anch_lams, key=lambda lm: pearsonr(anch_oofs[lm][:, c], y_tr[:, c])[0]) for c in range(2)]
        p_anch_tr = np.column_stack([anch_oofs[best_la[0]][:, 0], anch_oofs[best_la[1]][:, 1]]).astype(np.float32)
        Ga_all, Ha_all = Xa_t.T @ Xa_t, Xa_t.T @ y_tr.astype(np.float64)
        Wa_anch = np.column_stack([solve(Ga_all + best_la[0]*eye_a, Ha_all[:, 0], assume_a="pos"), solve(Ga_all + best_la[1]*eye_a, Ha_all[:, 1], assume_a="pos")]).astype(np.float32)

        yd_c, yh_c = (d - d.mean())/(d.std()+1e-6), (h - h.mean())/(h.std()+1e-6)
        rd_c = d - p_anch_tr[:, 0]; rd_c = (rd_c - rd_c.mean())/(rd_c.std()+1e-6)
        rh_c = h - p_anch_tr[:, 1]; rh_c = (rh_c - rh_c.mean())/(rh_c.std()+1e-6)
        tail_d = (d > 1.8).astype(np.float32); tail_d = (tail_d - tail_d.mean())/(tail_d.std()+1e-6)
        corr_d = np.abs((M_tr.T @ yd_c)/N_tr) + 0.90*np.abs((M_tr.T @ rd_c)/N_tr) + 0.60*np.abs((M_tr.T @ tail_d)/N_tr)
        corr_h = np.abs((M_tr.T @ yh_c)/N_tr) + 0.90*np.abs((M_tr.T @ rh_c)/N_tr)
        M_sub_u = M_tr[::8] / (np.linalg.norm(M_tr[::8], axis=0, keepdims=True) + 1e-6)

        def greedy_pick(pool, sc, k_pick, max_cos):
            cand = sorted(pool, key=lambda j: -sc[j])[:min(len(pool), k_pick * 6)]; picked = []
            for j in cand:
                if not picked or float(np.abs(M_sub_u[:, picked].T @ M_sub_u[:, j]).max()) < max_cos: picked.append(j)
                if len(picked) >= k_pick: break
            for j in cand:
                if len(picked) >= k_pick: break
                if j not in picked: picked.append(j)
            return picked

        rem_p = list(range(H_lim, D_tot))
        ep_d = greedy_pick(rem_p, corr_d, 44, 0.72)
        ep_idx = np.array(list(dict.fromkeys(greedy_pick(list(range(H_lim)), 1.25*corr_d + corr_h, 58, 0.92) + ep_d + greedy_pick([j for j in rem_p if j not in set(ep_d)], corr_h, 26, 0.74)))[:124], dtype=np.int32)
        M_ep = len(ep_idx); P_pairs = (M_ep * (M_ep + 1)) // 2
        top_rem = sorted(rem_p, key=lambda j: -max(1.20*corr_d[j], corr_h[j]))
        gate_idx = np.array(top_rem[:256], dtype=np.int32)
        lin_m1_idx = np.array(list(range(H_lim)) + top_rem[:808], dtype=np.int32)
        lin_m2_idx = np.array(list(range(H_lim)) + top_rem[:680], dtype=np.int32)
        knots19 = np.linspace(-1.8, 4.0, 19, dtype=np.float32)

        def mchr(p1, y1):
            return 0.25 * sum(float(pearsonr(p1[folds == f], y1[folds == f])[0]) for f in range(4))

        def solve_rkhs_tr(build_fn, D_f, y_t, lams, pen_v, eval_y=None, prior_p=None):
            sub_b = build_fn(np.linspace(0, N_tr - 1, 2048, dtype=np.int32)).copy()
            mu0, isd0 = sub_b.mean(0, keepdims=True).astype(np.float32), (np.float32(1.0)/np.sqrt(sub_b.var(0, keepdims=True)+0.008)).astype(np.float32)
            Gall, Gfb = np.zeros((D_f, D_f), np.float32, order="F"), np.zeros((D_f, D_f), np.float32, order="F")
            Hf_l, sxf_l, syf_l, nsf_l = [], [], [], []
            for fid in range(4):
                ms = np.where(folds == fid)[0]; Gfb.fill(0.0); Hf = np.zeros((D_f, 2), np.float64); sxf = np.zeros(D_f, np.float64)
                xm = np.lib.format.open_memmap(os.path.join(FIT_CACHE_DIR, f"s4x_{fid}.npy"), mode="w+", dtype=np.float16, shape=(len(ms), D_f))
                for a0 in range(0, len(ms), 4096):
                    Xb = build_fn(ms[a0:a0+4096]); np.subtract(Xb, mu0, out=Xb); np.multiply(Xb, isd0, out=Xb); xm[a0:a0+4096] = Xb
                    _v2_blas.ssyrk(alpha=1.0, a=Xb.T, beta=1.0, c=Gfb, lower=0, trans=0, overwrite_c=1)
                    Hf += (y_t[ms[a0:a0+4096]].T @ Xb).T.astype(np.float64); sxf += Xb.sum(0, dtype=np.float64)
                del xm; Gall += Gfb; np.save(os.path.join(FIT_CACHE_DIR, f"s4g_{fid}.npy"), Gfb)
                Hf_l.append(Hf); sxf_l.append(sxf); syf_l.append(y_t[ms].sum(0, dtype=np.float64)); nsf_l.append(len(ms))
            Hall, sxall, syall = sum(Hf_l), sum(sxf_l), sum(syf_l)
            oof_l = {l: np.empty((N_tr, 2), np.float32) for l in lams}
            for fid in range(4):
                ms = np.where(folds == fid)[0]; np.subtract(Gall, np.load(os.path.join(FIT_CACHE_DIR, f"s4g_{fid}.npy")), out=Gfb); os.remove(os.path.join(FIT_CACHE_DIR, f"s4g_{fid}.npy"))
                mk = _v2_solve_gram_multi(Gfb, Hall - Hf_l[fid], sxall - sxf_l[fid], syall - syf_l[fid], N_tr - nsf_l[fid], lams, pen_v, 0.020)
                Wc, bc = np.hstack([mk[l][0] for l in lams]).astype(np.float32), np.concatenate([mk[l][1] for l in lams]).astype(np.float32)
                xm = np.load(os.path.join(FIT_CACHE_DIR, f"s4x_{fid}.npy"), mmap_mode="r")
                for a0 in range(0, len(ms), 8192):
                    pr = xm[a0:a0+8192].astype(np.float32) @ Wc + bc
                    for li, l in enumerate(lams): oof_l[l][ms[a0:a0+8192]] = pr[:, 2*li:2*(li+1)]
                del xm; os.remove(os.path.join(FIT_CACHE_DIR, f"s4x_{fid}.npy"))
            y_ref = y_t if eval_y is None else eval_y
            best_l = [max(lams, key=lambda l: mchr((oof_l[l][:, c] if prior_p is None else prior_p[:, c] + oof_l[l][:, c]), y_ref[:, c])) for c in range(2)]
            p_oof = np.column_stack([oof_l[best_l[0]][:, 0], oof_l[best_l[1]][:, 1]]).astype(np.float32)
            fm = _v2_solve_gram_multi(Gall, Hall, sxall, syall, N_tr, sorted(set(best_l)), pen_v, 0.020); del Gall, Gfb
            Wb = np.column_stack([fm[best_l[0]][0][:, 0], fm[best_l[1]][0][:, 1]]).astype(np.float32)
            bb = np.array([fm[best_l[0]][1][0], fm[best_l[1]][1][1]], np.float32)
            return p_oof, (Wb * isd0.T).astype(np.float32), (bb - (mu0 * isd0) @ Wb).ravel().astype(np.float32)

        def oof_proc(tfn, ra, cs, rk):
            ed = np.float32(ra) * np.eye(D_tot, dtype=np.float32)
            Yf = tfn(y_tr); Ynf = ((Yf - Yf.mean(0, keepdims=True))/(Yf.std(0, keepdims=True)+1e-6)).astype(np.float32)
            Wf = solve((Gm_all/float(N_tr)).astype(np.float32) + ed, ((M_tr.T @ Ynf)/float(N_tr)).astype(np.float32), assume_a="pos", lower=False).astype(np.float64)
            Uw, sw, _ = np.linalg.svd(Wf, full_matrices=False)
            Pf = (Uw[:, :rk] * (np.sqrt(np.maximum(sw[:rk], 1e-4)) * float(cs))[None, :]).astype(np.float32)
            Zoof = np.empty((N_tr, rk), np.float32)
            for fid in range(4):
                iv, it = np.where(folds == fid)[0], np.where(folds != fid)[0]
                Yr = tfn(y_tr[it]); Yn = ((Yr - Yr.mean(0, keepdims=True))/(Yr.std(0, keepdims=True)+1e-6)).astype(np.float32)
                Wk = solve(((Gm_all - Gm_folds[fid])/float(len(it))).astype(np.float32) + ed, ((M_tr[it].T @ Yn)/float(len(it))).astype(np.float32), assume_a="pos", lower=False).astype(np.float64)
                Uk, sk, _ = np.linalg.svd(Wk, full_matrices=False)
                Bk = Uk[:, :rk] * (np.sqrt(np.maximum(sk[:rk], 1e-4)) * float(cs))[None, :]
                Up, _, Vpt = np.linalg.svd(Bk.T @ Pf.astype(np.float64), full_matrices=False)
                Zoof[iv] = M_tr[iv] @ (Bk @ (Up @ Vpt)).astype(np.float32)
            return Zoof, Pf

        def build_m1(idx):
            pab, mb = p_anch_tr[idx], M_tr[idx]; B = len(mb); sd, sh = pab[:, 0], pab[:, 1]
            cols = [pab, (sd - sh)[:, None], mb[:, lin_m1_idx]]; f0 = np.float32(0.0)
            for k_v in knots19: cols += [np.maximum(f0, sd - k_v)[:, None], np.maximum(f0, sh - k_v)[:, None], np.maximum(f0, k_v - sd)[:, None], np.maximum(f0, k_v - sh)[:, None]]
            gd = (1./(1.+np.exp(-np.clip(1.6*(sd - 0.25), -12., 12.)))).astype(np.float32)
            gh = (1./(1.+np.exp(-np.clip(1.6*(sh - 0.20), -12., 12.)))).astype(np.float32)
            gc = mb[:, gate_idx]; cols += [gd[:, None]*gc, gh[:, None]*gc]
            E_e = np.ascontiguousarray(mb[:, ep_idx], np.float32); pr = np.empty((B, P_pairs), np.float32)
            lib2.build_upper_pairs_cpp(_ptr(E_e), B, M_ep, _ptr(pr)); cols.append(pr)
            return np.ascontiguousarray(np.hstack(cols), np.float32)

        Dm1 = 3 + len(lin_m1_idx) + 4*len(knots19) + 2*len(gate_idx) + P_pairs
        pen_m1 = np.ones(Dm1, np.float32); pen_m1[:3+len(lin_m1_idx)+4*len(knots19)] = 0.22; pen_m1[-P_pairs:] = 3.2
        p_m1_tr, Wm1, bm1 = solve_rkhs_tr(build_m1, Dm1, y_tr, [24000., 72000.], pen_m1)

        rng_s4 = np.random.default_rng(2027)
        act_m = (np.abs(d) > 1.0) | (np.abs(h) > 1.0) | (np.abs(d - p_m1_tr[:, 0]) > 1.2)
        ia, ib = np.where(act_m)[0], np.where(~act_m)[0]
        sel_p = np.concatenate([rng_s4.choice(ia, min(16000, len(ia)), replace=False), rng_s4.choice(ib, min(8000, len(ib)), replace=False)])

        def fit_hkrr(Z_s, Pz_f16, Lin_s, Km, Kl, lams, lpen, sd_i, yt, ev_y=None, pr_p=None):
            Dz, Dl = Z_s.shape[1], Lin_s.shape[1]
            prf16 = _v2_euclidean_kmeans(Z_s[sel_p], Km + Kl, n_iter=6, seed=sd_i).astype(np.float16)
            pr = prf16.astype(np.float32); PmT = np.ascontiguousarray(pr[:Km].T, np.float32); cn2 = np.ascontiguousarray((pr[:Km]**2).sum(1), np.float32); Pl = np.ascontiguousarray(pr[Km:], np.float32)
            md2 = float(np.median(np.maximum(0.0, (Z_s[:4096]**2).sum(1, keepdims=True) + cn2[None, :] - 2.0*(Z_s[:4096]@PmT))))
            ml1 = float(np.median(np.abs(Z_s[:512, None, :] - Pl[None, :256, :]).sum(axis=2)))
            gv = np.array([0.45/max(md2, 1.0), 1.55/max(md2, 1.0), 2.80/max(md2, 1.0), 1.00/max(ml1, 1.0), 2.25/max(ml1, 1.0)], np.float32)
            ka2, ka1, kr1, kr2 = (Km*3)//8, (Km*4)//8, (Km*6)//8, (Km*7)//8

            def mfn(idx):
                zb, lb = np.ascontiguousarray(Z_s[idx], np.float32), np.ascontiguousarray(Lin_s[idx], np.float32); B = len(zb)
                zn2 = np.ascontiguousarray((zb*zb).sum(1), np.float32); dm = np.ascontiguousarray(zb@PmT, np.float32); ok = np.empty((B, Km+Kl), np.float32)
                lib2.eval_hybrid_arccos_rbf_lap_cpp(_ptr(zb), Dz, _ptr(dm), _ptr(zn2), _ptr(cn2), Km, _ptr(Pl), Kl, B, ka2, ka1, kr1, kr2, ct.c_float(gv[0]), ct.c_float(gv[1]), ct.c_float(gv[2]), ct.c_float(gv[3]), ct.c_float(gv[4]), _ptr(ok))
                return np.hstack([lb, ok])

            pen = np.where(np.arange(Dl + Km + Kl) < Dl, lpen, 1.0).astype(np.float32)
            po, We, be = solve_rkhs_tr(mfn, Dl + Km + Kl, yt, lams, pen, ev_y, pr_p)
            return po, Pz_f16, prf16, gv, We, be

        def t_jnt(yb):
            db, hb = yb[:, 0], yb[:, 1]
            cols = [1.35*db, hb, 1.30*(db - 0.55*hb), 0.5*(db + hb), 1.20*(db - hb), 1.25*np.maximum(0., db)*(hb<0.).astype(np.float32), np.maximum(0., hb)*(db<0.).astype(np.float32), np.maximum(0., db)*np.maximum(0., hb), np.minimum(0., db+0.8), np.minimum(0., hb+0.8)]
            for qt in (-0.5, 0.2, 1.0, 1.8, 2.6): cols += [1.25*(db>qt).astype(np.float32), (hb>qt).astype(np.float32), 1.25*np.maximum(0., db-qt), np.maximum(0., hb-qt)]
            return np.column_stack(cols).astype(np.float32)

        Zs32, Ps32 = oof_proc(t_jnt, 0.35, 2.3, 32)
        rw_j = np.sqrt(0.12 + 3.2*corr_d + 2.0*corr_h).astype(np.float32)
        ew_j, ev_j = _v2_fast_top_eigh(((Gm_all/float(N_tr)).astype(np.float32)*rw_j[:, None]*rw_j[None, :]).astype(np.float64) + 0.08*np.eye(D_tot), 224, 3001)
        Pj224 = np.ascontiguousarray(rw_j[:, None]*(ev_j*((ew_j+0.05)**(-0.35))[None, :]).astype(np.float32), np.float32)
        p_m2_tr, Pm2, prm2, gm2, Wm2, bm2 = fit_hkrr(np.hstack([Zs32, M_tr @ Pj224.astype(np.float16).astype(np.float32)]), np.hstack([Ps32, Pj224]).astype(np.float16), M_tr[:, lin_m2_idx], 6656, 1280, [26000., 80000.], 0.28, 2028, y_tr)

        Zs_d, Ps_d = oof_proc(lambda yb: np.column_stack([1.5*yb[:,0], yb[:,0]-0.55*yb[:,1], np.maximum(0., yb[:,0]-0.8), np.maximum(0., yb[:,0]-1.8), np.maximum(0., yb[:,0]-2.7), np.minimum(0., yb[:,0]+0.7), (yb[:,0]>0.5).astype(np.float32), (yb[:,0]>1.6).astype(np.float32), (yb[:,0]>2.5).astype(np.float32), np.maximum(0., yb[:,0])*(yb[:,1]<0.).astype(np.float32)]).astype(np.float32), 0.30, 2.4, 10)
        rw_d = np.sqrt(0.08 + 4.0*corr_d + 0.4*corr_h).astype(np.float32)
        ew_d, ev_d = _v2_fast_top_eigh(((Gm_all/float(N_tr)).astype(np.float32)*rw_d[:, None]*rw_d[None, :]).astype(np.float64) + 0.08*np.eye(D_tot), 70, 3002)
        Pd70 = np.ascontiguousarray(rw_d[:, None]*(ev_d*((ew_d+0.05)**(-0.35))[None, :]).astype(np.float32), np.float32)
        p_m3d_tr, Pm3d, prm3d, gm3d, Wm3d, bm3d = fit_hkrr(np.hstack([Zs_d, M_tr @ Pd70.astype(np.float16).astype(np.float32)]), np.hstack([Ps_d, Pd70]).astype(np.float16), M_tr[:, :H_lim], 5120, 1024, [18000., 55000.], 0.25, 2029, y_tr)

        Zs_h, Ps_h = oof_proc(lambda yb: np.column_stack([1.5*yb[:,1], yb[:,1]-0.45*yb[:,0], np.maximum(0., yb[:,1]-0.8), np.maximum(0., yb[:,1]-1.8), np.maximum(0., yb[:,1]-2.7), np.minimum(0., yb[:,1]+0.7), (yb[:,1]>0.5).astype(np.float32), (yb[:,1]>1.6).astype(np.float32), (yb[:,1]>2.5).astype(np.float32), np.maximum(0., yb[:,1])*(yb[:,0]<0.).astype(np.float32)]).astype(np.float32), 0.30, 2.4, 10)
        rw_h = np.sqrt(0.08 + 0.4*corr_d + 4.0*corr_h).astype(np.float32)
        ew_h, ev_h = _v2_fast_top_eigh(((Gm_all/float(N_tr)).astype(np.float32)*rw_h[:, None]*rw_h[None, :]).astype(np.float64) + 0.08*np.eye(D_tot), 54, 3003)
        Ph54 = np.ascontiguousarray(rw_h[:, None]*(ev_h*((ew_h+0.05)**(-0.35))[None, :]).astype(np.float32), np.float32)
        p_m3h_tr, Pm3h, prm3h, gm3h, Wm3h, bm3h = fit_hkrr(np.hstack([Zs_h, M_tr @ Ph54.astype(np.float16).astype(np.float32)]), np.hstack([Ps_h, Ph54]).astype(np.float16), M_tr[:, :H_lim], 4096, 1024, [18000., 55000.], 0.25, 2030, y_tr)

        p_pr4 = (0.45*p_m1_tr + 0.15*p_m2_tr + 0.20*p_m3d_tr + 0.20*p_m3h_tr).astype(np.float32)
        res4 = (y_tr - p_pr4).astype(np.float32)
        Zs_c, Ps_c = oof_proc(lambda yb: np.column_stack([yb[:,0]-0.6*yb[:,1], yb[:,1]-0.5*yb[:,0], np.maximum(0., yb[:,0]-1.2), np.maximum(0., yb[:,1]-1.2), np.maximum(0., yb[:,0]-2.4), np.maximum(0., yb[:,1]-2.4), np.minimum(0., yb[:,0]+0.9), np.minimum(0., yb[:,1]+0.9), np.maximum(0., yb[:,0])*(yb[:,1]<-0.2).astype(np.float32), np.maximum(0., yb[:,1])*(yb[:,0]<-0.2).astype(np.float32), (np.abs(yb[:,0])>1.8).astype(np.float32), (np.abs(yb[:,1])>1.8).astype(np.float32)]).astype(np.float32), 0.35, 2.1, 12)
        r4d, r4h = (res4[:,0]-res4[:,0].mean())/(res4[:,0].std()+1e-6), (res4[:,1]-res4[:,1].mean())/(res4[:,1].std()+1e-6)
        rw_r = np.sqrt(0.06 + 4.5*np.abs((M_tr.T @ r4d)/N_tr) + 3.5*np.abs((M_tr.T @ r4h)/N_tr) + 0.8*corr_d).astype(np.float32)
        ew_r, ev_r = _v2_fast_top_eigh(((Gm_all/float(N_tr)).astype(np.float32)*rw_r[:, None]*rw_r[None, :]).astype(np.float64) + 0.08*np.eye(D_tot), 116, 3009)
        Pr116 = np.ascontiguousarray(rw_r[:, None]*(ev_r*((ew_r+0.05)**(-0.35))[None, :]).astype(np.float32), np.float32)
        d5_tr, Pm5, prm5, gm5, Wm5, bm5 = fit_hkrr(np.hstack([Zs_c, M_tr @ Pr116.astype(np.float16).astype(np.float32)]), np.hstack([Ps_c, Pr116]).astype(np.float16), M_tr[:, :H_lim], 5120, 1024, [110000., 300000., 800000.], 0.45, 2035, res4, y_tr, p_pr4)
        p_m5_tr = (p_pr4 + d5_tr).astype(np.float32)

        cand_tr = [p_anch_tr, p_m1_tr, p_m2_tr, p_m3d_tr, p_m3h_tr, p_m5_tr]
        n_m = len(cand_tr); w_prior = np.array([1.0/n_m]*n_m + [0.0], np.float64); eye_m = np.eye(n_m + 1); eye_m[-1, -1] = 0.0
        p_base_tr = np.empty_like(y_tr); W_simplex = np.zeros((n_m + 1, 2), np.float32)
        for c in range(2):
            Xt = np.column_stack([m[:, c] for m in cand_tr] + [np.ones(N_tr, np.float32)]).astype(np.float64)
            best_l, best_r, best_oof = None, -1.0, None
            for lm in [50.0, 200.0, 800.0, 3200.0, 12000.0]:
                oof_c = np.empty(N_tr, np.float32)
                for fid in range(4):
                    mf = (folds == fid)
                    oof_c[mf] = (Xt[mf] @ _v2_solve_nn_simplex_ridge(Xt[~mf].T @ Xt[~mf], Xt[~mf].T @ y_tr[~mf, c], lm*0.75, eye_m, w_prior)).astype(np.float32)
                rc_v = mchr(oof_c, y_tr[:, c])
                if rc_v > best_r: best_r, best_l, best_oof = rc_v, lm, oof_c
            p_base_tr[:, c] = best_oof
            W_simplex[:, c] = _v2_solve_nn_simplex_ridge(Xt.T @ Xt, Xt.T @ y_tr[:, c], best_l, eye_m, w_prior).astype(np.float32)

        Z9a_tr = Cn_tr[:, 104 + 872 + 570 + 320:]
        Xv_t = _build_veto_features(p_base_tr, Z9a_tr, e9a_tr)
        mv_v, sv_v = Xv_t.mean(0, keepdims=True).astype(np.float32), np.maximum(Xv_t.std(0, keepdims=True), 1e-5).astype(np.float32)
        Xvt_n = np.clip((Xv_t - mv_v)/sv_v, -4.5, 4.5); res_b = (y_tr - p_base_tr).astype(np.float64)
        lams_v = [25000., 75000., 220000.]; oof_v = {lv: np.empty_like(y_tr) for lv in lams_v}
        for fid in range(4):
            mf = (folds == fid); rm = res_b[~mf].mean(0, keepdims=True)
            Gv, Hv = (Xvt_n[~mf].T @ Xvt_n[~mf]).astype(np.float64), (Xvt_n[~mf].T @ (res_b[~mf] - rm)).astype(np.float64)
            for lv in lams_v: oof_v[lv][mf] = p_base_tr[mf] + (Xvt_n[mf] @ solve(Gv + lv*np.eye(Xvt_n.shape[1]), Hv, assume_a="pos") + rm).astype(np.float32)
        p_param_tr = p_base_tr.copy(); W_veto, b_veto = np.zeros((Xvt_n.shape[1], 2), np.float32), np.zeros(2, np.float32)
        Gv_all, rm_all = (Xvt_n.T @ Xvt_n).astype(np.float64), res_b.mean(0, keepdims=True)
        for c in range(2):
            r0 = mchr(p_base_tr[:, c], y_tr[:, c]); bl = max(lams_v, key=lambda lv: mchr(oof_v[lv][:, c], y_tr[:, c]))
            if mchr(oof_v[bl][:, c], y_tr[:, c]) > r0 + 1e-5:
                p_param_tr[:, c] = oof_v[bl][:, c]
                W_veto[:, c] = solve(Gv_all + (bl*1.33)*np.eye(Xvt_n.shape[1]), (Xvt_n.T @ (res_b[:, c] - rm_all[0, c])).astype(np.float64), assume_a="pos").astype(np.float32)
                b_veto[c] = float(rm_all[0, c])

        _v2_fast_savez(
            os.path.join(checkpoint_dir, "hl_v2_stage4.npz"),
            H_lim=np.int32(H_lim), D_tot=np.int32(D_tot), Wa_anch=Wa_anch,
            ep_idx=ep_idx, gate_idx=gate_idx, lin_m1_idx=lin_m1_idx, lin_m2_idx=lin_m2_idx,
            W_m1_eff=Wm1, b_m1_eff=bm1,
            P_m2=Pm2, pr_m2=prm2, g_m2=gm2, W_m2_eff=Wm2, b_m2_eff=bm2,
            P_m3d=Pm3d, pr_m3d=prm3d, g_m3d=gm3d, W_m3d_eff=Wm3d, b_m3d_eff=bm3d,
            P_m3h=Pm3h, pr_m3h=prm3h, g_m3h=gm3h, W_m3h_eff=Wm3h, b_m3h_eff=bm3h,
            P_m5=Pm5, pr_m5=prm5, g_m5=gm5, W_m5_eff=Wm5, b_m5_eff=bm5,
            W_simplex=W_simplex, mv_v=mv_v, sv_v=sv_v, W_veto=W_veto, b_veto=b_veto,
        )

        # Homology fit strictly via 4-Chr OOF
        m16_a = pext_mask_from_str("XXX.X.XXXX.X.XXX"); m16_b = pext_mask_from_str("XX.XX.XXXX.XX.XX"); m16_c = pext_mask_from_str("XXX..XXXXXX..XXX")
        m15_a = pext_mask_from_str("XXX.XX.X.XX.XXX"); m14_a = pext_mask_from_str("XXX..XXXX..XXX")
        ty4_f16 = np.hstack([y_tr, y_tr - p_param_tr]).astype(np.float16)
        ty4_tr = np.ascontiguousarray(ty4_f16, np.float32)
        hom_tr = np.zeros((N_tr, 36), np.float32)
        for fid in range(4):
            mf = (folds == fid)
            s_in, r_in, y_in = np.ascontiguousarray(seq_tr[~mf]), np.ascontiguousarray(rc_tr[~mf]), np.ascontiguousarray(ty4_tr[~mf])
            s_out, r_out = np.ascontiguousarray(seq_tr[mf]), np.ascontiguousarray(rc_tr[mf])
            hdl_f = lib2.hom_wide_build_cpp(_ptr(s_in), _ptr(r_in), len(s_in), L, ct.c_uint32(m16_a), ct.c_uint32(m16_b), ct.c_uint32(m16_c), ct.c_uint32(m15_a), ct.c_uint32(m14_a), _ptr(y_in))
            buf = np.zeros((int(mf.sum()), 36), np.float32)
            lib2.hom_wide_query_cpp(ct.c_void_p(hdl_f), _ptr(s_out), _ptr(r_out), int(mf.sum()), _ptr(buf))
            lib2.hom_wide_free_cpp(ct.c_void_p(hdl_f))
            hom_tr[mf] = buf
        Xh_t = _v2_build_hom36_meta(p_param_tr, hom_tr)
        mm_h = Xh_t.mean(0, keepdims=True, dtype=np.float64).astype(np.float32)
        sm_h = np.maximum(Xh_t.std(0, keepdims=True, dtype=np.float64), 1e-4).astype(np.float32)
        Xnt = np.hstack([np.clip((Xh_t - mm_h)/sm_h, -6.0, 6.0), np.ones((N_tr, 1), np.float32)]).astype(np.float64)
        eye_h = np.eye(Xnt.shape[1]); eye_h[-1, -1] = 0.0; res_h = (y_tr - p_param_tr).astype(np.float64)
        lams_h = [1200., 3600., 11000., 32000., 95000.]; oofs_h = {lh: np.empty_like(y_tr) for lh in lams_h}
        for fid in range(4):
            mf = (folds == fid); Gh, Hh = Xnt[~mf].T @ Xnt[~mf], Xnt[~mf].T @ res_h[~mf]
            for lh in lams_h: oofs_h[lh][mf] = p_param_tr[mf] + (Xnt[mf] @ solve(Gh + lh*eye_h, Hh, assume_a="pos")).astype(np.float32)
        Gh_all, Hh_all = Xnt.T @ Xnt, Xnt.T @ res_h
        p_full_tr = p_param_tr.copy(); W_hom, b_hom = np.zeros((Xh_t.shape[1], 2), np.float32), np.zeros(2, np.float32)
        for c in range(2):
            r_par = mchr(p_param_tr[:, c], y_tr[:, c]); bl = max(lams_h, key=lambda lh: mchr(oofs_h[lh][:, c], y_tr[:, c]))
            if mchr(oofs_h[bl][:, c], y_tr[:, c]) > r_par + 1e-5:
                p_full_tr[:, c] = oofs_h[bl][:, c]
                wc = solve(Gh_all + (bl*1.33)*eye_h, Hh_all[:, c], assume_a="pos")
                W_hom[:, c], b_hom[c] = wc[:-1].astype(np.float32), float(wc[-1])
        out_hom = os.path.join(checkpoint_dir, "hl_v2_homology.npz")
        _v2_fast_savez(out_hom, seq_nibbles=pack_nibbles(seq_tr), ty4_f16=ty4_f16, mm_h=mm_h, sm_h=sm_h, W_hom=W_hom, b_hom=b_hom)

        param_shards = ["hl_v2_base.npz", "hl_v2_eng_k.npz", "hl_v2_eng_j.npz", "hl_v2_eng_f.npz", "hl_v2_eng_b.npz", "hl_v2_eng_g.npz", "hl_v2_stage4.npz"]
        p_mib = sum(os.path.getsize(os.path.join(checkpoint_dir, fn)) for fn in param_shards) / (1024.0 * 1024.0)
        f_mib = p_mib + os.path.getsize(out_hom) / (1024.0 * 1024.0)
        with open(os.path.join(checkpoint_dir, "hl_meta.json"), "w") as jf:
            json.dump({
                "version": "hl_v2_core6",
                "n_train_unique_loci": int(N_tr),
                "n_chromosome_folds": 4,
                "H_lim": int(H_lim),
                "D_tot": int(D_tot),
                "parametric_shards": param_shards,
                "homology_shard": "hl_v2_homology.npz",
                "parametric_mib": round(p_mib, 3),
                "full_mib": round(f_mib, 3),
                "train_4chr_oof": {
                    "parametric_dev_pcc": round(float(pearsonr(p_param_tr[:, 0], y_tr[:, 0])[0]), 5),
                    "parametric_hk_pcc": round(float(pearsonr(p_param_tr[:, 1], y_tr[:, 1])[0]), 5),
                    "full_dev_pcc": round(float(pearsonr(p_full_tr[:, 0], y_tr[:, 0])[0]), 5),
                    "full_hk_pcc": round(float(pearsonr(p_full_tr[:, 1], y_tr[:, 1])[0]), 5),
                },
            }, jf, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Fit and package HL v2 Core6 DeepSTARR Regulatory Grammar.")
    parser.add_argument("--checkpoint-dir", default=os.path.join(BASE_DIR, "artifacts_hl"))
    parser.add_argument("--stage", choices=["all", "base", "g", "k", "j", "f", "b", "stage4"], default="all")
    args = parser.parse_args()
    fit_and_save(args.checkpoint_dir, stage=args.stage)


if __name__ == "__main__":
    main()
