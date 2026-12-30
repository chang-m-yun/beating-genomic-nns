"""
Policy v3: 6-Zone Radial Biophysics + Branchless AVX-512 Split-LUT 12-bp Dinucleotide Free-Energy PWMs +
Shea-Ackers Groove Partition Occupancy + Helical/Directional Syntax + Multi-Coordinate Stage-2 Epistasis.

Key scientific & algorithmic advances motivated by Train-OOF probes:
  1. Trimodal positional response in DeepSTARR (sharp 25-bp center summit, mid-flank troughs at +/-60 bp,
     and nucleosome-spaced rebounds at +/-98 bp) -> 6 smooth radial B-spline zones for all 112 PWMs,
     bimodal summit+shoulder spatial weighting for k-mers, plus explicit Summit/Trough contrast channels.
  2. Dinucleotide base-stacking & fast 12-bp PWM scanning -> De novo discovery across 5 orthogonal contrast
     targets (Dev-specific, Hk-specific, Shared Pioneer, Dev Silencer, Hk Silencer), fitted in closed form
     with 1st-order Markov dinucleotide couplings and evaluated via branchless Split 6-mer Lookup Tables
     (LUT_L[c6[p]] + LUT_M[mid] + LUT_R[c6[p+6]]).
  3. Exact RC-symmetric Shea-Ackers groove competition -> o_p = z_p / (1 + sum_{|q-p|<=4} z_q) plus
     homotypic head-to-tail tandem polarity and full cos + sin 10.5-bp helical phase cross-terms.
  4. Multi-coordinate closed-form Stage-2 calibrator -> Models MPRA detection floor, transcriptional
     saturation, enhanceosome multi-TF synergy, lone-motif damping, and Dev-vs-Hk promoter competition.
Zero neural networks, zero gradient descent.
"""
import os
import ctypes
import subprocess
import numpy as np

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "cpp_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

STAGE2_USES_STATE = True
RIDGE_LAMBDAS = [800.0, 2500.0, 7500.0, 22000.0, 65000.0]

N_PWM = 112
N_SUMMARY_PWM = 24
N_SYN_PROX = 28   # 28*29/2 = 406 proximal pairs (7..25 bp)
N_SYN_DIST = 24   # 24*25/2 = 300 medium/distal pairs (26..150 bp)
N_SYN_HEL  = 16   # 2 * (16*17/2) = 272 helical cos & sin pairs (7..45 bp)

TOP_K6_ZONES = 300  # 300 * 2 = 600 explicit Summit & MidTrough 6-mer channels
TOP_K7 = 400
TOP_K8 = 350
TOP_GKM = 500       # Screened across 8 gapped 6-base masks (spans 7..10 bp)

CPP_SRC = r"""
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <omp.h>

static inline float bimodal_prior(float r) {
    float g_sum = std::exp(-0.5f * (r / 26.0f) * (r / 26.0f));
    float g_shd = std::exp(-0.5f * ((r - 98.0f) / 15.0f) * ((r - 98.0f) / 15.0f));
    return 0.30f + 0.70f * g_sum + 0.32f * g_shd;
}

static inline void compute_radial_zones(float r, float z[6]) {
    const float knots[6] = {0.0f, 18.0f, 38.0f, 64.0f, 92.0f, 118.0f};
    for (int k = 0; k < 6; ++k) z[k] = 0.0f;
    if (r <= knots[0]) { z[0] = 1.0f; return; }
    if (r >= knots[5]) { z[5] = 1.0f; return; }
    for (int k = 0; k < 5; ++k) {
        if (r >= knots[k] && r <= knots[k + 1]) {
            float t = (r - knots[k]) / (knots[k + 1] - knots[k]);
            z[k] = 1.0f - t;
            z[k + 1] = t;
            return;
        }
    }
}

// Register-only extraction of 8 gapped 6-base masks from rolling 20-bit code!
//   M0: XXX.XXX    (vrun >= 7,  end at p -> midpoint p - 3)
//   M1: XXX..XXX   (vrun >= 8,  end at p -> midpoint p - 3.5)
//   M2: XXX...XXX  (vrun >= 9,  end at p -> midpoint p - 4)
//   M3: XXX....XXX (vrun >= 10, end at p -> midpoint p - 4.5)
//   M4: XX.XX.XX   (vrun >= 8)
//   M5: X.XXXX.X   (vrun >= 8)
//   M6: XX.XXX.X   (vrun >= 8)
//   M7: X.XXX.XX   (vrun >= 8)
static inline void accum_gkm_screen(uint32_t c20, int vrun, double w7, double w8, double w9, double w10, double yd, double yh, double* lxg, double* ldg, double* lhg) {
    if (vrun >= 7) {
        uint32_t g0 = ((c20 >> 2) & 0xFC0u) | (c20 & 0x3Fu);
        lxg[g0] += w7; ldg[g0] += w7 * yd; lhg[g0] += w7 * yh;
    }
    if (vrun >= 8) {
        uint32_t g1 = (1u << 12) | ((c20 >> 4) & 0xFC0u) | (c20 & 0x3Fu);
        uint32_t g4 = (4u << 12) | ((c20 >> 4) & 0xF00u) | ((c20 >> 2) & 0x0F0u) | (c20 & 0x00Fu);
        uint32_t g5 = (5u << 12) | ((c20 >> 4) & 0xC00u) | ((c20 >> 2) & 0x3FCu) | (c20 & 0x003u);
        uint32_t g6 = (6u << 12) | ((c20 >> 4) & 0xF00u) | ((c20 >> 2) & 0x0FCu) | (c20 & 0x003u);
        uint32_t g7 = (7u << 12) | ((c20 >> 4) & 0xC00u) | ((c20 >> 2) & 0x3F0u) | (c20 & 0x00Fu);
        lxg[g1] += w8; ldg[g1] += w8 * yd; lhg[g1] += w8 * yh;
        lxg[g4] += w8; ldg[g4] += w8 * yd; lhg[g4] += w8 * yh;
        lxg[g5] += w8; ldg[g5] += w8 * yd; lhg[g5] += w8 * yh;
        lxg[g6] += w8; ldg[g6] += w8 * yd; lhg[g6] += w8 * yh;
        lxg[g7] += w8; ldg[g7] += w8 * yd; lhg[g7] += w8 * yh;
    }
    if (vrun >= 9) {
        uint32_t g2 = (2u << 12) | ((c20 >> 6) & 0xFC0u) | (c20 & 0x3Fu);
        lxg[g2] += w9; ldg[g2] += w9 * yd; lhg[g2] += w9 * yh;
    }
    if (vrun >= 10) {
        uint32_t g3 = (3u << 12) | ((c20 >> 8) & 0xFC0u) | (c20 & 0x3Fu);
        lxg[g3] += w10; ldg[g3] += w10 * yd; lhg[g3] += w10 * yh;
    }
}

// 1. Screen 6-mers, 7-mers, 8-mers, and 8 gapped 6-base masks strictly on training fold
extern "C" void screen_v3(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* y_dev, const float* y_hk,
    const int32_t* map6, int n6,
    const int32_t* map7, int n7,
    const int32_t* map8, int n8,
    double* sum_x6, double* dot_d6, double* dot_h6,
    double* sum_x7, double* dot_d7, double* dot_h7,
    double* sum_x8, double* dot_d8, double* dot_h8,
    double* sum_xg, double* dot_dg, double* dot_hg // 8 * 4096 = 32768
) {
    const int ng = 8 * 4096;
    double w_pos[256];
    for (int p = 0; p < L; ++p) {
        w_pos[p] = (double)bimodal_prior(std::fabs((float)p - 124.0f));
    }

    #pragma omp parallel
    {
        double* lx6 = new double[n6](); double* ld6 = new double[n6](); double* lh6 = new double[n6]();
        double* lx7 = new double[n7](); double* ld7 = new double[n7](); double* lh7 = new double[n7]();
        double* lx8 = new double[n8](); double* ld8 = new double[n8](); double* lh8 = new double[n8]();
        double* lxg = new double[ng](); double* ldg = new double[ng](); double* lhg = new double[ng]();

        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            double yd = y_dev[i], yh = y_hk[i];
            for (int strand = 0; strand < 2; ++strand) {
                const uint8_t* s = (strand == 0) ? (seq + (size_t)i * L) : (rc + (size_t)i * L);
                uint32_t c20 = 0;
                int vrun = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = s[p];
                    if (b > 3) { vrun = 0; c20 = 0; continue; }
                    c20 = ((c20 << 2) | b) & 0xFFFFFu;
                    vrun++;
                    if (vrun >= 6) {
                        int id6 = map6[c20 & 0xFFFu];
                        double w = w_pos[p - 2];
                        lx6[id6] += w; ld6[id6] += w * yd; lh6[id6] += w * yh;
                    }
                    if (vrun >= 7) {
                        int id7 = map7[c20 & 0x3FFFu];
                        double w7 = w_pos[p - 3];
                        lx7[id7] += w7; ld7[id7] += w7 * yd; lh7[id7] += w7 * yh;
                        if (vrun >= 8) {
                            int id8 = map8[c20 & 0xFFFFu];
                            lx8[id8] += w7; ld8[id8] += w7 * yd; lh8[id8] += w7 * yh;
                        }
                        accum_gkm_screen(
                            c20, vrun, w7, w7,
                            (p >= 4) ? w_pos[p - 4] : w7,
                            (p >= 5) ? w_pos[p - 5] : w7,
                            yd, yh, lxg, ldg, lhg
                        );
                    }
                }
            }
        }
        #pragma omp critical
        {
            for (int k = 0; k < n6; ++k) { sum_x6[k] += lx6[k]; dot_d6[k] += ld6[k]; dot_h6[k] += lh6[k]; }
            for (int k = 0; k < n7; ++k) { sum_x7[k] += lx7[k]; dot_d7[k] += ld7[k]; dot_h7[k] += lh7[k]; }
            for (int k = 0; k < n8; ++k) { sum_x8[k] += lx8[k]; dot_d8[k] += ld8[k]; dot_h8[k] += lh8[k]; }
            for (int k = 0; k < ng; ++k) { sum_xg[k] += lxg[k]; dot_dg[k] += ldg[k]; dot_hg[k] += lhg[k]; }
        }
        delete[] lx6; delete[] ld6; delete[] lh6;
        delete[] lx7; delete[] ld7; delete[] lh7;
        delete[] lx8; delete[] ld8; delete[] lh8;
        delete[] lxg; delete[] ldg; delete[] lhg;
    }
}

// 2. Ultra-fast bit-parallel 12-bp Mono + Adjacent-Dinucleotide PWM builder around M=112 seed 7-mers
extern "C" void build_pwms_v3(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* role_weights,
    const int32_t* motif_roles,
    const int32_t* seeds7,
    int M,
    double* pos_mono,
    double* bg_mono,
    double* pos_di,
    double* bg_di
) {
    #pragma omp parallel
    {
        double* l_pm = new double[M * 48]();
        double* l_bm = new double[M * 48]();
        double* l_pd = new double[M * 176]();
        double* l_bd = new double[M * 176]();

        #pragma omp for schedule(static)
        for (int i = 0; i < N; i += 2) {
            const float* rw = role_weights + (size_t)i * 5;
            for (int strand = 0; strand < 2; ++strand) {
                const uint8_t* s = (strand == 0) ? (seq + (size_t)i * L) : (rc + (size_t)i * L);
                for (int p = 0; p <= L - 12; ++p) {
                    uint8_t or_all = 0;
                    for (int j = 0; j < 12; ++j) or_all |= s[p + j];
                    if (or_all > 3) continue;

                    uint32_t c7 = ((uint32_t)s[p+2] << 12) | ((uint32_t)s[p+3] << 10) |
                                  ((uint32_t)s[p+4] << 8)  | ((uint32_t)s[p+5] << 6)  |
                                  ((uint32_t)s[p+6] << 4)  | ((uint32_t)s[p+7] << 2)  | (uint32_t)s[p+8];

                    for (int m = 0; m < M; ++m) {
                        uint32_t diff = c7 ^ (uint32_t)seeds7[m];
                        int mm = __builtin_popcount((diff | (diff >> 1)) & 0x1555u);
                        if (mm <= 2) {
                            double match_w = (mm == 0) ? 1.0 : ((mm == 1) ? 0.85 : 0.20);
                            double wf = match_w * (double)rw[motif_roles[m]];
                            double* pm = l_pm + m * 48;
                            double* bm = l_bm + m * 48;
                            double* pd = l_pd + m * 176;
                            double* bd = l_bd + m * 176;
                            for (int j = 0; j < 12; ++j) {
                                uint8_t b = s[p + j];
                                bm[j * 4 + b] += match_w;
                                if (wf > 0.0) pm[j * 4 + b] += wf;
                            }
                            for (int j = 0; j < 11; ++j) {
                                int d2 = (s[p + j] << 2) | s[p + j + 1];
                                bd[j * 16 + d2] += match_w;
                                if (wf > 0.0) pd[j * 16 + d2] += wf;
                            }
                        }
                    }
                }
            }
        }
        #pragma omp critical
        {
            for (int k = 0; k < M * 48; ++k)  { pos_mono[k] += l_pm[k]; bg_mono[k] += l_bm[k]; }
            for (int k = 0; k < M * 176; ++k) { pos_di[k]   += l_pd[k]; bg_di[k]   += l_bd[k]; }
        }
        delete[] l_pm; delete[] l_bm; delete[] l_pd; delete[] l_bd;
    }
}

// Ultra-fast branchless degree-4 inline expf on [-12, 12] (zero libm calls -> auto-vectorizes cleanly!)
static inline float fast_expf(float x) {
    x = std::max(-12.0f, std::min(12.0f, x));
    float fx = x * 1.44269504f;
    int32_t k = (int32_t)(fx + (fx >= 0.0f ? 0.5f : -0.5f));
    float r = x - (float)k * 0.69314718f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.04166667f)));
    int32_t ki = (k + 127) << 23;
    float pow2k;
    std::memcpy(&pow2k, &ki, sizeof(float));
    return p * pow2k;
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + fast_expf(-x));
}

// Precompute branchless 12-bp Split-LUT index triples (sentinel 4096 / 16 when any base is 'N')
static inline void precompute_12bp_indices(
    const uint8_t* s_fwd, const uint8_t* s_rc, int L,
    int32_t* cLf, int32_t* mdf, int32_t* cRf,
    int32_t* cLr, int32_t* mdr, int32_t* cRr
) {
    const int W = L - 12 + 1;
    int16_t c6f[250], c6r[250];
    int code = 0, vrun = 0;
    for (int p = 0; p <= L - 6; ++p) { c6f[p] = -1; c6r[p] = -1; }
    for (int p = 0; p < L; ++p) {
        uint8_t b = s_fwd[p];
        if (b > 3) { vrun = 0; code = 0; }
        else { code = ((code << 2) | b) & 0xFFF; if (++vrun >= 6) c6f[p - 5] = (int16_t)code; }
    }
    code = 0; vrun = 0;
    for (int p = 0; p < L; ++p) {
        uint8_t b = s_rc[p];
        if (b > 3) { vrun = 0; code = 0; }
        else { code = ((code << 2) | b) & 0xFFF; if (++vrun >= 6) c6r[p - 5] = (int16_t)code; }
    }
    for (int p = 0; p < W; ++p) {
        int prc = W - 1 - p;
        int lf = c6f[p], rf = c6f[p + 6];
        int lr = c6r[prc], rr = c6r[prc + 6];
        if (lf >= 0 && rf >= 0 && lr >= 0 && rr >= 0) {
            cLf[p] = lf; cRf[p] = rf; mdf[p] = ((lf & 3) << 2) | (rf >> 10);
            cLr[p] = lr; cRr[p] = rr; mdr[p] = ((lr & 3) << 2) | (rr >> 10);
        } else {
            cLf[p] = 4096; cRf[p] = 4096; mdf[p] = 16;
            cLr[p] = 4096; cRr[p] = 4096; mdr[p] = 16;
        }
    }
}

// 3. Full Biophysical Feature Extractor v3
extern "C" void extract_v3(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* lut_L, const float* lut_M, const float* lut_R, int M, // (M,4097), (M,17), (M,4097)
    int n_prox, int n_dist, int n_hel,
    const int32_t* map5, int n5,
    const int32_t* map6, int n6,
    const int32_t* sel6z, int k6z,
    const int32_t* sel7, int k7,
    const int32_t* sel8, int k8,
    const int32_t* selg, int kg,
    float* out, int D
) {
    const int n_pairs_prox = (n_prox * (n_prox + 1)) / 2;
    const int n_pairs_dist = (n_dist * (n_dist + 1)) / 2;
    const int n_pairs_hel  = (n_hel  * (n_hel  + 1)) / 2;

    const int o_bio  = 0;
    const int o_pwm  = o_bio + 80;
    const int o_prox = o_pwm + M * 10;
    const int o_dist = o_prox + n_pairs_prox;
    const int o_helc = o_dist + n_pairs_dist;
    const int o_hels = o_helc + n_pairs_hel;
    const int o_syn2 = o_hels + n_pairs_hel;
    const int o_5    = o_syn2 + 2;
    const int o_6    = o_5 + n5;
    const int o_6z   = o_6 + n6;
    const int o_7    = o_6z + 2 * k6z;
    const int o_8    = o_7 + k7;
    const int o_g    = o_8 + k8;

    const int W = L - 12 + 1;

    float pwm_zones[256][6];
    float pwm_bimodal[256];
    for (int p = 0; p < W; ++p) {
        float r = std::fabs((float)p + 5.5f - 124.0f);
        compute_radial_zones(r, pwm_zones[p]);
        pwm_bimodal[p] = bimodal_prior(r);
    }

    float base_zones[256][6];
    float dinuc_zones[256][6];
    float w_bimod_base[256];
    float w_summit6[256];
    float w_trough6[256];
    float zone_norm_b[6] = {0,0,0,0,0,0};
    float zone_norm_d[6] = {0,0,0,0,0,0};

    for (int p = 0; p < L; ++p) {
        float rb = std::fabs((float)p - 124.0f);
        compute_radial_zones(rb, base_zones[p]);
        for (int z = 0; z < 6; ++z) zone_norm_b[z] += 2.0f * base_zones[p][z];
        w_bimod_base[p] = bimodal_prior(rb);
    }
    for (int p = 0; p < L - 1; ++p) {
        float rd = std::fabs((float)p + 0.5f - 124.0f);
        compute_radial_zones(rd, dinuc_zones[p]);
        for (int z = 0; z < 6; ++z) zone_norm_d[z] += 2.0f * dinuc_zones[p][z];
    }
    for (int p = 0; p <= L - 6; ++p) {
        float r6 = std::fabs((float)p + 2.5f - 124.0f);
        w_summit6[p] = std::exp(-0.5f * (r6 / 18.0f) * (r6 / 18.0f));
        w_trough6[p] = std::exp(-0.5f * ((r6 - 52.0f) / 18.0f) * ((r6 - 52.0f) / 18.0f));
    }

    float hel_cos[64], hel_sin[64];
    for (int d = 0; d < 64; ++d) {
        float env = std::exp(-(float)d / 28.0f);
        hel_cos[d] = env * std::cos(6.2831853f * (float)d / 10.5f);
        hel_sin[d] = env * std::sin(6.2831853f * (float)d / 10.5f);
    }

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        float* row = out + (size_t)i * D;
        std::memset(row, 0, sizeof(float) * D);
        const uint8_t* s_fwd = seq + (size_t)i * L;
        const uint8_t* s_rc  = rc  + (size_t)i * L;

        // --- Block A: DNA Shape, 6-Zone GC/CpG/AT-step & Repeat Biophysics [0..79] ---
        int max_at = 0, cat = 0, max_gc = 0, cgc = 0;
        int pa4 = 0, pa7 = 0, td2 = 0, td3 = 0;
        int k3h[64]; std::memset(k3h, 0, sizeof(k3h)); int vk3 = 0;

        for (int p = 0; p < L; ++p) {
            uint8_t b = s_fwd[p];
            if (b == 0 || b == 3) { cat++; cgc = 0; if (cat > max_at) max_at = cat; }
            else if (b == 1 || b == 2) { cgc++; cat = 0; if (cgc > max_gc) max_gc = cgc; }
            else { cat = 0; cgc = 0; }

            if (p >= 3 && (b|s_fwd[p-1]|s_fwd[p-2]|s_fwd[p-3]) <= 3) {
                if (b==s_fwd[p-1] && b==s_fwd[p-2] && b==s_fwd[p-3] && (b==0||b==3)) pa4++;
                if (b==s_fwd[p-2] && s_fwd[p-1]==s_fwd[p-3]) td2++;
            }
            if (p >= 5 && (b|s_fwd[p-1]|s_fwd[p-2]|s_fwd[p-3]|s_fwd[p-4]|s_fwd[p-5]) <= 3) {
                if (b==s_fwd[p-3] && s_fwd[p-1]==s_fwd[p-4] && s_fwd[p-2]==s_fwd[p-5]) td3++;
            }
            if (p >= 6 && b <= 3) {
                bool sm = true;
                for (int r = 1; r <= 6; ++r) if (s_fwd[p-r] != b) { sm = false; break; }
                if (sm && (b == 0 || b == 3)) pa7++;
            }
            if (p >= 2 && (b|s_fwd[p-1]|s_fwd[p-2]) <= 3) {
                k3h[(s_fwd[p-2]<<4)|(s_fwd[p-1]<<2)|b]++; vk3++;
            }
        }
        float ent3 = 0.0f;
        if (vk3 > 0) {
            for (int c = 0; c < 64; ++c) if (k3h[c] > 0) {
                float pr = (float)k3h[c] / (float)vk3;
                ent3 -= pr * std::log(pr);
            }
        }
        row[0] = (float)max_at / 20.0f;
        row[1] = (float)max_gc / 20.0f;
        row[2] = std::log1pf((float)pa4);
        row[3] = std::log1pf((float)pa7);
        row[4] = std::log1pf((float)td2);
        row[5] = std::log1pf((float)td3);
        row[6] = ent3;

        for (int strand = 0; strand < 2; ++strand) {
            const uint8_t* s = (strand == 0) ? s_fwd : s_rc;
            for (int p = 0; p < L; ++p) {
                uint8_t b = s[p];
                if (b == 1 || b == 2) {
                    for (int z = 0; z < 6; ++z) row[7 + z] += base_zones[p][z];
                }
            }
            for (int p = 0; p < L - 1; ++p) {
                uint8_t b0 = s[p], b1 = s[p + 1];
                if ((b0 | b1) > 3) continue;
                int d2 = (b0 << 2) | b1;
                if (d2 == 6) {
                    for (int z = 0; z < 6; ++z) row[13 + z] += dinuc_zones[p][z];
                }
                if ((b0 == 0 || b0 == 3) && (b1 == 0 || b1 == 3)) {
                    for (int z = 0; z < 6; ++z) row[19 + z] += dinuc_zones[p][z];
                }
                float rd = std::fabs((float)p + 0.5f - 124.0f);
                int ring = (rd < 34.0f) ? 0 : ((rd < 78.0f) ? 1 : 2);
                float rnorm = (ring == 0) ? (0.5f / 68.0f) : ((ring == 1) ? (0.5f / 88.0f) : (0.5f / 92.0f));
                row[25 + ring * 16 + d2] += rnorm;
            }
        }
        for (int z = 0; z < 6; ++z) {
            row[7 + z]  /= std::max(zone_norm_b[z], 1.0f);
            row[13 + z] /= std::max(zone_norm_d[z], 1.0f);
            row[19 + z] /= std::max(zone_norm_d[z], 1.0f);
        }
        float gc_core = 0.5f * (row[7] + row[8]);
        float cpg_core = 0.5f * (row[13] + row[14]);
        float gc_glob = (row[7]+row[8]+row[9]+row[10]+row[11]+row[12]) / 6.0f;
        float cpg_glob = (row[13]+row[14]+row[15]+row[16]+row[17]+row[18]) / 6.0f;
        row[73] = cpg_core / (gc_core * gc_core + 0.02f);
        row[74] = cpg_glob / (gc_glob * gc_glob + 0.02f);
        row[75] = row[7] - row[9];
        row[76] = row[11] - row[9];

        // --- Block B: Branchless AVX-512 Split-LUT 12-bp PWM Scan + Shea-Ackers 6-Zone ---
        int32_t cLf[240], mdf[240], cRf[240], cLr[240], mdr[240], cRr[240];
        precompute_12bp_indices(s_fwd, s_rc, L, cLf, mdf, cRf, cLr, mdr, cRr);

        int n_peaks[32];
        int peak_pos[32][240];
        float peak_val[32][240];
        for (int m = 0; m < n_prox; ++m) n_peaks[m] = 0;

        float pos_total_occ[240];
        std::memset(pos_total_occ, 0, sizeof(pos_total_occ));
        float distinct_tf_sum = 0.0f, total_tf_occ = 0.0f;

        float ef_arr[240], er_arr[240], z_arr[240], pol_arr[240], o_arr[240];

        for (int m = 0; m < M; ++m) {
            const float* tL = lut_L + (size_t)m * 4097;
            const float* tM = lut_M + (size_t)m * 17;
            const float* tR = lut_R + (size_t)m * 4097;

            // L1D-resident branchless SIMD gather loops (16 KB table per pass -> zero L1 thrashing!)
            for (int p = 0; p < W; ++p) {
                ef_arr[p] = tL[cLf[p]] + tM[mdf[p]];
                er_arr[p] = tL[cLr[p]] + tM[mdr[p]];
            }
            for (int p = 0; p < W; ++p) {
                ef_arr[p] += tR[cRf[p]];
                er_arr[p] += tR[cRr[p]];
            }

            float occ_lo = 0.0f;
            float max_e = -10.0f;
            bool any_hi = false;

            for (int p = 0; p < W; ++p) {
                float ef = ef_arr[p], er = er_arr[p];
                float emax = (ef >= er) ? ef : er;
                z_arr[p] = 0.0f;
                pol_arr[p] = 0.0f;
                if (emax < -20.0f) continue;

                float wb = pwm_bimodal[p];
                if (emax + 0.7f * wb > max_e) max_e = emax + 0.7f * wb;

                if (emax > 2.0f) {
                    occ_lo += wb * fast_sigmoid(0.95f * (emax - 4.5f));
                    if (emax > 3.2f) {
                        float zf = (ef > 2.5f) ? fast_expf(1.25f * (ef - 6.2f)) : 0.0f;
                        float zr = (er > 2.5f) ? fast_expf(1.25f * (er - 6.2f)) : 0.0f;
                        float zsum = zf + zr;
                        z_arr[p] = zsum;
                        pol_arr[p] = (zf - zr) / (zsum + 1e-6f);
                        any_hi = true;
                    }
                }
            }

            float z_occ[6] = {0,0,0,0,0,0};
            float raw_hi_sum = 0.0f;
            float tandem_orient = 0.0f;

            if (any_hi) {
                for (int p = 0; p < W; ++p) {
                    float op = 0.0f;
                    if (z_arr[p] > 0.0f) {
                        // Bit-exact palindrome-symmetric 9-bp sum: (zl + zr) == (zr + zl) in IEEE-754!
                        float win_z = z_arr[p];
                        for (int k = 1; k <= 4; ++k) {
                            float zl = (p - k >= 0) ? z_arr[p - k] : 0.0f;
                            float zr = (p + k < W)  ? z_arr[p + k] : 0.0f;
                            win_z += (zl + zr);
                        }
                        op = z_arr[p] / (1.0f + win_z);
                    }
                    o_arr[p] = op;
                    if (op > 0.0f) {
                        raw_hi_sum += op;
                        pos_total_occ[p] += op;
                        const float* pz = pwm_zones[p];
                        z_occ[0] += pz[0] * op;
                        z_occ[1] += pz[1] * op;
                        z_occ[2] += pz[2] * op;
                        z_occ[3] += pz[3] * op;
                        z_occ[4] += pz[4] * op;
                        z_occ[5] += pz[5] * op;
                    }
                }

                // Full-width W=240 peak array guarantees ZERO truncation asymmetry!
                int loc_p[240];
                float loc_v[240], loc_pol[240];
                int n_loc = 0;
                for (int p = 0; p < W; ++p) {
                    float op = o_arr[p];
                    if (op > 0.14f) {
                        float prev = (p > 0) ? o_arr[p - 1] : 0.0f;
                        float next = (p + 1 < W) ? o_arr[p + 1] : 0.0f;
                        if (op >= prev && op >= next) {
                            loc_p[n_loc] = p;
                            loc_v[n_loc] = op;
                            loc_pol[n_loc] = pol_arr[p];
                            n_loc++;
                        }
                    }
                }
                for (int a = 0; a < n_loc; ++a) {
                    for (int b = a + 1; b < n_loc; ++b) {
                        int d = loc_p[b] - loc_p[a];
                        if (d >= 7 && d <= 36) {
                            tandem_orient += loc_v[a] * loc_v[b] * (loc_pol[a] * loc_pol[b]);
                        }
                    }
                }
                if (m < n_prox) {
                    n_peaks[m] = n_loc;
                    for (int k = 0; k < n_loc; ++k) {
                        peak_pos[m][k] = loc_p[k];
                        peak_val[m][k] = loc_v[k];
                    }
                }
            }

            int base_idx = o_pwm + m * 10;
            for (int z = 0; z < 6; ++z) row[base_idx + z] = std::log1pf(z_occ[z]);
            row[base_idx + 6] = std::log1pf(occ_lo);
            row[base_idx + 7] = (max_e < -5.0f) ? -5.0f : max_e * 0.2f;
            row[base_idx + 8] = std::log1pf(std::max(0.0f, raw_hi_sum - 0.85f));
            row[base_idx + 9] = tandem_orient;

            distinct_tf_sum += std::tanh(raw_hi_sum);
            total_tf_occ += raw_hi_sum;
        }

        float cur_win = 0.0f, max_win35 = 0.0f;
        for (int p = 0; p < W; ++p) {
            cur_win += pos_total_occ[p];
            if (p >= 35) cur_win -= pos_total_occ[p - 35];
            if (cur_win > max_win35) max_win35 = cur_win;
        }
        row[77] = std::log1pf(distinct_tf_sum);
        row[78] = distinct_tf_sum / (total_tf_occ + 0.5f);
        row[79] = std::log1pf(max_win35);

        // --- Block C: Pairwise Cis-Regulatory Syntax ---
        int pair_p = 0, pair_d = 0, pair_h = 0;
        float hetero_prox_sum = 0.0f, hel_pos_sum = 0.0f;
        for (int a = 0; a < n_prox; ++a) {
            for (int b = a; b < n_prox; ++b) {
                float s_prox = 0.0f, s_dist = 0.0f, s_hc = 0.0f, s_hs = 0.0f;
                int na = n_peaks[a], nb = n_peaks[b];
                if (na > 0 && nb > 0) {
                    for (int ia = 0; ia < na; ++ia) {
                        int pa = peak_pos[a][ia];
                        float va = peak_val[a][ia];
                        int ib_start = (a == b) ? (ia + 1) : 0;
                        for (int ib = ib_start; ib < nb; ++ib) {
                            int d = std::abs(pa - peak_pos[b][ib]);
                            if (d < 7) continue;
                            float prod = va * peak_val[b][ib];
                            if (d <= 25) s_prox += prod;
                            else if (d <= 150) s_dist += prod;
                            if (a < n_hel && b < n_hel && d <= 45) {
                                s_hc += prod * hel_cos[d];
                                s_hs += prod * hel_sin[d];
                            }
                        }
                    }
                }
                row[o_prox + pair_p++] = std::log1pf(s_prox);
                if (a != b) hetero_prox_sum += s_prox;
                if (a < n_dist && b < n_dist) {
                    row[o_dist + pair_d++] = std::log1pf(s_dist);
                }
                if (a < n_hel && b < n_hel) {
                    row[o_helc + pair_h] = s_hc;
                    row[o_hels + pair_h] = s_hs;
                    if (s_hc > 0.0f) hel_pos_sum += s_hc;
                    pair_h++;
                }
            }
        }
        row[o_syn2 + 0] = std::log1pf(hetero_prox_sum);
        row[o_syn2 + 1] = std::log1pf(hel_pos_sum);

        // --- Block D: Register-Bitshift Spatial k-mers & 8-Mask Gapped 6-mers ---
        int16_t last_seen[256];
        for (int strand = 0; strand < 2; ++strand) {
            std::fill(last_seen, last_seen + 256, (int16_t)-10);
            const uint8_t* s = (strand == 0) ? s_fwd : s_rc;
            uint32_t c20 = 0;
            int vrun = 0;
            for (int p = 0; p < L; ++p) {
                uint8_t b = s[p];
                if (b > 3) { vrun = 0; c20 = 0; continue; }
                c20 = ((c20 << 2) | b) & 0xFFFFFu;
                vrun++;
                if (vrun >= 5) {
                    uint32_t c5 = c20 & 0x3FFu;
                    int hslot = c5 & 255;
                    float damp = (p - last_seen[hslot] < 4) ? 0.20f : 1.0f;
                    last_seen[hslot] = (int16_t)p;
                    row[o_5 + map5[c5]] += damp * w_bimod_base[p - 2];

                    if (vrun >= 6) {
                        uint32_t c6 = c20 & 0xFFFu;
                        row[o_6 + map6[c6]] += damp * w_bimod_base[p - 2];
                        int id6z = sel6z[c6];
                        if (id6z >= 0) {
                            int p6 = p - 5;
                            row[o_6z + id6z]       += damp * w_summit6[p6];
                            row[o_6z + k6z + id6z] += damp * w_trough6[p6];
                        }
                    }
                    if (vrun >= 7) {
                        float w7 = w_bimod_base[p - 3];
                        int id7 = sel7[c20 & 0x3FFFu];
                        if (id7 >= 0) row[o_7 + id7] += damp * w7;

                        int g0 = selg[((c20 >> 2) & 0xFC0u) | (c20 & 0x3Fu)];
                        if (g0 >= 0) row[o_g + g0] += w7;

                        if (vrun >= 8) {
                            int id8 = sel8[c20 & 0xFFFFu];
                            if (id8 >= 0) row[o_8 + id8] += damp * w7;

                            int g1 = selg[(1u << 12) | ((c20 >> 4) & 0xFC0u) | (c20 & 0x3Fu)];
                            int g4 = selg[(4u << 12) | ((c20 >> 4) & 0xF00u) | ((c20 >> 2) & 0x0F0u) | (c20 & 0x00Fu)];
                            int g5 = selg[(5u << 12) | ((c20 >> 4) & 0xC00u) | ((c20 >> 2) & 0x3FCu) | (c20 & 0x003u)];
                            int g6 = selg[(6u << 12) | ((c20 >> 4) & 0xF00u) | ((c20 >> 2) & 0x0FCu) | (c20 & 0x003u)];
                            int g7 = selg[(7u << 12) | ((c20 >> 4) & 0xC00u) | ((c20 >> 2) & 0x3F0u) | (c20 & 0x00Fu)];
                            if (g1 >= 0) row[o_g + g1] += w7;
                            if (g4 >= 0) row[o_g + g4] += w7;
                            if (g5 >= 0) row[o_g + g5] += w7;
                            if (g6 >= 0) row[o_g + g6] += w7;
                            if (g7 >= 0) row[o_g + g7] += w7;

                            if (vrun >= 9) {
                                int g2 = selg[(2u << 12) | ((c20 >> 6) & 0xFC0u) | (c20 & 0x3Fu)];
                                if (g2 >= 0) row[o_g + g2] += w_bimod_base[p - 4];
                                if (vrun >= 10) {
                                    int g3 = selg[(3u << 12) | ((c20 >> 8) & 0xFC0u) | (c20 & 0x3Fu)];
                                    if (g3 >= 0) row[o_g + g3] += w_bimod_base[p - 5];
                                }
                            }
                        }
                    }
                }
            }
        }
        for (int d = o_5; d < D; ++d) {
            row[d] = std::log1pf(row[d]);
        }
    }
}

// 4. Ultra-Fast (<0.20s) 42-Dim Biophysical State Summary for Stage-2 Multi-Coordinate Epistasis
extern "C" void extract_summary_v3(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* lut_L, const float* lut_M, const float* lut_R,
    const int32_t* motif_roles, int M_sum,
    float* out_z
) {
    const int W = L - 12 + 1;
    float pwm_zones[256][6];
    for (int p = 0; p < W; ++p) {
        compute_radial_zones(std::fabs((float)p + 5.5f - 124.0f), pwm_zones[p]);
    }

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        float* zrow = out_z + (size_t)i * 42;
        std::memset(zrow, 0, sizeof(float) * 42);
        const uint8_t* s_fwd = seq + (size_t)i * L;
        const uint8_t* s_rc  = rc  + (size_t)i * L;

        int32_t cLf[240], mdf[240], cRf[240], cLr[240], mdr[240], cRr[240];
        precompute_12bp_indices(s_fwd, s_rc, L, cLf, mdf, cRf, cLr, mdr, cRr);

        float zone_tot[6] = {0,0,0,0,0,0};
        float role_tot[5] = {0,0,0,0,0};
        float pos_occ[240]; std::memset(pos_occ, 0, sizeof(pos_occ));
        float distinct_tf = 0.0f, total_tf = 0.0f;
        float ef_arr[240], er_arr[240], z_arr[240];

        for (int m = 0; m < M_sum; ++m) {
            const float* tL = lut_L + (size_t)m * 4097;
            const float* tM = lut_M + (size_t)m * 17;
            const float* tR = lut_R + (size_t)m * 4097;
            for (int p = 0; p < W; ++p) {
                ef_arr[p] = tL[cLf[p]] + tM[mdf[p]] + tR[cRf[p]];
                er_arr[p] = tL[cLr[p]] + tM[mdr[p]] + tR[cRr[p]];
            }
            bool any_hi = false;
            for (int p = 0; p < W; ++p) {
                z_arr[p] = 0.0f;
                float ef = ef_arr[p], er = er_arr[p];
                if (ef > 3.2f || er > 3.2f) {
                    float zf = (ef > 2.5f) ? fast_expf(1.25f * (ef - 6.2f)) : 0.0f;
                    float zr = (er > 2.5f) ? fast_expf(1.25f * (er - 6.2f)) : 0.0f;
                    z_arr[p] = zf + zr;
                    any_hi = true;
                }
            }
            float m_occ = 0.0f;
            if (any_hi) {
                float win_z = 0.0f;
                for (int q = 0; q <= 4 && q < W; ++q) win_z += z_arr[q];
                for (int p = 0; p < W; ++p) {
                    if (p + 4 < W && p > 0) win_z += z_arr[p + 4];
                    if (p - 5 >= 0) win_z -= z_arr[p - 5];
                    if (z_arr[p] > 0.0f) {
                        float op = z_arr[p] / (1.0f + win_z);
                        m_occ += op;
                        pos_occ[p] += op;
                        for (int kz = 0; kz < 6; ++kz) zone_tot[kz] += pwm_zones[p][kz] * op;
                    }
                }
            }
            zrow[m] = std::log1pf(m_occ);
            role_tot[motif_roles[m]] += m_occ;
            distinct_tf += std::tanh(m_occ);
            total_tf += m_occ;
        }
        for (int kz = 0; kz < 6; ++kz) zrow[24 + kz] = std::log1pf(zone_tot[kz]);
        zrow[30] = std::log1pf(role_tot[0]);
        zrow[31] = std::log1pf(role_tot[1]);
        zrow[32] = std::log1pf(role_tot[2]);
        zrow[33] = std::log1pf(role_tot[3] + role_tot[4]);

        float cwin = 0.0f, mwin = 0.0f;
        for (int p = 0; p < W; ++p) {
            cwin += pos_occ[p];
            if (p >= 35) cwin -= pos_occ[p - 35];
            if (cwin > mwin) mwin = cwin;
        }
        zrow[34] = std::log1pf(distinct_tf);
        zrow[35] = distinct_tf / (total_tf + 0.5f);
        zrow[36] = std::log1pf(mwin);

        int gc_c = 0, n_c = 0, gc_f = 0, n_f = 0, cpg = 0, n_d = 0, pa4 = 0;
        int k3h[64]; std::memset(k3h, 0, sizeof(k3h)); int vk3 = 0;
        for (int strand = 0; strand < 2; ++strand) {
            const uint8_t* s = (strand == 0) ? s_fwd : s_rc;
            for (int p = 0; p < L; ++p) {
                uint8_t b = s[p];
                if (b <= 3) {
                    float r = std::fabs((float)p - 124.0f);
                    if (r <= 36.0f) { n_c++; if (b==1||b==2) gc_c++; }
                    else if (r >= 75.0f) { n_f++; if (b==1||b==2) gc_f++; }
                }
                if (p + 1 < L && (s[p]|s[p+1]) <= 3) {
                    n_d++;
                    if (s[p]==1 && s[p+1]==2) cpg++;
                }
            }
        }
        for (int p = 0; p < L; ++p) {
            uint8_t b = s_fwd[p];
            if (p >= 3 && (b|s_fwd[p-1]|s_fwd[p-2]|s_fwd[p-3]) <= 3) {
                if (b==s_fwd[p-1] && b==s_fwd[p-2] && b==s_fwd[p-3] && (b==0||b==3)) pa4++;
            }
            if (p >= 2 && (b|s_fwd[p-1]|s_fwd[p-2]) <= 3) {
                k3h[(s_fwd[p-2]<<4)|(s_fwd[p-1]<<2)|b]++; vk3++;
            }
        }
        float gcc = (float)gc_c / std::max(n_c, 1);
        float gcf = (float)gc_f / std::max(n_f, 1);
        float cpgf = (float)cpg / std::max(n_d, 1);
        float gcall = 0.5f * (gcc + gcf);
        float ent3 = 0.0f;
        if (vk3 > 0) {
            for (int c = 0; c < 64; ++c) if (k3h[c] > 0) {
                float pr = (float)k3h[c] / (float)vk3;
                ent3 -= pr * std::log(pr);
            }
        }
        zrow[37] = gcc;
        zrow[38] = gcf;
        zrow[39] = cpgf / (gcall * gcall + 0.02f);
        zrow[40] = std::log1pf((float)pa4);
        zrow[41] = ent3;
    }
}
"""


def _rc_code(code, k):
    rc = 0
    for _ in range(k):
        rc = (rc << 2) | (3 - (code & 3))
        code >>= 2
    return rc


def _code_to_str(code, k):
    bases = "ACGT"
    return "".join(bases[(code >> (2 * (k - 1 - i))) & 3] for i in range(k))


def _build_canonical_map(k):
    mapping = np.zeros(4 ** k, dtype=np.int32)
    canon_to_idx = {}
    names = []
    for c in range(4 ** k):
        rc = _rc_code(c, k)
        canon = min(c, rc)
        if canon not in canon_to_idx:
            canon_to_idx[canon] = len(names)
            s1, s2 = _code_to_str(c, k), _code_to_str(rc, k)
            names.append(f"k{k}_{s1}" if s1 == s2 else f"k{k}_{min(s1,s2)}/{max(s1,s2)}")
        mapping[c] = canon_to_idx[canon]
    return mapping, names


def _get_lib():
    so_path = os.path.join(CACHE_DIR, "libv3.so")
    cpp_path = os.path.join(CACHE_DIR, "v3.cpp")
    need_build = not os.path.exists(so_path)
    if not need_build and os.path.exists(cpp_path):
        with open(cpp_path) as f:
            if f.read() != CPP_SRC:
                need_build = True
    if need_build:
        with open(cpp_path, "w") as f:
            f.write(CPP_SRC)
        subprocess.check_call(
            ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_path, "-o", so_path]
        )
    return ctypes.CDLL(so_path)


_STATIC_MAPS = None


def _get_static_maps():
    global _STATIC_MAPS
    if _STATIC_MAPS is None:
        m5, nm5 = _build_canonical_map(5)
        m6, nm6 = _build_canonical_map(6)
        m7, nm7 = _build_canonical_map(7)
        m8, nm8 = _build_canonical_map(8)

        rc_mask = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 7, 7: 6}
        mask_lbl = [
            "XXX.XXX", "XXX..XXX", "XXX...XXX", "XXX....XXX",
            "XX.XX.XX", "X.XXXX.X", "XX.XXX.X", "X.XXX.XX",
        ]
        mg = np.zeros(8 * 4096, dtype=np.int32)
        g_canon = {}
        nmg = []
        for m in range(8):
            rm = rc_mask[m]
            for c in range(4096):
                gid = (m << 12) | c
                rc_gid = (rm << 12) | _rc_code(c, 6)
                cn = min(gid, rc_gid)
                if cn not in g_canon:
                    g_canon[cn] = len(nmg)
                    nmg.append(f"gkm_{mask_lbl[m]}_{_code_to_str(c, 6)}")
                mg[gid] = g_canon[cn]
        _STATIC_MAPS = (m5, nm5, m6, nm6, m7, nm7, m8, nm8, mg, nmg)
    return _STATIC_MAPS


def _is_low_complexity(s):
    # Filter homopolymer-dominated seeds (>=5 of 7 identical bases, e.g., AAAAAGA) & simple repeats
    if max(s.count(b) for b in "ACGT") >= 5:
        return True
    if len(set(s)) <= 2:
        if any(b * 4 in s for b in "ACGT"):
            return True
        if all(s[i] == s[i - 2] for i in range(2, len(s))):
            return True
        if all(s[i] == s[i - 3] for i in range(3, len(s))):
            return True
    return False


def _shares_5mer(s1, s2):
    rc_trans = str.maketrans("ACGT", "TGCA")
    s2_rc = s2.translate(rc_trans)[::-1]
    subs1 = {s1[i : i + 5] for i in range(len(s1) - 4)}
    for t in (s2, s2_rc):
        for i in range(len(t) - 4):
            if t[i : i + 5] in subs1:
                return True
    return False


def _compile_split_luts(mono_w, di_w):
    """
    Compile 12-bp free-energy function into sentinel-padded L2-cached lookup tables:
      LUT_L[M, 4097], LUT_M[M, 17], LUT_R[M, 4097] (sentinel index 4096 / 16 = -50.0f for 'N').
    """
    M = mono_w.shape[0]
    codes = np.arange(4096, dtype=np.int32)
    b = np.stack([(codes >> (2 * (5 - j))) & 3 for j in range(6)], axis=1)
    d = (b[:, :-1] << 2) | b[:, 1:]

    lut_L = np.full((M, 4097), -50.0, dtype=np.float32)
    lut_R = np.full((M, 4097), -50.0, dtype=np.float32)
    lut_M = np.full((M, 17), -50.0, dtype=np.float32)

    lL = np.zeros((M, 4096), dtype=np.float32)
    lR = np.zeros((M, 4096), dtype=np.float32)
    for j in range(6):
        lL += mono_w[:, j, b[:, j]]
        lR += mono_w[:, j + 6, b[:, j]]
    for j in range(5):
        lL += di_w[:, j, d[:, j]]
        lR += di_w[:, j + 6, d[:, j]]
    lut_L[:, :4096] = lL
    lut_R[:, :4096] = lR
    lut_M[:, :16] = di_w[:, 5, :]
    return np.ascontiguousarray(lut_L), np.ascontiguousarray(lut_M), np.ascontiguousarray(lut_R)


def discover(seq_u8, rc_u8, bit4, rc_bit4, y):
    lib = _get_lib()
    m5, nm5, m6, nm6, m7, nm7, m8, nm8, mg, nmg = _get_static_maps()
    N, L = seq_u8.shape
    n6, n7, n8 = len(nm6), len(nm7), len(nm8)

    yd = (y[:, 0] - y[:, 0].mean()).astype(np.float32)
    yh = (y[:, 1] - y[:, 1].mean()).astype(np.float32)

    sx6 = np.zeros(n6, dtype=np.float64); dd6 = np.zeros(n6, dtype=np.float64); dh6 = np.zeros(n6, dtype=np.float64)
    sx7 = np.zeros(n7, dtype=np.float64); dd7 = np.zeros(n7, dtype=np.float64); dh7 = np.zeros(n7, dtype=np.float64)
    sx8 = np.zeros(n8, dtype=np.float64); dd8 = np.zeros(n8, dtype=np.float64); dh8 = np.zeros(n8, dtype=np.float64)
    sxg = np.zeros(8 * 4096, dtype=np.float64); ddg = np.zeros(8 * 4096, dtype=np.float64); dhg = np.zeros(8 * 4096, dtype=np.float64)

    seq_c = np.ascontiguousarray(seq_u8, dtype=np.uint8)
    rc_c = np.ascontiguousarray(rc_u8, dtype=np.uint8)

    lib.screen_v3(
        seq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int(N), ctypes.c_int(L),
        yd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        yh.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        m6.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.c_int(n6),
        m7.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.c_int(n7),
        m8.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.c_int(n8),
        sx6.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dd6.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dh6.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        sx7.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dd7.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dh7.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        sx8.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dd8.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dh8.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        sxg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ddg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dhg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )

    denom7 = np.sqrt(sx7 + 25.0)
    zd = dd7 / denom7 / (yd.std() + 1e-8)
    zh = dh7 / denom7 / (yh.std() + 1e-8)
    z_dev_spec = zd - 0.45 * zh
    z_hk_spec  = zh - 0.45 * zd
    z_pioneer  = 0.71 * (zd + zh)

    canon7_rep_code = np.zeros(n7, dtype=np.int32)
    canon7_rep_str = [""] * n7
    seen_c7 = np.zeros(n7, dtype=bool)
    for c in range(4 ** 7):
        cid = m7[c]
        if not seen_c7[cid]:
            seen_c7[cid] = True
            canon7_rep_code[cid] = c
            canon7_rep_str[cid] = _code_to_str(c, 7)

    buckets = [
        (0, np.argsort(-z_dev_spec), 6),
        (1, np.argsort(-z_hk_spec),  6),
        (2, np.argsort(-z_pioneer),  4),
        (3, np.argsort(zd),          4),
        (4, np.argsort(zh),          4),
        (0, np.argsort(-zd),         30),
        (1, np.argsort(-zh),         30),
        (2, np.argsort(-z_pioneer),  12),
        (3, np.argsort(zd),           8),
        (4, np.argsort(zh),           8),
    ]
    chosen_cids, chosen_strs, chosen_roles = [], [], []
    for role, order, quota in buckets:
        added = 0
        for cid in order:
            if sx7[cid] < 70:
                continue
            s = canon7_rep_str[cid]
            if _is_low_complexity(s):
                continue
            if any(_shares_5mer(s, ps) for ps in chosen_strs):
                continue
            chosen_cids.append(int(cid))
            chosen_strs.append(s)
            chosen_roles.append(role)
            added += 1
            if added == quota:
                break

    if len(chosen_cids) < N_PWM:
        for cid in np.argsort(-np.maximum(np.abs(zd), np.abs(zh))):
            if int(cid) not in chosen_cids and sx7[cid] >= 45 and not _is_low_complexity(canon7_rep_str[cid]):
                role = 0 if zd[cid] >= zh[cid] and zd[cid] >= 0 else (
                    1 if zh[cid] >= 0 else (3 if zd[cid] < zh[cid] else 4)
                )
                chosen_cids.append(int(cid))
                chosen_strs.append(canon7_rep_str[cid])
                chosen_roles.append(role)
                if len(chosen_cids) == N_PWM:
                    break

    seeds7 = np.array([canon7_rep_code[cid] for cid in chosen_cids], dtype=np.int32)
    motif_roles = np.array(chosen_roles, dtype=np.int32)
    M = len(seeds7)

    yd_s = yd / (yd.std() + 1e-8)
    yh_s = yh / (yh.std() + 1e-8)
    w0 = np.maximum(0.0, (yd_s - 0.35 * yh_s) - 0.65)
    w1 = np.maximum(0.0, (yh_s - 0.35 * yd_s) - 0.65)
    w2 = np.maximum(0.0, 0.71 * (yd_s + yh_s) - 0.70)
    w3 = np.maximum(0.0, -yd_s - 0.65)
    w4 = np.maximum(0.0, -yh_s - 0.65)
    role_weights = np.ascontiguousarray(np.column_stack([w0, w1, w2, w3, w4]), dtype=np.float32)

    pos_mono = np.zeros((M, 12, 4), dtype=np.float64)
    bg_mono  = np.zeros((M, 12, 4), dtype=np.float64)
    pos_di   = np.zeros((M, 11, 16), dtype=np.float64)
    bg_di    = np.zeros((M, 11, 16), dtype=np.float64)

    lib.build_pwms_v3(
        seq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int(N), ctypes.c_int(L),
        role_weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        motif_roles.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        seeds7.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int(M),
        pos_mono.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bg_mono.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pos_di.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bg_di.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )

    base_freq = np.array([(seq_u8 == b).mean() for b in range(4)], dtype=np.float64)
    base_freq /= base_freq.sum()
    di_prior = (base_freq[:, None] * base_freq[None, :]).reshape(16)

    mono_w = np.zeros((M, 12, 4), dtype=np.float32)
    di_w   = np.zeros((M, 11, 16), dtype=np.float32)
    pwm_labels = []
    role_names = ["DevAct", "HkAct", "Pioneer", "DevRep", "HkRep"]
    bases = "ACGT"

    for m in range(M):
        pm = pos_mono[m] + 15.0 * base_freq[None, :]
        pm /= pm.sum(axis=1, keepdims=True)
        bm_loc = bg_mono[m] + 25.0 * base_freq[None, :]
        bm_loc /= bm_loc.sum(axis=1, keepdims=True)
        bm = 0.25 * bm_loc + 0.75 * base_freq[None, :]

        lod_m = np.log(pm / bm)
        lod_m -= (lod_m * base_freq[None, :]).sum(axis=1, keepdims=True)

        pd = pos_di[m] + 24.0 * di_prior[None, :]
        pd /= pd.sum(axis=1, keepdims=True)
        bd_loc = bg_di[m] + 32.0 * di_prior[None, :]
        bd_loc /= bd_loc.sum(axis=1, keepdims=True)
        bd = 0.25 * bd_loc + 0.75 * di_prior[None, :]

        ind_p = (pm[:-1, :, None] * pm[1:, None, :]).reshape(11, 16)
        ind_b = (bm[:-1, :, None] * bm[1:, None, :]).reshape(11, 16)
        coup = 0.35 * (np.log(pd / np.maximum(ind_p, 1e-8)) - np.log(bd / np.maximum(ind_b, 1e-8)))
        coup -= (coup * di_prior[None, :]).sum(axis=1, keepdims=True)

        dp = lod_m[0].copy()
        for j in range(11):
            trans = coup[j].reshape(4, 4)
            dp = np.max(dp[:, None] + trans, axis=0) + lod_m[j + 1]
        max_e = float(np.max(dp))
        scale = 9.6 / max(max_e, 1.0)

        mono_w[m] = (lod_m * scale).astype(np.float32)
        di_w[m]   = (coup * scale).astype(np.float32)
        cons = "".join(bases[int(np.argmax(mono_w[m, j]))] for j in range(12))
        pwm_labels.append(f"PWM{m:03d}_{role_names[chosen_roles[m]]}_{cons}")

    lut_L, lut_M, lut_R = _compile_split_luts(mono_w, di_w)

    def pick_top(sx, dd, dh, top_k):
        denom = np.sqrt(sx + 20.0)
        z1 = np.abs(dd) / denom / (yd.std() + 1e-8)
        z2 = np.abs(dh) / denom / (yh.std() + 1e-8)
        sc = np.maximum(z1, z2)
        half = top_k // 2
        chosen = list(dict.fromkeys(list(np.argsort(-z1)[:half]) + list(np.argsort(-z2)[:half])))
        if len(chosen) < top_k:
            for j in np.argsort(-sc):
                if int(j) not in chosen:
                    chosen.append(int(j))
                    if len(chosen) == top_k:
                        break
        return np.array(chosen[:top_k], dtype=np.int32)

    top6z = pick_top(sx6, dd6, dh6, TOP_K6_ZONES)
    top7  = pick_top(sx7, dd7, dh7, TOP_K7)
    top8  = pick_top(sx8, dd8, dh8, TOP_K8)

    n_gc = len(nmg)
    sxg_c = np.bincount(mg, weights=sxg, minlength=n_gc)
    ddg_c = np.bincount(mg, weights=ddg, minlength=n_gc)
    dhg_c = np.bincount(mg, weights=dhg, minlength=n_gc)
    topg  = pick_top(sxg_c, ddg_c, dhg_c, TOP_GKM)

    c6z_lut = np.full(n6, -1, dtype=np.int32); c6z_lut[top6z] = np.arange(len(top6z), dtype=np.int32); sel6z = c6z_lut[m6]
    c7_lut  = np.full(n7, -1, dtype=np.int32); c7_lut[top7]   = np.arange(len(top7), dtype=np.int32);  sel7  = c7_lut[m7]
    c8_lut  = np.full(n8, -1, dtype=np.int32); c8_lut[top8]   = np.arange(len(top8), dtype=np.int32);  sel8  = c8_lut[m8]
    cg_lut  = np.full(n_gc, -1, dtype=np.int32); cg_lut[topg] = np.arange(len(topg), dtype=np.int32);  selg  = cg_lut[mg]

    znames = ["Summit", "Inner", "MidTrough", "OuterMid", "Shoulder", "Edge"]
    names = [
        "max_AT_run", "max_GC_run", "log_polyAT4", "log_polyAT7",
        "log_tandem2", "log_tandem3", "shannon_ent3",
    ]
    names.extend([f"GC_zone_{z}" for z in znames])
    names.extend([f"CpG_zone_{z}" for z in znames])
    names.extend([f"ATstep_zone_{z}" for z in znames])
    for rname in ["core", "trough", "shoulder"]:
        for b0 in bases:
            for b1 in bases:
                names.append(f"dinuc_{rname}_{b0}{b1}")
    names.extend([
        "CpG_OE_core", "CpG_OE_global", "GC_summit_minus_trough", "GC_shoulder_minus_trough",
        "log_distinct_TFs", "TF_diversity_ratio", "hotspot_35bp_density",
    ])
    pen = [0.15] * len(names)

    for ml in pwm_labels:
        for z in znames:
            names.append(f"{ml}_{z}")
            pen.append(0.32)
        names.extend([f"{ml}_weakLo", f"{ml}_maxE", f"{ml}_homotypic2", f"{ml}_tandemHeadTail"])
        pen.extend([0.28, 0.25, 0.35, 0.65])

    for a in range(N_SYN_PROX):
        for b in range(a, N_SYN_PROX):
            names.append(f"prox_{pwm_labels[a][:13]}_x_{pwm_labels[b][:13]}")
            pen.append(1.00)
    for a in range(N_SYN_DIST):
        for b in range(a, N_SYN_DIST):
            names.append(f"dist_{pwm_labels[a][:13]}_x_{pwm_labels[b][:13]}")
            pen.append(1.00)
    for trig in ["cos", "sin"]:
        for a in range(N_SYN_HEL):
            for b in range(a, N_SYN_HEL):
                names.append(f"hel10.5_{trig}_{pwm_labels[a][:12]}_x_{pwm_labels[b][:12]}")
                pen.append(1.40)
    names.extend(["hetero_prox_total", "helical_inphase_total"])
    pen.extend([0.25, 0.35])

    for x in nm5:
        names.append(f"bimod_{x}"); pen.append(1.00)
    for x in nm6:
        names.append(f"bimod_{x}"); pen.append(1.80)
    for i in top6z:
        names.append(f"summit6_{nm6[i]}"); pen.append(1.50)
    for i in top6z:
        names.append(f"trough6_{nm6[i]}"); pen.append(1.80)
    for i in top7:
        names.append(f"scr_{nm7[i]}"); pen.append(2.20)
    for i in top8:
        names.append(f"scr_{nm8[i]}"); pen.append(2.50)
    for i in topg:
        names.append(f"scr_{nmg[i]}"); pen.append(1.60)

    return {
        "lib": lib,
        "lut_L": lut_L, "lut_M": lut_M, "lut_R": lut_R,
        "motif_roles": motif_roles,
        "M": M,
        "m5": m5, "n5": len(nm5),
        "m6": m6, "n6": len(nm6),
        "sel6z": sel6z, "k6z": len(top6z),
        "sel7": sel7, "k7": len(top7),
        "sel8": sel8, "k8": len(top8),
        "selg": selg, "kg": len(topg),
        "names": names,
        "penalties": np.array(pen, dtype=np.float32),
        "D": len(names),
    }


def get_feature_names(state):
    return state["names"]


def get_feature_penalties(state):
    return state["penalties"]


def extract_batch(state, seq_u8, rc_u8, bit4, rc_bit4):
    N, L = seq_u8.shape
    D = state["D"]
    seq_c = np.ascontiguousarray(seq_u8, dtype=np.uint8)
    rc_c = np.ascontiguousarray(rc_u8, dtype=np.uint8)
    out = np.empty((N, D), dtype=np.float32)
    state["lib"].extract_v3(
        seq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int(N), ctypes.c_int(L),
        state["lut_L"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        state["lut_M"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        state["lut_R"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(state["M"]),
        ctypes.c_int(N_SYN_PROX), ctypes.c_int(N_SYN_DIST), ctypes.c_int(N_SYN_HEL),
        state["m5"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.c_int(state["n5"]),
        state["m6"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.c_int(state["n6"]),
        state["sel6z"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.c_int(state["k6z"]),
        state["sel7"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.c_int(state["k7"]),
        state["sel8"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.c_int(state["k8"]),
        state["selg"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.c_int(state["kg"]),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(D),
    )
    return out


def _extract_summary(state, seq_u8, rc_u8):
    N, L = seq_u8.shape
    seq_c = np.ascontiguousarray(seq_u8, dtype=np.uint8)
    rc_c = np.ascontiguousarray(rc_u8, dtype=np.uint8)
    out_z = np.empty((N, 42), dtype=np.float32)
    state["lib"].extract_summary_v3(
        seq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int(N), ctypes.c_int(L),
        state["lut_L"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        state["lut_M"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        state["lut_R"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        state["motif_roles"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int(N_SUMMARY_PWM),
        out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out_z.astype(np.float64)


def _build_stage2_design(s1_preds, Z, z_mu=None, z_sd=None):
    sd = s1_preds[:, 0].astype(np.float64)
    sh = s1_preds[:, 1].astype(np.float64)
    N = len(sd)

    if z_mu is None:
        z_mu = Z.mean(axis=0)
        z_sd = np.maximum(Z.std(axis=0), 1e-6)
    Zn = np.clip((Z - z_mu) / z_sd, -5.0, 5.0)

    cols = [np.ones(N), sd, sh, sd - sh, Zn]

    knots = np.linspace(-1.8, 3.8, 15)
    for k in knots:
        cols.append(np.maximum(0.0, sd - k)[:, None])
        cols.append(np.maximum(0.0, sh - k)[:, None])
        cols.append(np.maximum(0.0, k - sd)[:, None])
        cols.append(np.maximum(0.0, k - sh)[:, None])

    g_knots = [-0.6, 0.2, 1.0, 1.8, 2.6]
    for kd in g_knots:
        hd = np.maximum(0.0, sd - kd)
        nd = np.maximum(0.0, kd - sd)
        for kh in g_knots:
            hh = np.maximum(0.0, sh - kh)
            cols.append((hd * hh)[:, None])
        cols.append((hd * np.maximum(0.0, -sh))[:, None])
        cols.append((nd * np.maximum(0.0, sh - 0.5))[:, None])

    for k in [-0.4, 0.3, 1.0, 1.8, 2.6]:
        hd = np.maximum(0.0, sd - k)[:, None]
        hh = np.maximum(0.0, sh - k)[:, None]
        cols.append(hd * Zn)
        cols.append(hh * Zn)

    macro_idx = [24, 25, 26, 28, 30, 31, 32, 33, 34, 35, 36, 37, 39, 40]
    Zm = Zn[:, macro_idx]
    M_mac = Zm.shape[1]
    pair_cols = []
    for a in range(M_mac):
        for b in range(a, M_mac):
            pair_cols.append((Zm[:, a] * Zm[:, b])[:, None])
    cols.extend(pair_cols)

    Phi = np.hstack([c[:, None] if c.ndim == 1 else c for c in cols])
    return Phi, z_mu, z_sd


def fit_stage2(state, s1_oof, seq_u8, rc_u8, bit4, rc_bit4, y):
    Z = _extract_summary(state, seq_u8, rc_u8)
    Phi, z_mu, z_sd = _build_stage2_design(s1_oof, Z)
    Y = y.astype(np.float64)
    N, P = Phi.shape

    p_mu = Phi[:, 1:].mean(axis=0)
    p_sd = np.maximum(Phi[:, 1:].std(axis=0), 1e-6)
    Phin = Phi.copy()
    Phin[:, 1:] = (Phi[:, 1:] - p_mu) / p_sd

    cand_lams = [80.0, 300.0, 1200.0, 4500.0, 15000.0]
    split_bounds = [0, N // 3, (2 * N) // 3, N]
    G_all = Phin.T @ Phin
    H_all = Phin.T @ Y

    oof2 = {lam: np.zeros_like(Y) for lam in cand_lams}
    for s_idx in range(3):
        a, b = split_bounds[s_idx], split_bounds[s_idx + 1]
        Ph_v = Phin[a:b]
        G_tr = G_all - (Ph_v.T @ Ph_v)
        H_tr = H_all - (Ph_v.T @ Y[a:b])
        for lam in cand_lams:
            reg = np.eye(P) * lam
            reg[0, 0] = 0.0
            W_s = np.linalg.solve(G_tr + reg, H_tr)
            oof2[lam][a:b] = Ph_v @ W_s

    W_final = np.zeros((P, 2), dtype=np.float64)
    for c in range(2):
        best_l = cand_lams[0]
        best_mse = 1e30
        for lam in cand_lams:
            mse = float(np.mean((oof2[lam][:, c] - Y[:, c]) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_l = lam
        reg = np.eye(P) * best_l
        reg[0, 0] = 0.0
        W_c = np.linalg.solve(G_all + reg, H_all[:, c])
        W_final[:, c] = W_c

    return {"W2": W_final, "z_mu": z_mu, "z_sd": z_sd, "p_mu": p_mu, "p_sd": p_sd}


def predict_stage2(s2_state, state, s1_pred, seq_u8, rc_u8, bit4, rc_bit4):
    Z = _extract_summary(state, seq_u8, rc_u8)
    Phi, _, _ = _build_stage2_design(s1_pred, Z, s2_state["z_mu"], s2_state["z_sd"])
    Phi[:, 1:] = (Phi[:, 1:] - s2_state["p_mu"]) / s2_state["p_sd"]
    return (Phi @ s2_state["W2"]).astype(np.float32)
