"""
Policy v2: De Novo Continuous Free-Energy PWMs + Shea-Ackers Thermodynamics + Pairwise Syntax & Helical Phasing.
Driven by v1 Train-OOF Residual Case Conference (Val jumped 0.519 -> 0.6555; target DeepSTARR CNN = 0.7049):
  1. Degenerate & low-affinity TF sites missed by exact k-mers -> Closed-form de novo discovery of 96 non-redundant
     11-bp continuous log-odds free-energy PWMs (allowing 1-mismatch neighborhood contrast on training fold).
  2. Shea-Ackers statistical mechanics -> High-affinity core occupancy, weak/sub-optimal affinity occupancy,
     flank occupancy, global max-anchor energy, homotypic multiplicity bonus, and 40-bp enhanceosome hotspot density.
  3. Cis-regulatory syntax -> Explicit non-overlapping (d >= 7 bp) pairwise proximal co-binding/short-range quenching
     (7..28 bp), distal billboard co-recruitment (29..160 bp), and 10.5-bp DNA double-helix phase cos(2*pi*d/10.5).
  4. Steric 5-bp refractory filtering on k-mers/gapped templates -> prevents microsatellite repeats (AAAAAA, ATATAT)
     from masquerading as multi-TF clusters.
  5. Block-adaptive diagonal Ridge penalty D + Stage-2 closed-form Enhanceosome Diversity / Silencer Veto calibrator.
Zero neural nets, zero gradient descent.
"""
import os
import ctypes
import subprocess
import numpy as np

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "cpp_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

N_PWM = 96
N_SYN_PROX = 32   # 32*33/2 = 528 proximal pairs (7..28 bp)
N_SYN_DIST = 24   # 24*25/2 = 300 distal pairs (29..160 bp)
N_SYN_HEL  = 18   # 18*19/2 = 171 helical phase cos(2*pi*d/10.5) pairs (7..42 bp)

TOP_K7 = 500
TOP_K8 = 500
TOP_GKM = 600     # Screened gapped 6-in-8 templates (mismatch-tolerant primal gkm features!)

CPP_SRC = r"""
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <omp.h>

// 1. Screen 7-mers, 8-mers, and 6 gapped 6-in-8 masks strictly on training fold
// Mask patterns (8-bp window, 6 active bases = 12 bits = 4096 codes per mask -> 6 * 4096 = 24576):
//   M0: XXX.XXX  (7bp, gap1 at pos3)
//   M1: XXX..XXX (8bp, gap2 at pos3,4)
//   M2: XX.XX.XX (8bp, gaps at 2,5)
//   M3: X.XXXX.X (8bp, gaps at 1,6)
//   M4: XX.XXX.X (8bp, gaps at 2,6)
//   M5: X.XXX.XX (8bp, gaps at 1,5)
static inline int extract_gkm6(const uint8_t* s, int p, int L, int mask_id) {
    switch (mask_id) {
        case 0: // p+0,1,2, 4,5,6 (len 7)
            if (p + 6 >= L) return -1;
            if ((s[p]|s[p+1]|s[p+2]|s[p+4]|s[p+5]|s[p+6]) > 3) return -1;
            return (s[p]<<10)|(s[p+1]<<8)|(s[p+2]<<6)|(s[p+4]<<4)|(s[p+5]<<2)|s[p+6];
        case 1: // p+0,1,2, 5,6,7 (len 8)
            if (p + 7 >= L) return -1;
            if ((s[p]|s[p+1]|s[p+2]|s[p+5]|s[p+6]|s[p+7]) > 3) return -1;
            return (s[p]<<10)|(s[p+1]<<8)|(s[p+2]<<6)|(s[p+5]<<4)|(s[p+6]<<2)|s[p+7];
        case 2: // p+0,1, 3,4, 6,7 (len 8)
            if (p + 7 >= L) return -1;
            if ((s[p]|s[p+1]|s[p+3]|s[p+4]|s[p+6]|s[p+7]) > 3) return -1;
            return (s[p]<<10)|(s[p+1]<<8)|(s[p+3]<<6)|(s[p+4]<<4)|(s[p+6]<<2)|s[p+7];
        case 3: // p+0, 2,3,4,5, 7 (len 8)
            if (p + 7 >= L) return -1;
            if ((s[p]|s[p+2]|s[p+3]|s[p+4]|s[p+5]|s[p+7]) > 3) return -1;
            return (s[p]<<10)|(s[p+2]<<8)|(s[p+3]<<6)|(s[p+4]<<4)|(s[p+5]<<2)|s[p+7];
        case 4: // p+0,1, 3,4,5, 7 (len 8)
            if (p + 7 >= L) return -1;
            if ((s[p]|s[p+1]|s[p+3]|s[p+4]|s[p+5]|s[p+7]) > 3) return -1;
            return (s[p]<<10)|(s[p+1]<<8)|(s[p+3]<<6)|(s[p+4]<<4)|(s[p+5]<<2)|s[p+7];
        default: // p+0, 2,3,4, 6,7 (len 8)
            if (p + 7 >= L) return -1;
            if ((s[p]|s[p+2]|s[p+3]|s[p+4]|s[p+6]|s[p+7]) > 3) return -1;
            return (s[p]<<10)|(s[p+2]<<8)|(s[p+3]<<6)|(s[p+4]<<4)|(s[p+6]<<2)|s[p+7];
    }
}

extern "C" void screen_v2(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* y_dev, const float* y_hk,
    const int32_t* map7, int n7,
    const int32_t* map8, int n8,
    double* sum_x7, double* dot_d7, double* dot_h7,
    double* sum_x8, double* dot_d8, double* dot_h8,
    double* sum_xg, double* dot_dg, double* dot_hg // 6 * 4096 = 24576
) {
    const int ng = 6 * 4096;
    float w_pos[256];
    for (int p = 0; p < L; ++p) {
        float d = (p - 124.0f) / 62.0f;
        w_pos[p] = 0.30f + 0.70f * std::exp(-0.5f * d * d);
    }

    #pragma omp parallel
    {
        double* lx7 = new double[n7](); double* ld7 = new double[n7](); double* lh7 = new double[n7]();
        double* lx8 = new double[n8](); double* ld8 = new double[n8](); double* lh8 = new double[n8]();
        double* lxg = new double[ng](); double* ldg = new double[ng](); double* lhg = new double[ng]();

        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            double yd = y_dev[i], yh = y_hk[i];
            for (int strand = 0; strand < 2; ++strand) {
                const uint8_t* s = (strand == 0) ? (seq + (size_t)i * L) : (rc + (size_t)i * L);
                int code = 0, vrun = 0;
                for (int p = 0; p < L; ++p) {
                    uint8_t b = s[p];
                    if (b > 3) { vrun = 0; code = 0; }
                    else {
                        code = ((code << 2) | b) & 0xFFFF;
                        vrun++;
                        if (vrun >= 7) {
                            int id7 = map7[code & 0x3FFF];
                            double w = w_pos[p - 3];
                            lx7[id7] += w; ld7[id7] += w * yd; lh7[id7] += w * yh;
                        }
                        if (vrun >= 8) {
                            int id8 = map8[code & 0xFFFF];
                            double w = w_pos[p - 3];
                            lx8[id8] += w; ld8[id8] += w * yd; lh8[id8] += w * yh;
                        }
                    }
                    double wg = w_pos[std::min(p + 3, L - 1)];
                    for (int m = 0; m < 6; ++m) {
                        int cg = extract_gkm6(s, p, L, m);
                        if (cg >= 0) {
                            int gid = (m << 12) | cg;
                            lxg[gid] += wg; ldg[gid] += wg * yd; lhg[gid] += wg * yh;
                        }
                    }
                }
            }
        }
        #pragma omp critical
        {
            for (int k = 0; k < n7; ++k) { sum_x7[k] += lx7[k]; dot_d7[k] += ld7[k]; dot_h7[k] += lh7[k]; }
            for (int k = 0; k < n8; ++k) { sum_x8[k] += lx8[k]; dot_d8[k] += ld8[k]; dot_h8[k] += lh8[k]; }
            for (int k = 0; k < ng; ++k) { sum_xg[k] += lxg[k]; dot_dg[k] += ldg[k]; dot_hg[k] += lhg[k]; }
        }
        delete[] lx7; delete[] ld7; delete[] lh7;
        delete[] lx8; delete[] ld8; delete[] lh8;
        delete[] lxg; delete[] ldg; delete[] lhg;
    }
}

// 2. Build 11-bp Continuous Log-Odds Energy PWMs around M=96 seed 7-mers (using <=1 mismatch alignment!)
extern "C" void build_pwms_v2(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* target_w,      // (N, M) positive weight for active/target class of motif m
    const int32_t* seeds7,      // (M,) 7-mer integer code (14 bits)
    int M,
    double* pos_counts,         // (M, 11, 4) weighted foreground nucleotide counts
    double* bg_counts           // (M, 11, 4) unweighted background neighborhood counts
) {
    // Unpack seed bases for fast <=1 mismatch check
    uint8_t sb[128][7];
    for (int m = 0; m < M; ++m) {
        int c = seeds7[m];
        for (int j = 0; j < 7; ++j) sb[m][j] = (c >> (2 * (6 - j))) & 3;
    }

    #pragma omp parallel
    {
        double* l_pos = new double[M * 44]();
        double* l_bg  = new double[M * 44]();

        // Subsample stride 2 over N for ultra-fast (<0.25s) exact statistics (~200k*2 strands = 400k seqs!)
        #pragma omp for schedule(static)
        for (int i = 0; i < N; i += 2) {
            const float* tw = target_w + (size_t)i * M;
            for (int strand = 0; strand < 2; ++strand) {
                const uint8_t* s = (strand == 0) ? (seq + (size_t)i * L) : (rc + (size_t)i * L);
                for (int p = 2; p <= L - 9; ++p) {
                    // Check 11-bp window validity [p-2 .. p+8]
                    bool ok = true;
                    for (int j = -2; j < 9; ++j) if (s[p + j] > 3) { ok = false; break; }
                    if (!ok) continue;

                    uint8_t s0=s[p], s1=s[p+1], s2=s[p+2], s3=s[p+3], s4=s[p+4], s5=s[p+5], s6=s[p+6];
                    for (int m = 0; m < M; ++m) {
                        int mm = (s0 != sb[m][0]) + (s1 != sb[m][1]) + (s2 != sb[m][2]) +
                                 (s3 != sb[m][3]) + (s4 != sb[m][4]) + (s5 != sb[m][5]) + (s6 != sb[m][6]);
                        if (mm <= 1) {
                            double wf = (double)tw[m];
                            double* pm = l_pos + m * 44;
                            double* bm = l_bg  + m * 44;
                            for (int j = 0; j < 11; ++j) {
                                uint8_t b = s[p - 2 + j];
                                bm[j * 4 + b] += 1.0;
                                if (wf > 0.0) pm[j * 4 + b] += wf;
                            }
                        }
                    }
                }
            }
        }
        #pragma omp critical
        {
            for (int idx = 0; idx < M * 44; ++idx) {
                pos_counts[idx] += l_pos[idx];
                bg_counts[idx]  += l_bg[idx];
            }
        }
        delete[] l_pos;
        delete[] l_bg;
    }
}

static inline float fast_sigmoid(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

// 3. Full Biophysical Feature Extractor v2
extern "C" void extract_v2(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* pwms, int M,          // (M, 11, 4) normalized free-energy matrices
    int n_prox, int n_dist, int n_hel, // 32, 24, 18
    const int32_t* map5, int n5,
    const int32_t* map6, int n6,
    const int32_t* sel7, int k7,
    const int32_t* sel8, int k8,
    const int32_t* selg, int kg,       // size 24576 -> -1 or 0..kg-1
    float* out, int D
) {
    const int n_pairs_prox = (n_prox * (n_prox + 1)) / 2;
    const int n_pairs_dist = (n_dist * (n_dist + 1)) / 2;
    const int n_pairs_hel  = (n_hel  * (n_hel  + 1)) / 2;

    const int o_bio  = 0;                           // 68 global shape/rings/hotspot/diversity features
    const int o_pwm  = o_bio + 68;                  // M * 5 = 480 features
    const int o_prox = o_pwm + M * 5;               // 528 features
    const int o_dist = o_prox + n_pairs_prox;       // 300 features
    const int o_hel  = o_dist + n_pairs_dist;       // 171 features
    const int o_5    = o_hel + n_pairs_hel;         // 512 features
    const int o_6    = o_5 + n5;                    // 2080 features
    const int o_7    = o_6 + n6;                    // k7 features
    const int o_8    = o_7 + k7;                    // k8 features
    const int o_g    = o_8 + k8;                    // kg features

    const int W = L - 11 + 1; // 239 positions for 11-bp PWMs

    float w_core[256];
    for (int p = 0; p < L; ++p) {
        float d = (p - 124.0f) / 58.0f;
        w_core[p] = std::exp(-0.5f * d * d);
    }

    float hel_cos[64];
    for (int d = 0; d < 64; ++d) {
        hel_cos[d] = std::exp(-(float)d / 25.0f) * std::cos(6.2831853f * (float)d / 10.5f);
    }

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        float* row = out + (size_t)i * D;
        std::memset(row, 0, sizeof(float) * D);
        const uint8_t* s_fwd = seq + (size_t)i * L;
        const uint8_t* s_rc  = rc  + (size_t)i * L;

        // --- A. DNA Shape, Spatial Rings & Repeat Biophysics [0..59] ---
        int max_at = 0, cat = 0, max_gc = 0, cgc = 0;
        int pa4 = 0, pa7 = 0, td2 = 0, td3 = 0;
        int k3h[64]; std::memset(k3h, 0, sizeof(k3h)); int vk3 = 0;

        for (int p = 0; p < L; ++p) {
            uint8_t b = s_fwd[p];
            if (b == 0 || b == 3) { cat++; cgc = 0; if (cat > max_at) max_at = cat; }
            else if (b == 1 || b == 2) { cgc++; cat = 0; if (cgc > max_gc) max_gc = cgc; }
            else { cat = 0; cgc = 0; }
            if (p >= 3 && b <= 3 && b==s_fwd[p-1] && b==s_fwd[p-2] && b==s_fwd[p-3] && (b==0||b==3)) pa4++;
            if (p >= 6 && b <= 3) {
                bool sm = true;
                for (int r=1; r<=6; ++r) if (s_fwd[p-r]!=b) { sm=false; break; }
                if (sm && (b==0||b==3)) pa7++;
            }
            if (p >= 3 && b <= 3 && b==s_fwd[p-2] && s_fwd[p-1]==s_fwd[p-3]) td2++;
            if (p >= 5 && b <= 3 && b==s_fwd[p-3] && s_fwd[p-1]==s_fwd[p-4] && s_fwd[p-2]==s_fwd[p-5]) td3++;
            if (p >= 2 && b <= 3 && s_fwd[p-1]<=3 && s_fwd[p-2]<=3) {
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
            for (int p = 0; p < L - 1; ++p) {
                uint8_t b0 = s[p], b1 = s[p+1];
                if (b0 > 3 || b1 > 3) continue;
                int ring = (p < 40 || p >= 209) ? 0 : ((p < 85 || p >= 164) ? 1 : 2);
                float norm = (ring == 0) ? (0.5f / 80.0f) : ((ring == 1) ? (0.5f / 90.0f) : (0.5f / 79.0f));
                if (b0 == 1 || b0 == 2) row[7 + ring] += norm;
                row[10 + ring * 16 + ((b0 << 2) | b1)] += norm;
            }
        }
        float gc_all = (row[7] + row[8] + row[9]) / 3.0f;
        float cpg_all = (row[16] + row[32] + row[48]) / 3.0f;
        row[58] = cpg_all / (gc_all * gc_all * 0.25f + 0.01f);
        row[59] = row[9] - row[7];

        // --- B. De Novo 11-bp Continuous Energy PWM Scanning & Shea-Ackers Occupancy ---
        // Store sparse active peaks (p, occ) for top n_prox=32 syntax motifs to make pairwise syntax O(peaks^2) ultra-fast!
        int n_peaks[32];
        int peak_pos[32][32];
        float peak_val[32][32];
        for (int m = 0; m < n_prox; ++m) n_peaks[m] = 0;

        float pos_total_occ[240];
        std::memset(pos_total_occ, 0, sizeof(pos_total_occ));

        float distinct_tf_sum = 0.0f;
        float total_tf_occ = 0.0f;
        float max_single_tf_occ = 0.0f;
        float dev_act_occ = 0.0f, dev_rep_occ = 0.0f, hk_act_occ = 0.0f, hk_rep_occ = 0.0f;

        for (int m = 0; m < M; ++m) {
            const float* pm = pwms + m * 44;
            float occ_hi = 0.0f, occ_lo = 0.0f, occ_flk = 0.0f;
            float max_e = -10.0f;
            float raw_hi_sum = 0.0f;
            int last_strong_p = -10;

            for (int p = 0; p < W; ++p) {
                // Forward energy at p, RC energy at (W - 1 - p) which corresponds to exact same genomic 11-bp window!
                float ef = 0.0f, er = 0.0f;
                bool ok = true;
                int prc = W - 1 - p;
                for (int j = 0; j < 11; ++j) {
                    uint8_t bf = s_fwd[p + j];
                    if (bf > 3) { ok = false; break; }
                    ef += pm[j * 4 + bf];
                    er += pm[j * 4 + s_rc[prc + j]];
                }
                if (!ok) continue;
                float e = (ef >= er) ? ef : er;
                float wc = w_core[p + 5];
                if (e + 0.8f * wc > max_e) max_e = e + 0.8f * wc;

                // Sub-optimal low-affinity Boltzmann occupancy (mu = 4.6)
                if (e > 2.2f) {
                    float o_lo = fast_sigmoid(0.95f * (e - 4.6f));
                    occ_lo += (0.25f + 0.75f * wc) * o_lo;
                }
                // High-affinity Boltzmann occupancy (mu = 6.3) with 5-bp steric exclusion!
                if (e > 3.8f) {
                    float o_hi = fast_sigmoid(1.25f * (e - 6.3f));
                    float steric = (p - last_strong_p < 5) ? 0.25f : 1.0f;
                    if (o_hi > 0.35f && (p - last_strong_p >= 5)) last_strong_p = p;

                    occ_hi  += steric * wc * o_hi;
                    occ_flk += steric * (1.0f - wc) * o_hi;
                    raw_hi_sum += steric * o_hi;
                    pos_total_occ[p] += steric * o_hi;

                    if (m < n_prox && o_hi > 0.18f && steric > 0.5f && n_peaks[m] < 32) {
                        int k = n_peaks[m]++;
                        peak_pos[m][k] = p;
                        peak_val[m][k] = o_hi;
                    }
                }
            }

            int base_idx = o_pwm + m * 5;
            row[base_idx + 0] = std::log1pf(occ_hi);
            row[base_idx + 1] = std::log1pf(occ_lo);
            row[base_idx + 2] = std::log1pf(occ_flk);
            row[base_idx + 3] = (max_e < -5.0f) ? -5.0f : max_e * 0.2f;
            row[base_idx + 4] = std::log1pf(std::max(0.0f, raw_hi_sum - 0.85f)); // Homotypic >=2 site cooperativity!

            distinct_tf_sum += std::tanh(raw_hi_sum);
            total_tf_occ += raw_hi_sum;
            if (raw_hi_sum > max_single_tf_occ) max_single_tf_occ = raw_hi_sum;

            // Motif roles by construction order: [0..31] core syntax (Dev_act, Hk_act, Dev_rep, Hk_rep)
            if (m < 8 || (m >= 32 && m < 56)) dev_act_occ += occ_hi;
            else if (m >= 8 && m < 16 || (m >= 56 && m < 80)) hk_act_occ += occ_hi;
            else if ((m >= 16 && m < 24) || (m >= 80 && m < 88)) dev_rep_occ += occ_hi;
            else hk_rep_occ += occ_hi;
        }

        // Enhanceosome 40-bp sliding hotspot density & TF diversity [60..67]
        float cur_win = 0.0f, max_win40 = 0.0f;
        for (int p = 0; p < W; ++p) {
            cur_win += pos_total_occ[p];
            if (p >= 40) cur_win -= pos_total_occ[p - 40];
            if (cur_win > max_win40) max_win40 = cur_win;
        }
        row[60] = std::log1pf(distinct_tf_sum);
        row[61] = std::log1pf(total_tf_occ);
        row[62] = distinct_tf_sum / (total_tf_occ + 0.5f); // High = diverse enhanceosome, Low = single repeat!
        row[63] = std::log1pf(max_win40);                  // 40-bp local Enhanceosome Hotspot!
        row[64] = std::log1pf(dev_act_occ);
        row[65] = std::log1pf(hk_act_occ);
        row[66] = std::log1pf(dev_rep_occ);
        row[67] = std::log1pf(hk_rep_occ);

        // --- C. Explicit Pairwise Cis-Regulatory Syntax (Proximal, Distal, 10.5bp Helical Phase) ---
        int pair_p = 0, pair_d = 0, pair_h = 0;
        for (int a = 0; a < n_prox; ++a) {
            for (int b = a; b < n_prox; ++b) {
                float s_prox = 0.0f, s_dist = 0.0f, s_hel = 0.0f;
                int na = n_peaks[a], nb = n_peaks[b];
                if (na > 0 && nb > 0) {
                    for (int ia = 0; ia < na; ++ia) {
                        int pa = peak_pos[a][ia];
                        float va = peak_val[a][ia];
                        int ib_start = (a == b) ? (ia + 1) : 0;
                        for (int ib = ib_start; ib < nb; ++ib) {
                            int d = std::abs(pa - peak_pos[b][ib]);
                            if (d < 7) continue; // Strict steric non-overlap!
                            float prod = va * peak_val[b][ib];
                            if (d <= 28) s_prox += prod;
                            else if (d <= 160) s_dist += prod;
                            if (a < n_hel && b < n_hel && d <= 45) {
                                s_hel += prod * hel_cos[d];
                            }
                        }
                    }
                }
                row[o_prox + pair_p++] = std::log1pf(s_prox);
                if (a < n_dist && b < n_dist) {
                    row[o_dist + pair_d++] = std::log1pf(s_dist);
                }
                if (a < n_hel && b < n_hel) {
                    row[o_hel + pair_h++] = s_hel;
                }
            }
        }

        // --- D. Steric-Filtered Spatial k-mers & Gapped 6-in-8 Mismatch Templates ---
        // Last-position small hash table (256 slots) dampens immediate <5bp microsatellite self-repeats!
        int16_t last_seen[256];
        for (int strand = 0; strand < 2; ++strand) {
            std::fill(last_seen, last_seen + 256, (int16_t)-10);
            const uint8_t* s = (strand == 0) ? s_fwd : s_rc;
            int code = 0, vrun = 0;
            for (int p = 0; p < L; ++p) {
                uint8_t b = s[p];
                if (b > 3) { vrun = 0; code = 0; }
                else {
                    code = ((code << 2) | b) & 0xFFFF;
                    vrun++;
                    if (vrun >= 5) {
                        int c5 = code & 0x3FF;
                        int hslot = c5 & 255;
                        float damp = (p - last_seen[hslot] < 4) ? 0.20f : 1.0f;
                        last_seen[hslot] = (int16_t)p;
                        float w5 = damp * (0.25f + 0.75f * w_core[p - 2]);
                        row[o_5 + map5[c5]] += w5;

                        if (vrun >= 6) {
                            row[o_6 + map6[code & 0xFFF]] += damp * (0.20f + 0.80f * w_core[p - 2]);
                        }
                        if (vrun >= 7) {
                            int id7 = sel7[code & 0x3FFF];
                            if (id7 >= 0) row[o_7 + id7] += damp * (0.20f + 0.80f * w_core[p - 3]);
                        }
                        if (vrun >= 8) {
                            int id8 = sel8[code & 0xFFFF];
                            if (id8 >= 0) row[o_8 + id8] += damp * (0.20f + 0.80f * w_core[p - 3]);
                        }
                    }
                }
                float wg = 0.20f + 0.80f * w_core[std::min(p + 3, L - 1)];
                for (int m = 0; m < 6; ++m) {
                    int cg = extract_gkm6(s, p, L, m);
                    if (cg >= 0) {
                        int idg = selg[(m << 12) | cg];
                        if (idg >= 0) row[o_g + idg] += wg;
                    }
                }
            }
        }
        for (int d = o_5; d < D; ++d) {
            row[d] = std::log1pf(row[d]);
        }
    }
}
"""

RIDGE_LAMBDAS = [800.0, 2500.0, 7500.0, 22000.0, 60000.0]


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
    so_path = os.path.join(CACHE_DIR, "libv2.so")
    cpp_path = os.path.join(CACHE_DIR, "v2.cpp")
    need_build = not os.path.exists(so_path)
    if not need_build and os.path.exists(cpp_path):
        with open(cpp_path) as f:
            if f.read() != CPP_SRC:
                need_build = True
    if need_build:
        with open(cpp_path, "w") as f:
            f.write(CPP_SRC)
        subprocess.check_call(["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_path, "-o", so_path])
    return ctypes.CDLL(so_path)


_STATIC_MAPS = None


def _get_static_maps():
    global _STATIC_MAPS
    if _STATIC_MAPS is None:
        m5, nm5 = _build_canonical_map(5)
        m6, nm6 = _build_canonical_map(6)
        m7, nm7 = _build_canonical_map(7)
        m8, nm8 = _build_canonical_map(8)

        # Canonical map for 6 gapped 6-in-8 masks
        # Note: M0 (XXX.XXX), M1 (XXX..XXX), M2 (XX.XX.XX), M3 (X.XXXX.X) are self-symmetric masks!
        # M4 (XX.XXX.X) and M5 (X.XXX.XX) are reverse-complement mirror masks of each other!
        rc_mask = {0: 0, 1: 1, 2: 2, 3: 3, 4: 5, 5: 4}
        mask_lbl = ["XXX.XXX", "XXX..XXX", "XX.XX.XX", "X.XXXX.X", "XX.XXX.X", "X.XXX.XX"]
        mg = np.zeros(6 * 4096, dtype=np.int32)
        g_canon = {}
        nmg = []
        for m in range(6):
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
    if len(set(s)) <= 2:
        # Filter pure homopolymers and simple 2-base dinucleotide repeats (AAAAAAA, ATATATA, CTCTCTC)
        if len(set(s)) == 1:
            return True
        if all(s[i] == s[i - 2] for i in range(2, len(s))):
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


def discover(seq_u8, rc_u8, bit4, rc_bit4, y):
    """
    Zero-gradient closed-form discovery strictly on the training fold:
      1. Screen 7-mers, 8-mers, and gapped 6-in-8 templates.
      2. Select 96 diverse non-overlapping 7-mer seeds across Dev_act, Hk_act, Dev_rep, Hk_rep.
      3. Extract 96 continuous 11-bp log-odds free-energy PWMs from 1-mismatch neighborhood contrast.
    """
    lib = _get_lib()
    m5, nm5, m6, nm6, m7, nm7, m8, nm8, mg, nmg = _get_static_maps()
    N, L = seq_u8.shape
    n7, n8 = len(nm7), len(nm8)

    yd = (y[:, 0] - y[:, 0].mean()).astype(np.float32)
    yh = (y[:, 1] - y[:, 1].mean()).astype(np.float32)

    sx7 = np.zeros(n7, dtype=np.float64)
    dd7 = np.zeros(n7, dtype=np.float64)
    dh7 = np.zeros(n7, dtype=np.float64)

    sx8 = np.zeros(n8, dtype=np.float64)
    dd8 = np.zeros(n8, dtype=np.float64)
    dh8 = np.zeros(n8, dtype=np.float64)

    sxg = np.zeros(6 * 4096, dtype=np.float64)
    ddg = np.zeros(6 * 4096, dtype=np.float64)
    dhg = np.zeros(6 * 4096, dtype=np.float64)

    seq_c = np.ascontiguousarray(seq_u8, dtype=np.uint8)
    rc_c = np.ascontiguousarray(rc_u8, dtype=np.uint8)

    lib.screen_v2(
        seq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int(N),
        ctypes.c_int(L),
        yd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        yh.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        m7.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int(n7),
        m8.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int(n8),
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

    # Signed z-scores for 7-mers to separate Activators (z > 0) and Repressors (z < 0)!
    denom7 = np.sqrt(sx7 + 25.0)
    zd7 = dd7 / denom7 / (yd.std() + 1e-8)
    zh7 = dh7 / denom7 / (yh.std() + 1e-8)

    # Representative 14-bit raw code for each canonical 7-mer
    canon7_rep_code = np.zeros(n7, dtype=np.int32)
    canon7_rep_str = [""] * n7
    seen_c7 = np.zeros(n7, dtype=bool)
    for c in range(4 ** 7):
        cid = m7[c]
        if not seen_c7[cid]:
            seen_c7[cid] = True
            canon7_rep_code[cid] = c
            canon7_rep_str[cid] = _code_to_str(c, 7)

    # Select 96 diverse non-overlapping 7-mer seeds in structured biophysical order:
    # First 32 are Core Syntax Motifs: 8 Dev_act, 8 Hk_act, 8 Dev_rep, 8 Hk_rep!
    # Next 64: 24 Dev_act, 24 Hk_act, 8 Dev_rep, 8 Hk_rep!
    chosen_cids = []
    chosen_strs = []
    chosen_roles = []  # 0:Dev_act, 1:Hk_act, 2:Dev_rep, 3:Hk_rep

    buckets = [
        (0, np.argsort(-zd7), 8),
        (1, np.argsort(-zh7), 8),
        (2, np.argsort(zd7),  8),
        (3, np.argsort(zh7),  8),
        (0, np.argsort(-zd7), 24),
        (1, np.argsort(-zh7), 24),
        (2, np.argsort(zd7),  8),
        (3, np.argsort(zh7),  8),
    ]
    for role, order, quota in buckets:
        added = 0
        for cid in order:
            if sx7[cid] < 80:
                continue
            s = canon7_rep_str[cid]
            if _is_low_complexity(s):
                continue
            if any(_shares_5mer(s, prev_s) for prev_s in chosen_strs):
                continue
            chosen_cids.append(int(cid))
            chosen_strs.append(s)
            chosen_roles.append(role)
            added += 1
            if added == quota:
                break

    # Fallback fill if strict 5-mer diversity stopped slightly shy of 96
    if len(chosen_cids) < N_PWM:
        for cid in np.argsort(-np.maximum(np.abs(zd7), np.abs(zh7))):
            if int(cid) not in chosen_cids and sx7[cid] >= 50:
                role = 0 if abs(zd7[cid]) >= abs(zh7[cid]) and zd7[cid] >= 0 else (
                    2 if abs(zd7[cid]) >= abs(zh7[cid]) else (1 if zh7[cid] >= 0 else 3)
                )
                chosen_cids.append(int(cid))
                chosen_strs.append(canon7_rep_str[cid])
                chosen_roles.append(role)
                if len(chosen_cids) == N_PWM:
                    break

    seeds7 = np.array([canon7_rep_code[cid] for cid in chosen_cids], dtype=np.int32)
    M = len(seeds7)

    # Build target activity weights (N, M) for closed-form 11-bp log-odds PWM estimation!
    yd_std = yd / (yd.std() + 1e-8)
    yh_std = yh / (yh.std() + 1e-8)
    w_da = np.maximum(0.0, yd_std - 0.7).astype(np.float32)
    w_ha = np.maximum(0.0, yh_std - 0.7).astype(np.float32)
    w_dr = np.maximum(0.0, -yd_std - 0.7).astype(np.float32)
    w_hr = np.maximum(0.0, -yh_std - 0.7).astype(np.float32)
    role_cols = [w_da, w_ha, w_dr, w_hr]
    target_w = np.ascontiguousarray(np.column_stack([role_cols[r] for r in chosen_roles]), dtype=np.float32)

    pos_counts = np.zeros((M, 11, 4), dtype=np.float64)
    bg_counts = np.zeros((M, 11, 4), dtype=np.float64)

    lib.build_pwms_v2(
        seq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int(N),
        ctypes.c_int(L),
        target_w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        seeds7.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int(M),
        pos_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bg_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )

    # Global base frequencies for smooth prior
    base_freq = np.array([(seq_u8 == b).mean() for b in range(4)], dtype=np.float64)
    base_freq /= base_freq.sum()

    # Convert foreground vs background/prior nucleotide frequencies into calibrated 11-bp energy PWMs!
    pwms = np.zeros((M, 11, 4), dtype=np.float32)
    pwm_labels = []
    role_names = ["DevAct", "HkAct", "DevRep", "HkRep"]
    bases = "ACGT"

    for m in range(M):
        p_mat = pos_counts[m] + 15.0 * base_freq[None, :]
        p_mat /= p_mat.sum(axis=1, keepdims=True)
        # Blend local 1-mismatch neighborhood background with genomic background so core & flanks are both sharp!
        b_loc = bg_counts[m] + 20.0 * base_freq[None, :]
        b_loc /= b_loc.sum(axis=1, keepdims=True)
        b_mix = 0.25 * b_loc + 0.75 * base_freq[None, :]

        lod = np.log(p_mat / b_mix)
        # Standardize random-sequence expectation to 0 and max possible energy to 9.5
        exp_mean = (lod * base_freq[None, :]).sum(axis=1, keepdims=True)
        lod -= exp_mean
        max_possible = lod.max(axis=1).sum()
        scale = 9.5 / max(max_possible, 1.0)
        pwms[m] = (lod * scale).astype(np.float32)

        cons = "".join(bases[int(np.argmax(pwms[m, j]))] for j in range(11))
        pwm_labels.append(f"PWM{m:02d}_{role_names[chosen_roles[m]]}_{cons}")

    # Screen top 7-mers, 8-mers, and gapped 6-in-8 templates
    def pick_top(sx, dd, dh, top_k):
        denom = np.sqrt(sx + 20.0)
        zd = np.abs(dd) / denom / (yd.std() + 1e-8)
        zh = np.abs(dh) / denom / (yh.std() + 1e-8)
        sc = np.maximum(zd, zh)
        half = top_k // 2
        chosen = list(dict.fromkeys(list(np.argsort(-zd)[:half]) + list(np.argsort(-zh)[:half])))
        if len(chosen) < top_k:
            for j in np.argsort(-sc):
                if int(j) not in chosen:
                    chosen.append(int(j))
                    if len(chosen) == top_k:
                        break
        return np.array(chosen[:top_k], dtype=np.int32)

    top7 = pick_top(sx7, dd7, dh7, TOP_K7)
    top8 = pick_top(sx8, dd8, dh8, TOP_K8)

    n_gc = len(nmg)
    sxg_c = np.bincount(mg, weights=sxg, minlength=n_gc)
    ddg_c = np.bincount(mg, weights=ddg, minlength=n_gc)
    dhg_c = np.bincount(mg, weights=dhg, minlength=n_gc)
    topg = pick_top(sxg_c, ddg_c, dhg_c, TOP_GKM)

    c7_lut = np.full(n7, -1, dtype=np.int32)
    c7_lut[top7] = np.arange(len(top7), dtype=np.int32)
    sel7 = c7_lut[m7]

    c8_lut = np.full(n8, -1, dtype=np.int32)
    c8_lut[top8] = np.arange(len(top8), dtype=np.int32)
    sel8 = c8_lut[m8]

    cg_lut = np.full(n_gc, -1, dtype=np.int32)
    cg_lut[topg] = np.arange(len(topg), dtype=np.int32)
    selg = cg_lut[mg]

    # Assemble human-readable biophysical names & block-wise Ridge penalty multipliers
    names = [
        "max_AT_run", "max_GC_run", "log_polyAT4", "log_polyAT7",
        "log_tandem2", "log_tandem3", "shannon_ent3",
        "GC_outer_ring", "GC_mid_ring", "GC_core_ring",
    ]
    for rname in ["outer", "mid", "core"]:
        for b0 in bases:
            for b1 in bases:
                names.append(f"dinuc_{rname}_{b0}{b1}")
    names.extend([
        "CpG_obs_exp", "GC_core_minus_outer",
        "log_distinct_TFs", "log_total_TF_occ", "TF_diversity_ratio", "hotspot_40bp_density",
        "sum_DevAct_occ", "sum_HkAct_occ", "sum_DevRep_occ", "sum_HkRep_occ",
    ])
    pen = [0.15] * len(names)  # Global biophysics: very high SNR

    for ml in pwm_labels:
        names.extend([f"{ml}_coreHi", f"{ml}_coreLo", f"{ml}_flank", f"{ml}_maxE", f"{ml}_homotypic2"])
        pen.extend([0.25] * 5)  # 96 Shea-Ackers PWMs: high SNR

    for a in range(N_SYN_PROX):
        for b in range(a, N_SYN_PROX):
            names.append(f"prox_{pwm_labels[a][:12]}_x_{pwm_labels[b][:12]}")
            pen.append(0.85)
    for a in range(N_SYN_DIST):
        for b in range(a, N_SYN_DIST):
            names.append(f"dist_{pwm_labels[a][:12]}_x_{pwm_labels[b][:12]}")
            pen.append(0.85)
    for a in range(N_SYN_HEL):
        for b in range(a, N_SYN_HEL):
            names.append(f"hel10.5_{pwm_labels[a][:12]}_x_{pwm_labels[b][:12]}")
            pen.append(1.20)

    for x in nm5:
        names.append(f"steric_{x}"); pen.append(1.00)
    for x in nm6:
        names.append(f"steric_{x}"); pen.append(1.80)
    for i in top7:
        names.append(f"scr_{nm7[i]}"); pen.append(2.20)
    for i in top8:
        names.append(f"scr_{nm8[i]}"); pen.append(2.50)
    for i in topg:
        names.append(f"scr_{nmg[i]}"); pen.append(1.60)

    return {
        "lib": lib,
        "pwms": np.ascontiguousarray(pwms, dtype=np.float32),
        "M": M,
        "m5": m5, "n5": len(nm5),
        "m6": m6, "n6": len(nm6),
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
    state["lib"].extract_v2(
        seq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int(N),
        ctypes.c_int(L),
        state["pwms"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(state["M"]),
        ctypes.c_int(N_SYN_PROX),
        ctypes.c_int(N_SYN_DIST),
        ctypes.c_int(N_SYN_HEL),
        state["m5"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int(state["n5"]),
        state["m6"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int(state["n6"]),
        state["sel7"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int(state["k7"]),
        state["sel8"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int(state["k8"]),
        state["selg"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int(state["kg"]),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(D),
    )
    return out


def _stage2_basis(s1_preds, seq_u8):
    sd = s1_preds[:, 0].astype(np.float64)
    sh = s1_preds[:, 1].astype(np.float64)
    N = len(sd)

    gc_core = ((seq_u8[:, 85:164] == 1) | (seq_u8[:, 85:164] == 2)).mean(axis=1)
    gc_flank = 0.5 * (
        ((seq_u8[:, :50] == 1) | (seq_u8[:, :50] == 2)).mean(axis=1)
        + ((seq_u8[:, 199:] == 1) | (seq_u8[:, 199:] == 2)).mean(axis=1)
    )
    cpg = ((seq_u8[:, :-1] == 1) & (seq_u8[:, 1:] == 2)).mean(axis=1)
    tandem = ((seq_u8[:, 2:] == seq_u8[:, :-2]) & (seq_u8[:, 2:] <= 3)).mean(axis=1)
    homopoly = (
        (seq_u8[:, 3:] == seq_u8[:, 2:-1])
        & (seq_u8[:, 2:-1] == seq_u8[:, 1:-2])
        & (seq_u8[:, 1:-2] == seq_u8[:, :-3])
        & (seq_u8[:, 3:] <= 3)
    ).mean(axis=1)

    cols = [np.ones(N), sd, sh, sd * sh, sd - sh, gc_core, gc_flank, cpg, tandem, homopoly]
    knots = np.linspace(-1.8, 3.6, 13)
    for k in knots:
        cols.append(np.maximum(0.0, sd - k))
        cols.append(np.maximum(0.0, sh - k))
        cols.append(np.maximum(0.0, k - sd))
        cols.append(np.maximum(0.0, k - sh))
    for k in [-0.4, 0.3, 1.0, 1.8, 2.6]:
        hd = np.maximum(0.0, sd - k)
        hh = np.maximum(0.0, sh - k)
        cols.append(hd * hh)
        cols.append(hd * np.maximum(0.0, -sh))
        cols.append(hh * np.maximum(0.0, -sd))
        cols.append(hd * gc_core)
        cols.append(hh * gc_core)
        cols.append(hd * cpg)
        cols.append(hh * cpg)
        cols.append(hd * homopoly)
        cols.append(hh * homopoly)
        cols.append(hd * tandem)
        cols.append(hh * tandem)
    return np.column_stack(cols)


def fit_stage2(s1_oof, seq_u8, rc_u8, bit4, rc_bit4, y):
    Phi = _stage2_basis(s1_oof, seq_u8)
    G = Phi.T @ Phi
    reg = np.eye(G.shape[0]) * 80.0
    reg[0, 0] = 0.0
    W2 = np.linalg.solve(G + reg, Phi.T @ y.astype(np.float64))
    return {"W2": W2}


def predict_stage2(s2_state, s1_pred, seq_u8, rc_u8, bit4, rc_bit4):
    Phi = _stage2_basis(s1_pred, seq_u8)
    return (Phi @ s2_state["W2"]).astype(np.float32)
