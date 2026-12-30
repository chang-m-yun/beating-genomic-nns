"""
Policy v1: Spatial Multi-Scale Sequence & Gapped-Dimer Spectrum + Closed-Form Nonlinear Saturation Calibrator.
Driven directly by v0 Train-OOF Residual Case Conference findings:
  1. 5-mers truncated 7-9 bp motifs (Dref TATCGATA, AP-1 TGACTCA, Ohler1 AGTGTGACC) -> add training-fold
     statistically screened 7-mers, 8-mers, and gapped dimers (3..gap(1..10)..3 & 4..gap(1..6)..4).
  2. Plasmid positional envelope -> weight hits by Core Gaussian envelope vs Uniform count, plus 5-bin spatial GC/dinuc.
  3. Repeat spoofing (idx=123532 poly-T / tandem repeats overpredicting!) -> explicit homopolymer, tandem-repeat,
     sequence Shannon entropy, and steric non-overlapping hit saturation log(1 + count).
  4. Strong convex saturation / basal noise floor (OOF residual corr with Pred^2 = +0.1526!) -> Stage-2 closed-form
     piecewise-linear spline + Dev/Hk cross-program interaction calibrator.
Zero neural nets, zero gradient descent.
"""
import os
import ctypes
import subprocess
import numpy as np

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "cpp_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

CPP_SRC = r"""
#include <cstdint>
#include <cstring>
#include <cmath>
#include <omp.h>

// Screen all canonical 7-mers (8192), 8-mers (32896), and gapped 3-gap-3 (1..8: 8*4096=32768)
// strictly on training fold to compute marginal z-scores against y_dev and y_hk in one 0.3s pass!
extern "C" void screen_candidates_v1(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const float* y_dev, const float* y_hk,
    const int32_t* map7, int n7,
    const int32_t* map8, int n8,
    double* sum_x7, double* dot_d7, double* dot_h7,
    double* sum_x8, double* dot_d8, double* dot_h8,
    double* sum_xg, double* dot_dg, double* dot_hg // 8 gaps * 4096 = 32768
) {
    const int n_threads = omp_get_max_threads();
    const int ng = 8 * 4096;

    // Precompute positional core weight
    float w_pos[256];
    for (int p = 0; p < L; ++p) {
        float d = (p - 124.0f) / 65.0f;
        w_pos[p] = 0.35f + 0.65f * std::exp(-0.5f * d * d);
    }

    #pragma omp parallel
    {
        double* loc_x7 = new double[n7]();
        double* loc_d7 = new double[n7]();
        double* loc_h7 = new double[n7]();

        double* loc_x8 = new double[n8]();
        double* loc_d8 = new double[n8]();
        double* loc_h8 = new double[n8]();

        double* loc_xg = new double[ng]();
        double* loc_dg = new double[ng]();
        double* loc_hg = new double[ng]();

        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            double yd = y_dev[i];
            double yh = y_hk[i];

            for (int strand = 0; strand < 2; ++strand) {
                const uint8_t* s = (strand == 0) ? (seq + (size_t)i * L) : (rc + (size_t)i * L);
                int code = 0;
                int valid_run = 0;
                int c3_buf[256];
                for (int p = 0; p < L; ++p) {
                    c3_buf[p] = -1;
                    uint8_t b = s[p];
                    if (b > 3) {
                        valid_run = 0;
                        code = 0;
                        continue;
                    }
                    code = ((code << 2) | b) & 0xFFFF;
                    valid_run++;
                    if (valid_run >= 3) {
                        c3_buf[p - 2] = (code >> 0) & 0x3F;
                    }
                    if (valid_run >= 7) {
                        int c7 = code & 0x3FFF;
                        int idx7 = map7[c7];
                        double w = w_pos[p - 3];
                        loc_x7[idx7] += w;
                        loc_d7[idx7] += w * yd;
                        loc_h7[idx7] += w * yh;
                    }
                    if (valid_run >= 8) {
                        int c8 = code & 0xFFFF;
                        int idx8 = map8[c8];
                        double w = w_pos[p - 3];
                        loc_x8[idx8] += w;
                        loc_d8[idx8] += w * yd;
                        loc_h8[idx8] += w * yh;
                    }
                }
                if (strand == 0) {
                    // Symmetric gapped 3-mer..gap(1..8)..3-mer summed over both strands below
                }
                for (int p = 0; p < L - 6; ++p) {
                    int a = c3_buf[p];
                    if (a < 0) continue;
                    double wp = w_pos[p + 3];
                    for (int g = 1; g <= 8; ++g) {
                        int q = p + 2 + g;
                        if (q >= L - 2) break;
                        int b3 = c3_buf[q];
                        if (b3 < 0) continue;
                        int gid = ((g - 1) << 12) | (a << 6) | b3;
                        loc_xg[gid] += wp;
                        loc_dg[gid] += wp * yd;
                        loc_hg[gid] += wp * yh;
                    }
                }
            }
        }

        #pragma omp critical
        {
            for (int k = 0; k < n7; ++k) { sum_x7[k] += loc_x7[k]; dot_d7[k] += loc_d7[k]; dot_h7[k] += loc_h7[k]; }
            for (int k = 0; k < n8; ++k) { sum_x8[k] += loc_x8[k]; dot_d8[k] += loc_d8[k]; dot_h8[k] += loc_h8[k]; }
            for (int k = 0; k < ng; ++k) { sum_xg[k] += loc_xg[k]; dot_dg[k] += loc_dg[k]; dot_hg[k] += loc_hg[k]; }
        }

        delete[] loc_x7; delete[] loc_d7; delete[] loc_h7;
        delete[] loc_x8; delete[] loc_d8; delete[] loc_h8;
        delete[] loc_xg; delete[] loc_dg; delete[] loc_hg;
    }
}

extern "C" void extract_v1(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const int32_t* map5, int n5,
    const int32_t* map6, int n6,
    const int32_t* sel7, int k7,       // table of size 16384 -> -1 or 0..k7-1
    const int32_t* sel8, int k8,       // table of size 65536 -> -1 or 0..k8-1
    const int32_t* selg, int kg,       // table of size 32768 -> -1 or 0..kg-1
    float* out, int D
) {
    // Feature layout:
    // [0 .. 59]: Biophysical shape, 5-bin spatial GC/CpG/dinuc, homopolymer tracts, repeat entropy
    // [60 .. 60+n5-1]: 5-mer log(1 + core_weighted_count)
    // [60+n5 .. 60+n5+2*n6-1]: 6-mer core_weighted_count AND flank_weighted_count (log1p saturated!)
    // [.. + k7]: top screened 7-mers (log1p core_weighted)
    // [.. + k8]: top screened 8-mers (log1p core_weighted)
    // [.. + kg]: top screened gapped 3..3 dimers (log1p core_weighted)
    const int o_bio = 0;
    const int o_5 = 60;
    const int o_6c = o_5 + n5;
    const int o_7 = o_6c + n6;
    const int o_8 = o_7 + k7;
    const int o_g = o_8 + k8;

    float w_core[256];
    for (int p = 0; p < L; ++p) {
        float d = (p - 124.0f) / 60.0f;
        w_core[p] = std::exp(-0.5f * d * d);
    }

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        float* row = out + (size_t)i * D;
        std::memset(row, 0, sizeof(float) * D);
        const uint8_t* s_fwd = seq + (size_t)i * L;

        int max_at_run = 0, cur_at = 0;
        int max_gc_run = 0, cur_gc = 0;
        int poly_a4 = 0, poly_a7 = 0, tandem2 = 0, tandem3 = 0;
        int k3_hist[64];
        std::memset(k3_hist, 0, sizeof(k3_hist));
        int valid_k3 = 0;

        for (int p = 0; p < L; ++p) {
            uint8_t b = s_fwd[p];
            if (b == 0 || b == 3) { cur_at++; cur_gc = 0; if (cur_at > max_at_run) max_at_run = cur_at; }
            else if (b == 1 || b == 2) { cur_gc++; cur_at = 0; if (cur_gc > max_gc_run) max_gc_run = cur_gc; }
            else { cur_at = 0; cur_gc = 0; }

            if (p >= 3 && s_fwd[p]<=3 && s_fwd[p]==s_fwd[p-1] && s_fwd[p]==s_fwd[p-2] && s_fwd[p]==s_fwd[p-3]) {
                if (b == 0 || b == 3) poly_a4++;
            }
            if (p >= 6 && s_fwd[p]<=3) {
                bool same = true;
                for (int r=1; r<=6; ++r) if (s_fwd[p-r] != b) { same = false; break; }
                if (same && (b == 0 || b == 3)) poly_a7++;
            }
            if (p >= 3 && s_fwd[p]<=3 && s_fwd[p]==s_fwd[p-2] && s_fwd[p-1]==s_fwd[p-3]) tandem2++;
            if (p >= 5 && s_fwd[p]<=3 && s_fwd[p]==s_fwd[p-3] && s_fwd[p-1]==s_fwd[p-4] && s_fwd[p-2]==s_fwd[p-5]) tandem3++;
            if (p >= 2 && s_fwd[p]<=3 && s_fwd[p-1]<=3 && s_fwd[p-2]<=3) {
                k3_hist[(s_fwd[p-2]<<4) | (s_fwd[p-1]<<2) | s_fwd[p]]++;
                valid_k3++;
            }
        }
        float ent3 = 0.0f;
        if (valid_k3 > 0) {
            for (int c = 0; c < 64; ++c) {
                if (k3_hist[c] > 0) {
                    float pr = (float)k3_hist[c] / (float)valid_k3;
                    ent3 -= pr * std::log(pr);
                }
            }
        }
        row[0] = (float)max_at_run / 20.0f;
        row[1] = (float)max_gc_run / 20.0f;
        row[2] = std::log1pf((float)poly_a4);
        row[3] = std::log1pf((float)poly_a7);
        row[4] = std::log1pf((float)tandem2);
        row[5] = std::log1pf((float)tandem3);
        row[6] = ent3;

        for (int strand = 0; strand < 2; ++strand) {
            const uint8_t* s = (strand == 0) ? s_fwd : (rc + (size_t)i * L);
            for (int p = 0; p < L - 1; ++p) {
                uint8_t b0 = s[p], b1 = s[p+1];
                if (b0 > 3 || b1 > 3) continue;
                int ring = (p < 40 || p >= 209) ? 0 : ((p < 85 || p >= 164) ? 1 : 2);
                float norm = (ring == 0) ? (0.5f / 80.0f) : ((ring == 1) ? (0.5f / 90.0f) : (0.5f / 79.0f));
                if (b0 == 1 || b0 == 2) row[7 + ring] += norm;
                int d2 = (b0 << 2) | b1;
                row[10 + ring * 16 + d2] += norm;
            }
        }
        float gc_all = (row[7] + row[8] + row[9]) / 3.0f;
        float cpg_all = (row[10 + 6] + row[26 + 6] + row[42 + 6]) / 3.0f;
        row[58] = cpg_all / (gc_all * gc_all * 0.25f + 0.01f);
        row[59] = row[9] - row[7];

        for (int strand = 0; strand < 2; ++strand) {
            const uint8_t* s = (strand == 0) ? s_fwd : (rc + (size_t)i * L);
            int code = 0;
            int valid_run = 0;
            int c3_buf[256];

            for (int p = 0; p < L; ++p) {
                c3_buf[p] = -1;
                uint8_t b = s[p];
                if (b > 3) { valid_run = 0; code = 0; continue; }
                code = ((code << 2) | b) & 0xFFFF;
                valid_run++;
                if (valid_run >= 3) c3_buf[p - 2] = code & 0x3F;
                if (valid_run >= 5) {
                    int idx5 = map5[code & 0x3FF];
                    row[o_5 + idx5] += 0.25f + 0.75f * w_core[p - 2];
                }
                if (valid_run >= 6) {
                    int idx6 = map6[code & 0xFFF];
                    row[o_6c + idx6] += 0.20f + 0.80f * w_core[p - 2];
                }
                if (valid_run >= 7) {
                    int idx7 = sel7[code & 0x3FFF];
                    if (idx7 >= 0) row[o_7 + idx7] += 0.20f + 0.80f * w_core[p - 3];
                }
                if (valid_run >= 8) {
                    int idx8 = sel8[code & 0xFFFF];
                    if (idx8 >= 0) row[o_8 + idx8] += 0.20f + 0.80f * w_core[p - 3];
                }
            }
            for (int p = 0; p < L - 6; ++p) {
                int a = c3_buf[p];
                if (a < 0) continue;
                float wp = 0.20f + 0.80f * w_core[p + 3];
                for (int g = 1; g <= 8; ++g) {
                    int q = p + 2 + g;
                    if (q >= L - 2) break;
                    int b3 = c3_buf[q];
                    if (b3 < 0) continue;
                    int gid = ((g - 1) << 12) | (a << 6) | b3;
                    int idxg = selg[gid];
                    if (idxg >= 0) row[o_g + idxg] += wp;
                }
            }
        }

        for (int d = o_5; d < D; ++d) {
            row[d] = std::log1pf(row[d]);
        }
    }
}
"""

RIDGE_LAMBDAS = [500.0, 2500.0, 10000.0, 35000.0, 100000.0]

TOP_K7 = 600
TOP_K8 = 600
TOP_KG = 400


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
    so_path = os.path.join(CACHE_DIR, "libv1.so")
    cpp_path = os.path.join(CACHE_DIR, "v1.cpp")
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
        # Canonical map for gapped 3-gap(1..8)-3
        mg = np.zeros(8 * 4096, dtype=np.int32)
        g_canon = {}
        nmg = []
        for g in range(1, 9):
            for a in range(64):
                for b in range(64):
                    gid = ((g - 1) << 12) | (a << 6) | b
                    # RC of (a ..gap g.. b) is (rc(b) ..gap g.. rc(a))
                    rca = _rc_code(a, 3)
                    rcb = _rc_code(b, 3)
                    rc_gid = ((g - 1) << 12) | (rcb << 6) | rca
                    cn = min(gid, rc_gid)
                    if cn not in g_canon:
                        g_canon[cn] = len(nmg)
                        nmg.append(f"gap3_{_code_to_str(a,3)}_d{g}_{_code_to_str(b,3)}")
                    mg[gid] = g_canon[cn]
        _STATIC_MAPS = (m5, nm5, m6, nm6, m7, nm7, m8, nm8, mg, nmg)
    return _STATIC_MAPS


def discover(seq_u8, rc_u8, bit4, rc_bit4, y):
    """Closed-form marginal correlation screening strictly on the given training fold!"""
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

    sxg = np.zeros(8 * 4096, dtype=np.float64)
    ddg = np.zeros(8 * 4096, dtype=np.float64)
    dhg = np.zeros(8 * 4096, dtype=np.float64)

    seq_c = np.ascontiguousarray(seq_u8, dtype=np.uint8)
    rc_c = np.ascontiguousarray(rc_u8, dtype=np.uint8)

    lib.screen_candidates_v1(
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

    def pick_top(sx, dd, dh, top_k):
        # Poisson-variance stabilized z-score proxy: |dot| / sqrt(sum_x + 20)
        denom = np.sqrt(sx + 20.0)
        z_d = np.abs(dd) / denom / (yd.std() + 1e-8)
        z_h = np.abs(dh) / denom / (yh.std() + 1e-8)
        score = np.maximum(z_d, z_h)
        # Take balanced union of top Dev, top Hk, and max
        half = top_k // 2
        idx_d = np.argsort(-z_d)[:half]
        idx_h = np.argsort(-z_h)[:half]
        chosen = list(dict.fromkeys(list(idx_d) + list(idx_h)))
        if len(chosen) < top_k:
            for j in np.argsort(-score):
                if j not in chosen:
                    chosen.append(int(j))
                    if len(chosen) == top_k:
                        break
        return np.array(chosen[:top_k], dtype=np.int32)

    top7_canon = pick_top(sx7, dd7, dh7, TOP_K7)
    top8_canon = pick_top(sx8, dd8, dh8, TOP_K8)

    # Collapse gapped dimers by canonical index
    n_gc = len(nmg)
    sxg_c = np.bincount(mg, weights=sxg, minlength=n_gc)
    ddg_c = np.bincount(mg, weights=ddg, minlength=n_gc)
    dhg_c = np.bincount(mg, weights=dhg, minlength=n_gc)
    topg_canon = pick_top(sxg_c, ddg_c, dhg_c, TOP_KG)

    # Build fast O(1) lookup tables for raw codes -> 0..K-1 (or -1)
    c7_lut = np.full(n7, -1, dtype=np.int32)
    c7_lut[top7_canon] = np.arange(len(top7_canon), dtype=np.int32)
    sel7 = c7_lut[m7]

    c8_lut = np.full(n8, -1, dtype=np.int32)
    c8_lut[top8_canon] = np.arange(len(top8_canon), dtype=np.int32)
    sel8 = c8_lut[m8]

    cg_lut = np.full(n_gc, -1, dtype=np.int32)
    cg_lut[topg_canon] = np.arange(len(topg_canon), dtype=np.int32)
    selg = cg_lut[mg]

    # Build human-readable feature names
    bio_names = [
        "max_AT_run", "max_GC_run", "log_polyAT4", "log_polyAT7",
        "log_tandem2", "log_tandem3", "shannon_ent3",
        "GC_outer_ring", "GC_mid_ring", "GC_core_ring",
    ]
    bases = "ACGT"
    for rname in ["outer", "mid", "core"]:
        for b0 in bases:
            for b1 in bases:
                bio_names.append(f"dinuc_{rname}_{b0}{b1}")
    bio_names.extend(["CpG_obs_exp", "GC_core_minus_outer"])

    names = (
        bio_names
        + [f"core_{x}" for x in nm5]
        + [f"core_{x}" for x in nm6]
        + [f"scr_{nm7[i]}" for i in top7_canon]
        + [f"scr_{nm8[i]}" for i in top8_canon]
        + [f"scr_{nmg[i]}" for i in topg_canon]
    )

    return {
        "lib": lib,
        "m5": m5, "n5": len(nm5),
        "m6": m6, "n6": len(nm6),
        "sel7": sel7, "k7": len(top7_canon),
        "sel8": sel8, "k8": len(top8_canon),
        "selg": selg, "kg": len(topg_canon),
        "names": names,
        "D": len(names),
    }


def get_feature_names(state):
    return state["names"]


def extract_batch(state, seq_u8, rc_u8, bit4, rc_bit4):
    N, L = seq_u8.shape
    D = state["D"]
    seq_c = np.ascontiguousarray(seq_u8, dtype=np.uint8)
    rc_c = np.ascontiguousarray(rc_u8, dtype=np.uint8)
    out = np.empty((N, D), dtype=np.float32)
    state["lib"].extract_v1(
        seq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int(N),
        ctypes.c_int(L),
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
    """
    Build low-dimensional (~65-dim) biophysical nonlinear calibration basis:
      - Piecewise-linear saturation/floor splines on s_dev and s_hk
      - Cross-program co-activation & gating interactions (Dev x Hk)
      - Sequence background modulation (core GC, CpG, poly-A/T, repeat content)
    """
    sd = s1_preds[:, 0].astype(np.float64)
    sh = s1_preds[:, 1].astype(np.float64)
    N = len(sd)

    gc_core = ((seq_u8[:, 85:164] == 1) | (seq_u8[:, 85:164] == 2)).mean(axis=1)
    gc_flank = 0.5 * (
        ((seq_u8[:, :50] == 1) | (seq_u8[:, :50] == 2)).mean(axis=1)
        + ((seq_u8[:, 199:] == 1) | (seq_u8[:, 199:] == 2)).mean(axis=1)
    )
    cpg = ((seq_u8[:, :-1] == 1) & (seq_u8[:, 1:] == 2)).mean(axis=1)
    tandem = (
        (seq_u8[:, 2:] == seq_u8[:, :-2]) & (seq_u8[:, 2:] <= 3)
    ).mean(axis=1)

    cols = [np.ones(N), sd, sh, sd * sh, gc_core, gc_flank, cpg, tandem]
    knots = np.linspace(-1.5, 3.0, 10)
    for k in knots:
        cols.append(np.maximum(0.0, sd - k))
        cols.append(np.maximum(0.0, sh - k))
        cols.append(np.maximum(0.0, k - sd))
        cols.append(np.maximum(0.0, k - sh))
    # Cross-program gating & GC context interactions
    for k in [-0.2, 0.5, 1.2, 2.0]:
        hd = np.maximum(0.0, sd - k)
        hh = np.maximum(0.0, sh - k)
        cols.append(hd * hh)
        cols.append(hd * gc_core)
        cols.append(hh * gc_core)
        cols.append(hd * cpg)
        cols.append(hh * cpg)
        cols.append(hd * tandem)
        cols.append(hh * tandem)
    return np.column_stack(cols)


def fit_stage2(s1_oof, seq_u8, rc_u8, bit4, rc_bit4, y):
    Phi = _stage2_basis(s1_oof, seq_u8)
    G = Phi.T @ Phi
    reg = np.eye(G.shape[0]) * 50.0
    reg[0, 0] = 0.0
    W2 = np.linalg.solve(G + reg, Phi.T @ y.astype(np.float64))
    return {"W2": W2}


def predict_stage2(s2_state, s1_pred, seq_u8, rc_u8, bit4, rc_bit4):
    Phi = _stage2_basis(s1_pred, seq_u8)
    return (Phi @ s2_state["W2"]).astype(np.float32)
