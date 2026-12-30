"""
Baseline v0: Classical Position-Blind Canonical k-mer (k=1..5) + Known Drosophila Consensus Motif Counts.
Mirrors the 2014-era k-mer / motif-count linear baseline used in DeepSTARR (Nature Genetics 2022).
Zero neural nets, zero gradient descent. Exact reverse-complement symmetry: Phi(s) = count(s) + count(rc(s)).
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
#include <omp.h>

extern "C" void extract_v0(
    const uint8_t* seq, const uint8_t* rc, int N, int L,
    const int32_t* map1, const int32_t* map2, const int32_t* map3,
    const int32_t* map4, const int32_t* map5,
    int n1, int n2, int n3, int n4, int n5,
    float* out, int D
) {
    const int o1 = 0;
    const int o2 = o1 + n1;
    const int o3 = o2 + n2;
    const int o4 = o3 + n3;
    const int o5 = o4 + n4;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        float* row = out + (size_t)i * D;
        std::memset(row, 0, sizeof(float) * D);
        const float invL = 1.0f / (float)L;

        for (int strand = 0; strand < 2; ++strand) {
            const uint8_t* s = (strand == 0) ? (seq + (size_t)i * L) : (rc + (size_t)i * L);
            for (int p = 0; p < L; ++p) {
                uint8_t b0 = s[p];
                if (b0 > 3) continue;
                row[o1 + map1[b0]] += invL;
                if (p + 1 < L && s[p+1] <= 3) {
                    int c2 = (b0 << 2) | s[p+1];
                    row[o2 + map2[c2]] += invL;
                    if (p + 2 < L && s[p+2] <= 3) {
                        int c3 = (c2 << 2) | s[p+2];
                        row[o3 + map3[c3]] += invL;
                        if (p + 3 < L && s[p+3] <= 3) {
                            int c4 = (c3 << 2) | s[p+3];
                            row[o4 + map4[c4]] += invL;
                            if (p + 4 < L && s[p+4] <= 3) {
                                int c5 = (c4 << 2) | s[p+4];
                                row[o5 + map5[c5]] += invL;
                            }
                        }
                    }
                }
            }
        }
    }
}
"""

RIDGE_LAMBDAS = [100.0, 500.0, 2000.0, 10000.0, 40000.0, 150000.0]


def _rc_code(code, k):
    rc = 0
    for _ in range(k):
        b = code & 3
        rc = (rc << 2) | (3 - b)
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
            names.append(f"kmer{k}_{s1}" if s1 == s2 else f"kmer{k}_{min(s1,s2)}/{max(s1,s2)}")
        mapping[c] = canon_to_idx[canon]
    return mapping, names


def init_state():
    so_path = os.path.join(CACHE_DIR, "libv0.so")
    cpp_path = os.path.join(CACHE_DIR, "v0.cpp")
    if not os.path.exists(so_path):
        with open(cpp_path, "w") as f:
            f.write(CPP_SRC)
        subprocess.check_call(["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_path, "-o", so_path])
    lib = ctypes.CDLL(so_path)

    maps = []
    all_names = []
    for k in range(1, 6):
        m, nm = _build_canonical_map(k)
        maps.append(m)
        all_names.extend(nm)

    return {
        "lib": lib,
        "maps": maps,
        "names": all_names,
        "D": len(all_names),
    }


def get_feature_names(state):
    return state["names"]


def extract_batch(state, seq_u8, rc_u8, bit4, rc_bit4):
    N, L = seq_u8.shape
    D = state["D"]
    seq_c = np.ascontiguousarray(seq_u8, dtype=np.uint8)
    rc_c = np.ascontiguousarray(rc_u8, dtype=np.uint8)
    out = np.empty((N, D), dtype=np.float32)
    m1, m2, m3, m4, m5 = state["maps"]
    state["lib"].extract_v0(
        seq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int(N),
        ctypes.c_int(L),
        m1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        m2.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        m3.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        m4.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        m5.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int(len(set(m1))),
        ctypes.c_int(len(set(m2))),
        ctypes.c_int(len(set(m3))),
        ctypes.c_int(len(set(m4))),
        ctypes.c_int(len(set(m5))),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(D),
    )
    return out
