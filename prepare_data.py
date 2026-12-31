import os
import json
import time
import urllib.request
import h5py
import numpy as np
from scipy.stats import pearsonr, spearmanr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ZENODO_BASE = "https://zenodo.org/records/5502060/files"
ZENODO_FILES = [
    "Sequences_Train.fa",
    "Sequences_Val.fa",
    "Sequences_Test.fa",
    "Sequences_activity_Train.txt",
    "Sequences_activity_Val.txt",
    "Sequences_activity_Test.txt",
    "DeepSTARR.model.json",
    "DeepSTARR.model.h5",
]


def ensure_zenodo_files():
    os.makedirs(DATA_DIR, exist_ok=True)
    for fname in ZENODO_FILES:
        dst = os.path.join(DATA_DIR, fname)
        if not os.path.exists(dst):
            url = f"{ZENODO_BASE}/{fname}?download=1"
            print(f"[Download] Fetching {fname} from Zenodo 5502060...")
            urllib.request.urlretrieve(url, dst)

def parse_fasta_and_pack(fa_path):
    headers = []
    chrs = []
    strands = []
    seqs = []
    with open(fa_path, "r") as f:
        hdr = None
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                hdr = line[1:]
            else:
                headers.append(hdr)
                parts = hdr.split("_")
                chrs.append(parts[0])
                strands.append(parts[3] if len(parts) > 3 else "?")
                seqs.append(line.upper())
    N = len(seqs)
    L = len(seqs[0])
    assert all(len(s) == L for s in seqs), "Non-uniform sequence lengths!"

    # Map A=0, C=1, G=2, T=3, other(N)=4
    lut = np.full(256, 4, dtype=np.uint8)
    lut[ord('A')] = 0
    lut[ord('C')] = 1
    lut[ord('G')] = 2
    lut[ord('T')] = 3

    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(N, L)
    seq_u8 = lut[raw]
    n_ambig = int((seq_u8 > 3).sum())
    print(f"[{os.path.basename(fa_path)}] N={N}, L={L}, ambiguous_bases={n_ambig}")

    # Reverse complement: 0<->3, 1<->2, 4->4
    rc_map = np.array([3, 2, 1, 0, 4], dtype=np.uint8)
    rc_u8 = rc_map[seq_u8[:, ::-1]]

    # Pack 4 bitplanes x 4 uint64 words (256 bits >= 249 bp)
    # bit p (0..248) lives in word (p >> 6), bit offset (p & 63)
    bit4 = np.zeros((N, 4, 4), dtype=np.uint64)
    rc_bit4 = np.zeros((N, 4, 4), dtype=np.uint64)
    for p in range(L):
        w = p >> 6
        b = np.uint64(1) << np.uint64(p & 63)
        for base in range(4):
            bit4[seq_u8[:, p] == base, base, w] |= b
            rc_bit4[rc_u8[:, p] == base, base, w] |= b

    return (
        np.array(headers),
        np.array(chrs),
        np.array(strands),
        seq_u8,
        rc_u8,
        bit4,
        rc_bit4,
    )

def make_train_folds(chrs):
    # 4 balanced, chromosome-disjoint folds (~100k each)
    folds = np.full(len(chrs), 3, dtype=np.int32)
    for i, c in enumerate(chrs):
        if c in ("chr3R", "chr3RHet"):
            folds[i] = 0
        elif c in ("chrX", "chrXHet", "chrYHet"):
            folds[i] = 1
        elif c in ("chr3L", "chr3LHet"):
            folds[i] = 2
        else:
            # chr2L, chr2LHet, chr4, chr2RHet
            folds[i] = 3
    for f in range(4):
        print(f"  Train Fold {f}: count={(folds == f).sum()}")
    return folds

def eval_official_cnn(seq_u8, y, base_order=(0, 1, 2, 3)):
    # base_order maps channel 0..3 to base code in seq_u8 (0=A,1=C,2=G,3=T)
    with open(os.path.join(DATA_DIR, "DeepSTARR.model.json")) as f:
        mj = json.load(f)
    eps_map = {
        l["config"]["name"]: l["config"].get("epsilon", 1e-3)
        for l in mj["config"]["layers"]
        if l["class_name"] == "BatchNormalization"
    }

    def conv1d_same(x, k, b):
        B, L, Cin = x.shape
        Kw, _, Cout = k.shape
        pad_l = (Kw - 1) // 2
        pad_r = Kw - 1 - pad_l
        xp = np.pad(x, ((0, 0), (pad_l, pad_r), (0, 0)))
        s0, s1, s2 = xp.strides
        win = np.lib.stride_tricks.as_strided(
            xp, shape=(B, L, Kw, Cin), strides=(s0, s1, s1, s2)
        )
        return np.tensordot(win, k, axes=([2, 3], [0, 1])) + b

    def bn(x, g, beta, mean, var, eps):
        return g * (x - mean) / np.sqrt(var + eps) + beta

    def maxpool2(x):
        B, L, C = x.shape
        L2 = L // 2
        return x[:, : L2 * 2, :].reshape(B, L2, 2, C).max(axis=2)

    t0 = time.time()
    preds_dev, preds_hk = [], []
    with h5py.File(os.path.join(DATA_DIR, "DeepSTARR.model.h5"), "r") as hf:
        for start in range(0, len(seq_u8), 2048):
            sb = seq_u8[start : start + 2048]
            h = np.zeros((len(sb), sb.shape[1], 4), dtype=np.float32)
            for ch_idx, b_code in enumerate(base_order):
                h[:, :, ch_idx] = (sb == b_code).astype(np.float32)
            for cname, csub, bname in [
                ("Conv1D_1st", "Conv1D_1st_11", "batch_normalization_60"),
                ("Conv1D_2", "Conv1D_2_11", "batch_normalization_61"),
                ("Conv1D_3", "Conv1D_3_11", "batch_normalization_62"),
                ("Conv1D_4", "Conv1D_4_10", "batch_normalization_63"),
            ]:
                h = conv1d_same(
                    h,
                    hf[f"{cname}/{csub}/kernel:0"][:],
                    hf[f"{cname}/{csub}/bias:0"][:],
                )
                h = bn(
                    h,
                    hf[f"{bname}/{bname}/gamma:0"][:],
                    hf[f"{bname}/{bname}/beta:0"][:],
                    hf[f"{bname}/{bname}/moving_mean:0"][:],
                    hf[f"{bname}/{bname}/moving_variance:0"][:],
                    eps_map[bname],
                )
                h = np.maximum(h, 0.0)
                h = maxpool2(h)
            h = h.reshape(h.shape[0], -1)
            for dname, dsub, bname in [
                ("Dense_1", "Dense_1_8", "batch_normalization_64"),
                ("Dense_2", "Dense_2_8", "batch_normalization_65"),
            ]:
                h = h @ hf[f"{dname}/{dsub}/kernel:0"][:] + hf[f"{dname}/{dsub}/bias:0"][:]
                h = bn(
                    h,
                    hf[f"{bname}/{bname}/gamma:0"][:],
                    hf[f"{bname}/{bname}/beta:0"][:],
                    hf[f"{bname}/{bname}/moving_mean:0"][:],
                    hf[f"{bname}/{bname}/moving_variance:0"][:],
                    eps_map[bname],
                )
                h = np.maximum(h, 0.0)
            d_out = (
                h @ hf["Dense_Dev/Dense_Dev_8/kernel:0"][:]
                + hf["Dense_Dev/Dense_Dev_8/bias:0"][:]
            ).squeeze(-1)
            hk_out = (
                h @ hf["Dense_Hk/Dense_Hk_8/kernel:0"][:]
                + hf["Dense_Hk/Dense_Hk_8/bias:0"][:]
            ).squeeze(-1)
            preds_dev.append(d_out)
            preds_hk.append(hk_out)

    p_dev = np.concatenate(preds_dev)
    p_hk = np.concatenate(preds_hk)
    res = {
        "Dev_PCC": float(pearsonr(p_dev, y[:, 0])[0]),
        "Hk_PCC": float(pearsonr(p_hk, y[:, 1])[0]),
        "Dev_SCC": float(spearmanr(p_dev, y[:, 0]).statistic),
        "Hk_SCC": float(spearmanr(p_hk, y[:, 1]).statistic),
        "Dev_MSE": float(np.mean((p_dev - y[:, 0]) ** 2)),
        "Hk_MSE": float(np.mean((p_hk - y[:, 1]) ** 2)),
    }
    res["Mean_PCC"] = 0.5 * (res["Dev_PCC"] + res["Hk_PCC"])

    # DeepSTARRVal/Test store N//2 forward strands followed by N//2 exact reverse-complement strands
    half = len(seq_u8) // 2
    if len(seq_u8) == 2 * half and np.allclose(y[:half], y[half:]):
        p_dev_2s = 0.5 * (p_dev[:half] + p_dev[half:])
        p_hk_2s = 0.5 * (p_hk[:half] + p_hk[half:])
        p_dev_2s_full = np.concatenate([p_dev_2s, p_dev_2s])
        p_hk_2s_full = np.concatenate([p_hk_2s, p_hk_2s])
        both = {
            "Dev_PCC": float(pearsonr(p_dev_2s_full, y[:, 0])[0]),
            "Hk_PCC": float(pearsonr(p_hk_2s_full, y[:, 1])[0]),
            "Dev_SCC": float(spearmanr(p_dev_2s_full, y[:, 0]).statistic),
            "Hk_SCC": float(spearmanr(p_hk_2s_full, y[:, 1]).statistic),
            "Dev_MSE": float(np.mean((p_dev_2s_full - y[:, 0]) ** 2)),
            "Hk_MSE": float(np.mean((p_hk_2s_full - y[:, 1]) ** 2)),
        }
        both["Mean_PCC"] = 0.5 * (both["Dev_PCC"] + both["Hk_PCC"])
        res["both_strands_avg"] = both
    return res

def main():
    t0 = time.time()
    ensure_zenodo_files()
    for split in ["Train", "Val", "Test"]:
        hdrs, chrs, strands, seq_u8, rc_u8, bit4, rc_bit4 = parse_fasta_and_pack(
            os.path.join(DATA_DIR, f"Sequences_{split}.fa")
        )
        act = np.loadtxt(
            os.path.join(DATA_DIR, f"Sequences_activity_{split}.txt"),
            skiprows=1,
            usecols=(0, 1),
            dtype=np.float32,
        )
        assert len(act) == len(seq_u8)
        if split == "Train":
            folds = make_train_folds(chrs)
            np.savez(
                os.path.join(DATA_DIR, "train_packed.npz"),
                headers=hdrs,
                chrs=chrs,
                strands=strands,
                folds=folds,
                seq_u8=seq_u8,
                rc_u8=rc_u8,
                bit4=bit4,
                rc_bit4=rc_bit4,
                y=act,
            )
        elif split == "Val":
            np.savez(
                os.path.join(DATA_DIR, "val_packed.npz"),
                chrs=chrs,
                seq_u8=seq_u8,
                rc_u8=rc_u8,
                bit4=bit4,
                rc_bit4=rc_bit4,
                y=act,
            )
            # Check ACGT vs ATCG on first 4096 of Val to confirm official encoding
            r_acgt = eval_official_cnn(seq_u8[:4096], act[:4096], (0, 1, 2, 3))
            r_atcg = eval_official_cnn(seq_u8[:4096], act[:4096], (0, 3, 1, 2))
            print("CNN sample4k ACGT:", r_acgt["Dev_PCC"], r_acgt["Hk_PCC"])
            print("CNN sample4k ATCG:", r_atcg["Dev_PCC"], r_atcg["Hk_PCC"])
            best_order = (0, 1, 2, 3) if r_acgt["Mean_PCC"] >= r_atcg["Mean_PCC"] else (0, 3, 1, 2)
            print("Confirmed official CNN base order:", best_order)
            full_val_cnn = eval_official_cnn(seq_u8, act, best_order)
            full_val_cnn["base_order"] = list(best_order)
            print("Official DeepSTARR CNN Full Val:", json.dumps(full_val_cnn, indent=2))
            with open(os.path.join(DATA_DIR, "official_cnn_val.json"), "w") as jf:
                json.dump(full_val_cnn, jf, indent=2)
        elif split == "Test":
            # Vaulted separately: never touched during development or iteration!
            np.savez(
                os.path.join(DATA_DIR, "test_vault_DO_NOT_TOUCH.npz"),
                seq_u8=seq_u8,
                rc_u8=rc_u8,
                bit4=bit4,
                rc_bit4=rc_bit4,
                y=act,
            )
    print(f"All splits packed in {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()
