"""Shared utilities for the independent audit of HL-DeepSTARR (v1 / blog release)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
ARTIFACTS_DIR = REPO_ROOT / "artifacts_hl"

BASE_TO_INT = {"A": 0, "C": 1, "G": 2, "T": 3}
INT_TO_BASE = "ACGTN"
RC_MAP = np.array([3, 2, 1, 0, 4], dtype=np.uint8)


def ensure_repo_on_path() -> None:
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def encode_sequences(seqs: list[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Encode list of 249-bp DNA strings into uint8 (A=0,C=1,G=2,T=3,N=4) and RC."""
    n_seq = len(seqs)
    seq_len = len(seqs[0])
    lut = np.full(256, 4, dtype=np.uint8)
    for ch, code in BASE_TO_INT.items():
        lut[ord(ch)] = code
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(n_seq, seq_len)
    seq_u8 = np.ascontiguousarray(lut[raw], dtype=np.uint8)
    rc_u8 = np.ascontiguousarray(RC_MAP[seq_u8[:, ::-1]], dtype=np.uint8)
    return seq_u8, rc_u8


def load_split(split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load Official Val or Test sequences and (Dev, Hk) labels from data/."""
    split_cap = {"val": "Val", "test": "Test"}[split.lower()]
    fa_path = DATA_DIR / f"Sequences_{split_cap}.fa"
    act_path = DATA_DIR / f"Sequences_activity_{split_cap}.txt"
    if not fa_path.exists() or not act_path.exists():
        raise FileNotFoundError(
            f"Missing {fa_path.name} or {act_path.name} in {DATA_DIR}. "
            "Run `python3 prepare_data.py` first to download the Zenodo 5502060 files."
        )
    seqs = []
    with open(fa_path, "r") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith(">"):
                seqs.append(line.upper())
    y = np.loadtxt(act_path, skiprows=1, usecols=(0, 1), dtype=np.float32)
    assert len(seqs) == len(y), f"FASTA/activity length mismatch: {len(seqs)} vs {len(y)}"
    seq_u8, rc_u8 = encode_sequences(seqs)
    return seq_u8, rc_u8, y


def unpack_homology_train() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack the 201,148 unique training loci stored inside artifacts_hl/hl_homology.npz."""
    hom_path = ARTIFACTS_DIR / "hl_homology.npz"
    if not hom_path.exists():
        raise FileNotFoundError(f"Missing {hom_path}")
    hom = np.load(hom_path)
    nib = hom["seq_nibbles"]
    n_seq = len(nib)
    seq_u8 = np.empty((n_seq, nib.shape[1] * 2), dtype=np.uint8)
    seq_u8[:, 0::2] = (nib >> 4) & 0xF
    seq_u8[:, 1::2] = nib & 0xF
    seq_u8 = np.ascontiguousarray(seq_u8[:, :249], dtype=np.uint8)
    rc_u8 = np.ascontiguousarray(RC_MAP[seq_u8[:, ::-1]], dtype=np.uint8)
    ty4 = hom["ty4_f16"].astype(np.float32)
    y_true = np.ascontiguousarray(ty4[:, :2], dtype=np.float32)
    oof_res = np.ascontiguousarray(ty4[:, 2:4], dtype=np.float32)
    return seq_u8, rc_u8, y_true, oof_res


def decode_u8_seq(row: np.ndarray) -> str:
    return "".join(INT_TO_BASE[int(b)] if int(b) < 5 else "N" for b in row)


def load_hl_model():
    """Compile C++ kernels and load HL v1 checkpoint from artifacts_hl/."""
    ensure_repo_on_path()
    import hl_deepstarr as hl

    model = hl.load_checkpoint(str(ARTIFACTS_DIR))
    return hl, model


class DeepSTARRCNN(nn.Module):
    """Exact PyTorch port of the official Zenodo 5502060 DeepSTARR Keras CNN."""

    def __init__(self, json_path: Path, h5_path: Path) -> None:
        super().__init__()
        with open(json_path, "r") as fh:
            cfg = json.load(fh)
        eps_map = {
            layer["config"]["name"]: float(layer["config"].get("epsilon", 1e-3))
            for layer in cfg["config"]["layers"]
            if layer["class_name"] == "BatchNormalization"
        }

        self.convs = nn.ModuleList()
        self.conv_bns = nn.ModuleList()
        self.denses = nn.ModuleList()
        self.dense_bns = nn.ModuleList()

        with h5py.File(h5_path, "r") as hf:
            for cname, csub, bname in [
                ("Conv1D_1st", "Conv1D_1st_11", "batch_normalization_60"),
                ("Conv1D_2", "Conv1D_2_11", "batch_normalization_61"),
                ("Conv1D_3", "Conv1D_3_11", "batch_normalization_62"),
                ("Conv1D_4", "Conv1D_4_10", "batch_normalization_63"),
            ]:
                k = hf[f"{cname}/{csub}/kernel:0"][:]  # (Kw, Cin, Cout)
                b = hf[f"{cname}/{csub}/bias:0"][:]
                kw, cin, cout = k.shape
                conv = nn.Conv1d(cin, cout, kernel_size=kw, padding=kw // 2, bias=True)
                with torch.no_grad():
                    conv.weight.copy_(torch.from_numpy(k.transpose(2, 1, 0)))
                    conv.bias.copy_(torch.from_numpy(b))
                self.convs.append(conv)

                bn = nn.BatchNorm1d(cout, eps=eps_map[bname])
                with torch.no_grad():
                    bn.weight.copy_(torch.from_numpy(hf[f"{bname}/{bname}/gamma:0"][:]))
                    bn.bias.copy_(torch.from_numpy(hf[f"{bname}/{bname}/beta:0"][:]))
                    bn.running_mean.copy_(torch.from_numpy(hf[f"{bname}/{bname}/moving_mean:0"][:]))
                    bn.running_var.copy_(torch.from_numpy(hf[f"{bname}/{bname}/moving_variance:0"][:]))
                self.conv_bns.append(bn)

            for dname, dsub, bname in [
                ("Dense_1", "Dense_1_8", "batch_normalization_64"),
                ("Dense_2", "Dense_2_8", "batch_normalization_65"),
            ]:
                w = hf[f"{dname}/{dsub}/kernel:0"][:]  # (Din, Dout)
                b = hf[f"{dname}/{dsub}/bias:0"][:]
                lin = nn.Linear(w.shape[0], w.shape[1], bias=True)
                with torch.no_grad():
                    lin.weight.copy_(torch.from_numpy(w.T))
                    lin.bias.copy_(torch.from_numpy(b))
                self.denses.append(lin)

                bn = nn.BatchNorm1d(w.shape[1], eps=eps_map[bname])
                with torch.no_grad():
                    bn.weight.copy_(torch.from_numpy(hf[f"{bname}/{bname}/gamma:0"][:]))
                    bn.bias.copy_(torch.from_numpy(hf[f"{bname}/{bname}/beta:0"][:]))
                    bn.running_mean.copy_(torch.from_numpy(hf[f"{bname}/{bname}/moving_mean:0"][:]))
                    bn.running_var.copy_(torch.from_numpy(hf[f"{bname}/{bname}/moving_variance:0"][:]))
                self.dense_bns.append(bn)

            wd = hf["Dense_Dev/Dense_Dev_8/kernel:0"][:]
            bd = hf["Dense_Dev/Dense_Dev_8/bias:0"][:]
            wh = hf["Dense_Hk/Dense_Hk_8/kernel:0"][:]
            bh = hf["Dense_Hk/Dense_Hk_8/bias:0"][:]
            self.head = nn.Linear(wd.shape[0], 2, bias=True)
            with torch.no_grad():
                self.head.weight.copy_(torch.from_numpy(np.vstack([wd.T, wh.T])))
                self.head.bias.copy_(torch.from_numpy(np.concatenate([bd, bh])))

        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv, bn in zip(self.convs, self.conv_bns):
            x = F.max_pool1d(F.relu(bn(conv(x))), kernel_size=2)
        # Match Keras channels-last Flatten: (B, L, C) -> (B, L*C)
        x = x.permute(0, 2, 1).contiguous().view(x.size(0), -1)
        for lin, bn in zip(self.denses, self.dense_bns):
            x = F.relu(bn(lin(x)))
        return self.head(x)


def load_deepstarr_cnn() -> DeepSTARRCNN:
    json_path = DATA_DIR / "DeepSTARR.model.json"
    h5_path = DATA_DIR / "DeepSTARR.model.h5"
    if not json_path.exists() or not h5_path.exists():
        raise FileNotFoundError(
            f"Missing DeepSTARR model files in {DATA_DIR}. Run `python3 prepare_data.py` first."
        )
    return DeepSTARRCNN(json_path, h5_path)


def predict_cnn_torch(model: DeepSTARRCNN, seq_u8: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    """Run batched 1-strand DeepSTARR CNN inference on CPU using PyTorch."""
    n_seq, seq_len = seq_u8.shape
    out = np.empty((n_seq, 2), dtype=np.float32)
    eye4 = torch.zeros((5, 4), dtype=torch.float32)
    eye4[:4] = torch.eye(4, dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, n_seq, batch_size):
            end = min(start + batch_size, n_seq)
            idx = torch.from_numpy(seq_u8[start:end].astype(np.int64))
            x = eye4[idx].permute(0, 2, 1).contiguous()
            out[start:end] = model(x).numpy()
    return out


def compute_metrics(pred: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    dev_r = float(pearsonr(pred[:, 0], y[:, 0])[0])
    hk_r = float(pearsonr(pred[:, 1], y[:, 1])[0])
    dev_s = float(spearmanr(pred[:, 0], y[:, 0]).statistic)
    hk_s = float(spearmanr(pred[:, 1], y[:, 1]).statistic)
    dev_mse = float(np.mean((pred[:, 0] - y[:, 0]) ** 2))
    hk_mse = float(np.mean((pred[:, 1] - y[:, 1]) ** 2))
    return {
        "Dev_PCC": dev_r,
        "Hk_PCC": hk_r,
        "Mean_PCC": 0.5 * (dev_r + hk_r),
        "Dev_SCC": dev_s,
        "Hk_SCC": hk_s,
        "Dev_MSE": dev_mse,
        "Hk_MSE": hk_mse,
        "Mean_MSE": 0.5 * (dev_mse + hk_mse),
    }
