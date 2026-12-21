#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DNNGP P0 nested-CV tuning and re-evaluation for Wheat2000 (six traits).
GPU-resident implementation: each fold-local inner split is preprocessed once,
transferred to the selected device, and reused across all tuning candidates.
The DNNGP architecture and frozen P0 scientific settings are unchanged.

The Wheat2000-specific DNNGP architecture is retained:
    Input SNPs: 33,709
    num = ceil(sqrt(ceil(33709 / 24))) = 38
    Right-zero-padding: 947 values
    CNN input: [N, 24, 38, 38]
    Conv2d: 24 -> 64 -> 64 -> 64, kernel=3, stride=1, padding=1
    Dropout: 0.1 after conv1 and conv2
    BatchNorm2d(64) after conv1; BatchNorm2 is defined but unused
    Flatten -> Linear(64*38*38, 64) -> ReLU -> Linear(64,1)
    Final output is linear (no ReLU).

P0 protocol:
    - Consume the complete immutable Wheat2000 manifest created by PerfVAE P0.
    - Six traits: TKW, TESTW, LENGTH, WIDTH, HARD, PROT.
    - Outer CV: 10 folds, shuffle=True, seed=42.
    - Inner CV: 3 folds within each outer-training partition.
    - Five candidates from EAAI_P0_Unified_Hyperparameter_Configuration.xlsx.
    - Candidate selection: minimum mean inner-validation RMSE on original phenotype scale.
    - Inner early stopping: validation RMSE, patience=20, maximum 150 epochs.
    - Final outer refit: median best epoch of the selected candidate's three inner folds.
    - Outer-test data are used only once for final evaluation.
    - Batch size=64; AdamW(base lr=1e-5) + OneCycleLR(max_lr) + MSE + gradient
      clipping=1.0; the P01-P05 candidate grid is shared with PerfVAE P0.
    - Outer refit rebuilds a fresh OneCycleLR over the median best inner epoch.

Wheat2000 source-derived preprocessing:
    - Genotype imputation: SimpleImputer(strategy="most_frequent").
    - Genotype scaling: MinMaxScaler(feature_range=(-1,1)).
    - Phenotype scaling: StandardScaler.
    - Each imputer/scaler is fitted on the current inner-training or outer-training
      partition only; validation/test partitions are transform-only.
    - All reported metrics are calculated after inverse-transforming predictions
      to the original phenotype scale.
    - True NaN genotype values are imputed; observed -1 genotype values are retained.
    - Non-finite +/-Inf genotype values and non-finite phenotype values are rejected.

Formal run:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 nohup \
    python -u DNNGP_Wheat2000_P0_NestedCV.py \
      --manifest-root /root/autodl-tmp/seed/results_wheat2000_p0_nestedcv10/manifest \
      --out-root /root/autodl-tmp/seed/results_dnngp_wheat2000_p0 \
      --traits TKW TESTW LENGTH WIDTH HARD PROT \
      --n-trials 5 --max-epochs 150 --patience 20 \
      --max-outer-folds 10 --device cuda \
      > dnngp_wheat2000_p0.log 2>&1 &

Smoke test (debug only; NOT paper results):
    python DNNGP_Wheat2000_P0_NestedCV.py \
      --manifest-root /path/to/results_wheat2000_p0_nestedcv10/manifest \
      --out-root /path/to/results_dnngp_wheat2000_p0_SMOKE \
      --traits TKW --n-trials 1 --max-outer-folds 1 \
      --max-epochs 3 --patience 2 --device cuda
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim
# No DataLoader: mini-batches are indexed directly from device-resident tensors.

warnings.filterwarnings("ignore")


# =============================================================================
# 1. Frozen P0 protocol
# =============================================================================
DATASET = "Wheat2000"
TRAITS = ["TKW", "TESTW", "LENGTH", "WIDTH", "HARD", "PROT"]

SEED = 42
OUTER_SPLITS = 10
INNER_SPLITS = 3
EXPECTED_N = 2000
EXPECTED_SNPS = 33709

BATCH_SIZE = 64  # PerfVAE P0 protocol (was DNNGP-specific 48).
MAX_EPOCHS = 150
EARLY_STOP_PATIENCE = 20
EARLY_STOP_MIN_DELTA = 1e-5  # PerfVAE P0 protocol (was DNNGP-specific 1e-6).
BASE_LR = 1e-5  # AdamW base lr, identical to the PerfVAE P0 protocol.
GRAD_CLIP = 1.0
PREDICT_BATCH_SIZE = 256
# DNNGP's source architecture hard-codes Dropout(0.1). The shared candidate
# dropout (0.4 at P01) is mapped through this ratio so that the physical dropout
# rate still reproduces the source 0.1 while remaining a tunable dimension.
DROPOUT_RATIO = 0.25

# Shared PerfVAE P0 candidate grid: (OneCycleLR max_lr, dropout, AdamW weight_decay).
CANDIDATES = [
    {"candidate_id": "P01", "candidate_name": "historical_baseline",
     "max_lr": 5e-4, "dropout": 0.4, "weight_decay": 1e-5},
    {"candidate_id": "P02", "candidate_name": "lower_lr_lower_dropout",
     "max_lr": 3e-4, "dropout": 0.3, "weight_decay": 1e-5},
    {"candidate_id": "P03", "candidate_name": "lower_lr_higher_dropout",
     "max_lr": 3e-4, "dropout": 0.5, "weight_decay": 1e-5},
    {"candidate_id": "P04", "candidate_name": "low_lr_no_weight_decay",
     "max_lr": 1e-4, "dropout": 0.4, "weight_decay": 0.0},
    {"candidate_id": "P05", "candidate_name": "baseline_lr_higher_weight_decay",
     "max_lr": 5e-4, "dropout": 0.4, "weight_decay": 1e-4},
]

DNNGP_NUM = int(np.ceil(np.sqrt(np.ceil(EXPECTED_SNPS / 24))))
PADDED_SNPS = 24 * DNNGP_NUM * DNNGP_NUM
N_PAD = PADDED_SNPS - EXPECTED_SNPS
FC1_INPUT_DIM = 64 * DNNGP_NUM * DNNGP_NUM

assert DNNGP_NUM == 38
assert PADDED_SNPS == 34656
assert N_PAD == 947
assert FC1_INPUT_DIM == 92416


def inner_model_seed(outer_fold: int, inner_fold: int) -> int:
    return SEED + 1000 * int(outer_fold) + 10 * int(inner_fold)


def outer_refit_seed(outer_fold: int) -> int:
    return SEED + int(outer_fold)


# =============================================================================
# 2. Reproducibility, hashes, audit, and atomic outputs
# =============================================================================
def seed_all(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_strings(values) -> str:
    h = hashlib.sha256()
    for value in values:
        h.update(str(value).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def json_write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def csv_write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def package_versions(device: torch.device) -> dict:
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device": str(device),
    }


def peak_gpu_mib(device: torch.device) -> float:
    if device.type != "cuda":
        return float("nan")
    return float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


# =============================================================================
# 3. Wheat2000 DNNGP architecture (source-faithful)
# =============================================================================
class DNNGP(nn.Module):
    """
    Original Wheat2000 DNNGP 2D-CNN.

    The network receives [B, 24, 38, 38] for the 33,709-SNP Wheat2000 panel.
    batch_norm2 is retained as defined in the original source but is not called
    in forward(). The final Linear(64,1) has no ReLU.
    """
    def __init__(self, snp_len: int = EXPECTED_SNPS, dropout: float = 0.4):
        super().__init__()
        self.snp_len = int(snp_len)
        self.num = int(np.ceil(np.sqrt(np.ceil(self.snp_len / 24))))

        self.conv1 = nn.Conv2d(
            in_channels=24, out_channels=64,
            kernel_size=3, stride=1, padding=1,
        )
        self.dropout1 = nn.Dropout(float(dropout) * DROPOUT_RATIO)
        self.batch_norm1 = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(
            in_channels=64, out_channels=64,
            kernel_size=3, stride=1, padding=1,
        )
        self.dropout2 = nn.Dropout(float(dropout) * DROPOUT_RATIO)
        self.batch_norm2 = nn.BatchNorm2d(64)  # Defined in source; unused.

        self.conv3 = nn.Conv2d(
            in_channels=64, out_channels=64,
            kernel_size=3, stride=1, padding=1,
        )
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * self.num * self.num, 64)
        self.fc2 = nn.Linear(64, 1)
        self.relu = nn.ReLU()

    def forward(self, snps: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(snps))
        x = self.dropout1(x)
        x = self.batch_norm1(x)

        x = self.relu(self.conv2(x))
        x = self.dropout2(x)

        # Preserve the source implementation: batch_norm2 is not applied.
        x = self.relu(self.conv3(x))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)  # Linear continuous-regression output; no final ReLU.
        return x


def reshape_for_dnngp(X: np.ndarray, num: int) -> np.ndarray:
    """[N,33709] -> [N,24,38,38], with 947 zeros appended on the right."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"DNNGP expects a 2D [N,SNP] matrix; got {X.shape}.")
    if X.shape[1] != EXPECTED_SNPS:
        raise ValueError(f"Expected {EXPECTED_SNPS} SNPs, got {X.shape[1]}.")
    total_needed = 24 * int(num) * int(num)
    if total_needed < X.shape[1]:
        raise RuntimeError("Calculated DNNGP input grid is smaller than the SNP vector.")
    if total_needed > X.shape[1]:
        X = np.pad(
            X,
            ((0, 0), (0, total_needed - X.shape[1])),
            mode="constant",
            constant_values=0.0,
        )
    out = np.ascontiguousarray(
        X.reshape(X.shape[0], 24, int(num), int(num)),
        dtype=np.float32,
    )
    return out


# =============================================================================
# 4. Shared Wheat2000 manifest validation (never regenerate folds)
# =============================================================================
def validate_partition(indices: np.ndarray, n: int, label: str) -> None:
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) == 0:
        raise RuntimeError(f"{label}: invalid or empty index array.")
    if len(np.unique(indices)) != len(indices):
        raise RuntimeError(f"{label}: duplicate indices.")
    if np.any(indices < 0) or np.any(indices >= n):
        raise RuntimeError(f"{label}: index outside [0,{n}).")


def _fold_signature(df: pd.DataFrame, columns: list[str]) -> str:
    tmp = df[columns].copy()
    tmp = tmp.sort_values(columns).reset_index(drop=True)
    return hashlib.sha256(tmp.to_csv(index=False).encode("utf-8")).hexdigest()


def validate_shared_manifest_root(manifest_root: Path) -> dict:
    summary_path = manifest_root / "manifest_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Shared manifest_summary.json not found: {summary_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("dataset") != DATASET:
        raise RuntimeError(f"Manifest dataset must be {DATASET}; got {summary.get('dataset')!r}.")
    if int(summary.get("seed", -1)) != SEED:
        raise RuntimeError("Wheat2000 manifest split seed must be 42.")
    if int(summary.get("outer_splits", -1)) != OUTER_SPLITS:
        raise RuntimeError("Wheat2000 manifest must contain 10 outer folds.")
    if int(summary.get("inner_splits", -1)) != INNER_SPLITS:
        raise RuntimeError("Wheat2000 manifest must contain 3 inner folds.")
    if summary.get("traits") != TRAITS:
        raise RuntimeError(
            f"Expected a complete six-trait manifest in order {TRAITS}; "
            f"got {summary.get('traits')!r}. Rebuild/validate the PerfVAE manifest first."
        )

    reference_sample_hash = None
    reference_marker_hash = None
    reference_genotype_hash = None
    reference_outer_sig = None
    reference_inner_sig = None
    reference_x_path = None

    for trait in TRAITS:
        task_dir = manifest_root / DATASET / trait
        cfg_path = task_dir / "task_config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing complete six-trait manifest task: {cfg_path}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        if cfg.get("dataset") != DATASET or cfg.get("trait") != trait:
            raise RuntimeError(f"{trait}: task identity mismatch.")
        if int(cfg.get("n_samples", -1)) != EXPECTED_N:
            raise RuntimeError(f"{trait}: expected N={EXPECTED_N}.")
        if int(cfg.get("n_snps", -1)) != EXPECTED_SNPS:
            raise RuntimeError(f"{trait}: expected SNPs={EXPECTED_SNPS}.")

        x_path = Path(cfg["x_raw_path"]).expanduser().resolve()
        y_path = Path(cfg["y_path"]).expanduser().resolve()
        rows_path = Path(cfg["source_row_indices_path"]).expanduser().resolve()
        sample_path = Path(cfg["sample_manifest_path"]).expanduser().resolve()
        outer_path = Path(cfg["outer_folds_path"]).expanduser().resolve()
        inner_path = Path(cfg["inner_folds_path"]).expanduser().resolve()

        for p in [x_path, y_path, rows_path, sample_path, outer_path, inner_path]:
            if not p.is_file():
                raise FileNotFoundError(f"{trait}: manifest file missing: {p}")

        if reference_x_path is None:
            reference_x_path = x_path
            X_check = np.load(x_path, mmap_mode="r", allow_pickle=False)
            if X_check.shape != (EXPECTED_N, EXPECTED_SNPS):
                raise RuntimeError(f"{trait}: X_raw shape mismatch: {X_check.shape}.")
            if np.isinf(X_check).any():
                raise RuntimeError(
                    f"{trait}: X_raw contains +/-Inf; only NaN is eligible for fold-wise imputation."
                )
            del X_check
        elif x_path != reference_x_path:
            raise RuntimeError("All Wheat2000 traits must reference the same X_raw.npy.")

        y = np.load(y_path, allow_pickle=False).astype(np.float32).reshape(-1)
        rows = np.load(rows_path, allow_pickle=False).astype(np.int64).reshape(-1)
        samples = pd.read_csv(sample_path, dtype={"sample_id": str}).sort_values(
            "aligned_index_0based"
        ).reset_index(drop=True)
        outer = pd.read_csv(outer_path)
        inner = pd.read_csv(inner_path)

        if y.shape != (EXPECTED_N,) or not np.isfinite(y).all():
            raise RuntimeError(f"{trait}: phenotype must contain exactly {EXPECTED_N} finite values.")
        if not np.array_equal(rows, np.arange(EXPECTED_N, dtype=np.int64)):
            raise RuntimeError(f"{trait}: source rows must be exactly 0..1999.")
        if len(samples) != EXPECTED_N:
            raise RuntimeError(f"{trait}: sample manifest must contain {EXPECTED_N} rows.")
        if not np.array_equal(
            samples["aligned_index_0based"].to_numpy(dtype=np.int64),
            np.arange(EXPECTED_N, dtype=np.int64),
        ):
            raise RuntimeError(f"{trait}: sample manifest aligned indices are invalid.")
        if not np.array_equal(
            samples["source_row_index_0based"].to_numpy(dtype=np.int64), rows
        ):
            raise RuntimeError(f"{trait}: sample manifest source rows disagree with source_row_indices.npy.")

        sample_ids = samples["sample_id"].astype(str).to_numpy()
        expected_sample_ids = np.asarray(
            [f"Wheat2000_row_{i:05d}" for i in range(EXPECTED_N)], dtype=str
        )
        if not np.array_equal(sample_ids, expected_sample_ids):
            raise RuntimeError(
                f"{trait}: sample IDs do not match the shared Wheat2000 source-row order."
            )
        if len(set(sample_ids.tolist())) != EXPECTED_N:
            raise RuntimeError(f"{trait}: duplicate sample IDs.")
        sample_hash = sha256_strings(sample_ids)
        if sample_hash != cfg.get("sample_order_sha256"):
            raise RuntimeError(f"{trait}: sample-order SHA256 mismatch.")
        if not np.allclose(
            y.astype(np.float64),
            samples["phenotype"].to_numpy(dtype=np.float64),
            rtol=1e-6, atol=1e-7,
        ):
            raise RuntimeError(f"{trait}: y.npy and sample_manifest phenotype values differ.")

        outer_cols = ["outer_fold", "set", "aligned_index_0based"]
        inner_cols = ["outer_fold", "inner_fold", "set", "aligned_index_0based"]
        outer_sig = _fold_signature(outer, outer_cols)
        inner_sig = _fold_signature(inner, inner_cols)

        if reference_sample_hash is None:
            reference_sample_hash = sample_hash
            reference_marker_hash = cfg.get("marker_order_sha256")
            reference_genotype_hash = cfg.get("genotype_source_sha256")
            reference_outer_sig = outer_sig
            reference_inner_sig = inner_sig
        else:
            if sample_hash != reference_sample_hash:
                raise RuntimeError(f"{trait}: sample order differs from other Wheat2000 traits.")
            if cfg.get("marker_order_sha256") != reference_marker_hash:
                raise RuntimeError(f"{trait}: marker order differs from other Wheat2000 traits.")
            if cfg.get("genotype_source_sha256") != reference_genotype_hash:
                raise RuntimeError(f"{trait}: genotype source hash differs from other traits.")
            if outer_sig != reference_outer_sig or inner_sig != reference_inner_sig:
                raise RuntimeError(f"{trait}: CV fold membership differs from other Wheat2000 traits.")

    print(
        "[MANIFEST VALIDATED] Wheat2000: six traits, 2,000 samples, 33,709 SNPs; "
        "same sample order and shared outer-10/inner-3 folds.",
        flush=True,
    )
    return summary


def load_task(manifest_root: Path, trait: str) -> dict:
    task_dir = manifest_root / DATASET / trait
    cfg_path = task_dir / "task_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    x_path = Path(cfg["x_raw_path"]).expanduser().resolve()
    y_path = Path(cfg["y_path"]).expanduser().resolve()
    rows_path = Path(cfg["source_row_indices_path"]).expanduser().resolve()
    sample_path = Path(cfg["sample_manifest_path"]).expanduser().resolve()
    outer_path = Path(cfg["outer_folds_path"]).expanduser().resolve()
    inner_path = Path(cfg["inner_folds_path"]).expanduser().resolve()

    X_full = np.load(x_path, mmap_mode="r", allow_pickle=False)
    y = np.load(y_path, allow_pickle=False).astype(np.float32).reshape(-1)
    source_rows = np.load(rows_path, allow_pickle=False).astype(np.int64).reshape(-1)
    sample_df = pd.read_csv(sample_path, dtype={"sample_id": str}).sort_values(
        "aligned_index_0based"
    ).reset_index(drop=True)
    outer_df = pd.read_csv(outer_path)
    inner_df = pd.read_csv(inner_path)

    n = len(y)
    if X_full.shape != (EXPECTED_N, EXPECTED_SNPS) or n != EXPECTED_N:
        raise RuntimeError(f"{trait}: expected X=(2000,33709), y=(2000,), got {X_full.shape}, {y.shape}.")
    if not np.isfinite(y).all():
        raise RuntimeError(f"{trait}: phenotype contains NaN/Inf.")
    # +/-Inf in the shared X_raw matrix was checked once by
    # validate_shared_manifest_root(); NaN is handled fold-wise below.
    if not np.array_equal(source_rows, np.arange(EXPECTED_N, dtype=np.int64)):
        raise RuntimeError(f"{trait}: source row indices are not exactly 0..1999.")

    sample_ids = sample_df["sample_id"].astype(str).to_numpy()
    if sha256_strings(sample_ids) != cfg.get("sample_order_sha256"):
        raise RuntimeError(f"{trait}: sample-order hash mismatch.")
    if not np.allclose(
        y.astype(np.float64),
        sample_df["phenotype"].to_numpy(dtype=np.float64),
        rtol=1e-6, atol=1e-7,
    ):
        raise RuntimeError(f"{trait}: y.npy disagrees with sample_manifest.csv.")

    outer_map, inner_map, test_seen = {}, {}, []
    if set(outer_df["outer_fold"].astype(int).unique()) != set(range(1, OUTER_SPLITS + 1)):
        raise RuntimeError(f"{trait}: outer manifest must contain folds 1..10.")
    if set(inner_df["outer_fold"].astype(int).unique()) != set(range(1, OUTER_SPLITS + 1)):
        raise RuntimeError(f"{trait}: inner manifest must contain all outer folds.")

    for of in range(1, OUTER_SPLITS + 1):
        odf = outer_df[outer_df.outer_fold.astype(int) == of]
        tr = odf.loc[odf["set"].astype(str).str.lower() == "train", "aligned_index_0based"].to_numpy(dtype=np.int64)
        te = odf.loc[odf["set"].astype(str).str.lower() == "test", "aligned_index_0based"].to_numpy(dtype=np.int64)
        validate_partition(tr, n, f"{trait}/outer{of}/train")
        validate_partition(te, n, f"{trait}/outer{of}/test")
        if set(tr.tolist()) & set(te.tolist()) or set(tr.tolist()) | set(te.tolist()) != set(range(n)):
            raise RuntimeError(f"{trait}/outer{of}: invalid train/test partition.")
        test_seen.extend(te.tolist())

        for _, row in odf.iterrows():
            idx = int(row["aligned_index_0based"])
            if "sample_id" in odf.columns and str(row["sample_id"]) != sample_ids[idx]:
                raise RuntimeError(f"{trait}/outer{of}: sample ID mismatch at index {idx}.")

        idf = inner_df[inner_df.outer_fold.astype(int) == of]
        if set(idf.inner_fold.astype(int).unique()) != set(range(1, INNER_SPLITS + 1)):
            raise RuntimeError(f"{trait}/outer{of}: inner manifest must contain folds 1..3.")
        inner_map[of] = {}
        valid_seen = []
        for inf in range(1, INNER_SPLITS + 1):
            fdf = idf[idf.inner_fold.astype(int) == inf]
            itr = fdf.loc[fdf["set"].astype(str).str.lower() == "train", "aligned_index_0based"].to_numpy(dtype=np.int64)
            iva = fdf.loc[fdf["set"].astype(str).str.lower() == "valid", "aligned_index_0based"].to_numpy(dtype=np.int64)
            validate_partition(itr, n, f"{trait}/outer{of}/inner{inf}/train")
            validate_partition(iva, n, f"{trait}/outer{of}/inner{inf}/valid")
            if set(itr.tolist()) & set(iva.tolist()) or set(itr.tolist()) | set(iva.tolist()) != set(tr.tolist()):
                raise RuntimeError(f"{trait}/outer{of}/inner{inf}: invalid inner partition.")
            valid_seen.extend(iva.tolist())
            for _, row in fdf.iterrows():
                idx = int(row["aligned_index_0based"])
                if "sample_id" in fdf.columns and str(row["sample_id"]) != sample_ids[idx]:
                    raise RuntimeError(f"{trait}/outer{of}/inner{inf}: sample ID mismatch.")
            inner_map[of][inf] = {"train": np.sort(itr), "valid": np.sort(iva)}

        if len(valid_seen) != len(set(valid_seen)) or set(valid_seen) != set(tr.tolist()):
            raise RuntimeError(f"{trait}/outer{of}: inner validation folds do not cover outer train exactly once.")
        outer_map[of] = {"train": np.sort(tr), "test": np.sort(te)}

    if len(test_seen) != n or len(set(test_seen)) != n:
        raise RuntimeError(f"{trait}: outer test folds do not cover all 2,000 samples exactly once.")

    return {
        "trait": trait,
        "config": cfg,
        "X_full": X_full,
        "y": y,
        "source_rows": source_rows,
        "sample_ids": sample_ids,
        "outer": outer_map,
        "inner": inner_map,
        "paths": {"outer": outer_path, "inner": inner_path},
    }


# =============================================================================
# 5. Fold-local preprocessing (Wheat2000 DNNGP source convention)
# =============================================================================
def preprocess_partition(
    X_train_raw: np.ndarray,
    X_eval_raw: np.ndarray,
    y_train_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Fit preprocessing on the training partition only.

    X: most-frequent imputation -> MinMaxScaler(-1,1) -> DNNGP reshape.
    y: StandardScaler. The scaler is fitted only on y_train_raw.
    """
    X_train_raw = np.asarray(X_train_raw, dtype=np.float32)
    X_eval_raw = np.asarray(X_eval_raw, dtype=np.float32)
    y_train_raw = np.asarray(y_train_raw, dtype=np.float32).reshape(-1, 1)

    if X_train_raw.ndim != 2 or X_eval_raw.ndim != 2:
        raise ValueError("Genotype train/evaluation arrays must be two-dimensional.")
    if X_train_raw.shape[1] != EXPECTED_SNPS or X_eval_raw.shape[1] != EXPECTED_SNPS:
        raise ValueError("Wheat2000 DNNGP requires all 33,709 SNPs.")
    if np.isinf(X_train_raw).any() or np.isinf(X_eval_raw).any():
        raise ValueError("Genotype contains +/-Inf; only NaN is eligible for imputation.")
    if not np.isfinite(y_train_raw).all():
        raise ValueError("Training phenotype contains NaN/Inf.")

    imputer = SimpleImputer(strategy="most_frequent")
    Xtr_imp = imputer.fit_transform(X_train_raw).astype(np.float32)
    Xev_imp = imputer.transform(X_eval_raw).astype(np.float32)

    if Xtr_imp.shape[1] != EXPECTED_SNPS or Xev_imp.shape[1] != EXPECTED_SNPS:
        raise RuntimeError(
            "SimpleImputer changed SNP dimensionality, likely because one or more "
            "markers are entirely missing in this training partition. Do not silently "
            "drop markers; inspect the genotype matrix."
        )
    if not np.isfinite(Xtr_imp).all() or not np.isfinite(Xev_imp).all():
        raise RuntimeError("Non-finite genotype values remain after imputation.")

    scaler_x = MinMaxScaler(feature_range=(-1, 1))
    Xtr_scaled = scaler_x.fit_transform(Xtr_imp).astype(np.float32)
    Xev_scaled = scaler_x.transform(Xev_imp).astype(np.float32)

    scaler_y = StandardScaler()
    ytr_scaled = scaler_y.fit_transform(y_train_raw).astype(np.float32)

    Xtr_4d = reshape_for_dnngp(Xtr_scaled, DNNGP_NUM)
    Xev_4d = reshape_for_dnngp(Xev_scaled, DNNGP_NUM)

    preprocessors = {
        "imputer": imputer,
        "scaler_x": scaler_x,
        "scaler_y": scaler_y,
    }
    return Xtr_4d, Xev_4d, ytr_scaled, preprocessors


# =============================================================================
# 6. Metrics, GPU-resident data cache, and training
# =============================================================================
METRICS = ["Pearson", "R2", "MSE", "RMSE", "MAE", "Bias", "nRMSE"]


def safe_pearson(y_true, y_pred) -> float:
    a = np.asarray(y_true, dtype=np.float64).reshape(-1)
    b = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if len(a) < 2:
        return float("nan")
    # Degeneracy guard (2026-12-13): a collapsed refit emits a constant prediction, which
    # makes Pearson undefined. Record it as 0.0 (no predictive power) instead of NaN so the
    # per-trait mean/SD keep n=10 outer folds and the fold cannot silently drop out.
    if np.std(b) < 1e-12:
        print(
            "[WARN] degeneracy guard: constant prediction "
            f"(std={float(np.std(b)):.3e}); Pearson recorded as 0.0",
            flush=True,
        )
        return 0.0
    if np.std(a) < 1e-12:
        return float("nan")
    return float(stats.pearsonr(a, b)[0])


def calculate_metrics(y_true, y_pred) -> dict:
    a = np.asarray(y_true, dtype=np.float64).reshape(-1)
    b = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    mse = float(mean_squared_error(a, b))
    rmse = float(np.sqrt(mse))
    sd = float(np.std(a, ddof=1)) if len(a) > 1 else float("nan")
    return {
        "Pearson": safe_pearson(a, b),
        "R2": float(r2_score(a, b)),
        "MSE": mse,
        "RMSE": rmse,
        "MAE": float(mean_absolute_error(a, b)),
        "Bias": float(np.mean(b - a)),
        "nRMSE": float(rmse / sd) if np.isfinite(sd) and sd > 1e-12 else float("nan"),
    }


def _to_device_tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    """Create one contiguous FP32 tensor and transfer it once to the target device."""
    arr = np.ascontiguousarray(array, dtype=np.float32)
    return torch.from_numpy(arr).to(device=device)


def prepare_gpu_split(
    X_train_raw: np.ndarray,
    X_eval_raw: np.ndarray,
    y_train_raw: np.ndarray,
    y_eval_raw: np.ndarray,
    device: torch.device,
    label: str = "",
) -> dict:
    """
    Fit fold-local preprocessing on CPU, then transfer processed arrays once.
    These tensors are reused by every candidate for this exact inner split.
    """
    t0 = time.perf_counter()
    Xtr, Xev, ytr_scaled, preprocessors = preprocess_partition(
        X_train_raw, X_eval_raw, y_train_raw
    )
    y_eval_raw = np.asarray(y_eval_raw, dtype=np.float64).reshape(-1)

    Xtr_device = _to_device_tensor(Xtr, device)
    Xev_device = _to_device_tensor(Xev, device)
    ytr_device = _to_device_tensor(ytr_scaled, device)
    elapsed = time.perf_counter() - t0

    cache_bytes = (
        Xtr_device.numel() * Xtr_device.element_size()
        + Xev_device.numel() * Xev_device.element_size()
        + ytr_device.numel() * ytr_device.element_size()
    )
    print(
        f"    [GPU CACHE] {label} train={tuple(Xtr_device.shape)} "
        f"valid={tuple(Xev_device.shape)} cached={cache_bytes / (1024**2):.1f} MiB "
        f"preprocess+transfer={elapsed:.2f}s",
        flush=True,
    )
    return {
        "X_train": Xtr_device,
        "y_train_scaled": ytr_device,
        "X_eval": Xev_device,
        "y_eval_raw": y_eval_raw,
        "preprocessors": preprocessors,
        "cache_bytes": int(cache_bytes),
        "preprocess_transfer_seconds": float(elapsed),
    }


def _dataloader_compatible_permutation(
    n: int, generator: torch.Generator
) -> torch.Tensor:
    """
    Mirror the sample order and RNG consumption of the old
    DataLoader(shuffle=True, num_workers=0, generator=generator).

    DataLoader consumes one base-seed draw per iterator. RandomSampler then
    generates randperm(n), followed by a zero-length randperm when n is an
    exact multiple of itself. Mirroring these draws preserves epoch orders.
    """
    torch.empty((), dtype=torch.int64).random_(generator=generator)
    permutation = torch.randperm(n, generator=generator)
    _ = torch.randperm(n, generator=generator)[:0]
    return permutation


def batch_plan(n_samples: int, batch_size: int = BATCH_SIZE) -> tuple[int, int]:
    """Same step accounting as PerfVAE.batches_per_epoch: skip a final singleton batch."""
    bs = min(int(batch_size), int(n_samples))
    full, rem = divmod(int(n_samples), bs)
    steps = full + (1 if rem > 1 else 0)
    if steps < 1:
        raise ValueError(f"Not enough samples ({n_samples}) for batch size ({batch_size}).")
    return int(bs), int(steps)


def make_optimizer_scheduler(model, candidate: dict, n_samples: int, epochs: int):
    """PerfVAE-aligned optimiser/scheduler pair: AdamW(base_lr) + OneCycleLR(max_lr)."""
    batch_size, steps_per_epoch = batch_plan(n_samples, BATCH_SIZE)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=BASE_LR,
        weight_decay=float(candidate["weight_decay"]),
    )
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(candidate["max_lr"]),
        steps_per_epoch=int(steps_per_epoch),
        epochs=max(1, int(epochs)),
    )
    return optimizer, scheduler, int(batch_size), int(steps_per_epoch)


def train_epoch_gpu(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    optimizer: optim.Optimizer,
    scheduler,
    criterion: nn.Module,
    device: torch.device,
    generator: torch.Generator,
    batch_size: int = BATCH_SIZE,
) -> float:
    """Train from device-resident tensors; per-mini-batch OneCycleLR stepping."""
    model.train()
    n_total = int(X_train.shape[0])
    if n_total == 0:
        raise RuntimeError("Empty DNNGP training partition.")

    permutation = _dataloader_compatible_permutation(
        n_total, generator
    ).to(device=device)
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    seen = 0

    for start in range(0, n_total, batch_size):
        if n_total - start < 2:
            break  # PerfVAE batch_plan drops a final singleton batch
        batch_indices = permutation[start:start + batch_size]
        xb = X_train.index_select(0, batch_indices)
        yb = y_train.index_select(0, batch_indices)

        optimizer.zero_grad(set_to_none=True)
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        batch_n = int(xb.shape[0])
        loss_sum.add_(loss.detach().to(torch.float64) * batch_n)
        seen += batch_n

    # One CPU/GPU synchronization at epoch end, not once per mini-batch.
    epoch_loss = loss_sum / max(seen, 1)
    if not bool(torch.isfinite(epoch_loss).item()):
        raise FloatingPointError("DNNGP training loss became NaN/Inf.")
    return float(epoch_loss.item())


def predict_scaled_gpu(
    model: nn.Module,
    X: torch.Tensor,
    device: torch.device,
    batch_size: int = PREDICT_BATCH_SIZE,
) -> np.ndarray:
    """Predict on device, concatenate there, and transfer predictions once."""
    model.eval()
    if len(X) == 0:
        return np.empty((0,), dtype=np.float64)
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            outputs.append(model(X[start:start + batch_size]))
        pred_device = torch.cat(outputs, dim=0).reshape(-1)
    return pred_device.detach().float().cpu().numpy().astype(np.float64)


def _new_shuffle_generator(seed: int) -> torch.Generator:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + 17)
    return generator


def fit_inner_candidate(
    gpu_split: dict,
    params,
    seed,
    device,
    max_epochs,
    patience,
):
    seed_all(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    Xtr_device = gpu_split["X_train"]
    ytr_device = gpu_split["y_train_scaled"]
    Xva_device = gpu_split["X_eval"]
    yva_raw = gpu_split["y_eval_raw"]
    scaler_y = gpu_split["preprocessors"]["scaler_y"]

    model = DNNGP(snp_len=EXPECTED_SNPS, dropout=float(params["dropout"])).to(device)
    # PerfVAE-aligned: AdamW(base lr) + OneCycleLR(max_lr) stepped per mini-batch.
    optimizer, scheduler, actual_batch, steps_per_epoch = make_optimizer_scheduler(
        model, params, int(Xtr_device.shape[0]), max_epochs
    )
    criterion = nn.MSELoss()
    generator = _new_shuffle_generator(seed)

    best_rmse = float("inf")
    best_epoch = 1
    best_pearson = float("nan")
    best_state = None
    wait = 0
    history = []

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()

    for epoch in range(1, int(max_epochs) + 1):
        lr_used = float(optimizer.param_groups[0]["lr"])
        train_mse = train_epoch_gpu(
            model, Xtr_device, ytr_device, optimizer, scheduler, criterion, device, generator, actual_batch
        )
        pred_va_scaled = predict_scaled_gpu(model, Xva_device, device)
        pred_va_raw = scaler_y.inverse_transform(
            pred_va_scaled.reshape(-1, 1)
        ).reshape(-1)

        val_rmse = float(np.sqrt(mean_squared_error(yva_raw, pred_va_raw)))
        val_r = safe_pearson(yva_raw, pred_va_raw)
        lr_now = lr_used
        history.append({
            "epoch": epoch,
            "train_MSE_scaled": train_mse,
            "val_RMSE_original_scale": val_rmse,
            "val_Pearson_original_scale": val_r,
            "learning_rate": lr_now,
        })

        if val_rmse < best_rmse - EARLY_STOP_MIN_DELTA:
            best_rmse = val_rmse
            best_epoch = epoch
            best_pearson = val_r
            wait = 0
            # Keep best weights on device, avoiding repeated D2H/H2D transfers.
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1

        if epoch == 1 or epoch % 25 == 0 or epoch == max_epochs:
            print(
                f"      epoch={epoch:03d}/{max_epochs} "
                f"train_MSE_scaled={train_mse:.6f} "
                f"val_RMSE={val_rmse:.6f} best={best_rmse:.6f}",
                flush=True,
            )
        if wait >= int(patience):
            break

    if best_state is None:
        raise RuntimeError("DNNGP inner fold did not produce a valid best checkpoint.")

    model.load_state_dict(best_state)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    result = {
        "best_val_RMSE": float(best_rmse),
        "best_val_Pearson": float(best_pearson),
        "best_epoch": int(best_epoch),
        "stopped_epoch": int(epoch),
        "training_seconds": float(elapsed),
        "peak_gpu_memory_MiB": peak_gpu_mib(device),
        "model_seed": int(seed),
        "final_learning_rate": float(optimizer.param_groups[0]["lr"]),
        "scheduler": "OneCycleLR",
        "base_lr": BASE_LR,
        "steps_per_epoch": int(steps_per_epoch),
        "actual_batch_size": int(actual_batch),
        "parameter_count": count_parameters(model),
        "gpu_resident_training": bool(device.type == "cuda"),
        "preprocess_transfer_seconds": gpu_split["preprocess_transfer_seconds"],
    }
    del model, optimizer, scheduler, criterion, best_state, generator
    return result, history


def fit_outer_refit(Xtr_device, ytr_device, params, seed, epochs, device):
    seed_all(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = DNNGP(snp_len=EXPECTED_SNPS, dropout=float(params["dropout"])).to(device)
    # PerfVAE-aligned refit: fixed epoch budget with a fresh OneCycleLR.
    optimizer, scheduler, actual_batch, steps_per_epoch = make_optimizer_scheduler(
        model, params, int(Xtr_device.shape[0]), int(epochs)
    )
    criterion = nn.MSELoss()
    generator = _new_shuffle_generator(seed)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    final_train_mse = float("nan")

    for epoch in range(1, int(epochs) + 1):
        final_train_mse = train_epoch_gpu(
            model, Xtr_device, ytr_device, optimizer, scheduler, criterion, device, generator, actual_batch
        )
        if epoch == 1 or epoch % 25 == 0 or epoch == int(epochs):
            print(
                f"    [OUTER REFIT] epoch={epoch:03d}/{epochs} "
                f"train_MSE_scaled={final_train_mse:.6f}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    info = {
        "refit_epochs": int(epochs),
        "refit_scheduler": "OneCycleLR rebuilt for refit_epochs",
        "refit_steps_per_epoch": int(steps_per_epoch),
        "final_train_MSE_scaled": float(final_train_mse),
        "training_seconds": float(time.perf_counter() - start),
        "peak_gpu_memory_MiB": peak_gpu_mib(device),
        "model_seed": int(seed),
        "parameter_count": count_parameters(model),
        "gpu_resident_training": bool(device.type == "cuda"),
    }
    del optimizer, scheduler, criterion, generator
    return model, info


# =============================================================================
# 7. Inner search and outer-fold evaluation
# =============================================================================
def evaluate_candidates(
    task, trait, outer_fold, inner_splits, fold_dir,
    device, n_trials, max_epochs, patience,
):
    fold_dir.mkdir(parents=True, exist_ok=True)
    inner_rows, epoch_rows, candidate_rows = [], [], []
    candidates = CANDIDATES[:n_trials]

    # Preprocess the three inner splits once and keep tensors resident on GPU.
    # All five candidate configurations reuse the exact same fold-local data.
    prepared_splits = {}
    src = task["source_rows"]
    cache_t0 = time.perf_counter()
    for inner_fold in range(1, INNER_SPLITS + 1):
        split = inner_splits[inner_fold]
        Xtr_raw = np.asarray(task["X_full"][src[split["train"]]], dtype=np.float32)
        Xva_raw = np.asarray(task["X_full"][src[split["valid"]]], dtype=np.float32)
        ytr_raw = task["y"][split["train"]].astype(np.float32)
        yva_raw = task["y"][split["valid"]].astype(np.float64)

        prepared_splits[inner_fold] = prepare_gpu_split(
            Xtr_raw, Xva_raw, ytr_raw, yva_raw, device,
            label=f"{trait}/O{outer_fold:02d}/I{inner_fold}",
        )
        del Xtr_raw, Xva_raw, ytr_raw, yva_raw

    total_cache_bytes = sum(v["cache_bytes"] for v in prepared_splits.values())
    print(
        f"  [GPU CACHE READY] {trait}/O{outer_fold:02d}: "
        f"{total_cache_bytes / (1024**2):.1f} MiB across {len(prepared_splits)} inner splits; "
        f"prepare_total={time.perf_counter() - cache_t0:.2f}s",
        flush=True,
    )

    for candidate in candidates:
        print(
            f"\n  [SEARCH] {trait} O{outer_fold:02d} {candidate['candidate_id']} "
            f"max_lr={candidate['max_lr']:.2e} dropout={candidate['dropout']} wd={candidate['weight_decay']:.2e}",
            flush=True,
        )
        for inner_fold in range(1, INNER_SPLITS + 1):
            gpu_split = prepared_splits[inner_fold]
            seed = inner_model_seed(outer_fold, inner_fold)
            print(
                f"    [INNER] fold={inner_fold}/3 "
                f"train_n={len(gpu_split['y_train_scaled'])} "
                f"valid_n={len(gpu_split['y_eval_raw'])} seed={seed}",
                flush=True,
            )

            fit_result, history = fit_inner_candidate(
                gpu_split, candidate, seed, device, max_epochs, patience,
            )
            inner_row = {
                "Dataset": DATASET,
                "Model": "DNNGP",
                "Trait": trait,
                "Outer_Fold": outer_fold,
                "Candidate_ID": candidate["candidate_id"],
                "Candidate_Name": candidate["candidate_name"],
                "Inner_Fold": inner_fold,
                "Train_N": int(len(gpu_split["y_train_scaled"])),
                "Valid_N": int(len(gpu_split["y_eval_raw"])),
                "Max_LR": candidate["max_lr"],
                "Weight_Decay": candidate["weight_decay"],
                "Batch_Size": BATCH_SIZE,
                "Max_Epochs": max_epochs,
                "Early_Stop_Patience": patience,
                "Optimizer": "AdamW",
                "Loss": "MSE",
                "Scheduler": "OneCycleLR",
                "Base_LR": BASE_LR,
                "Dropout": candidate["dropout"],
                "X_Preprocessing": "SimpleImputer(most_frequent)+MinMaxScaler(-1,1), fit on inner train",
                "Y_Preprocessing": "StandardScaler, fit on inner train",
                "GPU_Data_Resident": bool(device.type == "cuda"),
                **fit_result,
            }
            inner_rows.append(inner_row)
            for h in history:
                epoch_rows.append({
                    **inner_row,
                    "Epoch": h["epoch"],
                    "Train_MSE_Scaled": h["train_MSE_scaled"],
                    "Val_RMSE_Original_Scale": h["val_RMSE_original_scale"],
                    "Val_Pearson_Original_Scale": h["val_Pearson_original_scale"],
                    "Learning_Rate_Epoch": h["learning_rate"],
                })

            csv_write(pd.DataFrame(inner_rows), fold_dir / "inner_fold_results_CHECKPOINT.csv")
            csv_write(pd.DataFrame(epoch_rows), fold_dir / "inner_epoch_history_CHECKPOINT.csv")

        c_rows = [r for r in inner_rows if r["Candidate_ID"] == candidate["candidate_id"]]
        rmses = np.asarray([r["best_val_RMSE"] for r in c_rows], dtype=np.float64)
        rs = np.asarray([r["best_val_Pearson"] for r in c_rows], dtype=np.float64)
        epochs = np.asarray([r["best_epoch"] for r in c_rows], dtype=np.int64)
        finite_rs = rs[np.isfinite(rs)]

        candidate_rows.append({
            "Dataset": DATASET,
            "Model": "DNNGP",
            "Trait": trait,
            "Outer_Fold": outer_fold,
            "Candidate_ID": candidate["candidate_id"],
            "Candidate_Name": candidate["candidate_name"],
            "Max_LR": candidate["max_lr"],
            "Weight_Decay": candidate["weight_decay"],
            "Batch_Size": BATCH_SIZE,
            "Inner_Folds_Completed": len(c_rows),
            "Inner_RMSE_Mean": float(np.mean(rmses)),
            "Inner_RMSE_SD": float(np.std(rmses, ddof=1)),
            "Inner_Pearson_Mean": float(np.mean(finite_rs)) if len(finite_rs) else float("nan"),
            "Inner_Best_Epoch_Median": int(np.median(epochs)),
            "Inner_Best_Epochs": ";".join(map(str, epochs.tolist())),
        })
        csv_write(
            pd.DataFrame(candidate_rows),
            fold_dir / "candidate_results_CHECKPOINT.csv",
        )
        print(
            f"    [CANDIDATE DONE] {candidate['candidate_id']} "
            f"mean_inner_RMSE={np.mean(rmses):.6f} "
            f"median_best_epoch={int(np.median(epochs))}",
            flush=True,
        )

    inner_df = pd.DataFrame(inner_rows)
    epoch_df = pd.DataFrame(epoch_rows)
    candidate_df = pd.DataFrame(candidate_rows).sort_values(
        ["Inner_RMSE_Mean", "Inner_Pearson_Mean"],
        ascending=[True, False],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)
    candidate_df["Selection_Rank"] = np.arange(1, len(candidate_df) + 1)

    csv_write(inner_df, fold_dir / "inner_fold_results.csv")
    csv_write(epoch_df, fold_dir / "inner_epoch_history.csv")
    csv_write(candidate_df, fold_dir / "candidate_results.csv")

    del gpu_split
    del prepared_splits
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return candidate_df, inner_df


def run_outer_fold(
    task, trait, outer_fold, out_dir, device, run_signature,
    n_trials, max_epochs, patience, save_models, no_resume,
):
    fold_dir = out_dir / f"outer_fold_{outer_fold:02d}"
    result_path = fold_dir / "best_params_and_fold_result.json"
    pred_path = fold_dir / "outer_test_predictions.csv"

    if result_path.exists() and pred_path.exists() and not no_resume:
        old = json.loads(result_path.read_text(encoding="utf-8"))
        if old.get("run_signature") != run_signature:
            raise RuntimeError(
                f"Existing {fold_dir} has a different run signature; use a new --out-root."
            )
        print(f"[RESUME] {trait}/O{outer_fold:02d} already complete.", flush=True)
        return old, pd.read_csv(pred_path)

    outer = task["outer"][outer_fold]
    inner = task["inner"][outer_fold]
    train_idx, test_idx = outer["train"], outer["test"]

    print("\n" + "=" * 108, flush=True)
    print(
        f"DNNGP P0 | Wheat2000 | {trait} | OUTER FOLD {outer_fold}/10 "
        f"| train={len(train_idx)} test={len(test_idx)}",
        flush=True,
    )
    print("=" * 108, flush=True)

    candidate_df, inner_df = evaluate_candidates(
        task, trait, outer_fold, inner, fold_dir,
        device, n_trials, max_epochs, patience,
    )
    best = candidate_df.iloc[0].to_dict()
    selected = next(
        c for c in CANDIDATES[:n_trials]
        if c["candidate_id"] == best["Candidate_ID"]
    )
    selected_inner = inner_df[
        inner_df.Candidate_ID == selected["candidate_id"]
    ].sort_values("Inner_Fold")
    best_epochs = selected_inner["best_epoch"].astype(int).to_numpy()
    refit_epochs = max(1, min(max_epochs, int(np.median(best_epochs))))

    src = task["source_rows"]
    Xtr_raw = np.asarray(task["X_full"][src[train_idx]], dtype=np.float32)
    Xte_raw = np.asarray(task["X_full"][src[test_idx]], dtype=np.float32)
    ytr_raw = task["y"][train_idx].astype(np.float32)
    yte_raw = task["y"][test_idx].astype(np.float64)

    Xtr, Xte, ytr_scaled, prep = preprocess_partition(
        Xtr_raw, Xte_raw, ytr_raw
    )
    Xtr_device = _to_device_tensor(Xtr, device)
    Xte_device = _to_device_tensor(Xte, device)
    ytr_device = _to_device_tensor(ytr_scaled, device)
    print(
        f"  [OUTER GPU CACHE] train={tuple(Xtr_device.shape)} "
        f"test={tuple(Xte_device.shape)}",
        flush=True,
    )
    del Xtr, Xte, ytr_scaled

    refit_seed = outer_refit_seed(outer_fold)
    model, refit_info = fit_outer_refit(
        Xtr_device, ytr_device, selected, refit_seed, refit_epochs, device
    )

    pred_scaled = predict_scaled_gpu(model, Xte_device, device)
    ypred = prep["scaler_y"].inverse_transform(
        pred_scaled.reshape(-1, 1)
    ).reshape(-1)
    metrics = calculate_metrics(yte_raw, ypred)

    if float(np.std(ypred)) < 1e-12:
        print(
            f"[WARN] DNNGP/{trait}/O{outer_fold:02d}: collapsed outer refit -> constant "
            f"prediction (std={float(np.std(ypred)):.3e}); Pearson recorded as 0.0 by the "
            f"degeneracy guard",
            flush=True,
        )

    sample_ids = task["sample_ids"]
    pred_df = pd.DataFrame({
        "dataset": DATASET,
        "trait": trait,
        "model": "DNNGP",
        "outer_fold": outer_fold,
        "aligned_index_0based": test_idx.astype(int),
        "source_row_index_0based": src[test_idx].astype(int),
        "sample_id": sample_ids[test_idx].astype(str),
        "observed": yte_raw.astype(float),
        "predicted": ypred.astype(float),
        "residual_pred_minus_observed": (ypred - yte_raw).astype(float),
    }).sort_values("aligned_index_0based").reset_index(drop=True)
    csv_write(pred_df, pred_path)

    result = {
        "dataset": DATASET,
        "model": "DNNGP",
        "trait": trait,
        "outer_fold": outer_fold,
        "run_signature": run_signature,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_snps": EXPECTED_SNPS,
        "dnngp_num": DNNGP_NUM,
        "input_shape": [24, DNNGP_NUM, DNNGP_NUM],
        "padded_input_length": PADDED_SNPS,
        "padded_snps": N_PAD,
        "fc1_input_dim": FC1_INPUT_DIM,
        "parameter_count": int(refit_info["parameter_count"]),
        "selected_candidate_id": selected["candidate_id"],
        "selected_candidate_name": selected["candidate_name"],
        "selected_max_lr": float(selected["max_lr"]),
        "selected_weight_decay": float(selected["weight_decay"]),
        "batch_size": BATCH_SIZE,
        "max_epochs": int(max_epochs),
        "early_stop_patience": int(patience),
        "optimizer": "AdamW",
        "base_lr": BASE_LR,
        "loss": "MSE",
        "gradient_clip": GRAD_CLIP,
        "scheduler": "OneCycleLR(max_lr=candidate max_lr) stepped per mini-batch in inner fits; rebuilt for refit_epochs in outer refit",
        "selection_metric": "mean 3-fold inner-validation RMSE in original phenotype units",
        "inner_mean_RMSE": float(best["Inner_RMSE_Mean"]),
        "inner_sd_RMSE": float(best["Inner_RMSE_SD"]),
        "inner_mean_Pearson": float(best["Inner_Pearson_Mean"]),
        "selected_inner_best_epochs": best_epochs.astype(int).tolist(),
        "final_refit_epochs": int(refit_epochs),
        "inner_model_seed_rule": "42 + 1000*outer_fold + 10*inner_fold; same seed for all candidates within an inner fold",
        "outer_refit_model_seed": int(refit_seed),
        "preprocessing": {
            "genotype": "SimpleImputer(strategy=most_frequent) then MinMaxScaler(-1,1), fitted on outer train only",
            "phenotype": "StandardScaler, fitted on outer train only",
            "evaluation": "inverse-transform predictions to original phenotype scale",
        },
        "metrics": metrics,
        "refit_info": refit_info,
    }
    json_write(result_path, result)

    if save_models:
        torch.save({
            "model_state_dict": model.state_dict(),
            "model": "DNNGP",
            "dataset": DATASET,
            "trait": trait,
            "outer_fold": outer_fold,
            "selected_candidate": selected,
            "final_refit_epochs": refit_epochs,
            "model_seed": refit_seed,
            "input_shape": [24, DNNGP_NUM, DNNGP_NUM],
            "n_snps": EXPECTED_SNPS,
            "padded_snps": N_PAD,
            "run_signature": run_signature,
        }, fold_dir / "DNNGP_best_outer_refit.pt")
        joblib.dump(prep, fold_dir / "DNNGP_outer_preprocessors.joblib", compress=3)

    print(
        f"[OUTER RESULT] DNNGP/{trait}/O{outer_fold:02d} "
        f"r={metrics['Pearson']:.4f}, RMSE={metrics['RMSE']:.6f}, "
        f"nRMSE={metrics['nRMSE']:.5f}",
        flush=True,
    )

    del model, Xtr_raw, Xte_raw, prep
    del Xtr_device, Xte_device, ytr_device
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return result, pred_df


# =============================================================================
# 8. Summaries and trait runner
# =============================================================================
def summarize_trait(
    trait: str,
    out_dir: Path,
    results: list[dict],
    pred_df: pd.DataFrame,
    complete: bool,
) -> dict:
    fold_rows = []
    for r in results:
        fold_rows.append(
            {
                k: v for k, v in r.items()
                if k not in {"metrics", "refit_info", "preprocessing"}
            }
            | r["metrics"]
            | {
                "refit_training_seconds": r["refit_info"]["training_seconds"],
                "peak_gpu_memory_MiB": r["refit_info"]["peak_gpu_memory_MiB"],
            }
        )

    fold_df = (
        pd.DataFrame(fold_rows).sort_values("outer_fold")
        if fold_rows else pd.DataFrame()
    )
    csv_write(
        fold_df,
        out_dir / ("fold_results.csv" if complete else "fold_results_PARTIAL.csv"),
    )

    if len(pred_df):
        pred_df = pred_df.sort_values("aligned_index_0based").reset_index(drop=True)
    csv_write(
        pred_df,
        out_dir / ("oof_predictions.csv" if complete else "oof_predictions_PARTIAL.csv"),
    )

    summary = {
        "Dataset": DATASET,
        "Model": "DNNGP",
        "Trait": trait,
        "N": int(pred_df.sample_id.nunique()) if len(pred_df) else 0,
        "SNPs": EXPECTED_SNPS,
        "DNNGP_Num": DNNGP_NUM,
        "Padded_SNPs": N_PAD,
        "FC1_Input_Dim": FC1_INPUT_DIM,
        "Outer_Folds_Completed": len(fold_df),
        "Outer_Folds_Expected": OUTER_SPLITS,
        "Complete_10Fold_Result": bool(complete),
        "Batch_Size": BATCH_SIZE,
        "Max_Epochs": int(fold_df.max_epochs.iloc[0]) if len(fold_df) else MAX_EPOCHS,
        "Early_Stop_Patience": int(fold_df.early_stop_patience.iloc[0]) if len(fold_df) else EARLY_STOP_PATIENCE,
        "Optimizer": "Adam",
        "Loss": "MSE",
        "Scheduler": "none",
        "X_Preprocessing": "SimpleImputer(most_frequent)+MinMaxScaler(-1,1), training partition only",
        "Y_Preprocessing": "StandardScaler, training partition only; inverse-transform before metrics",
        "Selection": "minimum mean 3-fold inner-validation RMSE in original phenotype units",
    }
    for metric in METRICS:
        summary[f"{metric}_Mean"] = (
            float(fold_df[metric].mean()) if len(fold_df) else float("nan")
        )
        summary[f"{metric}_SD"] = (
            float(fold_df[metric].std(ddof=1)) if len(fold_df) > 1 else float("nan")
        )

    if len(pred_df):
        pooled = calculate_metrics(
            pred_df.observed.to_numpy(),
            pred_df.predicted.to_numpy(),
        )
        for metric, value in pooled.items():
            summary[f"OOF_{metric}"] = float(value)

    json_write(out_dir / "summary.json", summary)
    csv_write(
        pd.DataFrame([summary]),
        out_dir / ("summary.csv" if complete else "summary_PARTIAL.csv"),
    )
    return summary


def run_trait(task, trait, out_root, device, args):
    trait_dir = out_root / "DNNGP" / DATASET / trait
    trait_dir.mkdir(parents=True, exist_ok=True)
    cfg = task["config"]
    candidates = CANDIDATES[:args.n_trials]

    protocol = {
        "dataset": DATASET,
        "model": "DNNGP",
        "trait": trait,
        "source_architecture": "DNNGP_Wheat2000_6Traits_10Fold_PerfVAE_YProcessing.py",
        "p0_script_sha256": sha256_file(Path(__file__).resolve()),
        "seed": SEED,
        "outer_cv": {
            "method": "shared immutable manifest",
            "n_splits": OUTER_SPLITS,
            "shuffle": True,
            "seed": SEED,
        },
        "inner_cv": {
            "method": "shared immutable manifest",
            "n_splits": INNER_SPLITS,
            "within": "corresponding outer-training partition",
        },
        "candidate_budget": f"{args.n_trials} candidates x 3 inner folds per outer fold",
        "candidate_configurations": candidates,
        "fixed_settings": {
            "batch_size": BATCH_SIZE,
            "max_epochs": args.max_epochs,
            "optimizer": "Adam",
            "loss": "MSE",
            "scheduler": "none",
            "early_stopping_monitor": "inner-validation RMSE on original phenotype scale",
            "early_stopping_patience": args.patience,
            "early_stopping_min_delta": EARLY_STOP_MIN_DELTA,
        },
        "architecture": {
            "snp_input_dim": EXPECTED_SNPS,
            "num": DNNGP_NUM,
            "reshape": f"[N,{EXPECTED_SNPS}] -> right-zero-pad {N_PAD} -> [N,24,{DNNGP_NUM},{DNNGP_NUM}]",
            "conv1": "Conv2d(24,64,kernel_size=3,stride=1,padding=1)",
            "dropout1": 0.1,
            "batch_norm1": "BatchNorm2d(64), used after dropout1",
            "conv2": "Conv2d(64,64,kernel_size=3,stride=1,padding=1)",
            "dropout2": 0.1,
            "batch_norm2": "BatchNorm2d(64), defined but unused in forward (source-compatible)",
            "conv3": "Conv2d(64,64,kernel_size=3,stride=1,padding=1)",
            "flatten_dim": FC1_INPUT_DIM,
            "fc1": f"Linear({FC1_INPUT_DIM},64)+ReLU",
            "fc2": "Linear(64,1), linear output without final ReLU",
            "parameter_count": count_parameters(DNNGP(EXPECTED_SNPS)),
        },
        "preprocessing": {
            "genotype": "SimpleImputer(strategy=most_frequent) then MinMaxScaler(-1,1)",
            "phenotype": "StandardScaler",
            "fit_scope": "current inner-training or outer-training partition only",
            "validation_test": "transform only; never fit preprocessing on validation/test",
            "metric_scale": "original phenotype units after inverse transformation",
        },
        "selection_rule": (
            "minimum mean inner-validation RMSE in original phenotype units; "
            "mean Pearson is recorded and only breaks an exact RMSE tie"
        ),
        "final_refit_rule": "median best_epoch across the selected candidate's three inner folds",
        "model_seed_rules": {
            "inner": "42 + 1000*outer_fold + 10*inner_fold; same seed for all candidates in each inner fold",
            "outer_refit": "42 + outer_fold",
        },
        "manifest_identity": {
            "sample_order_sha256": cfg.get("sample_order_sha256"),
            "marker_order_sha256": cfg.get("marker_order_sha256"),
            "genotype_source_sha256": cfg.get("genotype_source_sha256"),
            "phenotype_source_sha256": cfg.get("phenotype_source_sha256"),
        },
        "execution": {
            "implementation": "GPU-resident tensor training",
            "preprocessing_fit": "CPU, fold-local and leakage-safe",
            "inner_split_preprocessing": "once per inner split; reused across all candidates",
            "train_validation_tensor_residency": str(device),
            "batch_sampling": "DataLoader-compatible RandomSampler order and RNG stream",
            "batch_size": BATCH_SIZE,
            "precision": "FP32",
            "amp": False,
            "tf32": False,
            "channels_last": False,
            "per_batch_cpu_gpu_transfer": False,
            "validation_prediction_transfer": "one concatenated prediction transfer per epoch",
        },
        "software": package_versions(device),
    }

    signature = sha256_json(protocol)
    protocol["run_signature"] = signature
    meta_path = trait_dir / "run_protocol.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old.get("run_signature") != signature:
            raise RuntimeError(
                f"Existing {meta_path} has a different protocol signature; use a new --out-root."
            )
    else:
        json_write(meta_path, protocol)

    csv_write(pd.DataFrame(candidates), trait_dir / "candidate_configurations.csv")
    csv_write(pd.read_csv(task["paths"]["outer"]), trait_dir / "SharedManifest_OuterFolds.csv")
    csv_write(pd.read_csv(task["paths"]["inner"]), trait_dir / "SharedManifest_InnerFolds.csv")

    for outer_fold in range(1, args.max_outer_folds + 1):
        run_outer_fold(
            task, trait, outer_fold, trait_dir, device, signature,
            args.n_trials, args.max_epochs, args.patience,
            not args.no_save_models, args.no_resume,
        )

        completed_results, pred_frames = [], []
        for of in range(1, OUTER_SPLITS + 1):
            rp = trait_dir / f"outer_fold_{of:02d}" / "best_params_and_fold_result.json"
            pp = trait_dir / f"outer_fold_{of:02d}" / "outer_test_predictions.csv"
            if rp.is_file() and pp.is_file():
                rr = json.loads(rp.read_text(encoding="utf-8"))
                if rr.get("run_signature") != signature:
                    raise RuntimeError(f"{rp}: run signature mismatch.")
                completed_results.append(rr)
                pred_frames.append(pd.read_csv(pp))

        completed_results.sort(key=lambda z: int(z["outer_fold"]))
        pred_all = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
        complete = (
            len(completed_results) == OUTER_SPLITS
            and {int(x["outer_fold"]) for x in completed_results} == set(range(1, OUTER_SPLITS + 1))
        )
        summarize_trait(trait, trait_dir, completed_results, pred_all, complete)

    completed_results, pred_frames = [], []
    for of in range(1, OUTER_SPLITS + 1):
        rp = trait_dir / f"outer_fold_{of:02d}" / "best_params_and_fold_result.json"
        pp = trait_dir / f"outer_fold_{of:02d}" / "outer_test_predictions.csv"
        if rp.is_file() and pp.is_file():
            rr = json.loads(rp.read_text(encoding="utf-8"))
            if rr.get("run_signature") != signature:
                raise RuntimeError(f"{rp}: run signature mismatch.")
            completed_results.append(rr)
            pred_frames.append(pd.read_csv(pp))

    completed_results.sort(key=lambda z: int(z["outer_fold"]))
    pred_all = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    complete = (
        len(completed_results) == OUTER_SPLITS
        and {int(x["outer_fold"]) for x in completed_results} == set(range(1, OUTER_SPLITS + 1))
    )
    summary = summarize_trait(trait, trait_dir, completed_results, pred_all, complete)

    if complete:
        print(
            f"[SUMMARY] DNNGP/{trait}: r={summary['Pearson_Mean']:.4f}±{summary['Pearson_SD']:.4f}; "
            f"RMSE={summary['RMSE_Mean']:.6f}±{summary['RMSE_SD']:.6f}",
            flush=True,
        )
    else:
        print(
            f"[INCOMPLETE] DNNGP/{trait}: {len(completed_results)}/10 outer folds complete.",
            flush=True,
        )
    return summary


# =============================================================================
# 9. CLI and main
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--manifest-root", required=True,
        help="Exact complete six-trait Wheat2000 manifest created by PerfVAE P0.",
    )
    p.add_argument("--out-root", default="results_dnngp_wheat2000_p0")
    p.add_argument("--traits", nargs="+", choices=TRAITS, default=TRAITS)
    p.add_argument(
        "--n-trials", type=int, default=5, choices=[1, 5],
        help="1 only for smoke test; formal P0 uses all five candidates.",
    )
    p.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    p.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE)
    p.add_argument("--max-outer-folds", type=int, default=OUTER_SPLITS)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--no-save-models", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    manifest_root = Path(args.manifest_root).expanduser().resolve()
    out_root = Path(args.out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    validate_shared_manifest_root(manifest_root)

    if not 1 <= args.max_outer_folds <= OUTER_SPLITS:
        raise ValueError("--max-outer-folds must be 1..10.")
    if args.max_epochs < 1 or args.patience < 1:
        raise ValueError("--max-epochs and --patience must be positive.")
    if not set(args.traits).issubset(set(TRAITS)):
        raise ValueError(f"Traits must be selected from {TRAITS}.")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    print("=" * 112, flush=True)
    print("EAAI P0 | DNNGP | Wheat2000 | six-trait shared Nested CV", flush=True)
    print("=" * 112, flush=True)
    print(f"Manifest root : {manifest_root}", flush=True)
    print(f"Output root   : {out_root}", flush=True)
    print(f"Traits        : {args.traits}", flush=True)
    print(f"Input SNPs    : {EXPECTED_SNPS}", flush=True)
    print(f"CNN input     : [N,24,{DNNGP_NUM},{DNNGP_NUM}] (right-pad={N_PAD})", flush=True)
    print(f"FC1 input     : {FC1_INPUT_DIM}", flush=True)
    print(f"Parameters    : {count_parameters(DNNGP(EXPECTED_SNPS)):,}", flush=True)
    print(
        f"Search budget : {args.n_trials} candidates x {INNER_SPLITS} inner folds "
        f"x {args.max_outer_folds} outer folds per trait",
        flush=True,
    )
    print(
        f"Batch/Epoch   : {BATCH_SIZE}/{args.max_epochs}; patience={args.patience}",
        flush=True,
    )
    print("Optimizer     : Adam; loss=MSE; scheduler=none", flush=True)
    print("Execution     : GPU-resident tensors; FP32; no AMP/TF32", flush=True)
    print("Preprocessing : imputer + MinMax(-1,1) for X; StandardScaler for y; train-fold fit only", flush=True)
    print(f"Candidates    : {json.dumps(CANDIDATES[:args.n_trials], ensure_ascii=False)}", flush=True)
    print(f"Device        : {device}", flush=True)
    print(f"Software      : {json.dumps(package_versions(device), ensure_ascii=False)}", flush=True)

    summaries = []
    for trait in args.traits:
        print("\n" + "#" * 112, flush=True)
        print(f"START {trait}", flush=True)
        task = load_task(manifest_root, trait)
        print(
            f"[MANIFEST OK] {trait}: N={len(task['y'])}, SNPs={task['X_full'].shape[1]}, "
            f"sample_order_sha256={task['config']['sample_order_sha256']}",
            flush=True,
        )
        summaries.append(run_trait(task, trait, out_root, device, args))
        del task
        gc.collect()

    combined = pd.DataFrame(summaries)
    formal = (
        set(args.traits) == set(TRAITS)
        and len(args.traits) == len(TRAITS)
        and args.n_trials == 5
        and args.max_epochs == MAX_EPOCHS
        and args.patience == EARLY_STOP_PATIENCE
        and args.max_outer_folds == OUTER_SPLITS
    )
    combined_path = out_root / (
        "DNNGP_Wheat2000_6Traits_Summary.csv"
        if formal else "DNNGP_Wheat2000_6Traits_Summary_PARTIAL.csv"
    )
    csv_write(combined, combined_path)

    run_summary = {
        "dataset": DATASET,
        "model": "DNNGP",
        "traits": args.traits,
        "outer_cv": "shared manifest 10-fold; seed=42",
        "inner_cv": "shared manifest 3-fold",
        "candidate_budget": (
            f"{args.n_trials} candidates x 3 inner folds x "
            f"{args.max_outer_folds} outer folds per trait"
        ),
        "candidate_configurations": CANDIDATES[:args.n_trials],
        "total_inner_model_fits_requested": (
            args.n_trials * INNER_SPLITS * args.max_outer_folds * len(args.traits)
        ),
        "total_outer_refits_requested": args.max_outer_folds * len(args.traits),
        "batch_size": BATCH_SIZE,
        "max_epochs": args.max_epochs,
        "early_stopping_patience": args.patience,
        "optimizer": "AdamW",
        "base_lr": BASE_LR,
        "loss": "MSE",
        "gradient_clip": GRAD_CLIP,
        "scheduler": "OneCycleLR(max_lr=candidate max_lr) stepped per mini-batch in inner fits; rebuilt for refit_epochs in outer refit",
        "architecture": {
            "input_shape": [24, DNNGP_NUM, DNNGP_NUM],
            "padded_snps": N_PAD,
            "fc1_input_dim": FC1_INPUT_DIM,
            "parameter_count": count_parameters(DNNGP(EXPECTED_SNPS)),
        },
        "preprocessing": (
            "SimpleImputer(most_frequent)+MinMaxScaler(-1,1) for genotype; "
            "StandardScaler for phenotype; each fit on current training partition only"
        ),
        "selection": (
            "minimum mean inner-validation RMSE in original phenotype units; "
            "outer refit epoch=median selected inner best epochs"
        ),
        "formal_run": formal,
        "manifest_root": str(manifest_root),
        "software": package_versions(device),
    }
    json_write(out_root / "DNNGP_Wheat2000_P0_RunProtocol.json", run_summary)

    if not formal:
        print(
            "[WARNING] Smoke/debug settings used; do not report these as final benchmark results.",
            flush=True,
        )
    print(f"[FINISHED] DNNGP Wheat2000 P0. Summary: {combined_path}", flush=True)


if __name__ == "__main__":
    main()
