#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cropformer P0 nested-CV tuning and re-evaluation for Wheat2000 (six traits).

GPU-resident implementation and PerfVAE-aligned P0 protocol:
- Read the immutable shared Wheat2000 manifest created by PerfVAE P0.
- Fit most-frequent imputation + MinMaxScaler(-1,1) on each training partition.
- Fit a phenotype StandardScaler on the same training partition only.
- Transfer each processed inner train/validation split to GPU exactly once.
- Reuse the three GPU-resident inner splits across all five candidates.
- Use the shared batch size (64), epoch cap (150), patience (20), and
  min_delta (1e-5) specified by the PerfVAE P0 protocol.
- Select by mean inner-validation RMSE on the original phenotype scale; mean
  Pearson is used only to break an exact RMSE tie (1e-12 tolerance).
- Refit the selected candidate on all outer-training samples for the median
  best epoch across its three inner folds.
- Evaluate the held-out outer test fold once.

Source architecture:
- Based on the supplied Cropformer_Wheat2000_6Traits_10Fold_NestedCV_FairComparison.py
  and the P0 adaptation Cropformer_Wheat599_P0_NestedCV.py.
- Conv1d(1,1,kernel=3,stride=1,padding=1).
- Q/K/V: Linear(input_dim,64), applied to [B,1,input_dim].
- Attention scores: [B,1,1]. The supplied source does not split Q/K/V into
  separate heads, so softmax is over a sequence length of one. This source
  behavior is intentionally preserved; do not describe it as conventional
  multi-head self-attention without qualification.
- Dense: Linear(64,input_dim), dropout, residual + LayerNorm(input_dim),
  ReLU, Linear(input_dim,1).

Wheat2000 preprocessing (aligned with PerfVAE P0):
- All 33,709 SNPs are retained; no padding or truncation is applied.
- Missing genotype values are imputed by most-frequent imputation fitted on
  the current training partition only; observed -1 genotype codes are retained.
- MinMaxScaler(feature_range=(-1,1)) is fitted on the imputed training partition.
- Phenotype StandardScaler is fitted on the current training partition only.
- Validation/test data are transformed only; no preprocessing is fitted on them.
- Validation RMSE and all reported test metrics are calculated after inverse
  transformation to the original phenotype scale.

P0 protocol:
- Six traits: TKW, TESTW, LENGTH, WIDTH, HARD, PROT.
- Outer CV: 10 folds, seed=42, read from the shared manifest.
- Inner CV: 3 folds within each outer-training partition, read from manifest.
- Five distinct, predeclared Cropformer candidates; the ineffective head-count
  variation in the original candidate list is removed (heads fixed at 8).
- Batch size=64; max 150 epochs; early-stopping patience=20; min_delta=1e-5.
- AdamW(base lr=1e-5) + OneCycleLR(max_lr=candidate) + MSE + gradient clipping=1.0;
  one shared P01-P05 candidate grid. The outer refit rebuilds a fresh OneCycleLR
  over the median best inner epoch, matching PerfVAE P0.
- Select minimum mean inner-validation RMSE in original phenotype units; mean
  Pearson is used only as an exact-RMSE-tie breaker (tolerance 1e-12).
- Outer refit epochs = median best epoch of the selected candidate's 3 inner fits.

Formal run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 nohup \
  python -u Cropformer_Wheat2000_P0_NestedCV_GPU_Optimized_Fair.py \
    --manifest-root /root/autodl-tmp/seed/results_wheat2000_p0_nestedcv10/manifest \
    --out-root /root/autodl-tmp/seed/results_cropformer_wheat2000_p0_GPUOPT_FAIR \
    --traits TKW TESTW LENGTH WIDTH HARD PROT \
    --n-trials 5 --max-epochs 150 --patience 20 \
    --max-outer-folds 10 --device cuda \
    > cropformer_wheat2000_p0_GPUOPT_FAIR.log 2>&1 &

Smoke test (debug only; NOT paper results):
  python Cropformer_Wheat2000_P0_NestedCV_GPU_Optimized_Fair.py \
    --manifest-root /path/to/results_wheat2000_p0_nestedcv10/manifest \
    --out-root /path/to/results_cropformer_wheat2000_p0_GPUOPT_FAIR_SMOKE \
    --traits TKW --n-trials 1 --max-outer-folds 1 \
    --max-epochs 3 --patience 2 --device cuda
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim

warnings.filterwarnings("ignore")


# =============================================================================
# 1. Frozen Wheat2000 P0 protocol and candidate space
# =============================================================================
DATASET = "Wheat2000"
MODEL_NAME = "Cropformer"
TRAITS = ["TKW", "TESTW", "LENGTH", "WIDTH", "HARD", "PROT"]

SEED = 42
OUTER_SPLITS = 10
INNER_SPLITS = 3
EXPECTED_N = 2000
EXPECTED_SNPS = 33709

# Source Wheat2000 Cropformer training settings retained in the P0 adaptation.
HIDDEN_DIM = 64
OUTPUT_DIM = 1
KERNEL_SIZE = 3
HIDDEN_DROPOUT = 0.5
# Shared P0 training budget from PerfVAE_Wheat2000_P0_NestedCV.py.
BATCH_SIZE = 64
MAX_EPOCHS = 150
EARLY_STOP_PATIENCE = 20
EARLY_STOP_MIN_DELTA = 1e-5
BASE_LR = 1e-5  # AdamW base lr, identical to the PerfVAE P0 protocol.
GRAD_CLIP = 1.0
PREDICT_BATCH_SIZE = 128

# Original preprocessing threshold. Wheat2000 has 33,709 SNPs (>10,000),
# therefore the original source keeps all SNPs and performs no padding.
SOURCE_PAD_THRESHOLD = 10000

# Shared PerfVAE P0 candidate grid: (OneCycleLR max_lr, dropout, AdamW weight_decay).
# The candidate "dropout" is wired to the Cropformer attention-probability
# dropout, which is the only dropout the source architecture exposes.
# Head count stays fixed at 8 because the source attention scores have shape
# [B,1,1] (sequence length one), so head count is not a real tunable dimension.
CANDIDATES = [
    {
        "candidate_id": "P01",
        "candidate_name": "historical_baseline",
        "num_attention_heads": 8,  # fixed: source attention has sequence length one
        "attention_dropout": 0.4,
        "max_lr": 5e-4,
        "weight_decay": 1e-5,
    },
    {
        "candidate_id": "P02",
        "candidate_name": "lower_lr_lower_dropout",
        "num_attention_heads": 8,
        "attention_dropout": 0.3,
        "max_lr": 3e-4,
        "weight_decay": 1e-5,
    },
    {
        "candidate_id": "P03",
        "candidate_name": "lower_lr_higher_dropout",
        "num_attention_heads": 8,
        "attention_dropout": 0.5,
        "max_lr": 3e-4,
        "weight_decay": 1e-5,
    },
    {
        "candidate_id": "P04",
        "candidate_name": "low_lr_no_weight_decay",
        "num_attention_heads": 8,
        "attention_dropout": 0.4,
        "max_lr": 1e-4,
        "weight_decay": 0.0,
    },
    {
        "candidate_id": "P05",
        "candidate_name": "baseline_lr_higher_weight_decay",
        "num_attention_heads": 8,
        "attention_dropout": 0.4,
        "max_lr": 5e-4,
        "weight_decay": 1e-4,
    },
]

METRICS = ["Pearson", "R2", "MSE", "RMSE", "MAE", "Bias", "nRMSE"]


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
# 3. Source-faithful Cropformer architecture for 33,709 SNPs
# =============================================================================
class CropformerSelfAttention(nn.Module):
    """
    Cropformer implementation following the supplied Wheat2000 model.py.

    Tensor flow:
      x: [B,D]
      Conv1d: [B,1,D]
      Q/K/V Linear(D,64): [B,1,64]
      QK^T: [B,1,1] -> softmax over a single sequence position
      context: [B,1,64]
      Dense(64,D) -> dropout -> residual + LayerNorm(D)
      ReLU -> Linear(D,1)

    The source does not reshape Q/K/V into separate heads. The
    num_attention_heads value only determines sqrt(hidden_dim / heads).
    This source behavior is preserved intentionally.
    """

    def __init__(
        self,
        num_attention_heads: int,
        input_size: int = EXPECTED_SNPS,
        hidden_size: int = HIDDEN_DIM,
        output_dim: int = OUTPUT_DIM,
        kernel_size: int = KERNEL_SIZE,
        hidden_dropout_prob: float = HIDDEN_DROPOUT,
        attention_probs_dropout_prob: float = 0.5,
    ):
        super().__init__()
        if hidden_size % int(num_attention_heads) != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")

        self.input_size = int(input_size)
        self.num_attention_heads = int(num_attention_heads)
        self.attention_head_size = int(hidden_size / num_attention_heads)

        self.query = nn.Linear(self.input_size, int(hidden_size))
        self.key = nn.Linear(self.input_size, int(hidden_size))
        self.value = nn.Linear(self.input_size, int(hidden_size))
        self.attn_dropout = nn.Dropout(float(attention_probs_dropout_prob))
        self.out_dropout = nn.Dropout(float(hidden_dropout_prob))
        self.dense = nn.Linear(int(hidden_size), self.input_size)
        self.layer_norm = nn.LayerNorm(self.input_size, eps=1e-12)
        self.relu = nn.ReLU()
        self.out = nn.Linear(self.input_size, int(output_dim))
        self.cnn = nn.Conv1d(
            1, 1, int(kernel_size), stride=1, padding=int(kernel_size) // 2
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(
                f"Cropformer expects [B,D] input; received {tuple(x.shape)}"
            )
        if int(x.shape[1]) != self.input_size:
            raise ValueError(
                f"Cropformer expects {self.input_size} input columns; "
                f"received {int(x.shape[1])}"
            )

        cnn_hidden = self.cnn(x.view(x.size(0), 1, -1))
        q = self.query(cnn_hidden)
        k = self.key(cnn_hidden)
        v = self.value(cnn_hidden)

        scores = torch.matmul(q, k.transpose(-1, -2))
        scores = scores / math.sqrt(self.attention_head_size)
        probs = torch.softmax(scores, dim=-1)
        probs = self.attn_dropout(probs)

        context = torch.matmul(probs, v)
        hidden = self.dense(context)
        hidden = self.out_dropout(hidden)
        hidden = self.layer_norm(hidden + cnn_hidden)
        return self.out(self.relu(hidden.view(hidden.size(0), -1)))


def prepare_cropformer_matrix(X: np.ndarray) -> np.ndarray:
    """
    Match the supplied Wheat2000 Cropformer preprocessing:
    zero-pad only when SNP count < 10,000; retain all columns when >= 10,000.
    For the current Wheat2000 panel, 33,709 SNPs are retained unchanged.
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"Cropformer expects [N,SNP], got {X.shape}.")
    if X.shape[1] < SOURCE_PAD_THRESHOLD:
        X = np.pad(
            X,
            ((0, 0), (0, SOURCE_PAD_THRESHOLD - X.shape[1])),
            mode="constant",
            constant_values=0.0,
        )
    return np.ascontiguousarray(X, dtype=np.float32)


def fit_genotype_imputer(X_train_raw: np.ndarray):
    """Fit the same fold-local most-frequent imputer used by PerfVAE P0."""
    try:
        return SimpleImputer(strategy="most_frequent", keep_empty_features=True).fit(
            X_train_raw
        )
    except TypeError:  # compatibility with older scikit-learn releases
        if np.isnan(X_train_raw).all(axis=0).any():
            raise ValueError(
                "All-missing SNP columns detected; upgrade scikit-learn to use "
                "keep_empty_features=True without changing marker dimensionality."
            )
        return SimpleImputer(strategy="most_frequent").fit(X_train_raw)


def preprocess_partition(
    X_train_raw: np.ndarray,
    X_eval_raw: np.ndarray,
    y_train_raw: np.ndarray,
    y_eval_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any, MinMaxScaler, StandardScaler]:
    """Fit all preprocessing on train only; return scaled X/y and fitted objects."""
    X_train_raw = np.asarray(X_train_raw, dtype=np.float32)
    X_eval_raw = np.asarray(X_eval_raw, dtype=np.float32)
    y_train_raw = np.asarray(y_train_raw, dtype=np.float32).reshape(-1, 1)
    y_eval_raw = np.asarray(y_eval_raw, dtype=np.float32).reshape(-1, 1)

    if X_train_raw.ndim != 2 or X_eval_raw.ndim != 2:
        raise ValueError("Cropformer genotype arrays must be two-dimensional.")
    if X_train_raw.shape[1] != EXPECTED_SNPS or X_eval_raw.shape[1] != EXPECTED_SNPS:
        raise ValueError(
            f"Wheat2000 Cropformer requires all {EXPECTED_SNPS:,} SNPs; "
            f"got train={X_train_raw.shape}, eval={X_eval_raw.shape}."
        )
    if np.isinf(X_train_raw).any() or np.isinf(X_eval_raw).any():
        raise ValueError("Genotype matrix contains +/-Inf; only NaN missing values are imputable.")
    if not np.isfinite(y_train_raw).all() or not np.isfinite(y_eval_raw).all():
        raise ValueError("Phenotype contains NaN/Inf.")

    Xtr_pad = prepare_cropformer_matrix(X_train_raw)
    Xev_pad = prepare_cropformer_matrix(X_eval_raw)
    imputer = fit_genotype_imputer(Xtr_pad)
    Xtr_imp = imputer.transform(Xtr_pad).astype(np.float32, copy=False)
    Xev_imp = imputer.transform(Xev_pad).astype(np.float32, copy=False)
    if Xtr_imp.shape[1] != EXPECTED_SNPS or Xev_imp.shape[1] != EXPECTED_SNPS:
        raise RuntimeError("Genotype imputation changed the expected SNP dimension.")

    x_scaler = MinMaxScaler(feature_range=(-1, 1)).fit(Xtr_imp)
    Xtr = x_scaler.transform(Xtr_imp).astype(np.float32, copy=False)
    Xev = x_scaler.transform(Xev_imp).astype(np.float32, copy=False)

    y_scaler = StandardScaler().fit(y_train_raw)
    ytr = y_scaler.transform(y_train_raw).astype(np.float32, copy=False)
    yev = y_scaler.transform(y_eval_raw).astype(np.float32, copy=False)

    return (
        np.ascontiguousarray(Xtr, dtype=np.float32),
        np.ascontiguousarray(Xev, dtype=np.float32),
        np.ascontiguousarray(ytr, dtype=np.float32),
        np.ascontiguousarray(yev, dtype=np.float32),
        imputer,
        x_scaler,
        y_scaler,
    )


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
        raise RuntimeError(
            f"Manifest dataset must be {DATASET}; got {summary.get('dataset')!r}."
        )
    if int(summary.get("seed", -1)) != SEED:
        raise RuntimeError("Wheat2000 manifest split seed must be 42.")
    if int(summary.get("outer_splits", -1)) != OUTER_SPLITS:
        raise RuntimeError("Wheat2000 manifest must contain 10 outer folds.")
    if int(summary.get("inner_splits", -1)) != INNER_SPLITS:
        raise RuntimeError("Wheat2000 manifest must contain 3 inner folds.")
    if summary.get("traits") != TRAITS:
        raise RuntimeError(
            f"Expected six-trait manifest {TRAITS}; got {summary.get('traits')!r}."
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
            raise FileNotFoundError(f"Missing manifest task config: {cfg_path}")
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
            if not np.isfinite(X_check).all():
                raise RuntimeError(
                    f"{trait}: Cropformer source expects complete genotype data; "
                    "X_raw contains NaN/Inf."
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
            raise RuntimeError(f"{trait}: phenotype must contain {EXPECTED_N} finite values.")
        if not np.array_equal(rows, np.arange(EXPECTED_N, dtype=np.int64)):
            raise RuntimeError(f"{trait}: source rows must be exactly 0..1999.")
        if len(samples) != EXPECTED_N:
            raise RuntimeError(f"{trait}: sample manifest must contain {EXPECTED_N} rows.")
        if not np.array_equal(
            samples["aligned_index_0based"].to_numpy(dtype=np.int64),
            np.arange(EXPECTED_N, dtype=np.int64),
        ):
            raise RuntimeError(f"{trait}: invalid aligned sample indices.")
        if not np.array_equal(
            samples["source_row_index_0based"].to_numpy(dtype=np.int64), rows
        ):
            raise RuntimeError(f"{trait}: sample source rows disagree with source_row_indices.npy.")

        sample_ids = samples["sample_id"].astype(str).to_numpy()
        expected_sample_ids = np.asarray(
            [f"Wheat2000_row_{i:05d}" for i in range(EXPECTED_N)], dtype=str
        )
        if not np.array_equal(sample_ids, expected_sample_ids):
            raise RuntimeError(f"{trait}: sample IDs differ from shared Wheat2000 source-row order.")
        if len(set(sample_ids.tolist())) != EXPECTED_N:
            raise RuntimeError(f"{trait}: duplicate sample IDs.")
        sample_hash = sha256_strings(sample_ids)
        if sample_hash != cfg.get("sample_order_sha256"):
            raise RuntimeError(f"{trait}: sample-order SHA256 mismatch.")
        if not np.allclose(
            y.astype(np.float64),
            samples["phenotype"].to_numpy(dtype=np.float64),
            rtol=1e-6,
            atol=1e-7,
        ):
            raise RuntimeError(f"{trait}: y.npy and sample_manifest phenotype differ.")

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
                raise RuntimeError(f"{trait}: sample order differs from other traits.")
            if cfg.get("marker_order_sha256") != reference_marker_hash:
                raise RuntimeError(f"{trait}: marker order differs from other traits.")
            if cfg.get("genotype_source_sha256") != reference_genotype_hash:
                raise RuntimeError(f"{trait}: genotype source hash differs from other traits.")
            if outer_sig != reference_outer_sig or inner_sig != reference_inner_sig:
                raise RuntimeError(f"{trait}: CV folds differ from other traits.")

    print(
        "[MANIFEST VALIDATED] Wheat2000: six traits, 2,000 samples, 33,709 SNPs; "
        "shared outer-10/inner-3 fold membership.",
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

    if X_full.shape != (EXPECTED_N, EXPECTED_SNPS) or y.shape != (EXPECTED_N,):
        raise RuntimeError(
            f"{trait}: expected X=(2000,33709), y=(2000,), got {X_full.shape}, {y.shape}."
        )
    if not np.isfinite(y).all():
        raise RuntimeError(f"{trait}: phenotype contains NaN/Inf.")
    if not np.array_equal(source_rows, np.arange(EXPECTED_N, dtype=np.int64)):
        raise RuntimeError(f"{trait}: source rows are not exactly 0..1999.")

    sample_ids = sample_df["sample_id"].astype(str).to_numpy()
    if sha256_strings(sample_ids) != cfg.get("sample_order_sha256"):
        raise RuntimeError(f"{trait}: sample-order hash mismatch.")
    if not np.allclose(
        y.astype(np.float64),
        sample_df["phenotype"].to_numpy(dtype=np.float64),
        rtol=1e-6,
        atol=1e-7,
    ):
        raise RuntimeError(f"{trait}: y.npy disagrees with sample_manifest.csv.")

    n = len(y)
    outer_map, inner_map, test_seen = {}, {}, []

    if set(outer_df["outer_fold"].astype(int).unique()) != set(range(1, OUTER_SPLITS + 1)):
        raise RuntimeError(f"{trait}: outer manifest must contain folds 1..10.")
    if set(inner_df["outer_fold"].astype(int).unique()) != set(range(1, OUTER_SPLITS + 1)):
        raise RuntimeError(f"{trait}: inner manifest must contain all outer folds.")

    for of in range(1, OUTER_SPLITS + 1):
        odf = outer_df[outer_df.outer_fold.astype(int) == of]
        tr = odf.loc[
            odf["set"].astype(str).str.lower() == "train",
            "aligned_index_0based",
        ].to_numpy(dtype=np.int64)
        te = odf.loc[
            odf["set"].astype(str).str.lower() == "test",
            "aligned_index_0based",
        ].to_numpy(dtype=np.int64)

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
            itr = fdf.loc[
                fdf["set"].astype(str).str.lower() == "train",
                "aligned_index_0based",
            ].to_numpy(dtype=np.int64)
            iva = fdf.loc[
                fdf["set"].astype(str).str.lower().isin(["valid", "validation", "val"]),
                "aligned_index_0based",
            ].to_numpy(dtype=np.int64)

            validate_partition(itr, n, f"{trait}/outer{of}/inner{inf}/train")
            validate_partition(iva, n, f"{trait}/outer{of}/inner{inf}/valid")
            if set(itr.tolist()) & set(iva.tolist()) or set(itr.tolist()) | set(iva.tolist()) != set(tr.tolist()):
                raise RuntimeError(f"{trait}/outer{of}/inner{inf}: invalid inner partition.")
            valid_seen.extend(iva.tolist())

            for _, row in fdf.iterrows():
                idx = int(row["aligned_index_0based"])
                if "sample_id" in fdf.columns and str(row["sample_id"]) != sample_ids[idx]:
                    raise RuntimeError(f"{trait}/outer{of}/inner{inf}: sample ID mismatch.")

            inner_map[of][inf] = {
                "train": np.sort(itr),
                "valid": np.sort(iva),
            }

        if len(valid_seen) != len(set(valid_seen)) or set(valid_seen) != set(tr.tolist()):
            raise RuntimeError(
                f"{trait}/outer{of}: inner validation folds do not cover outer train exactly once."
            )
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
# 5. Metrics and GPU-resident training utilities
# =============================================================================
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
    arr = np.ascontiguousarray(array, dtype=np.float32)
    return torch.from_numpy(arr).to(device=device)


def prepare_gpu_split(
    X_train_raw: np.ndarray,
    X_valid_raw: np.ndarray,
    y_train_raw: np.ndarray,
    y_valid_raw: np.ndarray,
    device: torch.device,
    label: str = "",
) -> dict:
    """Fold-local impute/scale once on CPU, transfer once, and cache on GPU."""
    t0 = time.perf_counter()
    Xtr, Xva, ytr, yva, imputer, x_scaler, y_scaler = preprocess_partition(
        X_train_raw, X_valid_raw, y_train_raw, y_valid_raw
    )

    y_valid_original = np.ascontiguousarray(
        np.asarray(y_valid_raw, dtype=np.float32).reshape(-1, 1)
    )
    Xtr_device = _to_device_tensor(Xtr, device)
    Xva_device = _to_device_tensor(Xva, device)
    ytr_device = _to_device_tensor(ytr, device)
    yva_device = _to_device_tensor(yva, device)
    yva_original_device = _to_device_tensor(y_valid_original, device)

    elapsed = time.perf_counter() - t0
    cache_tensors = [Xtr_device, Xva_device, ytr_device, yva_device, yva_original_device]
    cache_bytes = sum(t.numel() * t.element_size() for t in cache_tensors)
    print(
        f"    [GPU CACHE] {label} train={tuple(Xtr_device.shape)} "
        f"valid={tuple(Xva_device.shape)} cached={cache_bytes / (1024**2):.1f} MiB "
        f"preprocess+transfer={elapsed:.2f}s",
        flush=True,
    )

    return {
        "X_train": Xtr_device,
        "y_train": ytr_device,
        "X_valid": Xva_device,
        "y_valid_scaled": yva_device,
        "y_valid_original": yva_original_device,
        "y_mean": float(y_scaler.mean_[0]),
        "y_scale": float(y_scaler.scale_[0]),
        "input_dim": int(Xtr_device.shape[1]),
        "imputer": imputer,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "cache_bytes": int(cache_bytes),
        "preprocess_transfer_seconds": float(elapsed),
    }


def _dataloader_compatible_permutation(
    n: int, generator: torch.Generator
) -> torch.Tensor:
    """
    Reproduce the old DataLoader(shuffle=True, num_workers=0) RandomSampler
    order and RNG consumption for the same generator seed.
    """
    torch.empty((), dtype=torch.int64).random_(generator=generator)
    permutation = torch.randperm(n, generator=generator)
    _ = torch.randperm(n, generator=generator)[:0]
    return permutation


def _new_shuffle_generator(seed: int) -> torch.Generator:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + 17)
    return generator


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
    """Train with GPU-resident tensors; per-mini-batch OneCycleLR stepping."""
    model.train()
    n_total = int(X_train.shape[0])
    if n_total == 0:
        raise RuntimeError("Empty Cropformer training partition.")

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

    epoch_loss = loss_sum / max(seen, 1)
    if not bool(torch.isfinite(epoch_loss).item()):
        raise FloatingPointError("Cropformer training loss became NaN/Inf.")
    return float(epoch_loss.item())


@torch.inference_mode()
def predict_tensor_gpu(
    model: nn.Module,
    X: torch.Tensor,
    batch_size: int = PREDICT_BATCH_SIZE,
) -> torch.Tensor:
    """Return predictions on the same device; no CPU transfer."""
    model.eval()
    if len(X) == 0:
        return torch.empty((0, 1), dtype=torch.float32, device=X.device)
    outputs = []
    for start in range(0, len(X), batch_size):
        outputs.append(model(X[start:start + batch_size]))
    return torch.cat(outputs, dim=0)


def pearson_torch(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    a = y_true.reshape(-1)
    b = y_pred.reshape(-1)
    ac = a - a.mean()
    bc = b - b.mean()
    denom = torch.sqrt(torch.sum(ac * ac) * torch.sum(bc * bc))
    if not bool(torch.isfinite(denom).item()) or float(denom.item()) < 1e-12:
        return float("nan")
    return float((torch.sum(ac * bc) / denom).item())


# =============================================================================
# 6. Inner candidate training and outer refit
# =============================================================================
def fit_inner_candidate(
    split: dict,
    candidate: dict,
    seed: int,
    device: torch.device,
    max_epochs: int,
    patience: int,
) -> tuple[dict, list[dict]]:
    seed_all(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    input_dim = int(split["input_dim"])
    model = CropformerSelfAttention(
        num_attention_heads=int(candidate["num_attention_heads"]),
        input_size=input_dim,
        hidden_size=HIDDEN_DIM,
        output_dim=OUTPUT_DIM,
        kernel_size=KERNEL_SIZE,
        hidden_dropout_prob=HIDDEN_DROPOUT,
        attention_probs_dropout_prob=float(candidate["attention_dropout"]),
    ).to(device)

    # PerfVAE-aligned: AdamW(base lr) + OneCycleLR(max_lr) stepped per mini-batch.
    optimizer, scheduler, actual_batch, steps_per_epoch = make_optimizer_scheduler(
        model, candidate, int(split["X_train"].shape[0]), max_epochs
    )
    criterion = nn.MSELoss()
    generator = _new_shuffle_generator(seed)

    best_rmse = float("inf")
    best_pearson = float("nan")
    best_epoch = 0
    wait = 0
    history = []
    start = time.perf_counter()

    y_mean = torch.tensor(split["y_mean"], dtype=torch.float32, device=device)
    y_scale = torch.tensor(split["y_scale"], dtype=torch.float32, device=device)

    for epoch in range(1, int(max_epochs) + 1):
        lr_used = float(optimizer.param_groups[0]["lr"])
        train_mse_scaled = train_epoch_gpu(
            model,
            split["X_train"],
            split["y_train"],
            optimizer,
            scheduler,
            criterion,
            device,
            generator,
            actual_batch,
        )

        pred_valid_scaled = predict_tensor_gpu(model, split["X_valid"])
        pred_valid_original = pred_valid_scaled * y_scale + y_mean
        val_rmse_t = torch.sqrt(
            torch.mean((pred_valid_original - split["y_valid_original"]) ** 2)
        )
        val_rmse = float(val_rmse_t.item())
        val_pearson = pearson_torch(
            split["y_valid_original"], pred_valid_original
        )

        lr_now = lr_used

        history.append({
            "epoch": epoch,
            "train_MSE_scaled": train_mse_scaled,
            "val_RMSE_original_scale": val_rmse,
            "val_Pearson_original_scale": val_pearson,
            "learning_rate": lr_now,
        })

        if val_rmse < best_rmse - EARLY_STOP_MIN_DELTA:
            best_rmse = val_rmse
            best_pearson = val_pearson
            best_epoch = epoch
            wait = 0
        else:
            wait += 1

        if (
            epoch == 1
            or epoch % 20 == 0
            or epoch == int(max_epochs)
            or wait >= int(patience)
        ):
            print(
                f"        epoch={epoch:03d}/{max_epochs} "
                f"train_MSE_scaled={train_mse_scaled:.6f} "
                f"val_RMSE={val_rmse:.6f} best={best_rmse:.6f} "
                f"lr={lr_now:.2e} wait={wait}/{patience}",
                flush=True,
            )

        if wait >= int(patience):
            break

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
        "y_scaler_mean": float(split["y_mean"]),
        "y_scaler_scale": float(split["y_scale"]),
    }

    del model, optimizer, scheduler, criterion, generator, y_mean, y_scale
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return result, history


def fit_outer_refit(
    X_train_raw: np.ndarray,
    y_train_raw: np.ndarray,
    candidate: dict,
    seed: int,
    epochs: int,
    device: torch.device,
) -> tuple[nn.Module, dict, dict]:
    """Refit on outer train with fold-local preprocessing for the selected epoch count."""
    seed_all(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    X_train_raw = np.asarray(X_train_raw, dtype=np.float32)
    y_train_raw = np.asarray(y_train_raw, dtype=np.float32).reshape(-1, 1)
    if np.isinf(X_train_raw).any() or not np.isfinite(y_train_raw).all():
        raise ValueError("Outer-training data contain +/-Inf genotype or non-finite phenotype values.")

    Xtr_pad = prepare_cropformer_matrix(X_train_raw)
    imputer = fit_genotype_imputer(Xtr_pad)
    Xtr_imp = imputer.transform(Xtr_pad).astype(np.float32, copy=False)
    if Xtr_imp.shape[1] != EXPECTED_SNPS:
        raise RuntimeError("Outer-training imputation changed the SNP dimension.")
    x_scaler = MinMaxScaler(feature_range=(-1, 1)).fit(Xtr_imp)
    Xtr = x_scaler.transform(Xtr_imp).astype(np.float32, copy=False)
    y_scaler = StandardScaler().fit(y_train_raw)
    ytr_scaled = y_scaler.transform(y_train_raw).astype(np.float32, copy=False)
    Xtr = np.ascontiguousarray(Xtr, dtype=np.float32)
    ytr_scaled = np.ascontiguousarray(ytr_scaled, dtype=np.float32)

    Xtr_device = _to_device_tensor(Xtr, device)
    ytr_device = _to_device_tensor(ytr_scaled, device)

    model = CropformerSelfAttention(
        num_attention_heads=int(candidate["num_attention_heads"]),
        input_size=int(Xtr_device.shape[1]),
        hidden_size=HIDDEN_DIM,
        output_dim=OUTPUT_DIM,
        kernel_size=KERNEL_SIZE,
        hidden_dropout_prob=HIDDEN_DROPOUT,
        attention_probs_dropout_prob=float(candidate["attention_dropout"]),
    ).to(device)

    # PerfVAE-aligned refit: fixed epoch budget with a fresh OneCycleLR.
    optimizer, scheduler, actual_batch, steps_per_epoch = make_optimizer_scheduler(
        model, candidate, int(Xtr_device.shape[0]), int(epochs)
    )
    criterion = nn.MSELoss()
    generator = _new_shuffle_generator(seed)

    start = time.perf_counter()
    final_train_mse_scaled = float("nan")
    for epoch in range(1, int(epochs) + 1):
        final_train_mse_scaled = train_epoch_gpu(
            model, Xtr_device, ytr_device, optimizer, scheduler, criterion, device, generator, actual_batch
        )
        if epoch == 1 or epoch % 20 == 0 or epoch == int(epochs):
            print(
                f"    [OUTER REFIT] epoch={epoch:03d}/{epochs} "
                f"train_MSE_scaled={final_train_mse_scaled:.6f}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    info = {
        "training_seconds": float(time.perf_counter() - start),
        "peak_gpu_memory_MiB": peak_gpu_mib(device),
        "final_train_MSE_scaled": float(final_train_mse_scaled),
        "refit_epochs": int(epochs),
        "scheduler": "OneCycleLR rebuilt for refit_epochs",
        "refit_steps_per_epoch": int(steps_per_epoch),
    }
    preprocessors = {
        "imputer": imputer,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
    }

    del Xtr_device, ytr_device, optimizer, criterion, generator, Xtr_pad, Xtr_imp, Xtr, ytr_scaled
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return model, preprocessors, info


# =============================================================================
# 7. Candidate evaluation with per-inner-split GPU cache reuse
# =============================================================================
def evaluate_candidates(
    task: dict,
    trait: str,
    outer_fold: int,
    inner_splits: dict,
    fold_dir: Path,
    device: torch.device,
    n_trials: int,
    max_epochs: int,
    patience: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_full = task["X_full"]
    source_rows = task["source_rows"]
    y = task["y"]

    candidate_rows = []
    inner_rows = []
    epoch_rows = []
    candidates = CANDIDATES[:n_trials]
    fold_dir.mkdir(parents=True, exist_ok=True)

    # Preprocess/transfer once per inner fold; all candidates reuse these tensors.
    split_cache = {}
    for inner_fold in range(1, INNER_SPLITS + 1):
        split = inner_splits[inner_fold]
        tr_idx, va_idx = split["train"], split["valid"]
        Xtr_raw = np.asarray(X_full[source_rows[tr_idx]], dtype=np.float32)
        Xva_raw = np.asarray(X_full[source_rows[va_idx]], dtype=np.float32)
        ytr = y[tr_idx].astype(np.float32)
        yva = y[va_idx].astype(np.float32)

        split_cache[inner_fold] = prepare_gpu_split(
            Xtr_raw,
            Xva_raw,
            ytr,
            yva,
            device,
            label=f"{trait}/O{outer_fold:02d}/I{inner_fold:02d}",
        )
        del Xtr_raw, Xva_raw, ytr, yva

    total_cache = sum(v["cache_bytes"] for v in split_cache.values())
    print(
        f"  [GPU CACHE READY] {trait}/O{outer_fold:02d}: "
        f"{total_cache / (1024**2):.1f} MiB for 3 inner folds; "
        f"reused across {len(candidates)} candidates.",
        flush=True,
    )

    for candidate in candidates:
        print(f"    [CANDIDATE] {candidate['candidate_id']} {candidate}", flush=True)

        for inner_fold in range(1, INNER_SPLITS + 1):
            split_info = inner_splits[inner_fold]
            seed = inner_model_seed(outer_fold, inner_fold)
            print(
                f"      {candidate['candidate_id']} | inner {inner_fold}/{INNER_SPLITS} "
                f"train={len(split_info['train'])} valid={len(split_info['valid'])} "
                f"seed={seed}",
                flush=True,
            )

            result, history = fit_inner_candidate(
                split_cache[inner_fold],
                candidate,
                seed,
                device,
                max_epochs,
                patience,
            )

            inner_rows.append({
                "Dataset": DATASET,
                "Model": MODEL_NAME,
                "Trait": trait,
                "Outer_Fold": outer_fold,
                "Candidate_ID": candidate["candidate_id"],
                "Candidate_Name": candidate["candidate_name"],
                "Inner_Fold": inner_fold,
                "Inner_Train_N": len(split_info["train"]),
                "Inner_Valid_N": len(split_info["valid"]),
                "Num_Attention_Heads_Fixed": candidate["num_attention_heads"],
                "Attention_Dropout": candidate["attention_dropout"],
                "Max_LR": candidate["max_lr"],
                "Weight_Decay": candidate["weight_decay"],
                "Best_Val_RMSE": result["best_val_RMSE"],
                "Best_Val_Pearson": result["best_val_Pearson"],
                "Best_Epoch": result["best_epoch"],
                "Stopped_Epoch": result["stopped_epoch"],
                "Training_Seconds": result["training_seconds"],
                "Peak_GPU_Memory_MiB": result["peak_gpu_memory_MiB"],
                "Model_Seed": seed,
                "Final_Learning_Rate": result["final_learning_rate"],
            })

            for h in history:
                epoch_rows.append({
                    "Dataset": DATASET,
                    "Model": MODEL_NAME,
                    "Trait": trait,
                    "Outer_Fold": outer_fold,
                    "Candidate_ID": candidate["candidate_id"],
                    "Inner_Fold": inner_fold,
                    **h,
                })

            csv_write(
                pd.DataFrame(inner_rows),
                fold_dir / "inner_fold_results_CHECKPOINT.csv",
            )
            csv_write(
                pd.DataFrame(epoch_rows),
                fold_dir / "inner_epoch_history_CHECKPOINT.csv",
            )

        c_rows = [
            r for r in inner_rows
            if r["Candidate_ID"] == candidate["candidate_id"]
        ]
        rmses = np.asarray([r["Best_Val_RMSE"] for r in c_rows], dtype=np.float64)
        pearsons = np.asarray(
            [r["Best_Val_Pearson"] for r in c_rows], dtype=np.float64
        )
        epochs = np.asarray([r["Best_Epoch"] for r in c_rows], dtype=np.int64)

        candidate_rows.append({
            "Dataset": DATASET,
            "Model": MODEL_NAME,
            "Trait": trait,
            "Outer_Fold": outer_fold,
            "Candidate_ID": candidate["candidate_id"],
            "Candidate_Name": candidate["candidate_name"],
            "Num_Attention_Heads_Fixed": candidate["num_attention_heads"],
            "Attention_Dropout": candidate["attention_dropout"],
            "Max_LR": candidate["max_lr"],
            "Weight_Decay": candidate["weight_decay"],
            "Hidden_Dim": HIDDEN_DIM,
            "Hidden_Dropout": HIDDEN_DROPOUT,
            "Kernel_Size": KERNEL_SIZE,
            "Batch_Size": BATCH_SIZE,
            "Inner_Folds_Completed": len(c_rows),
            "Inner_RMSE_Mean": float(np.mean(rmses)),
            "Inner_RMSE_SD": (
                float(np.std(rmses, ddof=1)) if len(rmses) > 1 else float("nan")
            ),
            "Inner_Pearson_Mean": (
                float(np.nanmean(pearsons))
                if np.isfinite(pearsons).any()
                else float("nan")
            ),
            "Inner_Best_Epoch_Median": int(np.median(epochs)),
            "Inner_Best_Epochs": ";".join(map(str, epochs.tolist())),
        })

        csv_write(
            pd.DataFrame(candidate_rows),
            fold_dir / "candidate_results_CHECKPOINT.csv",
        )
        print(
            f"    [CANDIDATE DONE] {candidate['candidate_id']} "
            f"mean_inner_RMSE={np.mean(rmses):.6f}; "
            f"median_best_epoch={int(np.median(epochs))}",
            flush=True,
        )

    inner_df = pd.DataFrame(inner_rows)
    epoch_df = pd.DataFrame(epoch_rows)
    # Match PerfVAE's exact selection rule: minimum mean RMSE; Pearson is
    # consulted only when RMSE values differ by no more than 1e-12.
    from functools import cmp_to_key

    def _compare_candidate_rows(a, b):
        ra = float(a["Inner_RMSE_Mean"])
        rb = float(b["Inner_RMSE_Mean"])
        if abs(ra - rb) > 1e-12:
            return -1 if ra < rb else 1
        pa = float(a["Inner_Pearson_Mean"])
        pb = float(b["Inner_Pearson_Mean"])
        if not np.isfinite(pa):
            pa = -float("inf")
        if not np.isfinite(pb):
            pb = -float("inf")
        if pa != pb:
            return -1 if pa > pb else 1
        return (str(a["Candidate_ID"]) > str(b["Candidate_ID"])) - (str(a["Candidate_ID"]) < str(b["Candidate_ID"]))

    ordered_rows = sorted(candidate_rows, key=cmp_to_key(_compare_candidate_rows))
    candidate_df = pd.DataFrame(ordered_rows).reset_index(drop=True)
    candidate_df["Selection_Rank"] = np.arange(1, len(candidate_df) + 1)

    csv_write(inner_df, fold_dir / "inner_fold_results.csv")
    csv_write(epoch_df, fold_dir / "inner_epoch_history.csv")
    csv_write(candidate_df, fold_dir / "candidate_results.csv")

    del split_cache
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return candidate_df, inner_df


# =============================================================================
# 8. Outer-fold refit and held-out evaluation
# =============================================================================
def run_outer_fold(
    task: dict,
    trait: str,
    outer_fold: int,
    trait_dir: Path,
    device: torch.device,
    run_signature: str,
    n_trials: int,
    max_epochs: int,
    patience: int,
    save_models: bool,
    no_resume: bool,
) -> tuple[dict, pd.DataFrame]:
    fold_dir = trait_dir / f"outer_fold_{outer_fold:02d}"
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
        f"Cropformer P0 | Wheat2000 | {trait} | OUTER FOLD "
        f"{outer_fold}/10 | train={len(train_idx)} test={len(test_idx)}",
        flush=True,
    )
    print("=" * 108, flush=True)

    candidate_df, inner_df = evaluate_candidates(
        task,
        trait,
        outer_fold,
        inner,
        fold_dir,
        device,
        n_trials,
        max_epochs,
        patience,
    )

    best_row = candidate_df.iloc[0].to_dict()
    selected = next(
        c for c in CANDIDATES[:n_trials]
        if c["candidate_id"] == best_row["Candidate_ID"]
    )
    selected_inner = inner_df[
        inner_df.Candidate_ID == selected["candidate_id"]
    ].sort_values("Inner_Fold")
    best_epochs = selected_inner["Best_Epoch"].astype(int).to_numpy()
    refit_epochs = max(1, min(max_epochs, int(np.median(best_epochs))))

    X_full = task["X_full"]
    source_rows = task["source_rows"]
    y = task["y"]

    Xtr_raw = np.asarray(X_full[source_rows[train_idx]], dtype=np.float32)
    Xte_raw = np.asarray(X_full[source_rows[test_idx]], dtype=np.float32)
    ytr = y[train_idx].astype(np.float32)
    yte = y[test_idx].astype(np.float64)

    refit_seed = outer_refit_seed(outer_fold)
    model, preprocessors, refit_info = fit_outer_refit(
        Xtr_raw, ytr, selected, refit_seed, refit_epochs, device
    )

    Xte_pad = prepare_cropformer_matrix(Xte_raw)
    if np.isinf(Xte_pad).any():
        raise ValueError("Outer-test genotype contains +/-Inf.")
    Xte_imp = preprocessors["imputer"].transform(Xte_pad).astype(np.float32, copy=False)
    Xte_scaled = preprocessors["x_scaler"].transform(Xte_imp).astype(np.float32, copy=False)
    Xte_scaled = np.ascontiguousarray(Xte_scaled, dtype=np.float32)
    Xte_device = _to_device_tensor(Xte_scaled, device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    infer_start = time.perf_counter()
    pred_scaled_device = predict_tensor_gpu(
        model, Xte_device, batch_size=PREDICT_BATCH_SIZE
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - infer_start
    pred_scaled = pred_scaled_device.reshape(-1).detach().float().cpu().numpy()
    ypred = preprocessors["y_scaler"].inverse_transform(
        pred_scaled.reshape(-1, 1)
    ).reshape(-1).astype(np.float64)

    metric_values = calculate_metrics(yte, ypred)

    if float(np.std(ypred)) < 1e-12:
        print(
            f"[WARN] Cropformer/{trait}/O{outer_fold:02d}: collapsed outer refit -> constant "
            f"prediction (std={float(np.std(ypred)):.3e}); Pearson recorded as 0.0 by the "
            f"degeneracy guard",
            flush=True,
        )

    pred_df = pd.DataFrame({
        "dataset": DATASET,
        "trait": trait,
        "model": MODEL_NAME,
        "outer_fold": outer_fold,
        "aligned_index_0based": test_idx.astype(int),
        "source_row_index_0based": source_rows[test_idx].astype(int),
        "sample_id": task["sample_ids"][test_idx].astype(str),
        "observed": yte.astype(float),
        "predicted": ypred.astype(float),
        "residual_pred_minus_observed": (ypred - yte).astype(float),
    }).sort_values("aligned_index_0based").reset_index(drop=True)
    csv_write(pred_df, pred_path)

    total_params = count_parameters(model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    result = {
        "dataset": DATASET,
        "model": MODEL_NAME,
        "trait": trait,
        "outer_fold": outer_fold,
        "run_signature": run_signature,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_snps": EXPECTED_SNPS,
        "cropformer_input_columns": int(Xte_scaled.shape[1]),
        "zero_padded_columns": int(Xte_scaled.shape[1] - EXPECTED_SNPS),
        "selected_candidate_id": selected["candidate_id"],
        "selected_candidate_name": selected["candidate_name"],
        "selected_num_attention_heads_fixed": int(selected["num_attention_heads"]),
        "selected_attention_dropout": float(selected["attention_dropout"]),
        "selected_max_lr": float(selected["max_lr"]),
        "selected_weight_decay": float(selected["weight_decay"]),
        "hidden_dim": HIDDEN_DIM,
        "hidden_dropout": HIDDEN_DROPOUT,
        "kernel_size": KERNEL_SIZE,
        "batch_size": BATCH_SIZE,
        "max_epochs": int(max_epochs),
        "early_stop_patience": int(patience),
        "scheduler": "OneCycleLR(max_lr=candidate max_lr) stepped per mini-batch in inner fits; rebuilt for refit_epochs in outer refit",
        "base_lr": BASE_LR,
        "optimizer": "Adam",
        "loss": "MSE",
        "selection_metric": (
            "minimum mean 3-fold inner-validation RMSE in original phenotype units; "
            "mean Pearson only breaks an RMSE tie within 1e-12"
        ),
        "inner_mean_RMSE": float(best_row["Inner_RMSE_Mean"]),
        "inner_sd_RMSE": float(best_row["Inner_RMSE_SD"]),
        "inner_mean_Pearson": float(best_row["Inner_Pearson_Mean"]),
        "selected_inner_best_epochs": best_epochs.astype(int).tolist(),
        "final_refit_epochs": int(refit_epochs),
        "inner_model_seed_rule": (
            "42 + 1000*outer_fold + 10*inner_fold; "
            "same seed for all candidates within an inner fold"
        ),
        "outer_refit_model_seed": int(refit_seed),
        "preprocessing": {
            "genotype": (
                "most_frequent imputation + MinMaxScaler(feature_range=(-1,1)); "
                "both fitted on the current inner/outer training partition only; "
                "all 33,709 SNPs retained and observed -1 codes are not treated as missing"
            ),
            "phenotype": "StandardScaler fitted on current inner/outer training partition only",
            "validation_test": "transform only; metrics inverse-transformed to original phenotype units",
        },
        "attention_implementation_note": (
            "source Q/K/V shape [B,1,64], no explicit head split; "
            "attention softmax is over sequence length one"
        ),
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "metrics": metric_values,
        "refit_info": refit_info,
        "inference_seconds": float(inference_seconds),
        "inference_ms_per_sample": float(
            inference_seconds * 1000.0 / max(len(test_idx), 1)
        ),
    }
    json_write(result_path, result)

    if save_models:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "imputer_statistics": preprocessors["imputer"].statistics_,
                "x_scaler_data_min": preprocessors["x_scaler"].data_min_,
                "x_scaler_data_max": preprocessors["x_scaler"].data_max_,
                "x_scaler_scale": preprocessors["x_scaler"].scale_,
                "x_scaler_min": preprocessors["x_scaler"].min_,
                "y_scaler_mean": preprocessors["y_scaler"].mean_,
                "y_scaler_scale": preprocessors["y_scaler"].scale_,
                "model": MODEL_NAME,
                "dataset": DATASET,
                "trait": trait,
                "outer_fold": outer_fold,
                "selected_candidate": selected,
                "final_refit_epochs": refit_epochs,
                "model_seed": refit_seed,
                "input_columns": int(Xte_scaled.shape[1]),
                "original_snps": EXPECTED_SNPS,
                "run_signature": run_signature,
                "attention_implementation_note": result["attention_implementation_note"],
            },
            fold_dir / "Cropformer_best_outer_refit.pt",
        )

    print(
        f"[OUTER RESULT] Cropformer/{trait}/O{outer_fold:02d} "
        f"r={metric_values['Pearson']:.4f}, RMSE={metric_values['RMSE']:.6f}, "
        f"nRMSE={metric_values['nRMSE']:.5f}; selected={selected['candidate_id']}; "
        f"refit_epoch={refit_epochs}; infer={inference_seconds:.3f}s",
        flush=True,
    )

    del model, preprocessors, Xtr_raw, Xte_raw, Xte_pad, Xte_imp, Xte_scaled, Xte_device, pred_scaled_device
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return result, pred_df


# =============================================================================
# 9. Summaries and trait runner
# =============================================================================
def summarize_trait(
    trait: str,
    trait_dir: Path,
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
                "final_train_MSE_scaled": r["refit_info"]["final_train_MSE_scaled"],
            }
        )

    fold_df = (
        pd.DataFrame(fold_rows).sort_values("outer_fold")
        if fold_rows else pd.DataFrame()
    )
    csv_write(
        fold_df,
        trait_dir / ("fold_results.csv" if complete else "fold_results_PARTIAL.csv"),
    )

    selected_cols = [
        c for c in [
            "outer_fold",
            "selected_candidate_id",
            "selected_candidate_name",
            "selected_num_attention_heads_fixed",
            "selected_attention_dropout",
            "selected_max_lr",
            "selected_weight_decay",
            "inner_mean_RMSE",
            "selected_inner_best_epochs",
            "final_refit_epochs",
        ]
        if c in fold_df.columns
    ]
    if selected_cols:
        csv_write(
            fold_df[selected_cols],
            trait_dir / (
                "best_hyperparameters.csv"
                if complete else "best_hyperparameters_PARTIAL.csv"
            ),
        )

    if len(pred_df):
        pred_df = pred_df.sort_values("aligned_index_0based").reset_index(drop=True)
    csv_write(
        pred_df,
        trait_dir / ("oof_predictions.csv" if complete else "oof_predictions_PARTIAL.csv"),
    )

    summary = {
        "Dataset": DATASET,
        "Model": MODEL_NAME,
        "Trait": trait,
        "N": int(pred_df.sample_id.nunique()) if len(pred_df) else 0,
        "SNPs": EXPECTED_SNPS,
        "Cropformer_Input_Columns": EXPECTED_SNPS,
        "Zero_Padded_Columns": 0,
        "Outer_Folds_Completed": len(fold_df),
        "Outer_Folds_Expected": OUTER_SPLITS,
        "Complete_10Fold_Result": bool(complete),
        "Batch_Size": BATCH_SIZE,
        "Max_Epochs": (
            int(fold_df.max_epochs.iloc[0]) if len(fold_df) else MAX_EPOCHS
        ),
        "Early_Stop_Patience": (
            int(fold_df.early_stop_patience.iloc[0])
            if len(fold_df) else EARLY_STOP_PATIENCE
        ),
        "Scheduler": "OneCycleLR(max_lr=candidate max_lr), stepped per mini-batch; outer refit rebuilds OneCycleLR",
        "Base_LR": BASE_LR,
        "Optimizer": "Adam",
        "Loss": "MSE",
        "Selection": (
            "minimum mean 3-fold inner-validation RMSE in original phenotype units; "
            "mean Pearson only breaks an RMSE tie within 1e-12"
        ),
        "Preprocessing": (
            "most-frequent imputation + train-only MinMaxScaler(-1,1) for X; "
            "train-only StandardScaler for y; metrics inverse-transformed to original units"
        ),
        "Attention_Note": (
            "source Q/K/V shape [B,1,64]; softmax sequence length=1; no explicit head split; "
            "attention-probability dropout acts on the single coefficient per sample"
        ),
        "Early_Stop_Min_Delta": EARLY_STOP_MIN_DELTA,
    }

    for metric in METRICS:
        summary[f"{metric}_Mean"] = (
            float(fold_df[metric].mean()) if len(fold_df) else float("nan")
        )
        summary[f"{metric}_SD"] = (
            float(fold_df[metric].std(ddof=1))
            if len(fold_df) > 1 else float("nan")
        )

    if len(pred_df):
        pooled = calculate_metrics(
            pred_df.observed.to_numpy(),
            pred_df.predicted.to_numpy(),
        )
        for metric, value in pooled.items():
            summary[f"OOF_{metric}"] = float(value)

    if len(fold_df):
        summary["Refit_Epoch_Mean"] = float(fold_df.final_refit_epochs.mean())
        summary["Refit_Epoch_SD"] = (
            float(fold_df.final_refit_epochs.std(ddof=1))
            if len(fold_df) > 1 else float("nan")
        )
        summary["Refit_Training_Seconds_Mean"] = float(
            fold_df.refit_training_seconds.mean()
        )
        summary["Peak_GPU_Memory_MiB_Max"] = float(
            fold_df.peak_gpu_memory_MiB.max()
        )

    json_write(trait_dir / "summary.json", summary)
    csv_write(
        pd.DataFrame([summary]),
        trait_dir / ("summary.csv" if complete else "summary_PARTIAL.csv"),
    )
    return summary


def run_trait(task, trait, out_root, device, args):
    trait_dir = out_root / MODEL_NAME / DATASET / trait
    trait_dir.mkdir(parents=True, exist_ok=True)
    cfg = task["config"]
    candidates = CANDIDATES[:args.n_trials]

    model_probe = CropformerSelfAttention(
        num_attention_heads=8,
        input_size=EXPECTED_SNPS,
        hidden_size=HIDDEN_DIM,
        output_dim=OUTPUT_DIM,
        kernel_size=KERNEL_SIZE,
        hidden_dropout_prob=HIDDEN_DROPOUT,
        attention_probs_dropout_prob=0.5,
    )

    protocol = {
        "dataset": DATASET,
        "model": MODEL_NAME,
        "trait": trait,
        "source_architecture": (
            "Cropformer_Wheat2000_6Traits_10Fold_NestedCV_FairComparison.py "
            "and Cropformer_Wheat599_P0_NestedCV.py"
        ),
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
            "hidden_dim": HIDDEN_DIM,
            "hidden_dropout": HIDDEN_DROPOUT,
            "kernel_size": KERNEL_SIZE,
            "num_attention_heads_fixed": 8,
            "batch_size": BATCH_SIZE,
            "max_epochs": args.max_epochs,
            "optimizer": "AdamW",
            "base_lr": BASE_LR,
            "loss": "MSE",
            "gradient_clip": GRAD_CLIP,
            "scheduler": (
                "OneCycleLR(max_lr=candidate max_lr), PyTorch defaults, "
                "stepped per mini-batch; outer refit rebuilds OneCycleLR"
            ),
            "early_stopping_monitor": "inner-validation RMSE in original phenotype units after inverse y-scaling",
            "early_stopping_patience": args.patience,
            "early_stopping_min_delta": EARLY_STOP_MIN_DELTA,
        },
        "architecture": {
            "input_dim": EXPECTED_SNPS,
            "conv1d": "Conv1d(1,1,kernel=3,stride=1,padding=1)",
            "qkv": f"Linear({EXPECTED_SNPS},64) applied to [B,1,{EXPECTED_SNPS}]",
            "attention": (
                "QK^T / sqrt(64/heads); tensor shape [B,1,1]; "
                "softmax over sequence length 1; no explicit head split in source"
            ),
            "projection": f"Linear(64,{EXPECTED_SNPS})",
            "residual_norm": f"Dropout + residual + LayerNorm({EXPECTED_SNPS}, eps=1e-12)",
            "regression_head": f"ReLU + Linear({EXPECTED_SNPS},1)",
            "parameter_count": count_parameters(model_probe),
        },
        "preprocessing": {
            "genotype": (
                "most_frequent imputation + MinMaxScaler(feature_range=(-1,1)); "
                "fitted on current training partition only; all 33,709 SNPs retained"
            ),
            "phenotype": "StandardScaler fitted on current training partition only",
            "imputation": "SimpleImputer(strategy=most_frequent); -1 remains a valid observed genotype code",
            "validation_test": "transform only; never fit preprocessing on validation/test",
            "metric_scale": "original phenotype units",
        },
        "selection_rule": (
            "minimum mean inner-validation RMSE across the 3 shared inner folds in original phenotype units; "
            "mean Pearson breaks only an RMSE tie within 1e-12, matching PerfVAE P0"
        ),
        "final_refit_rule": (
            "median best_epoch across selected candidate's three inner folds; "
            "refit on all outer-training samples using the same selected optimizer/LR"
        ),
        "model_seed_rules": {
            "inner": (
                "42 + 1000*outer_fold + 10*inner_fold; "
                "same seed for all candidates within each inner fold"
            ),
            "outer_refit": "42 + outer_fold",
            "inner_split_manifest_seed_rule": "4200 + outer_fold (splits read from shared manifest)",
        },
        "manifest_identity": {
            "sample_order_sha256": cfg.get("sample_order_sha256"),
            "marker_order_sha256": cfg.get("marker_order_sha256"),
            "genotype_source_sha256": cfg.get("genotype_source_sha256"),
            "phenotype_source_sha256": cfg.get("phenotype_source_sha256"),
        },
        "execution": {
            "implementation": "GPU-resident tensor training",
            "preprocessing_fit": "CPU; fold-local; leakage-safe",
            "inner_split_preprocessing": "once per inner split; reused across all candidates",
            "train_validation_tensor_residency": str(device),
            "batch_sampling": "DataLoader-compatible RandomSampler order and RNG stream",
            "batch_size": BATCH_SIZE,
            "max_epochs": args.max_epochs,
            "early_stopping_patience": args.patience,
            "early_stopping_min_delta": EARLY_STOP_MIN_DELTA,
            "precision": "FP32",
            "amp": False,
            "tf32": False,
            "per_batch_cpu_gpu_transfer": False,
            "validation_prediction_transfer": "none; validation metrics computed on GPU",
            "outer_test_prediction_transfer": "one concatenated prediction transfer per outer fold",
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
                f"Existing {meta_path} has a different protocol signature; "
                "use a new --out-root."
            )
    else:
        json_write(meta_path, protocol)

    csv_write(pd.DataFrame(candidates), trait_dir / "candidate_configurations.csv")
    csv_write(
        pd.read_csv(task["paths"]["outer"]),
        trait_dir / "SharedManifest_OuterFolds.csv",
    )
    csv_write(
        pd.read_csv(task["paths"]["inner"]),
        trait_dir / "SharedManifest_InnerFolds.csv",
    )

    del model_probe

    for outer_fold in range(1, args.max_outer_folds + 1):
        run_outer_fold(
            task,
            trait,
            outer_fold,
            trait_dir,
            device,
            signature,
            args.n_trials,
            args.max_epochs,
            args.patience,
            not args.no_save_models,
            args.no_resume,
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
            and {int(x["outer_fold"]) for x in completed_results}
            == set(range(1, OUTER_SPLITS + 1))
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
        and {int(x["outer_fold"]) for x in completed_results}
        == set(range(1, OUTER_SPLITS + 1))
    )
    summary = summarize_trait(trait, trait_dir, completed_results, pred_all, complete)

    if complete:
        print(
            f"[SUMMARY] Cropformer/{trait}: "
            f"r={summary['Pearson_Mean']:.4f}±{summary['Pearson_SD']:.4f}; "
            f"RMSE={summary['RMSE_Mean']:.6f}±{summary['RMSE_SD']:.6f}",
            flush=True,
        )
    else:
        print(
            f"[INCOMPLETE] Cropformer/{trait}: "
            f"{len(completed_results)}/10 outer folds complete.",
            flush=True,
        )
    return summary


# =============================================================================
# 10. CLI and main
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--manifest-root",
        required=True,
        help="Exact complete six-trait Wheat2000 manifest created by PerfVAE P0.",
    )
    p.add_argument(
        "--out-root",
        default="results_cropformer_wheat2000_p0_GPUOPT_FAIR",
    )
    p.add_argument("--traits", nargs="+", choices=TRAITS, default=TRAITS)
    p.add_argument(
        "--n-trials",
        type=int,
        default=5,
        choices=[1, 5],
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

    # Guard against accidentally counting duplicate head-count configurations
    # as separate trials. The source attention has a [B,1,1] score tensor, so
    # head count is fixed and only dropout/LR vary across the five candidates.
    effective_configs = {
        (float(c["attention_dropout"]), float(c["max_lr"]), float(c["weight_decay"]))
        for c in CANDIDATES
    }
    if len(CANDIDATES) != 5 or len(effective_configs) != 5:
        raise RuntimeError("Cropformer P0 must contain five distinct effective candidate configurations.")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    # Keep the comparison in FP32; do not enable TF32 or AMP implicitly.
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    print("=" * 112, flush=True)
    print("EAAI P0 | Cropformer | Wheat2000 | six-trait shared Nested CV", flush=True)
    print("=" * 112, flush=True)
    print(f"Manifest root : {manifest_root}", flush=True)
    print(f"Output root   : {out_root}", flush=True)
    print(f"Traits        : {args.traits}", flush=True)
    print(f"Input SNPs    : {EXPECTED_SNPS}", flush=True)
    print("Cropformer input: 33,709 columns retained; no padding/truncation", flush=True)
    print(f"Model         : Conv1d + source Q/K/V + residual LayerNorm; params={count_parameters(CropformerSelfAttention(8, EXPECTED_SNPS)):,}", flush=True)
    print(
        f"Search budget : {args.n_trials} candidates x {INNER_SPLITS} inner folds "
        f"x {args.max_outer_folds} outer folds per trait",
        flush=True,
    )
    print(
        f"Batch/Epoch   : {BATCH_SIZE}/{args.max_epochs}; patience={args.patience}; "
        f"min_delta={EARLY_STOP_MIN_DELTA}",
        flush=True,
    )
    print(
        f"Scheduler     : OneCycleLR(max_lr=candidate), base_lr={BASE_LR}, "
        f"stepped per mini-batch; refit rebuilds OneCycleLR",
        flush=True,
    )
    print(f"Optimizer     : AdamW(base_lr={BASE_LR}); loss=MSE; grad_clip={GRAD_CLIP}", flush=True)
    print("Execution     : GPU-resident tensors; FP32; AMP=False; TF32=False", flush=True)
    print("Preprocessing : most_frequent imputation + MinMaxScaler(-1,1) for X; StandardScaler for y; train-fold fit only", flush=True)
    print("Attention     : source Q/K/V shape [B,1,64]; softmax length=1; heads fixed at 8", flush=True)
    print("Candidate note: heads fixed at 8; original attention tensor is [B,1,1], so head count is not tuned.", flush=True)
    print(f"Candidates    : {json.dumps(CANDIDATES[:args.n_trials], ensure_ascii=False)}", flush=True)
    print(f"Device        : {device}", flush=True)
    if device.type == "cuda":
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        print(
            f"GPU memory    : free={free_bytes / 1024**3:.2f} GiB / "
            f"total={total_bytes / 1024**3:.2f} GiB",
            flush=True,
        )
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
        "Cropformer_Wheat2000_6Traits_Summary.csv"
        if formal
        else "Cropformer_Wheat2000_6Traits_Summary_PARTIAL.csv"
    )
    csv_write(combined, combined_path)

    run_summary = {
        "dataset": DATASET,
        "model": MODEL_NAME,
        "traits": args.traits,
        "outer_cv": "shared manifest 10-fold; seed=42",
        "inner_cv": "shared manifest 3-fold",
        "candidate_budget": (
            f"{args.n_trials} candidates x {INNER_SPLITS} inner folds "
            f"x {args.max_outer_folds} outer folds per trait"
        ),
        "candidate_configurations": CANDIDATES[:args.n_trials],
        "total_inner_model_fits_requested": (
            args.n_trials * INNER_SPLITS * args.max_outer_folds * len(args.traits)
        ),
        "total_outer_refits_requested": args.max_outer_folds * len(args.traits),
        "input_snps": EXPECTED_SNPS,
        "cropformer_input_columns": EXPECTED_SNPS,
        "zero_padded_columns": 0,
        "batch_size": BATCH_SIZE,
        "max_epochs": args.max_epochs,
        "early_stopping_patience": args.patience,
        "early_stopping_min_delta": EARLY_STOP_MIN_DELTA,
        "selection_rule": (
            "minimum mean 3-fold inner-validation RMSE in original phenotype units; "
            "mean Pearson only breaks an RMSE tie within 1e-12"
        ),
        "final_refit_rule": "median best epoch across the selected candidate's three inner folds",
        "scheduler": (
            "OneCycleLR(max_lr=candidate max_lr), PyTorch defaults, stepped per "
            "mini-batch in inner fits; a fresh OneCycleLR is rebuilt for the "
            "median-epoch outer refit"
        ),
        "optimizer": "AdamW",
        "base_lr": BASE_LR,
        "loss": "MSE",
        "gradient_clip": GRAD_CLIP,
        "tuned_parameters": ["attention_probs_dropout_prob", "OneCycleLR max_lr"],
        "fixed_search_parameters": {
            "num_attention_heads": 8,
            "hidden_dropout": HIDDEN_DROPOUT,
            "weight_decay": 0.0,
        },
        "preprocessing": (
            "most-frequent imputation + train-only MinMaxScaler(-1,1) for X; "
            "train-only StandardScaler for y; metrics inverse-transformed to original units"
        ),
        "attention_implementation_note": (
            "source Q/K/V shape [B,1,64]; no explicit head split; softmax over sequence length one; "
            "attention-probability dropout acts on the single coefficient per sample"
        ),
        "execution": "GPU-resident FP32; AMP=False; TF32=False",
        "formal_run": formal,
        "manifest_root": str(manifest_root),
        "software": package_versions(device),
    }
    json_write(out_root / "Cropformer_Wheat2000_P0_RunProtocol.json", run_summary)

    if not formal:
        print(
            "[WARNING] Smoke/debug settings used; do not report as final benchmark results.",
            flush=True,
        )
    print(f"[FINISHED] Cropformer Wheat2000 P0. Summary: {combined_path}", flush=True)


if __name__ == "__main__":
    main()
