#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Performer P0 nested-CV, Wheat2000, GPU-resident FP32 implementation.

The immutable six-trait Wheat2000 manifest,
fold-safe preprocessing, and model-selection rule follow
PerfVAE_Wheat2000_P0_NestedCV.py. GPU-resident split caching follows the
Wheat2000 GPU baseline implementations.

Shared Wheat2000 P0 protocol:
- Six traits; N=2,000; 33,709 SNPs; common immutable outer-10/inner-3 manifest.
- Five predeclared, distinct Performer candidate configurations per outer fold.
- Batch size=64; maximum 150 epochs; early-stopping patience=20;
  min_delta=1e-5 on original-scale inner-validation RMSE.
- Fold-local most-frequent genotype imputation, MinMaxScaler(X, [-1,1]), and
  StandardScaler(y), fitted only on each current training partition.
- Select minimum mean inner-validation RMSE; mean Pearson breaks only an
  exact RMSE tie within 1e-12, matching PerfVAE P0.
- Refit on the full outer-training partition for the median selected-candidate
  best epoch across its three inner folds; evaluate outer test once.

Model-specific Performer settings retained:
- Pure Performer architecture; chunk=128; 264 tokens; 83 right-padding SNPs.
- Internal token dimension=128; output representation=256; heads=8; depth=4.
- Architecture only. Optimizer, scheduler and candidate grid are now shared with
  PerfVAE P0: AdamW(base lr=1e-5) + OneCycleLR(max_lr) stepped per mini-batch,
  MSE loss, gradient clipping=1.0, and the P01-P05 candidate grid.
  The outer refit rebuilds a fresh OneCycleLR for the median best inner epoch.

GPU execution:
- Fit preprocessing on CPU separately for each inner/outer training partition.
- Transfer each prepared inner split to GPU once and reuse it across candidates.
- GPU-resident mini-batch indexing, training, and validation inference.
- FP32; AMP=False; TF32=False. No fold regeneration or test-set tuning.

Formal run:
  python -u Performer_Wheat2000_P0_NestedCV_GPU_Optimized_Fair_v3.py \
    --manifest-root /root/autodl-tmp/seed/results_wheat2000_p0_nestedcv10/manifest \
    --out-root /root/autodl-tmp/seed/results_performer_wheat2000_p0_GPUOPT_FAIR_v3 \
    --device cuda

Smoke test (debug only; NOT paper results): use a separate --out-root with
--traits TKW --n-trials 1 --max-outer-folds 1 --max-epochs 3 --patience 2.
Dependency: performer-pytorch (record and retain the exact environment version).
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib.metadata
import json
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
import sklearn
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

try:
    from performer_pytorch import Performer
    PERFORMER_IMPORT_ERROR = None
except ImportError as exc:  # defer failure until model construction so --help still works
    Performer = None
    PERFORMER_IMPORT_ERROR = exc

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# 1. Frozen P0 protocol and candidate space
# -----------------------------------------------------------------------------
DATASET = "Wheat2000"
TRAITS = ["TKW", "TESTW", "LENGTH", "WIDTH", "HARD", "PROT"]
SEED = 42
OUTER_SPLITS = 10
INNER_SPLITS = 3
EXPECTED_N = 2000
EXPECTED_SNPS = 33709

TARGET_CHUNK_SIZE = 128
PERFORMER_DIM = 256
NUM_HEADS = 8
PERFORMER_DEPTH = 4
BATCH_SIZE = 64
GRAD_CLIP = 1.0
MAX_EPOCHS = 150
EARLY_STOP_PATIENCE = 20
EARLY_STOP_MIN_DELTA = 1e-5
BASE_LR = 1e-5  # AdamW base lr, identical to the PerfVAE P0 protocol.
PROTOCOL_ID = "Wheat2000_P0_Performer_PerfVAE_aligned_onecycle_150e_20p_64b"
PREDICT_BATCH_SIZE = 128

# Shared PerfVAE P0 candidate grid: (OneCycleLR max_lr, dropout, AdamW weight_decay).
CANDIDATES: list[dict[str, Any]] = [
    {"candidate_id": "P01", "candidate_name": "historical_baseline", "max_lr": 5e-4, "dropout": 0.4, "weight_decay": 1e-5},
    {"candidate_id": "P02", "candidate_name": "lower_lr_lower_dropout", "max_lr": 3e-4, "dropout": 0.3, "weight_decay": 1e-5},
    {"candidate_id": "P03", "candidate_name": "lower_lr_higher_dropout", "max_lr": 3e-4, "dropout": 0.5, "weight_decay": 1e-5},
    {"candidate_id": "P04", "candidate_name": "low_lr_no_weight_decay", "max_lr": 1e-4, "dropout": 0.4, "weight_decay": 0.0},
    {"candidate_id": "P05", "candidate_name": "baseline_lr_higher_weight_decay", "max_lr": 5e-4, "dropout": 0.4, "weight_decay": 1e-4},
]

METRICS = ["Pearson", "R2", "MSE", "RMSE", "MAE", "Bias", "nRMSE"]


def inner_model_seed(outer_fold: int, inner_fold: int) -> int:
    # Same seed for every candidate within a given inner fold.
    return SEED + 1000 * int(outer_fold) + 10 * int(inner_fold)


def outer_refit_seed(outer_fold: int) -> int:
    return SEED + int(outer_fold)


# -----------------------------------------------------------------------------
# 2. Reproducibility, hashing, atomic outputs, and software audit
# -----------------------------------------------------------------------------
def seed_all(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def csv_write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def package_versions(device: torch.device) -> dict[str, Any]:
    def version(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except Exception:
            return "not-found"

    cuda_name = None
    if device.type == "cuda" and torch.cuda.is_available():
        cuda_name = torch.cuda.get_device_name(device)
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "performer_pytorch": version("performer-pytorch"),
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": cuda_name,
    }


# -----------------------------------------------------------------------------
# 3. Original Pure Performer architecture (candidate dropout is configurable)
# -----------------------------------------------------------------------------
class AdaptiveChunkedSNP_Performer(nn.Module):
    """Architecture retained from Performer_Wheat599_P0_NestedCV.py."""

    def __init__(
        self,
        snp_dim: int,
        target_chunk_size: int = TARGET_CHUNK_SIZE,
        performer_dim: int = PERFORMER_DIM,
        num_heads: int = NUM_HEADS,
        dropout: float = 0.3,
        depth: int = PERFORMER_DEPTH,
    ):
        super().__init__()
        if Performer is None:
            raise ImportError(
                "performer-pytorch is required. Install it with: pip install performer-pytorch"
            ) from PERFORMER_IMPORT_ERROR
        self.snp_dim = int(snp_dim)
        self.chunk_size = int(target_chunk_size)
        while self.chunk_size % int(num_heads) != 0:
            self.chunk_size += 1
        self.num_chunks = int(np.ceil(self.snp_dim / self.chunk_size))
        self.padding_needed = self.num_chunks * self.chunk_size - self.snp_dim

        self.chunk_norm = nn.LayerNorm(self.chunk_size)
        self.pos_emb = nn.Parameter(torch.randn(1, self.num_chunks, self.chunk_size))
        self.performer = Performer(
            dim=self.chunk_size,
            depth=int(depth),
            heads=int(num_heads),
            dim_head=self.chunk_size // int(num_heads),
            ff_dropout=float(dropout),
            attn_dropout=float(dropout),
            causal=False,
        )
        self.output_proj = nn.Sequential(
            nn.Linear(self.chunk_size * 2, int(performer_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        if self.padding_needed > 0:
            x = F.pad(x, (0, self.padding_needed))
        x = x.view(batch_size, self.num_chunks, self.chunk_size)
        x = self.chunk_norm(x) + self.pos_emb
        x = self.performer(x)
        x_t = x.transpose(1, 2)
        avg_features = self.avg_pool(x_t).squeeze(-1)
        max_features = self.max_pool(x_t).squeeze(-1)
        return self.output_proj(torch.cat([avg_features, max_features], dim=1))


class PurePerformerPredictor(nn.Module):
    def __init__(
        self,
        snp_dim: int,
        performer_dim: int = PERFORMER_DIM,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.encoder = AdaptiveChunkedSNP_Performer(
            snp_dim=snp_dim,
            target_chunk_size=TARGET_CHUNK_SIZE,
            performer_dim=performer_dim,
            num_heads=NUM_HEADS,
            dropout=dropout,
            depth=PERFORMER_DEPTH,
        )
        self.head = nn.Sequential(
            nn.Linear(performer_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


# -----------------------------------------------------------------------------
# 4. Shared manifest loading and strict validation (no fold regeneration)
# -----------------------------------------------------------------------------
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
            if np.isinf(X_check).any():
                raise RuntimeError(
                    f"{trait}: genotype matrix contains +/-Inf. NaN is permitted "
                    "and will be imputed within each training fold only."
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




# -----------------------------------------------------------------------------
# 5. Fold-safe preprocessing, DataLoaders, metrics, and prediction helpers
# -----------------------------------------------------------------------------
def fit_preprocessing(X_train_raw, y_train_raw, X_valid_raw=None, y_valid_raw=None, X_test_raw=None):
    """PerfVAE-matched, fold-local imputation and scaling; never fit on held-out rows."""
    Xtr_raw = np.asarray(X_train_raw, dtype=np.float32).copy()
    Xva_raw = None if X_valid_raw is None else np.asarray(X_valid_raw, dtype=np.float32).copy()
    Xte_raw = None if X_test_raw is None else np.asarray(X_test_raw, dtype=np.float32).copy()

    def check_matrix(X, label):
        if X is None:
            return
        if X.ndim != 2 or X.shape[1] != EXPECTED_SNPS:
            raise ValueError(f"{label}: expected [N,{EXPECTED_SNPS}] genotype matrix; got {X.shape}.")
        if np.isinf(X).any():
            raise ValueError(f"{label}: genotype matrix contains +/-Inf; only NaN is imputable.")

    check_matrix(Xtr_raw, "X_train")
    check_matrix(Xva_raw, "X_valid")
    check_matrix(Xte_raw, "X_test")
    ytr_raw = np.asarray(y_train_raw, dtype=np.float32).reshape(-1, 1)
    if not np.isfinite(ytr_raw).all():
        raise ValueError("Training phenotype contains NaN/Inf.")
    if y_valid_raw is not None:
        yva_raw = np.asarray(y_valid_raw, dtype=np.float32).reshape(-1, 1)
        if not np.isfinite(yva_raw).all():
            raise ValueError("Validation phenotype contains NaN/Inf.")
    else:
        yva_raw = None

    # Match PerfVAE P0's fold-local SimpleImputer implementation. The
    # keep_empty_features option preserves a marker that is all-NaN in the
    # current training fold; older sklearn versions fail explicitly rather
    # than silently dropping marker columns.
    all_missing = np.isnan(Xtr_raw).all(axis=0)
    try:
        imputer = SimpleImputer(strategy="most_frequent", keep_empty_features=True)
    except TypeError:  # older scikit-learn compatibility
        if np.any(all_missing):
            raise ValueError(
                "All-missing SNP columns found; upgrade scikit-learn to preserve "
                "the 33,709-marker dimension with keep_empty_features=True."
            )
        imputer = SimpleImputer(strategy="most_frequent")
    Xtr_imp = imputer.fit_transform(Xtr_raw).astype(np.float32, copy=False)
    Xva_imp = None if Xva_raw is None else imputer.transform(Xva_raw).astype(np.float32, copy=False)
    Xte_imp = None if Xte_raw is None else imputer.transform(Xte_raw).astype(np.float32, copy=False)
    if Xtr_imp.shape[1] != EXPECTED_SNPS or (Xva_imp is not None and Xva_imp.shape[1] != EXPECTED_SNPS) or (Xte_imp is not None and Xte_imp.shape[1] != EXPECTED_SNPS):
        raise RuntimeError("Fold-local genotype imputation changed the 33,709-marker dimension.")

    # Match PerfVAE P0 exactly: train-only MinMax scaling to [-1, 1].
    scaler_x = MinMaxScaler(feature_range=(-1, 1))
    Xtr = scaler_x.fit_transform(Xtr_imp).astype(np.float32, copy=False)
    Xva = None if Xva_imp is None else scaler_x.transform(Xva_imp).astype(np.float32, copy=False)
    Xte = None if Xte_imp is None else scaler_x.transform(Xte_imp).astype(np.float32, copy=False)

    scaler_y = StandardScaler()
    ytr = scaler_y.fit_transform(ytr_raw).astype(np.float32, copy=False)
    yva = None if yva_raw is None else scaler_y.transform(yva_raw).astype(np.float32, copy=False)

    return {
        "X_train": np.ascontiguousarray(Xtr, dtype=np.float32),
        "X_valid": None if Xva is None else np.ascontiguousarray(Xva, dtype=np.float32),
        "X_test": None if Xte is None else np.ascontiguousarray(Xte, dtype=np.float32),
        "y_train_scaled": np.ascontiguousarray(ytr, dtype=np.float32),
        "y_valid_scaled": None if yva is None else np.ascontiguousarray(yva, dtype=np.float32),
        "imputer": imputer,
        "all_missing_columns": np.flatnonzero(all_missing).astype(int).tolist(),
        "scaler_x": scaler_x,
        "scaler_y": scaler_y,
    }


def to_device(array, device):
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).to(device)


def prepare_gpu_split(Xtr, ytr, Xva, yva, device, label):
    started = time.perf_counter()
    prep = fit_preprocessing(Xtr, ytr, X_valid_raw=Xva, y_valid_raw=yva)
    cache = {k: to_device(prep[k], device) for k in ("X_train", "X_valid", "y_train_scaled", "y_valid_scaled")}
    cache["y_valid_raw"] = to_device(np.asarray(yva).reshape(-1,1), device)
    cache["imputer"] = prep["imputer"]
    cache["scaler_x"] = prep["scaler_x"]
    cache["scaler_y"] = prep["scaler_y"]
    cache["all_missing_columns"] = prep["all_missing_columns"]
    cache["cache_bytes"] = sum(v.numel()*v.element_size() for v in cache.values() if isinstance(v, torch.Tensor))
    print(f"    [GPU CACHE] {label}: {cache['cache_bytes']/1024**2:.1f} MiB; preprocess+transfer={time.perf_counter()-started:.2f}s", flush=True)
    return cache

def safe_train_batch_size(n_train: int, preferred: int = BATCH_SIZE) -> int:
    """Avoid a singleton final minibatch because the source head uses BatchNorm1d."""
    bs = min(int(preferred), int(n_train))
    while bs > 2 and n_train % bs == 1:
        bs -= 1
    if bs < 2:
        raise ValueError(f"Performer requires at least 2 training observations; got {n_train}.")
    return bs


def new_shuffle_generator(seed):
    # The Wheat599 source passes a CPU generator seeded with the model seed to DataLoader.
    return torch.Generator(device="cpu").manual_seed(int(seed))


def dataloader_compatible_permutation(n, generator):
    # DataLoader iterator base seed, RandomSampler permutation, final empty remainder.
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


def make_optimizer_scheduler(model, candidate: dict[str, Any], n_samples: int, epochs: int):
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


def train_one_epoch(model, X, y, optimizer, scheduler, generator, batch_size):
    model.train()
    n = len(X)
    order = dataloader_compatible_permutation(n, generator).to(X.device)
    loss_sum = torch.zeros((), dtype=torch.float64, device=X.device)
    used = 0
    for start in range(0, n, batch_size):
        if n - start < 2:
            break  # PerfVAE batch_plan drops a final singleton batch
        indices = order[start:start+batch_size]
        bx, by = X.index_select(0,indices), y.index_select(0,indices)
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(bx), by.reshape(-1,1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()  # PerfVAE-equivalent per-mini-batch OneCycleLR stepping
        loss_sum.add_(loss.detach().to(torch.float64)*len(bx))
        used += len(bx)
    value = float((loss_sum/max(used, 1)).item())
    if not np.isfinite(value):
        raise FloatingPointError("Non-finite Performer training loss.")
    return value


@torch.no_grad()
def predict_scaled(model, X, batch_size=PREDICT_BATCH_SIZE):
    model.eval()
    return torch.cat([model(X[start:start+batch_size]).reshape(-1,1) for start in range(0,len(X),batch_size)],dim=0)


def calculate_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    sd = float(np.std(y_true, ddof=1)) if len(y_true) > 1 else np.nan
    if len(y_true) > 1 and np.std(y_true) > 1e-12 and np.std(y_pred) > 1e-12:
        pearson = float(stats.pearsonr(y_true, y_pred)[0])
    else:
        pearson = float("nan")
    return {
        "Pearson": pearson,
        "R2": float(r2_score(y_true, y_pred)),
        "MSE": mse,
        "RMSE": rmse,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "Bias": float(np.mean(y_pred - y_true)),
        "nRMSE": float(rmse / sd) if np.isfinite(sd) and sd > 1e-12 else float("nan"),
    }


def pearson_torch(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Pearson correlation computed on-device without copying prediction vectors to CPU."""
    x = y_true.reshape(-1).to(dtype=torch.float64)
    y = y_pred.reshape(-1).to(dtype=torch.float64)
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.sqrt(torch.sum(x * x) * torch.sum(y * y))
    if not torch.isfinite(denom) or float(denom.item()) <= 1e-24:
        return float("nan")
    value = torch.sum(x * y) / denom
    return float(value.item()) if torch.isfinite(value) else float("nan")


def build_model(dropout: float, device: torch.device) -> PurePerformerPredictor:
    return PurePerformerPredictor(
        snp_dim=EXPECTED_SNPS,
        performer_dim=PERFORMER_DIM,
        dropout=float(dropout),
    ).to(device)


# -----------------------------------------------------------------------------
# 6. Inner-fold candidate training with original-scale RMSE early stopping
# -----------------------------------------------------------------------------
def fit_inner_candidate(
    prep: dict[str, Any],
    outer_fold: int,
    inner_fold: int,
    candidate: dict[str, Any],
    device: torch.device,
    max_epochs: int,
    patience: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed = inner_model_seed(outer_fold, inner_fold)
    seed_all(seed)
    generator = new_shuffle_generator(seed)
    y_mean = float(prep["scaler_y"].mean_[0])
    y_scale = float(prep["scaler_y"].scale_[0])

    model = build_model(float(candidate["dropout"]), device)
    # PerfVAE-aligned: AdamW(base lr) + OneCycleLR(max_lr) stepped per mini-batch.
    optimizer, scheduler, actual_batch, steps_per_epoch = make_optimizer_scheduler(
        model, candidate, len(prep["X_train"]), max_epochs
    )

    best_val_scaled_mse = np.inf
    best_val_rmse_raw = np.inf
    best_val_pearson = float("nan")
    best_epoch = 0
    wait = 0
    stopped_epoch = 0
    history: list[dict[str, Any]] = []
    started = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        lr_used = float(optimizer.param_groups[0]["lr"])
        train_mse_scaled = train_one_epoch(model, prep["X_train"], prep["y_train_scaled"], optimizer, scheduler, generator, actual_batch)
        val_pred_scaled = predict_scaled(model, prep["X_valid"])
        val_mse_t = (val_pred_scaled.double() - prep["y_valid_scaled"].double()).square().mean()
        val_rmse_t = (val_pred_scaled.double().mul(y_scale).add(y_mean) - prep["y_valid_raw"].double()).square().mean().sqrt()
        val_mse_scaled, val_rmse_raw = torch.stack((val_mse_t, val_rmse_t)).cpu().tolist()
        val_pearson = pearson_torch(prep["y_valid_raw"], val_pred_scaled * y_scale + y_mean)
        if not np.isfinite(val_mse_scaled) or not np.isfinite(val_rmse_raw):
            raise FloatingPointError("Non-finite inner validation metrics.")
        # OneCycleLR advances inside train_one_epoch; early stopping and candidate
        # selection follow PerfVAE P0 (original-scale inner-validation RMSE).
        lr_next = float(optimizer.param_groups[0]["lr"])

        improved = np.isfinite(val_rmse_raw) and (val_rmse_raw < best_val_rmse_raw - EARLY_STOP_MIN_DELTA)
        if improved:
            best_val_scaled_mse = val_mse_scaled
            best_val_rmse_raw = val_rmse_raw
            best_val_pearson = val_pearson
            best_epoch = epoch
            wait = 0
        else:
            wait += 1

        history.append({
            "Candidate_ID": candidate["candidate_id"],
            "Outer_Fold": outer_fold,
            "Inner_Fold": inner_fold,
            "Epoch": epoch,
            "Train_MSE_Scaled": train_mse_scaled,
            "Val_MSE_Scaled": val_mse_scaled,
            "Val_RMSE_Original": val_rmse_raw,
            "Val_Pearson_Original": val_pearson,
            "Learning_Rate_Used": lr_used,
            "Learning_Rate_Next": lr_next,
            "Improved": bool(improved),
            "Wait": wait,
        })
        stopped_epoch = epoch
        if epoch == 1 or epoch % 25 == 0 or wait >= patience:
            print(
                f"      {candidate['candidate_id']} | inner {inner_fold}/3 | "
                f"epoch {epoch:03d}/{max_epochs} | val RMSE={val_rmse_raw:.6f} | "
                f"best={best_val_rmse_raw:.6f} @ {best_epoch} | lr={lr_used:.2e} | wait={wait}/{patience}",
                flush=True,
            )
        if wait >= patience:
            break

    elapsed = time.perf_counter() - started
    if best_epoch <= 0 or not np.isfinite(best_val_rmse_raw):
        raise RuntimeError(
            f"No finite inner-validation result: outer={outer_fold}, inner={inner_fold}, "
            f"candidate={candidate['candidate_id']}"
        )

    result = {
        "Candidate_ID": candidate["candidate_id"],
        "Candidate_Name": candidate["candidate_name"],
        "Outer_Fold": outer_fold,
        "Inner_Fold": inner_fold,
        "Max_LR": float(candidate["max_lr"]),
        "Dropout": float(candidate["dropout"]),
        "Weight_Decay": float(candidate["weight_decay"]),
        "Inner_Train_N": int(len(prep["X_train"])),
        "Inner_Valid_N": int(len(prep["X_valid"])),
        "Best_Val_RMSE_Original": float(best_val_rmse_raw),
        "Best_Val_Pearson_Original": float(best_val_pearson),
        "Best_Val_MSE_Scaled": float(best_val_scaled_mse),
        "Best_Epoch": int(best_epoch),
        "Stopped_Epoch": int(stopped_epoch),
        "Actual_Batch_Size": int(actual_batch),
        "Training_Seconds": float(elapsed),
        "Inner_Model_Seed": int(seed),
        "All_Missing_SNP_Columns": prep["all_missing_columns"],
        "Scheduler": "OneCycleLR",
        "Base_LR": BASE_LR,
        "Steps_Per_Epoch": int(steps_per_epoch),
        "Final_Learning_Rate": float(optimizer.param_groups[0]["lr"]),
    }

    del model, optimizer, scheduler, val_pred_scaled, val_mse_t, val_rmse_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return result, history


def evaluate_candidates(
    task: dict[str, Any],
    trait: str,
    outer_fold: int,
    fold_dir: Path,
    device: torch.device,
    n_trials: int,
    max_epochs: int,
    patience: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidate_rows: list[dict[str, Any]] = []
    inner_rows: list[dict[str, Any]] = []
    epoch_rows: list[dict[str, Any]] = []

    split_cache = {}
    for inner_fold in range(1, INNER_SPLITS+1):
        idx = task["inner"][outer_fold][inner_fold]
        rows = task["source_rows"]
        X = task["X_full"]
        y = task["y"]
        split_cache[inner_fold] = prepare_gpu_split(
            X[rows[idx["train"]]], y[idx["train"]],
            X[rows[idx["valid"]]], y[idx["valid"]], device,
            f"{trait}/O{outer_fold:02d}/I{inner_fold:02d}")
    print(f"  [GPU CACHE READY] {sum(v['cache_bytes'] for v in split_cache.values())/1024**2:.1f} MiB; reused across {n_trials} candidates", flush=True)

    for candidate in CANDIDATES[:n_trials]:
        print(
            f"  [CANDIDATE] {candidate['candidate_id']} | "
            f"max_lr={candidate['max_lr']:.2e}, dropout={candidate['dropout']}, "
            f"wd={candidate['weight_decay']:.2e}", flush=True
        )
        for inner_fold in range(1, INNER_SPLITS + 1):
            result, history = fit_inner_candidate(
                split_cache[inner_fold], outer_fold, inner_fold, candidate, device, max_epochs, patience
            )
            inner_rows.append(result)
            epoch_rows.extend(history)

        this = [r for r in inner_rows if r["Candidate_ID"] == candidate["candidate_id"]]
        values = np.asarray([r["Best_Val_RMSE_Original"] for r in this], dtype=float)
        pearsons = np.asarray([r["Best_Val_Pearson_Original"] for r in this], dtype=float)
        finite_pearsons = pearsons[np.isfinite(pearsons)]
        candidate_rows.append({
            "Candidate_ID": candidate["candidate_id"],
            "Candidate_Name": candidate["candidate_name"],
            "Max_LR": float(candidate["max_lr"]),
            "Dropout": float(candidate["dropout"]),
            "Weight_Decay": float(candidate["weight_decay"]),
            "Inner_Folds": int(len(values)),
            "Inner_RMSE_Mean": float(np.mean(values)),
            "Inner_RMSE_SD": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
            "Inner_Pearson_Mean": float(np.mean(finite_pearsons)) if len(finite_pearsons) else float("nan"),
            "Inner_Best_Epoch_Median": int(np.median([r["Best_Epoch"] for r in this])),
            "Inner_Training_Seconds": float(np.sum([r["Training_Seconds"] for r in this])),
        })

    # Exact PerfVAE P0 selection: minimum mean RMSE; mean Pearson is consulted
    # only when RMSE differs by no more than 1e-12; Candidate_ID is final tie-break.
    from functools import cmp_to_key

    def compare_candidates(a, b):
        ra, rb = float(a["Inner_RMSE_Mean"]), float(b["Inner_RMSE_Mean"])
        if abs(ra - rb) > 1e-12:
            return -1 if ra < rb else 1
        pa, pb = float(a["Inner_Pearson_Mean"]), float(b["Inner_Pearson_Mean"])
        if not np.isfinite(pa):
            pa = -float("inf")
        if not np.isfinite(pb):
            pb = -float("inf")
        if pa != pb:
            return -1 if pa > pb else 1
        return (str(a["Candidate_ID"]) > str(b["Candidate_ID"])) - (str(a["Candidate_ID"]) < str(b["Candidate_ID"]))

    candidate_df = pd.DataFrame(
        sorted(candidate_rows, key=cmp_to_key(compare_candidates))
    ).reset_index(drop=True)
    candidate_df["Selection_Rank"] = np.arange(1, len(candidate_df) + 1)
    candidate_df["Selected"] = False
    candidate_df.loc[0, "Selected"] = True
    inner_df = pd.DataFrame(inner_rows)
    epoch_df = pd.DataFrame(epoch_rows)

    csv_write(candidate_df, fold_dir / "candidate_results.csv")
    csv_write(inner_df, fold_dir / "inner_fold_results.csv")
    csv_write(epoch_df, fold_dir / "inner_epoch_history.csv")
    split_cache.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return candidate_df, inner_df, epoch_df


# -----------------------------------------------------------------------------
# 7. Outer refit: full outer-training partition, no outer validation split
# -----------------------------------------------------------------------------
def fit_outer_refit(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    candidate: dict[str, Any],
    refit_epochs: int,
    seed: int,
    device: torch.device,
) -> tuple[PurePerformerPredictor, list[dict[str, Any]], int, int]:
    """PerfVAE-aligned refit: fixed epoch budget, fresh OneCycleLR for that horizon."""
    seed_all(seed)
    generator = new_shuffle_generator(seed)
    model = build_model(float(candidate["dropout"]), device)
    optimizer, scheduler, actual_batch, steps_per_epoch = make_optimizer_scheduler(
        model, candidate, len(y_train), int(refit_epochs)
    )
    history: list[dict[str, Any]] = []
    for epoch in range(1, int(refit_epochs) + 1):
        lr_used = float(optimizer.param_groups[0]["lr"])
        train_mse = train_one_epoch(model, X_train, y_train, optimizer, scheduler, generator, actual_batch)
        history.append({
            "Epoch": epoch,
            "Learning_Rate": float(lr_used),
            "Train_MSE_Scaled": float(train_mse),
        })
        if epoch == 1 or epoch % 25 == 0 or epoch == int(refit_epochs):
            print(
                f"    Outer refit epoch {epoch:03d}/{int(refit_epochs)} | "
                f"train MSE={train_mse:.6f} | lr={lr_used:.2e}", flush=True
            )
    return model, history, actual_batch, steps_per_epoch


# -----------------------------------------------------------------------------
# 8. One outer fold
# -----------------------------------------------------------------------------
def run_outer_fold(
    task: dict[str, Any],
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
) -> tuple[dict[str, Any], pd.DataFrame]:
    fold_dir = trait_dir / f"outer_fold_{outer_fold:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    result_path = fold_dir / "best_params_and_fold_result.json"
    pred_path = fold_dir / "outer_test_predictions.csv"

    if result_path.is_file() and pred_path.is_file() and not no_resume:
        old = json.loads(result_path.read_text(encoding="utf-8"))
        if old.get("run_signature") != run_signature:
            raise RuntimeError(
                f"Existing {fold_dir} has a different run signature; use a new --out-root."
            )
        print(f"[RESUME] {trait}/O{outer_fold:02d} already complete.", flush=True)
        return old, pd.read_csv(pred_path)

    outer = task["outer"][outer_fold]
    train_idx, test_idx = outer["train"], outer["test"]
    print("\n" + "=" * 108, flush=True)
    print(
        f"Performer P0 | Wheat2000 | {trait} | OUTER FOLD {outer_fold}/{OUTER_SPLITS} "
        f"| train={len(train_idx)} test={len(test_idx)}", flush=True
    )
    print("=" * 108, flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    fold_started = time.perf_counter()

    candidate_df, inner_df, epoch_df = evaluate_candidates(
        task, trait, outer_fold, fold_dir, device, n_trials, max_epochs, patience
    )
    best_row = candidate_df.iloc[0].to_dict()
    selected = next(c for c in CANDIDATES[:n_trials] if c["candidate_id"] == best_row["Candidate_ID"])
    selected_inner = inner_df[inner_df["Candidate_ID"] == selected["candidate_id"]].sort_values("Inner_Fold")
    best_epochs = selected_inner["Best_Epoch"].astype(int).to_numpy()
    refit_epochs = max(1, min(max_epochs, int(np.median(best_epochs))))
    X_full = task["X_full"]
    source_rows = task["source_rows"]
    Xtr_raw = np.asarray(X_full[source_rows[train_idx]], dtype=np.float32)
    Xte_raw = np.asarray(X_full[source_rows[test_idx]], dtype=np.float32)
    ytr_raw = task["y"][train_idx].astype(np.float32)
    yte = task["y"][test_idx].astype(np.float64)

    prep = fit_preprocessing(Xtr_raw, ytr_raw, X_test_raw=Xte_raw)
    for key in ("X_train", "X_test", "y_train_scaled"):
        prep[key] = to_device(prep[key], device)
    del Xtr_raw, Xte_raw
    refit_seed = outer_refit_seed(outer_fold)
    model, refit_history, actual_batch, refit_steps_per_epoch = fit_outer_refit(
        prep["X_train"], prep["y_train_scaled"], selected, refit_epochs, refit_seed, device
    )
    pred_scaled = predict_scaled(model, prep["X_test"]).detach().cpu().numpy().astype(np.float64).reshape(-1)
    y_pred = prep["scaler_y"].inverse_transform(pred_scaled.reshape(-1, 1)).reshape(-1)
    fold_metrics = calculate_metrics(yte, y_pred)

    csv_write(pd.DataFrame(refit_history), fold_dir / "outer_refit_training_history.csv")
    pred_df = pd.DataFrame({
        "dataset": DATASET,
        "trait": trait,
        "model": "Performer",
        "outer_fold": outer_fold,
        "aligned_index_0based": test_idx.astype(int),
        "source_row_index_0based": source_rows[test_idx].astype(int),
        "sample_id": task["sample_ids"][test_idx].astype(str),
        "observed": yte.astype(float),
        "predicted": y_pred.astype(float),
        "residual_pred_minus_observed": (y_pred - yte).astype(float),
    }).sort_values("aligned_index_0based").reset_index(drop=True)
    csv_write(pred_df, pred_path)

    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_memory_mib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
    else:
        peak_memory_mib = float("nan")
    elapsed = float(time.perf_counter() - fold_started)

    # Record outer membership and exact inner membership for this method/fold.
    member_rows = []
    for subset, inds in (("OuterTrain", train_idx), ("OuterTest", test_idx)):
        for idx in inds:
            member_rows.append({
                "Trait": trait,
                "Outer_Fold": outer_fold,
                "Inner_Fold": "",
                "Set": subset,
                "Aligned_Index_0Based": int(idx),
                "Source_Row_Index_0Based": int(source_rows[idx]),
                "Sample_ID": str(task["sample_ids"][idx]),
            })
    for inner_fold in range(1, INNER_SPLITS + 1):
        for subset, inds in (("InnerTrain", task["inner"][outer_fold][inner_fold]["train"]),
                             ("InnerValid", task["inner"][outer_fold][inner_fold]["valid"])):
            for idx in inds:
                member_rows.append({
                    "Trait": trait,
                    "Outer_Fold": outer_fold,
                    "Inner_Fold": inner_fold,
                    "Set": subset,
                    "Aligned_Index_0Based": int(idx),
                    "Source_Row_Index_0Based": int(source_rows[idx]),
                    "Sample_ID": str(task["sample_ids"][idx]),
                })
    csv_write(pd.DataFrame(member_rows), fold_dir / "fold_membership.csv")

    if save_models:
        checkpoint = {
            "model": "Performer",
            "dataset": DATASET,
            "trait": trait,
            "outer_fold": outer_fold,
            "model_state_dict": model.state_dict(),
            "selected_candidate": selected,
            "refit_epochs": refit_epochs,
            "outer_refit_seed": refit_seed,
            "refit_scheduler": "OneCycleLR rebuilt for refit_epochs",
            "refit_steps_per_epoch": int(refit_steps_per_epoch),
            "architecture": {
                "target_chunk_size": TARGET_CHUNK_SIZE,
                "num_chunks": int(model.encoder.num_chunks),
                "padding_needed": int(model.encoder.padding_needed),
                "performer_internal_dim": int(model.encoder.chunk_size),
                "performer_output_dim": PERFORMER_DIM,
                "heads": NUM_HEADS,
                "depth": PERFORMER_DEPTH,
                "dim_head": TARGET_CHUNK_SIZE // NUM_HEADS,
            },
            "preprocessing": {
                "imputer_statistics": prep["imputer"].statistics_,
                "all_missing_columns": prep["all_missing_columns"],
                "scaler_x_data_min": prep["scaler_x"].data_min_,
                "scaler_x_data_max": prep["scaler_x"].data_max_,
                "scaler_x_scale": prep["scaler_x"].scale_,
                "scaler_x_min": prep["scaler_x"].min_,
                "scaler_y_mean": prep["scaler_y"].mean_,
                "scaler_y_scale": prep["scaler_y"].scale_,
                "x_scaling_range": [-1.0, 1.0],
            },
            "run_signature": run_signature,
        }
        tmp_model_path = fold_dir / "Performer_best_outer_refit.pt.tmp"
        torch.save(checkpoint, tmp_model_path)
        os.replace(tmp_model_path, fold_dir / "Performer_best_outer_refit.pt")

    result = {
        "dataset": DATASET,
        "model": "Performer",
        "trait": trait,
        "outer_fold": outer_fold,
        "run_signature": run_signature,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_snps": EXPECTED_SNPS,
        "target_chunk_size": TARGET_CHUNK_SIZE,
        "num_chunks": int(model.encoder.num_chunks),
        "padding_needed": int(model.encoder.padding_needed),
        "performer_internal_dim": int(model.encoder.chunk_size),
        "performer_output_dim": PERFORMER_DIM,
        "heads": NUM_HEADS,
        "depth": PERFORMER_DEPTH,
        "dim_head": TARGET_CHUNK_SIZE // NUM_HEADS,
        "selected_candidate_id": selected["candidate_id"],
        "selected_candidate_name": selected["candidate_name"],
        "selected_max_lr": float(selected["max_lr"]),
        "selected_dropout": float(selected["dropout"]),
        "selected_weight_decay": float(selected["weight_decay"]),
        "inner_mean_RMSE": float(best_row["Inner_RMSE_Mean"]),
        "inner_sd_RMSE": float(best_row["Inner_RMSE_SD"]),
        "inner_mean_Pearson": float(best_row["Inner_Pearson_Mean"]),
        "selection_rule": "minimum mean 3-fold inner-validation RMSE; mean Pearson breaks only an RMSE tie within 1e-12, then candidate ID",
        "selected_inner_best_epochs": best_epochs.astype(int).tolist(),
        "final_refit_epochs": int(refit_epochs),
        "batch_size": BATCH_SIZE,
        "actual_refit_batch_size": int(actual_batch),
        "max_epochs": int(max_epochs),
        "candidate_count": int(n_trials),
        "execution_device": device.type,
        "protocol_id": PROTOCOL_ID,
        "early_stopping_monitor": "original-scale validation RMSE",
        "early_stopping_min_delta": EARLY_STOP_MIN_DELTA,
        "early_stop_patience": int(patience),
        "scheduler": f"OneCycleLR(max_lr=candidate max_lr; base AdamW lr={BASE_LR}; PyTorch defaults), stepped per mini-batch",
        "outer_refit_scheduler": "OneCycleLR rebuilt for the median best inner epoch; no outer validation split",
        "optimizer": "AdamW",
        "loss": "MSE on fold-standardized phenotype",
        "gradient_clip": GRAD_CLIP,
        "selection_metric": "minimum mean 3-fold inner-validation RMSE; mean Pearson breaks only an RMSE tie within 1e-12",
        "inner_model_seed_rule": "42 + 1000*outer_fold + 10*inner_fold; same seed for all candidates in each inner fold",
        "outer_refit_model_seed": int(refit_seed),
        "preprocessing": "SimpleImputer(strategy=most_frequent) + MinMaxScaler(X, feature_range=(-1,1)) + StandardScaler(y), each fitted on current training partition only; -1 remains a valid observed genotype code",
        "all_missing_snp_columns_in_outer_train": prep["all_missing_columns"],
        "metrics": fold_metrics,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "total_params_M": total_params / 1e6,
        "training_seconds_including_inner_search_and_refit": elapsed,
        "peak_gpu_memory_MiB": peak_memory_mib,
        "refit_steps_per_epoch": int(refit_steps_per_epoch),
        "manifest_identity": {
            "sample_order_sha256": task["config"].get("sample_order_sha256"),
            "marker_order_sha256": task["config"].get("marker_order_sha256"),
            "genotype_source_sha256": task["config"].get("genotype_source_sha256"),
            "phenotype_source_sha256": task["config"].get("phenotype_source_sha256"),
        },
    }
    json_write(result_path, result)

    print(
        f"[OUTER RESULT] Performer/{trait}/O{outer_fold:02d} "
        f"r={fold_metrics['Pearson']:.4f}, RMSE={fold_metrics['RMSE']:.6f}, "
        f"nRMSE={fold_metrics['nRMSE']:.5f}; selected={selected['candidate_id']}; "
        f"refit_epochs={refit_epochs}", flush=True
    )

    del model, prep, candidate_df, inner_df, epoch_df
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return result, pred_df


# -----------------------------------------------------------------------------
# 9. Environment summaries and runner
# -----------------------------------------------------------------------------
def summarize_trait(
    trait: str,
    trait_dir: Path,
    results: list[dict[str, Any]],
    pred_df: pd.DataFrame,
    complete: bool,
) -> dict[str, Any]:
    fold_rows = []
    for r in results:
        row = {k: v for k, v in r.items() if k not in {"metrics", "manifest_identity"}}
        row.update(r["metrics"])
        fold_rows.append(row)
    fold_df = pd.DataFrame(fold_rows).sort_values("outer_fold") if fold_rows else pd.DataFrame()
    csv_write(fold_df, trait_dir / ("fold_results.csv" if complete else "fold_results_PARTIAL.csv"))
    if len(fold_df):
        hp_cols = [
            "outer_fold", "selected_candidate_id", "selected_candidate_name",
            "selected_max_lr", "selected_dropout", "selected_weight_decay",
            "inner_mean_RMSE", "inner_sd_RMSE", "selected_inner_best_epochs",
            "final_refit_epochs",
        ]
        hp_cols = [c for c in hp_cols if c in fold_df.columns]
        csv_write(fold_df[hp_cols], trait_dir / "best_hyperparameters.csv")

    if len(pred_df) and (pred_df["sample_id"].duplicated().any() or (complete and len(pred_df) != EXPECTED_N)):
        raise RuntimeError("Invalid OOF sample coverage or duplicated sample IDs.")
    if len(pred_df):
        pred_df = pred_df.sort_values("aligned_index_0based").reset_index(drop=True)
    csv_write(pred_df, trait_dir / ("oof_predictions.csv" if complete else "oof_predictions_PARTIAL.csv"))

    summary: dict[str, Any] = {
        "Dataset": DATASET,
        "Model": "Performer",
        "Trait": trait,
        "N": int(pred_df["sample_id"].nunique()) if len(pred_df) else 0,
        "SNPs": EXPECTED_SNPS,
        "Outer_Folds_Completed": int(len(fold_df)),
        "Outer_Folds_Expected": OUTER_SPLITS,
        "Complete_10Fold_Result": bool(complete),
        "Protocol_ID": PROTOCOL_ID,
        "Formal_Training_Settings": bool(len(fold_df) and (fold_df["batch_size"] == BATCH_SIZE).all() and (fold_df["max_epochs"] == MAX_EPOCHS).all() and (fold_df["early_stop_patience"] == EARLY_STOP_PATIENCE).all() and (fold_df["early_stopping_min_delta"] == EARLY_STOP_MIN_DELTA).all() and (fold_df["candidate_count"] == 5).all() and (fold_df["execution_device"] == "cuda").all()),
        "Chunk_Size": TARGET_CHUNK_SIZE,
        "Performer_Internal_Dim": TARGET_CHUNK_SIZE,
        "Performer_Output_Dim": PERFORMER_DIM,
        "Heads": NUM_HEADS,
        "Depth": PERFORMER_DEPTH,
        "Batch_Size": BATCH_SIZE,
        "Max_Epochs": int(fold_df["max_epochs"].iloc[0]) if len(fold_df) else MAX_EPOCHS,
        "Early_Stop_Patience": int(fold_df["early_stop_patience"].iloc[0]) if len(fold_df) else EARLY_STOP_PATIENCE,
        "Optimizer": "AdamW",
        "Scheduler": f"OneCycleLR(max_lr=candidate max_lr; PyTorch defaults), stepped per mini-batch; refit uses a fresh OneCycleLR over the median best epoch",
        "Selection": "minimum mean 3-fold inner-validation RMSE in original phenotype units",
        "Preprocessing": "Fold-wise most-frequent imputation + MinMaxScaler(X, [-1,1]) + StandardScaler(y)",
    }
    for metric in METRICS:
        if len(fold_df) and metric in fold_df:
            summary[f"{metric}_Mean"] = float(fold_df[metric].mean())
            summary[f"{metric}_SD"] = float(fold_df[metric].std(ddof=1)) if len(fold_df) > 1 else float("nan")
        else:
            summary[f"{metric}_Mean"] = float("nan")
            summary[f"{metric}_SD"] = float("nan")
    if len(pred_df):
        pooled = calculate_metrics(pred_df["observed"].to_numpy(), pred_df["predicted"].to_numpy())
        for metric, value in pooled.items():
            summary[f"OOF_{metric}"] = float(value)
    if len(fold_df):
        summary["Selected_Candidate_Counts"] = fold_df["selected_candidate_id"].value_counts().to_dict()
        summary["Final_Refit_Epoch_Mean"] = float(fold_df["final_refit_epochs"].mean())
        summary["Final_Refit_Epoch_SD"] = float(fold_df["final_refit_epochs"].std(ddof=1)) if len(fold_df) > 1 else float("nan")
        summary["Total_Params_M"] = float(fold_df["total_params_M"].median())
        summary["Training_Seconds_Mean"] = float(fold_df["training_seconds_including_inner_search_and_refit"].mean())
        summary["Peak_GPU_Memory_MiB_Max"] = float(fold_df["peak_gpu_memory_MiB"].max())
    json_write(trait_dir / "summary.json", summary)
    csv_write(pd.DataFrame([summary]), trait_dir / ("summary.csv" if complete else "summary_PARTIAL.csv"))
    return summary


def run_trait(
    task: dict[str, Any],
    trait: str,
    out_root: Path,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    trait_dir = out_root / "Performer" / DATASET / trait
    trait_dir.mkdir(parents=True, exist_ok=True)

    protocol = {
        "dataset": DATASET,
        "model": "Performer",
        "trait": trait,
        "source_implementation": "Performer_Wheat599_P0_NestedCV.py architecture and candidates; Cropformer_Wheat2000_P0_NestedCV_GPU_Optimized.py manifest and GPU caching; DNNGP_Wheat2000_P0_NestedCV.py matched training budget.",
        "protocol_id": PROTOCOL_ID,
        "seed": SEED,
        "outer_cv": "shared immutable manifest; 10 folds; seed=42",
        "inner_cv": "shared immutable manifest; 3 folds within each outer-training partition",
        "candidate_budget": f"{args.n_trials} candidates x 3 inner folds per outer fold",
        "candidate_configurations": CANDIDATES[:args.n_trials],
        "fixed_architecture": {
            "target_chunk_size": TARGET_CHUNK_SIZE,
            "num_chunks_for_33709_snps": int(np.ceil(EXPECTED_SNPS / TARGET_CHUNK_SIZE)),
            "padding_needed": int(np.ceil(EXPECTED_SNPS / TARGET_CHUNK_SIZE) * TARGET_CHUNK_SIZE - EXPECTED_SNPS),
            "performer_internal_token_dim": TARGET_CHUNK_SIZE,
            "performer_output_representation_dim": PERFORMER_DIM,
            "heads": NUM_HEADS,
            "depth": PERFORMER_DEPTH,
            "dim_head": TARGET_CHUNK_SIZE // NUM_HEADS,
            "prediction_head": "256 -> 128 -> 64 -> 1; BatchNorm1d(128); GELU; dropout",
        },
        "fixed_training": {
            "batch_size": BATCH_SIZE,
            "gradient_clip": GRAD_CLIP,
            "max_epochs": args.max_epochs,
            "early_stopping_monitor": "inner-validation RMSE in original phenotype units",
            "early_stopping_patience": args.patience,
            "early_stopping_min_delta": EARLY_STOP_MIN_DELTA,
            "optimizer": "AdamW",
            "loss": "MSE on standardized phenotype",
            "scheduler": {
                "name": "OneCycleLR",
                "max_lr": "candidate max_lr",
                "base_lr": BASE_LR,
                "pct_start": "PyTorch default (0.3)",
                "div_factor": "PyTorch default (25.0)",
                "final_div_factor": "PyTorch default (1e4)",
                "stepping": "per mini-batch",
            },
            "outer_refit_scheduler": "OneCycleLR rebuilt for the median best inner epoch; no LR trajectory replay",
            "optimizer_rationale": "PerfVAE-aligned P0 protocol: AdamW(base lr=1e-5) + OneCycleLR(max_lr) + gradient clipping; candidate grid P01-P05 shared with PerfVAE.",
        },
        "selection_rule": "minimum mean 3-fold inner-validation RMSE in original phenotype units; mean Pearson breaks only an RMSE tie within 1e-12; candidate ID breaks any remaining tie",
        "final_refit_rule": "train on the complete outer-training partition for the median selected-candidate best epoch across the three inner folds",
        "preprocessing": "SimpleImputer(strategy=most_frequent) + MinMaxScaler(X, feature_range=(-1,1)) + StandardScaler(y), each fitted independently within each inner-training and outer-training partition; -1 retained as a valid genotype value",
        "model_seed_rules": {
            "inner": "42 + 1000*outer_fold + 10*inner_fold; same seed for all candidates in each inner fold",
            "outer_refit": "42 + outer_fold",
        },
        "manifest_identity": {
            "sample_order_sha256": task["config"].get("sample_order_sha256"),
            "marker_order_sha256": task["config"].get("marker_order_sha256"),
            "genotype_source_sha256": task["config"].get("genotype_source_sha256"),
            "phenotype_source_sha256": task["config"].get("phenotype_source_sha256"),
        },
        "execution": {"gpu_resident": True, "precision": "FP32", "AMP": False, "TF32": False, "device": str(device)},
        "software": package_versions(device),
        "code_sha256": sha256_file(Path(__file__).resolve()),
        "outer_manifest_sha256": sha256_file(task["paths"]["outer"]),
        "inner_manifest_sha256": sha256_file(task["paths"]["inner"]),
    }
    signature = sha256_json(protocol)
    protocol["run_signature"] = signature
    meta_path = trait_dir / "run_protocol.json"
    if meta_path.is_file():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old.get("run_signature") != signature:
            raise RuntimeError(f"Existing {meta_path} has a different protocol signature; use a new --out-root.")
    else:
        json_write(meta_path, protocol)

    csv_write(pd.DataFrame(CANDIDATES[:args.n_trials]), trait_dir / "candidate_configurations.csv")
    csv_write(pd.read_csv(task["paths"]["outer"]), trait_dir / "SharedManifest_OuterFolds.csv")
    csv_write(pd.read_csv(task["paths"]["inner"]), trait_dir / "SharedManifest_InnerFolds.csv")

    for outer_fold in range(1, args.max_outer_folds + 1):
        run_outer_fold(
            task, trait, outer_fold, trait_dir, device, signature,
            args.n_trials, args.max_epochs, args.patience,
            not args.no_save_models, args.no_resume,
        )
        completed_results: list[dict[str, Any]] = []
        pred_frames: list[pd.DataFrame] = []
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

    completed_results = []
    pred_frames = []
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
            f"[SUMMARY] Performer/{trait}: r={summary['Pearson_Mean']:.4f}±{summary['Pearson_SD']:.4f}; "
            f"RMSE={summary['RMSE_Mean']:.6f}±{summary['RMSE_SD']:.6f}; "
            f"selected={summary.get('Selected_Candidate_Counts', {})}", flush=True
        )
    else:
        print(f"[INCOMPLETE] Performer/{trait}: {len(completed_results)}/10 outer folds complete.", flush=True)
    return summary


# -----------------------------------------------------------------------------
# 10. CLI and main
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest-root", required=True, help="Exact complete six-trait Wheat2000 manifest directory created by PerfVAE P0.")
    p.add_argument("--out-root", default="results_performer_wheat2000_p0_GPUOPT_FAIR_v3")
    p.add_argument("--traits", nargs="+", choices=TRAITS, default=TRAITS)
    p.add_argument("--n-trials", type=int, default=5, choices=[1, 5], help="1 only for smoke test; formal P0 uses 5.")
    p.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    p.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE)
    p.add_argument("--max-outer-folds", type=int, default=OUTER_SPLITS)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cuda")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--no-save-models", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    manifest_root = Path(args.manifest_root).expanduser().resolve()
    out_root = Path(args.out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    validate_shared_manifest_root(manifest_root)
    if not 1 <= args.max_outer_folds <= OUTER_SPLITS:
        raise ValueError("--max-outer-folds must be in 1..10.")
    if len(set(args.traits)) != len(args.traits):
        raise ValueError("--traits contains duplicate trait names.")
    if args.max_epochs < 1 or args.patience < 1:
        raise ValueError("--max-epochs and --patience must be positive.")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    if Performer is None:
        raise ImportError("Install performer-pytorch matching your existing experiments.") from PERFORMER_IMPORT_ERROR
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print("=" * 112, flush=True)
    print("EAAI P0 | Performer | Wheat2000 | six traits | GPU-resident Nested CV", flush=True)
    print("=" * 112, flush=True)
    print(f"Manifest root : {manifest_root}", flush=True)
    print(f"Output root   : {out_root}", flush=True)
    print(f"Traits        : {args.traits}", flush=True)
    print(f"Candidates    : {args.n_trials} x 3 inner folds x {args.max_outer_folds} outer folds per trait", flush=True)
    print(f"Fixed model   : chunk={TARGET_CHUNK_SIZE}; output_dim={PERFORMER_DIM}; heads={NUM_HEADS}; depth={PERFORMER_DEPTH}; batch={BATCH_SIZE}", flush=True)
    print(f"Protocol      : {PROTOCOL_ID}", flush=True)
    print(f"Training      : batch={BATCH_SIZE}; max_epochs={args.max_epochs}; early_stop={args.patience}; min_delta={EARLY_STOP_MIN_DELTA}; grad_clip={GRAD_CLIP}; scheduler=OneCycleLR(max_lr=candidate); base_lr={BASE_LR}", flush=True)
    print(f"Device        : {device}", flush=True)
    print("Preprocessing : most_frequent imputation + MinMaxScaler(X,[-1,1]) + StandardScaler(y); fit on train folds only", flush=True)
    print("Scheduler     : OneCycleLR(max_lr=candidate), PyTorch defaults, stepped per mini-batch; refit rebuilds OneCycleLR", flush=True)
    print("Selection     : mean inner RMSE; mean Pearson breaks only an RMSE tie within 1e-12", flush=True)
    print("Execution     : GPU-resident split cache; FP32; AMP=False; TF32=False", flush=True)
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        print(f"GPU memory    : free={free/1024**3:.2f} GiB / total={total/1024**3:.2f} GiB", flush=True)
    print(f"Software      : {json.dumps(package_versions(device), ensure_ascii=False)}", flush=True)

    # Check that the six trait manifests use the same SNP marker order
    # before starting any expensive model fits.
    marker_hashes = set()
    for trait in args.traits:
        cfg_path = manifest_root / DATASET / trait / "task_config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing shared task manifest: {cfg_path}")
        cfg_check = json.loads(cfg_path.read_text(encoding="utf-8"))
        marker_hashes.add(cfg_check.get("marker_order_sha256"))
    if len(marker_hashes) > 1:
        raise RuntimeError(f"Marker-order hashes differ across requested traits: {marker_hashes}")

    summaries = []
    for trait in args.traits:
        print("\n" + "#" * 112, flush=True)
        print(f"START {trait}", flush=True)
        task = load_task(manifest_root, trait)
        marker_hashes.add(task["config"].get("marker_order_sha256"))
        print(
            f"[MANIFEST OK] {trait}: N={len(task['y'])}, source SNPs={task['X_full'].shape[1]}, "
            f"sample_order_sha256={task['config'].get('sample_order_sha256')}", flush=True
        )
        summaries.append(run_trait(task, trait, out_root, device, args))
        del task
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    combined = pd.DataFrame(summaries)
    formal = (
        set(args.traits) == set(TRAITS)
        and len(args.traits) == len(TRAITS)
        and args.n_trials == 5
        and args.max_epochs == MAX_EPOCHS
        and args.patience == EARLY_STOP_PATIENCE
        and args.max_outer_folds == OUTER_SPLITS
        and device.type == "cuda"
        and all(x.get("Complete_10Fold_Result", False) for x in summaries)
    )
    combined_path = out_root / (
        "Performer_Wheat2000_6Traits_Summary.csv" if formal
        else "Performer_Wheat2000_6Traits_Summary_PARTIAL.csv"
    )
    csv_write(combined, combined_path)
    run_summary = {
        "dataset": DATASET,
        "model": "Performer",
        "traits": args.traits,
        "outer_cv": "shared manifest 10-fold; seed=42",
        "inner_cv": "shared manifest 3-fold",
        "candidate_budget": f"{args.n_trials} candidates x 3 inner folds x {args.max_outer_folds} outer folds per trait",
        "candidate_configurations": CANDIDATES[:args.n_trials],
        "total_inner_model_fits_requested": args.n_trials * INNER_SPLITS * args.max_outer_folds * len(args.traits),
        "total_outer_refits_requested": args.max_outer_folds * len(args.traits),
        "fixed_architecture": {
            "chunk_size": TARGET_CHUNK_SIZE,
            "performer_internal_dim": TARGET_CHUNK_SIZE,
            "performer_output_dim": PERFORMER_DIM,
            "heads": NUM_HEADS,
            "depth": PERFORMER_DEPTH,
        },
        "batch_size": BATCH_SIZE,
        "max_epochs": args.max_epochs,
        "early_stopping_patience": args.patience,
        "scheduler": {"name": "OneCycleLR", "max_lr": "candidate max_lr", "base_lr": BASE_LR, "pct_start": 0.3, "div_factor": 25.0, "final_div_factor": 1e4, "stepping": "per mini-batch"},
        "protocol_id": PROTOCOL_ID,
        "early_stopping_monitor": "original-scale validation RMSE",
        "early_stopping_min_delta": EARLY_STOP_MIN_DELTA,
        "outer_refit_rule": "median best inner epoch; a fresh OneCycleLR is rebuilt for that epoch horizon",
        "gradient_clip": GRAD_CLIP,
        "optimizer": "AdamW",
        "loss": "MSE",
        "selection": "minimum mean inner-validation RMSE; mean Pearson breaks only an RMSE tie within 1e-12",
        "formal_run": bool(formal),
        "manifest_root": str(manifest_root),
        "execution": {"gpu_resident": True, "precision": "FP32", "AMP": False, "TF32": False, "device": str(device)},
        "software": package_versions(device),
    }
    json_write(out_root / "Performer_Wheat2000_P0_GPUOPT_RunProtocol.json", run_summary)
    if not formal:
        print("[WARNING] Partial traits or non-formal settings; report only completed formal-protocol tasks.", flush=True)
    print(f"[FINISHED] Performer Wheat2000 P0. Summary: {combined_path}", flush=True)


if __name__ == "__main__":
    main()
