#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Python  P0 nested-CV benchmark
for Wheat2000 -- seed-42/44/3067 shared manifests, full 20-alpha nested P0 search space.

METHOD IDENTITY (identical to the other P0 datasets)
----------------------------------------------------
The audited historical rrblup.py calls sklearn.linear_model.RidgeCV, so it is a
Python Ridge/RidgeCV implementation, NOT the R package rrBLUP.linear_model.Ridge on the shared 3-fold inner manifest; it never
calls RidgeCV(cv=5) inside an inner fold (that would add a second, incompatible
CV procedure). Reported label: Python_RidgeCV, legacy_label:
"rrBLUP (historical manuscript label; Python implementation)".

Wheat2000 seed-44 data
--------------------
- Dataset: Wheat2000
- Traits: TKW, TESTW, LENGTH, WIDTH, HARD, PROT
- Expected task N: 2000 for every trait
- Genotype panel: 2000 samples x 33,709 SNPs
- Shared manifest: Wheat2000 seed-42/44/3067 manifests
- Split seed 44; inner split seed rule 4,200 + outer_fold (both frozen in manifest)

Frozen P0 protocol (unchanged from the other datasets)
-----------------------------------------------------
- Outer CV: shared 10-fold KFold, shuffle=True, random_state=44.
- Inner CV: shared 3-fold within each outer-training partition.
- Candidates: 20 predeclared alphas = np.logspace(-1, 5, 20) -> 600 inner evaluations/trait
  (RIDGE01-RIDGE20 on the same log grid as the original P0 rrBLUP baseline).
- Selection: minimum mean inner-validation RMSE in original phenotype units;
  mean Pearson only breaks an RMSE tie within 1e-12.
- Outer refit: selected alpha on all outer-training samples, exactly one fit.
- Outer test: used once for final prediction/evaluation.
- No early stopping, scheduler, epochs, or model random seed.

Audited preprocessing (aligned with the other P0 scripts)
---------------------------------------------------------
- SimpleImputer(strategy="most_frequent") fitted on the current training
  partition only; Wheat -1 is a valid observed genotype code and is retained.
- MinMaxScaler(feature_range=(-1, 1)) fitted on the imputed current training
  partition only.
- StandardScaler on phenotype y within each current training partition.
- Predictions inverse-transformed to original units before selection/reporting.

Manifest-schema adaptations vs the Maize1404 script
--------------------------------------------------
The rice shared manifest stores the panel size as n_genotype_samples and the
phenotype hash as phenotype_array_sha256, declares no trait_file_sha256, and its
marker_manifest.csv has only marker_index_0based + marker_id. Those four reads
are adapted (see load_task); no fitting logic changes.

Examples
--------
Validate the shared manifest only:
  python Python_RidgeCV_Wheat2000_P0_NestedCV.py \
    --manifest-root /path/to/shared/Wheat2000/manifest --validate-only

Smoke test:
  python -u Python_RidgeCV_Rice_P0_NestedCV_Seed44.py \
    --manifest-root /path/to/shared/Wheat2000/manifest \
    --out-root _smoke_ridge_wheat --traits TKW --n-trials 20 --max-outer-folds 1

Formal run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONUNBUFFERED=1 nohup python -u Python_RidgeCV_Wheat2000_P0_NestedCV_20Alpha.py \
    --manifest-root /path/to/shared/Wheat2000/manifest \
    --out-root results_rrblup20_wheat2000_p0_seedXX \
    --traits TKW TESTW LENGTH WIDTH HARD PROT --n-trials 20 --max-outer-folds 10 \
    --blas-threads 1 > rrblup20_wheat2000_seedXX.log 2>&1 &
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
import warnings
from functools import cmp_to_key
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy.linalg import eigh
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# 1. Frozen Wheat2000 P0 protocol
# ---------------------------------------------------------------------------
DATASET = "Wheat2000"
TRAITS = ["TKW", "TESTW", "LENGTH", "WIDTH", "HARD", "PROT"]
EXPECTED_TASK_N = {"TKW": 2000, "TESTW": 2000, "LENGTH": 2000,
                   "WIDTH": 2000, "HARD": 2000, "PROT": 2000}
EXPECTED_PANEL_N = 2000
EXPECTED_SNPS = 33709

MODEL_NAME = "Python_RidgeCV"
LEGACY_LABEL = "rrBLUP (historical manuscript label; Python implementation)"
ESTIMATOR_NAME = "sklearn.linear_model.Ridge"
SEED = int(os.environ.get("WHEAT_SEED", "42"))  # shared manifest seed: 42/44/3067
OUTER_SPLITS = 10
INNER_SPLITS = 3
INNER_SEED_BASE = 4200

# Full nested P0 parameter-selection grid: 20 predeclared alphas on 0.1..1e5.
BASE_ALPHAS = np.logspace(-1, 5, 20, dtype=np.float64)
ALPHA_OFFSET = 0  # candidate labels RIDGE01..RIDGE20
ALPHAS = BASE_ALPHAS.copy()
ALPHA_TIE_TOL = 1e-12
PREDICTION_TOL = 1e-7


# ---------------------------------------------------------------------------
# 2. Utilities: hashing, atomic output, software audit
# ---------------------------------------------------------------------------
def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_array(array) -> str:
    """Shared-manifest genotype hash: dtype + shape + raw array bytes.

    The rice manifest records this convention in manifest_summary.json
    (x_raw_sha256), which differs from a plain file-bytes hash.
    """
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode("ascii"))
    h.update(str(tuple(a.shape)).encode("ascii"))
    view = memoryview(a).cast("B")
    for i in range(0, len(view), 16 * 1024 * 1024):
        h.update(view[i:i + 16 * 1024 * 1024])
    return h.hexdigest()


def sha256_strings(values) -> str:
    h = hashlib.sha256()
    for value in values:
        h.update(str(value).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def atomic_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def package_versions() -> dict:
    def version(name: str, fallback: str = "unknown") -> str:
        try:
            return importlib.metadata.version(name)
        except Exception:
            return fallback

    import sklearn
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": version("scikit-learn", sklearn.__version__),
        "joblib": joblib.__version__,
        "threadpoolctl": version("threadpoolctl"),
        "model_name": MODEL_NAME,
        "legacy_label": LEGACY_LABEL,
        "estimator": ESTIMATOR_NAME,
        "execution_device": "CPU (closed-form Ridge; CUDA is not applicable)",
        "blas_threadpools": threadpool_info(),
    }


def validate_indices(idx: np.ndarray, n: int, label: str) -> None:
    idx = np.asarray(idx, dtype=np.int64)
    if idx.ndim != 1 or len(idx) == 0:
        raise RuntimeError(f"{label}: indices must be a non-empty 1-D array.")
    if len(np.unique(idx)) != len(idx):
        raise RuntimeError(f"{label}: duplicate indices.")
    if np.any(idx < 0) or np.any(idx >= n):
        raise RuntimeError(f"{label}: index outside [0, {n}).")


def resolve_path(config_value: str | None, fallback: Path, label: str) -> Path:
    if config_value:
        p = Path(config_value).expanduser()
        if p.is_file():
            return p.resolve()
    if fallback.is_file():
        return fallback.resolve()
    raise FileNotFoundError(
        f"Cannot locate {label}; config path={config_value!r}; fallback={fallback}"
    )


# ---------------------------------------------------------------------------
# 3. Load and strictly validate the immutable shared Rice manifest
# ---------------------------------------------------------------------------
def load_task(
    manifest_root: Path,
    trait: str,
    manifest_summary: dict,
    x_raw_path: Path,
    marker_order_sha256: str,
) -> dict:
    task_dir = manifest_root / DATASET / trait
    cfg_path = task_dir / "task_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing shared task manifest: {cfg_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("dataset") != DATASET or cfg.get("trait") != trait:
        raise RuntimeError(
            f"{trait}: manifest identity mismatch: dataset={cfg.get('dataset')}, "
            f"trait={cfg.get('trait')}"
        )

    expected_n = EXPECTED_TASK_N[trait]
    if int(cfg.get("n_samples", -1)) != expected_n:
        raise RuntimeError(
            f"{trait}: task_config expects N={cfg.get('n_samples')}; "
            f"P0 inventory requires N={expected_n}."
        )
    if int(cfg.get("n_snps", -1)) != EXPECTED_SNPS:
        raise RuntimeError(f"{trait}: task_config does not declare {EXPECTED_SNPS:,} SNPs.")
    if int(cfg.get("source_genotype_rows", cfg.get("n_genotype_samples", -1))) != EXPECTED_PANEL_N:
        raise RuntimeError(
            f"{trait}: genotype panel must contain {EXPECTED_PANEL_N} samples."
        )
    if cfg.get("minus_one_mode", "missing") != "missing":
        raise RuntimeError(
            f"{trait}: manifest minus_one_mode must be 'missing' when declared; "
            f"found {cfg.get('minus_one_mode')!r}."
        )
    if cfg.get("marker_order_sha256") != marker_order_sha256:
        raise RuntimeError(f"{trait}: marker-order hash differs from shared panel.")

    y_path = resolve_path(cfg.get("y_path"), task_dir / "y.npy", f"{trait}/y.npy")
    rows_path = resolve_path(
        cfg.get("source_row_indices_path"),
        task_dir / "source_row_indices.npy",
        f"{trait}/source_row_indices.npy",
    )
    sample_path = resolve_path(
        cfg.get("sample_manifest_path"),
        task_dir / "sample_manifest.csv",
        f"{trait}/sample_manifest.csv",
    )
    outer_path = resolve_path(
        cfg.get("outer_folds_path"),
        task_dir / "outer_folds.csv",
        f"{trait}/outer_folds.csv",
    )
    inner_path = resolve_path(
        cfg.get("inner_folds_path"),
        task_dir / "inner_folds.csv",
        f"{trait}/inner_folds.csv",
    )

    # Verify file hashes before loading fold membership.
    x_raw_sha = cfg.get("x_raw_sha256") or manifest_summary.get("x_raw_sha256")
    if x_raw_sha:
        if sha256_array(np.load(x_raw_path, mmap_mode="r", allow_pickle=False)) != x_raw_sha:
            raise RuntimeError(f"{trait}: X_raw.npy SHA256 mismatch.")
    if cfg.get("outer_folds_sha256") and sha256_file(outer_path) != cfg["outer_folds_sha256"]:
        raise RuntimeError(f"{trait}: outer_folds.csv SHA256 mismatch.")
    if cfg.get("inner_folds_sha256") and sha256_file(inner_path) != cfg["inner_folds_sha256"]:
        raise RuntimeError(f"{trait}: inner_folds.csv SHA256 mismatch.")
    if (manifest_summary.get("trait_file_sha256")
            and cfg.get("phenotype_source_sha256") != manifest_summary.get("trait_file_sha256")):
        raise RuntimeError(f"{trait}: phenotype source hash differs from manifest_summary.")

    # Hash y in its stored dtype before casting, matching the manifest builder.
    y_stored = np.load(y_path, allow_pickle=False)
    if y_stored.ndim != 1:
        y_stored = np.asarray(y_stored).reshape(-1)
    phenotype_hash = sha256_array(y_stored)
    if cfg.get("phenotype_array_sha256") and phenotype_hash != cfg["phenotype_array_sha256"]:
        raise RuntimeError(f"{trait}: phenotype array SHA256 mismatch.")
    y = np.asarray(y_stored, dtype=np.float64).reshape(-1)
    del y_stored

    source_rows = np.load(rows_path, allow_pickle=False).astype(np.int64, copy=False)
    sample_df = pd.read_csv(
        sample_path, dtype={"sample_id": str}, keep_default_na=False
    ).sort_values("aligned_index_0based").reset_index(drop=True)
    outer_df = pd.read_csv(outer_path, dtype={"sample_id": str}, keep_default_na=False)
    inner_df = pd.read_csv(inner_path, dtype={"sample_id": str}, keep_default_na=False)

    X = np.load(x_raw_path, mmap_mode="r", allow_pickle=False)
    if X.shape != (EXPECTED_PANEL_N, EXPECTED_SNPS):
        raise RuntimeError(
            f"Shared X_raw must have shape {(EXPECTED_PANEL_N, EXPECTED_SNPS)}, got {X.shape}."
        )
    if len(y) != expected_n or len(source_rows) != expected_n or len(sample_df) != expected_n:
        raise RuntimeError(
            f"{trait}: y/source rows/sample manifest counts disagree with expected N={expected_n}."
        )
    if not np.isfinite(y).all():
        raise RuntimeError(f"{trait}: phenotype contains NaN/Inf.")
    if np.isinf(X).any():
        raise RuntimeError("X_raw contains +/-Inf; only NaN is permitted for missing genotypes.")
    if np.any(source_rows < 0) or np.any(source_rows >= EXPECTED_PANEL_N):
        raise RuntimeError(f"{trait}: source row indices outside the {EXPECTED_PANEL_N}-sample panel.")
    if len(np.unique(source_rows)) != expected_n:
        raise RuntimeError(f"{trait}: source row indices are not unique.")

    required = {
        "aligned_index_0based", "sample_id", "phenotype",
        "source_row_index_0based",
    }
    if not required.issubset(sample_df.columns):
        raise RuntimeError(
            f"{trait}: sample_manifest missing columns {sorted(required - set(sample_df.columns))}."
        )
    aligned = sample_df["aligned_index_0based"].to_numpy(np.int64)
    if not np.array_equal(aligned, np.arange(expected_n)):
        raise RuntimeError(f"{trait}: aligned indices are not exactly 0..N-1.")
    if not np.array_equal(
        source_rows, sample_df["source_row_index_0based"].to_numpy(np.int64)
    ):
        raise RuntimeError(f"{trait}: source_row_indices.npy disagrees with sample_manifest.")
    sample_ids = sample_df["sample_id"].astype(str).to_numpy()
    if len(set(sample_ids.tolist())) != expected_n or np.any(sample_ids == ""):
        raise RuntimeError(f"{trait}: sample IDs must be non-empty and unique.")
    if sha256_strings(sample_ids) != cfg.get("sample_order_sha256"):
        raise RuntimeError(f"{trait}: sample-order SHA256 mismatch.")
    manifest_y = pd.to_numeric(sample_df["phenotype"], errors="coerce").to_numpy(np.float64)
    if not np.isfinite(manifest_y).all() or not np.allclose(
        manifest_y, y, rtol=1e-6, atol=1e-7
    ):
        raise RuntimeError(f"{trait}: phenotype values disagree with sample_manifest.csv.")

    # Verify the marker manifest identity and ordered 80k marker IDs.
    marker_path = manifest_root / DATASET / "marker_manifest.csv"
    marker_df = pd.read_csv(marker_path, dtype=str, keep_default_na=False)
    required_marker_cols = {"marker_index_0based", "marker_id"}
    if not required_marker_cols.issubset(marker_df.columns):
        raise RuntimeError("marker_manifest.csv lacks required marker identity columns.")
    if len(marker_df) != EXPECTED_SNPS:
        raise RuntimeError(f"marker_manifest.csv must contain exactly {EXPECTED_SNPS:,} rows.")
    marker_indices = marker_df["marker_index_0based"].astype(np.int64).to_numpy()
    if not np.array_equal(marker_indices, np.arange(EXPECTED_SNPS)):
        raise RuntimeError(f"marker_manifest indices are not exactly 0..{EXPECTED_SNPS - 1:,}.")
    if sha256_strings(marker_df["marker_id"].astype(str).tolist()) != marker_order_sha256:
        raise RuntimeError("marker_manifest ordered marker IDs do not match marker-order SHA256.")

    # Validate immutable outer/inner partitions.
    for df, label in ((outer_df, "outer_folds"), (inner_df, "inner_folds")):
        if "aligned_index_0based" not in df.columns or "set" not in df.columns:
            raise RuntimeError(f"{trait}: {label} is missing required columns.")
        if "outer_fold" not in df.columns:
            raise RuntimeError(f"{trait}: {label} is missing outer_fold.")
    if set(outer_df["outer_fold"].astype(int).unique()) != set(range(1, OUTER_SPLITS + 1)):
        raise RuntimeError(f"{trait}: outer manifest must contain folds 1..10.")
    if set(inner_df["outer_fold"].astype(int).unique()) != set(range(1, OUTER_SPLITS + 1)):
        raise RuntimeError(f"{trait}: inner manifest missing one or more outer folds.")

    n = expected_n
    outer_map: dict[int, dict] = {}
    inner_map: dict[int, dict] = {}
    outer_test_seen: list[int] = []

    for outer_fold in range(1, OUTER_SPLITS + 1):
        od = outer_df[outer_df.outer_fold.astype(int) == outer_fold]
        tr = od.loc[
            od["set"].astype(str).str.lower() == "train",
            "aligned_index_0based"
        ].to_numpy(np.int64)
        te = od.loc[
            od["set"].astype(str).str.lower() == "test",
            "aligned_index_0based"
        ].to_numpy(np.int64)
        validate_indices(tr, n, f"{trait}/outer{outer_fold}/train")
        validate_indices(te, n, f"{trait}/outer{outer_fold}/test")
        if set(tr) & set(te) or set(tr) | set(te) != set(range(n)):
            raise RuntimeError(f"{trait}/outer{outer_fold}: train/test do not partition task samples.")
        outer_test_seen.extend(te.tolist())

        if "sample_id" in od.columns:
            for row in od.itertuples(index=False):
                ix = int(row.aligned_index_0based)
                if str(row.sample_id) != sample_ids[ix]:
                    raise RuntimeError(f"{trait}/outer{outer_fold}: sample ID mismatch at index {ix}.")

        idata = inner_df[inner_df.outer_fold.astype(int) == outer_fold]
        if set(idata.inner_fold.astype(int).unique()) != set(range(1, INNER_SPLITS + 1)):
            raise RuntimeError(f"{trait}/outer{outer_fold}: inner manifest must contain folds 1..3.")

        imap: dict[int, dict] = {}
        valid_seen: list[int] = []
        for inner_fold in range(1, INNER_SPLITS + 1):
            dd = idata[idata.inner_fold.astype(int) == inner_fold]
            itr = dd.loc[
                dd["set"].astype(str).str.lower() == "train",
                "aligned_index_0based"
            ].to_numpy(np.int64)
            iva = dd.loc[
                dd["set"].astype(str).str.lower().isin(["valid", "validation"]),
                "aligned_index_0based"
            ].to_numpy(np.int64)
            validate_indices(itr, n, f"{trait}/outer{outer_fold}/inner{inner_fold}/train")
            validate_indices(iva, n, f"{trait}/outer{outer_fold}/inner{inner_fold}/valid")
            if set(itr) & set(iva) or set(itr) | set(iva) != set(tr):
                raise RuntimeError(
                    f"{trait}/outer{outer_fold}/inner{inner_fold}: inner split does not partition outer train."
                )
            valid_seen.extend(iva.tolist())
            if "sample_id" in dd.columns:
                for row in dd.itertuples(index=False):
                    ix = int(row.aligned_index_0based)
                    if str(row.sample_id) != sample_ids[ix]:
                        raise RuntimeError(
                            f"{trait}/outer{outer_fold}/inner{inner_fold}: sample ID mismatch at {ix}."
                        )
            imap[inner_fold] = {
                "train": np.sort(itr),
                "valid": np.sort(iva),
            }

        if len(valid_seen) != len(set(valid_seen)) or set(valid_seen) != set(tr):
            raise RuntimeError(
                f"{trait}/outer{outer_fold}: inner validation folds do not cover outer train exactly once."
            )
        outer_map[outer_fold] = {"train": np.sort(tr), "test": np.sort(te)}
        inner_map[outer_fold] = imap

    if len(outer_test_seen) != n or len(set(outer_test_seen)) != n:
        raise RuntimeError(f"{trait}: outer test folds do not cover all samples exactly once.")

    outer_cv = cfg.get("outer_cv", {})
    inner_cv = cfg.get("inner_cv", {})
    if (
        outer_cv.get("method") != "KFold"
        or int(outer_cv.get("n_splits", -1)) != OUTER_SPLITS
        or outer_cv.get("shuffle") is not True
        or int(outer_cv.get("random_state", -1)) != SEED
    ):
        raise RuntimeError(f"{trait}: outer CV protocol differs from P0.")
    if (
        inner_cv.get("method") != "KFold"
        or int(inner_cv.get("n_splits", -1)) != INNER_SPLITS
        or inner_cv.get("shuffle") is not True
        or inner_cv.get("random_state_rule") != "4200 + outer_fold"
    ):
        raise RuntimeError(f"{trait}: inner CV protocol differs from P0.")

    return {
        "trait": trait,
        "config": cfg,
        "x_raw_sha256": x_raw_sha,
        "X": X,
        "y": y,
        "source_rows": source_rows,
        "sample_ids": sample_ids,
        "outer": outer_map,
        "inner": inner_map,
    }


# ---------------------------------------------------------------------------
# 4. Fold-safe preprocessing and optimized exact Ridge alpha path
# ---------------------------------------------------------------------------
def make_imputer() -> SimpleImputer:
    """Same fold-local most-frequent imputer used by the other P0 scripts."""
    try:
        return SimpleImputer(strategy="most_frequent", keep_empty_features=True)
    except TypeError:  # compatibility with older scikit-learn releases
        return SimpleImputer(strategy="most_frequent")


def fit_fold_preprocessing(
    task: dict, train_idx: np.ndarray, valid_idx: np.ndarray
):
    Xfull = task["X"]
    source_rows = task["source_rows"]
    y = task["y"]

    # Keep the on-disk manifest matrix float32 and only materialize current
    # train/validation rows; convert the fold matrices to float64 for Ridge.
    Xtr_raw = np.asarray(
        Xfull[source_rows[train_idx]], dtype=np.float32
    )
    Xva_raw = np.asarray(
        Xfull[source_rows[valid_idx]], dtype=np.float32
    )
    if np.isinf(Xtr_raw).any() or np.isinf(Xva_raw).any():
        raise RuntimeError("Unexpected +/-Inf genotype values in current fold.")

    imputer = make_imputer()
    Xtr_imp = imputer.fit_transform(Xtr_raw).astype(np.float32, copy=False)
    Xva_imp = imputer.transform(Xva_raw).astype(np.float32, copy=False)
    del Xtr_raw, Xva_raw

    if Xtr_imp.shape[1] != EXPECTED_SNPS or Xva_imp.shape[1] != EXPECTED_SNPS:
        raise RuntimeError(
            f"Most-frequent imputation changed the {EXPECTED_SNPS:,}-SNP feature dimension."
        )
    if not np.isfinite(Xtr_imp).all() or not np.isfinite(Xva_imp).all():
        raise RuntimeError(
            "Non-finite genotype values remain after most-frequent imputation."
        )

    x_scaler = MinMaxScaler(feature_range=(-1, 1), copy=True)
    Xtr = np.ascontiguousarray(x_scaler.fit_transform(Xtr_imp), dtype=np.float64)
    Xva = np.ascontiguousarray(x_scaler.transform(Xva_imp), dtype=np.float64)
    del Xtr_imp, Xva_imp
    if not np.isfinite(Xtr).all() or not np.isfinite(Xva).all():
        raise RuntimeError("Non-finite genotype values remain after MinMax scaling.")

    y_scaler = StandardScaler()
    ytr_scaled = y_scaler.fit_transform(
        y[train_idx].reshape(-1, 1)
    ).reshape(-1)
    y_valid_original = y[valid_idx].astype(np.float64, copy=False)

    return (
        Xtr,
        np.asarray(ytr_scaled, dtype=np.float64),
        Xva,
        y_valid_original,
        imputer,
        x_scaler,
        y_scaler,
    )


def ridge_alpha_path_predict(
    X_train: np.ndarray,
    y_train_scaled: np.ndarray,
    X_valid: np.ndarray,
    alphas: np.ndarray,
) -> tuple[dict[float, np.ndarray], dict]:
    """
    Compute exact dense Ridge predictions for many positive alphas by one
    dual Gram matrix eigendecomposition.

    With centered X and y:
      K = X X^T = U diag(d) U^T
      dual(alpha) = U ((U^T y) / (d + alpha))
      y_valid_hat = y_mean + K_valid,train @ dual(alpha)

    This is algebraically equivalent to Ridge(fit_intercept=True,
    solver='cholesky') for alpha > 0.
    """
    t0 = time.perf_counter()
    x_mean = X_train.mean(axis=0, dtype=np.float64)
    X_train -= x_mean
    X_valid -= x_mean

    K_train = X_train @ X_train.T
    K_train = np.asarray((K_train + K_train.T) * 0.5, dtype=np.float64)
    K_valid_train = X_valid @ X_train.T

    eigvals, eigvecs = eigh(
        K_train, lower=True, check_finite=False, overwrite_a=True,
        driver="evd",
    )
    # Roundoff may create tiny negative eigenvalues for a PSD Gram matrix.
    eigvals = np.maximum(eigvals, 0.0)

    y_mean = float(np.mean(y_train_scaled))
    y_centered = y_train_scaled - y_mean
    y_projection = eigvecs.T @ y_centered
    valid_projection = K_valid_train @ eigvecs

    predictions: dict[float, np.ndarray] = {}
    pred_t0 = time.perf_counter()
    for alpha in alphas:
        denom = eigvals + float(alpha)
        pred_scaled = y_mean + valid_projection @ (y_projection / denom)
        predictions[float(alpha)] = np.asarray(pred_scaled, dtype=np.float64)
    pred_time = time.perf_counter() - pred_t0
    total_time = time.perf_counter() - t0

    audit = {
        "gram_eigendecomposition_and_path_precompute_s": float(total_time - pred_time),
        "all_alpha_prediction_time_s": float(pred_time),
        "alpha_count": int(len(alphas)),
        "n_train": int(X_train.shape[0]),
        "n_valid": int(X_valid.shape[0]),
    }
    return predictions, audit


def fit_final_sklearn_ridge(
    X_train: np.ndarray, y_train_scaled: np.ndarray, alpha: float
) -> Ridge:
    model = Ridge(
        alpha=float(alpha),
        fit_intercept=True,
        copy_X=True,
        max_iter=None,
        tol=1e-4,
        solver="cholesky",
        positive=False,
        random_state=None,
    )
    model.fit(X_train, y_train_scaled)
    return model


def fit_final_ridge_dual(
    X_train: np.ndarray, y_train_scaled: np.ndarray, alpha: float
) -> Ridge:
    """Exact sklearn Ridge equivalent solved through the dual (n x n) system.

    The primal cholesky solver materializes X^T X, i.e. 17,781 x 17,781 float64
    (~2.5 GB here; ~51 GB on the 80k maize panel). For alpha > 0 the dual
    solution defines the identical fitted function, so the cheaper exact path
    is used unchanged across datasets:

        x_c = X - mean(X);   y_c = y - mean(y)
        K = x_c x_c^T = U diag(d) U^T
        coef = x_c^T [ U ((U^T y_c) / (d + alpha)) ]
        intercept = mean(y) - mean(X) @ coef

    `--self-test` checks the underlying path against sklearn Ridge cholesky to
    ~1e-15. A real sklearn Ridge instance with coef_/intercept_ set is returned,
    so .predict() and the saved joblib model behave exactly as before.
    """
    x_mean = X_train.mean(axis=0, dtype=np.float64)
    Xc = np.asarray(X_train, dtype=np.float64) - x_mean
    K = Xc @ Xc.T
    K = np.asarray((K + K.T) * 0.5, dtype=np.float64)
    eigvals, eigvecs = eigh(
        K, lower=True, check_finite=False, overwrite_a=True, driver="evd"
    )
    eigvals = np.maximum(eigvals, 0.0)
    y_mean = float(np.mean(y_train_scaled))
    y_centered = np.asarray(y_train_scaled, dtype=np.float64) - y_mean
    dual = eigvecs @ ((eigvecs.T @ y_centered) / (eigvals + float(alpha)))
    coef = Xc.T @ dual
    model = Ridge(alpha=float(alpha), fit_intercept=True, solver="cholesky")
    model.coef_ = np.asarray(coef, dtype=np.float64)
    model.intercept_ = float(y_mean - float(x_mean @ coef))
    model.n_features_in_ = int(Xc.shape[1])
    return model


# ---------------------------------------------------------------------------
# 5. Metrics and candidate selection
# ---------------------------------------------------------------------------
def safe_pearson(y_true, y_pred) -> float:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if len(yt) < 2 or np.std(yt) < 1e-12 or np.std(yp) < 1e-12:
        return float("nan")
    return float(stats.pearsonr(yt, yp)[0])


def calculate_metrics(y_true, y_pred) -> dict:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    sd = float(np.std(yt, ddof=1)) if len(yt) > 1 else float("nan")
    return {
        "Pearson": safe_pearson(yt, yp),
        "R2": float(r2_score(yt, yp)),
        "MSE": float(mean_squared_error(yt, yp)),
        "RMSE": rmse,
        "MAE": float(mean_absolute_error(yt, yp)),
        "Bias": float(np.mean(yp - yt)),
        "nRMSE": float(rmse / sd) if np.isfinite(sd) and sd > 1e-12 else float("nan"),
    }


def mean_sd(values):
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return float("nan"), float("nan")
    return (
        float(np.mean(a)),
        float(np.std(a, ddof=1)) if len(a) > 1 else float("nan"),
    )


def compare_candidates(a: dict, b: dict) -> int:
    """Sort by RMSE; only use Pearson when RMSE is tied within 1e-12."""
    ra = float(a["Inner_RMSE_Mean"])
    rb = float(b["Inner_RMSE_Mean"])
    if abs(ra - rb) > ALPHA_TIE_TOL:
        return -1 if ra < rb else 1
    pa = float(a.get("Inner_Pearson_Mean", float("nan")))
    pb = float(b.get("Inner_Pearson_Mean", float("nan")))
    if np.isfinite(pa) and np.isfinite(pb) and abs(pa - pb) > 1e-12:
        return -1 if pa > pb else 1
    return int(a["Alpha_Index"]) - int(b["Alpha_Index"])


# ---------------------------------------------------------------------------
# 6. One outer fold: inner alpha search and outer refit
# ---------------------------------------------------------------------------
CURRENT_RUN_SIGNATURE = None


def evaluate_outer_fold(
    task: dict,
    trait: str,
    outer_fold: int,
    fold_dir: Path,
    n_trials: int,
    resume: bool,
    save_models: bool,
):
    fold_dir.mkdir(parents=True, exist_ok=True)
    result_path = fold_dir / "selected_params_and_fold_result.json"
    pred_path = fold_dir / "outer_test_predictions.csv"
    candidate_path = fold_dir / "candidate_results.csv"
    inner_path = fold_dir / "inner_fold_results.csv"
    model_path = fold_dir / "ridge_model.joblib"

    if resume and all(p.is_file() for p in [result_path, pred_path, candidate_path, inner_path]):
        saved = json.loads(result_path.read_text(encoding="utf-8"))
        if saved.get("run_signature") != CURRENT_RUN_SIGNATURE:
            raise RuntimeError(
                f"{result_path} has a different run signature; use a new --out-root."
            )
        print(f"[RESUME] {trait}/Outer{outer_fold:02d}: reusing completed fold.", flush=True)
        return (
            saved,
            pd.read_csv(pred_path, dtype={"sample_id": str}, keep_default_na=False),
            pd.read_csv(candidate_path),
            pd.read_csv(inner_path),
        )

    inner_splits = task["inner"][outer_fold]
    alpha_candidates = ALPHAS[:n_trials].copy()
    inner_rows: list[dict] = []
    candidate_fold_metrics: dict[int, list[dict]] = {
        i: [] for i in range(ALPHA_OFFSET + 1, ALPHA_OFFSET + 1 + len(alpha_candidates))
    }

    print(
        f"\n[SEARCH] {MODEL_NAME}/{trait}/Outer{outer_fold:02d}: "
        f"{len(alpha_candidates)} alpha candidates x {INNER_SPLITS} inner folds",
        flush=True,
    )

    for inner_fold in range(1, INNER_SPLITS + 1):
        split = inner_splits[inner_fold]
        (
            Xtr, ytr_scaled, Xva, yva_original,
            imputer, x_scaler, y_scaler,
        ) = fit_fold_preprocessing(task, split["train"], split["valid"])

        # The path routine centers Xtr/Xva in place; these fold-local arrays
        # are not needed afterwards, so avoid a second full 80k-SNP copy.
        pred_scaled_by_alpha, path_audit = ridge_alpha_path_predict(
            Xtr, ytr_scaled, Xva, alpha_candidates
        )
        yva_predictions = {
            alpha: y_scaler.inverse_transform(pred.reshape(-1, 1)).reshape(-1)
            for alpha, pred in pred_scaled_by_alpha.items()
        }

        for candidate_idx, alpha in enumerate(alpha_candidates, start=ALPHA_OFFSET + 1):
            pred_original = yva_predictions[float(alpha)]
            metrics = calculate_metrics(yva_original, pred_original)
            row = {
                "Dataset": DATASET,
                "Trait": trait,
                "Outer_Fold": int(outer_fold),
                "Candidate_ID": f"RIDGE{candidate_idx:02d}",
                "Alpha_Index": int(candidate_idx),
                "Alpha": float(alpha),
                "Inner_Fold": int(inner_fold),
                "Train_N": int(len(split["train"])),
                "Valid_N": int(len(split["valid"])),
                "Inner_Validation_RMSE": metrics["RMSE"],
                "Inner_Validation_Pearson": metrics["Pearson"],
                "Path_Precompute_Time_s": path_audit["gram_eigendecomposition_and_path_precompute_s"],
                "All_Alpha_Prediction_Time_s": path_audit["all_alpha_prediction_time_s"],
                "Preprocessing": "most_frequent imputation + MinMaxScaler(-1,1) on inner-train; y StandardScaler on inner-train",
                "Estimator": ESTIMATOR_NAME,
                "Inner_Solver": "cached dual Gram eigendecomposition (Ridge-equivalent)",
                "Model_Seed": "not_applicable_deterministic_estimator",
                "Status": "success",
            }
            inner_rows.append(row)
            candidate_fold_metrics[candidate_idx].append({
                "rmse": metrics["RMSE"],
                "pearson": metrics["Pearson"],
            })

        print(
            f"  inner={inner_fold}/3; Gram/eigh={path_audit['gram_eigendecomposition_and_path_precompute_s']:.2f}s; "
            f"best fold RMSE={min(x['rmse'] for values in candidate_fold_metrics.values() for x in values):.6f}",
            flush=True,
        )
        del Xtr, Xva, ytr_scaled, yva_original, imputer, x_scaler, y_scaler
        del pred_scaled_by_alpha, yva_predictions

        # Checkpoint after every inner fold so an interrupted search can be
        # diagnosed; completed outer folds are resumed as a unit.
        atomic_csv(pd.DataFrame(inner_rows), fold_dir / "inner_fold_results_checkpoint.csv")

    candidate_rows: list[dict] = []
    for candidate_idx, alpha in enumerate(alpha_candidates, start=ALPHA_OFFSET + 1):
        rows = candidate_fold_metrics[candidate_idx]
        rmse_values = [x["rmse"] for x in rows]
        pearson_values = np.asarray([x["pearson"] for x in rows], dtype=np.float64)
        candidate_rows.append({
            "Dataset": DATASET,
            "Trait": trait,
            "Outer_Fold": int(outer_fold),
            "Candidate_ID": f"RIDGE{candidate_idx:02d}",
            "Alpha_Index": int(candidate_idx),
            "Alpha": float(alpha),
            "Inner_Folds_Completed": len(rows),
            "Inner_RMSE_Mean": float(np.mean(rmse_values)),
            "Inner_RMSE_SD": float(np.std(rmse_values, ddof=1)),
            "Inner_Pearson_Mean": (
                float(np.nanmean(pearson_values))
                if np.isfinite(pearson_values).any() else float("nan")
            ),
            "Selection_Criterion": "minimum mean original-scale inner-validation RMSE; Pearson only for RMSE tie <=1e-12",
        })

    candidate_df = pd.DataFrame(candidate_rows)
    candidate_df = candidate_df.sort_values("Alpha_Index").reset_index(drop=True)
    best = sorted(candidate_rows, key=cmp_to_key(compare_candidates))[0]
    best_alpha = float(best["Alpha"])
    selected_candidate = str(best["Candidate_ID"])

    # Outer refit: imputer and phenotype scaler are fitted on the complete
    # outer-training set; no outer validation split or early stopping exists.
    outer = task["outer"][outer_fold]
    (
        Xtr_raw, Xte_raw
    ) = (
        np.asarray(task["X"][task["source_rows"][outer["train"]]], dtype=np.float32),
        np.asarray(task["X"][task["source_rows"][outer["test"]]], dtype=np.float32),
    )
    if np.isinf(Xtr_raw).any() or np.isinf(Xte_raw).any():
        raise RuntimeError(
            f"{trait}/Outer{outer_fold}: unexpected +/-Inf genotype values in outer split."
        )
    imputer = make_imputer()
    Xtr_imp = imputer.fit_transform(Xtr_raw).astype(np.float32, copy=False)
    Xte_imp = imputer.transform(Xte_raw).astype(np.float32, copy=False)
    del Xtr_raw, Xte_raw
    if Xtr_imp.shape[1] != EXPECTED_SNPS or Xte_imp.shape[1] != EXPECTED_SNPS:
        raise RuntimeError(f"Outer imputation changed the {EXPECTED_SNPS:,}-SNP feature count.")
    if not np.isfinite(Xtr_imp).all() or not np.isfinite(Xte_imp).all():
        raise RuntimeError("Non-finite values remain after outer most-frequent imputation.")
    x_scaler = MinMaxScaler(feature_range=(-1, 1), copy=True)
    Xtr = np.ascontiguousarray(x_scaler.fit_transform(Xtr_imp), dtype=np.float64)
    Xte = np.ascontiguousarray(x_scaler.transform(Xte_imp), dtype=np.float64)
    del Xtr_imp, Xte_imp
    if not np.isfinite(Xtr).all() or not np.isfinite(Xte).all():
        raise RuntimeError("Non-finite values remain after outer MinMax scaling.")

    y_train = task["y"][outer["train"]]
    y_test = task["y"][outer["test"]]
    y_scaler = StandardScaler()
    ytr_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).reshape(-1)

    fit_start = time.perf_counter()
    final_model = fit_final_ridge_dual(Xtr, ytr_scaled, best_alpha)
    outer_fit_time = time.perf_counter() - fit_start

    infer_start = time.perf_counter()
    pred_scaled = final_model.predict(Xte)
    pred_original = y_scaler.inverse_transform(
        np.asarray(pred_scaled).reshape(-1, 1)
    ).reshape(-1)
    infer_time = time.perf_counter() - infer_start

    metrics = calculate_metrics(y_test, pred_original)
    sample_ids = task["sample_ids"][outer["test"]]
    pred_df = pd.DataFrame({
        "Dataset": DATASET,
        "Trait": trait,
        "Model": MODEL_NAME,
        "Legacy_Label": LEGACY_LABEL,
        "Outer_Fold": int(outer_fold),
        "aligned_index_0based": outer["test"],
        "sample_id": sample_ids,
        "Observed": y_test,
        "Predicted": pred_original,
        "Residual": pred_original - y_test,
        "Selected_Candidate_ID": selected_candidate,
        "Selected_Alpha": best_alpha,
    })
    atomic_csv(pred_df, pred_path)
    atomic_csv(candidate_df, candidate_path)
    atomic_csv(pd.DataFrame(inner_rows), inner_path)

    if save_models:
        joblib.dump({
            "model_name": MODEL_NAME,
            "legacy_label": LEGACY_LABEL,
            "estimator_name": ESTIMATOR_NAME,
            "model": final_model,
            "imputer": imputer,
            "y_scaler": y_scaler,
            "genotype_scaler": x_scaler,
            "x_scaler": x_scaler,
            "selected_alpha": best_alpha,
            "outer_fold": int(outer_fold),
            "trait": trait,
            "training_aligned_indices": outer["train"],
            "manifest_sample_order_sha256": task["config"].get("sample_order_sha256"),
            "marker_order_sha256": task["config"].get("marker_order_sha256"),
        }, model_path, compress=3)

    result = {
        "Dataset": DATASET,
        "Trait": trait,
        "Model": MODEL_NAME,
        "Legacy_Label": LEGACY_LABEL,
        "Estimator": ESTIMATOR_NAME,
        "outer_fold": int(outer_fold),
        "Outer_Train_N": int(len(outer["train"])),
        "Outer_Test_N": int(len(outer["test"])),
        "Candidate_ID": selected_candidate,
        "Selected_Alpha": best_alpha,
        "Inner_RMSE_Mean": float(best["Inner_RMSE_Mean"]),
        "Inner_RMSE_SD": float(best["Inner_RMSE_SD"]),
        "Inner_Pearson_Mean": float(best["Inner_Pearson_Mean"]),
        "Inner_Folds": INNER_SPLITS,
        "Alpha_Candidates_Evaluated": int(len(alpha_candidates)),
        "Fit_Time_s": float(outer_fit_time),
        "Inference_Time_s": float(infer_time),
        "Inference_ms_per_sample": float(infer_time * 1000.0 / max(len(Xte), 1)),
        "Preprocessing": "most_frequent imputation + MinMaxScaler(-1,1) on outer-train; y StandardScaler on outer-train",
        "Early_Stopping": "not_applicable_closed_form_ridge",
        "Model_Seed": "not_applicable_deterministic_estimator",
        "Split_Seed": SEED,
        **metrics,
        "run_signature": CURRENT_RUN_SIGNATURE,
        "status": "success",
    }
    atomic_json(fold_dir / "selected_params_and_fold_result.json", result)

    for checkpoint in [
        fold_dir / "inner_fold_results_checkpoint.csv",
        fold_dir / "candidate_results_checkpoint.csv",
    ]:
        if checkpoint.exists():
            checkpoint.unlink()

    print(
        f"[OUTER RESULT] {MODEL_NAME}/{trait}/O{outer_fold:02d} "
        f"alpha={best_alpha:.6g} r={metrics['Pearson']:.4f} "
        f"RMSE={metrics['RMSE']:.6f} fit={outer_fit_time:.3f}s",
        flush=True,
    )
    del final_model, imputer, x_scaler, y_scaler, Xtr, Xte, ytr_scaled
    return result, pred_df, candidate_df, pd.DataFrame(inner_rows)


# ---------------------------------------------------------------------------
# 7. Task summary and run protocol
# ---------------------------------------------------------------------------
def summarize_task(
    trait: str,
    trait_dir: Path,
    fold_results: list[dict],
    predictions: pd.DataFrame,
    complete: bool,
):
    metric_names = ["Pearson", "R2", "MSE", "RMSE", "MAE", "Bias", "nRMSE"]
    summary = {
        "Dataset": DATASET,
        "Trait": trait,
        "Model": MODEL_NAME,
        "Legacy_Label": LEGACY_LABEL,
        "Estimator": ESTIMATOR_NAME,
        "Outer_Folds_Completed": int(len(fold_results)),
        "Outer_Folds_Expected": OUTER_SPLITS,
        "Complete": bool(complete),
    }
    for name in metric_names:
        vals = [r.get(name, np.nan) for r in fold_results]
        m, sd = mean_sd(vals)
        summary[f"{name}_Mean"] = m
        summary[f"{name}_SD"] = sd

    if not predictions.empty and {"Observed", "Predicted"}.issubset(predictions.columns):
        pooled = calculate_metrics(predictions["Observed"], predictions["Predicted"])
        for name, value in pooled.items():
            summary[f"OOF_{name}"] = value

    atomic_json(trait_dir / "summary.json", summary)
    return summary


def run_task(task: dict, trait: str, out_root: Path, args, manifest_summary_sha: str):
    global CURRENT_RUN_SIGNATURE
    trait_dir = out_root / MODEL_NAME / DATASET / trait
    trait_dir.mkdir(parents=True, exist_ok=True)

    protocol = {
        "dataset": DATASET,
        "trait": trait,
        "model": MODEL_NAME,
        "legacy_label": LEGACY_LABEL,
        "estimator": ESTIMATOR_NAME,
        "source_panel_samples": EXPECTED_PANEL_N,
        "task_samples": EXPECTED_TASK_N[trait],
        "n_snps": EXPECTED_SNPS,
        "seed": SEED,
        "outer_cv": f"shared immutable manifest 10-fold KFold; shuffle=True; seed={SEED}",
        "inner_cv": "shared immutable manifest 3-fold within each outer train; seed=4200+outer_fold",
        "alpha_grid": [float(x) for x in ALPHAS[:args.n_trials]],
        "candidate_budget": (
            f"{args.n_trials} alpha candidates x {INNER_SPLITS} inner folds "
            f"x {args.max_outer_folds} requested outer folds"
        ),
        "preprocessing": {
            "genotype_missing": "SimpleImputer(strategy='most_frequent') fitted on each current training partition only",
            "genotype_minus_one": "Wheat -1 is a valid observed genotype code; only true NaN values are imputed",
            "genotype_scaling": "MinMaxScaler(feature_range=(-1,1)) fitted on the imputed current training partition only",
            "phenotype": "StandardScaler fitted on each current training partition only",
            "prediction_scale": "Inverse-transform to original phenotype units before alpha selection and final metrics",
        },
        "selection_rule": (
            "minimum mean inner-validation RMSE on original phenotype scale; "
            "mean Pearson only breaks an RMSE tie within 1e-12"
        ),
        "early_stopping": "not applicable; deterministic closed-form Ridge estimator",
        "outer_refit": "selected alpha refit on all outer-training samples; no outer validation subset",
        "randomness": f"deterministic estimator; shared split seed={SEED}; no model initialization seed",
        "inner_solver": (
            "cached dual Gram eigendecomposition for all alpha candidates; "
            "algebraically equivalent to sklearn Ridge with intercept and cholesky solver"
        ),
        "outer_solver": "sklearn.linear_model.Ridge(solver='cholesky', fit_intercept=True)",
        "alpha_candidates": [
            {"candidate_id": f"RIDGE{i+1:02d}", "alpha": float(a)}
            for i, a in enumerate(ALPHAS[:args.n_trials], start=ALPHA_OFFSET)
        ],
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "manifest_identity": {
            "manifest_summary_sha256": manifest_summary_sha,
            "sample_order_sha256": task["config"].get("sample_order_sha256"),
            "marker_order_sha256": task["config"].get("marker_order_sha256"),
            "x_raw_sha256": task.get("x_raw_sha256"),
            "phenotype_source_sha256": task["config"].get("phenotype_source_sha256"),
            "outer_folds_sha256": task["config"].get("outer_folds_sha256"),
            "inner_folds_sha256": task["config"].get("inner_folds_sha256"),
        },
        "nrmse_definition": "outer-fold RMSE divided by sample SD (ddof=1) of that outer-test phenotype subset",
        "save_models": bool(not args.no_save_models),
        "blas_threads": int(args.blas_threads),
        "software": package_versions(),
    }
    signature = sha256_json(protocol)
    protocol["run_signature"] = signature
    CURRENT_RUN_SIGNATURE = signature

    protocol_path = trait_dir / "run_protocol.json"
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text(encoding="utf-8"))
        if old.get("run_signature") != signature:
            raise RuntimeError(
                f"{protocol_path} contains a different protocol signature. "
                "Use a new --out-root rather than mixing results."
            )
    else:
        atomic_json(protocol_path, protocol)
    atomic_json(trait_dir / "software_environment.json", package_versions())
    atomic_csv(
        pd.DataFrame([
            {"Candidate_ID": f"RIDGE{i+1:02d}", "Alpha_Index": i+1, "Alpha": float(a)}
            for i, a in enumerate(ALPHAS[:args.n_trials], start=ALPHA_OFFSET)
        ]),
        trait_dir / "candidate_configurations.csv",
    )

    results = []
    predictions = []
    candidate_frames = []
    inner_frames = []

    for outer_fold in range(1, args.max_outer_folds + 1):
        fold_dir = trait_dir / f"outer_fold_{outer_fold:02d}"
        result, pred, cand, inner = evaluate_outer_fold(
            task=task,
            trait=trait,
            outer_fold=outer_fold,
            fold_dir=fold_dir,
            n_trials=args.n_trials,
            resume=not args.no_resume,
            save_models=not args.no_save_models,
        )
        results.append(result)
        predictions.append(pred)
        candidate_frames.append(cand)
        inner_frames.append(inner)
        atomic_csv(pd.DataFrame(results), trait_dir / "fold_results_checkpoint.csv")
        atomic_csv(pd.concat(predictions, ignore_index=True), trait_dir / "oof_predictions_checkpoint.csv")

    # Rebuild aggregates from all completed folds to support resume/partial runs.
    all_results = []
    all_predictions = []
    all_candidates = []
    all_inner = []
    for fold in range(1, OUTER_SPLITS + 1):
        fold_dir = trait_dir / f"outer_fold_{fold:02d}"
        rp = fold_dir / "selected_params_and_fold_result.json"
        pp = fold_dir / "outer_test_predictions.csv"
        cp = fold_dir / "candidate_results.csv"
        ip = fold_dir / "inner_fold_results.csv"
        if all(p.is_file() for p in [rp, pp, cp, ip]):
            rr = json.loads(rp.read_text(encoding="utf-8"))
            if rr.get("run_signature") != signature:
                raise RuntimeError(f"{rp}: run signature mismatch.")
            all_results.append(rr)
            all_predictions.append(pd.read_csv(pp, dtype={"sample_id": str}, keep_default_na=False))
            all_candidates.append(pd.read_csv(cp))
            all_inner.append(pd.read_csv(ip))

    all_results.sort(key=lambda x: int(x["outer_fold"]))
    pred_all = (
        pd.concat(all_predictions, ignore_index=True)
        if all_predictions else pd.DataFrame()
    )
    candidate_all = (
        pd.concat(all_candidates, ignore_index=True)
        if all_candidates else pd.DataFrame()
    )
    inner_all = (
        pd.concat(all_inner, ignore_index=True)
        if all_inner else pd.DataFrame()
    )
    complete = (
        len(all_results) == OUTER_SPLITS
        and {int(x["outer_fold"]) for x in all_results} == set(range(1, OUTER_SPLITS + 1))
    )

    if all_results:
        fold_df = pd.DataFrame(all_results).sort_values("outer_fold")
        atomic_csv(fold_df, trait_dir / "fold_results.csv")
        atomic_csv(
            fold_df[[
                "Trait", "outer_fold", "Candidate_ID", "Selected_Alpha",
                "Inner_RMSE_Mean", "Inner_RMSE_SD", "Inner_Pearson_Mean",
                "Pearson", "R2", "RMSE", "MAE", "Bias", "nRMSE",
            ]],
            trait_dir / "best_params_by_outer_fold.csv",
        )
    if not pred_all.empty:
        pred_all = pred_all.sort_values("aligned_index_0based").reset_index(drop=True)
        atomic_csv(pred_all, trait_dir / "oof_predictions.csv")
    if not candidate_all.empty:
        atomic_csv(candidate_all, trait_dir / "all_candidate_results.csv")
    if not inner_all.empty:
        atomic_csv(inner_all, trait_dir / "all_inner_fold_results.csv")

    summary = summarize_task(trait, trait_dir, all_results, pred_all, complete)
    if complete:
        print(
            f"[SUMMARY] {MODEL_NAME}/{trait}: "
            f"r={summary['Pearson_Mean']:.4f}±{summary['Pearson_SD']:.4f}; "
            f"RMSE={summary['RMSE_Mean']:.6f}±{summary['RMSE_SD']:.6f}",
            flush=True,
        )
    else:
        print(
            f"[INCOMPLETE] {MODEL_NAME}/{trait}: "
            f"{len(all_results)}/{OUTER_SPLITS} outer folds complete.",
            flush=True,
        )
    return summary


# ---------------------------------------------------------------------------
# 8. Built-in self-test: optimized Ridge path vs sklearn Ridge
# ---------------------------------------------------------------------------
def self_test() -> None:
    rng = np.random.default_rng(20261212)
    n_train, n_valid, n_features = 72, 24, 320
    Xtr = rng.normal(size=(n_train, n_features)).astype(np.float64)
    Xva = rng.normal(size=(n_valid, n_features)).astype(np.float64)
    ytr = rng.normal(size=n_train).astype(np.float64)
    alphas = np.array([0.1, 1.0, 10.0, 1000.0], dtype=np.float64)

    path_predictions, _ = ridge_alpha_path_predict(
        Xtr.copy(), ytr.copy(), Xva.copy(), alphas
    )
    max_abs_error = 0.0
    for alpha in alphas:
        ref = Ridge(
            alpha=float(alpha), fit_intercept=True, solver="cholesky"
        ).fit(Xtr, ytr).predict(Xva)
        err = float(np.max(np.abs(ref - path_predictions[float(alpha)])))
        max_abs_error = max(max_abs_error, err)
        if not np.allclose(ref, path_predictions[float(alpha)], rtol=1e-7, atol=1e-8):
            raise AssertionError(
                f"Ridge path differs from sklearn Ridge for alpha={alpha}: max_abs_error={err}"
            )

    # Check fold-local most-frequent imputation + MinMax(-1,1) scaling.
    Xmiss = Xtr.copy()
    Xmiss[0, 0] = np.nan
    imp = make_imputer()
    Ximp = imp.fit_transform(Xmiss)
    if Ximp.shape != Xmiss.shape or not np.isfinite(Ximp).all():
        raise AssertionError("Most-frequent-imputation self-test failed.")
    sx = MinMaxScaler(feature_range=(-1, 1), copy=True)
    Xscaled = sx.fit_transform(Ximp)
    if (
        Xscaled.shape != Xmiss.shape
        or not np.isfinite(Xscaled).all()
        or float(np.min(Xscaled)) < -1.0 - 1e-12
        or float(np.max(Xscaled)) > 1.0 + 1e-12
    ):
        raise AssertionError("MinMax(-1,1) scaling self-test failed.")

    print("[SELF-TEST PASS] dual eigendecomposition matches sklearn Ridge.")
    print(f"[SELF-TEST] max absolute prediction error={max_abs_error:.3e}")
    print("[SELF-TEST PASS] fold-local most-frequent imputation + MinMax(-1,1) scaling.")


# ---------------------------------------------------------------------------
# 9. CLI and main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--manifest-root", type=Path, required=False)
    p.add_argument("--out-root", type=Path, default=Path("results_rrblup20_wheat2000_p0_seedXX"))
    p.add_argument("--traits", nargs="+", choices=TRAITS, default=TRAITS)
    p.add_argument(
        "--n-trials", type=int, default=20,
        help="Number of leading alpha candidates (20 = full P0 nested alpha grid).",
    )
    p.add_argument(
        "--max-outer-folds", type=int, default=OUTER_SPLITS,
        choices=list(range(1, OUTER_SPLITS + 1)),
        help="Use 1 only for smoke test; formal P0 requires all 10 outer folds.",
    )
    p.add_argument("--blas-threads", type=int, default=1)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--no-save-models", action="store_true")
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--self-test", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.self_test:
        self_test()
        return
    if args.manifest_root is None:
        raise ValueError("--manifest-root is required unless --self-test is used.")
    if not 1 <= args.n_trials <= len(ALPHAS):
        raise ValueError(f"--n-trials must be in 1..{len(ALPHAS)}.")
    if not 1 <= args.max_outer_folds <= OUTER_SPLITS:
        raise ValueError(f"--max-outer-folds must be in 1..{OUTER_SPLITS}.")
    if args.blas_threads < 1:
        raise ValueError("--blas-threads must be >= 1.")
    if len(set(args.traits)) != len(args.traits):
        raise ValueError("Duplicate trait names are not allowed.")

    manifest_root = args.manifest_root.expanduser().resolve()
    out_root = args.out_root.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    summary_path = manifest_root / "manifest_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Shared manifest_summary.json not found: {summary_path}")
    manifest_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        manifest_summary.get("dataset") != DATASET
        or int(manifest_summary.get("outer_seed", manifest_summary.get("seed", -1))) != SEED
        or int(manifest_summary.get("outer_splits", -1)) != OUTER_SPLITS
        or int(manifest_summary.get("inner_splits", -1)) != INNER_SPLITS
        or manifest_summary.get("traits") != TRAITS
        or int(manifest_summary.get("n_snps", -1)) != EXPECTED_SNPS
        or int(manifest_summary.get("n_samples",
                                     manifest_summary.get("n_genotype_samples",
                                                           manifest_summary.get("source_panel_samples", -1)))) != EXPECTED_PANEL_N
    ):
        raise RuntimeError(
            "Shared manifest_summary.json does not match Wheat2000 P0 "
            f"({EXPECTED_PANEL_N} genotype samples, {EXPECTED_SNPS:,} SNPs, "
            f"six traits, 10x3 CV, seed={SEED})."
        )

    x_raw_path = manifest_root / DATASET / "X_raw.npy"
    marker_path = manifest_root / DATASET / "marker_manifest.csv"
    if not x_raw_path.is_file() or not marker_path.is_file():
        raise FileNotFoundError("Shared Rice manifest is missing X_raw.npy or marker_manifest.csv.")
    x_hash = sha256_array(np.load(x_raw_path, mmap_mode="r", allow_pickle=False))
    if manifest_summary.get("x_raw_sha256") is not None and x_hash != manifest_summary.get("x_raw_sha256"):
        raise RuntimeError("Shared X_raw.npy SHA256 differs from manifest_summary.json.")
    marker_df = pd.read_csv(marker_path, dtype=str, keep_default_na=False)
    required_marker_cols = {"marker_index_0based", "marker_id"}
    if not required_marker_cols.issubset(marker_df.columns) or len(marker_df) != EXPECTED_SNPS:
        raise RuntimeError(
            f"Shared marker_manifest.csv must have {EXPECTED_SNPS:,} ordered marker records."
        )
    marker_order_sha = sha256_strings(marker_df["marker_id"].astype(str).tolist())
    if marker_order_sha != manifest_summary.get("marker_order_sha256"):
        raise RuntimeError("Shared marker-order SHA256 mismatch.")

    print("=" * 108, flush=True)
    print("EAAI P0 | Wheat2000 | Python RidgeCV (historical label: rrBLUP) | nested 20-alpha", flush=True)
    print("=" * 108, flush=True)
    print(f"Manifest root : {manifest_root}", flush=True)
    print(f"Output root   : {out_root}", flush=True)
    print(f"Traits        : {args.traits}", flush=True)
    print(f"Panel         : {EXPECTED_PANEL_N} genotype samples x {EXPECTED_SNPS:,} QC-LD SNPs", flush=True)
    print(f"Task N        : {EXPECTED_TASK_N}", flush=True)
    print(f"Alpha grid    : {args.n_trials}/{len(ALPHAS)} values; logspace(-1,5,20) nested selection", flush=True)
    print(f"Outer/Inner   : shared 10-fold / 3-fold; split seed={SEED}", flush=True)
    print("Preprocessing : fold-local most_frequent imputation + MinMaxScaler(-1,1) for X; StandardScaler for y", flush=True)
    print("Solver        : cached dual Gram eigendecomposition for alpha sweep; sklearn Ridge final refit", flush=True)
    print("Device        : CPU (Ridge is not a GPU estimator)", flush=True)
    print("=" * 108, flush=True)

    summaries = []
    with threadpool_limits(limits=args.blas_threads):
        # Validate every selected trait before any fitting begins.
        tasks = {}
        for trait in args.traits:
            task = load_task(
                manifest_root, trait, manifest_summary,
                x_raw_path, marker_order_sha,
            )
            tasks[trait] = task
            print(
                f"[MANIFEST VALIDATED] {trait}: X_panel={task['X'].shape}; "
                f"task_N={len(task['y'])}; SNPs={task['X'].shape[1]}; "
                f"sample_hash={task['config'].get('sample_order_sha256')[:12]}",
                flush=True,
            )

        if args.validate_only:
            print(
                "[VALIDATE ONLY PASS] Shared Wheat2000 manifest validated; no model was fitted.",
                flush=True,
            )
            return

        manifest_summary_sha = sha256_file(summary_path)
        for trait in args.traits:
            print("\n" + "#" * 108, flush=True)
            print(f"START {trait}", flush=True)
            summary = run_task(
                tasks[trait], trait, out_root, args, manifest_summary_sha
            )
            summaries.append(summary)

    combined = pd.DataFrame(summaries)
    formal = (
        set(args.traits) == set(TRAITS)
        and len(args.traits) == len(TRAITS)
        and args.n_trials == len(ALPHAS)
        and args.max_outer_folds == OUTER_SPLITS
        and all(bool(x.get("Complete")) for x in summaries)
    )
    summary_name = (
        "Python_RidgeCV_Wheat2000_P0_SixTraits_Summary.csv"
        if formal else "Python_RidgeCV_Wheat2000_P0_Summary_PARTIAL.csv"
    )
    atomic_csv(combined, out_root / summary_name)
    run_summary = {
        "dataset": DATASET,
        "model": MODEL_NAME,
        "legacy_label": LEGACY_LABEL,
        "estimator": ESTIMATOR_NAME,
        "traits_requested": args.traits,
        "alpha_candidates_requested": int(args.n_trials),
        "outer_folds_requested": int(args.max_outer_folds),
        "inner_splits": INNER_SPLITS,
        "inner_candidate_evaluations_requested": int(
            args.n_trials * INNER_SPLITS * args.max_outer_folds * len(args.traits)
        ),
        "outer_refits_requested": int(args.max_outer_folds * len(args.traits)),
        "formal_run": bool(formal),
        "summary_file": summary_name,
        "device": "CPU; CUDA not applicable to sklearn Ridge",
        "software": package_versions(),
    }
    atomic_json(out_root / "run_summary.json", run_summary)
    print("\n" + "=" * 108, flush=True)
    print(f"[FINISHED] Python RidgeCV Wheat2000 P0 (seed-{SEED} manifest, {args.n_trials} alphas). Formal={formal}", flush=True)
    print(f"Summary: {out_root / summary_name}", flush=True)
    print("=" * 108, flush=True)


if __name__ == "__main__":
    main()
