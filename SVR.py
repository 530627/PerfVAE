#!/usr/bin/env python3
# -*- coding: utf-8 -*-
""" P0 nested-CV
tuning and evaluation for Wheat2000 (six traits).

Consumes and strictly validates the immutable shared Wheat2000 manifest created
by PerfVAE_Wheat2000_P0_NestedCV_GPU_Optimized.py. It never regenerates or changes folds.


-----------------------------------------------------------------------
- Six independent traits: TKW, TESTW, LENGTH, WIDTH, HARD, PROT.
- Outer CV: 10 folds; inner CV: 3 folds within each outer-training partition.
- Six predeclared LinearSVR candidates LR01-LR06 (C, epsilon, loss); see CANDIDATES.
- Candidate selection: minimum mean inner-validation RMSE in original phenotype
  units; mean Pearson is used only to break an exact RMSE tie.
- Refit the selected candidate on the complete outer-training partition.
- Outer-test data are used once, for final evaluation only.

Fold-safe preprocessing follows the common Wheat2000 P0 data protocol:
- -1 is a valid genotype code and is NOT treated as missing.
- True NaNs are imputed using most-frequent values fitted on the training fold.
- SNPs are transformed with MinMaxScaler(feature_range=(-1, 1)), fitted on
  the current training fold only.
- Phenotypes are standardized with a training-fold StandardScaler; predictions
  are inverse-transformed to the original phenotype scale for model selection
  and reporting.

LinearSVR is implemented by scikit-learn/LIBLINEAR and runs on CPU; it has no
epochs, early stopping, learning-rate scheduler, or native PyTorch GPU execution.
No model weights are serialized by this script.
Split seed is read from env WHEAT2000_SEED (default 42; 42/44/3067).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVR

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# 1. Frozen P0 protocol and search space
# -----------------------------------------------------------------------------
DATASET = "Wheat2000"
MODEL_NAME = "SVR"
SCRIPT_VERSION = "Wheat2000-P0-v1.0"
TRAITS = ["TKW", "TESTW", "LENGTH", "WIDTH", "HARD", "PROT"]
SEED = int(os.environ.get("WHEAT2000_SEED", "42"))  # export WHEAT2000_SEED=42/44/3067 to choose split seed
EXPECTED_SOURCE_N = 2000
EXPECTED_SNPS = 33709
OUTER_SPLITS = 10
INNER_SPLITS = 3
TOL = 1e-4
MAX_ITER = 50000

# Six predeclared SVR candidates (C, epsilon, loss). C spans the range below
# and at the inner-fold plateau observed for the standardized Wheat2000 genotypes.
CANDIDATES = [
    {"candidate_id": "LR01", "C": 1e-5, "epsilon": 0.1, "loss": "epsilon_insensitive"},
    {"candidate_id": "LR02", "C": 3e-5, "epsilon": 0.1, "loss": "epsilon_insensitive"},
    {"candidate_id": "LR03", "C": 1e-4, "epsilon": 0.1, "loss": "epsilon_insensitive"},
    {"candidate_id": "LR04", "C": 3e-4, "epsilon": 0.1, "loss": "epsilon_insensitive"},
    {"candidate_id": "LR05", "C": 1e-4, "epsilon": 0.01, "loss": "epsilon_insensitive"},
    {"candidate_id": "LR06", "C": 1e-4, "epsilon": 0.1, "loss": "squared_epsilon_insensitive"},
]
METRICS = ["Pearson", "R2", "MSE", "RMSE", "MAE", "Bias", "nRMSE"]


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
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def json_write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def csv_write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def protocol_script_sha256() -> str:
    return sha256_file(Path(__file__))


def package_versions() -> dict:
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "cpu_count": os.cpu_count(),
    }


def validate_partition(indices: np.ndarray, n: int, label: str) -> None:
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) == 0:
        raise RuntimeError(f"{label}: invalid or empty index array.")
    if len(np.unique(indices)) != len(indices):
        raise RuntimeError(f"{label}: duplicate indices.")
    if np.any(indices < 0) or np.any(indices >= n):
        raise RuntimeError(f"{label}: index outside [0, {n}).")


def resolve_manifest_path(value: str | None, fallback: Path, label: str) -> Path:
    p = Path(value) if value else fallback
    if not p.is_absolute():
        p = p.resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Missing {label}: {p}")
    return p.resolve()


# -----------------------------------------------------------------------------
# 2. Shared manifest loading and strict validation
# -----------------------------------------------------------------------------
def load_task(manifest_root: Path, env: str) -> dict:
    task_dir = manifest_root / DATASET / env
    cfg_path = task_dir / "task_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Shared manifest not found for {env}: {cfg_path}\n"
            "Run PerfVAE_Wheat2000_P0_NestedCV.py first and pass its exact manifest directory."
        )
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("dataset") != DATASET or cfg.get("trait") != env:
        raise RuntimeError(f"{env}: manifest identity mismatch: {cfg.get('dataset')}/{cfg.get('trait')}.")

    x_path = resolve_manifest_path(cfg.get("x_raw_path"), manifest_root / DATASET / "X_raw.npy", "X_raw.npy")
    y_path = resolve_manifest_path(cfg.get("y_path"), task_dir / "y.npy", f"{env}/y.npy")
    rows_path = resolve_manifest_path(cfg.get("source_row_indices_path"), task_dir / "source_row_indices.npy", f"{env}/source_row_indices.npy")
    sample_path = resolve_manifest_path(cfg.get("sample_manifest_path"), task_dir / "sample_manifest.csv", f"{env}/sample_manifest.csv")
    outer_path = resolve_manifest_path(cfg.get("outer_folds_path"), task_dir / "outer_folds.csv", f"{env}/outer_folds.csv")
    inner_path = resolve_manifest_path(cfg.get("inner_folds_path"), task_dir / "inner_folds.csv", f"{env}/inner_folds.csv")

    X_full = np.load(x_path, mmap_mode="r", allow_pickle=False)
    y = np.load(y_path, allow_pickle=False).astype(np.float32).reshape(-1)
    source_rows = np.load(rows_path, allow_pickle=False).astype(np.int64).reshape(-1)
    sample_df = pd.read_csv(sample_path, dtype={"sample_id": str})
    sample_df = sample_df.sort_values("aligned_index_0based").reset_index(drop=True)
    outer_df = pd.read_csv(outer_path)
    inner_df = pd.read_csv(inner_path)

    if X_full.ndim != 2 or X_full.shape != (EXPECTED_SOURCE_N, EXPECTED_SNPS):
        raise RuntimeError(f"{env}: expected X_raw shape {(EXPECTED_SOURCE_N, EXPECTED_SNPS)}, got {X_full.shape}.")
    if int(cfg.get("n_samples", -1)) != EXPECTED_SOURCE_N or int(cfg.get("n_snps", -1)) != EXPECTED_SNPS:
        raise RuntimeError(
            f"{env}: task_config dimensions do not match Wheat2000 P0: "
            f"n_samples={cfg.get('n_samples')}, n_snps={cfg.get('n_snps')}."
        )
    if np.isinf(np.asarray(X_full)).any():
        raise RuntimeError(f"{env}: X_raw contains +/-Inf. True NaNs are permitted and are imputed within training folds.")
    if len(y) != int(cfg.get("n_samples", -1)):
        raise RuntimeError(f"{env}: y length differs from task_config n_samples.")
    if len(source_rows) != len(y) or len(sample_df) != len(y):
        raise RuntimeError(f"{env}: y/source_rows/sample_manifest lengths differ.")
    if not np.isfinite(y).all():
        raise RuntimeError(f"{env}: y contains NaN/Inf; shared manifest should contain complete phenotype rows only.")

    required_cols = {"aligned_index_0based", "source_row_index_0based", "sample_id", "phenotype"}
    missing_cols = required_cols - set(sample_df.columns)
    if missing_cols:
        raise RuntimeError(f"{env}: sample_manifest missing columns {sorted(missing_cols)}.")
    aligned = sample_df["aligned_index_0based"].to_numpy(dtype=np.int64)
    if not np.array_equal(aligned, np.arange(len(y), dtype=np.int64)):
        raise RuntimeError(f"{env}: aligned indices must be contiguous 0..N-1.")
    sample_ids = sample_df["sample_id"].astype(str).to_numpy()
    if len(set(sample_ids.tolist())) != len(sample_ids):
        raise RuntimeError(f"{env}: duplicate sample IDs in manifest.")
    if sha256_strings(sample_ids) != cfg.get("sample_order_sha256"):
        raise RuntimeError(f"{env}: sample_order_sha256 mismatch.")
    if not np.array_equal(source_rows, sample_df["source_row_index_0based"].to_numpy(dtype=np.int64)):
        raise RuntimeError(f"{env}: source_row_indices.npy disagrees with sample_manifest.csv.")
    if not np.allclose(y.astype(np.float64), sample_df["phenotype"].to_numpy(dtype=np.float64), rtol=1e-6, atol=1e-7):
        raise RuntimeError(f"{env}: y.npy disagrees with sample_manifest.csv.")
    if np.any(source_rows < 0) or np.any(source_rows >= X_full.shape[0]):
        raise RuntimeError(f"{env}: source row index outside X_raw.")
    if not np.array_equal(source_rows, np.arange(EXPECTED_SOURCE_N, dtype=np.int64)):
        raise RuntimeError(
            f"{env}: Wheat2000 source rows must preserve the audited 0..1999 row-order alignment."
        )

    n = len(y)
    if set(outer_df["outer_fold"].astype(int).unique()) != set(range(1, OUTER_SPLITS + 1)):
        raise RuntimeError(f"{env}: outer manifest must contain exactly 10 folds.")
    if set(inner_df["outer_fold"].astype(int).unique()) != set(range(1, OUTER_SPLITS + 1)):
        raise RuntimeError(f"{env}: inner manifest must contain all 10 outer folds.")

    outer_map, inner_map, all_test = {}, {}, []
    for outer_fold in range(1, OUTER_SPLITS + 1):
        odf = outer_df[outer_df.outer_fold.astype(int) == outer_fold]
        train_idx = odf.loc[odf["set"].astype(str).str.lower() == "train", "aligned_index_0based"].to_numpy(dtype=np.int64)
        test_idx = odf.loc[odf["set"].astype(str).str.lower() == "test", "aligned_index_0based"].to_numpy(dtype=np.int64)
        validate_partition(train_idx, n, f"{env}/outer{outer_fold}/train")
        validate_partition(test_idx, n, f"{env}/outer{outer_fold}/test")
        if set(train_idx) & set(test_idx) or set(train_idx) | set(test_idx) != set(range(n)):
            raise RuntimeError(f"{env}/outer{outer_fold}: outer train/test partition invalid.")
        all_test.extend(test_idx.tolist())
        if "sample_id" in odf.columns:
            for row in odf.itertuples(index=False):
                idx = int(getattr(row, "aligned_index_0based"))
                if str(getattr(row, "sample_id")) != sample_ids[idx]:
                    raise RuntimeError(f"{env}/outer{outer_fold}: sample ID mismatch at aligned index {idx}.")

        idf = inner_df[inner_df.outer_fold.astype(int) == outer_fold]
        if set(idf.inner_fold.astype(int).unique()) != set(range(1, INNER_SPLITS + 1)):
            raise RuntimeError(f"{env}/outer{outer_fold}: inner manifest must contain exactly 3 folds.")
        inner_map[outer_fold] = {}
        valid_seen = []
        for inner_fold in range(1, INNER_SPLITS + 1):
            fdf = idf[idf.inner_fold.astype(int) == inner_fold]
            itr = fdf.loc[fdf["set"].astype(str).str.lower() == "train", "aligned_index_0based"].to_numpy(dtype=np.int64)
            iva = fdf.loc[fdf["set"].astype(str).str.lower() == "valid", "aligned_index_0based"].to_numpy(dtype=np.int64)
            validate_partition(itr, n, f"{env}/outer{outer_fold}/inner{inner_fold}/train")
            validate_partition(iva, n, f"{env}/outer{outer_fold}/inner{inner_fold}/valid")
            if set(itr) & set(iva) or set(itr) | set(iva) != set(train_idx):
                raise RuntimeError(f"{env}/outer{outer_fold}/inner{inner_fold}: inner partition does not match outer train.")
            valid_seen.extend(iva.tolist())
            if "sample_id" in fdf.columns:
                for row in fdf.itertuples(index=False):
                    idx = int(getattr(row, "aligned_index_0based"))
                    if str(getattr(row, "sample_id")) != sample_ids[idx]:
                        raise RuntimeError(f"{env}/outer{outer_fold}/inner{inner_fold}: sample ID mismatch.")
            inner_map[outer_fold][inner_fold] = {"train": np.sort(itr), "valid": np.sort(iva)}
        if len(valid_seen) != len(set(valid_seen)) or set(valid_seen) != set(train_idx):
            raise RuntimeError(f"{env}/outer{outer_fold}: inner validation folds do not cover outer train exactly once.")
        outer_map[outer_fold] = {"train": np.sort(train_idx), "test": np.sort(test_idx)}

    if len(all_test) != n or len(set(all_test)) != n:
        raise RuntimeError(f"{env}: outer test folds do not cover every sample exactly once.")

    # Align the genotype matrix to the phenotype-complete sample order from manifest.
    X = np.asarray(X_full[source_rows], dtype=np.float32)
    if X.shape != (n, EXPECTED_SNPS):
        raise RuntimeError(f"{env}: aligned X shape mismatch: {X.shape}; expected {(n, EXPECTED_SNPS)}.")
    if np.isinf(X).any():
        raise RuntimeError(f"{env}: aligned genotype contains +/-Inf.")

    return {
        "env": env,
        "config": cfg,
        "X": X,
        "y": y,
        "source_rows": source_rows,
        "sample_ids": sample_ids,
        "outer": outer_map,
        "inner": inner_map,
        "paths": {"x": x_path, "y": y_path, "outer": outer_path, "inner": inner_path},
    }


# -----------------------------------------------------------------------------
# 3. Fold-safe preprocessing, metrics, and model helpers
# -----------------------------------------------------------------------------
def make_imputer() -> SimpleImputer:
    try:
        return SimpleImputer(strategy="most_frequent", keep_empty_features=True)
    except TypeError:  # compatibility with older scikit-learn
        return SimpleImputer(strategy="most_frequent")


def fit_preprocessing(X_train: np.ndarray, y_train: np.ndarray):
    imputer = make_imputer()
    Xtr_imp = imputer.fit_transform(X_train).astype(np.float32, copy=False)
    if Xtr_imp.shape[1] != X_train.shape[1]:
        raise RuntimeError(
            "SimpleImputer changed SNP dimensionality. This usually means an all-missing SNP column "
            "and an old scikit-learn version without keep_empty_features support."
        )
    if not np.isfinite(Xtr_imp).all():
        raise RuntimeError("Training genotype still contains non-finite values after imputation.")
    scaler_x = MinMaxScaler(feature_range=(-1, 1), copy=True)
    Xtr = scaler_x.fit_transform(Xtr_imp).astype(np.float32, copy=False)
    scaler_y = StandardScaler()
    ytr_scaled = scaler_y.fit_transform(np.asarray(y_train, dtype=np.float64).reshape(-1, 1)).reshape(-1)
    return imputer, scaler_x, scaler_y, Xtr, ytr_scaled


def transform_X(X: np.ndarray, imputer: SimpleImputer, scaler_x: MinMaxScaler) -> np.ndarray:
    Xi = imputer.transform(X).astype(np.float32, copy=False)
    expected_features = int(getattr(scaler_x, "n_features_in_", EXPECTED_SNPS))
    if Xi.ndim != 2 or Xi.shape[1] != expected_features or not np.isfinite(Xi).all():
        raise RuntimeError("Validation/test genotype has invalid values after training-fitted imputation.")
    return scaler_x.transform(Xi).astype(np.float32, copy=False)


def safe_pearson(y_true, y_pred) -> float:
    a = np.asarray(y_true, dtype=np.float64).reshape(-1)
    b = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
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


def make_model(params: dict) -> LinearSVR:
    return LinearSVR(
        C=float(params["C"]),
        epsilon=float(params["epsilon"]),
        loss=str(params["loss"]),
        tol=TOL,
        max_iter=MAX_ITER,
        fit_intercept=True,
        intercept_scaling=1.0,
        random_state=int(SEED),
    )


def predict_original_units(model: LinearSVR, X_scaled: np.ndarray, scaler_y: StandardScaler) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    pred_scaled = model.predict(X_scaled)
    inference_time = time.perf_counter() - t0
    pred = scaler_y.inverse_transform(np.asarray(pred_scaled).reshape(-1, 1)).reshape(-1)
    return pred.astype(np.float64), float(inference_time)


def prepare_inner_splits(task: dict, outer_fold: int) -> list[dict]:
    """Fit all preprocessing separately within each inner-training partition."""
    prepared = []
    X, y = task["X"], task["y"]
    for inner_fold in range(1, INNER_SPLITS + 1):
        idx = task["inner"][outer_fold][inner_fold]
        tr, va = idx["train"], idx["valid"]
        imputer, scaler_x, scaler_y, Xtr, ytr = fit_preprocessing(X[tr], y[tr])
        Xva = transform_X(X[va], imputer, scaler_x)
        yva_original = y[va].astype(np.float64)
        prepared.append({
            "inner_fold": inner_fold,
            "X_train": Xtr,
            "y_train_scaled": ytr,
            "X_valid": Xva,
            "y_valid_original": yva_original,
            "scaler_y": scaler_y,
            "train_n": len(tr),
            "valid_n": len(va),
        })
    return prepared


# -----------------------------------------------------------------------------
# 4. Inner search and outer-fold evaluation
# -----------------------------------------------------------------------------
def evaluate_candidates(prepared_splits: list[dict], candidates: list[dict], outer_fold: int, fold_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    detailed_rows = []
    for candidate in candidates:
        for split in prepared_splits:
            model = make_model(candidate)
            t0 = time.perf_counter()
            model.fit(split["X_train"], split["y_train_scaled"])
            fit_time = time.perf_counter() - t0
            pred, infer_time = predict_original_units(model, split["X_valid"], split["scaler_y"])
            metrics = calculate_metrics(split["y_valid_original"], pred)
            detailed_rows.append({
                "dataset": DATASET,
                "model": MODEL_NAME,
                "outer_fold": int(outer_fold),
                "candidate_id": candidate["candidate_id"],
                "inner_fold": int(split["inner_fold"]),
                "C": float(candidate["C"]),
                "epsilon": float(candidate["epsilon"]),
                "loss": candidate["loss"],
                "train_n": int(split["train_n"]),
                "valid_n": int(split["valid_n"]),
                **metrics,
                "fit_time_s": float(fit_time),
                "inference_time_s": float(infer_time),
                "inference_ms_per_sample": float(infer_time * 1000.0 / max(split["valid_n"], 1)),
                "nonzero_coefs": int(np.count_nonzero(model.coef_)),
                "solver_iterations": int(getattr(model, "n_iter_", -1)),
            })
            del model

    detail_df = pd.DataFrame(detailed_rows)
    summary_rows = []
    for candidate in candidates:
        sub = detail_df[detail_df.candidate_id == candidate["candidate_id"]]
        row = {
            "candidate_id": candidate["candidate_id"],
            "C": float(candidate["C"]),
            "epsilon": float(candidate["epsilon"]),
            "loss": candidate["loss"],
            "inner_folds": int(sub.inner_fold.nunique()),
            "Inner_RMSE_Mean": float(sub.RMSE.mean()),
            "Inner_RMSE_SD": float(sub.RMSE.std(ddof=1)),
            "Inner_Pearson_Mean": float(sub.Pearson.mean()),
            "Inner_Pearson_SD": float(sub.Pearson.std(ddof=1)),
            "Inner_MAE_Mean": float(sub.MAE.mean()),
            "Mean_Fit_Time_s": float(sub.fit_time_s.mean()),
            "Mean_Inference_ms_per_sample": float(sub.inference_ms_per_sample.mean()),
            "Mean_Nonzero_Coefs": float(sub.nonzero_coefs.mean()),
            "Mean_Solver_Iterations": float(sub.solver_iterations.mean()),
        }
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    if not np.isfinite(summary_df["Inner_RMSE_Mean"].to_numpy(dtype=float)).all():
        raise RuntimeError(f"Outer fold {outer_fold}: non-finite candidate inner RMSE.")

    # Match the PerfVAE P0 rule: RMSE is primary; Pearson is used only when
    # candidate mean RMSE values are equal within numerical tolerance.
    ranked = summary_df.sort_values("candidate_id").reset_index(drop=True)
    selected_idx = None
    best_rmse = float("inf")
    best_pearson = float("nan")
    for idx, row in ranked.iterrows():
        curr_rmse = float(row["Inner_RMSE_Mean"])
        curr_pearson = float(row["Inner_Pearson_Mean"])
        is_better = curr_rmse < best_rmse - 1e-12
        tie_better = (
            abs(curr_rmse - best_rmse) <= 1e-12
            and np.isfinite(curr_pearson)
            and (not np.isfinite(best_pearson) or curr_pearson > best_pearson)
        )
        if selected_idx is None or is_better or tie_better:
            selected_idx = idx
            best_rmse = curr_rmse
            best_pearson = curr_pearson
    summary_df = ranked.copy()
    summary_df["Selected"] = summary_df.index == selected_idx
    summary_df = summary_df.sort_values(
        ["Selected", "Inner_RMSE_Mean", "candidate_id"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    selected_row = summary_df.iloc[0]
    selected = next(c for c in candidates if c["candidate_id"] == selected_row.candidate_id)
    csv_write(detail_df, fold_dir / "inner_candidate_results.csv")
    csv_write(summary_df, fold_dir / "candidate_summary.csv")
    json_write(fold_dir / "selected_params.json", {
        "dataset": DATASET,
        "model": MODEL_NAME,
        "outer_fold": int(outer_fold),
        "selection_rule": "minimum mean 3-fold inner-validation RMSE in original phenotype units; mean Pearson breaks an exact RMSE tie",
        "selected_candidate": selected,
        "selected_inner_mean_rmse": float(selected_row.Inner_RMSE_Mean),
        "selected_inner_sd_rmse": float(selected_row.Inner_RMSE_SD),
    })
    return detail_df, summary_df, selected


def run_outer_fold(task: dict, env: str, outer_fold: int, env_dir: Path, run_signature: str, candidates: list[dict], no_resume: bool) -> dict:
    fold_dir = env_dir / f"outer_fold_{outer_fold:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    result_path = fold_dir / "best_params_and_fold_result.json"
    pred_path = fold_dir / "outer_test_predictions.csv"
    if not no_resume and result_path.is_file() and pred_path.is_file():
        old = json.loads(result_path.read_text(encoding="utf-8"))
        if old.get("run_signature") == run_signature:
            print(f"[RESUME] {env}/outer_fold_{outer_fold:02d} already complete.", flush=True)
            return old
        raise RuntimeError(f"Existing result has a different run signature: {result_path}. Use a new --out-root.")

    print(f"\n[OUTER] {MODEL_NAME} | {env} | fold {outer_fold:02d}/{OUTER_SPLITS}", flush=True)
    inner_prepared = prepare_inner_splits(task, outer_fold)
    detail_df, candidate_summary, selected = evaluate_candidates(inner_prepared, candidates, outer_fold, fold_dir)

    train_idx = task["outer"][outer_fold]["train"]
    test_idx = task["outer"][outer_fold]["test"]
    X, y = task["X"], task["y"]

    # Final refit: fit all preprocessing on the complete outer-training partition.
    imputer, scaler_x, scaler_y, Xtr, ytr = fit_preprocessing(X[train_idx], y[train_idx])
    Xte = transform_X(X[test_idx], imputer, scaler_x)
    model = make_model(selected)
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    fit_time = float(time.perf_counter() - t0)
    pred, inference_time = predict_original_units(model, Xte, scaler_y)
    observed = y[test_idx].astype(np.float64)
    metrics = calculate_metrics(observed, pred)
    n_nonzero = int(np.count_nonzero(model.coef_))
    n_iter = int(getattr(model, "n_iter_", -1))

    pred_df = pd.DataFrame({
        "Dataset": DATASET,
        "Model": MODEL_NAME,
        "Trait": env,
        "Outer_Fold": int(outer_fold),
        "Aligned_Index_0Based": test_idx.astype(int),
        "Source_Row_Index_0Based": task["source_rows"][test_idx].astype(int),
        "Sample_ID": task["sample_ids"][test_idx].astype(str),
        "Observed": observed,
        "Predicted": pred,
    }).sort_values("Aligned_Index_0Based").reset_index(drop=True)
    csv_write(pred_df, pred_path)

    result = {
        "dataset": DATASET,
        "model": MODEL_NAME,
        "trait": env,
        "outer_fold": int(outer_fold),
        "run_signature": run_signature,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_snps": EXPECTED_SNPS,
        "selected_candidate": selected,
        "selected_inner_mean_rmse": float(candidate_summary.iloc[0].Inner_RMSE_Mean),
        "selected_inner_sd_rmse": float(candidate_summary.iloc[0].Inner_RMSE_SD),
        "inner_candidate_results_file": str((fold_dir / "inner_candidate_results.csv").resolve()),
        "candidate_summary_file": str((fold_dir / "candidate_summary.csv").resolve()),
        "metrics": metrics,
        "fit_time_s": fit_time,
        "inference_time_s": inference_time,
        "inference_ms_per_sample": float(inference_time * 1000.0 / max(len(test_idx), 1)),
        "nonzero_coefs": n_nonzero,
        "solver_iterations": n_iter,
        "preprocessing": {
            "genotype": "train-only most_frequent imputation of true NaN; -1 retained as valid; train-only MinMaxScaler(feature_range=(-1,1))",
            "phenotype": "train-only StandardScaler; inverse transform predictions to original units",
        },
        "selection_rule": "minimum mean 3-fold inner-validation RMSE in original phenotype units; mean Pearson breaks an exact RMSE tie",
        "outer_test_used_for_selection": False,
        "weights_saved": False,
    }
    json_write(result_path, result)

    print(
        f"[OUTER RESULT] {MODEL_NAME}/{env}/O{outer_fold:02d} {selected['candidate_id']} "
        f"C={selected['C']} eps={selected['epsilon']} loss={selected['loss']} | "
        f"r={metrics['Pearson']:.4f} RMSE={metrics['RMSE']:.5f} "
        f"MAE={metrics['MAE']:.5f} nnz={n_nonzero} iters={n_iter} fit={fit_time:.2f}s",
        flush=True,
    )
    del model, imputer, scaler_x, scaler_y, Xtr, Xte, inner_prepared, detail_df, candidate_summary
    return result


def collect_completed(env_dir: Path, run_signature: str) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    results, pred_frames, candidate_frames = [], [], []
    for outer_fold in range(1, OUTER_SPLITS + 1):
        fold_dir = env_dir / f"outer_fold_{outer_fold:02d}"
        rp = fold_dir / "best_params_and_fold_result.json"
        pp = fold_dir / "outer_test_predictions.csv"
        cp = fold_dir / "inner_candidate_results.csv"
        if rp.is_file() and pp.is_file() and cp.is_file():
            row = json.loads(rp.read_text(encoding="utf-8"))
            if row.get("run_signature") != run_signature:
                raise RuntimeError(f"{rp}: run signature mismatch.")
            results.append(row)
            pred_frames.append(pd.read_csv(pp))
            candidate_frames.append(pd.read_csv(cp))
    results.sort(key=lambda z: int(z["outer_fold"]))
    pred_df = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    candidate_df = pd.concat(candidate_frames, ignore_index=True) if candidate_frames else pd.DataFrame()
    if len(pred_df):
        pred_df = pred_df.sort_values(["Outer_Fold", "Aligned_Index_0Based"]).reset_index(drop=True)
    return results, pred_df, candidate_df


def summarize_environment(env: str, env_dir: Path, results: list[dict], pred_df: pd.DataFrame, candidate_df: pd.DataFrame, complete: bool) -> dict:
    fold_rows = []
    for r in results:
        fold_rows.append({
            "Dataset": r["dataset"],
            "Model": r["model"],
            "Trait": r["trait"],
            "Outer_Fold": r["outer_fold"],
            "Train_N": r["n_train"],
            "Test_N": r["n_test"],
            "SNPs": r["n_snps"],
            "Selected_Candidate": r["selected_candidate"]["candidate_id"],
            "C": r["selected_candidate"]["C"],
            "Epsilon": r["selected_candidate"]["epsilon"],
            "Loss": r["selected_candidate"]["loss"],
            "Inner_RMSE_Mean": r["selected_inner_mean_rmse"],
            "Inner_RMSE_SD": r["selected_inner_sd_rmse"],
            **r["metrics"],
            "Fit_Time_s": r["fit_time_s"],
            "Inference_Time_s": r["inference_time_s"],
            "Inference_ms_per_sample": r["inference_ms_per_sample"],
            "Nonzero_Coefs": r["nonzero_coefs"],
            "Solver_Iterations": r["solver_iterations"],
        })
    fold_df = pd.DataFrame(fold_rows).sort_values("Outer_Fold") if fold_rows else pd.DataFrame()
    csv_write(fold_df, env_dir / "FoldResults.csv")
    csv_write(pred_df, env_dir / ("Predictions.csv" if complete else "Predictions_PARTIAL.csv"))
    csv_write(candidate_df, env_dir / "AllInnerCandidateResults.csv")

    summary = {
        "Dataset": DATASET,
        "Model": MODEL_NAME,
        "Trait": env,
        "N": int(pred_df["Sample_ID"].nunique()) if len(pred_df) else 0,
        "SNPs": EXPECTED_SNPS,
        "Outer_Folds_Completed": int(len(fold_df)),
        "Outer_Folds_Expected": OUTER_SPLITS,
        "Complete_10Fold_Result": bool(complete),
        "Solver": "scikit-learn LinearSVR (LIBLINEAR coordinate descent; linear, no kernel)",
        "Kernel": "linear (no kernel function; LIBLINEAR LinearSVR)",
        "Loss_Family": "epsilon_insensitive (L1) / squared_epsilon_insensitive (L2), per candidate",
        "Candidate_Budget": int(candidate_df["candidate_id"].nunique()) if len(candidate_df) else 0,
        "Inner_Fits_Per_Outer_Fold": int(candidate_df["candidate_id"].nunique()) * INNER_SPLITS if len(candidate_df) else 0,
        "Total_Inner_Fits_Per_Trait": int(candidate_df["candidate_id"].nunique()) * INNER_SPLITS * OUTER_SPLITS if len(candidate_df) else 0,
        "Execution": "CPU-based scikit-learn LinearSVR (LIBLINEAR); no CUDA acceleration; no weights saved",
        "Seed": SEED,
        "Selection": "minimum mean 3-fold inner-validation RMSE in original phenotype units; mean Pearson breaks an exact RMSE tie",
        "X_Preprocessing": "training-fold most_frequent imputation of true NaN; -1 retained; training-fold MinMaxScaler(feature_range=(-1,1))",
        "Y_Preprocessing": "training-fold StandardScaler; inverse transform predictions to original units",
    }
    for metric in METRICS:
        summary[f"{metric}_Mean"] = float(fold_df[metric].mean()) if len(fold_df) else float("nan")
        summary[f"{metric}_SD"] = float(fold_df[metric].std(ddof=1)) if len(fold_df) > 1 else float("nan")
    if len(pred_df):
        oof = calculate_metrics(pred_df["Observed"].to_numpy(), pred_df["Predicted"].to_numpy())
        for metric, value in oof.items():
            summary[f"OOF_{metric}"] = float(value)
        for col, key in [("Fit_Time_s", "Fit_Time"), ("Inference_ms_per_sample", "Inference_ms_per_sample"),
                         ("Nonzero_Coefs", "Nonzero_Coefs"), ("Solver_Iterations", "Solver_Iterations")]:
            summary[f"{key}_Mean"] = float(fold_df[col].mean()) if len(fold_df) else float("nan")
            summary[f"{key}_SD"] = float(fold_df[col].std(ddof=1)) if len(fold_df) > 1 else float("nan")
    csv_write(pd.DataFrame([summary]), env_dir / ("Summary.csv" if complete else "Summary_PARTIAL.csv"))
    json_write(env_dir / "summary.json", summary)

    if len(fold_df):
        best_params = fold_df[["Outer_Fold", "Selected_Candidate", "C", "Epsilon", "Loss", "Inner_RMSE_Mean"]]
        csv_write(best_params, env_dir / "BestParamsByOuterFold.csv")
    return summary


def build_protocol(env: str, task: dict, candidates: list[dict]) -> tuple[dict, str]:
    protocol = {
        "dataset": DATASET,
        "model": MODEL_NAME,
        "trait": env,
        "script_version": SCRIPT_VERSION,
        "script_sha256": protocol_script_sha256(),
        "source_code_basis": "SVR_Wheat2000_P0_NestedCV.py adapted to the immutable Wheat2000 P0 manifest; preprocessing, folds, selection rule and output schema unchanged; estimator replaced by scikit-learn LinearSVR (LIBLINEAR linear, no kernel)",
        "seed": SEED,
        "outer_cv": "shared immutable Wheat2000 manifest; 10 folds; same outer partitions as PerfVAE and all baselines",
        "inner_cv": "shared immutable Wheat2000 manifest; 3 folds within each outer-training partition; same inner partitions as PerfVAE and all baselines",
        "candidate_budget": f"{len(candidates)} candidates x 3 inner folds per outer fold; formal budget is {len(candidates) * INNER_SPLITS} inner fits per outer fold and {len(candidates) * INNER_SPLITS * OUTER_SPLITS} per trait",
        "candidate_budget_rationale": "Six predeclared LinearSVR configurations LR01-LR06 spanning C, epsilon and epsilon-insensitive loss; the linear model has no kernel hyperparameters.",
        "candidate_configurations": candidates,
        "fixed_settings": {
            "execution": "scikit-learn LinearSVR / LIBLINEAR CPU implementation; no native CUDA training",
            "kernel": "linear (no kernel function)",
            "loss_family": "epsilon_insensitive (L1) and squared_epsilon_insensitive (L2)",
            "tol": TOL,
            "max_iter": MAX_ITER,
            "fit_intercept": True,
            "intercept_scaling": 1.0,
            "random_state": SEED,
            "early_stopping": "not applicable to LinearSVR",
            "scheduler": "not applicable to LinearSVR",
        },
        "preprocessing": {
            "X": "training-only SimpleImputer(strategy=most_frequent) for true NaN; -1 remains valid; training-only MinMaxScaler(feature_range=(-1,1))",
            "y": "training-only StandardScaler; predictions inverse-transformed to original phenotype units",
        },
        "execution_note": "LinearSVR is CPU-based through scikit-learn/LIBLINEAR; CUDA_VISIBLE_DEVICES does not accelerate this estimator. Model weights are never serialized.",
        "selection_rule": "minimum mean 3-fold inner-validation RMSE in original phenotype units; mean Pearson breaks an exact RMSE tie; six predeclared candidates; no outer-test tuning",
        "final_refit": "refit selected LinearSVR on the complete outer-training partition; no extra validation split",
        "manifest_identity": {
            "sample_order_sha256": task["config"].get("sample_order_sha256"),
            "marker_order_sha256": task["config"].get("marker_order_sha256"),
            "genotype_source_sha256": task["config"].get("genotype_source_sha256"),
            "phenotype_source_sha256": task["config"].get("phenotype_source_sha256"),
        },
        "software": package_versions(),
    }
    signature = sha256_json(protocol)
    protocol["run_signature"] = signature
    return protocol, signature


def prepare_environment_files(task: dict, env: str, env_dir: Path, candidates: list[dict]) -> tuple[dict, str]:
    env_dir.mkdir(parents=True, exist_ok=True)
    protocol, signature = build_protocol(env, task, candidates)
    protocol_path = env_dir / "run_protocol.json"
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text(encoding="utf-8"))
        if old.get("run_signature") != signature:
            raise RuntimeError(f"Existing protocol differs at {protocol_path}. Use a new --out-root to avoid mixing runs.")
    else:
        json_write(protocol_path, protocol)
    csv_write(pd.DataFrame(candidates), env_dir / "candidate_configurations.csv")
    csv_write(pd.read_csv(task["paths"]["outer"]), env_dir / "SharedManifest_OuterFolds.csv")
    csv_write(pd.read_csv(task["paths"]["inner"]), env_dir / "SharedManifest_InnerFolds.csv")
    return protocol, signature


def run_environment(task: dict, env: str, out_root: Path, args) -> dict:
    env_dir = out_root / MODEL_NAME / DATASET / env
    candidates = CANDIDATES[:args.n_trials]
    prepare_environment_files(task, env, env_dir, candidates)
    _, signature = build_protocol(env, task, candidates)

    for outer_fold in range(1, args.max_outer_folds + 1):
        run_outer_fold(task, env, outer_fold, env_dir, signature, candidates, args.no_resume)
        results, pred_df, candidate_df = collect_completed(env_dir, signature)
        complete = len(results) == OUTER_SPLITS and {int(r["outer_fold"]) for r in results} == set(range(1, OUTER_SPLITS + 1))
        summarize_environment(env, env_dir, results, pred_df, candidate_df, complete)

    results, pred_df, candidate_df = collect_completed(env_dir, signature)
    complete = len(results) == OUTER_SPLITS and {int(r["outer_fold"]) for r in results} == set(range(1, OUTER_SPLITS + 1))
    summary = summarize_environment(env, env_dir, results, pred_df, candidate_df, complete)
    if complete:
        print(f"[SUMMARY] {MODEL_NAME}/{env}: r={summary['Pearson_Mean']:.4f}±{summary['Pearson_SD']:.4f}; "
              f"RMSE={summary['RMSE_Mean']:.5f}±{summary['RMSE_SD']:.5f}", flush=True)
    else:
        print(f"[INCOMPLETE] {MODEL_NAME}/{env}: {len(results)}/{OUTER_SPLITS} outer folds complete.", flush=True)
    return summary


# -----------------------------------------------------------------------------
# 6. CLI and main
# -----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest-root", type=Path, required=True, help="Exact shared six-trait Wheat2000 manifest directory created by PerfVAE P0.")
    p.add_argument("--out-root", type=Path, required=True, help="Output root for LinearSVR Wheat2000 P0 results.")
    p.add_argument("--traits", nargs="+", choices=TRAITS, default=TRAITS)
    p.add_argument("--n-trials", type=int, default=6, help="Number of predeclared LinearSVR candidates (1-6; formal run=6).")
    p.add_argument("--max-outer-folds", type=int, default=10, help="Outer folds to run (debug only if <10).")
    p.add_argument("--no-resume", action="store_true", help="Recompute completed folds instead of resuming.")
    return p.parse_args()


def main():
    args = parse_args()
    if not (1 <= args.n_trials <= len(CANDIDATES)):
        raise ValueError(f"--n-trials must be in [1, {len(CANDIDATES)}].")
    if not (1 <= args.max_outer_folds <= OUTER_SPLITS):
        raise ValueError(f"--max-outer-folds must be in [1, {OUTER_SPLITS}].")
    manifest_root = args.manifest_root.resolve()
    if not manifest_root.is_dir():
        raise FileNotFoundError(f"Manifest directory does not exist: {manifest_root}")
    args.out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 100, flush=True)
    print(f"{MODEL_NAME} | {DATASET} | P0 nested CV", flush=True)
    print(f"Manifest : {manifest_root}", flush=True)
    print(f"Output   : {args.out_root.resolve()}", flush=True)
    print(f"Traits   : {args.traits}", flush=True)
    print(f"Seed     : {SEED}", flush=True)
    print(f"Candidates: {args.n_trials} | Outer folds: {args.max_outer_folds}", flush=True)
    print("Protocol : shared Wheat2000 10-fold outer + 3-fold inner; six predeclared LinearSVR candidates; fold-local preprocessing", flush=True)
    print("-1 is retained as a valid genotype code; true NaNs are imputed; X uses train-only MinMax(-1,1); y uses train-only StandardScaler.", flush=True)
    print("=" * 100, flush=True)

    summaries = []
    for env in args.traits:
        task = load_task(manifest_root, env)
        print(f"[MANIFEST OK] {env}: N={len(task['y'])}, SNPs={task['X'].shape[1]}, "
              f"missing_genotypes={int(np.isnan(task['X']).sum())}", flush=True)
        summary = run_environment(task, env, args.out_root.resolve(), args)
        summaries.append(summary)

    combined = pd.DataFrame(summaries)
    csv_write(combined, args.out_root.resolve() / f"{MODEL_NAME}_Wheat2000_P0_CombinedSummary.csv")
    json_write(args.out_root.resolve() / f"{MODEL_NAME}_Wheat2000_P0_RunSummary.json", {
        "dataset": DATASET,
        "model": MODEL_NAME,
        "seed": SEED,
        "traits": args.traits,
        "all_traits_complete": bool(len(summaries) == len(args.traits) and all(s["Complete_10Fold_Result"] for s in summaries)),
        "summaries": summaries,
    })
    print("\n[FINISHED] LinearSVR Wheat2000 P0 run completed for requested traits.", flush=True)


if __name__ == "__main__":
    main()
