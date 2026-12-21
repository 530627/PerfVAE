#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""XGBoost P0 nested-CV tuning and evaluation for Maize1404.
Consumes ONLY the immutable shared Maize1404 manifest created by the
PerfVAE Maize1404 P0 manifest builder: 1,404 source samples and the same
80,000-SNP QC-LD physical panel, with four phenotype-specific matched tasks.
Outer 10-fold / inner 3-fold; five predeclared G01-G05 candidates.
Training-only imputation and scaling; select by mean original-scale inner RMSE.
Native XGBoost CUDA histogram training when --device cuda; inner validation
early stopping (20 rounds), then outer refit for median selected best rounds.
Outer-test labels are never used for candidate selection or early stopping.
"""
from __future__ import annotations
import os
import argparse, gc, hashlib, json, os, platform, sys, time, warnings
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import scipy
import sklearn
import joblib
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
DATASET = "Maize1404"
MODEL_NAME = "XGBoost"
SCRIPT_VERSION = "Maize1404-P0-XGBoost"
TRAITS = ["PH", "DTA", "KWPE", "KNPR"]
SEED = int(os.environ.get("XGB_SEED", os.environ.get("MAIZE_SEED", "42")))  # export XGB_SEED=42/44/3067
OUTER_SPLITS = 10
INNER_SPLITS = 3
EXPECTED_GENOTYPE_SAMPLES = 1404
EXPECTED_SNPS = 80000
EXPECTED_TASK_N = {"PH": 1063, "DTA": 1096, "KWPE": 1084, "KNPR": 1097}
METRICS = ["Pearson", "R2", "MSE", "RMSE", "MAE", "Bias", "nRMSE"]

CANDIDATES = [
    {
        "candidate_id": "G01",
        "candidate_name": "600 trees depth-4 lr0.05 sub0.1 col0.1",
        "n_estimators": 600,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.1,
        "colsample_bytree": 0.1,
    },
    {
        "candidate_id": "G02",
        "candidate_name": "800 trees depth-3 lr0.15 sub0.2 col0.3",
        "n_estimators": 800,
        "max_depth": 3,
        "learning_rate": 0.15,
        "subsample": 0.2,
        "colsample_bytree": 0.3,
    },
    {
        "candidate_id": "G03",
        "candidate_name": "1000 trees depth-2 lr0.30 sub0.4 col0.5",
        "n_estimators": 1000,
        "max_depth": 2,
        "learning_rate": 0.30,
        "subsample": 0.4,
        "colsample_bytree": 0.5,
    },
    {
        "candidate_id": "G04",
        "candidate_name": "1200 trees depth-3 lr0.20 sub0.5 col0.7",
        "n_estimators": 1200,
        "max_depth": 3,
        "learning_rate": 0.20,
        "subsample": 0.5,
        "colsample_bytree": 0.7,
    },
    {
        "candidate_id": "G05",
        "candidate_name": "1500 trees depth-5 lr0.50 sub0.8 col0.9",
        "n_estimators": 1500,
        "max_depth": 5,
        "learning_rate": 0.50,
        "subsample": 0.8,
        "colsample_bytree": 0.9,
    },
]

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
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def csv_write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def _resolve_manifest_path(value: str | Path, task_dir: Path, manifest_root: Path) -> Path:
    p = Path(value).expanduser()
    if p.is_absolute():
        return p.resolve()
    p_task = (task_dir / p).resolve()
    if p_task.is_file():
        return p_task
    return (manifest_root / p).resolve()


def _read_vector(path: Path, dtype, preferred_columns=None):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        arr = np.load(path, allow_pickle=False)
    elif path.suffix.lower() in {".csv", ".tsv", ".txt"}:
        sep = "\t" if path.suffix.lower() == ".tsv" else ","
        df = pd.read_csv(path, sep=sep)
        col = None
        for name in preferred_columns or []:
            if name in df.columns:
                col = name
                break
        if col is None:
            if df.shape[1] != 1:
                raise RuntimeError(f"Cannot identify vector column in {path}; columns={list(df.columns)}")
            col = df.columns[0]
        arr = df[col].to_numpy()
    else:
        arr = np.loadtxt(path, dtype=dtype)
    return np.asarray(arr, dtype=dtype).reshape(-1)


def _first_existing_column(df: pd.DataFrame, choices: list[str], required=True):
    for col in choices:
        if col in df.columns:
            return col
    if required:
        raise RuntimeError(f"None of the required columns {choices} found; got {list(df.columns)}")
    return None


def _validate_partition(indices: np.ndarray, n: int, label: str) -> None:
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) == 0:
        raise RuntimeError(f"{label}: empty or invalid partition.")
    if len(np.unique(indices)) != len(indices):
        raise RuntimeError(f"{label}: duplicate indices.")
    if np.any(indices < 0) or np.any(indices >= n):
        raise RuntimeError(f"{label}: index outside [0,{n}).")


def _load_task_manifest(manifest_root: Path, trait: str) -> dict[str, Any]:
    task_dir = manifest_root / DATASET / trait
    cfg_path = task_dir / "task_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing shared Maize1404 task manifest: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("dataset") != DATASET or cfg.get("trait") != trait:
        raise RuntimeError(f"{trait}: task_config dataset/trait identity mismatch.")
    task_n = int(cfg.get("n_samples", -1))
    if task_n != EXPECTED_TASK_N[trait]:
        raise RuntimeError(f"{trait}: expected matched N={EXPECTED_TASK_N[trait]}, found {task_n}.")
    if int(cfg.get("source_genotype_rows", -1)) != EXPECTED_GENOTYPE_SAMPLES:
        raise RuntimeError(f"{trait}: source_genotype_rows must be {EXPECTED_GENOTYPE_SAMPLES}.")
    if int(cfg.get("n_snps", -1)) != EXPECTED_SNPS:
        raise RuntimeError(f"{trait}: expected {EXPECTED_SNPS:,} SNPs; found {cfg.get('n_snps')}.")

    keys = ["x_raw_path", "y_path", "source_row_indices_path", "sample_manifest_path", "outer_folds_path", "inner_folds_path"]
    paths = {}
    for key in keys:
        if key not in cfg:
            raise RuntimeError(f"{trait}: task_config missing {key}.")
        paths[key] = _resolve_manifest_path(cfg[key], task_dir, manifest_root)
        if not paths[key].is_file():
            raise FileNotFoundError(f"{trait}: missing manifest file {paths[key]}")
    for key in ("outer_folds_path", "inner_folds_path"):
        expected_hash = cfg.get(key.replace("_path", "_sha256"))
        if expected_hash and sha256_file(paths[key]) != expected_hash:
            raise RuntimeError(f"{trait}: {key} SHA256 mismatch; shared manifest was modified.")
    if cfg.get("x_raw_sha256") and sha256_file(paths["x_raw_path"]) != cfg["x_raw_sha256"]:
        raise RuntimeError(f"{trait}: X_raw file SHA256 mismatch.")

    X_full = np.load(paths["x_raw_path"], mmap_mode="r", allow_pickle=False)
    if X_full.shape != (EXPECTED_GENOTYPE_SAMPLES, EXPECTED_SNPS):
        raise RuntimeError(f"{trait}: X_raw shape {X_full.shape}; expected {(EXPECTED_GENOTYPE_SAMPLES, EXPECTED_SNPS)}.")
    if np.isinf(X_full).any():
        raise FloatingPointError(f"{trait}: X_raw contains +/-Inf; only true NaN may be imputed.")

    y = _read_vector(paths["y_path"], np.float32)
    source_rows = _read_vector(paths["source_row_indices_path"], np.int64,
                               ["source_row_index_0based", "source_row_index", "genotype_row_index"])
    sample_df = pd.read_csv(paths["sample_manifest_path"], dtype=str, keep_default_na=False)
    if "aligned_index_0based" in sample_df.columns:
        sample_df["aligned_index_0based"] = pd.to_numeric(sample_df["aligned_index_0based"], errors="raise").astype(np.int64)
        sample_df = sample_df.sort_values("aligned_index_0based").reset_index(drop=True)
    id_col = _first_existing_column(sample_df, ["sample_id", "SampleID", "Sample_ID", "Entry"])
    aligned_col = _first_existing_column(sample_df, ["aligned_index_0based", "aligned_index", "index"])
    source_col = _first_existing_column(sample_df, ["source_row_index_0based", "source_row_index", "genotype_row_index"])
    n = len(y)
    if n != task_n or len(source_rows) != n or len(sample_df) != n:
        raise RuntimeError(f"{trait}: y/source_rows/sample_manifest lengths disagree with task_config N={task_n}.")
    if not np.isfinite(y).all():
        raise FloatingPointError(f"{trait}: phenotype contains NaN/Inf.")
    if cfg.get("phenotype_sha256") and hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest() != cfg["phenotype_sha256"]:
        raise RuntimeError(f"{trait}: phenotype array SHA256 mismatch.")
    if not np.array_equal(pd.to_numeric(sample_df[aligned_col], errors="raise").to_numpy(np.int64), np.arange(n, dtype=np.int64)):
        raise RuntimeError(f"{trait}: aligned indices are not exactly 0..N-1.")
    if not np.array_equal(pd.to_numeric(sample_df[source_col], errors="raise").to_numpy(np.int64), source_rows):
        raise RuntimeError(f"{trait}: source-row vector disagrees with sample_manifest.")
    if np.any(source_rows < 0) or np.any(source_rows >= EXPECTED_GENOTYPE_SAMPLES) or len(np.unique(source_rows)) != n:
        raise RuntimeError(f"{trait}: invalid or duplicated genotype source rows.")
    sample_ids = sample_df[id_col].astype(str).str.strip().to_numpy()
    if (sample_ids == "").any() or len(set(sample_ids.tolist())) != n:
        raise RuntimeError(f"{trait}: sample IDs are empty or duplicated.")
    if sha256_strings(sample_ids) != cfg.get("sample_order_sha256"):
        raise RuntimeError(f"{trait}: sample-order SHA256 mismatch.")
    phenotype_col = _first_existing_column(sample_df, [trait, "phenotype", "trait_value"], required=False)
    if phenotype_col:
        my = pd.to_numeric(sample_df[phenotype_col], errors="raise").to_numpy(np.float64)
        if not np.allclose(y.astype(np.float64), my, rtol=1e-6, atol=1e-7):
            raise RuntimeError(f"{trait}: y.npy and sample_manifest phenotype values differ.")

    outer_df = pd.read_csv(paths["outer_folds_path"], dtype={"sample_id": str}, keep_default_na=False)
    inner_df = pd.read_csv(paths["inner_folds_path"], dtype={"sample_id": str}, keep_default_na=False)
    required_outer = {"outer_fold", "set", "aligned_index_0based"}
    required_inner = {"outer_fold", "inner_fold", "set", "aligned_index_0based"}
    if not required_outer.issubset(outer_df.columns) or not required_inner.issubset(inner_df.columns):
        raise RuntimeError(f"{trait}: fold CSVs lack required columns.")
    for df, cols in [(outer_df, ["outer_fold", "aligned_index_0based"]), (inner_df, ["outer_fold", "inner_fold", "aligned_index_0based"])]:
        for col in cols:
            df[col] = pd.to_numeric(df[col], errors="raise").astype(int)
        df["set"] = df["set"].astype(str).str.lower()

    if set(outer_df["set"].unique()) != {"train", "test"} or set(inner_df["set"].unique()) != {"train", "valid"}:
        raise RuntimeError(f"{trait}: unexpected split labels.")
    if set(outer_df.outer_fold.unique()) != set(range(1, OUTER_SPLITS + 1)):
        raise RuntimeError(f"{trait}: outer manifest must contain folds 1..10.")
    if set(inner_df.outer_fold.unique()) != set(range(1, OUTER_SPLITS + 1)):
        raise RuntimeError(f"{trait}: inner manifest must contain outer folds 1..10.")

    outer_map, inner_map = {}, {}
    expected = set(range(n))
    test_seen = []
    for of in range(1, OUTER_SPLITS + 1):
        odf = outer_df[outer_df.outer_fold == of]
        tr = odf.loc[odf["set"] == "train", "aligned_index_0based"].to_numpy(np.int64)
        te = odf.loc[odf["set"] == "test", "aligned_index_0based"].to_numpy(np.int64)
        _validate_partition(tr, n, f"{trait}/outer{of}/train")
        _validate_partition(te, n, f"{trait}/outer{of}/test")
        if set(tr) & set(te) or set(tr) | set(te) != expected:
            raise RuntimeError(f"{trait}/outer{of}: outer train/test do not partition task samples.")
        test_seen.extend(te.tolist())
        for _, row in odf.iterrows():
            ix = int(row.aligned_index_0based)
            if "sample_id" in odf.columns and str(row.sample_id) != sample_ids[ix]:
                raise RuntimeError(f"{trait}/outer{of}: sample ID mismatch.")
            if "source_row_index_0based" in odf.columns and int(row.source_row_index_0based) != int(source_rows[ix]):
                raise RuntimeError(f"{trait}/outer{of}: source-row mismatch.")
        idf = inner_df[inner_df.outer_fold == of]
        if set(idf.inner_fold.unique()) != set(range(1, INNER_SPLITS + 1)):
            raise RuntimeError(f"{trait}/outer{of}: inner folds 1..3 missing.")
        inner_map[of] = {}
        valid_seen = []
        for inf in range(1, INNER_SPLITS + 1):
            fdf = idf[idf.inner_fold == inf]
            itr = fdf.loc[fdf["set"] == "train", "aligned_index_0based"].to_numpy(np.int64)
            iva = fdf.loc[fdf["set"] == "valid", "aligned_index_0based"].to_numpy(np.int64)
            _validate_partition(itr, n, f"{trait}/outer{of}/inner{inf}/train")
            _validate_partition(iva, n, f"{trait}/outer{of}/inner{inf}/valid")
            if set(itr) & set(iva) or set(itr) | set(iva) != set(tr):
                raise RuntimeError(f"{trait}/outer{of}/inner{inf}: inner train/valid do not partition outer train.")
            valid_seen.extend(iva.tolist())
            for _, row in fdf.iterrows():
                ix = int(row.aligned_index_0based)
                if "sample_id" in fdf.columns and str(row.sample_id) != sample_ids[ix]:
                    raise RuntimeError(f"{trait}/outer{of}/inner{inf}: sample ID mismatch.")
                if "source_row_index_0based" in fdf.columns and int(row.source_row_index_0based) != int(source_rows[ix]):
                    raise RuntimeError(f"{trait}/outer{of}/inner{inf}: source-row mismatch.")
            inner_map[of][inf] = {"train": np.sort(itr), "valid": np.sort(iva)}
        if len(valid_seen) != len(set(valid_seen)) or set(valid_seen) != set(tr):
            raise RuntimeError(f"{trait}/outer{of}: inner validation folds do not partition outer train exactly once.")
        outer_map[of] = {"train": np.sort(tr), "test": np.sort(te)}
    if len(test_seen) != n or len(set(test_seen)) != n:
        raise RuntimeError(f"{trait}: outer test folds do not cover each sample exactly once.")

    return {
        "trait": trait, "config": cfg, "X_full": X_full, "y": y,
        "source_rows": source_rows, "sample_ids": sample_ids,
        "outer": outer_map, "inner": inner_map,
        "paths": paths, "outer_df": outer_df, "inner_df": inner_df,
    }


def validate_shared_manifest_root(manifest_root: Path) -> dict[str, Any]:
    manifest_root = Path(manifest_root).expanduser().resolve()
    summary_path = manifest_root / "manifest_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Maize1404 shared manifest not found: {summary_path}. Run PerfVAE Maize1404 P0 manifest creation first.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("dataset") != DATASET:
        raise RuntimeError(f"Expected manifest dataset='Maize1404'; found {summary.get('dataset')!r}.")
    if int(summary.get("seed", summary.get("outer_seed", -1))) != SEED:
        raise RuntimeError(f"Maize1404 shared manifest split seed must be {SEED}.")
    if int(summary.get("outer_splits", -1)) != OUTER_SPLITS or int(summary.get("inner_splits", -1)) != INNER_SPLITS:
        raise RuntimeError("Maize1404 shared manifest must be outer 10-fold / inner 3-fold.")
    declared_traits = summary.get("traits", summary.get("phenotypes"))
    if declared_traits is None or list(declared_traits) != TRAITS:
        raise RuntimeError(f"Expected ordered traits {TRAITS}; found {declared_traits}.")
    declared_counts = summary.get("task_sample_counts", {})
    if declared_counts and {k: int(v) for k, v in declared_counts.items()} != EXPECTED_TASK_N:
        raise RuntimeError(f"Maize task_sample_counts mismatch: {declared_counts}.")
    n0 = summary.get("source_panel_samples", summary.get("n_genotype_samples", summary.get("n_source_samples", summary.get("n_samples"))))
    d0 = summary.get("n_snps", summary.get("n_markers"))
    if n0 is not None and int(n0) != EXPECTED_GENOTYPE_SAMPLES:
        raise RuntimeError(f"Maize1404 genotype panel must have {EXPECTED_GENOTYPE_SAMPLES} source samples; found {n0}.")
    if d0 is not None and int(d0) != EXPECTED_SNPS:
        raise RuntimeError(f"Maize1404 genotype panel must have {EXPECTED_SNPS:,} SNPs; found {d0}.")

    tasks = {}
    ref_marker_hash = ref_genotype_hash = ref_x_path = ref_minus_one_mode = None
    for trait in TRAITS:
        task = _load_task_manifest(manifest_root, trait)
        cfg = task["config"]
        marker_hash = cfg.get("marker_order_sha256")
        genotype_hash = cfg.get("genotype_source_sha256")
        x_path = task["paths"]["x_raw_path"]
        minus_mode = cfg.get("minus_one_mode", summary.get("minus_one_mode", "unknown"))
        if summary.get("minus_one_mode") is not None and cfg.get("minus_one_mode") is not None and cfg.get("minus_one_mode") != summary.get("minus_one_mode"):
            raise RuntimeError(f"{trait}: minus-one coding differs from manifest summary.")
        if not marker_hash or not genotype_hash:
            raise RuntimeError(f"{trait}: missing marker/genotype source hash.")
        for hash_key in ("selected_marker_manifest_sha256", "panel_summary_sha256"):
            summary_value = summary.get(hash_key)
            config_value = cfg.get(hash_key)
            if summary_value and config_value != summary_value:
                raise RuntimeError(f"{trait}: {hash_key} differs from manifest_summary.json.")
        if minus_mode not in {"valid", "missing"}:
            raise RuntimeError(f"{trait}: unverified -1 coding; expected valid or missing.")
        if ref_marker_hash is None:
            ref_marker_hash, ref_genotype_hash, ref_x_path, ref_minus_one_mode = marker_hash, genotype_hash, x_path, minus_mode
        else:
            if marker_hash != ref_marker_hash or genotype_hash != ref_genotype_hash or x_path != ref_x_path or minus_mode != ref_minus_one_mode:
                raise RuntimeError(f"{trait}: genotype source, SNP order, X_raw path, or -1 coding differs across Maize1404 tasks.")
        tasks[trait] = task
    actual_x_hash = sha256_file(tasks[TRAITS[0]]["paths"]["x_raw_path"])
    if summary.get("x_raw_sha256") and actual_x_hash != summary["x_raw_sha256"]:
        raise RuntimeError("Shared X_raw file SHA256 mismatch.")
    for trait, task in tasks.items():
        if task["config"].get("x_raw_sha256") and task["config"]["x_raw_sha256"] != actual_x_hash:
            raise RuntimeError(f"{trait}: task X_raw SHA256 mismatch.")
    if summary.get("marker_order_sha256") and ref_marker_hash != summary["marker_order_sha256"]:
        raise RuntimeError("Marker hash mismatch with manifest summary.")
    if summary.get("genotype_source_sha256") and ref_genotype_hash != summary["genotype_source_sha256"]:
        raise RuntimeError("Genotype source hash mismatch with manifest summary.")
    marker_path = manifest_root / DATASET / "marker_manifest.csv"
    marker_df = pd.read_csv(marker_path, dtype={"marker_id": str}, keep_default_na=False)
    required_marker_cols = {"marker_id", "marker_index_0based", "chrom", "position_bp"}
    if not required_marker_cols.issubset(marker_df.columns):
        raise RuntimeError(f"Maize marker_manifest is missing required columns: {sorted(required_marker_cols - set(marker_df.columns))}.")
    if len(marker_df) != EXPECTED_SNPS or marker_df.marker_id.duplicated().any() or sha256_strings(marker_df.marker_id) != ref_marker_hash:
        raise RuntimeError("Maize 80k marker manifest identity mismatch.")
    if not np.array_equal(marker_df.marker_index_0based.to_numpy(np.int64), np.arange(EXPECTED_SNPS)):
        raise RuntimeError("Maize marker_manifest marker_index_0based is not exact 0..79,999.")
    if marker_df["chrom"].astype(str).str.strip().eq("").any() or pd.to_numeric(marker_df["position_bp"], errors="coerce").isna().any():
        raise RuntimeError("Maize marker manifest has missing chromosome or physical-position metadata.")
    if (pd.to_numeric(marker_df["position_bp"], errors="coerce") <= 0).any():
        raise RuntimeError("Maize marker manifest contains non-positive physical positions.")
    genotype_sample_path = manifest_root / DATASET / "genotype_sample_manifest.csv"
    if genotype_sample_path.is_file():
        g = pd.read_csv(genotype_sample_path, dtype={"sample_id":str}, keep_default_na=False).sort_values("source_row_index_0based")
        if not np.array_equal(g.source_row_index_0based.to_numpy(), np.arange(EXPECTED_GENOTYPE_SAMPLES)) or g.sample_id.duplicated().any():
            raise RuntimeError("Invalid genotype sample manifest.")
        if summary.get("genotype_sample_order_sha256") and sha256_strings(g.sample_id) != summary["genotype_sample_order_sha256"]:
            raise RuntimeError("Genotype sample hash mismatch.")
        for task in tasks.values():
            if not np.array_equal(g.sample_id.to_numpy()[task["source_rows"]], task["sample_ids"]):
                raise RuntimeError("Genotype sample ID alignment mismatch.")
    if ref_minus_one_mode != "missing":
        raise RuntimeError(f"Maize PLINK BED coding must declare minus_one_mode='missing'; found {ref_minus_one_mode!r}.")
    if np.any(tasks[TRAITS[0]]["X_full"] == -1):
        raise RuntimeError("Maize manifest says PLINK missing is NaN; unexpected -1 values found in X_raw.")
    for task in tasks.values():
        task["identity"] = {"x_raw_sha256": actual_x_hash, "minus_one_mode": ref_minus_one_mode,
            **{k: task["config"].get(k) for k in ("sample_order_sha256", "marker_order_sha256", "genotype_source_sha256", "phenotype_source_sha256")},
            **{k+"_sha256": sha256_file(task["paths"][k]) for k in ("y_path", "source_row_indices_path", "sample_manifest_path", "outer_folds_path", "inner_folds_path")}}
    print(f"[MANIFEST VALIDATED] Maize1404 N_source={EXPECTED_GENOTYPE_SAMPLES}; SNPs={EXPECTED_SNPS:,}; tasks={TRAITS}; shared outer10/inner3.", flush=True)
    print(f"[GENOTYPE CODING] PLINK BED missing code is NaN; no -1 genotype coding is expected; only NaN is imputed within training folds.", flush=True)
    return {"summary": summary, "tasks": tasks, "manifest_root": manifest_root, "minus_one_mode": ref_minus_one_mode}


def load_task(manifest_info: dict[str, Any], trait: str) -> dict[str, Any]:
    return manifest_info["tasks"][trait]


def safe_pearson(y_true, y_pred) -> float:
    a = np.asarray(y_true, dtype=np.float64).reshape(-1)
    b = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(stats.pearsonr(a, b)[0])


def calculate_metrics(y_true, y_pred) -> dict[str, float]:
    a = np.asarray(y_true, dtype=np.float64).reshape(-1)
    b = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    mse = float(mean_squared_error(a, b))
    rmse = float(np.sqrt(mse))
    sd = float(np.std(a, ddof=1)) if len(a) > 1 else float("nan")
    return {
        "Pearson": safe_pearson(a, b), "R2": float(r2_score(a, b)), "MSE": mse,
        "RMSE": rmse, "MAE": float(mean_absolute_error(a, b)),
        "Bias": float(np.mean(b - a)),
        "nRMSE": float(rmse / sd) if np.isfinite(sd) and sd > 1e-12 else float("nan"),
    }



def sha256_array(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode("ascii"))
    h.update(str(tuple(a.shape)).encode("ascii"))
    view = memoryview(a).cast("B")
    for i in range(0, len(view), 16*1024*1024):
        h.update(view[i:i+16*1024*1024])
    return h.hexdigest()


def prepare(task, tr, ev):
    start = time.perf_counter()
    X = task["X_full"]; rows = task["source_rows"]; y = task["y"]
    a = np.asarray(X[rows[tr]], dtype=np.float32)
    b = np.asarray(X[rows[ev]], dtype=np.float32)
    try:
        imp = SimpleImputer(strategy="most_frequent", keep_empty_features=True)
    except TypeError:
        if np.isnan(a).all(axis=0).any():
            raise RuntimeError("Upgrade scikit-learn for all-missing SNP support.")
        imp = SimpleImputer(strategy="most_frequent")
    a = imp.fit_transform(a); b = imp.transform(b)
    if a.shape[1] != EXPECTED_SNPS or b.shape[1] != EXPECTED_SNPS or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise RuntimeError("Invalid imputed genotype dimensions/values.")
    sx = MinMaxScaler(feature_range=(-1,1)); sy = StandardScaler()
    a = np.ascontiguousarray(sx.fit_transform(a), dtype=np.float32)
    b = np.ascontiguousarray(sx.transform(b), dtype=np.float32)
    yy = sy.fit_transform(y[tr].astype(np.float64).reshape(-1,1)).ravel()
    return dict(X_train=a, X_eval=b, y_train=yy, y_eval=y[ev].astype(np.float64),
                scaler_y=sy, imputer=imp, scaler_x=sx, preprocess_seconds=time.perf_counter()-start)


def original(pred, split):
    return split["scaler_y"].inverse_transform(np.asarray(pred, dtype=np.float64).reshape(-1,1)).ravel()


def environment(args):
    return {"python":sys.version, "platform":platform.platform(), "numpy":np.__version__,
            "pandas":pd.__version__, "scipy":scipy.__version__, "scikit_learn":sklearn.__version__,
            "joblib":joblib.__version__, "cpu_count":os.cpu_count(), **backend_environment(args)}


# Native histogram training. Reuse fold-local QuantileDMatrix on XGBoost >=2;
# validation uses the training matrix's quantile cuts (ref=train), no test label in refit.
def major_version(): return int(xgb.__version__.split('.')[0])


def device_params(device):
    if major_version() >= 2: return {"tree_method":"hist", "device":device}
    return {"tree_method":"gpu_hist", "gpu_id":0} if device=="cuda" else {"tree_method":"hist"}


def check_cuda(booster):
    cfg=json.loads(booster.save_config())
    if major_version()>=2:
        active=str(cfg["learner"]["generic_param"].get("device", "")).startswith("cuda")
    else:
        active="grow_gpu_hist" in json.dumps(cfg) or '"tree_method": "gpu_hist"' in json.dumps(cfg)
    if not active: raise RuntimeError("XGBoost silently fell back to CPU; aborting CUDA run.")


def resolve_device(args):
    if args.device=="cpu": return "cpu"
    try:
        d=xgb.DMatrix(np.array([[0,1],[1,0],[1,1],[0,0]],dtype=np.float32),label=[0,1,0,1],nthread=1)
        b=xgb.train(dict(objective="reg:squarederror",max_depth=1,nthread=1,**device_params("cuda")),d,num_boost_round=2)
        check_cuda(b); return "cuda"
    except Exception as e:
        if args.device=="cuda": raise RuntimeError("XGBoost CUDA probe failed") from e
        print(f"[DEVICE] CUDA unavailable; CPU selected: {e}",flush=True)
        return "cpu"


def backend_environment(args):
    return dict(xgboost=xgb.__version__, build_info=xgb.build_info() if hasattr(xgb,"build_info") else None,
                device=args.actual_device, device_params=device_params(args.actual_device), n_jobs=args.n_jobs,
                max_bin=256, objective="reg:squarederror",eval_metric="rmse",min_child_weight=1,reg_lambda=1,
                matrix_type="QuantileDMatrix" if major_version()>=2 else "DMatrix")


def setup_backend(split,args):
    start=time.perf_counter()
    # XGBoost transfers/quantizes input internally; no CuPy requirement.
    # Evaluation matrix deliberately receives no labels until the inner fitting call.
    if major_version()>=2:
        tr=xgb.QuantileDMatrix(split["X_train"],label=split["y_train"],max_bin=256,nthread=args.n_jobs)
        ev=xgb.QuantileDMatrix(split["X_eval"],ref=tr,max_bin=256,nthread=args.n_jobs)
    else:
        tr=xgb.DMatrix(split["X_train"],label=split["y_train"],nthread=args.n_jobs)
        ev=xgb.DMatrix(split["X_eval"],nthread=args.n_jobs)
    split.update(dtrain=tr,deval=ev,backend_setup_seconds=time.perf_counter()-start)
    return split


def fit_predict(split,candidate,args,seed,refit_rounds=None):
    params={k:candidate[k] for k in ("max_depth","learning_rate","subsample","colsample_bytree")}
    params.update(objective="reg:squarederror",eval_metric="rmse",min_child_weight=1,reg_lambda=1,
                  max_bin=256,seed=seed,nthread=args.n_jobs,verbosity=1,**device_params(args.actual_device))
    cap=min(candidate["n_estimators"],args.max_estimators) if args.max_estimators else candidate["n_estimators"]
    t=time.perf_counter()
    history={}
    if refit_rounds is None:
        yy=split["scaler_y"].transform(split["y_eval"].reshape(-1,1)).ravel()
        split["deval"].set_label(yy)
        model=xgb.train(params,split["dtrain"],num_boost_round=cap,evals=[(split["deval"],"valid")],
                        early_stopping_rounds=args.early_stopping_rounds,evals_result=history,verbose_eval=False)
        rounds=int(model.best_iteration)+1
        rounds_run=len(history["valid"]["rmse"])
    else:
        rounds=int(refit_rounds)
        # No evals, validation labels, or early-stopping arguments in outer refit.
        model=xgb.train(params,split["dtrain"],num_boost_round=rounds,verbose_eval=False)
        rounds_run=rounds
    fit_s=time.perf_counter()-t
    if args.actual_device=="cuda": check_cuda(model)
    t=time.perf_counter()
    pred=original(model.predict(split["deval"],iteration_range=(0,rounds)),split)
    infer_s=time.perf_counter()-t
    return model,pred,dict(fit_time_s=fit_s,inference_time_s=infer_s,best_rounds=rounds,
                           best_iteration=rounds-1,rounds_run=rounds_run,boosting_cap=cap,
                           model_seed=seed,validation_history=history.get("valid",{}).get("rmse",[]))


def save_model(model,split,candidate,meta,directory):
    model.save_model(str(directory/"XGBoost_best_outer_refit.json"))
    joblib.dump(dict(imputer=split["imputer"],scaler_x=split["scaler_x"],scaler_y=split["scaler_y"],candidate=candidate),
                directory/"XGBoost_outer_preprocessors.joblib",compress=0)


def run_fold(task, fold, directory, args, signature):
    directory.mkdir(parents=True, exist_ok=True)
    marker=directory/"best_params_and_fold_result.json"
    required=["outer_test_predictions.csv","inner_fold_results.csv","candidate_results.csv"]
    if marker.exists() and all((directory/f).is_file() for f in required) and not args.no_resume:
        r=json.loads(marker.read_text())
        if r["run_signature"] != signature: raise RuntimeError("Checkpoint signature mismatch; use new output directory")
        print(f"[RESUME] {task['trait']}/O{fold:02d}",flush=True); return
    marker.unlink(missing_ok=True)
    candidates=CANDIDATES[:args.n_trials]
    rows=[]; summaries=[]; histories=[]
    # Process each inner fold once; reuse the same preprocessing/backend matrices across all candidates.
    for i in range(1,INNER_SPLITS+1):
        ix=task["inner"][fold][i]
        split=setup_backend(prepare(task,ix["train"],ix["valid"]),args)
        for c in candidates:
            model,pred,meta=fit_predict(split,c,args,SEED+1000*fold+10*i)
            history=meta.pop("validation_history",[])
            histories.extend(dict(outer_fold=fold,inner_fold=i,candidate_id=c["candidate_id"],iteration=j+1,validation_RMSE_scaled=v) for j,v in enumerate(history))
            met=calculate_metrics(split["y_eval"],pred)
            row=dict(dataset=DATASET,trait=task["trait"],model=MODEL_NAME,outer_fold=fold,inner_fold=i,
                     **c,**met,**meta,n_train=len(ix["train"]),n_valid=len(ix["valid"]),device=args.actual_device,
                     shared_preprocessing_s=split["preprocess_seconds"],shared_backend_setup_s=split["backend_setup_seconds"])
            rows.append(row)
            print(f"[INNER] {MODEL_NAME}/{task['trait']}/O{fold:02d}/I{i}/{c['candidate_id']} RMSE={met['RMSE']:.6f} r={met['Pearson']:.4f} rounds={meta['best_rounds']} fit={meta['fit_time_s']:.2f}s",flush=True)
            del model
        del split; gc.collect()
        csv_write(pd.DataFrame(rows),directory/"inner_fold_results_CHECKPOINT.csv")
    detail=pd.DataFrame(rows)
    for c in candidates:
        s=detail.loc[detail.candidate_id==c["candidate_id"]]
        if len(s)!=INNER_SPLITS or not np.isfinite(s.RMSE).all(): raise RuntimeError("Incomplete/nonfinite inner results")
        summaries.append(dict(**c,Inner_RMSE_Mean=float(s.RMSE.mean()),Inner_RMSE_SD=float(s.RMSE.std(ddof=1)),
                              Inner_Pearson_Mean=float(s.Pearson.mean()),Inner_Pearson_SD=float(s.Pearson.std(ddof=1))))
    # Strict minimum RMSE; finite Pearson breaks exact ties, then candidate ID.
    rank=sorted(summaries,key=lambda r:(r["Inner_RMSE_Mean"],-r["Inner_Pearson_Mean"] if np.isfinite(r["Inner_Pearson_Mean"]) else float('inf'),r["candidate_id"]))
    best=rank[0]; candidate=next(c for c in candidates if c["candidate_id"]==best["candidate_id"])
    selected=detail.loc[detail.candidate_id==candidate["candidate_id"]]
    best_rounds=selected.best_rounds.dropna().astype(int).tolist()
    rounds=int(np.median(best_rounds)) if MODEL_NAME=="XGBoost" else None
    if MODEL_NAME=="XGBoost" and (len(best_rounds)!=3 or rounds<1): raise RuntimeError("Invalid inner best rounds")
    outer=task["outer"][fold]; tr=outer["train"]; te=outer["test"]
    split=setup_backend(prepare(task,tr,te),args)
    model,pred,meta=fit_predict(split,candidate,args,SEED+fold,rounds)
    meta.pop("validation_history",None)
    met=calculate_metrics(split["y_eval"],pred)
    pred_df=pd.DataFrame(dict(dataset=DATASET,model=MODEL_NAME,trait=task["trait"],outer_fold=fold,
             aligned_index_0based=te,source_row_index_0based=task["source_rows"][te],sample_id=task["sample_ids"][te],
             observed=split["y_eval"],predicted=pred,residual=pred-split["y_eval"],selected_candidate_id=candidate["candidate_id"]))
    result=dict(dataset=DATASET,model=MODEL_NAME,trait=task["trait"],outer_fold=fold,run_signature=signature,
                n_train=len(tr),n_test=len(te),n_snps=EXPECTED_SNPS,selected_candidate_id=candidate["candidate_id"],
                selected_params_json=json.dumps(candidate),**{k:v for k,v in candidate.items() if k!="candidate_id"},
                selected_inner_RMSE=best["Inner_RMSE_Mean"],selected_inner_Pearson=best["Inner_Pearson_Mean"],
                inner_best_rounds=best_rounds,final_refit_rounds=rounds,outer_validation_used=False,outer_refit_early_stopping=False,
                outer_test_used_for_selection=False,device=args.actual_device,**met,**meta,
                preprocessing_s=split["preprocess_seconds"],backend_setup_s=split["backend_setup_seconds"],
                inference_ms_per_sample=meta["inference_time_s"]*1000/len(te))
    csv_write(detail,directory/"inner_fold_results.csv")
    csv_write(pd.DataFrame([dict(**r,Selected=r["candidate_id"]==candidate["candidate_id"]) for r in rank]),directory/"candidate_results.csv")
    if histories: csv_write(pd.DataFrame(histories),directory/"inner_boosting_history.csv")
    csv_write(pred_df,directory/"outer_test_predictions.csv")
    if not args.no_save_models: save_model(model,split,candidate,meta,directory)
    json_write(marker,result) # completion marker last
    print(f"[OUTER RESULT] {MODEL_NAME}/{task['trait']}/O{fold:02d} {candidate['candidate_id']} r={met['Pearson']:.4f} RMSE={met['RMSE']:.6f} refit_rounds={rounds}",flush=True)
    del model,split; gc.collect()


def aggregate(task,td,signature,args):
    rows=[]; preds=[]; inners=[]; candidates=[]
    for f in range(1,OUTER_SPLITS+1):
        d=td/f"outer_fold_{f:02d}"; marker=d/"best_params_and_fold_result.json"
        if not marker.exists(): continue
        r=json.loads(marker.read_text())
        if r["run_signature"]!=signature: raise RuntimeError("Mixed run signatures")
        pr=pd.read_csv(d/"outer_test_predictions.csv",dtype={"sample_id":str},keep_default_na=False)
        expected=task["outer"][f]["test"]
        if not np.array_equal(pr.aligned_index_0based.to_numpy(),expected) or not np.array_equal(pr.sample_id.to_numpy(),task["sample_ids"][expected]):
            raise RuntimeError("Saved prediction fold membership mismatch")
        rows.append(r); preds.append(pr); inners.append(pd.read_csv(d/"inner_fold_results.csv")); candidates.append(pd.read_csv(d/"candidate_results.csv").assign(outer_fold=f))
    if not rows: return None
    df=pd.DataFrame(rows); pred=pd.concat(preds,ignore_index=True).sort_values("aligned_index_0based")
    if pred.aligned_index_0based.duplicated().any(): raise RuntimeError("Duplicate OOF predictions")
    complete=len(df)==10 and len(pred)==len(task["y"])
    csv_write(df,td/"FoldResults.csv"); csv_write(pred,td/("OOF_Predictions.csv" if complete else "OOF_Predictions_PARTIAL.csv"))
    csv_write(pd.concat(inners,ignore_index=True),td/"AllInnerFoldResults.csv"); csv_write(pd.concat(candidates,ignore_index=True),td/"AllCandidateResults.csv")
    csv_write(df[["outer_fold","selected_candidate_id","selected_params_json","selected_inner_RMSE","final_refit_rounds"]],td/"BestParamsByOuterFold.csv")
    summary=dict(dataset=DATASET,model=MODEL_NAME,trait=task["trait"],n_samples=len(task["y"]),n_snps=EXPECTED_SNPS,
                 outer_folds_completed=len(df),complete_10fold_result=complete,device=args.actual_device,n_trials=args.n_trials,
                 inner_fits_completed=sum(len(x) for x in inners),outer_refits_completed=len(df),sample_order_sha256=task["identity"]["sample_order_sha256"],marker_order_sha256=task["identity"]["marker_order_sha256"])
    for m in METRICS:
        summary[m+"_Mean"]=float(df[m].mean()); summary[m+"_SD"]=float(df[m].std(ddof=1)); summary[m+"_ValidFolds"]=int(df[m].notna().sum())
    for m,v in calculate_metrics(pred.observed,pred.predicted).items(): summary["OOF_"+m]=v
    for m in ("fit_time_s","inference_time_s","inference_ms_per_sample","preprocessing_s","backend_setup_s"):
        summary[m+"_Mean"]=float(df[m].mean())
    csv_write(pd.DataFrame([summary]),td/("Summary.csv" if complete else "Summary_PARTIAL.csv")); json_write(td/"summary.json",summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-root",type=Path,required=True); p.add_argument("--out-root",type=Path,default=Path("results_"+MODEL_NAME.lower()+"_maize1404_p0_GPUOPT"))
    p.add_argument("--traits",nargs="+",choices=TRAITS,default=TRAITS); p.add_argument("--n-trials",type=int,choices=range(1,6),default=5)
    p.add_argument("--max-outer-folds",type=int,choices=range(1,11),default=10); p.add_argument("--device",choices=["cuda","cpu","auto"],default="cuda")
    p.add_argument("--check-manifest-only",action="store_true"); p.add_argument("--no-save-models",action="store_true"); p.add_argument("--no-resume",action="store_true")
    if MODEL_NAME=="XGBoost":
        p.add_argument("--early-stopping-rounds",type=int,default=20); p.add_argument("--max-estimators",type=int,default=None); p.add_argument("--n-jobs",type=int,default=4)
    args=p.parse_args()
    if len(set(args.traits))!=len(args.traits): p.error("Duplicate traits")
    if MODEL_NAME=="XGBoost" and (args.early_stopping_rounds<1 or (args.max_estimators is not None and args.max_estimators<1) or args.n_jobs<1): p.error("Positive XGBoost limits required")
    info=validate_shared_manifest_root(args.manifest_root)
    for t in TRAITS: print(f"[TASK] {t}: N={len(info['tasks'][t]['y'])}",flush=True)
    if args.check_manifest_only: return
    args.actual_device=resolve_device(args); print(f"[DEVICE] {args.actual_device}",flush=True)
    env=environment(args); summaries=[]
    args.out_root.mkdir(parents=True,exist_ok=True)
    for trait in args.traits:
        task=info["tasks"][trait]; td=args.out_root/MODEL_NAME/DATASET/trait; td.mkdir(parents=True,exist_ok=True)
        protocol=dict(script_version=SCRIPT_VERSION,script_sha256=sha256_file(Path(__file__)),dataset=DATASET,model=MODEL_NAME,trait=trait,manifest=task["identity"],
                      source_panel_samples=EXPECTED_GENOTYPE_SAMPLES,n_snps=EXPECTED_SNPS,matched_n=EXPECTED_TASK_N[trait],
                      outer_cv=task["config"].get("outer_cv"),inner_cv=task["config"].get("inner_cv"),split_seed=SEED,candidates=CANDIDATES[:args.n_trials],preprocessing="PLINK BED missing NaN; fold-local most_frequent imputation; MinMax(-1,1) X; StandardScaler y; fitted only on current training partition",
                      selection="mean 3-fold original-scale RMSE; Pearson exact tie; candidate ID final tie",outer_validation=False,outer_test_selection=False,
                      outer_refit="all outer train; median selected inner best rounds (XGBoost), direct solve (SVR)",software=env,save_models=not args.no_save_models)
        if MODEL_NAME=="XGBoost": protocol.update(early_stopping_rounds=args.early_stopping_rounds,max_estimators_override=args.max_estimators,
            inner_model_seed_rule=f"{SEED}+1000*outer+10*inner",outer_model_seed_rule=f"{SEED}+outer",
            fixed_parameters={"objective":"reg:squarederror","eval_metric":"rmse","tree_method":"hist","max_bin":256,"min_child_weight":1,"reg_lambda":1},
            selected_iteration_rule="median(best_iteration+1) across three inner folds for selected candidate")
        else: protocol.update(early_stopping="not applicable",solver="libsvm CPU; cached precomputed RBF kernel",kernel_device=args.actual_device)
        signature=sha256_json(protocol); protocol["run_signature"]=signature
        pp=td/"run_protocol.json"
        if pp.exists() and json.loads(pp.read_text()).get("run_signature")!=signature: raise RuntimeError(f"Different run protocol at {pp}; choose new output directory")
        json_write(pp,protocol); csv_write(pd.DataFrame(CANDIDATES[:args.n_trials]),td/"candidate_configurations.csv")
        csv_write(task["outer_df"],td/"SharedManifest_OuterFolds.csv"); csv_write(task["inner_df"],td/"SharedManifest_InnerFolds.csv")
        for f in range(1,args.max_outer_folds+1):
            run_fold(task,f,td/f"outer_fold_{f:02d}",args,signature); summary=aggregate(task,td,signature,args)
        summaries.append(summary)
        csv_write(pd.DataFrame(summaries),args.out_root/(MODEL_NAME+"_Maize1404_P0_FourTraits_Summary.csv"))
    formal=set(args.traits)==set(TRAITS) and args.n_trials==5 and args.max_outer_folds==10 and all(s["complete_10fold_result"] for s in summaries)
    if MODEL_NAME=="XGBoost": formal=formal and args.early_stopping_rounds==20 and args.max_estimators is None
    json_write(args.out_root/"run_protocol.json",dict(model=MODEL_NAME,dataset=DATASET,formal_complete=bool(formal),traits=args.traits,software=env,manifest_root=str(args.manifest_root.resolve()),summaries=summaries))
    print(f"[FINISHED] formal_complete={formal}",flush=True)

if __name__=="__main__": main()
