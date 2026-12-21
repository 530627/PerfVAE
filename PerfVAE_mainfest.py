#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PerfVAE P0 nested-CV tuning and re-evaluation for Wheat2000 (six traits).

Tasks: TKW, TESTW, LENGTH, WIDTH, HARD, PROT; each is an independent
single-trait prediction task with 2,000 samples and 33,709 SNPs.

GPU execution optimizations (scientific protocol unchanged):
- Cache the three inner-fold train/validation arrays on the selected device once
  per outer fold, then reuse them across the five candidate configurations.
- Replace per-batch genotype host-to-device copies with device-side indexing;
  a tiny CPU index DataLoader preserves the original seeded sample order.
- Accumulate finite-loss checks on-device and synchronize once per epoch.
- Collect validation predictions on-device and transfer them to CPU once per epoch.
- Retain the original architecture, FP32 math, batch size, optimizer, scheduler,
  gradient clipping, loss weights, preprocessing, CV splits, and selection rule.

Formal P0 protocol:
- One immutable shared manifest for all six Wheat2000 traits and all methods.
- Outer CV: 10 folds, shuffle=True, split seed=42 (intentional deviation from the seed-42 shared manifest).
- Inner CV: 3 folds within each outer-training partition; seed=4200+outer_fold.
- Five predeclared P0 candidate configurations per outer fold.
- Maximum 150 epochs; inner-validation RMSE early stopping, patience=20.
- Select the candidate with the lowest mean inner-validation RMSE on the
  original phenotype scale (mean Pearson is recorded and only breaks an exact
  RMSE tie).
- Refit the selected candidate on the complete outer-training partition for
  the median best epoch across its three inner folds.
- Outer-test data are used only once for final evaluation.

Fixed PerfVAE architecture and settings:
- Adaptive_pos ASCM: chunk_size=256; adaptive chunk weighting and learnable
  chunk positional encoding enabled.
- Performer Encoder/Decoder: depth=2, heads=4, dim_head=32.
- Performer representation width=256; VAE latent dimension=128.
- Linear Shortcut: SNP_dim -> 4096 -> 1024 -> 256 -> 64.
- Batch size=64; AdamW base lr=1e-5; gradient clipping=1.0.
- Paper loss: 1.5*L_pred + 1.0*L_recon + 0.01*L_KL.
- Only OneCycleLR max_lr, dropout, and AdamW weight_decay are tuned.
- No chunk-size, latent-dimension, head/depth, batch-size, or loss-weight search.

Wheat2000 data rules:
- Genotype: 2000gene.pkl, expected shape (2000, 33709).
- Phenotype files are parsed by first numeric field and aligned by source row
  order, matching the supplied PerfVAE.py loader. No sample-ID join is invented.
- Six official task labels: TKW, TESTW, LENGTH, WIDTH, HARD, PROT.
- Missing genotype values are imputed with most-frequent values; -1, if present,
  remains a valid observed genotype value.
- Genotype MinMaxScaler(-1,1) and phenotype StandardScaler are fitted on the
  current inner-training or outer-training partition only.
- The script creates/reuses a complete six-trait manifest. If a partial or
  incompatible manifest already exists, it stops instead of silently
  regenerating folds. Other benchmark methods must use this same manifest.

The source PerfVAE.py uploaded in the Library may still contain the stale 4086
shortcut width. This script applies an explicit in-memory source correction
from 4086 to the user-confirmed 4096 block, records both source hashes, and
does not modify the original PerfVAE.py file.

Formal run:
  python PerfVAE_Wheat2000_P0_NestedCV.py --data-dir /path/to/data       --perfvae-source /path/to/PerfVAE.py       --manifest-root /path/to/results_wheat2000_p0_nestedcv10/manifest       --out-root /path/to/results_perfvae_wheat2000_p0       --device cuda

Smoke test (debug only; NOT paper results):
  python PerfVAE_Wheat2000_P0_NestedCV.py --data-dir /path/to/data       --perfvae-source /path/to/PerfVAE.py       --manifest-root /path/to/results_wheat2000_p0_nestedcv10/manifest       --out-root /path/to/results_perfvae_wheat2000_p0_SMOKE       --traits TKW --n-trials 1 --max-epochs 3 --patience 2       --max-outer-folds 1 --device cuda
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42 # seed-42 run on 001 (copied from 208 seed-44 scripts, SEED retargeted)
DATASET = "Wheat2000"
TRAIT_FILES = {
    "TKW": ("2000_1_phe_tkw.txt",),
    "TESTW": ("2000_2_phe_testw.txt",),
    "LENGTH": ("2000_3_phe_length.txt",),
    "WIDTH": ("2000_4_phe_width.txt",),
    "HARD": ("2000_5_phe_Hard.txt", "2000_5_phe_hardness.txt"),
    "PROT": ("2000_6_phe_Prot.txt",),
}
EXPECTED_N = 2000
EXPECTED_D = 33709
OUTER_SPLITS = 10
INNER_SPLITS = 3
INNER_SEED_BASE = 4200
MIN_DELTA = 1e-5

# Fixed architecture/training settings from the audited Wheat2000 PerfVAE.py
# and the approved EAAI P0 configuration table.
FIXED_CHUNK_SIZE = 256
FIXED_LATENT_DIM = 128
FIXED_BATCH_SIZE = 64
FIXED_PRED_WEIGHT = 1.5
FIXED_RECON_WEIGHT = 1.0
FIXED_KL_WEIGHT = 0.01
FIXED_ADAMW_LR = 1e-5
PERFORMER_DIM = 256
WEIGHT_HIDDEN = 64
WEIGHT_TEMPERATURE = 1.0
GRAD_CLIP = 1.0
FORMAL_N_TRIALS = 5
FORMAL_MAX_EPOCHS = 150
FORMAL_PATIENCE = 20


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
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


def stable_int(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:8], 16)


def json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def csv_write_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def find_unique_file(data_dir: Path, filename: str) -> Path:
    hits = [p for p in data_dir.rglob("*") if p.is_file() and p.name.lower() == filename.lower()]
    if not hits:
        raise FileNotFoundError(f"Cannot find {filename!r} under --data-dir {data_dir}")
    if len(hits) > 1:
        raise RuntimeError(f"Ambiguous {filename!r}; found multiple copies: {[str(x) for x in hits]}")
    return hits[0].resolve()


def load_wheat2000_genotype(path: Path):
    """Load the official 2,000 x 33,709 Wheat2000 matrix in source row order."""
    obj = pd.read_pickle(path)
    if hasattr(obj, "to_numpy"):
        try:
            X = obj.to_numpy(dtype=np.float32, copy=True)
        except TypeError:
            X = np.asarray(obj.to_numpy(), dtype=np.float32)
        columns = list(getattr(obj, "columns", []))
        marker_ids = [str(x) for x in columns] if len(columns) == EXPECTED_D else [
            f"SNP_{i+1:05d}" for i in range(X.shape[1])
        ]
    else:
        X = np.asarray(obj, dtype=np.float32)
        marker_ids = [f"SNP_{i+1:05d}" for i in range(X.shape[1])] if X.ndim == 2 else []

    if X.shape != (EXPECTED_N, EXPECTED_D):
        raise ValueError(
            f"Expected Wheat2000 genotype shape {(EXPECTED_N, EXPECTED_D)}, "
            f"observed {X.shape}. Do not silently drop or add columns."
        )
    if np.isinf(X).any():
        raise ValueError("Wheat2000 genotype matrix contains +/-Inf.")
    if len(marker_ids) != EXPECTED_D or any(not str(x).strip() for x in marker_ids):
        marker_ids = [f"SNP_{i+1:05d}" for i in range(EXPECTED_D)]

    sample_ids = np.asarray(
        [f"Wheat2000_row_{i:05d}" for i in range(EXPECTED_N)],
        dtype=str,
    )
    # Match the archived PerfVAE loader: genotype/phenotype alignment is by row order.
    return np.ascontiguousarray(X, dtype=np.float32), sample_ids, marker_ids


def find_trait_file(data_dir: Path, trait: str) -> Path:
    names = {x.lower() for x in TRAIT_FILES[trait]}
    hits = [p for p in data_dir.rglob("*") if p.is_file() and p.name.lower() in names]
    if not hits:
        raise FileNotFoundError(
            f"Cannot locate phenotype for {trait}; expected one of {TRAIT_FILES[trait]} "
            f"under {data_dir}"
        )
    if len(hits) > 1:
        raise RuntimeError(
            f"Ambiguous phenotype source for {trait}: {[str(x) for x in hits]}. "
            "Keep only the intended source file."
        )
    return hits[0].resolve()


def parse_phenotype_first_field(path: Path) -> np.ndarray:
    """Parse first numeric field, allowing one header row but never shifting rows."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    values = []
    for line_no, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped:
            raise ValueError(
                f"Blank phenotype row at {path}:{line_no}; refusing row-order shift."
            )
        token = re.split(r"[\s,;]+", stripped)[0].replace(",", "")
        try:
            value = float(token)
        except ValueError:
            if line_no == 1 and not values:
                continue
            raise ValueError(
                f"Non-numeric phenotype token {token!r} at {path}:{line_no}."
            )
        if not np.isfinite(value):
            raise ValueError(f"Non-finite phenotype value at {path}:{line_no}.")
        values.append(value)

    y = np.asarray(values, dtype=np.float32)
    if y.shape != (EXPECTED_N,) or not np.isfinite(y).all():
        raise ValueError(
            f"Wheat2000 phenotype must contain exactly {EXPECTED_N} finite values; "
            f"found {len(y)}."
        )
    return y


def build_task_manifest(root: Path, X_path: Path, marker_hash: str,
                        genotype_hash: str, trait: str, phenotype_path: Path,
                        sample_ids: np.ndarray, seed: int) -> dict:
    y = parse_phenotype_first_field(phenotype_path)
    if len(sample_ids) != len(y):
        raise ValueError(
            f"{trait}: genotype rows={len(sample_ids)}, phenotype rows={len(y)}. "
            "The archived Wheat2000 loader uses row-order alignment; no truncation is allowed."
        )

    source_rows = np.arange(EXPECTED_N, dtype=np.int64)
    task_dir = root / DATASET / trait
    task_dir.mkdir(parents=True, exist_ok=True)
    y_path = task_dir / "y.npy"
    rows_path = task_dir / "source_row_indices.npy"
    sample_path = task_dir / "sample_manifest.csv"
    np.save(y_path, y)
    np.save(rows_path, source_rows)

    sample_df = pd.DataFrame({
        "aligned_index_0based": np.arange(EXPECTED_N, dtype=np.int64),
        "source_row_index_0based": source_rows,
        "sample_id": sample_ids.astype(str),
        "phenotype": y.astype(float),
    })
    csv_write_atomic(sample_df, sample_path)

    outer_rows, inner_rows = [], []
    outer = KFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=seed)
    all_aligned = np.arange(EXPECTED_N, dtype=np.int64)
    for outer_fold, (outer_train, outer_test) in enumerate(outer.split(all_aligned), start=1):
        for subset, inds in (("train", outer_train), ("test", outer_test)):
            for idx in inds:
                outer_rows.append({
                    "dataset": DATASET, "trait": trait, "outer_fold": outer_fold,
                    "set": subset, "aligned_index_0based": int(idx),
                    "source_row_index_0based": int(source_rows[idx]),
                    "sample_id": str(sample_ids[idx]),
                })
        inner = KFold(
            n_splits=INNER_SPLITS,
            shuffle=True,
            random_state=INNER_SEED_BASE + outer_fold,
        )
        for inner_fold, (tr_pos, va_pos) in enumerate(inner.split(outer_train), start=1):
            inner_train = outer_train[tr_pos]
            inner_valid = outer_train[va_pos]
            for subset, inds in (("train", inner_train), ("valid", inner_valid)):
                for idx in inds:
                    inner_rows.append({
                        "dataset": DATASET, "trait": trait, "outer_fold": outer_fold,
                        "inner_fold": inner_fold, "set": subset,
                        "aligned_index_0based": int(idx),
                        "source_row_index_0based": int(source_rows[idx]),
                        "sample_id": str(sample_ids[idx]),
                    })

    outer_path = task_dir / "outer_folds.csv"
    inner_path = task_dir / "inner_folds.csv"
    csv_write_atomic(pd.DataFrame(outer_rows), outer_path)
    csv_write_atomic(pd.DataFrame(inner_rows), inner_path)

    cfg = {
        "dataset": DATASET, "trait": trait,
        "n_samples": EXPECTED_N, "n_snps": EXPECTED_D,
        "source_genotype_rows": EXPECTED_N,
        "x_raw_path": str(X_path.resolve()), "y_path": str(y_path.resolve()),
        "source_row_indices_path": str(rows_path.resolve()),
        "sample_manifest_path": str(sample_path.resolve()),
        "outer_folds_path": str(outer_path.resolve()),
        "inner_folds_path": str(inner_path.resolve()),
        "marker_manifest_path": str((root / DATASET / "marker_manifest.csv").resolve()),
        "marker_order_sha256": marker_hash,
        "genotype_source_sha256": genotype_hash,
        "phenotype_source_sha256": sha256_file(phenotype_path),
        "sample_order_sha256": sha256_strings(sample_ids),
        "phenotype_sha256": hashlib.sha256(y.tobytes()).hexdigest(),
        "dropped_missing_phenotype_n": 0,
        "id_alignment_mode": "strict source row-order alignment; synthetic row labels only",
        "genotype_rule": (
            "most-frequent imputation + MinMaxScaler(feature_range=(-1,1)); "
            "both fit on the current training partition only; -1 remains a valid observed code"
        ),
        "phenotype_rule": "StandardScaler fitted on the current training partition only",
        "outer_cv": {
            "method": "KFold", "n_splits": OUTER_SPLITS,
            "shuffle": True, "random_state": seed,
        },
        "inner_cv": {
            "method": "KFold", "n_splits": INNER_SPLITS, "shuffle": True,
            "random_state_rule": f"{INNER_SEED_BASE} + outer_fold",
        },
    }
    json_dump(task_dir / "task_config.json", cfg)
    print(
        f"[MANIFEST TASK] {trait}: N={EXPECTED_N}, SNPs={EXPECTED_D}, "
        f"sample_hash={cfg['sample_order_sha256'][:12]}",
        flush=True,
    )
    return cfg


def validate_manifest(root: Path, traits: list[str]) -> None:
    expected_sample_hash = None
    reference_outer = None
    reference_inner = None

    for trait in traits:
        task_dir = root / DATASET / trait
        cfg_path = task_dir / "task_config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing {trait} task manifest: {cfg_path}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("dataset") != DATASET or cfg.get("trait") != trait:
            raise RuntimeError(f"{trait}: manifest identity mismatch.")
        if int(cfg.get("n_samples", -1)) != EXPECTED_N or int(cfg.get("n_snps", -1)) != EXPECTED_D:
            raise RuntimeError(f"{trait}: manifest shape does not match Wheat2000 (2000,33709).")

        sample_df = pd.read_csv(cfg["sample_manifest_path"], dtype={"sample_id": str})
        if len(sample_df) != EXPECTED_N:
            raise RuntimeError(f"{trait}: sample manifest does not contain 2,000 rows.")
        sample_ids = sample_df["sample_id"].astype(str).tolist()
        if sample_ids != [f"Wheat2000_row_{i:05d}" for i in range(EXPECTED_N)]:
            raise RuntimeError(f"{trait}: sample row order is not the official source row order.")
        if sha256_strings(sample_ids) != cfg["sample_order_sha256"]:
            raise RuntimeError(f"{trait}: sample-order hash mismatch.")
        if expected_sample_hash is None:
            expected_sample_hash = cfg["sample_order_sha256"]
        elif cfg["sample_order_sha256"] != expected_sample_hash:
            raise RuntimeError("Wheat2000 sample order differs between traits.")

        outer = pd.read_csv(cfg["outer_folds_path"])
        inner = pd.read_csv(cfg["inner_folds_path"])
        test_seen = []
        for fold in range(1, OUTER_SPLITS + 1):
            o = outer[outer.outer_fold.astype(int) == fold]
            tr = set(o.loc[o.set == "train", "aligned_index_0based"].astype(int))
            te = set(o.loc[o.set == "test", "aligned_index_0based"].astype(int))
            if tr & te or tr | te != set(range(EXPECTED_N)):
                raise RuntimeError(f"{trait}/outer fold {fold}: invalid train/test partition.")
            test_seen.extend(te)
            i = inner[inner.outer_fold.astype(int) == fold]
            valid_union = set()
            for inner_fold in range(1, INNER_SPLITS + 1):
                ii = i[i.inner_fold.astype(int) == inner_fold]
                itr = set(ii.loc[ii.set == "train", "aligned_index_0based"].astype(int))
                iva = set(ii.loc[ii.set == "valid", "aligned_index_0based"].astype(int))
                if itr & iva or itr | iva != tr:
                    raise RuntimeError(
                        f"{trait}/outer {fold}/inner {inner_fold}: invalid inner partition."
                    )
                valid_union |= iva
            if valid_union != tr:
                raise RuntimeError(f"{trait}/outer fold {fold}: inner validation does not cover outer train.")
        if len(test_seen) != EXPECTED_N or len(set(test_seen)) != EXPECTED_N:
            raise RuntimeError(f"{trait}: outer test folds do not cover each sample exactly once.")

        # Every Wheat2000 trait must use exactly the same row-level folds.
        outer_signature = outer.sort_values(
            ["outer_fold", "set", "aligned_index_0based"]
        )[["outer_fold", "set", "aligned_index_0based"]].to_csv(index=False)
        inner_signature = inner.sort_values(
            ["outer_fold", "inner_fold", "set", "aligned_index_0based"]
        )[["outer_fold", "inner_fold", "set", "aligned_index_0based"]].to_csv(index=False)
        if reference_outer is None:
            reference_outer, reference_inner = outer_signature, inner_signature
        elif outer_signature != reference_outer or inner_signature != reference_inner:
            raise RuntimeError(
                f"{trait}: fold membership differs from the other Wheat2000 traits."
            )

    print(
        f"[MANIFEST VALIDATED] Wheat2000: {traits}; common sample order and shared 10x3 folds.",
        flush=True,
    )


def ensure_manifest(data_dir: Path, manifest_root: Path, seed: int) -> None:
    """Create or validate one immutable six-trait manifest shared by all methods."""
    data_dir = data_dir.resolve()
    manifest_root.mkdir(parents=True, exist_ok=True)
    genotype_path = find_unique_file(data_dir, "2000gene.pkl")
    X, sample_ids, marker_ids = load_wheat2000_genotype(genotype_path)
    genotype_hash = sha256_file(genotype_path)
    marker_hash = sha256_strings(marker_ids)

    dataset_root = manifest_root / DATASET
    dataset_root.mkdir(parents=True, exist_ok=True)
    x_path = dataset_root / "X_raw.npy"
    marker_path = dataset_root / "marker_manifest.csv"
    summary_path = manifest_root / "manifest_summary.json"

    configs_exist = [
        (dataset_root / trait / "task_config.json").is_file()
        for trait in TRAIT_FILES
    ]
    if any(configs_exist) and not all(configs_exist):
        raise RuntimeError(
            "A partial Wheat2000 manifest already exists. It may contain only TKW/PROT. "
            "Use a NEW --manifest-root for the complete six-trait P0 manifest; "
            "do not silently extend or regenerate an existing manifest."
        )

    if all(configs_exist):
        if not x_path.is_file() or not marker_path.is_file():
            raise RuntimeError("Existing Wheat2000 manifest is incomplete (X_raw.npy/marker_manifest.csv missing).")
        X_saved = np.load(x_path, mmap_mode="r", allow_pickle=False)
        if X_saved.shape != (EXPECTED_N, EXPECTED_D):
            raise RuntimeError(f"Existing X_raw.npy has unexpected shape {X_saved.shape}.")
        marker_saved = pd.read_csv(marker_path)["marker_id"].astype(str).tolist()
        if sha256_strings(marker_saved) != marker_hash:
            raise RuntimeError("Existing marker_manifest.csv order differs from the current 2000gene.pkl.")
        for trait in TRAIT_FILES:
            cfg = json.loads((dataset_root / trait / "task_config.json").read_text(encoding="utf-8"))
            pheno_path = find_trait_file(data_dir, trait)
            if cfg.get("genotype_source_sha256") != genotype_hash:
                raise RuntimeError("Genotype source changed since manifest creation; use a new manifest root.")
            if cfg.get("phenotype_source_sha256") != sha256_file(pheno_path):
                raise RuntimeError(f"{trait} phenotype source changed; use a new manifest root.")
            if cfg.get("marker_order_sha256") != marker_hash:
                raise RuntimeError("Marker order hash differs from the existing manifest.")
        validate_manifest(manifest_root, list(TRAIT_FILES))
        if summary_path.is_file():
            old = json.loads(summary_path.read_text(encoding="utf-8"))
            if (
                old.get("dataset") != DATASET
                or old.get("genotype_source_sha256") != genotype_hash
                or old.get("traits") != list(TRAIT_FILES)
            ):
                raise RuntimeError("Existing manifest_summary.json does not match the complete six-trait Wheat2000 manifest.")
            if int(old.get("seed", -1)) != seed or int(old.get("outer_splits", -1)) != OUTER_SPLITS or int(old.get("inner_splits", -1)) != INNER_SPLITS:
                raise RuntimeError("Existing Wheat2000 manifest has incompatible CV settings.")
        else:
            json_dump(summary_path, {
                "dataset": DATASET, "n_samples": EXPECTED_N, "n_snps": EXPECTED_D,
                "traits": list(TRAIT_FILES), "outer_splits": OUTER_SPLITS,
                "inner_splits": INNER_SPLITS, "seed": seed,
                "genotype_file": str(genotype_path),
                "genotype_source_sha256": genotype_hash,
                "marker_order_sha256": marker_hash,
                "note": "Reconstructed after validating all six trait manifests; shared immutable folds for all eight methods.",
            })
        print(f"[MANIFEST REUSE] validated complete six-trait manifest: {manifest_root}", flush=True)
        return

    if summary_path.exists():
        raise RuntimeError(
            "manifest_summary.json exists but all six trait task manifests do not. "
            "Use a new --manifest-root."
        )

    np.save(x_path, X)
    csv_write_atomic(
        pd.DataFrame({
            "marker_index_0based": np.arange(EXPECTED_D, dtype=np.int64),
            "marker_id": marker_ids,
        }),
        marker_path,
    )

    for trait in TRAIT_FILES:
        phenotype_path = find_trait_file(data_dir, trait)
        build_task_manifest(
            manifest_root, x_path, marker_hash, genotype_hash,
            trait, phenotype_path, sample_ids, seed,
        )

    json_dump(summary_path, {
        "dataset": DATASET, "n_samples": EXPECTED_N, "n_snps": EXPECTED_D,
        "traits": list(TRAIT_FILES), "outer_splits": OUTER_SPLITS,
        "inner_splits": INNER_SPLITS, "seed": seed,
        "genotype_file": str(genotype_path),
        "genotype_source_sha256": genotype_hash,
        "marker_order_sha256": marker_hash,
        "note": "Immutable shared manifest for all six Wheat2000 traits and all eight benchmark methods.",
    })
    validate_manifest(manifest_root, list(TRAIT_FILES))
    print(f"[MANIFEST CREATED] {summary_path}", flush=True)


def load_perfvae_source(source_path: Path):
    """Load PerfVAE.py, explicitly correcting only the stale 4086 shortcut block."""
    source_path = source_path.expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"PerfVAE source not found: {source_path}")

    source_text = source_path.read_text(encoding="utf-8")
    source_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()

    old_block = (
        "nn.Linear(snp_dim, 4086), nn.BatchNorm1d(4086), nn.GELU(),\n"
        "            nn.Linear(4086, 1024), nn.BatchNorm1d(1024), nn.GELU(),"
    )
    new_block = (
        "nn.Linear(snp_dim, 4096), nn.BatchNorm1d(4096), nn.GELU(),\n"
        "            nn.Linear(4096, 1024), nn.BatchNorm1d(1024), nn.GELU(),"
    )
    patch_applied = False
    if old_block in source_text:
        if source_text.count(old_block) != 1:
            raise RuntimeError("Expected exactly one stale 4086 Linear Shortcut block; refusing ambiguous patch.")
        source_text = source_text.replace(old_block, new_block, 1)
        patch_applied = True
    elif "nn.Linear(snp_dim, 4096), nn.BatchNorm1d(4096)" not in source_text:
        raise RuntimeError(
            "PerfVAE.py does not contain the expected Linear Shortcut block "
            "(neither the audited stale 4086 nor corrected 4096 version)."
        )

    effective_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    module = types.ModuleType("perfv_wheat2000_p0_source")
    module.__file__ = str(source_path)
    exec(compile(source_text, str(source_path), "exec"), module.__dict__)

    if not hasattr(module, "EnhancedGeneticModel") or not hasattr(module, "GeneticAwareLoss"):
        raise AttributeError("PerfVAE source must define EnhancedGeneticModel and GeneticAwareLoss.")
    if getattr(module, "Performer", None) is None:
        raise ImportError("performer-pytorch is unavailable. Install it with: pip install performer-pytorch")

    module._p0_original_source_sha256 = source_hash
    module._p0_effective_source_sha256 = effective_hash
    module._p0_shortcut_4096_patch_applied = patch_applied
    print(
        f"[SOURCE] PerfVAE.py loaded; shortcut=4096; in-memory correction={patch_applied}; "
        f"source_sha256={source_hash[:12]} effective_sha256={effective_hash[:12]}",
        flush=True,
    )
    return module


def build_model(module, params: dict, snp_dim: int):
    model = module.EnhancedGeneticModel(
        snp_dim=int(snp_dim),
        chunk_size=FIXED_CHUNK_SIZE,
        latent_dim=FIXED_LATENT_DIM,
        performer_dim=PERFORMER_DIM,
        dropout=float(params["dropout"]),
        adaptive_weighting=True,
        learnable_position=True,
        weight_hidden=WEIGHT_HIDDEN,
        weight_temperature=WEIGHT_TEMPERATURE,
    )
    # The user-confirmed EAAI implementation uses SNP_dim -> 4096 in the
    # first Linear Shortcut layer. Fail rather than silently run a stale 4086 model.
    shortcut = getattr(model, "linear_shortcut", None)
    if shortcut is None or not isinstance(shortcut[0], nn.Linear) or shortcut[0].out_features != 4096:
        observed = None if shortcut is None else getattr(shortcut[0], "out_features", None)
        raise RuntimeError(
            "PerfVAE source architecture mismatch: expected Linear Shortcut first layer "
            f"snp_dim->4096, observed {observed}. Use the corrected PerfVAE.py source."
        )
    return model


def fit_imputer(X_train: np.ndarray):
    try:
        return SimpleImputer(strategy="most_frequent", keep_empty_features=True).fit(X_train)
    except TypeError:
        if np.isnan(X_train).all(axis=0).any():
            raise ValueError("All-missing SNP columns found; upgrade scikit-learn to preserve dimensions.")
        return SimpleImputer(strategy="most_frequent").fit(X_train)


def prepare_split(Xfull, source_rows, y, train_idx, valid_idx):
    """Fit imputation, genotype scaling, and phenotype scaling on inner train only."""
    Xtr_raw = np.asarray(Xfull[source_rows[train_idx]], dtype=np.float32)
    Xva_raw = np.asarray(Xfull[source_rows[valid_idx]], dtype=np.float32)
    imputer = fit_imputer(Xtr_raw)
    Xtr_imp = imputer.transform(Xtr_raw).astype(np.float32, copy=False)
    Xva_imp = imputer.transform(Xva_raw).astype(np.float32, copy=False)
    if Xtr_imp.shape[1] != Xfull.shape[1] or Xva_imp.shape[1] != Xfull.shape[1]:
        raise RuntimeError("Wheat2000 imputation changed the SNP dimension.")
    # Match the Wheat2000 PerfVAE preprocessing: training-only MinMax scaling to [-1, 1].
    x_scaler = MinMaxScaler(feature_range=(-1, 1)).fit(Xtr_imp)
    Xtr = x_scaler.transform(Xtr_imp).astype(np.float32, copy=False)
    Xva = x_scaler.transform(Xva_imp).astype(np.float32, copy=False)
    y_scaler = StandardScaler().fit(y[train_idx].reshape(-1, 1))
    ytr = y_scaler.transform(y[train_idx].reshape(-1, 1)).astype(np.float32)
    yva = y_scaler.transform(y[valid_idx].reshape(-1, 1)).astype(np.float32)
    return np.ascontiguousarray(Xtr), ytr, np.ascontiguousarray(Xva), yva, y_scaler


def prepare_outer_train_test(Xfull, source_rows, y, train_idx, test_idx):
    """Fit all transforms on outer train only; apply unchanged to outer test."""
    Xtr_raw = np.asarray(Xfull[source_rows[train_idx]], dtype=np.float32)
    Xte_raw = np.asarray(Xfull[source_rows[test_idx]], dtype=np.float32)
    imputer = fit_imputer(Xtr_raw)
    Xtr_imp = imputer.transform(Xtr_raw).astype(np.float32, copy=False)
    Xte_imp = imputer.transform(Xte_raw).astype(np.float32, copy=False)
    if Xtr_imp.shape[1] != Xfull.shape[1] or Xte_imp.shape[1] != Xfull.shape[1]:
        raise RuntimeError("Wheat2000 imputation changed the SNP dimension.")
    x_scaler = MinMaxScaler(feature_range=(-1, 1)).fit(Xtr_imp)
    Xtr = x_scaler.transform(Xtr_imp).astype(np.float32, copy=False)
    Xte = x_scaler.transform(Xte_imp).astype(np.float32, copy=False)
    y_scaler = StandardScaler().fit(y[train_idx].reshape(-1, 1))
    ytr = y_scaler.transform(y[train_idx].reshape(-1, 1)).astype(np.float32)
    yte_original = y[test_idx].astype(np.float64)
    return np.ascontiguousarray(Xtr), ytr, np.ascontiguousarray(Xte), yte_original, y_scaler


P0_CANDIDATES = [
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


def candidate_space():
    """The five predeclared P0 configurations; no loss or architecture search."""
    return [dict(x) for x in P0_CANDIDATES]


def make_candidates(seed: int, n_trials: int) -> list[dict]:
    if not 1 <= int(n_trials) <= len(P0_CANDIDATES):
        raise ValueError(f"n_trials must be between 1 and {len(P0_CANDIDATES)}.")
    fixed = {
        "chunk_size": FIXED_CHUNK_SIZE,
        "latent_dim": FIXED_LATENT_DIM,
        "performer_dim": PERFORMER_DIM,
        "batch_size": FIXED_BATCH_SIZE,
        "pred_weight": FIXED_PRED_WEIGHT,
        "recon_weight": FIXED_RECON_WEIGHT,
        "kl_weight": FIXED_KL_WEIGHT,
        "adamw_lr": FIXED_ADAMW_LR,
        "performer_depth": 2,
        "performer_heads": 4,
        "performer_dim_head": 32,
    }
    result = []
    for i, candidate in enumerate(P0_CANDIDATES[:int(n_trials)], start=1):
        params = {**fixed, "max_lr": float(candidate["max_lr"]),
                  "dropout": float(candidate["dropout"]),
                  "weight_decay": float(candidate["weight_decay"])}
        result.append({
            "trial": i,
            "candidate_id": candidate["candidate_id"],
            "source": candidate["candidate_name"],
            "params": params,
        })
    return result


def perfvae_loss(outputs, xb, yb, loss_fn):
    """Use the exact GeneticAwareLoss implementation imported from PerfVAE.py."""
    x_recon, y_pred, mu, logvar, aux_logits = outputs
    return loss_fn(x_recon, xb, y_pred, yb, mu, logvar, aux_logits=aux_logits)


def batches_per_epoch(n_samples: int, batch_size: int) -> int:
    full, rem = divmod(int(n_samples), int(batch_size))
    # The PerfVAE contains BatchNorm; skip only a final singleton batch.
    steps = full + (1 if rem > 1 else 0)
    if steps < 1:
        raise ValueError(f"Not enough samples ({n_samples}) for batch size {batch_size}.")
    return steps


def make_optimizer_scheduler(model, params, n_samples: int, epochs: int):
    bs = min(FIXED_BATCH_SIZE, int(n_samples))
    max_lr = float(params["max_lr"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=FIXED_ADAMW_LR,
        weight_decay=float(params["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr,
        steps_per_epoch=batches_per_epoch(n_samples, bs),
        epochs=max(1, int(epochs)),
    )
    return optimizer, scheduler, bs


def as_device_tensor(values, device: torch.device) -> torch.Tensor:
    """Create one contiguous FP32 tensor on the target device."""
    if isinstance(values, torch.Tensor):
        tensor = values
        if tensor.dtype != torch.float32:
            tensor = tensor.to(dtype=torch.float32)
        if tensor.device != device:
            tensor = tensor.to(device=device)
        return tensor.contiguous()
    array = np.ascontiguousarray(values, dtype=np.float32)
    return torch.from_numpy(array).to(device=device)


def cache_prepared_splits(prepared, device: torch.device):
    """Move all three preprocessed inner splits to the device once per outer fold."""
    cached = []
    total_bytes = 0
    for Xtr, ytr, Xva, yva, y_scaler in prepared:
        Xtr_t = as_device_tensor(Xtr, device)
        ytr_t = as_device_tensor(ytr, device)
        Xva_t = as_device_tensor(Xva, device)
        yva_t = as_device_tensor(yva, device)
        cached.append((Xtr_t, ytr_t, Xva_t, yva_t, y_scaler))
        total_bytes += sum(
            t.numel() * t.element_size()
            for t in (Xtr_t, ytr_t, Xva_t, yva_t)
        )
    print(
        f"[DEVICE CACHE] {len(cached)} inner splits cached on {device}; "
        f"tensor storage={total_bytes / 1024**2:.1f} MiB",
        flush=True,
    )
    return cached


def make_device_index_loader(n_samples: int, batch_size: int, seed: int):
    """
    A tiny CPU-only index loader preserves PyTorch DataLoader/RandomSampler's
    seeded order while the actual genotype/phenotype tensors stay on the GPU.
    """
    index_dataset = TensorDataset(torch.arange(int(n_samples), dtype=torch.long))
    return DataLoader(
        index_dataset,
        batch_size=int(batch_size),
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=False,
        generator=torch.Generator().manual_seed(int(seed) + 17),
    )


def iter_seeded_device_batches(X: torch.Tensor, y: torch.Tensor, index_loader):
    """Use CPU batch indices to gather already-resident train tensors on-device."""
    for (indices_cpu,) in index_loader:
        if indices_cpu.numel() == 1:
            # Same BatchNorm-safe singleton handling as the source P0 loop.
            continue
        indices = indices_cpu.to(device=X.device, non_blocking=True)
        yield X.index_select(0, indices), y.index_select(0, indices)


def predict_scaled_tensor(model, X, device: torch.device,
                          batch_size: int = 256) -> torch.Tensor:
    """Return scaled phenotype predictions as a tensor on the model device."""
    X_tensor = as_device_tensor(X, device)
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(X_tensor), batch_size):
            xb = X_tensor[start:start + batch_size]
            out = model(xb)
            outputs.append(out[1].detach().float())
    return torch.cat(outputs, dim=0)


def predict_torch(model, X, y_scaler: StandardScaler,
                  device: torch.device, batch_size: int = 256) -> np.ndarray:
    pred_scaled = predict_scaled_tensor(model, X, device, batch_size)
    # One device-to-host transfer after all prediction chunks are concatenated.
    pred_scaled_np = pred_scaled.cpu().numpy().reshape(-1, 1)
    return y_scaler.inverse_transform(pred_scaled_np).reshape(-1)


def fit_inner_fold(params, Xtr, ytr, Xva, yva, y_scaler, seed,
                   device, max_epochs, patience, perfvae_module):
    seed_all(seed)
    # Data are already cached on-device by run_one_outer_fold; this is a no-op
    # for those tensors and a one-time transfer for any external caller.
    Xtr_t = as_device_tensor(Xtr, device)
    ytr_t = as_device_tensor(ytr, device)
    Xva_t = as_device_tensor(Xva, device)
    yva_t = as_device_tensor(yva, device)

    model = build_model(perfvae_module, params, Xtr_t.shape[1]).to(device)
    optimizer, scheduler, batch_size = make_optimizer_scheduler(
        model, params, len(Xtr_t), max_epochs
    )
    loss_fn = perfvae_module.GeneticAwareLoss().to(device)
    index_loader = make_device_index_loader(len(Xtr_t), batch_size, seed)

    # Keep the exact original-scale validation targets for the early-stopping metric.
    yva_original = y_scaler.inverse_transform(
        yva_t.detach().cpu().numpy()
    ).reshape(-1)

    best_rmse, best_r, best_epoch, wait = float("inf"), float("nan"), 1, 0
    for epoch in range(1, int(max_epochs) + 1):
        epoch_wall_start = time.perf_counter()
        model.train()
        # Avoid `if not torch.isfinite(loss)` in every batch: converting a CUDA
        # scalar to bool forces a host/device synchronization at every step.
        epoch_finite = torch.ones((), dtype=torch.bool, device=device)

        for xb, yb in iter_seeded_device_batches(
            Xtr_t, ytr_t, index_loader
        ):
            optimizer.zero_grad(set_to_none=True)
            loss = perfvae_loss(model(xb), xb, yb, loss_fn)
            epoch_finite = torch.logical_and(
                epoch_finite, torch.isfinite(loss.detach())
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
            optimizer.step()
            scheduler.step()

        # Validate and transfer only once per epoch. The finite flag is appended
        # to the prediction payload so it shares the same synchronization.
        pred_scaled_t = predict_scaled_tensor(model, Xva_t, device)
        payload_t = torch.cat([
            pred_scaled_t.reshape(-1),
            epoch_finite.to(dtype=pred_scaled_t.dtype).reshape(1),
        ])
        payload = payload_t.detach().cpu().numpy()
        if payload[-1] < 0.5:
            raise FloatingPointError(
                f"PerfVAE non-finite loss detected during epoch {epoch}."
            )

        pred_scaled = payload[:-1].reshape(-1, 1)
        pred = y_scaler.inverse_transform(pred_scaled).reshape(-1)
        rmse = float(np.sqrt(mean_squared_error(yva_original, pred)))
        epoch_wall_seconds = time.perf_counter() - epoch_wall_start
        if epoch == 1 or epoch % 25 == 0:
            n_seen = len(Xtr_t)
            print(
                f"    [INNER PERF] epoch={epoch:03d}/{max_epochs} "
                f"wall={epoch_wall_seconds:.3f}s "
                f"train_samples={n_seen} "
                f"train_samples_per_s={n_seen / max(epoch_wall_seconds, 1e-9):.1f}",
                flush=True,
            )
        try:
            r = float(pearsonr(yva_original, pred)[0]) if np.std(pred) > 1e-12 else float("nan")
        except Exception:
            r = float("nan")

        if rmse < best_rmse - MIN_DELTA:
            best_rmse, best_r, best_epoch, wait = rmse, r, epoch, 0
        else:
            wait += 1
        if wait >= patience:
            break

    # Let the CUDA caching allocator reuse freed model/optimizer memory across
    # candidate folds. Do not empty_cache()/gc.collect() after every inner fit.
    del model, optimizer, scheduler, loss_fn, index_loader
    return best_rmse, best_epoch, best_r


def fit_final_model(params, Xtr, ytr, epochs, seed, device, perfvae_module):
    seed_all(seed)
    Xtr_t = as_device_tensor(Xtr, device)
    ytr_t = as_device_tensor(ytr, device)

    model = build_model(perfvae_module, params, Xtr_t.shape[1]).to(device)
    optimizer, scheduler, batch_size = make_optimizer_scheduler(
        model, params, len(Xtr_t), epochs
    )
    loss_fn = perfvae_module.GeneticAwareLoss().to(device)
    index_loader = make_device_index_loader(len(Xtr_t), batch_size, seed)

    for epoch in range(1, int(epochs) + 1):
        epoch_wall_start = time.perf_counter()
        model.train()
        epoch_finite = torch.ones((), dtype=torch.bool, device=device)
        for xb, yb in iter_seeded_device_batches(
            Xtr_t, ytr_t, index_loader
        ):
            optimizer.zero_grad(set_to_none=True)
            loss = perfvae_loss(model(xb), xb, yb, loss_fn)
            epoch_finite = torch.logical_and(
                epoch_finite, torch.isfinite(loss.detach())
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
            optimizer.step()
            scheduler.step()

        if not bool(epoch_finite.item()):
            raise FloatingPointError(
                f"PerfVAE final-refit non-finite loss detected during epoch {epoch}."
            )
        if epoch == 1 or epoch % 25 == 0 or epoch == int(epochs):
            elapsed = time.perf_counter() - epoch_wall_start
            print(
                f"    [REFIT PERF] epoch={epoch:03d}/{epochs} "
                f"wall={elapsed:.3f}s "
                f"train_samples_per_s={len(Xtr_t) / max(elapsed, 1e-9):.1f}",
                flush=True,
            )

    del optimizer, scheduler, loss_fn, index_loader
    return model


def metric_dict(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    sd = float(np.std(y_true, ddof=1)) if len(y_true) > 1 else float("nan")
    if np.std(y_true) > 1e-12 and np.std(y_pred) > 1e-12:
        try:
            r = float(pearsonr(y_true, y_pred)[0])
        except Exception:
            r = float("nan")
    else:
        r = float("nan")
    return {
        "Pearson": r,
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": rmse,
        "nRMSE": float(rmse / sd) if np.isfinite(sd) and sd > 1e-12 else float("nan"),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "Bias": float(np.mean(y_pred - y_true)),
    }


def evaluate_candidate(params, prepared, seed_base, device, max_epochs, patience, perfvae_module):
    rmses, pearsons, epochs = [], [], []
    for inner_fold, data in enumerate(prepared, start=1):
        Xtr, ytr, Xva, yva, y_scaler = data
        inner_seed = seed_base + 10 * inner_fold
        rmse, best_epoch, r = fit_inner_fold(
            params, Xtr, ytr, Xva, yva, y_scaler,
            inner_seed, device, max_epochs, patience, perfvae_module,
        )
        rmses.append(float(rmse))
        pearsons.append(float(r))
        epochs.append(int(best_epoch))
    finite_r = [x for x in pearsons if np.isfinite(x)]
    return {
        "mean_inner_RMSE": float(np.mean(rmses)),
        "sd_inner_RMSE": float(np.std(rmses, ddof=1)) if len(rmses) > 1 else 0.0,
        "mean_inner_Pearson": float(np.mean(finite_r)) if finite_r else float("nan"),
        "inner_RMSEs": rmses, "inner_Pearsons": pearsons, "best_epochs": epochs,
    }


def run_one_outer_fold(env, outer_fold, Xfull, y, source_rows, sample_df,
                       outer_df, inner_df, candidates, run_signature,
                       args, perfvae_module, fold_dir):
    train_outer = outer_df.loc[outer_df.set == "train", "aligned_index_0based"].to_numpy(np.int64)
    test_outer = outer_df.loc[outer_df.set == "test", "aligned_index_0based"].to_numpy(np.int64)
    inner_groups = []
    for inner_fold in sorted(inner_df.inner_fold.unique()):
        g = inner_df[inner_df.inner_fold == inner_fold]
        tr = g.loc[g.set == "train", "aligned_index_0based"].to_numpy(np.int64)
        va = g.loc[g.set == "valid", "aligned_index_0based"].to_numpy(np.int64)
        inner_groups.append((tr, va))

    # Fold-safe imputation and Y scaling are fitted once per inner split and
    # reused for every candidate; the outer test data never enter this stage.
    prepared_cpu = [prepare_split(Xfull, source_rows, y, tr, va) for tr, va in inner_groups]
    prepared = cache_prepared_splits(prepared_cpu, args.device_obj)
    del prepared_cpu
    trial_rows, inner_rows = [], []
    best_params, best_meta = None, None
    best_candidate_id = None
    best_score = float("inf")
    # Identical initialization/data-order seeds across candidate settings improve
    # paired comparability; the split itself is fixed in the shared manifest.
    seed_base = SEED + 1000 * outer_fold
    search_start = time.time()

    for trial_i, candidate in enumerate(candidates, start=1):
        params = candidate["params"]
        trial_seed = seed_base
        t0 = time.time()
        result = evaluate_candidate(
            params, prepared, trial_seed, args.device_obj,
            args.max_epochs, args.patience, perfvae_module,
        )
        trial_rows.append({
            "dataset": DATASET, "trait": env, "model": "PerfVAE",
            "outer_fold": outer_fold, "trial": trial_i,
            "candidate_id": candidate["candidate_id"],
            "candidate_source": candidate["source"],
            "trial_seed_base": int(trial_seed),
            "params_json": json.dumps(params, sort_keys=True),
            "mean_inner_RMSE": result["mean_inner_RMSE"],
            "sd_inner_RMSE": result["sd_inner_RMSE"],
            "mean_inner_Pearson": result["mean_inner_Pearson"],
            "trial_seconds": float(time.time() - t0),
            "inner_RMSEs_json": json.dumps(result["inner_RMSEs"]),
            "inner_Pearsons_json": json.dumps(result["inner_Pearsons"]),
            "best_epochs_json": json.dumps(result["best_epochs"]),
        })
        for inner_i, rmse in enumerate(result["inner_RMSEs"], start=1):
            inner_rows.append({
                "dataset": DATASET, "trait": env, "model": "PerfVAE",
                "outer_fold": outer_fold, "trial": trial_i, "candidate_id": candidate["candidate_id"],
                "inner_fold": inner_i,
                "training_seed": int(trial_seed + 10 * inner_i),
                "validation_RMSE": rmse,
                "validation_Pearson": result["inner_Pearsons"][inner_i - 1],
                "best_epoch": result["best_epochs"][inner_i - 1],
                "params_json": json.dumps(params, sort_keys=True),
            })
        curr_r = result["mean_inner_Pearson"]
        prev_r = best_meta["mean_inner_Pearson"] if best_meta is not None else float("nan")
        is_better = result["mean_inner_RMSE"] < best_score - 1e-12
        tie_better = (
            abs(result["mean_inner_RMSE"] - best_score) <= 1e-12
            and np.isfinite(curr_r)
            and (not np.isfinite(prev_r) or curr_r > prev_r)
        )
        if is_better or tie_better:
            best_score = result["mean_inner_RMSE"]
            best_params = dict(params)
            best_meta = result
            best_candidate_id = candidate["candidate_id"]
        print(
            f"[PerfVAE/{env}/O{outer_fold:02d}] trial {trial_i:02d}/{len(candidates)} "
            f"inner_RMSE={result['mean_inner_RMSE']:.6f}", flush=True,
        )

    search_seconds = float(time.time() - search_start)
    if best_params is None or best_meta is None:
        raise RuntimeError(f"{env}/outer fold {outer_fold}: no valid candidate selected.")
    final_epochs = max(1, int(np.median(best_meta["best_epochs"])))

    Xtr, ytr, Xte, yte_original, y_scaler = prepare_outer_train_test(
        Xfull, source_rows, y, train_outer, test_outer,
    )
    Xtr = as_device_tensor(Xtr, args.device_obj)
    ytr = as_device_tensor(ytr, args.device_obj)
    Xte = as_device_tensor(Xte, args.device_obj)
    fit_seed = SEED + outer_fold
    if args.device_obj.type == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device_obj)
    t0 = time.time()
    final_model = fit_final_model(
        best_params, Xtr, ytr, final_epochs, fit_seed,
        args.device_obj, perfvae_module,
    )
    y_pred = predict_torch(final_model, Xte, y_scaler, args.device_obj)
    fit_seconds = float(time.time() - t0)
    metrics = metric_dict(yte_original, y_pred)
    n_parameters = int(sum(p.numel() for p in final_model.parameters()))
    peak_gpu_mb = (
        float(torch.cuda.max_memory_allocated(args.device_obj) / 1024**2)
        if args.device_obj.type == "cuda" else float("nan")
    )
    test_ids = sample_df.iloc[test_outer]["sample_id"].astype(str).tolist()
    pred_df = pd.DataFrame({
        "dataset": DATASET, "trait": env, "model": "PerfVAE",
        "outer_fold": outer_fold, "aligned_index_0based": test_outer,
        "sample_id": test_ids, "observed": yte_original, "predicted": y_pred,
    })
    fold_result = {
        "dataset": DATASET, "trait": env, "model": "PerfVAE", "outer_fold": outer_fold,
        "run_signature": run_signature,
        "n_train": int(len(train_outer)), "n_test": int(len(test_outer)),
        **metrics,
        "best_inner_RMSE": float(best_score),
        "best_inner_Pearson": float(best_meta["mean_inner_Pearson"]),
        "final_epochs": int(final_epochs),
        "selected_candidate_id": best_candidate_id,
        "selected_candidate_params": best_params,
        "final_refit_params": best_params,
        "selected_params": best_params,
        "inner_best_epochs": best_meta["best_epochs"],
        "selection_rule": "minimum mean inner-validation RMSE across three folds; Pearson used only as exact-tie breaker",
        "search_seconds": search_seconds,
        "final_refit_seconds": fit_seconds,
        "final_fit_seed": int(fit_seed),
        "parameter_count": n_parameters,
        "peak_gpu_memory_mb": peak_gpu_mb,
    }
    fold_dir.mkdir(parents=True, exist_ok=True)
    csv_write_atomic(pd.DataFrame(trial_rows), fold_dir / "trial_results.csv")
    csv_write_atomic(pd.DataFrame(inner_rows), fold_dir / "inner_fold_results.csv")
    csv_write_atomic(pred_df, fold_dir / "outer_test_predictions.csv")
    json_dump(fold_dir / "best_params_and_fold_result.json", fold_result)
    del final_model, Xtr, ytr, Xte, prepared
    if args.device_obj.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    print(
        f"[OUTER RESULT] PerfVAE/{env}/O{outer_fold:02d} "
        f"r={metrics['Pearson']:.4f}, RMSE={metrics['RMSE']:.5f}, nRMSE={metrics['nRMSE']:.5f}",
        flush=True,
    )
    return fold_result


def package_versions():
    from importlib.metadata import version, PackageNotFoundError
    out = {"python": sys.version.split()[0], "numpy": np.__version__,
           "pandas": pd.__version__, "torch": torch.__version__}
    for package in ("scipy", "scikit-learn", "performer-pytorch", "tqdm"):
        try:
            out[package] = version(package)
        except PackageNotFoundError:
            out[package] = "not-installed"
    out["cuda_available"] = bool(torch.cuda.is_available())
    out["torch_cuda_version"] = torch.version.cuda
    out["gpu_devices"] = (
        [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if torch.cuda.is_available() else []
    )
    return out


def summarize_task(env: str, model_dir: Path, n_samples: int, n_trials: int):
    fold_path = model_dir / "fold_results.csv"
    fold_df = pd.read_csv(fold_path).sort_values("outer_fold")
    if len(fold_df) != OUTER_SPLITS:
        raise RuntimeError(f"{env}: expected {OUTER_SPLITS} completed folds; found {len(fold_df)}.")
    pred_files = [model_dir / f"outer_fold_{i:02d}" / "outer_test_predictions.csv"
                  for i in range(1, OUTER_SPLITS + 1)]
    pred_df = pd.concat([pd.read_csv(p) for p in pred_files], ignore_index=True)
    pred_df = pred_df.sort_values("aligned_index_0based")
    if len(pred_df) != n_samples or pred_df.aligned_index_0based.duplicated().any():
        raise RuntimeError(f"{env}: OOF predictions do not cover each sample exactly once.")
    csv_write_atomic(pred_df, model_dir / "oof_predictions.csv")
    summary = {
        "dataset": DATASET, "trait": env, "model": "PerfVAE",
        "n_samples": int(n_samples), "n_snps": EXPECTED_D,
        "n_outer_folds": OUTER_SPLITS,
        "n_trials_per_outer_fold": int(n_trials),
        "Pearson_mean": float(fold_df.Pearson.mean()),
        "Pearson_sd": float(fold_df.Pearson.std(ddof=1)),
        "R2_mean": float(fold_df.R2.mean()),
        "R2_sd": float(fold_df.R2.std(ddof=1)),
        "RMSE_mean": float(fold_df.RMSE.mean()),
        "RMSE_sd": float(fold_df.RMSE.std(ddof=1)),
        "nRMSE_mean": float(fold_df.nRMSE.mean()),
        "nRMSE_sd": float(fold_df.nRMSE.std(ddof=1)),
        "MAE_mean": float(fold_df.MAE.mean()),
        "MAE_sd": float(fold_df.MAE.std(ddof=1)),
        "Bias_mean": float(fold_df.Bias.mean()),
        "Bias_sd": float(fold_df.Bias.std(ddof=1)),
        "pooled_OOF_metrics": metric_dict(pred_df.observed, pred_df.predicted),
    }
    json_dump(model_dir / "summary.json", summary)
    return summary


def run_env(env: str, args, perfvae_module, source_hash: str):
    task_dir = args.manifest_root / DATASET / env
    cfg = json.loads((task_dir / "task_config.json").read_text(encoding="utf-8"))
    Xfull = np.load(cfg["x_raw_path"], mmap_mode="r")
    y = np.load(cfg["y_path"]).astype(np.float32).reshape(-1)
    source_rows = np.load(cfg["source_row_indices_path"]).astype(np.int64)
    sample_df = pd.read_csv(cfg["sample_manifest_path"], dtype={"sample_id": str})
    outer_all = pd.read_csv(cfg["outer_folds_path"])
    inner_all = pd.read_csv(cfg["inner_folds_path"])
    if len(y) != len(source_rows) or len(y) != len(sample_df):
        raise RuntimeError(f"{env}: task manifest arrays have inconsistent lengths.")

    model_dir = args.out_root / "PerfVAE" / DATASET / env
    model_dir.mkdir(parents=True, exist_ok=True)
    candidate_seed = SEED  # Fixed candidate table; no stochastic candidate generation.
    candidates = make_candidates(candidate_seed, args.n_trials)
    candidate_path = model_dir / "candidate_configs.json"
    if candidate_path.exists():
        old = json.loads(candidate_path.read_text(encoding="utf-8"))
        if old != candidates:
            raise RuntimeError(f"Candidate list differs from existing {candidate_path}; use a new --out-root.")
    else:
        json_dump(candidate_path, candidates)

    run_meta_core = {
        "script_version": "Wheat2000_PerfVAE_P0_NestedCV_v1.1_GPUResident_fixedLoss_5Candidates",
        "dataset": DATASET, "trait": env, "model": "PerfVAE",
        "n_trials": int(args.n_trials), "max_epochs": int(args.max_epochs),
        "fixed_model_settings": {
            "chunk_size": FIXED_CHUNK_SIZE, "latent_dim": FIXED_LATENT_DIM,
            "performer_dim": PERFORMER_DIM, "batch_size": FIXED_BATCH_SIZE,
            "pred_weight": FIXED_PRED_WEIGHT, "recon_weight": FIXED_RECON_WEIGHT,
            "kl_weight": FIXED_KL_WEIGHT, "adamw_base_lr": FIXED_ADAMW_LR,
            "performer_depth": 2, "performer_heads": 4, "performer_dim_head": 32,
            "adaptive_weighting": True, "learnable_position": True,
            "linear_shortcut": "snp_dim->4096->1024->256->64",
        },
        "tuned_hyperparameters": ["OneCycleLR max_lr", "dropout", "AdamW weight_decay"],
        "fixed_loss_weights": {"prediction": FIXED_PRED_WEIGHT, "reconstruction": FIXED_RECON_WEIGHT, "KL": FIXED_KL_WEIGHT},
        "patience": int(args.patience), "seed": SEED,
        "outer_cv": cfg["outer_cv"], "inner_cv": cfg["inner_cv"],
        "sample_order_sha256": cfg["sample_order_sha256"],
        "marker_order_sha256": cfg["marker_order_sha256"],
        "genotype_source_sha256": cfg["genotype_source_sha256"],
        "phenotype_source_sha256": cfg["phenotype_source_sha256"],
        "PerfVAE_source_sha256": source_hash,
        "PerfVAE_effective_source_sha256": perfvae_module._p0_effective_source_sha256,
        "shortcut_4096_in_memory_patch_applied": perfvae_module._p0_shortcut_4096_patch_applied,
        "candidate_table_version": "EAAI_P0_PerfVAE_5candidate_fixed_loss_v1",
        "dataset_trait_scope": "Wheat2000 six traits: TKW, TESTW, LENGTH, WIDTH, HARD, PROT",
        "candidate_configs": candidates,
        "preprocessing": {
            "genotype": "most_frequent imputation then MinMaxScaler(feature_range=(-1,1)); both fitted within current training split only; -1 is retained as a valid observed code",
            "phenotype": "StandardScaler fitted within current training split only",
        },
        "optimizer": "AdamW(lr=1e-5) + OneCycleLR(max_lr=candidate max_lr; PyTorch defaults)",
        "selection_metric": "mean inner-validation RMSE in original phenotype units",
        "candidate_budget_rationale": "Five predeclared configurations; fixed architecture (C=256, latent=128, Performer width=256), batch size=64, and paper loss weights 1.5/1.0/0.01; tune only dropout, max_lr, and weight_decay",
        "seed_rules": {"outer_split_seed": SEED, "inner_split_seed_rule": f"{INNER_SEED_BASE} + outer_fold", "inner_model_seed_rule": f"{SEED} + 1000*outer_fold + 10*inner_fold", "outer_refit_seed_rule": f"{SEED} + outer_fold"},
        "nRMSE_definition": "outer-fold RMSE divided by the sample SD (ddof=1) of that outer-test phenotype subset",
        "early_stopping": "validation RMSE; patience from CLI; max_epochs from CLI",
        "final_refit_epochs": "median of three selected-configuration inner-fold best epochs",
        "execution_optimization": {
            "inner_fold_tensors_cached_on_device_once_per_outer_fold": True,
            "device_side_minibatch_indexing": True,
            "seeded_permutation": "same num_workers=0 DataLoader RandomSampler order; CPU index-only loader",
            "finite_loss_check_frequency": "once per epoch (GPU-side accumulation)",
            "validation_prediction_transfer": "one transfer per epoch after concatenation",
            "inner_fold_empty_cache_gc": False,
            "precision": "FP32; AMP/TF32 not enabled",
        },
        "device": str(args.device_obj), "software": package_versions(),
    }
    signature = hashlib.sha256(json.dumps(run_meta_core, sort_keys=True, default=str).encode()).hexdigest()
    run_meta = dict(run_meta_core, run_signature=signature)
    metadata_path = model_dir / "run_metadata.json"
    if metadata_path.exists():
        old_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        if old_meta.get("run_signature") != signature:
            raise RuntimeError(f"Run settings differ from existing {metadata_path}; use a new --out-root.")
    else:
        json_dump(metadata_path, run_meta)

    completed = []
    for outer_fold in range(1, args.max_outer_folds + 1):
        fold_dir = model_dir / f"outer_fold_{outer_fold:02d}"
        result_path = fold_dir / "best_params_and_fold_result.json"
        if result_path.is_file() and not args.no_resume:
            existing = json.loads(result_path.read_text(encoding="utf-8"))
            if existing.get("run_signature") != signature:
                raise RuntimeError(f"Existing fold result has a different run signature: {result_path}")
            completed.append(existing)
            print(f"[RESUME] PerfVAE/{env}/O{outer_fold:02d} already complete.", flush=True)
            continue
        outer_df = outer_all[outer_all.outer_fold == outer_fold].copy()
        inner_df = inner_all[inner_all.outer_fold == outer_fold].copy()
        result = run_one_outer_fold(
            env, outer_fold, Xfull, y, source_rows, sample_df,
            outer_df, inner_df, candidates, signature,
            args, perfvae_module, fold_dir,
        )
        completed.append(result)
        checkpoint = pd.DataFrame(completed).sort_values("outer_fold")
        csv_write_atomic(checkpoint, model_dir / "fold_results_checkpoint.csv")

    # Only a complete 10-fold run can be treated as a benchmark result.
    all_fold_results = []
    for fold in range(1, OUTER_SPLITS + 1):
        p = model_dir / f"outer_fold_{fold:02d}" / "best_params_and_fold_result.json"
        if p.is_file():
            r = json.loads(p.read_text(encoding="utf-8"))
            if r.get("run_signature") != signature:
                raise RuntimeError(f"Fold signature mismatch in {p}")
            all_fold_results.append(r)
    if len(all_fold_results) == OUTER_SPLITS:
        fold_df = pd.DataFrame(all_fold_results).sort_values("outer_fold")
        csv_write_atomic(fold_df, model_dir / "fold_results.csv")
        summary = summarize_task(env, model_dir, len(y), args.n_trials)
        print(
            f"[SUMMARY] PerfVAE/{env}: r={summary['Pearson_mean']:.4f}±{summary['Pearson_sd']:.4f}; "
            f"nRMSE={summary['nRMSE_mean']:.4f}±{summary['nRMSE_sd']:.4f}", flush=True,
        )
        return summary
    print(
        f"[INCOMPLETE] PerfVAE/{env}: {len(all_fold_results)}/{OUTER_SPLITS} folds complete. "
        "No final summary generated.", flush=True,
    )
    return None


def parse_args():
    script_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="Directory containing 2000gene.pkl and six Wheat2000 phenotype files.")
    p.add_argument("--out-root", default=str(script_dir / "results_perfvae_wheat2000_p0"))
    p.add_argument("--manifest-root", default=None, help="Shared six-trait manifest; defaults to <out-root>/manifest.")
    p.add_argument("--perfvae-source", default=str(script_dir / "PerfVAE.py"))
    p.add_argument("--traits", nargs="+", choices=list(TRAIT_FILES), default=list(TRAIT_FILES))
    p.add_argument("--n-trials", type=int, default=FORMAL_N_TRIALS)
    p.add_argument("--max-epochs", type=int, default=FORMAL_MAX_EPOCHS)
    p.add_argument("--patience", type=int, default=FORMAL_PATIENCE)
    p.add_argument("--max-outer-folds", type=int, default=10, help="Use 1 only for a smoke test; formal results require 10.")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--no-resume", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    args.data_dir = Path(args.data_dir).expanduser().resolve()
    args.out_root = Path(args.out_root).expanduser().resolve()
    args.manifest_root = (
        Path(args.manifest_root).expanduser().resolve()
        if args.manifest_root else args.out_root / "manifest"
    )
    args.out_root.mkdir(parents=True, exist_ok=True)
    args.manifest_root.mkdir(parents=True, exist_ok=True)

    if not 1 <= args.n_trials <= FORMAL_N_TRIALS or args.max_epochs < 1 or args.patience < 1:
        raise ValueError(f"n-trials must be 1..{FORMAL_N_TRIALS}; max-epochs and patience must be >=1.")
    if not 1 <= args.max_outer_folds <= OUTER_SPLITS:
        raise ValueError(f"max-outer-folds must be between 1 and {OUTER_SPLITS}.")
    if args.device == "auto":
        args.device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        args.device_obj = torch.device(args.device)
    if args.device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    print("=" * 108)
    print("EAAI P0 | PerfVAE | Wheat2000 six-trait nested-CV benchmark")
    print("=" * 108)
    print(f"Data directory : {args.data_dir}")
    print(f"Output root    : {args.out_root}")
    print(f"Manifest root  : {args.manifest_root}")
    print(f"Traits         : {args.traits}")
    print(f"Data shape     : N={EXPECTED_N}, SNPs={EXPECTED_D}")
    print(f"Search budget  : {args.n_trials} candidates x {INNER_SPLITS} inner folds x {args.max_outer_folds} outer folds per trait")
    print(f"Fixed model    : C={FIXED_CHUNK_SIZE}, latent={FIXED_LATENT_DIM}, Performer={PERFORMER_DIM}, batch={FIXED_BATCH_SIZE}")
    print(f"Fixed loss     : {FIXED_PRED_WEIGHT}*Lpred + {FIXED_RECON_WEIGHT}*Lrecon + {FIXED_KL_WEIGHT}*LKL")
    print("Tuned params   : OneCycleLR max_lr, dropout, weight_decay")
    print("Candidate set  : " + json.dumps(P0_CANDIDATES[:args.n_trials], ensure_ascii=False))
    print(f"Training       : max_epochs={args.max_epochs}, patience={args.patience}")
    print(f"Device         : {args.device_obj}")

    # Always create/validate all six trait manifests, even for a one-trait smoke test.
    ensure_manifest(args.data_dir, args.manifest_root, SEED)

    perfvae_source = Path(args.perfvae_source).expanduser().resolve()
    source_hash = sha256_file(perfvae_source)
    perfvae_module = load_perfvae_source(perfvae_source)

    protocol = {
        "dataset": DATASET,
        "model": "PerfVAE",
        "traits": list(TRAIT_FILES),
        "formal_candidate_budget": FORMAL_N_TRIALS,
        "outer_cv": {"method": "KFold", "n_splits": OUTER_SPLITS, "shuffle": True, "seed": SEED},
        "inner_cv": {"method": "KFold", "n_splits": INNER_SPLITS, "shuffle": True, "seed_rule": f"{INNER_SEED_BASE} + outer_fold"},
        "fixed_settings": {
            "n_samples": EXPECTED_N, "n_snps": EXPECTED_D,
            "chunk_size": FIXED_CHUNK_SIZE, "latent_dim": FIXED_LATENT_DIM,
            "performer_dim": PERFORMER_DIM, "batch_size": FIXED_BATCH_SIZE,
            "prediction_weight": FIXED_PRED_WEIGHT, "reconstruction_weight": FIXED_RECON_WEIGHT,
            "kl_weight": FIXED_KL_WEIGHT, "adamw_base_lr": FIXED_ADAMW_LR,
            "performer_depth": 2, "performer_heads": 4, "performer_head_dim": 32,
            "adaptive_weighting": True, "learnable_position": True,
            "linear_shortcut": "33709->4096->1024->256->64",
        },
        "candidate_configs": candidate_space(),
        "tuned_parameters": ["OneCycleLR max_lr", "dropout", "AdamW weight_decay"],
        "fixed_loss_weights": {
            "prediction": FIXED_PRED_WEIGHT,
            "reconstruction": FIXED_RECON_WEIGHT,
            "KL": FIXED_KL_WEIGHT,
        },
        "candidate_design": "five predeclared configurations from EAAI_P0_Unified_Hyperparameter_Configuration.xlsx",
        "selection": "minimum mean 3-fold inner-validation RMSE in original phenotype units; mean Pearson only breaks an exact RMSE tie",
        "early_stopping": {"monitor": "inner-validation RMSE", "max_epochs": args.max_epochs, "patience": args.patience, "min_delta": MIN_DELTA},
        "final_refit_epochs": "median best epoch across the three inner folds for the selected candidate",
        "preprocessing": {
            "genotype": "most_frequent imputation + MinMaxScaler(-1,1), fit on current inner/outer training partition only",
            "phenotype": "StandardScaler, fit on current inner/outer training partition only",
            "alignment": "row-order only, synthetic sample row labels; no genotype/phenotype ID join",
        },
        "source_sha256": source_hash,
        "effective_source_sha256": perfvae_module._p0_effective_source_sha256,
        "shortcut_4096_in_memory_patch_applied": perfvae_module._p0_shortcut_4096_patch_applied,
        "software": package_versions(),
    }
    json_dump(args.out_root / "PerfVAE_Wheat2000_search_protocol.json", protocol)

    summaries = []
    for trait in args.traits:
        summary = run_env(trait, args, perfvae_module, source_hash)
        if summary is not None:
            summaries.append(summary)

    if summaries:
        summary_df = pd.DataFrame(summaries)
        csv_write_atomic(
            summary_df,
            args.out_root / "PerfVAE_Wheat2000_6Traits_Summary_PARTIAL.csv"
            if len(summaries) != len(TRAIT_FILES)
            else args.out_root / "PerfVAE_Wheat2000_6Traits_Summary.csv",
        )

    print("\n[FINISHED] PerfVAE Wheat2000 P0 run.", flush=True)
    if (
        args.n_trials != FORMAL_N_TRIALS
        or args.max_epochs != FORMAL_MAX_EPOCHS
        or args.patience != FORMAL_PATIENCE
        or args.max_outer_folds != OUTER_SPLITS
        or set(args.traits) != set(TRAIT_FILES)
    ):
        print("[WARNING] Non-default settings used. This run is for smoke/debugging, not the formal P0 result.", flush=True)


if __name__ == "__main__":
    main()
