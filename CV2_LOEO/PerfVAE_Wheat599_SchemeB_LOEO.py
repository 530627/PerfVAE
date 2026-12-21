# -*- coding: utf-8 -*-
"""Scheme B: BERT-style masked phenotype-context reconstruction for Wheat599.

The model receives genotype plus visible phenotype values and a four-position mask.
Training targets are observed phenotype cells hidden from their own context before a
shared scalar head predicts them. CV2 predicts held-out cells using other visible cells.
LOEO uses source-environment phenotypes of test genotypes as inference-time context;
therefore Scheme B LOEO is not genotype-only prediction.
"""

from __future__ import annotations

import math
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from scipy.stats import spearmanr, t as student_t, wilcoxon
import gc
from tqdm import tqdm

try:
    from performer_pytorch import Performer
except ImportError:
    Performer = None  # Raise a clear error in main() when missing.

# Use the location of the .py file (NOT os.getcwd()).
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR_DEFAULT = SCRIPT_DIR / "data"

# ============================================================================
# CENTRAL CONFIGURATION -- all parameters are changed HERE, not on the CLI.
# ============================================================================
CONFIG = {
    # Dataset names: "Wheat2000", "Rice", "Maize1404", "Wheat599".
    # Run Wheat599 multi-environment CV2 and LOEO.
    "datasets": ["Wheat599"],
    "traits": ["Env1", "Env2", "Env3", "Env4"],
    "all_traits": False,
    "data_dir": str(DATA_DIR_DEFAULT),
    "max_maize_markers": 80000,   # Applies only to Maize1404.

    # Four-way ASCM ablation for one chunk size; other designs: efficient,
    # sensitivity, full. E.g., design="efficient", chunk_sizes=[32,64,128,256,512].
    "design": "ablation",
    "chunk_sizes": [256],
    "ablation_c": 256,
    "variants": ["adaptive_pos"],  # Same ASCM variant used for Scheme A/B comparison.
    "weight_hidden": 64,
    "weight_temperature": 1.0,
    "pred_weight": 1.50,
    "recon_weight": 0.50,
    "kl_weight": 1.0,
    "export_chunk_weights": True,

    # FIXED experiment protocol: 10 folds x 150 epochs. No early stop,
    # no inner validation split. The FINAL epoch model is evaluated.
    "folds": 10,
    "max_epochs": 150,
    "batch_size": 48,
    "seed": 42,
    "dropout": 0.4,
    "lr": 1e-4,
    "max_lr": 1e-4,
    "weight_decay": 0.0,
    "latent_dim": 128,
    "performer_dim": 256,
    "device": "cuda",     # CUDA_VISIBLE_DEVICES=0 makes this physical GPU 0.

    # Corrected diagnostic run: separate output folder; no mixing with old results.
    "out_dir": str(SCRIPT_DIR / "Wheat599_SchemeB_LOEO_Revised_v3_KL001"),
    "experiment_mode": "loeo",   # LOEO only; do not rerun CV2.
    "cv2_repeats": 3,            # 3 repeats x 10 folds per model variant.
    "loeo_repeats": 3,           # 3 random initializations per held-out environment.
    "loeo_test_fraction": 0.10,  # Fixed genotype-level LOEO test set (~60 of 599 lines).
    "loeo_test_seed": 20261025,  # Fixes the genotype split in advance.
    "context_dropout": 0.20,    # Randomly hide extra visible phenotypes during Scheme B training.
    "bootstrap_replicates": 500,
    "resume": True,              # Resume only if the saved configuration signature matches.
    "keep_checkpoints": False,   # True saves the FINAL epoch model per fold.
    "no_progress": True,        # Keep nohup logs readable.
    "epoch_log_interval": 10,   # Log progress without GPU->CPU data transfers.
    "no_plot": False,
    "genotype_first_col_is_snp": False, # Compatibility with optional generic loader.
    "allow_truncate": False,
}

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def safe_name(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(s)).strip("._") or "unnamed"


def flush_gpu(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class GeneticAwareLoss(nn.Module):
    """PRED/RECON/KL objective with dataset-specific weights supplied by CONFIG."""
    def __init__(self, pred_weight=1.50, recon_weight=0.50, kl_weight=0.01):
        super().__init__()
        self.mse = nn.MSELoss()
        self.ce = nn.CrossEntropyLoss()
        self.pred_weight = float(pred_weight)
        self.recon_weight = float(recon_weight)
        self.kl_weight = float(kl_weight)

    def forward(self, x_recon, x, y_pred, y, mu, logvar, aux_logits=None, aux_targets=None):
        pred = self.mse(y_pred, y)
        recon = self.mse(x_recon, x)
        kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
        aux = torch.tensor(0.0, device=x.device)
        if aux_logits is not None and aux_targets is not None:
            aux = self.ce(aux_logits, aux_targets.long())
        return self.pred_weight * pred + self.recon_weight * recon + self.kl_weight * kl + 0.0 * aux


class AdaptiveChunkedSNP_Performer(nn.Module):
    """Fixed SNP chunks with OPTIONAL sample-dependent weights and positions.

    Learned chunk importance is NOT a learned chunk boundary/length and is NOT
    itself evidence of causal SNP function.
    """
    def __init__(self, snp_dim, chunk_size=256, performer_dim=256, dropout=0.4,
                 adaptive_weighting=False, learnable_position=False,
                 weight_hidden=64, weight_temperature=1.0):
        super().__init__()
        self.snp_dim = int(snp_dim)
        self.chunk_size = int(chunk_size)
        self.pad_n = (-snp_dim) % self.chunk_size
        self.num_chunks = (snp_dim + self.pad_n) // self.chunk_size
        self.adaptive_weighting = bool(adaptive_weighting)
        self.learnable_position = bool(learnable_position)
        self.weight_temperature = float(weight_temperature)
        if self.weight_temperature <= 0:
            raise ValueError("weight_temperature must be positive")
        self.padding_layer = nn.ZeroPad1d((0, self.pad_n)) if self.pad_n else None
        self.chunk_norm = nn.LayerNorm(self.chunk_size)

        if self.adaptive_weighting:
            # Shared scoring network evaluated independently for each chunk
            # and each genotype. Last linear layer starts at zero, yielding
            # uniform weights (w_i=1) for the first forward pass.
            # fork_rng prevents these extra parameters from consuming the
            # random sequence used to initialize the submitted backbone.
            # Hence matching fold seeds give identical shared initial weights
            # in original and enhanced variants, enabling a fair ablation.
            with torch.random.fork_rng(devices=[]):
                self.chunk_scorer = nn.Sequential(
                    nn.Linear(self.chunk_size, int(weight_hidden)), nn.GELU(),
                    nn.Linear(int(weight_hidden), 1)
                )
                nn.init.zeros_(self.chunk_scorer[-1].weight)
                nn.init.zeros_(self.chunk_scorer[-1].bias)

        if self.learnable_position:
            # Learned absolute CHUNK-index embeddings; shape [1,N,C].
            # Zero init preserves the submitted pathway at step zero.
            self.chunk_position = nn.Parameter(
                torch.zeros(1, self.num_chunks, self.chunk_size)
            )

        self.performer = Performer(
            dim=self.chunk_size, depth=2, heads=4, dim_head=32,
            ff_dropout=dropout, attn_dropout=dropout, causal=False
        )
        self.output_projection = nn.Linear(2 * self.chunk_size, performer_dim)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

    def chunk_and_normalize(self, x):
        if self.padding_layer is not None:
            x = self.padding_layer(x.unsqueeze(1)).squeeze(1)
        return self.chunk_norm(x.reshape(x.size(0), self.num_chunks, self.chunk_size))

    def get_chunk_weights(self, x):
        """Returns per-sample weights [B,N,1]; None in non-adaptive models.

        w_i = N * softmax(score_i / temperature), so mean_i(w_i)=1.
        The final zero-padded SNP positions are excluded from the *scorer*
        features, but unchanged original normalized input goes to Performer.
        """
        if not self.adaptive_weighting:
            return None
        h = self.chunk_and_normalize(x)
        if self.pad_n:
            h = h.clone()
            h[:, -1, -self.pad_n:] = 0.0
        raw_scores = self.chunk_scorer(h)
        # FP32 scores for numerical stability, even under mixed precision.
        weights = torch.softmax(raw_scores.float() / self.weight_temperature, dim=1)
        weights = weights * self.num_chunks
        return weights.to(dtype=h.dtype)

    def forward(self, x):
        h = self.chunk_and_normalize(x)
        if self.adaptive_weighting:
            # Score from normalized chunks, not from the final feature vector.
            # Do not invoke get_chunk_weights: that would normalize twice.
            scorer_input = h
            if self.pad_n:
                scorer_input = h.clone()
                scorer_input[:, -1, -self.pad_n:] = 0.0
            scores = self.chunk_scorer(scorer_input)
            weights = torch.softmax(scores.float() / self.weight_temperature, dim=1)
            h = h * (self.num_chunks * weights).to(h.dtype)
        if self.learnable_position:
            h = h + self.chunk_position
        h = self.performer(h)
        h = h.transpose(1, 2)
        pooled = torch.cat(
            [self.avg_pool(h).squeeze(-1), self.max_pool(h).squeeze(-1)], dim=1
        )
        return self.output_projection(pooled)


VARIANTS = {
    # (adaptive chunk weighting, learnable chunk position)
    "original": (False, False),
    "adaptive": (True, False),
    "positional": (False, True),
    "adaptive_pos": (True, True),
}


def make_config_grid(args):
    chunks = sorted(args.chunk_sizes)
    c0 = args.ablation_c
    if args.design in ("efficient", "ablation") and c0 not in chunks:
        raise ValueError(f"Ablation chunk size {c0} must be listed in CONFIG[chunk_sizes]")
    if args.design == "efficient":
        configs = [(mode, c) for mode in ("original", "adaptive_pos") for c in chunks]
        configs += [("adaptive", c0), ("positional", c0)]
    elif args.design == "sensitivity":
        configs = [(mode, c) for mode in ("original", "adaptive_pos") for c in chunks]
    elif args.design == "ablation":
        configs = [(mode, c0) for mode in VARIANTS]
    else:
        configs = [(mode, c) for mode in VARIANTS for c in chunks]
    if args.variants:
        configs = [(mode, c) for mode, c in configs if mode in args.variants]
    if not configs:
        raise ValueError("No configurations selected; check CONFIG[design] and CONFIG[variants]")
    return configs


class AdaptiveChunkedSNP_Performer_Decoder(nn.Module):
    def __init__(self, latent_dim, snp_dim, chunk_size=256, performer_dim=256, dropout=0.4):
        super().__init__()
        self.snp_dim = snp_dim
        self.chunk_size = int(chunk_size)
        self.pad_n = (-snp_dim) % self.chunk_size
        self.num_chunks = (snp_dim + self.pad_n) // self.chunk_size
        self.latent_proj = nn.Sequential(
            nn.Linear(latent_dim, performer_dim),
            nn.BatchNorm1d(performer_dim), nn.GELU()
        )
        self.to_seq = nn.Sequential(
            nn.Linear(performer_dim, self.num_chunks * self.chunk_size),
            nn.BatchNorm1d(self.num_chunks * self.chunk_size), nn.GELU()
        )
        self.performer = Performer(
            dim=self.chunk_size, depth=2, heads=4, dim_head=32,
            ff_dropout=dropout, attn_dropout=dropout, causal=False
        )
        self.final_head = nn.Linear(self.chunk_size, self.chunk_size)
        # Kept to match the submitted model, even though its loss weight is zero.
        self.aux_classifier = nn.Linear(self.chunk_size, 3 * self.chunk_size)

    def forward(self, z, sample_indices=None):
        b = z.size(0)
        h = self.latent_proj(z)
        h = self.to_seq(h).reshape(b, self.num_chunks, self.chunk_size)
        h = self.performer(h)
        x_recon = self.final_head(h).reshape(b, -1)[:, :self.snp_dim]
        aux_logits = None
        if sample_indices is not None:
            aux_logits = self.aux_classifier(h).reshape(b, -1, 3)
            aux_logits = aux_logits[:, sample_indices, :].reshape(-1, 3)
        return x_recon, aux_logits


class EnhancedGeneticModel(nn.Module):
    def __init__(self, snp_dim, chunk_size=256, latent_dim=128, performer_dim=256, dropout=0.4,
                 adaptive_weighting=False, learnable_position=False,
                 weight_hidden=64, weight_temperature=1.0, output_dim=1):
        super().__init__()
        self.snp_performer = AdaptiveChunkedSNP_Performer(
            snp_dim, chunk_size=chunk_size, performer_dim=performer_dim, dropout=dropout,
            adaptive_weighting=adaptive_weighting,
            learnable_position=learnable_position,
            weight_hidden=weight_hidden, weight_temperature=weight_temperature
        )
        # EXACT layer widths and GELU placements from perfVAE0530.py.
        self.linear_shortcut = nn.Sequential(
            nn.Linear(snp_dim, 4096), nn.BatchNorm1d(4096), nn.GELU(),
            nn.Linear(4096, 1024), nn.BatchNorm1d(1024), nn.GELU(),
            nn.Linear(1024, 256), nn.BatchNorm1d(256), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(256, 64)
        )
        self.fc_mu = nn.Linear(performer_dim + 64, latent_dim)
        self.fc_logvar = nn.Linear(performer_dim + 64, latent_dim)
        # output_dim=1 for single-output prediction; output_dim=4 for multi-environment CV2.
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.BatchNorm1d(64), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(64, int(output_dim))
        )
        self.decoder = AdaptiveChunkedSNP_Performer_Decoder(
            latent_dim, snp_dim, chunk_size=chunk_size,
            performer_dim=performer_dim, dropout=dropout
        )

    def reparameterize(self, mu, logvar):
        if self.training:
            return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return mu

    def forward(self, x, sample_indices=None):
        h_performer = self.snp_performer(x)
        h_shortcut = self.linear_shortcut(x)
        h = torch.cat([h_performer, h_shortcut], dim=1)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        y_pred = self.predictor(z)
        x_recon, aux_logits = self.decoder(z, sample_indices)
        return x_recon, y_pred, mu, logvar, aux_logits


class MaskedPhenotypeContextModel(EnhancedGeneticModel):
    """Shared scalar phenotype head conditioned on genotype and visible phenotype context."""

    def __init__(self, snp_dim, chunk_size=256, latent_dim=128, performer_dim=256, dropout=0.4,
                 adaptive_weighting=False, learnable_position=False,
                 weight_hidden=64, weight_temperature=1.0):
        super().__init__(
            snp_dim=snp_dim, chunk_size=chunk_size, latent_dim=latent_dim,
            performer_dim=performer_dim, dropout=dropout,
            adaptive_weighting=adaptive_weighting, learnable_position=learnable_position,
            weight_hidden=weight_hidden, weight_temperature=weight_temperature, output_dim=1,
        )
        self.context_encoder = nn.Sequential(
            nn.Linear(8, 64), nn.GELU(),
            nn.Linear(64, 32), nn.GELU()
        )
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + 32, 64), nn.BatchNorm1d(64), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(64, 1)
        )

    def forward(self, x, phenotype_context=None, context_mask=None, sample_indices=None):
        if phenotype_context is None or context_mask is None:
            raise ValueError("Scheme B requires phenotype_context and context_mask.")
        h_performer = self.snp_performer(x)
        h_shortcut = self.linear_shortcut(x)
        h = torch.cat([h_performer, h_shortcut], dim=1)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        visible_mask = context_mask.to(dtype=x.dtype)
        visible_context = phenotype_context * visible_mask
        context_features = torch.cat([visible_context, visible_mask], dim=1)
        context_embedding = self.context_encoder(context_features)
        y_pred = self.predictor(torch.cat([z, context_embedding], dim=1))
        x_recon, aux_logits = self.decoder(z, sample_indices)
        return x_recon, y_pred, mu, logvar, aux_logits


def load_data(geno_path, pheno_path, csv_skip_first_column=True, allow_truncate=False):
    path = Path(geno_path)
    if not path.is_file():
        raise FileNotFoundError(f"Genotype file not found: {path}")
    if not Path(pheno_path).is_file():
        raise FileNotFoundError(f"Phenotype file not found: {pheno_path}")

    if path.suffix.lower() in {".pkl", ".pickle"}:
        geno_obj = pd.read_pickle(path)
        X = geno_obj.to_numpy() if hasattr(geno_obj, "to_numpy") else np.asarray(geno_obj)
    else:
        df = pd.read_csv(path, sep=None, engine="python")
        if csv_skip_first_column:
            if df.shape[1] < 2:
                raise ValueError("CSV genotype must have ID column + >=1 SNP column.")
            df = df.iloc[:, 1:]
        X = df.to_numpy()

    # Matches the submitted per-line phenotype parsing, but refuses silent truncation.
    y_values = []
    with open(pheno_path, "r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            fields = line.strip().replace(",", " ").replace("\t", " ").split()
            if not fields:
                continue
            try:
                y_values.append(float(fields[0]))
            except ValueError:
                # Original loader skips nonnumeric lines (usually a header).
                continue

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y_values, dtype=np.float32).reshape(-1, 1)
    if X.ndim != 2 or y.ndim != 2:
        raise ValueError("Genotype matrix and phenotype vector must be two-dimensional.")
    if len(X) != len(y):
        msg = (f"Sample count mismatch: genotype={len(X)}, phenotype={len(y)}. "
               "Check that sample IDs and row order match! The original script silently "
               "truncated rows, which can invalidate analyses.")
        if not allow_truncate:
            raise ValueError(msg + " Set CONFIG[allow_truncate]=True only after verifying row alignment.")
        print("WARNING:", msg, "Truncating to shorter length as explicitly requested.")
        n = min(len(X), len(y))
        X, y = X[:n], y[:n]
    if X.shape[1] < 1 or len(X) < 4:
        raise ValueError(f"Unexpected genotype shape: {X.shape}")
    if not np.isfinite(y).all():
        raise ValueError("Phenotype contains NaN/Inf. Align and clean phenotype rows first.")
    if np.isinf(X).any():
        raise ValueError("Genotype contains +/-Inf. Clean genotype file first.")
    return X, y



# ----------------- Dataset-specific readers grounded in related benchmark code -----------------
WHEAT_TRAITS = {
    "tkw": "2000_1_phe_tkw.txt", "testw": "2000_2_phe_testw.txt",
    "length": "2000_3_phe_length.txt", "width": "2000_4_phe_width.txt",
    "hard": "2000_5_phe_Hard.txt", "Prot": "2000_6_phe_Prot.txt",
}
RICE_TRAITS = {t: f"rice299_{t}.csv" for t in ("YLD", "PH", "PnN", "GW", "GL", "LA", "YPP")}
MAIZE_TRAITS = ("PH", "DTA", "KNPE", "KWPE")


def locate_file(data_dir, name):
    """Find exact filename in data/ and optional data/<dataset>/; reject ambiguity."""
    candidates = [x for x in data_dir.rglob("*") if x.is_file() and x.name.lower() == name.lower()]
    if not candidates:
        return None
    if len(candidates) > 1:
        raise ValueError(f"More than one file named {name!r}: {[str(p) for p in candidates]}")
    return candidates[0]


def discover_experiments(data_dir, dataset_filter=None, all_traits=False, trait_filter=None):
    """Identify task files according to the validated loaders in the user's Library.

    Representative default: Wheat2000/tkw, Rice/YLD, Maize1404/PH, Wheat599/Env1.
    Wheat599 requires vmgp_wheat599_X.pkl.csv, which was not in the screenshot.
    """
    allowed = {s.lower() for s in dataset_filter} if dataset_filter else None
    wanted = {s.lower() for s in trait_filter} if trait_filter else None
    def accept(ds, trait):
        return (allowed is None or ds.lower() in allowed) and (wanted is None or trait.lower() in wanted)

    tasks = []
    missing = []
    def add(ds, trait, geno, pheno, kind):
        if not accept(ds, trait):
            return
        gp = locate_file(data_dir, geno)
        pp = locate_file(data_dir, pheno)
        if gp is not None and pp is not None:
            tasks.append({"dataset": ds, "trait": trait, "geno": str(gp),
                          "pheno": str(pp), "kind": kind})
        else:
            missing.append(f"{ds}/{trait}: " + ", ".join(
                [f"genotype {geno}" if gp is None else "", f"phenotype {pheno}" if pp is None else ""]).strip(', '))

    for trait, name in WHEAT_TRAITS.items():
        if all_traits or trait == "tkw" or (wanted and trait.lower() in wanted):
            add("Wheat2000", trait, "2000gene.pkl", name, "wheat2000")
    for trait, name in RICE_TRAITS.items():
        if all_traits or trait == "YLD" or (wanted and trait.lower() in wanted):
            add("Rice", trait, "rice_geno2.txt", name, "rice")
    for trait in MAIZE_TRAITS:
        if all_traits or trait == "PH" or (wanted and trait.lower() in wanted):
            add("Maize1404", trait, "cubic_1404_hmp2plink_maf0.02.bed",
                "trait.txt", "maize_plink")
    for i in range(1, 5):
        trait = f"Env{i}"
        if all_traits or i == 1 or (wanted and trait.lower() in wanted):
            add("Wheat599", trait, "vmgp_wheat599_X.pkl.csv", f"vmgp_wheat{i}.Y", "wheat599")
    if missing:
        print("Missing optional/expected data files:")
        for line in missing: print("  -", line)
    if not tasks:
        raise FileNotFoundError("No complete tasks found under data/. Check your filenames and CONFIG dataset/trait names.")
    for t in tasks: print(f"Task {t['dataset']}/{t['trait']}: {Path(t['geno']).name} + {Path(t['pheno']).name}")
    return tasks


def load_dataset(exp, max_maize_markers=80000):
    """Load data and stable sample identifiers; SNP imputation is fitted inside each CV fold."""
    kind = exp.get("kind", "generic")
    geno, pheno, trait = Path(exp["geno"]), Path(exp["pheno"]), exp["trait"]
    meta = {"Data_Kind": kind}
    sample_ids = None

    if kind == "rice":
        gd = pd.read_csv(geno, sep=None, engine="python")
        pd_ = pd.read_csv(pheno)
        if "Entry" not in gd or "Entry" not in pd_:
            raise ValueError("Rice genotype and phenotype MUST both contain Entry column")
        if trait not in pd_.columns:
            raise ValueError(f"Rice phenotype {pheno.name} missing trait column {trait}")
        if gd["Entry"].duplicated().any() or pd_["Entry"].duplicated().any():
            raise ValueError("Rice Entry IDs are not unique; cannot align one-to-one")
        cols = [c for c in gd.columns if c != "Entry"]
        gd[cols] = gd[cols].apply(pd.to_numeric, errors="coerce")
        merged = pd_[["Entry", trait]].merge(
            gd, how="inner", on="Entry", sort=False, validate="one_to_one"
        )
        merged[trait] = pd.to_numeric(merged[trait], errors="coerce")
        merged = merged.dropna(subset=[trait])
        X = merged[cols].to_numpy(np.float32)
        y = merged[trait].to_numpy(np.float32).reshape(-1, 1)
        sample_ids = merged["Entry"].astype(str).to_numpy()
        meta["Aligned_Samples"] = len(merged)
        meta["Marker_Selection"] = "All SNP columns in rice genotype file; genotype coding retained"

    elif kind == "wheat599":
        # The genotype CSV has no header; its first column is the saved row index.
        gd = pd.read_csv(geno, header=None)
        if gd.shape[1] < 2:
            raise ValueError(f"Wheat599 genotype file must have an index column plus SNPs: {geno}")
        sample_ids_all = gd.iloc[:, 0].astype(str).to_numpy()
        X_all = gd.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)

        # Parse the first numeric field line by line so a headerless .Y file does not
        # lose its first observation through pandas' default header inference.
        y_values = []
        with pheno.open("r", encoding="utf-8-sig") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                fields = line.replace(",", " ").replace("\t", " ").split()
                try:
                    y_values.append(float(fields[0]))
                except (ValueError, IndexError):
                    continue
        y_all = np.asarray(y_values, dtype=np.float32).reshape(-1, 1)
        if len(X_all) != len(y_all):
            raise ValueError(
                f"Wheat599 sample mismatch X={len(X_all)} y={len(y_all)}. "
                "The loader assumes phenotype rows follow genotype row order; verify both files."
            )
        good = np.isfinite(y_all[:, 0])
        X = X_all[good]
        y = y_all[good]
        sample_ids = sample_ids_all[good]
        meta["Marker_Selection"] = "All genotype columns except saved row-index column"
        meta["Sample_ID_Source"] = (
            "First genotype column (saved row index); phenotype aligned by row order and length, "
            "not by an independent phenotype ID column"
        )
        meta["Aligned_Samples"] = int(len(y))

    elif kind == "wheat2000":
        X0 = pd.read_pickle(geno)
        X = np.asarray(X0.to_numpy() if hasattr(X0, "to_numpy") else X0, dtype=np.float32)
        y_vals = []
        with pheno.open(encoding="utf-8-sig") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    raise ValueError(f"Blank phenotype row in {pheno}; row order would be broken")
                try:
                    y_vals.append(float(line.split()[0].replace(",", "")))
                except ValueError:
                    continue
        y = np.asarray(y_vals, dtype=np.float32).reshape(-1, 1)
        if len(X) != len(y):
            raise ValueError(f"Wheat2000 sample mismatch X={len(X)} y={len(y)}; verify row order")
        if not np.isfinite(y).all():
            raise ValueError("Wheat2000 phenotype NaN/Inf")
        sample_ids = np.asarray([f"Wheat2000_row_{i+1:05d}" for i in range(len(X))], dtype=str)
        meta["Marker_Selection"] = "All SNPs in 2000gene.pkl, row-order phenotype"
        meta["Sample_ID_Source"] = "Synthetic row identifier; original IDs unavailable in this loader"

    elif kind == "maize_plink":
        prefix = geno.with_suffix("")
        bed, bim, fam = [Path(str(prefix) + ext) for ext in (".bed", ".bim", ".fam")]
        for f in (bed, bim, fam):
            if not f.is_file():
                raise FileNotFoundError(f)
        n_samples = sum(1 for line in fam.open("rb") if line.strip())
        n_variants = sum(1 for line in bim.open("rb") if line.strip())
        with bed.open("rb") as fh:
            header = fh.read(3)
        if header != bytes((0x6c, 0x1b, 0x01)):
            raise ValueError(f"PLINK BED header not SNP-major: {header.hex()}")
        expected = 3 + n_variants * ((n_samples + 3) // 4)
        if bed.stat().st_size < expected:
            raise ValueError(
                f"PLINK BED truncated: expected {expected:,} bytes, found {bed.stat().st_size:,}"
            )
        try:
            from pandas_plink import read_plink1_bin
        except ImportError as exc:
            raise ImportError("Maize1404 requires pandas-plink: pip install pandas-plink") from exc
        G = read_plink1_bin(str(bed), str(bim), str(fam), verbose=False)
        ids = np.asarray(G.sample.values).astype(str)
        total = int(G.variant.shape[0])
        if max_maize_markers < 1:
            raise ValueError("max_maize_markers must be >=1")
        if total > max_maize_markers:
            selected = np.unique(np.linspace(0, total - 1, max_maize_markers, dtype=np.int64))
            G = G.isel(variant=selected)
        else:
            selected = np.arange(total, dtype=np.int64)
        X0 = np.asarray(G.values, dtype=np.float32)
        if X0.shape[0] != len(ids):
            raise ValueError(f"Unexpected PLINK orientation {X0.shape} vs IDs={len(ids)}")
        X0[X0 == -1] = np.nan
        traits = pd.read_csv(pheno, sep="\t", na_values=["NA", "NaN", "nan", ""])
        if "<Trait>" not in traits.columns:
            raise ValueError("Maize trait.txt must contain the <Trait> sample-ID column")
        if trait not in traits.columns:
            raise ValueError(f"Trait {trait!r} not found in maize trait.txt: {traits.columns.tolist()}")
        traits["<Trait>"] = traits["<Trait>"].astype(str).str.strip()
        if traits["<Trait>"].duplicated().any():
            raise ValueError("Repeated maize phenotype ID; cannot align one-to-one")
        traits[trait] = pd.to_numeric(traits[trait], errors="coerce")
        fam_index = pd.DataFrame({"IID": ids, "PLINK_Row": np.arange(len(ids), dtype=np.int64)})
        joined = fam_index.merge(
            traits[["<Trait>", trait]], left_on="IID", right_on="<Trait>",
            how="inner", sort=False, validate="one_to_one"
        )
        joined = joined.dropna(subset=[trait]).reset_index(drop=True)
        if joined.empty:
            raise ValueError(f"No maize samples aligned for {trait}")
        rowidx = joined["PLINK_Row"].to_numpy(dtype=int)
        X = X0[rowidx].copy()
        y = joined[trait].to_numpy(np.float32).reshape(-1, 1)
        sample_ids = joined["IID"].astype(str).to_numpy()
        meta.update({
            "Raw_SNPs": total,
            "Selected_SNPs": len(selected),
            "Marker_Selection": "Evenly spaced variant indices, not physical-bp or LD pruning",
            "Sample_ID_Source": "PLINK IID matched to phenotype <Trait> column",
        })
        del G, X0
        gc.collect()

    else:
        X, y = load_data(geno, pheno)
        sample_ids = np.asarray([f"{exp['dataset']}_row_{i+1:05d}" for i in range(len(X))], dtype=str)
        meta["Marker_Selection"] = "generic loader"
        meta["Sample_ID_Source"] = "Synthetic row identifier"

    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.float32)
    sample_ids = np.asarray(sample_ids, dtype=str)
    if X.ndim != 2 or y.shape != (X.shape[0], 1):
        raise ValueError(f"Invalid dataset shapes: X={X.shape}, y={y.shape}")
    if len(sample_ids) != len(X):
        raise ValueError(f"Sample ID count {len(sample_ids)} does not match genotype count {len(X)}")
    if np.isinf(X).any() or not np.isfinite(y).all():
        raise ValueError("Inf in genotype or missing/Inf phenotype")
    if pd.Series(sample_ids).duplicated().any():
        meta["Warning_Duplicate_Sample_IDs"] = True
    print(
        f"Loaded {exp['dataset']}/{trait}: n={len(X)}, D={X.shape[1]}, "
        f"missing SNP calls={np.isnan(X).sum():,}"
    )
    return X, y, meta, sample_ids


# ------------------------ GPU-resident mini-batch execution --------------------------
def to_resident_tensors(xtr, ytr, xte, yte, device):
    """One host-to-GPU transfer for train/test partitions per fold."""
    def tensor(arr):
        return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.float32), device=device)
    return tensor(xtr), tensor(ytr), tensor(xte), tensor(yte)


def batch_slices(X,y,batch_size,shuffle,device):
    n=X.shape[0]
    idx=torch.randperm(n,device=device) if shuffle else torch.arange(n,device=device)
    if shuffle and n%batch_size==1:
        idx=idx[:-1] # BatchNorm cannot train on batch of one
    for offset in range(0,len(idx),batch_size):
        sub=idx[offset:offset+batch_size]
        yield X[sub],y[sub]


def train_epoch_resident(model,loss_fn,X,y,optimizer,scheduler,batch_size,device):
    model.train()
    for bx,by in batch_slices(X,y,batch_size,True,device):
        optimizer.zero_grad(set_to_none=True)
        xr,yp,mu,lv,_=model(bx)
        loss=loss_fn(xr,bx,yp,by,mu,lv)
        # Avoid per-batch GPU synchronization. Check finite val loss per epoch.
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.)
        optimizer.step(); scheduler.step()


@torch.inference_mode()
def evaluate_resident(model,loss_fn,X,y,batch_size,metrics=False):
    model.eval()
    total=torch.zeros((),device=X.device)
    pred=[]; target=[]
    n_batches=0
    for bx,by in batch_slices(X,y,batch_size,False,X.device):
        xr,yp,mu,lv,_=model(bx)
        total+=loss_fn(xr,bx,yp,by,mu,lv)
        n_batches+=1
        if metrics:
            pred.append(yp.detach().flatten()); target.append(by.flatten())
    mean_loss=(total/n_batches).item()
    if not metrics:
        return mean_loss
    p=torch.cat(pred); t=torch.cat(target)
    # Pearson invariant to affine transform with positive scaling.
    pc=p-p.mean(); tc=t-t.mean()
    div=(pc.square().sum()*tc.square().sum()).sqrt()
    pearson=(pc*tc).sum()/div.clamp_min(1e-12)
    ss_err=(p-t).square().sum(); ss_tot=tc.square().sum()
    r2=1-ss_err/ss_tot.clamp_min(1e-12)
    return mean_loss,float(pearson.item()),float(r2.item())


@torch.inference_mode()
def chunk_weight_diagnostics_resident(model,X,batch_size,export_path=None):
    encoder=model.snp_performer
    if not encoder.adaptive_weighting:return np.nan,np.nan
    cnt=0; ssum=0.; esum=0.; wsum=None
    for pos in range(0,X.shape[0],batch_size):
        w=encoder.get_chunk_weights(X[pos:pos+batch_size]).squeeze(-1).float()
        probs=w/encoder.num_chunks
        ssum+=w.std(dim=1,unbiased=False).sum().item()
        ent=-(probs*probs.clamp_min(1e-12).log()).sum(dim=1)
        if encoder.num_chunks>1: ent/=math.log(encoder.num_chunks)
        esum+=ent.sum().item(); cnt+=len(w)
        if export_path is not None:
            mean=w.sum(dim=0).detach().cpu().numpy().astype(np.float64)
            wsum=mean if wsum is None else wsum+mean
    if export_path is not None:
        C,D,N=encoder.chunk_size,encoder.snp_dim,encoder.num_chunks
        result=pd.DataFrame({"Chunk_Index_1Based":np.arange(1,N+1),
                             "SNP_Start_1Based":np.arange(N)*C+1,
                             "SNP_End_1Based":np.minimum((np.arange(N)+1)*C,D),
                             "Mean_Weight":wsum/cnt})
        export_path.parent.mkdir(parents=True,exist_ok=True)
        result.to_csv(export_path,index=False,encoding="utf-8-sig")
    return ssum/cnt,esum/cnt


def fit_imputer(X_train):
    try:
        return SimpleImputer(strategy="most_frequent", keep_empty_features=True).fit(X_train)
    except TypeError:
        # For older scikit-learn versions, empty SNP columns are an explicit error.
        if np.isnan(X_train).all(axis=0).any():
            raise ValueError("All-missing SNPs exist; update scikit-learn or remove these markers.")
        return SimpleImputer(strategy="most_frequent").fit(X_train)


def prepared_fold(X, y, outer_indices):
    """Train-only preprocessing, NO inner validation split and NO leakage.

    Outer KFold: train ~90%, held-out test ~10%.
    """
    train_idx, test_idx = outer_indices
    if len(train_idx) < 2 or len(test_idx) < 2:
        raise ValueError("Too few samples in training or test partition.")
    imputer = fit_imputer(X[train_idx])
    X_train = imputer.transform(X[train_idx])
    X_test = imputer.transform(X[test_idx])
    if X_train.shape[1] != X.shape[1]:
        raise ValueError("Imputer unexpectedly changed SNP dimension.")
    sx = MinMaxScaler(feature_range=(-1, 1)).fit(X_train)
    sy = StandardScaler().fit(y[train_idx])
    return (
        sx.transform(X_train).astype(np.float32),
        sy.transform(y[train_idx]).astype(np.float32),
        sx.transform(X_test).astype(np.float32),
        sy.transform(y[test_idx]).astype(np.float32),
        train_idx, test_idx, sy,
    )


def config_signature(args, experiment, X, y, configs):
    params = {
        "code_version": "ascm-wheat599-oof-metrics-paired-ci-v4",
        "data_kind": experiment.get("kind", "generic"),
        "max_maize_markers": args.max_maize_markers,
        "geno_path": str(Path(experiment["geno"]).resolve()),
        "pheno_path": str(Path(experiment["pheno"]).resolve()),
        "genotype_mtime_ns": Path(experiment["geno"]).stat().st_mtime_ns,
        "phenotype_mtime_ns": Path(experiment["pheno"]).stat().st_mtime_ns,
        "shape": [*X.shape, *y.shape],
        "design": args.design, "configs": configs,
        "folds": args.folds, "seed": args.seed,
        "batch_size": args.batch_size,
        "max_epochs": args.max_epochs, "early_stopping": False,
        "validation_split": False, "test_model": "final_epoch",
        "dropout": args.dropout, "lr": args.lr, "max_lr": args.max_lr,
        "weight_decay": args.weight_decay, "latent_dim": args.latent_dim,
        "performer_dim": args.performer_dim,
        "weight_hidden": args.weight_hidden,
        "weight_temperature": args.weight_temperature,
        "pred_weight": args.pred_weight,
        "recon_weight": args.recon_weight,
        "kl_weight": args.kl_weight,
        "genotype_first_col_is_snp": args.genotype_first_col_is_snp,
        "allow_truncate": args.allow_truncate,
        "train_only_preprocessing": True,
    }
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]


def csv_write_atomic(df, target):
    temp = target.with_name(target.stem + ".tmp.csv")
    df.to_csv(temp, index=False, encoding="utf-8-sig")
    os.replace(temp, target)


REGRESSION_METRICS = [
    "Pearson", "R2", "RMSE", "MAE", "Bias", "AbsBias", "Spearman",
    "Selection_Accuracy_Top10_Higher", "Selection_Accuracy_Top20_Higher",
    "Selection_Accuracy_Top10_Lower", "Selection_Accuracy_Top20_Lower",
]
PAIRWISE_METRICS = [
    "Pearson", "RMSE", "MAE", "AbsBias", "Spearman",
    "Selection_Accuracy_Top10_Higher", "Selection_Accuracy_Top20_Higher",
    "Selection_Accuracy_Top10_Lower", "Selection_Accuracy_Top20_Lower",
]


def predict_resident(model, X, batch_size):
    """Return predictions in the currently scaled phenotype space."""
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            _, y_pred, _, _, _ = model(X[start:start + batch_size])
            outputs.append(y_pred.detach().reshape(-1).cpu().numpy())
    return np.concatenate(outputs) if outputs else np.asarray([], dtype=float)


def compute_regression_metrics(y_true, y_pred):
    """Metrics are calculated on the original phenotype scale."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("y_true and y_pred must have the same non-zero length")
    residual = y_pred - y_true
    centered_true = y_true - np.mean(y_true)
    centered_pred = y_pred - np.mean(y_pred)
    denom = np.sqrt(np.sum(centered_true ** 2) * np.sum(centered_pred ** 2))
    pearson = float(np.sum(centered_true * centered_pred) / denom) if denom > 0 else np.nan
    ss_tot = float(np.sum(centered_true ** 2))
    r2 = float(1.0 - np.sum(residual ** 2) / ss_tot) if ss_tot > 0 else np.nan
    try:
        spear = float(spearmanr(y_true, y_pred).statistic)
    except AttributeError:
        spear = float(spearmanr(y_true, y_pred)[0])
    metrics = {
        "Pearson": pearson,
        "R2": r2,
        "RMSE": float(np.sqrt(np.mean(residual ** 2))),
        "MAE": float(np.mean(np.abs(residual))),
        "Bias": float(np.mean(residual)),  # positive = overprediction
        "AbsBias": float(abs(np.mean(residual))),
        "Spearman": spear,
    }

    # Top-k selection overlap is exported for both directions because the
    # breeding objective (higher, lower, or an optimum range) was not supplied.
    n = len(y_true)
    for direction in ("Higher", "Lower"):
        if direction == "Higher":
            true_order = np.argsort(-y_true, kind="mergesort")
            pred_order = np.argsort(-y_pred, kind="mergesort")
        else:
            true_order = np.argsort(y_true, kind="mergesort")
            pred_order = np.argsort(y_pred, kind="mergesort")
        for pct, label in ((0.10, "Top10"), (0.20, "Top20")):
            k = max(1, int(np.ceil(n * pct)))
            true_selected = set(true_order[:k].tolist())
            pred_selected = set(pred_order[:k].tolist())
            overlap = len(true_selected.intersection(pred_selected))
            metrics[f"Selection_Accuracy_{label}_{direction}"] = float(overlap / k)
    return metrics


def _mean_sd_ci(values, confidence=0.95):
    """Student-t interval over fold-level values; descriptive, not independent-replicate inference."""
    vals = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return np.nan, np.nan, np.nan, np.nan
    mean = float(np.mean(vals))
    if len(vals) < 2:
        return mean, np.nan, np.nan, np.nan
    sd = float(np.std(vals, ddof=1))
    critical = float(student_t.ppf((1.0 + confidence) / 2.0, df=len(vals) - 1))
    half = critical * sd / np.sqrt(len(vals))
    return mean, sd, float(mean - half), float(mean + half)


def make_summary(folds_df, experiment):
    rows = []
    for (variant, C), g in folds_df.groupby(["Variant", "Chunk_Size_C"], sort=False):
        row = {
            "Dataset": experiment["dataset"], "Trait": experiment["trait"],
            "Variant": variant, "Chunk_Size_C": int(C), "Completed_Folds": int(g["Fold"].nunique()),
            "Adaptive_Weighting": VARIANTS[variant][0],
            "Learnable_Positional_Encoding": VARIANTS[variant][1],
        }
        cols = list(dict.fromkeys(
            REGRESSION_METRICS + [
                "Train_Pearson", "Train_R2", "Training_Time_s", "Epoch_Time_mean_s",
                "Peak_GPU_Memory_MB", "Chunk_Weight_Std", "Chunk_Weight_Entropy",
            ]
        ))
        for col in cols:
            if col not in g.columns:
                continue
            mean, sd, lo, hi = _mean_sd_ci(g[col])
            if col in ("Pearson", "Spearman"):
                lo = max(-1.0, lo) if np.isfinite(lo) else lo
                hi = min(1.0, hi) if np.isfinite(hi) else hi
            elif col.startswith("Selection_Accuracy_"):
                lo = max(0.0, lo) if np.isfinite(lo) else lo
                hi = min(1.0, hi) if np.isfinite(hi) else hi
            row[col + "_mean"] = mean
            row[col + "_std"] = sd
            if col in REGRESSION_METRICS:
                row[col + "_CI95_lower"] = lo
                row[col + "_CI95_upper"] = hi
        for col in ("SNP_Dimension_D", "Num_Chunks_N", "Padding_P",
                    "Total_Params_M", "Trainable_Params_M"):
            row[col] = g.iloc[0][col]
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["Variant", "Chunk_Size_C"])


def make_oof_metrics(predictions_df):
    """Pooled out-of-fold metrics over all held-out samples for each model variant."""
    if predictions_df.empty:
        return pd.DataFrame()
    rows = []
    for (dataset, trait, variant, chunk_size), g in predictions_df.groupby(
        ["Dataset", "Trait", "Variant", "Chunk_Size_C"], sort=False
    ):
        row = {
            "Dataset": dataset, "Trait": trait, "Variant": variant,
            "Chunk_Size_C": int(chunk_size), "N_OOF": int(len(g)),
        }
        row.update(compute_regression_metrics(g["Observed"].to_numpy(), g["Predicted"].to_numpy()))
        rows.append(row)
    return pd.DataFrame(rows)


def _holm_adjust(p_values):
    """Holm-Bonferroni adjusted p-values, preserving original order."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p), np.nan, dtype=float)
    valid = np.where(np.isfinite(p))[0]
    if len(valid) == 0:
        return adjusted
    order = valid[np.argsort(p[valid])]
    m = len(order)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def make_paired_comparisons(folds_df, expected_folds=10):
    """Paired fold-level Wilcoxon tests between ASCM variants; Holm correction per task/metric."""
    if folds_df.empty:
        return pd.DataFrame()
    rows = []
    group_cols = ["Dataset", "Trait", "Chunk_Size_C"]
    for keys, task_df in folds_df.groupby(group_cols, sort=False):
        dataset, trait, chunk_size = keys
        variants = [v for v in VARIANTS if v in set(task_df["Variant"])]
        for metric in PAIRWISE_METRICS:
            if metric not in task_df.columns:
                continue
            for i, variant_a in enumerate(variants):
                for variant_b in variants[i + 1:]:
                    a = task_df.loc[task_df["Variant"] == variant_a, ["Fold", metric]].rename(
                        columns={metric: "A"}
                    )
                    b = task_df.loc[task_df["Variant"] == variant_b, ["Fold", metric]].rename(
                        columns={metric: "B"}
                    )
                    pair = a.merge(b, on="Fold", how="inner").dropna()
                    # Only test complete paired 10-fold results.
                    if len(pair) != expected_folds:
                        continue
                    av = pair["A"].to_numpy(dtype=float)
                    bv = pair["B"].to_numpy(dtype=float)
                    diff = av - bv
                    mean_diff, sd_diff, ci_lo, ci_hi = _mean_sd_ci(diff)
                    try:
                        wilcoxon_result = wilcoxon(
                            av, bv, alternative="two-sided", zero_method="wilcox"
                        )
                        p_raw = float(
                            wilcoxon_result.pvalue if hasattr(wilcoxon_result, "pvalue")
                            else wilcoxon_result[1]
                        )
                    except (ValueError, FloatingPointError):
                        p_raw = 1.0 if np.allclose(diff, 0.0) else np.nan
                    rows.append({
                        "Dataset": dataset, "Trait": trait, "Chunk_Size_C": int(chunk_size),
                        "Metric": metric, "Variant_A": variant_a, "Variant_B": variant_b,
                        "N_Paired_Folds": int(len(pair)),
                        "Mean_Difference_A_minus_B": mean_diff,
                        "Difference_CI95_lower": ci_lo, "Difference_CI95_upper": ci_hi,
                        "Wilcoxon_p_raw": p_raw,
                    })
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["Wilcoxon_p_Holm"] = np.nan
    family = ["Dataset", "Trait", "Chunk_Size_C", "Metric"]
    for _, idx in result.groupby(family, sort=False).groups.items():
        result.loc[idx, "Wilcoxon_p_Holm"] = _holm_adjust(result.loc[idx, "Wilcoxon_p_raw"].to_numpy())
    result["Inference_Note"] = (
        "Fold-level paired test; folds share training data, so interpret as exploratory/descriptive. "
        "Repeated CV or an independent test set is needed for stronger inferential claims."
    )
    return result


def draw_plot(summary, out_path):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; CSV files were saved, skipping figure.")
        return
    if summary.empty:
        return
    fig, ax = plt.subplots(figsize=(8.0, 4.9))
    for variant, g in summary.groupby("Variant", sort=False):
        g = g.sort_values("Chunk_Size_C")
        x = g["Chunk_Size_C"].to_numpy(dtype=int)
        y = g["Pearson_mean"].to_numpy(dtype=float)
        err = g["Pearson_std"].fillna(0).to_numpy(dtype=float)
        ax.errorbar(x, y, yerr=err, fmt="o-", capsize=4, label=variant)
    ax.set_xscale("log", base=2)
    x = sorted(summary["Chunk_Size_C"].unique())
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(v)) for v in x])
    ax.set_xlabel("SNP chunk size C (number of markers per chunk)")
    ax.set_ylabel("Test Pearson r (mean +/- SD over folds)")
    ax.set_title(f"{summary.iloc[0]['Dataset']} / {summary.iloc[0]['Trait']}")
    ax.grid(alpha=0.20)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_ablation_plot(summary, out_path, ablation_c):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    subset = summary[summary["Chunk_Size_C"] == ablation_c].copy()
    if subset.empty:
        return
    order = [mode for mode in VARIANTS if mode in set(subset["Variant"])]
    subset = subset.set_index("Variant").loc[order]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.bar(order, subset["Pearson_mean"], yerr=subset["Pearson_std"].fillna(0),
           capsize=4)
    ax.set_ylabel("Test Pearson r (mean +/- SD over folds)")
    ax.set_xlabel(f"ASCM variant at C={ablation_c}")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_combined_plot(summary, out_path):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if summary.empty:
        return
    # For readability, only show sensitivity curves, not extra ablation points.
    subset = summary[summary["Variant"].isin(("original", "adaptive_pos"))]
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    for (dataset, trait, variant), g in subset.groupby(
            ["Dataset", "Trait", "Variant"], sort=False):
        g = g.sort_values("Chunk_Size_C")
        ax.errorbar(g["Chunk_Size_C"], g["Pearson_mean"],
                    yerr=g["Pearson_std"].fillna(0), marker="o", capsize=3,
                    label=f"{dataset}/{trait}: {variant}")
    ax.set_xscale("log", base=2)
    ticks = sorted(subset["Chunk_Size_C"].unique())
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(v) for v in ticks])
    ax.set_xlabel("SNP chunk size C (markers)")
    ax.set_ylabel("Test Pearson r (mean +/- SD across folds)")
    ax.grid(alpha=0.20)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def get_weight_diagnostics(model, loader, device, export_path=None):
    """Evaluate learned chunk weights on held-out fold, not training samples.

    Exported weights are average chunk importances in that fold, NOT SNP causal
    effect estimates. Chunk indices are genomic INPUT COLUMN order (not bp).
    """
    encoder = model.snp_performer
    if not encoder.adaptive_weighting:
        return np.nan, np.nan
    model.eval()
    total_n, std_sum, entropy_sum = 0, 0.0, 0.0
    weight_sum = None
    for bx, _ in loader:
        w = encoder.get_chunk_weights(bx.to(device)).squeeze(-1).float()
        n = w.shape[0]
        probs = w / encoder.num_chunks
        std_sum += float(w.std(dim=1, unbiased=False).sum().cpu())
        h = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)
        if encoder.num_chunks > 1:
            h = h / math.log(encoder.num_chunks)
        entropy_sum += float(h.sum().cpu())
        total_n += n
        if export_path is not None:
            chunk_sum = w.sum(dim=0).cpu().numpy().astype(np.float64)
            weight_sum = chunk_sum if weight_sum is None else weight_sum + chunk_sum
    if export_path is not None:
        c, D, N = encoder.chunk_size, encoder.snp_dim, encoder.num_chunks
        means = weight_sum / total_n
        importance = pd.DataFrame({
            "Chunk_Index_1Based": np.arange(1, N + 1),
            "SNP_Start_1Based": np.arange(N) * c + 1,
            "SNP_End_1Based": np.minimum((np.arange(N) + 1) * c, D),
            "Mean_Weight": means,
        })
        export_path.parent.mkdir(parents=True, exist_ok=True)
        importance.to_csv(export_path, index=False, encoding="utf-8-sig")
    return std_sum / total_n, entropy_sum / total_n


def run_experiment(args, exp):
    dataset, trait = exp["dataset"], exp["trait"]
    print(f"\n{'=' * 76}\nDATASET={dataset} | TRAIT={trait}\n{'=' * 76}", flush=True)
    X, y, data_meta, sample_ids = load_dataset(exp, max_maize_markers=args.max_maize_markers)
    sample_ids = np.asarray(sample_ids, dtype=str)
    configs = make_config_grid(args)
    n, D = X.shape
    if n < args.folds * 3:
        raise ValueError(f"Only {n} samples: not enough for {args.folds}-fold cross-validation.")
    print(f"Samples: {n} | SNP dimension: {D:,} | configurations: {len(configs)}")
    print("Selection metrics will be reported for both higher-is-better and lower-is-better directions.")
    print("Wheat599 validation protocol: independent random 10-fold CV per Env task; "
          "no genotype grouping or cross-environment validation in this run.")

    shortcut_gib = D * 4096 * 16 / (1024 ** 3)
    if shortcut_gib > 1.0:
        print(f"WARNING: Original Shortcut first FC requires ~{shortcut_gib:.2f} GiB "
              "for fp32 params+grads+AdamW states alone (excluding activations).")

    output = Path(args.out_dir) / f"{safe_name(dataset)}_{safe_name(trait)}"
    output.mkdir(parents=True, exist_ok=True)
    fold_path = output / "fold_results.csv"
    summary_path = output / "summary.csv"
    pred_path = output / "oof_predictions.csv"
    manifest_path = output / "split_manifest.csv"
    oof_metrics_path = output / "oof_metrics.csv"
    paired_path = output / "paired_comparisons.csv"
    signature = config_signature(args, exp, X, y, configs)

    metadata = {
        "Dataset": dataset, "Trait": trait, "SNP_Dimension": D,
        "Sample_Count": n, "Chunk_Sizes": args.chunk_sizes, "Folds": args.folds,
        "Design": args.design, "Configurations": configs,
        "Signature": signature, "Genotype_Path": str(exp["geno"]),
        "Phenotype_Path": str(exp["pheno"]), "Data_Metadata": data_meta,
        "Note": (
            "Train-only genotype imputation and X/Y scaling within each outer training fold. "
            "No inner validation split, no early stopping; the final epoch model is evaluated. "
            "Predictions are inverse-transformed to the original phenotype scale. "
            "Top-k selection overlap is reported for both higher- and lower-is-better directions. "
            "95% t intervals summarize fold-level variability and are descriptive because folds share training data. "
            "Paired Wilcoxon tests compare ASCM variants at the fold level, with Holm correction within each "
            "task/chunk-size/metric family; treat them as exploratory."
        ),
        "Early_Stopping": False, "Model_Selection": "final_epoch",
        "Epochs_Per_Fold": args.max_epochs,
        "Loss_Weights": {
            "PRED": args.pred_weight, "RECON": args.recon_weight, "KL": args.kl_weight
        },
        "Optimizer": "AdamW + OneCycleLR",
        "Learning_Rate_Max": args.max_lr, "Weight_Decay": args.weight_decay,
        "Batch_Size": args.batch_size,
        "Selection_Directions": ["Higher", "Lower"],
        "Selection_Metric_Definition": (
            "For each held-out fold, select ceil(10% or 20% of samples) by predicted phenotype and compare "
            "with the same-sized set selected by observed phenotype; accuracy is overlap_count/k."
        ),
        "Cross_Environment_Validation": "Deferred; Env1-Env4 are independently modeled tasks in this run.",
    }
    (output / "settings.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if args.resume and fold_path.exists():
        folds_df = pd.read_csv(fold_path)
        sigs = set(folds_df["Config_ID"].astype(str)) if "Config_ID" in folds_df.columns else set()
        if sigs != {signature}:
            raise ValueError(
                f"Found incompatible fold_results.csv in {output}. "
                "Change CONFIG[out_dir] or remove old results. Never combine different configurations."
            )
        rows = folds_df.to_dict("records")
        if not pred_path.exists():
            raise ValueError(
                f"{fold_path} exists but {pred_path} is missing. "
                "Do not resume an old result set without per-sample predictions; use a new out_dir."
            )
        predictions_df = pd.read_csv(pred_path)
        if not predictions_df.empty and set(predictions_df["Config_ID"].astype(str)) != {signature}:
            raise ValueError("Prediction file contains a different configuration signature.")
        if not predictions_df.empty:
            predictions_df["Sample_ID"] = predictions_df["Sample_ID"].astype(str)
    else:
        if fold_path.exists() or pred_path.exists():
            raise FileExistsError(
                f"Existing results found in {output}. Set CONFIG[resume]=True for the same configuration "
                "or choose a new out_dir."
            )
        rows = []
        predictions_df = pd.DataFrame()

    done = {(str(r["Variant"]), int(r["Chunk_Size_C"]), int(r["Fold"])) for r in rows}
    cv_splits = list(KFold(n_splits=args.folds, shuffle=True, random_state=args.seed).split(X))

    # Export shared held-out fold assignments to audit whether later models use the same test samples.
    manifest_rows = []
    for fold_num, (_, test_idx) in enumerate(cv_splits, 1):
        for idx in test_idx:
            manifest_rows.append({
                "Dataset": dataset, "Trait": trait, "Sample_Index": int(idx),
                "Sample_ID": str(sample_ids[idx]), "Test_Fold": int(fold_num),
            })
    manifest_df = pd.DataFrame(manifest_rows)
    if manifest_path.exists() and args.resume:
        old_manifest = pd.read_csv(manifest_path, dtype={"Sample_ID": str})
        cols = ["Dataset", "Trait", "Sample_Index", "Sample_ID", "Test_Fold"]
        old_manifest = old_manifest[cols].sort_values(["Test_Fold", "Sample_Index"]).reset_index(drop=True)
        check_manifest = manifest_df[cols].sort_values(["Test_Fold", "Sample_Index"]).reset_index(drop=True)
        if not old_manifest.equals(check_manifest):
            raise ValueError("Existing split_manifest.csv does not match current sample/fold assignments.")
    else:
        csv_write_atomic(manifest_df, manifest_path)

    for variant, C, fold_num in done:
        if predictions_df.empty:
            raise ValueError("Completed fold records exist but out-of-fold predictions are empty.")
        mask = (
            (predictions_df["Variant"].astype(str) == variant)
            & (pd.to_numeric(predictions_df["Chunk_Size_C"], errors="coerce") == C)
            & (pd.to_numeric(predictions_df["Fold"], errors="coerce") == fold_num)
        )
        expected_n = len(cv_splits[fold_num - 1][1])
        if int(mask.sum()) != expected_n:
            raise ValueError(
                f"Fold {variant}/C{C}/Fold{fold_num} is marked complete but has "
                f"{int(mask.sum())}/{expected_n} prediction rows. Use a fresh output directory."
            )

    device = torch.device(args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu"))
    print("Device:", device)

    for variant, C in configs:
        use_weights, use_pos = VARIANTS[variant]
        P, N = (-D) % C, (D + (-D) % C) // C
        print(f"\nVariant={variant} | C={C} | N={N} | Padding={P}", flush=True)
        for fold_num, outer_idx in enumerate(cv_splits, 1):
            if (variant, C, fold_num) in done:
                print(f"  fold {fold_num}/{args.folds}: already complete; skip")
                continue
            fold_seed = args.seed + fold_num
            seed_everything(fold_seed)
            xtr, ytr, xte, yte, tri, ti, y_scaler = prepared_fold(X, y, outer_idx)
            assert not (set(tri) & set(ti)), "Train/test overlap"
            Xtr, Ytr, Xte, Yte = to_resident_tensors(xtr, ytr, xte, yte, device)

            steps_per_epoch = len(Xtr) // args.batch_size + int(len(Xtr) % args.batch_size > 1)
            if steps_per_epoch < 1:
                raise ValueError("Training fold too small for BatchNorm with this batch size")
            model = EnhancedGeneticModel(
                snp_dim=D, chunk_size=C, latent_dim=args.latent_dim,
                performer_dim=args.performer_dim, dropout=args.dropout,
                adaptive_weighting=use_weights, learnable_position=use_pos,
                weight_hidden=args.weight_hidden, weight_temperature=args.weight_temperature
            ).to(device)
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=args.lr, weight_decay=args.weight_decay
            )
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=args.max_lr, steps_per_epoch=steps_per_epoch,
                epochs=args.max_epochs
            )
            loss_fn = GeneticAwareLoss(args.pred_weight, args.recon_weight, args.kl_weight)
            epoch_times = []
            fold_start = time.perf_counter()
            iterator = tqdm(
                range(1, args.max_epochs + 1),
                desc=f"{variant} C={C} Fold={fold_num}", leave=False,
                disable=args.no_progress,
            )
            for epoch in iterator:
                epoch_start = time.perf_counter()
                train_epoch_resident(
                    model, loss_fn, Xtr, Ytr, optimizer, scheduler, args.batch_size, device
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                epoch_times.append(time.perf_counter() - epoch_start)
                if (epoch == 1 or epoch % args.epoch_log_interval == 0
                        or epoch == args.max_epochs):
                    print(
                        f"  [{variant} C={C} fold={fold_num}/{args.folds}] "
                        f"epoch {epoch}/{args.max_epochs} completed",
                        flush=True,
                    )

            _, train_r, train_r2 = evaluate_resident(
                model, loss_fn, Xtr, Ytr, args.batch_size, metrics=True
            )
            test_loss = evaluate_resident(model, loss_fn, Xte, Yte, args.batch_size, metrics=False)
            pred_scaled = predict_resident(model, Xte, args.batch_size)
            y_pred = y_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).reshape(-1)
            y_true = y[ti].reshape(-1).astype(np.float64)
            test_metrics = compute_regression_metrics(y_true, y_pred)
            test_r = test_metrics["Pearson"]
            test_r2 = test_metrics["R2"]

            importance_path = (
                output / "chunk_importance" / f"{variant}_C{C}_Fold{fold_num}.csv"
                if args.export_chunk_weights and use_weights else None
            )
            weight_std, weight_entropy = chunk_weight_diagnostics_resident(
                model, Xte, args.batch_size, export_path=importance_path
            )
            if args.keep_checkpoints:
                checkpoint_dir = output / "checkpoints"
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    model.state_dict(),
                    checkpoint_dir / f"{variant}_C{C}_Fold{fold_num}_FinalEpoch.pth",
                )
            flush_gpu(device)
            training_time = time.perf_counter() - fold_start
            peak_mb = (
                torch.cuda.max_memory_allocated(device) / 1024**2
                if device.type == "cuda" else np.nan
            )

            rec = {
                "Config_ID": signature, "Dataset": dataset, "Trait": trait,
                "Fold": fold_num, "Variant": variant, "Adaptive_Weighting": use_weights,
                "Learnable_Positional_Encoding": use_pos,
                "Chunk_Size_C": C, "SNP_Dimension_D": D,
                "Num_Chunks_N": N, "Padding_P": P,
                "Train_N": len(tri), "Test_N": len(ti),
                "Pearson": test_r, "R2": test_r2, "Test_Loss": test_loss,
                "Train_Pearson": train_r, "Train_R2": train_r2,
                "Chunk_Weight_Std": weight_std, "Chunk_Weight_Entropy": weight_entropy,
                **test_metrics,
                "Model_Epoch": args.max_epochs, "Early_Stopped": False,
                "Epochs_Run": len(epoch_times), "Epoch_Time_mean_s": np.mean(epoch_times),
                "Training_Time_s": training_time, "Peak_GPU_Memory_MB": peak_mb,
                "Total_Params_M": total_params / 1e6,
                "Trainable_Params_M": trainable_params / 1e6,
            }
            rows.append(rec)

            pred_rows = []
            for local_pos, sample_idx in enumerate(ti):
                obs = float(y_true[local_pos])
                pred = float(y_pred[local_pos])
                pred_rows.append({
                    "Config_ID": signature, "Dataset": dataset, "Trait": trait,
                    "Variant": variant, "Chunk_Size_C": int(C), "Fold": int(fold_num),
                    "Sample_Index": int(sample_idx), "Sample_ID": str(sample_ids[sample_idx]),
                    "Observed": obs, "Predicted": pred, "Residual_PredMinusObserved": pred - obs,
                    "Absolute_Error": abs(pred - obs), "Squared_Error": (pred - obs) ** 2,
                })
            new_pred_df = pd.DataFrame(pred_rows)
            if not predictions_df.empty:
                keep = ~(
                    (predictions_df["Variant"].astype(str) == variant)
                    & (pd.to_numeric(predictions_df["Chunk_Size_C"], errors="coerce") == C)
                    & (pd.to_numeric(predictions_df["Fold"], errors="coerce") == fold_num)
                )
                predictions_df = predictions_df.loc[keep].copy()
            predictions_df = pd.concat([predictions_df, new_pred_df], ignore_index=True)
            predictions_df = predictions_df.sort_values(
                ["Variant", "Chunk_Size_C", "Fold", "Sample_Index"]
            ).reset_index(drop=True)
            csv_write_atomic(predictions_df, pred_path)

            done.add((variant, C, fold_num))
            folds_df = pd.DataFrame(rows).sort_values(["Variant", "Chunk_Size_C", "Fold"])
            csv_write_atomic(folds_df, fold_path)
            summary = make_summary(folds_df, exp)
            csv_write_atomic(summary, summary_path)
            print(
                f"  {variant} fold {fold_num}/{args.folds}: "
                f"r={test_metrics['Pearson']:.4f}, RMSE={test_metrics['RMSE']:.4f}, "
                f"MAE={test_metrics['MAE']:.4f}, Bias={test_metrics['Bias']:.4f}, "
                f"Spearman={test_metrics['Spearman']:.4f}",
                flush=True,
            )
            del model, optimizer, scheduler, loss_fn, Xtr, Ytr, Xte, Yte
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if rows:
            current = make_summary(pd.DataFrame(rows), exp)
            entry = current[(current["Chunk_Size_C"] == C) & (current["Variant"] == variant)]
            if len(entry):
                rr = entry.iloc[0]
                print(
                    f"Summary {variant}, C={C}: Pearson={rr['Pearson_mean']:.4f} "
                    f"± {rr['Pearson_std']:.4f}; RMSE={rr['RMSE_mean']:.4f} "
                    f"({int(rr['Completed_Folds'])}/{args.folds} folds)",
                    flush=True,
                )

    folds_df = pd.DataFrame(rows).sort_values(["Variant", "Chunk_Size_C", "Fold"])
    summary = make_summary(folds_df, exp)
    csv_write_atomic(summary, summary_path)
    if not predictions_df.empty:
        oof_metrics = make_oof_metrics(predictions_df)
        csv_write_atomic(oof_metrics, oof_metrics_path)
    else:
        oof_metrics = pd.DataFrame()
    paired = make_paired_comparisons(folds_df, expected_folds=args.folds)
    csv_write_atomic(paired, paired_path)
    if not args.no_plot:
        draw_plot(summary, output / "Pearson_by_chunk_size.png")
        draw_ablation_plot(summary, output / f"C{args.ablation_c}_Component_Ablation.png", args.ablation_c)
    print(
        f"Saved: {fold_path}\nSaved: {summary_path}\nSaved: {pred_path}\n"
        f"Saved: {manifest_path}\nSaved: {oof_metrics_path}\nSaved: {paired_path}"
    )
    return summary


def validate_config(args):
    if args.folds != 10 or args.max_epochs != 150:
        print("NOTICE: You changed 10-fold / 150-epoch fixed protocol in CONFIG.")
    if args.folds < 2 or args.max_epochs < 1 or args.batch_size < 2:
        raise ValueError("Need folds>=2, max_epochs>=1, batch_size>=2")
    if args.epoch_log_interval < 1:
        raise ValueError("epoch_log_interval must be >=1")
    if len(set(args.chunk_sizes)) != len(args.chunk_sizes) or any(
            C < 4 or C % 4 != 0 for C in args.chunk_sizes):
        raise ValueError("chunk_sizes must be unique positive multiples of 4")
    if args.weight_hidden < 1 or args.weight_temperature <= 0:
        raise ValueError("weight_hidden and weight_temperature must be positive")
    if args.design in ("efficient", "ablation") and args.ablation_c not in args.chunk_sizes:
        raise ValueError("ablation_c must be included in chunk_sizes")
    if args.design not in ("efficient", "full", "sensitivity", "ablation"):
        raise ValueError(f"Unknown experiment design: {args.design}")
    if args.variants is not None and not set(args.variants).issubset(VARIANTS):
        raise ValueError("Unknown ASCM variant")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False")



# ============================================================================
# Wheat599 multi-environment validation: CV2 + Leave-One-Environment-Out (LOEO)
# ============================================================================

ENV_NAMES = ["Env1", "Env2", "Env3", "Env4"]


def _read_phenotype_preserve_missing(path: Path) -> np.ndarray:
    """Read the first phenotype field while preserving internal blank/missing rows.

    A non-numeric first line is treated as a header. Later non-numeric/blank lines
    become NaN so row alignment is not silently shifted.
    """
    values = []
    started = False
    with path.open("r", encoding="utf-8-sig") as fh:
        for line_no, raw in enumerate(fh, 1):
            text = raw.strip()
            if not text:
                if started:
                    values.append(np.nan)
                continue
            fields = text.replace(",", " ").replace("\t", " ").split()
            token = fields[0] if fields else ""
            try:
                value = float(token)
                values.append(value if np.isfinite(value) else np.nan)
                started = True
            except (ValueError, TypeError):
                # Permit one header before numeric data; preserve later bad rows as missing.
                if started:
                    values.append(np.nan)
                # If no numeric value has been read yet, treat this as a header/preamble.
    return np.asarray(values, dtype=np.float32)


def load_wheat599_multi_environment(data_dir: Path):
    """Load shared Wheat599 genotype rows and Env1-Env4 into one Y matrix."""
    geno_path = locate_file(data_dir, "vmgp_wheat599_X.pkl.csv")
    if geno_path is None:
        raise FileNotFoundError(
            f"Cannot find vmgp_wheat599_X.pkl.csv under {data_dir}. "
            "Place the genotype file and vmgp_wheat1.Y ... vmgp_wheat4.Y in data/."
        )
    gd = pd.read_csv(geno_path, header=None)
    if gd.shape[1] < 2:
        raise ValueError("Wheat599 genotype CSV must contain a saved row-index column plus SNP columns.")
    sample_ids = gd.iloc[:, 0].astype(str).to_numpy()
    X = gd.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    if len(pd.Series(sample_ids).unique()) != len(sample_ids):
        raise ValueError("The first genotype column (saved row index) contains duplicate IDs.")

    y_cols = []
    phenotype_paths = []
    for env_i in range(1, 5):
        p = locate_file(data_dir, f"vmgp_wheat{env_i}.Y")
        if p is None:
            raise FileNotFoundError(
                f"Cannot find vmgp_wheat{env_i}.Y under {data_dir}."
            )
        y = _read_phenotype_preserve_missing(p)
        if len(y) != len(X):
            raise ValueError(
                f"Row-count mismatch for {p.name}: genotype rows={len(X)}, phenotype rows={len(y)}. "
                "Do not truncate; verify that row order and missing rows match."
            )
        y_cols.append(y)
        phenotype_paths.append(p)
    Y = np.column_stack(y_cols).astype(np.float32)
    if not np.isfinite(X).any():
        raise ValueError("No finite genotype calls were found.")
    if not np.isfinite(Y).any(axis=0).all():
        raise ValueError("At least one environment has no finite phenotype observations.")
    print(
        f"Loaded Wheat599 multi-environment matrix: n={X.shape[0]}, "
        f"SNPs={X.shape[1]}, Y shape={Y.shape}, "
        f"observed phenotype cells={int(np.isfinite(Y).sum())}/{Y.size}",
        flush=True,
    )
    return X, Y, sample_ids, geno_path, phenotype_paths


def _fit_x_scaler_on_rows(X, fit_rows):
    """Fit genotype imputation and scaling on lines with training phenotype information."""
    fit_rows = np.asarray(fit_rows, dtype=bool)
    if fit_rows.sum() < 2:
        raise ValueError("Fewer than two genotype lines are eligible for preprocessing.")
    imputer = fit_imputer(X[fit_rows])
    X_fit_imputed = imputer.transform(X[fit_rows])
    X_all_imputed = imputer.transform(X)
    scaler = MinMaxScaler(feature_range=(-1, 1)).fit(X_fit_imputed)
    X_scaled = scaler.transform(X_all_imputed).astype(np.float32)
    if not np.isfinite(X_scaled).all():
        raise ValueError("Non-finite values remain after genotype imputation/scaling.")
    return X_scaled, imputer, scaler


def _model_for_experiment(args, snp_dim, chunk_size, variant, output_dim, device):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown model variant {variant!r}; available: {list(VARIANTS)}")
    use_weights, use_pos = VARIANTS[variant]
    return EnhancedGeneticModel(
        snp_dim=snp_dim,
        chunk_size=chunk_size,
        latent_dim=args.latent_dim,
        performer_dim=args.performer_dim,
        dropout=args.dropout,
        adaptive_weighting=use_weights,
        learnable_position=use_pos,
        weight_hidden=args.weight_hidden,
        weight_temperature=args.weight_temperature,
        output_dim=output_dim,
    ).to(device)


def _steps_per_epoch(n_samples, batch_size):
    remainder = n_samples % batch_size
    return n_samples // batch_size + int(remainder > 1)


def train_epoch_masked_multi(model, X, Y_scaled, train_mask, optimizer, scheduler,
                             batch_size, device, args):
    """One CV2 epoch: prediction loss is calculated only for observed training cells."""
    model.train()
    n = X.shape[0]
    idx = torch.randperm(n, device=device)
    if n % batch_size == 1:
        idx = idx[:-1]  # avoid a final batch of one for BatchNorm
    mse = nn.MSELoss()
    for start in range(0, len(idx), batch_size):
        batch_idx = idx[start:start + batch_size]
        bx = X[batch_idx]
        by = Y_scaled[batch_idx]
        bm = train_mask[batch_idx].to(dtype=bx.dtype)
        optimizer.zero_grad(set_to_none=True)
        xr, yp, mu, logvar, _ = model(bx)
        denom = bm.sum().clamp_min(1.0)
        pred_loss = (((yp - by) ** 2) * bm).sum() / denom
        recon_loss = mse(xr, bx)
        kl_loss = -0.5 * torch.mean(
            torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        )
        loss = args.pred_weight * pred_loss + args.recon_weight * recon_loss + args.kl_weight * kl_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite CV2 training loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()


@torch.inference_mode()
def predict_multi_resident(model, X, batch_size):
    model.eval()
    outputs = []
    for start in range(0, len(X), batch_size):
        _, yp, _, _, _ = model(X[start:start + batch_size])
        outputs.append(yp.detach().cpu().numpy())
    output_dim = int(model.predictor[-1].out_features)
    return np.concatenate(outputs, axis=0) if outputs else np.empty((0, output_dim), dtype=np.float32)


def _train_model(args, X_train_np, y_train_np, device, output_dim, seed, variant, chunk_size,
                 multi_mask=None):
    """Train either a standard single-output model or the masked multi-output CV2 model."""
    seed_everything(seed)
    Xtr = torch.as_tensor(np.ascontiguousarray(X_train_np, dtype=np.float32), device=device)
    Ytr = torch.as_tensor(np.ascontiguousarray(y_train_np, dtype=np.float32), device=device)
    mask_tensor = None
    if multi_mask is not None:
        mask_tensor = torch.as_tensor(np.ascontiguousarray(multi_mask, dtype=bool), device=device)
        if Ytr.ndim != 2 or mask_tensor.shape != Ytr.shape:
            raise ValueError("CV2 target matrix and training mask must have identical [n_samples, 4] shapes.")

    n_steps = _steps_per_epoch(len(Xtr), args.batch_size)
    if n_steps < 1:
        raise ValueError("Training partition is too small for the selected batch size.")
    model = _model_for_experiment(args, X_train_np.shape[1], chunk_size, variant, output_dim, device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.max_lr, steps_per_epoch=n_steps, epochs=args.max_epochs
    )
    loss_fn = GeneticAwareLoss(args.pred_weight, args.recon_weight, args.kl_weight)
    start = time.perf_counter()
    for epoch in range(1, args.max_epochs + 1):
        if mask_tensor is None:
            train_epoch_resident(
                model, loss_fn, Xtr, Ytr, optimizer, scheduler, args.batch_size, device
            )
        else:
            train_epoch_masked_multi(
                model, Xtr, Ytr, mask_tensor, optimizer, scheduler,
                args.batch_size, device, args
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if epoch == 1 or epoch % args.epoch_log_interval == 0 or epoch == args.max_epochs:
            print(f"    epoch {epoch}/{args.max_epochs}", flush=True)
    elapsed = time.perf_counter() - start
    peak_mb = (
        torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else np.nan
    )
    stats = {
        "Training_Time_s": elapsed,
        "Total_Params_M": total_params / 1e6,
        "Trainable_Params_M": trainable_params / 1e6,
        "Peak_GPU_Memory_MB": peak_mb,
        "Epochs_Run": int(args.max_epochs),
    }
    return model, stats


def _model_for_context_experiment(args, snp_dim, chunk_size, variant, device):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown model variant {variant!r}; available: {list(VARIANTS)}")
    use_weights, use_pos = VARIANTS[variant]
    return MaskedPhenotypeContextModel(
        snp_dim=snp_dim,
        chunk_size=chunk_size,
        latent_dim=args.latent_dim,
        performer_dim=args.performer_dim,
        dropout=args.dropout,
        adaptive_weighting=use_weights,
        learnable_position=use_pos,
        weight_hidden=args.weight_hidden,
        weight_temperature=args.weight_temperature,
    ).to(device)


def _train_masked_context_model(args, X_scaled, Y_scaled, target_train_mask, device,
                                seed, variant, chunk_size):
    """Train one supervised example per observed cell, hiding each target from its context."""
    seed_everything(seed)
    X_np = np.asarray(X_scaled, dtype=np.float32)
    Y_np = np.asarray(Y_scaled, dtype=np.float32)
    target_train_mask = np.asarray(target_train_mask, dtype=bool)
    if Y_np.shape != target_train_mask.shape or Y_np.ndim != 2 or Y_np.shape[1] != 4:
        raise ValueError("Scheme B expects Y_scaled and target_train_mask with shape [n_samples, 4].")

    target_rows, target_envs = np.where(target_train_mask & np.isfinite(Y_np))
    if len(target_rows) < 2:
        raise ValueError("Scheme B has fewer than two observed training phenotype cells.")

    X_examples_np = X_np[target_rows]
    y_examples_np = Y_np[target_rows, target_envs].reshape(-1, 1)
    context_examples_np = Y_np[target_rows].copy()
    context_mask_np = target_train_mask[target_rows].copy()
    local_rows = np.arange(len(target_rows))
    context_examples_np[local_rows, target_envs] = 0.0
    context_mask_np[local_rows, target_envs] = False
    context_examples_np[~context_mask_np] = 0.0

    X_examples = torch.as_tensor(np.ascontiguousarray(X_examples_np), device=device)
    Y_examples = torch.as_tensor(np.ascontiguousarray(y_examples_np), device=device)
    C_examples = torch.as_tensor(np.ascontiguousarray(context_examples_np), device=device)
    M_examples = torch.as_tensor(np.ascontiguousarray(context_mask_np), device=device, dtype=torch.bool)
    target_env_tensor = torch.as_tensor(target_envs.astype(np.int64), device=device)

    n_steps = _steps_per_epoch(len(X_examples), args.batch_size)
    if n_steps < 1:
        raise ValueError("Scheme B training partition is too small for the selected batch size.")
    model = _model_for_context_experiment(args, X_np.shape[1], chunk_size, variant, device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.max_lr, steps_per_epoch=n_steps, epochs=args.max_epochs
    )
    mse = nn.MSELoss()
    context_dropout = float(getattr(args, "context_dropout", 0.20))
    start_time = time.perf_counter()

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        order = torch.randperm(len(X_examples), device=device)
        if len(order) % args.batch_size == 1:
            order = order[:-1]
        for start_idx in range(0, len(order), args.batch_size):
            idx = order[start_idx:start_idx + args.batch_size]
            bx = X_examples[idx]
            by = Y_examples[idx]
            base_mask = M_examples[idx]
            target_env_batch = target_env_tensor[idx]

            # The supervised target is always hidden; other context entries may be hidden too.
            random_drop = torch.rand(base_mask.shape, device=device) < context_dropout
            batch_mask = base_mask & (~random_drop)
            batch_mask[torch.arange(len(idx), device=device), target_env_batch] = False
            batch_context = C_examples[idx] * batch_mask.to(dtype=C_examples.dtype)

            optimizer.zero_grad(set_to_none=True)
            xr, yp, mu, logvar, _ = model(
                bx, phenotype_context=batch_context, context_mask=batch_mask
            )
            pred_loss = mse(yp, by)
            recon_loss = mse(xr, bx)
            kl_loss = -0.5 * torch.mean(
                torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
            )
            loss = (
                args.pred_weight * pred_loss
                + args.recon_weight * recon_loss
                + args.kl_weight * kl_loss
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite Scheme B masked-context training loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if epoch == 1 or epoch % args.epoch_log_interval == 0 or epoch == args.max_epochs:
            print(f"    epoch {epoch}/{args.max_epochs}", flush=True)

    elapsed = time.perf_counter() - start_time
    peak_mb = (
        torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else np.nan
    )
    stats = {
        "Training_Time_s": elapsed,
        "Total_Params_M": total_params / 1e6,
        "Trainable_Params_M": trainable_params / 1e6,
        "Peak_GPU_Memory_MB": peak_mb,
        "Epochs_Run": int(args.max_epochs),
        "N_Masked_Target_Examples_Per_Epoch": int(len(target_rows)),
        "Context_Dropout": context_dropout,
    }
    return model, stats


@torch.inference_mode()
def _predict_context_targets(model, X_scaled, Y_context_scaled, context_mask,
                             sample_indices, target_env_indices, batch_size, device):
    """Predict selected cells while ensuring each target is hidden from its own context."""
    sample_indices = np.asarray(sample_indices, dtype=int).reshape(-1)
    target_env_indices = np.asarray(target_env_indices, dtype=int).reshape(-1)
    if len(sample_indices) != len(target_env_indices):
        raise ValueError("sample_indices and target_env_indices must have equal lengths.")
    if len(sample_indices) == 0:
        return np.empty(0, dtype=np.float64)
    predictions = []
    model.eval()
    for start_idx in range(0, len(sample_indices), batch_size):
        ids = sample_indices[start_idx:start_idx + batch_size]
        envs = target_env_indices[start_idx:start_idx + batch_size]
        bx = torch.as_tensor(np.ascontiguousarray(X_scaled[ids], dtype=np.float32), device=device)
        ctx_np = np.asarray(Y_context_scaled[ids], dtype=np.float32).copy()
        mask_np = np.asarray(context_mask[ids], dtype=bool).copy()
        ctx_np[np.arange(len(ids)), envs] = 0.0
        mask_np[np.arange(len(ids)), envs] = False
        ctx_np[~mask_np] = 0.0
        ctx = torch.as_tensor(np.ascontiguousarray(ctx_np), device=device)
        mask = torch.as_tensor(np.ascontiguousarray(mask_np), device=device, dtype=torch.bool)
        _, yp, _, _, _ = model(bx, phenotype_context=ctx, context_mask=mask)
        predictions.append(yp[:, 0].detach().cpu().numpy())
    return np.concatenate(predictions).astype(np.float64)


def _config_signature_for_mode(args, mode, X, Y, geno_path, phenotype_paths):
    payload = {
        "script_protocol": "wheat599_scheme_b_loeo_v3_shortcut4096_kl001",
        "mode": mode,
        "genotype_path": str(geno_path.resolve()),
        "genotype_mtime_ns": geno_path.stat().st_mtime_ns,
        "phenotype_paths": [str(p.resolve()) for p in phenotype_paths],
        "phenotype_mtime_ns": [p.stat().st_mtime_ns for p in phenotype_paths],
        "X_shape": list(X.shape),
        "Y_shape": list(Y.shape),
        "experiment_mode": args.experiment_mode,
        "cv2_repeats": args.cv2_repeats,
        "loeo_repeats": getattr(args, "loeo_repeats", 3),
        "loeo_test_fraction": getattr(args, "loeo_test_fraction", 0.10),
        "loeo_test_seed": getattr(args, "loeo_test_seed", args.seed),
        "cv2_folds": args.folds,
        "seed": args.seed,
        "design": args.design,
        "configs": make_config_grid(args),
        "batch_size": args.batch_size,
        "max_epochs": args.max_epochs,
        "dropout": args.dropout,
        "lr": args.lr,
        "max_lr": args.max_lr,
        "weight_decay": args.weight_decay,
        "latent_dim": args.latent_dim,
        "performer_dim": args.performer_dim,
        "weight_hidden": args.weight_hidden,
        "weight_temperature": args.weight_temperature,
        "device": args.device,
        "pred_weight": args.pred_weight,
        "recon_weight": args.recon_weight,
        "kl_weight": args.kl_weight,
        "bootstrap_replicates": args.bootstrap_replicates,
        "context_dropout": getattr(args, "context_dropout", 0.20),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:20]


def _load_result_table(path, resume, signature):
    if not path.exists():
        return pd.DataFrame()
    if not resume:
        raise FileExistsError(
            f"Existing output file found: {path}. Set CONFIG['resume']=True for the same run "
            "or choose a new CONFIG['out_dir']."
        )
    df = pd.read_csv(path)
    if len(df):
        if "Config_ID" not in df.columns:
            raise ValueError(f"Existing result file has no Config_ID: {path}")
        signatures = set(df["Config_ID"].astype(str))
        if signatures != {signature}:
            raise ValueError(
                f"Existing results in {path} do not match this configuration/data signature. "
                "Use a fresh output directory; do not combine experiments."
            )
    return df


def _save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


def _metric_rows_for_environment(y_true, y_pred, base):
    metrics = compute_regression_metrics(y_true, y_pred)
    row = dict(base)
    row["N_Test"] = int(len(y_true))
    row.update(metrics)
    return row


def _make_cv2_assignments(Y, folds, seed):
    """Assign observed cells to folds; no sample may have all its observed cells in one test fold.

    Lines with only one observed environment remain training-only in CV2 because their sole
    phenotype cannot be held out while retaining another known phenotype for that line.
    """
    observed = np.isfinite(Y)
    n, n_env = Y.shape
    observed_counts = observed.sum(axis=1)
    eligible = observed & (observed_counts[:, None] >= 2)
    cell_pairs = np.argwhere(eligible)
    if len(cell_pairs) < folds:
        raise ValueError(
            f"Only {len(cell_pairs)} CV2-eligible phenotype cells for {folds} folds."
        )
    for attempt in range(1000):
        assignment = np.full((n, n_env), -1, dtype=np.int16)
        splitter = KFold(n_splits=folds, shuffle=True, random_state=int(seed + attempt))
        for fold_idx, (_, test_cell_idx) in enumerate(splitter.split(cell_pairs), 1):
            pair = cell_pairs[test_cell_idx]
            assignment[pair[:, 0], pair[:, 1]] = fold_idx
        valid = True
        for i in range(n):
            eligible_envs = np.flatnonzero(eligible[i])
            if len(eligible_envs) >= 2:
                for fold_idx in range(1, folds + 1):
                    if np.all(assignment[i, eligible_envs] == fold_idx):
                        valid = False
                        break
            if not valid:
                break
        if valid:
            return assignment, eligible
    raise RuntimeError(
        "Could not construct a CV2 split where every tested line retains at least one observed "
        "training-environment phenotype. Check missingness or reduce the number of folds."
    )


def _build_manifest_cv2(Y, sample_ids, assignments, eligible, signature, repeat):
    rows = []
    for i in range(Y.shape[0]):
        for e in range(Y.shape[1]):
            if np.isfinite(Y[i, e]):
                rows.append({
                    "Config_ID": signature,
                    "Protocol": "CV2",
                    "Repeat": int(repeat),
                    "Sample_Index": int(i),
                    "Sample_ID": str(sample_ids[i]),
                    "Environment": ENV_NAMES[e],
                    "Test_Eligible": bool(eligible[i, e]),
                    "Test_Fold": int(assignments[i, e]) if eligible[i, e] else 0,
                })
    return rows


def _compare_existing_manifest(path, new_df, resume):
    if path.exists():
        if not resume:
            raise FileExistsError(f"Existing split manifest found: {path}")
        old = pd.read_csv(path, dtype={"Sample_ID": str})
        cols = list(new_df.columns)
        old = old[cols].sort_values(cols).reset_index(drop=True)
        new = new_df[cols].sort_values(cols).reset_index(drop=True)
        if not old.equals(new):
            raise ValueError(f"Saved split manifest differs from regenerated splits: {path}")
    else:
        csv_write_atomic(new_df, path)


def _compute_repeat_metrics(pred_df):
    rows = []
    group_cols = ["Variant", "Chunk_Size_C", "Repeat", "Environment"]
    for keys, g in pred_df.groupby(group_cols, sort=False):
        variant, chunk_size, repeat, env = keys
        row = {
            "Variant": variant, "Chunk_Size_C": int(chunk_size),
            "Repeat": int(repeat), "Environment": env,
            "N_Test": int(len(g)),
        }
        row.update(compute_regression_metrics(g["Observed"].to_numpy(), g["Predicted"].to_numpy()))
        rows.append(row)
    return pd.DataFrame(rows)


def _summarize_repeat_metrics(repeat_df):
    if repeat_df.empty:
        return pd.DataFrame()
    rows = []
    group_cols = ["Variant", "Chunk_Size_C", "Environment"]
    for keys, g in repeat_df.groupby(group_cols, sort=False):
        variant, chunk_size, env = keys
        row = {
            "Dataset": "Wheat599",
            "Protocol": "CV2",
            "Variant": variant,
            "Chunk_Size_C": int(chunk_size),
            "Environment": env,
            "N_Repeats": int(g["Repeat"].nunique()),
            "N_Test_Per_Repeat_mean": float(g["N_Test"].mean()),
        }
        for metric in REGRESSION_METRICS:
            if metric not in g.columns:
                continue
            mean, sd, lo, hi = _mean_sd_ci(g[metric])
            if metric in ("Pearson", "Spearman"):
                lo = max(-1.0, lo) if np.isfinite(lo) else lo
                hi = min(1.0, hi) if np.isfinite(hi) else hi
            elif metric.startswith("Selection_Accuracy_"):
                lo = max(0.0, lo) if np.isfinite(lo) else lo
                hi = min(1.0, hi) if np.isfinite(hi) else hi
            row[metric + "_mean"] = mean
            row[metric + "_std"] = sd
            row[metric + "_CI95_lower"] = lo
            row[metric + "_CI95_upper"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def _run_cv2_scheme_a(args, X, Y, sample_ids, geno_path, phenotype_paths, device):
    output = Path(args.out_dir) / "CV2"
    output.mkdir(parents=True, exist_ok=True)
    signature = _config_signature_for_mode(args, "CV2", X, Y, geno_path, phenotype_paths)
    fold_path = output / "fold_results.csv"
    env_fold_path = output / "fold_metrics_by_environment.csv"
    pred_path = output / "oof_predictions.csv"
    manifest_path = output / "split_manifest.csv"
    repeat_metrics_path = output / "repeat_metrics_by_environment.csv"
    summary_path = output / "summary_by_environment.csv"

    fold_df = _load_result_table(fold_path, args.resume, signature)
    env_fold_df = _load_result_table(env_fold_path, args.resume, signature)
    pred_df = _load_result_table(pred_path, args.resume, signature)
    if not pred_df.empty:
        pred_df["Sample_ID"] = pred_df["Sample_ID"].astype(str)
    configs = make_config_grid(args)

    assignment_by_repeat = {}
    manifest_rows = []
    for repeat in range(1, args.cv2_repeats + 1):
        assignment, eligible = _make_cv2_assignments(
            Y, args.folds, args.seed + (repeat - 1) * 10000
        )
        assignment_by_repeat[repeat] = (assignment, eligible)
        manifest_rows.extend(
            _build_manifest_cv2(Y, sample_ids, assignment, eligible, signature, repeat)
        )
    manifest_df = pd.DataFrame(manifest_rows)
    _compare_existing_manifest(manifest_path, manifest_df, args.resume)
    _save_json(output / "settings.json", {
        "Dataset": "Wheat599", "Protocol": "CV2", "Config_ID": signature,
        "Environment_Order": ENV_NAMES, "Sample_Count": int(X.shape[0]),
        "SNP_Count": int(X.shape[1]), "Phenotype_Matrix_Shape": list(Y.shape),
        "CV2_Repeats": int(args.cv2_repeats), "Folds_Per_Repeat": int(args.folds),
        "Training_Epochs": int(args.max_epochs), "Early_Stopping": False,
        "Model": "PerfVAE ASCM; four-output prediction head; masked phenotype MSE",
        "Loss_Weights": {"PRED": args.pred_weight, "RECON": args.recon_weight, "KL": args.kl_weight},
        "Protocol_Note": (
            "Only observed phenotype cells are eligible for test. Each held-out line retains at least one "
            "other observed environment phenotype in training. Lines with only one observed environment "
            "remain training-only and are not tested."
        ),
        "Source_Phenotype_Scale_Warning": (
            "If source .Y files were pre-standardized using all samples before this script, that upstream "
            "operation cannot be undone without raw phenotypes or original transformation parameters."
        ),
    })
    print(
        f"\n[CV2] repeats={args.cv2_repeats}, folds={args.folds}, "
        f"models/config={len(configs)}, output={output}",
        flush=True,
    )

    done = set()
    if not fold_df.empty:
        done = {
            (str(r["Variant"]), int(r["Chunk_Size_C"]), int(r["Repeat"]), int(r["Fold"]))
            for _, r in fold_df.iterrows()
        }

    for variant, C in configs:
        for repeat in range(1, args.cv2_repeats + 1):
            assignments, eligible = assignment_by_repeat[repeat]
            observed = np.isfinite(Y)
            for fold_num in range(1, args.folds + 1):
                key = (variant, int(C), repeat, fold_num)
                if key in done:
                    print(f"  CV2 {variant} C={C} repeat={repeat} fold={fold_num}: already complete")
                    continue
                test_mask = assignments == fold_num
                train_mask = observed & ~test_mask
                test_rows, test_envs = np.where(test_mask)
                if len(test_rows) == 0:
                    raise RuntimeError(f"CV2 repeat {repeat} fold {fold_num} has no test cells.")
                # Every held-out line must retain at least one observed phenotype in training.
                for sample_idx in np.unique(test_rows):
                    if not train_mask[sample_idx].any():
                        raise AssertionError(
                            f"CV2 leakage/invalid split: sample {sample_ids[sample_idx]} has no "
                            "training-environment phenotype in this fold."
                        )
                fit_rows = train_mask.any(axis=1)
                X_scaled, _, _ = _fit_x_scaler_on_rows(X, fit_rows)

                y_scalers = []
                Y_train_scaled = np.zeros_like(Y, dtype=np.float32)
                for e in range(Y.shape[1]):
                    env_train = train_mask[:, e] & np.isfinite(Y[:, e])
                    if env_train.sum() < 2:
                        raise ValueError(f"Not enough training observations for {ENV_NAMES[e]} in CV2.")
                    sy = StandardScaler().fit(Y[env_train, e].reshape(-1, 1))
                    Y_train_scaled[env_train, e] = sy.transform(
                        Y[env_train, e].reshape(-1, 1)
                    ).reshape(-1)
                    y_scalers.append(sy)
                # Masked cells are explicitly zero-filled and excluded from prediction loss.
                Y_train_scaled[~train_mask] = 0.0

                print(
                    f"  CV2 {variant} C={C} repeat={repeat}/{args.cv2_repeats} "
                    f"fold={fold_num}/{args.folds} | train cells={int(train_mask.sum())} "
                    f"test cells={len(test_rows)}",
                    flush=True,
                )
                model, train_stats = _train_model(
                    args=args,
                    X_train_np=X_scaled,
                    y_train_np=Y_train_scaled,
                    device=device,
                    output_dim=4,
                    seed=args.seed + repeat * 1000 + fold_num,
                    variant=variant,
                    chunk_size=C,
                    multi_mask=train_mask,
                )
                X_all_tensor = torch.as_tensor(
                    np.ascontiguousarray(X_scaled, dtype=np.float32), device=device
                )
                pred_scaled = predict_multi_resident(model, X_all_tensor, args.batch_size)
                pred_original = np.empty_like(pred_scaled, dtype=np.float64)
                for e, sy in enumerate(y_scalers):
                    pred_original[:, e] = sy.inverse_transform(
                        pred_scaled[:, e].reshape(-1, 1)
                    ).reshape(-1)

                # One row per held-out sample-environment cell.
                pred_rows = []
                for i, e in zip(test_rows, test_envs):
                    observed_value = float(Y[i, e])
                    predicted_value = float(pred_original[i, e])
                    pred_rows.append({
                        "Config_ID": signature,
                        "Protocol": "CV2",
                        "Variant": variant,
                        "Chunk_Size_C": int(C),
                        "Repeat": int(repeat),
                        "Fold": int(fold_num),
                        "Sample_Index": int(i),
                        "Sample_ID": str(sample_ids[i]),
                        "Environment": ENV_NAMES[e],
                        "Observed": observed_value,
                        "Predicted": predicted_value,
                        "Residual_PredMinusObserved": predicted_value - observed_value,
                        "Absolute_Error": abs(predicted_value - observed_value),
                        "Squared_Error": (predicted_value - observed_value) ** 2,
                    })
                new_pred = pd.DataFrame(pred_rows)
                if not pred_df.empty:
                    keep = ~(
                        (pred_df["Variant"].astype(str) == variant)
                        & (pd.to_numeric(pred_df["Chunk_Size_C"], errors="coerce") == int(C))
                        & (pd.to_numeric(pred_df["Repeat"], errors="coerce") == repeat)
                        & (pd.to_numeric(pred_df["Fold"], errors="coerce") == fold_num)
                    )
                    pred_df = pred_df.loc[keep].copy()
                pred_df = pd.concat([pred_df, new_pred], ignore_index=True)
                pred_df = pred_df.sort_values(
                    ["Variant", "Chunk_Size_C", "Repeat", "Fold", "Sample_Index", "Environment"]
                ).reset_index(drop=True)
                csv_write_atomic(pred_df, pred_path)

                fold_record = {
                    "Config_ID": signature,
                    "Protocol": "CV2",
                    "Variant": variant,
                    "Chunk_Size_C": int(C),
                    "Repeat": int(repeat),
                    "Fold": int(fold_num),
                    "N_Training_Phenotype_Cells": int(train_mask.sum()),
                    "N_Test_Phenotype_Cells": int(test_mask.sum()),
                    "N_Training_Lines": int(fit_rows.sum()),
                    **train_stats,
                }
                if not fold_df.empty:
                    fold_df = fold_df.loc[~(
                        (fold_df["Variant"].astype(str) == variant)
                        & (pd.to_numeric(fold_df["Chunk_Size_C"], errors="coerce") == int(C))
                        & (pd.to_numeric(fold_df["Repeat"], errors="coerce") == repeat)
                        & (pd.to_numeric(fold_df["Fold"], errors="coerce") == fold_num)
                    )].copy()
                fold_df = pd.concat([fold_df, pd.DataFrame([fold_record])], ignore_index=True)
                fold_df = fold_df.sort_values(
                    ["Variant", "Chunk_Size_C", "Repeat", "Fold"]
                ).reset_index(drop=True)
                csv_write_atomic(fold_df, fold_path)

                env_records = []
                for e in range(Y.shape[1]):
                    local = test_mask[:, e] & np.isfinite(Y[:, e])
                    if local.sum() < 2:
                        continue
                    base = {
                        "Config_ID": signature, "Protocol": "CV2",
                        "Variant": variant, "Chunk_Size_C": int(C),
                        "Repeat": int(repeat), "Fold": int(fold_num),
                        "Environment": ENV_NAMES[e],
                    }
                    env_records.append(_metric_rows_for_environment(
                        Y[local, e], pred_original[local, e], base
                    ))
                if env_records:
                    if not env_fold_df.empty:
                        env_fold_df = env_fold_df.loc[~(
                            (env_fold_df["Variant"].astype(str) == variant)
                            & (pd.to_numeric(env_fold_df["Chunk_Size_C"], errors="coerce") == int(C))
                            & (pd.to_numeric(env_fold_df["Repeat"], errors="coerce") == repeat)
                            & (pd.to_numeric(env_fold_df["Fold"], errors="coerce") == fold_num)
                        )].copy()
                    env_fold_df = pd.concat([env_fold_df, pd.DataFrame(env_records)], ignore_index=True)
                    env_fold_df = env_fold_df.sort_values(
                        ["Variant", "Chunk_Size_C", "Repeat", "Fold", "Environment"]
                    ).reset_index(drop=True)
                    csv_write_atomic(env_fold_df, env_fold_path)

                del model, X_all_tensor
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                done.add(key)

    # Recalculate all repeat-level metrics from saved out-of-fold predictions.
    if not pred_df.empty:
        repeat_df = _compute_repeat_metrics(pred_df)
        ci_records = []
        for (variant, chunk_size, repeat, env), g in pred_df.groupby(
                ["Variant", "Chunk_Size_C", "Repeat", "Environment"], sort=False):
            _, ci = _bootstrap_metric_intervals(
                g["Observed"].to_numpy(float), g["Predicted"].to_numpy(float),
                args.bootstrap_replicates,
                seed=int(args.seed + 60000 + int(repeat) * 100 + ENV_NAMES.index(env))
            )
            rec = {"Variant": variant, "Chunk_Size_C": int(chunk_size),
                   "Repeat": int(repeat), "Environment": env}
            for metric, item in ci.items():
                rec[metric + "_Bootstrap_SD"] = item["std"]
                rec[metric + "_Bootstrap_CI95_lower"] = item["lower"]
                rec[metric + "_Bootstrap_CI95_upper"] = item["upper"]
            ci_records.append(rec)
        if ci_records:
            repeat_df = repeat_df.merge(
                pd.DataFrame(ci_records),
                on=["Variant", "Chunk_Size_C", "Repeat", "Environment"],
                how="left"
            )
        repeat_df.insert(0, "Config_ID", signature)
        repeat_df.insert(1, "Protocol", "CV2")
        csv_write_atomic(repeat_df, repeat_metrics_path)
        summary = _summarize_repeat_metrics(repeat_df)
        if not summary.empty:
            summary.insert(0, "Config_ID", signature)
        csv_write_atomic(summary, summary_path)
        _paired_prediction_comparisons(
            pred_df, "CV2", output, n_boot=max(500, int(args.bootstrap_replicates)),
            seed=int(args.seed + 80000)
        )
    else:
        repeat_df, summary = pd.DataFrame(), pd.DataFrame()
    _save_json(output / "settings.json", {
        "Dataset": "Wheat599",
        "Protocol": "CV2",
        "Config_ID": signature,
        "Environment_Order": ENV_NAMES,
        "Sample_Count": int(X.shape[0]),
        "SNP_Count": int(X.shape[1]),
        "Phenotype_Matrix_Shape": list(Y.shape),
        "Observed_Phenotype_Cells": int(np.isfinite(Y).sum()),
        "CV2_Repeats": int(args.cv2_repeats),
        "Folds_Per_Repeat": int(args.folds),
        "Training_Epochs": int(args.max_epochs),
        "Early_Stopping": False,
        "Model": "PerfVAE ASCM; four-output prediction head; masked phenotype MSE",
        "Loss_Weights": {"PRED": args.pred_weight, "RECON": args.recon_weight, "KL": args.kl_weight},
        "Preprocessing": (
            "Genotype imputation/scaling fitted on lines with at least one training phenotype; "
            "each environment's Y scaler fitted only on training cells in that environment. "
            "Held-out phenotype cells are excluded from prediction loss and scaler fitting."
        ),
        "CV2_Definition": (
            "Randomly hold out observed genotype-environment phenotype cells. For a held-out line, "
            "at least one other observed environment phenotype is retained in training. Lines with "
            "only one observed environment are retained as training-only and are not held out."
        ),
        "Confidence_Intervals": (
            "Mean/SD and Student-t 95% intervals summarize repeat-level metrics. Repeated CV runs "
            "share samples and are not independent; intervals are descriptive, not proof of significance."
        ),
        "Prediction_Bias": "Predicted minus observed; positive means overprediction.",
        "Selection_Metrics": "Top-10% and Top-20% overlap are reported for both higher- and lower-is-better directions.",
        "Source_Phenotype_Scale_Warning": (
            "The script does not re-standardize test phenotypes using test-set statistics. If the source .Y "
            "files were pre-standardized using all samples before being supplied, this upstream operation "
            "cannot be undone without raw phenotypes or the original transformation parameters."
        ),
        "Input_Files": {"Genotype": str(geno_path), "Phenotypes": [str(p) for p in phenotype_paths]},
    })
    print(f"[CV2] Finished. Results: {output}", flush=True)
    return summary


def _bootstrap_metric_intervals(y_true, y_pred, n_boot, seed):
    """Percentile bootstrap CIs across test lines for each metric (descriptive)."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    point = compute_regression_metrics(y_true, y_pred)
    if len(y_true) < 3 or n_boot < 20:
        return point, {}
    rng = np.random.default_rng(seed)
    metric_samples = {key: [] for key in point}
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            metrics = compute_regression_metrics(y_true[idx], y_pred[idx])
        except Exception:
            continue
        for key, value in metrics.items():
            if np.isfinite(value):
                metric_samples[key].append(float(value))
    intervals = {}
    for key, vals in metric_samples.items():
        if len(vals) >= max(20, int(0.5 * n_boot)):
            intervals[key] = {
                "std": float(np.std(vals, ddof=1)),
                "lower": float(np.percentile(vals, 2.5)),
                "upper": float(np.percentile(vals, 97.5)),
            }
    return point, intervals


def _summarize_loeo_repeats(fold_df):
    """Summarize LOEO metrics across repeated random initializations per environment."""
    if fold_df.empty or "Repeat" not in fold_df.columns:
        return pd.DataFrame()
    rows = []
    metrics = REGRESSION_METRICS
    for (variant, chunk_size, env), g in fold_df.groupby(
            ["Variant", "Chunk_Size_C", "HeldOutEnvironment"], sort=False):
        row = {
            "Dataset": "Wheat599",
            "Protocol": "LOEO",
            "Variant": variant,
            "Chunk_Size_C": int(chunk_size),
            "HeldOutEnvironment": env,
            "N_Repeats": int(g["Repeat"].nunique()),
            "N_Test_mean": float(pd.to_numeric(g["N_Test"], errors="coerce").mean()),
        }
        for metric in metrics:
            if metric not in g.columns:
                continue
            vals = pd.to_numeric(g[metric], errors="coerce").dropna().to_numpy(float)
            if len(vals) == 0:
                mean = sd = lo = hi = np.nan
            elif len(vals) == 1:
                mean, sd, lo, hi = float(vals[0]), np.nan, np.nan, np.nan
            else:
                mean = float(np.mean(vals))
                sd = float(np.std(vals, ddof=1))
                half = float(student_t.ppf(0.975, df=len(vals)-1) * sd / np.sqrt(len(vals)))
                lo, hi = mean-half, mean+half
                if metric in ("Pearson", "Spearman"):
                    lo, hi = max(-1.0, lo), min(1.0, hi)
                elif metric.startswith("Selection_Accuracy_"):
                    lo, hi = max(0.0, lo), min(1.0, hi)
            row[metric + "_mean"] = mean
            row[metric + "_std_across_seeds"] = sd
            row[metric + "_CI95_lower_across_seeds"] = lo
            row[metric + "_CI95_upper_across_seeds"] = hi
        rows.append(row)
    return pd.DataFrame(rows)



def _fixed_genotype_train_test_split(n_samples, test_fraction, seed):
    """Create one genotype-level split, fixed in advance and shared by all LOEO folds."""
    if n_samples < 10:
        raise ValueError("At least 10 genotypes are required for the requested independent split.")
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_samples)
    n_test = max(1, int(np.ceil(n_samples * float(test_fraction))))
    test_idx = np.sort(perm[:n_test]).astype(int)
    train_idx = np.sort(perm[n_test:]).astype(int)
    if len(train_idx) < 2:
        raise ValueError("Too few training genotypes after the fixed LOEO split.")
    return train_idx, test_idx


def _paired_prediction_comparisons(pred_df, protocol, output_dir, n_boot=1000, seed=20261025):
    """Paired comparison on identical test genotypes using absolute errors.

    Predictions are averaged across repeats per sample first. Wilcoxon tests compare
    per-sample absolute errors. Effect size is paired Cohen's dz for A-minus-B absolute
    error; negative values favor A. Holm correction is applied across comparisons.
    """
    if pred_df.empty or "Variant" not in pred_df.columns:
        return pd.DataFrame()
    env_col = "Environment" if protocol == "CV2" else "HeldOutEnvironment"
    group_cols = [env_col, "Sample_ID", "Variant"]
    needed = set(group_cols + ["Observed", "Predicted"])
    if not needed.issubset(pred_df.columns):
        return pd.DataFrame()

    avg = (
        pred_df.groupby(group_cols, as_index=False, sort=False)
        .agg(Observed=("Observed", "mean"), Predicted=("Predicted", "mean"))
    )
    avg["AbsError"] = np.abs(avg["Predicted"] - avg["Observed"])
    variants = [v for v in VARIANTS if v in set(avg["Variant"].astype(str))]
    if len(variants) < 2:
        return pd.DataFrame()

    rows = []
    rng = np.random.default_rng(seed)
    for env, env_df in avg.groupby(env_col, sort=False):
        for i, variant_a in enumerate(variants):
            for variant_b in variants[i + 1:]:
                a = env_df.loc[env_df["Variant"] == variant_a,
                               ["Sample_ID", "Observed", "AbsError"]].rename(
                    columns={"Observed": "Observed_A", "AbsError": "AE_A"})
                b = env_df.loc[env_df["Variant"] == variant_b,
                               ["Sample_ID", "Observed", "AbsError"]].rename(
                    columns={"Observed": "Observed_B", "AbsError": "AE_B"})
                pair = a.merge(b, on="Sample_ID", how="inner")
                if len(pair) < 5:
                    continue
                if not np.allclose(pair["Observed_A"], pair["Observed_B"], equal_nan=True):
                    raise ValueError(f"Observed phenotypes differ between variants in {protocol}/{env}.")
                diff = pair["AE_A"].to_numpy(float) - pair["AE_B"].to_numpy(float)
                n = len(diff)
                mean_diff = float(np.mean(diff))
                sd_diff = float(np.std(diff, ddof=1)) if n > 1 else np.nan
                dz = mean_diff / sd_diff if np.isfinite(sd_diff) and sd_diff > 0 else np.nan
                try:
                    test = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
                    p_raw = float(test.pvalue if hasattr(test, "pvalue") else test[1])
                except (ValueError, FloatingPointError):
                    p_raw = 1.0 if np.allclose(diff, 0.0) else np.nan

                boot_means = []
                for _ in range(int(n_boot)):
                    ix = rng.integers(0, n, size=n)
                    boot_means.append(float(np.mean(diff[ix])))
                ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
                rows.append({
                    "Protocol": protocol,
                    "Environment": str(env),
                    "Variant_A": variant_a,
                    "Variant_B": variant_b,
                    "N_Paired_Test_Genotypes": int(n),
                    "Test": "paired Wilcoxon on per-genotype absolute error",
                    "Mean_AbsError_A_minus_B": mean_diff,
                    "AbsError_Difference_CI95_Lower": float(ci_lo),
                    "AbsError_Difference_CI95_Upper": float(ci_hi),
                    "Paired_Cohen_dz": float(dz) if np.isfinite(dz) else np.nan,
                    "Wilcoxon_p_raw": p_raw,
                    "Interpretation": "Negative A-minus-B favors Variant A; exploratory paired test.",
                })
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["Wilcoxon_p_Holm"] = _holm_adjust(result["Wilcoxon_p_raw"].to_numpy(float))
    csv_write_atomic(result, Path(output_dir) / "paired_model_comparisons.csv")
    return result


def run_cv2(args, X, Y, sample_ids, geno_path, phenotype_paths, device):
    """Scheme B CV2: genotype plus other training-visible phenotype context."""
    output = Path(args.out_dir) / "CV2"
    output.mkdir(parents=True, exist_ok=True)
    signature = _config_signature_for_mode(args, "CV2", X, Y, geno_path, phenotype_paths)
    fold_path = output / "fold_results.csv"
    env_fold_path = output / "fold_metrics_by_environment.csv"
    pred_path = output / "oof_predictions.csv"
    manifest_path = output / "split_manifest.csv"
    repeat_metrics_path = output / "repeat_metrics_by_environment.csv"
    summary_path = output / "summary_by_environment.csv"

    fold_df = _load_result_table(fold_path, args.resume, signature)
    env_fold_df = _load_result_table(env_fold_path, args.resume, signature)
    pred_df = _load_result_table(pred_path, args.resume, signature)
    if not pred_df.empty:
        pred_df["Sample_ID"] = pred_df["Sample_ID"].astype(str)
    configs = make_config_grid(args)

    assignment_by_repeat = {}
    manifest_rows = []
    for repeat in range(1, args.cv2_repeats + 1):
        assignment, eligible = _make_cv2_assignments(
            Y, args.folds, args.seed + (repeat - 1) * 10000
        )
        assignment_by_repeat[repeat] = (assignment, eligible)
        manifest_rows.extend(
            _build_manifest_cv2(Y, sample_ids, assignment, eligible, signature, repeat)
        )
    _compare_existing_manifest(manifest_path, pd.DataFrame(manifest_rows), args.resume)

    done = set()
    if not fold_df.empty:
        done = {
            (str(r["Variant"]), int(r["Chunk_Size_C"]), int(r["Repeat"]), int(r["Fold"]))
            for _, r in fold_df.iterrows()
        }

    print(
        f"\n[Scheme B CV2 masked-context] repeats={args.cv2_repeats}, folds={args.folds}, "
        f"configs={len(configs)}, output={output}", flush=True
    )

    for variant, C in configs:
        for repeat in range(1, args.cv2_repeats + 1):
            assignments, _ = assignment_by_repeat[repeat]
            observed = np.isfinite(Y)
            for fold_num in range(1, args.folds + 1):
                key = (variant, int(C), repeat, fold_num)
                if key in done:
                    print(f"  CV2-B {variant} C={C} repeat={repeat} fold={fold_num}: already complete")
                    continue

                test_mask = assignments == fold_num
                train_mask = observed & ~test_mask
                test_rows, test_envs = np.where(test_mask)
                if len(test_rows) == 0:
                    raise RuntimeError(f"Scheme B CV2 repeat {repeat} fold {fold_num} has no test cells.")
                for sample_idx in np.unique(test_rows):
                    if not train_mask[sample_idx].any():
                        raise AssertionError(
                            f"CV2 line {sample_ids[sample_idx]} has no visible training phenotype."
                        )

                fit_rows = train_mask.any(axis=1)
                X_scaled, _, _ = _fit_x_scaler_on_rows(X, fit_rows)
                y_scalers = []
                Y_train_scaled = np.zeros_like(Y, dtype=np.float32)
                for e in range(4):
                    env_train = train_mask[:, e] & np.isfinite(Y[:, e])
                    if env_train.sum() < 2:
                        raise ValueError(f"Not enough Scheme B CV2 training observations for {ENV_NAMES[e]}.")
                    scaler_y = StandardScaler().fit(Y[env_train, e].reshape(-1, 1))
                    Y_train_scaled[env_train, e] = scaler_y.transform(
                        Y[env_train, e].reshape(-1, 1)
                    ).reshape(-1)
                    y_scalers.append(scaler_y)
                Y_train_scaled[~train_mask] = 0.0

                print(
                    f"  CV2-B {variant} C={C} repeat={repeat}/{args.cv2_repeats} "
                    f"fold={fold_num}/{args.folds} | train cells={int(train_mask.sum())} "
                    f"test cells={len(test_rows)}", flush=True
                )
                model, train_stats = _train_masked_context_model(
                    args=args, X_scaled=X_scaled, Y_scaled=Y_train_scaled,
                    target_train_mask=train_mask, device=device,
                    seed=args.seed + repeat * 1000 + fold_num,
                    variant=variant, chunk_size=C
                )
                pred_scaled = _predict_context_targets(
                    model, X_scaled, Y_train_scaled, train_mask,
                    test_rows, test_envs, args.batch_size, device
                )
                pred_original = np.empty_like(pred_scaled, dtype=np.float64)
                for e in np.unique(test_envs):
                    ix = np.flatnonzero(test_envs == e)
                    pred_original[ix] = y_scalers[int(e)].inverse_transform(
                        pred_scaled[ix].reshape(-1, 1)
                    ).reshape(-1)

                pred_rows = []
                for pos, (i, e) in enumerate(zip(test_rows, test_envs)):
                    available_context = [
                        ENV_NAMES[j] for j in range(4) if train_mask[i, j] and j != int(e)
                    ]
                    pred_rows.append({
                        "Config_ID": signature, "Protocol": "CV2",
                        "Scheme": "B_masked_phenotype_context",
                        "Variant": variant, "Chunk_Size_C": int(C),
                        "Repeat": int(repeat), "Fold": int(fold_num),
                        "Sample_Index": int(i), "Sample_ID": str(sample_ids[i]),
                        "Environment": ENV_NAMES[int(e)],
                        "Observed": float(Y[i, e]), "Predicted": float(pred_original[pos]),
                        "Residual_PredMinusObserved": float(pred_original[pos] - Y[i, e]),
                        "Absolute_Error": float(abs(pred_original[pos] - Y[i, e])),
                        "Squared_Error": float((pred_original[pos] - Y[i, e]) ** 2),
                        "Context_Environments": ";".join(available_context),
                        "N_Context_Environments": int(len(available_context)),
                    })
                new_pred = pd.DataFrame(pred_rows)
                if not pred_df.empty:
                    keep = ~(
                        (pred_df["Variant"].astype(str) == variant)
                        & (pd.to_numeric(pred_df["Chunk_Size_C"], errors="coerce") == int(C))
                        & (pd.to_numeric(pred_df["Repeat"], errors="coerce") == repeat)
                        & (pd.to_numeric(pred_df["Fold"], errors="coerce") == fold_num)
                    )
                    pred_df = pred_df.loc[keep].copy()
                pred_df = pd.concat([pred_df, new_pred], ignore_index=True)
                pred_df = pred_df.sort_values(
                    ["Variant", "Chunk_Size_C", "Repeat", "Fold", "Sample_Index", "Environment"]
                ).reset_index(drop=True)
                csv_write_atomic(pred_df, pred_path)

                fold_record = {
                    "Config_ID": signature, "Protocol": "CV2",
                    "Scheme": "B_masked_phenotype_context",
                    "Variant": variant, "Chunk_Size_C": int(C),
                    "Repeat": int(repeat), "Fold": int(fold_num),
                    "N_Training_Phenotype_Cells": int(train_mask.sum()),
                    "N_Test_Phenotype_Cells": int(test_mask.sum()),
                    "N_Training_Lines": int(fit_rows.sum()),
                    **train_stats,
                }
                if not fold_df.empty:
                    fold_df = fold_df.loc[~(
                        (fold_df["Variant"].astype(str) == variant)
                        & (pd.to_numeric(fold_df["Chunk_Size_C"], errors="coerce") == int(C))
                        & (pd.to_numeric(fold_df["Repeat"], errors="coerce") == repeat)
                        & (pd.to_numeric(fold_df["Fold"], errors="coerce") == fold_num)
                    )].copy()
                fold_df = pd.concat([fold_df, pd.DataFrame([fold_record])], ignore_index=True)
                fold_df = fold_df.sort_values(
                    ["Variant", "Chunk_Size_C", "Repeat", "Fold"]
                ).reset_index(drop=True)
                csv_write_atomic(fold_df, fold_path)

                env_records = []
                for e in range(4):
                    local = test_mask[:, e] & np.isfinite(Y[:, e])
                    if local.sum() < 2:
                        continue
                    pred_for_env = pred_original[np.asarray(test_envs) == e]
                    base = {
                        "Config_ID": signature, "Protocol": "CV2",
                        "Scheme": "B_masked_phenotype_context",
                        "Variant": variant, "Chunk_Size_C": int(C),
                        "Repeat": int(repeat), "Fold": int(fold_num),
                        "Environment": ENV_NAMES[e],
                    }
                    env_records.append(_metric_rows_for_environment(
                        Y[local, e], pred_for_env, base
                    ))
                if env_records:
                    if not env_fold_df.empty:
                        env_fold_df = env_fold_df.loc[~(
                            (env_fold_df["Variant"].astype(str) == variant)
                            & (pd.to_numeric(env_fold_df["Chunk_Size_C"], errors="coerce") == int(C))
                            & (pd.to_numeric(env_fold_df["Repeat"], errors="coerce") == repeat)
                            & (pd.to_numeric(env_fold_df["Fold"], errors="coerce") == fold_num)
                        )].copy()
                    env_fold_df = pd.concat([env_fold_df, pd.DataFrame(env_records)], ignore_index=True)
                    env_fold_df = env_fold_df.sort_values(
                        ["Variant", "Chunk_Size_C", "Repeat", "Fold", "Environment"]
                    ).reset_index(drop=True)
                    csv_write_atomic(env_fold_df, env_fold_path)

                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                done.add(key)

    if not pred_df.empty:
        repeat_df = _compute_repeat_metrics(pred_df)
        repeat_df.insert(0, "Config_ID", signature)
        repeat_df.insert(1, "Protocol", "CV2")
        repeat_df.insert(2, "Scheme", "B_masked_phenotype_context")
        csv_write_atomic(repeat_df, repeat_metrics_path)
        summary = _summarize_repeat_metrics(repeat_df)
        if not summary.empty:
            summary.insert(0, "Config_ID", signature)
            summary.insert(1, "Scheme", "B_masked_phenotype_context")
        csv_write_atomic(summary, summary_path)
    else:
        summary = pd.DataFrame()

    _save_json(output / "settings.json", {
        "Dataset": "Wheat599", "Protocol": "CV2",
        "Scheme": "B_masked_phenotype_context", "Config_ID": signature,
        "Environment_Order": ENV_NAMES, "Sample_Count": int(X.shape[0]),
        "SNP_Count": int(X.shape[1]), "CV2_Repeats": int(args.cv2_repeats),
        "Folds_Per_Repeat": int(args.folds), "Training_Epochs": int(args.max_epochs),
        "Early_Stopping": False,
        "Model": "PerfVAE ASCM genotype encoder + visible-phenotype context encoder + shared scalar masked-target head.",
        "Training": "Each observed training cell is a target example; its own phenotype is hidden from context. Other training-visible phenotypes form context; additional context cells are randomly hidden during training.",
        "Leakage_Control": "CV2 held-out phenotype cells are excluded from context, target loss, and scaler fitting for their environment.",
        "Context_Dropout": float(getattr(args, "context_dropout", 0.20)),
        "Input_Files": {"Genotype": str(geno_path), "Phenotypes": [str(p) for p in phenotype_paths]},
    })
    print(f"[Scheme B CV2] Finished. Results: {output}", flush=True)
    return summary


def run_loeo(args, X, Y, sample_ids, geno_path, phenotype_paths, device):
    """Scheme B LOEO: masked-cell recovery with source-environment phenotype context."""
    output = Path(args.out_dir) / "LOEO"
    output.mkdir(parents=True, exist_ok=True)
    signature = _config_signature_for_mode(args, "LOEO", X, Y, geno_path, phenotype_paths)
    fold_path = output / "fold_results.csv"
    pred_path = output / "oof_predictions.csv"
    manifest_path = output / "split_manifest.csv"
    summary_path = output / "summary_by_environment.csv"
    fold_df = _load_result_table(fold_path, args.resume, signature)
    pred_df = _load_result_table(pred_path, args.resume, signature)
    if not pred_df.empty:
        pred_df["Sample_ID"] = pred_df["Sample_ID"].astype(str)
    configs = make_config_grid(args)

    train_idx_fixed, test_idx_fixed = _fixed_genotype_train_test_split(
        X.shape[0], args.loeo_test_fraction, args.loeo_test_seed
    )
    is_test = np.zeros(X.shape[0], dtype=bool)
    is_test[test_idx_fixed] = True
    manifest_rows = []
    for heldout_idx, heldout_env in enumerate(ENV_NAMES):
        source_envs = [i for i in range(4) if i != heldout_idx]
        for sample_idx in range(X.shape[0]):
            manifest_rows.append({
                "Config_ID": signature, "Protocol": "LOEO_fixed_genotype_test_context",
                "HeldOutEnvironment": heldout_env, "Sample_Index": int(sample_idx),
                "Sample_ID": str(sample_ids[sample_idx]),
                "Genotype_Split": "test" if is_test[sample_idx] else "train",
                "Is_Test_Genotype": bool(is_test[sample_idx]),
                "Train_Environments": ";".join(ENV_NAMES[e] for e in source_envs),
                "HeldOut_Phenotype_Used_For_Training": False,
                "Test_Source_Phenotypes_Used_As_Context": bool(is_test[sample_idx]),
            })
    _compare_existing_manifest(manifest_path, pd.DataFrame(manifest_rows), args.resume)

    done_keys = set()
    if not fold_df.empty and "Repeat" in fold_df.columns:
        done_keys = {
            (str(r["Variant"]), int(r["Chunk_Size_C"]), str(r["HeldOutEnvironment"]), int(r["Repeat"]))
            for _, r in fold_df.iterrows()
        }
    print(
        f"\n[Scheme B LOEO masked-context] fixed test={len(test_idx_fixed)}/{X.shape[0]} "
        f"({args.loeo_test_fraction:.0%}); repeats={args.loeo_repeats}; output={output}",
        flush=True
    )

    for variant, C in configs:
        for heldout_idx, heldout_env in enumerate(ENV_NAMES):
            source_env_idxs = [i for i in range(4) if i != heldout_idx]
            fit_rows = np.zeros(X.shape[0], dtype=bool)
            fit_rows[train_idx_fixed] = True
            X_scaled, _, _ = _fit_x_scaler_on_rows(X, fit_rows)

            # Pooled scaling uses only training-genotype phenotypes in the three source environments.
            source_train_values = Y[np.ix_(train_idx_fixed, source_env_idxs)].astype(np.float32)
            source_train_values = source_train_values[np.isfinite(source_train_values)]
            if len(source_train_values) < 2:
                raise ValueError("Too few source-environment training phenotypes for pooled scaling.")
            y_scaler = StandardScaler().fit(source_train_values.reshape(-1, 1))

            Y_context_scaled = np.zeros_like(Y, dtype=np.float32)
            context_mask = np.zeros_like(Y, dtype=bool)
            train_target_mask = np.zeros_like(Y, dtype=bool)
            for env_idx in source_env_idxs:
                train_obs = train_idx_fixed[np.isfinite(Y[train_idx_fixed, env_idx])]
                test_obs = test_idx_fixed[np.isfinite(Y[test_idx_fixed, env_idx])]
                if len(train_obs):
                    Y_context_scaled[train_obs, env_idx] = y_scaler.transform(
                        Y[train_obs, env_idx].reshape(-1, 1)
                    ).reshape(-1)
                    context_mask[train_obs, env_idx] = True
                    train_target_mask[train_obs, env_idx] = True
                if len(test_obs):
                    Y_context_scaled[test_obs, env_idx] = y_scaler.transform(
                        Y[test_obs, env_idx].reshape(-1, 1)
                    ).reshape(-1)
                    context_mask[test_obs, env_idx] = True

            # The target environment is completely absent from training labels and context.
            Y_context_scaled[:, heldout_idx] = 0.0
            context_mask[:, heldout_idx] = False
            train_target_mask[test_idx_fixed, :] = False

            if train_target_mask[test_idx_fixed, :].any() or train_target_mask[:, heldout_idx].any() or context_mask[:, heldout_idx].any():
                raise RuntimeError("LOEO target or test-genotype leakage detected.")
            test_idx = test_idx_fixed[np.isfinite(Y[test_idx_fixed, heldout_idx])]
            if len(test_idx) < 3:
                raise ValueError(f"Fewer than 3 test phenotypes in held-out {heldout_env}.")

            for repeat in range(1, args.loeo_repeats + 1):
                key = (variant, int(C), heldout_env, repeat)
                if key in done_keys:
                    print(f"  LOEO-B {variant} C={C} held-out={heldout_env} repeat={repeat}: already complete")
                    continue
                run_seed = int(args.seed + 50000 + heldout_idx * 100 + repeat)
                print(
                    f"  LOEO-B {variant} C={C} held-out={heldout_env} repeat={repeat}/{args.loeo_repeats} "
                    f"seed={run_seed}; train_genotypes={len(train_idx_fixed)}, test_genotypes={len(test_idx)}; "
                    f"source_context={[ENV_NAMES[e] for e in source_env_idxs]}",
                    flush=True
                )
                model, train_stats = _train_masked_context_model(
                    args=args, X_scaled=X_scaled, Y_scaled=Y_context_scaled,
                    target_train_mask=train_target_mask, device=device,
                    seed=run_seed, variant=variant, chunk_size=C
                )
                target_envs = np.full(len(test_idx), heldout_idx, dtype=int)
                pred_scaled = _predict_context_targets(
                    model, X_scaled, Y_context_scaled, context_mask,
                    test_idx, target_envs, args.batch_size, device
                )
                pred_original = y_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).reshape(-1)
                y_true = Y[test_idx, heldout_idx].astype(np.float64)
                metrics, intervals = _bootstrap_metric_intervals(
                    y_true, pred_original, args.bootstrap_replicates,
                    seed=int(args.seed + 70000 + heldout_idx * 100 + repeat)
                )
                rec = {
                    "Config_ID": signature, "Protocol": "LOEO_fixed_genotype_test_context",
                    "Scheme": "B_masked_phenotype_context",
                    "Variant": variant, "Chunk_Size_C": int(C),
                    "HeldOutEnvironment": heldout_env, "Repeat": int(repeat),
                    "Run_Seed": run_seed,
                    "Train_Environments": ";".join(ENV_NAMES[e] for e in source_env_idxs),
                    "Prediction_Method": "Shared_masked_target_head_with_source_phenotype_context",
                    "N_Training_Genotypes": int(len(train_idx_fixed)),
                    "N_Test": int(len(y_true)), "N_Test_Genotypes": int(len(y_true)),
                    "N_Training_Phenotype_Cells": int(train_target_mask.sum()),
                    **metrics, **train_stats,
                }
                for metric, ci in intervals.items():
                    rec[metric + "_Bootstrap_SD"] = ci["std"]
                    rec[metric + "_Bootstrap_CI95_lower"] = ci["lower"]
                    rec[metric + "_Bootstrap_CI95_upper"] = ci["upper"]
                if not fold_df.empty:
                    fold_df = fold_df.loc[~(
                        (fold_df["HeldOutEnvironment"].astype(str) == heldout_env)
                        & (fold_df["Variant"].astype(str) == variant)
                        & (pd.to_numeric(fold_df["Chunk_Size_C"], errors="coerce") == int(C))
                        & (pd.to_numeric(fold_df["Repeat"], errors="coerce") == repeat)
                    )].copy()
                fold_df = pd.concat([fold_df, pd.DataFrame([rec])], ignore_index=True)
                fold_df = fold_df.sort_values(
                    ["Variant", "Chunk_Size_C", "HeldOutEnvironment", "Repeat"]
                ).reset_index(drop=True)
                csv_write_atomic(fold_df, fold_path)

                pred_rows = []
                for pos, sample_idx in enumerate(test_idx):
                    available_context = [
                        ENV_NAMES[e] for e in source_env_idxs if np.isfinite(Y[sample_idx, e])
                    ]
                    pred_rows.append({
                        "Config_ID": signature, "Protocol": "LOEO_fixed_genotype_test_context",
                        "Scheme": "B_masked_phenotype_context",
                        "Variant": variant, "Chunk_Size_C": int(C),
                        "HeldOutEnvironment": heldout_env, "Repeat": int(repeat),
                        "Run_Seed": run_seed, "Sample_Index": int(sample_idx),
                        "Sample_ID": str(sample_ids[sample_idx]), "Environment": heldout_env,
                        "Observed": float(y_true[pos]), "Predicted": float(pred_original[pos]),
                        "Predicted_Masked_Context": float(pred_original[pos]),
                        "Residual_PredMinusObserved": float(pred_original[pos] - y_true[pos]),
                        "Absolute_Error": float(abs(pred_original[pos] - y_true[pos])),
                        "Squared_Error": float((pred_original[pos] - y_true[pos]) ** 2),
                        "Context_Environments": ";".join(available_context),
                        "N_Context_Environments": int(len(available_context)),
                    })
                new_pred = pd.DataFrame(pred_rows)
                if not pred_df.empty:
                    keep = ~(
                        (pred_df["HeldOutEnvironment"].astype(str) == heldout_env)
                        & (pred_df["Variant"].astype(str) == variant)
                        & (pd.to_numeric(pred_df["Chunk_Size_C"], errors="coerce") == int(C))
                        & (pd.to_numeric(pred_df["Repeat"], errors="coerce") == repeat)
                    )
                    pred_df = pred_df.loc[keep].copy()
                pred_df = pd.concat([pred_df, new_pred], ignore_index=True)
                pred_df = pred_df.sort_values(
                    ["Variant", "Chunk_Size_C", "HeldOutEnvironment", "Repeat", "Sample_Index"]
                ).reset_index(drop=True)
                csv_write_atomic(pred_df, pred_path)
                done_keys.add(key)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    if not fold_df.empty:
        summary_df = _summarize_loeo_repeats(fold_df)
        csv_write_atomic(summary_df, summary_path)
    _save_json(output / "settings.json", {
        "Dataset": "Wheat599", "Protocol": "LOEO_fixed_genotype_test_context",
        "Scheme": "B_masked_phenotype_context", "Config_ID": signature,
        "Environment_Order": ENV_NAMES, "Sample_Count": int(X.shape[0]),
        "SNP_Count": int(X.shape[1]), "Training_Epochs": int(args.max_epochs),
        "LOEO_Repeats": int(args.loeo_repeats),
        "LOEO_Test_Fraction": float(args.loeo_test_fraction),
        "LOEO_Test_Genotypes": int(len(test_idx_fixed)),
        "LOEO_Train_Genotypes": int(len(train_idx_fixed)),
        "LOEO_Test_Split_Seed": int(args.loeo_test_seed), "Early_Stopping": False,
        "Loss_Weights": {"PRED": args.pred_weight, "RECON": args.recon_weight, "KL": args.kl_weight},
        "Batch_Size": int(args.batch_size), "Latent_Dim": int(args.latent_dim),
        "Shortcut_First_Hidden": 4096, "Configurations": configs,
        "Dropout": float(args.dropout), "Learning_Rate": float(args.lr), "Max_Learning_Rate": float(args.max_lr),
        "Model": "Shared scalar masked-phenotype recovery head conditioned on genotype and visible source-environment phenotypes.",
        "Test_Task": "Predict the held-out environment for test genotypes using their observed phenotypes from the other three environments as inference-time context.",
        "Target_Context_Separation": "For every training example the target environment is forcibly masked; at inference the requested target cell is forcibly masked again. Additional source-context cells are randomly dropped during training.",
        "Context_Availability": "This is phenotype-assisted cross-environment prediction, not genotype-only prediction. Test-genotype source-environment phenotypes are permitted as inference-time context but are never used in training or scaler fitting.",
        "Leakage_Control": "Test genotypes are excluded from every training loss. Held-out-environment phenotypes are excluded from training, scaling, and context. Source-environment phenotypes of test genotypes are used only as inference-time context.",
        "Prediction_Scale": "One pooled StandardScaler is fitted only to training-genotype phenotypes in the three source environments. Target-environment test phenotypes are never used for scaling. This assumes the source environments share comparable phenotype units; environment-specific target shifts cannot be calibrated without target labels.",
        "Context_Dropout": float(getattr(args, "context_dropout", 0.20)),
        "Input_Files": {"Genotype": str(geno_path), "Phenotypes": [str(p) for p in phenotype_paths]},
    })
    print(f"[Scheme B LOEO] Finished. Results: {output}", flush=True)
    return fold_df


def main():
    # All settings come from CONFIG above -- no command-line arguments.
    args = SimpleNamespace(**CONFIG)
    validate_config(args)
    if args.experiment_mode not in {"cv2", "loeo", "both"}:
        raise ValueError("CONFIG['experiment_mode'] must be 'cv2', 'loeo', or 'both'.")
    if args.cv2_repeats < 1:
        raise ValueError("CONFIG['cv2_repeats'] must be >= 1.")
    if getattr(args, "loeo_repeats", 0) < 1:
        raise ValueError("CONFIG['loeo_repeats'] must be >= 1.")
    if not (0.0 < getattr(args, "loeo_test_fraction", 0.10) < 0.5):
        raise ValueError("loeo_test_fraction must be between 0 and 0.5.")
    if not (0.0 < getattr(args, "loeo_test_fraction", 0.10) < 0.5):
        raise ValueError("CONFIG['loeo_test_fraction'] must be between 0 and 0.5.")
    if args.bootstrap_replicates < 20:
        raise ValueError("CONFIG['bootstrap_replicates'] should be >= 20.")
    seed_everything(args.seed)
    data_dir = Path(args.data_dir).expanduser().resolve()
    print("=" * 78)
    print("PerfVAE Wheat599 Scheme B | Masked phenotype-context CV2 + LOEO")
    print(f"Data directory: {data_dir}")
    print(f"Experiment mode: {args.experiment_mode}")
    print(f"Chunk sizes: {args.chunk_sizes}; design={args.design}; variants={args.variants}")
    print(f"Folds={args.folds}; CV2 repeats={args.cv2_repeats}; LOEO repeats={args.loeo_repeats}; "
          f"epochs={args.max_epochs}; no early stopping")
    print(f"Results root: {args.out_dir}")
    print(f"Loss weights: PRED={args.pred_weight}, RECON={args.recon_weight}, KL={args.kl_weight}", flush=True)
    print("=" * 78, flush=True)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False.")
        print(f"Visible CUDA device 0: {torch.cuda.get_device_name(0)}", flush=True)
    if Performer is None:
        raise ImportError("Missing performer-pytorch; install it in the environment.")

    X, Y, sample_ids, geno_path, phenotype_paths = load_wheat599_multi_environment(data_dir)
    _save_json(Path(args.out_dir) / "sample_alignment_audit.json", {
        "Genotype_File": str(geno_path),
        "Phenotype_Files": [str(p) for p in phenotype_paths],
        "Genotype_Rows": int(X.shape[0]),
        "Phenotype_Rows": [int(len(_read_phenotype_preserve_missing(p))) for p in phenotype_paths],
        "Genotype_Sample_IDs_Unique": bool(len(np.unique(sample_ids)) == len(sample_ids)),
        "Row_Counts_Match": True,
        "Important_Limitation": "The .Y files contain phenotype values without sample IDs; matching row counts does not independently prove row-order identity. The user must verify that all four .Y files preserve the exact genotype row order from the source VMGP data before interpreting results.",
        "No_Implicit_Truncation": True
    })
    print("\nPhenotype diagnostics (source .Y values; no test-set re-standardization):", flush=True)
    for e, env in enumerate(ENV_NAMES):
        vals = Y[np.isfinite(Y[:, e]), e].astype(float)
        print(f"  {env}: n={len(vals)}, mean={np.mean(vals):.6g}, sd={np.std(vals, ddof=1) if len(vals)>1 else float('nan'):.6g}, min={np.min(vals):.6g}, max={np.max(vals):.6g}", flush=True)
    print("Pairwise phenotype correlations:", flush=True)
    print(pd.DataFrame(Y, columns=ENV_NAMES).corr(method="pearson", min_periods=3).round(3).to_string(), flush=True)
    if X.shape[0] < args.folds * 3:
        raise ValueError(f"Only {X.shape[0]} genotype lines; insufficient for {args.folds}-fold CV2.")
    device = torch.device(args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu"
    ))
    summaries = {}
    if args.experiment_mode in {"cv2", "both"}:
        summaries["CV2"] = run_cv2(
            args, X, Y, sample_ids, geno_path, phenotype_paths, device
        )
    if args.experiment_mode in {"loeo", "both"}:
        summaries["LOEO"] = run_loeo(
            args, X, Y, sample_ids, geno_path, phenotype_paths, device
        )
    print("\nCompleted protocols:", ", ".join(summaries), flush=True)
    for name, result in summaries.items():
        if isinstance(result, pd.DataFrame) and not result.empty:
            print(f"\n{name} summary preview:")
            print(result.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
