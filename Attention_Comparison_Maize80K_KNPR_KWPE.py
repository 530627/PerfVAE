#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Maize1404 / QC+LD+physical 80k: Performer vs exact softmax Transformer).

Variant of PerfVAE_Attention_Comparison_Maize80K.py restricted to the two
target shapes KNPR and KWPE.

Default protocol matches the wheat attention comparison: fixed 150 epochs,
10-fold CV, no early stopping, final model. Both encoder and decoder attention
are replaced together. Edit CONFIG near the top. Run with no arguments.
"""
from __future__ import annotations
import gc
import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path
from types import SimpleNamespace
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

try:
    from performer_pytorch import Performer
except ImportError:
    Performer = None

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG = {
    # PLINK prefix, WITHOUT .bed/.bim/.fam suffix. Edit to actual local path.
    "bfile": str(SCRIPT_DIR / "data" / "maize80k_qc_ld_v2" / "maize80k_qc_ld_physical"),
    "trait_file": str(SCRIPT_DIR / "data" / "trait_fixed.txt"),
    "expected_markers": 80000,
    "traits": ["KNPR", "KWPE"],
    "attention_types": ["Performer", "Transformer"],
    "chunk_sizes": [32, 64, 128, 256],
    # Standard Transformer attention backend. False = eager matmul + softmax,
    # i.e. PyTorch cannot dispatch to the Flash / memory-efficient CUDA kernels.
    # The attention math is identical; only the kernel (and hence speed and
    # peak memory) differ. Performer is unaffected by this flag.
    "use_sdpa": False,
    # Same adaptive+position configuration as the wheat attention experiment.
    "weight_hidden": 64,
    "weight_temperature": 1.0,
    "folds": 10,
    "max_epochs": 150,
    "batch_size": 16,
    "seed": 44,
    "dropout": 0.4,
    "lr": 1e-5,
    "max_lr": 5e-4,
    "weight_decay": 1e-5,
    "latent_dim": 128,
    "performer_dim": 256,
    "device": "cuda",
    "out_dir": str(SCRIPT_DIR / "Attention_Comparison_Maize80K_KNPR_KWPE_b16_seed44"),
    "resume": True,
    "export_chunk_weights": False,
    "keep_checkpoints": False,
    "epoch_log_interval": 10,
    "no_plot": False,
    # Optional subset for a smoke test; 0 = all folds. Use a separate out_dir
    # for changed batch sizes, epoch counts, or chunk/attention grids.
    "fold": 0,
}


def log(s):
    print(s, flush=True)

# Resolved once at import time so the attention module and the metadata writer
# always agree on which exact-attention backend was actually used.
USE_SDPA = bool(CONFIG.get("use_sdpa", True))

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
    """Identical effective weights and reduction to the submitted code."""
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, x_recon, x, y_pred, y, mu, logvar, aux_logits=None, aux_targets=None):
        pred = self.mse(y_pred, y)
        recon = self.mse(x_recon, x)
        kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
        aux = torch.tensor(0.0, device=x.device)
        if aux_logits is not None and aux_targets is not None:
            aux = self.ce(aux_logits, aux_targets.long())
        return 1.5 * pred + recon + 0.01 * kl + 0.0 * aux



class StandardMultiHeadSelfAttention(nn.Module):
    """Exact softmax multi-head attention with Performer-matched dimensions.

    PyTorch scaled_dot_product_attention is used when available, unless
    CONFIG['use_sdpa'] is False. On supported CUDA/PyTorch builds SDPA can
    dispatch to memory-efficient/Flash kernels; disabling it forces the eager
    matmul + softmax path, which materialises the full N x N score matrix.
    """
    def __init__(self, dim, heads=4, dim_head=32, dropout=0.4):
        super().__init__()
        self.heads = int(heads)
        self.dim_head = int(dim_head)
        self.inner_dim = self.heads * self.dim_head
        # Separate projections mirror performer-pytorch's Q/K/V parameterization.
        self.to_q = nn.Linear(dim, self.inner_dim, bias=True)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=True)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=True)
        self.to_out = nn.Linear(self.inner_dim, dim, bias=True)
        self.output_dropout = nn.Dropout(dropout)
        self.scale = self.dim_head ** -0.5

    def forward(self, x):
        b, n, _ = x.shape
        q = self.to_q(x).reshape(b, n, self.heads, self.dim_head).transpose(1, 2)
        k = self.to_k(x).reshape(b, n, self.heads, self.dim_head).transpose(1, 2)
        v = self.to_v(x).reshape(b, n, self.heads, self.dim_head).transpose(1, 2)

        if USE_SDPA and hasattr(F, "scaled_dot_product_attention"):
            # Exact standard attention; PyTorch may use optimized CUDA kernels.
            out = F.scaled_dot_product_attention(
                q, k, v,
                # Match the source Performer block's post-attention output dropout.
                # The exact softmax weights themselves are not additionally dropped.
                dropout_p=0.0,
                is_causal=False,
            )
        else:
            # Eager path: full N x N score matrix, no fused CUDA kernel.
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v)

        out = out.transpose(1, 2).contiguous().reshape(b, n, self.inner_dim)
        return self.output_dropout(self.to_out(out))


class StandardTransformerBlock(nn.Module):
    """Pre-LN Transformer block with Performer-matched FFN/dropout structure."""
    def __init__(self, dim, heads=4, dim_head=32, dropout=0.4, ff_mult=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = StandardMultiHeadSelfAttention(
            dim=dim, heads=heads, dim_head=dim_head, dropout=dropout
        )
        self.norm2 = nn.LayerNorm(dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(dim, int(dim * ff_mult)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * ff_mult), dim),
        )

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


class StandardTransformerStack(nn.Module):
    def __init__(self, dim, depth=2, heads=4, dim_head=32, dropout=0.4):
        super().__init__()
        self.layers = nn.ModuleList([
            StandardTransformerBlock(
                dim=dim, heads=heads, dim_head=dim_head, dropout=dropout
            )
            for _ in range(depth)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def build_attention_stack(attention_type, dim, depth, heads, dim_head,
                          dropout, init_seed):
    """Build attention in an isolated RNG stream.

    This prevents attention-specific parameter initialization from changing
    the initialization of shared shortcut/VAE/predictor/decoder parameters.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(init_seed))
        if attention_type == "Performer":
            if Performer is None:
                raise ImportError(
                    "Performer attention requires performer-pytorch. "
                    "Install it with: pip install performer-pytorch"
                )
            module = Performer(
                dim=dim, depth=depth, heads=heads, dim_head=dim_head,
                ff_dropout=dropout, attn_dropout=dropout, causal=False
            )
        elif attention_type == "Transformer":
            module = StandardTransformerStack(
                dim=dim, depth=depth, heads=heads,
                dim_head=dim_head, dropout=dropout
            )
        else:
            raise ValueError(f"Unknown attention_type: {attention_type}")
    return module


class AdaptiveChunkedSNP_Encoder(nn.Module):
    """Fixed SNP chunks with optional sample-dependent weights and positions.

    The attention stack can be Performer or standard softmax Transformer.

    Learned chunk importance is NOT a learned chunk boundary/length and is NOT
    itself evidence of causal SNP function.
    """
    def __init__(self, snp_dim, chunk_size=256, performer_dim=256, dropout=0.4,
                 adaptive_weighting=False, learnable_position=False,
                 weight_hidden=64, weight_temperature=1.0,
                 attention_type="Performer"):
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
            # in Performer and Transformer runs, enabling a fair comparison.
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

        self.attention_type = str(attention_type)
        self.attention = build_attention_stack(
            attention_type=self.attention_type, dim=self.chunk_size,
            depth=2, heads=4, dim_head=32, dropout=dropout,
            init_seed=torch.initial_seed() + 101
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
        features, while the normalized chunks enter the selected attention stack.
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
        h = self.attention(h)
        h = h.transpose(1, 2)
        pooled = torch.cat(
            [self.avg_pool(h).squeeze(-1), self.max_pool(h).squeeze(-1)], dim=1
        )
        return self.output_projection(pooled)


# Both attention types use the SAME non-attention modules:
# sample-adaptive chunk weighting + learnable chunk positional embeddings.
VARIANTS = {
    "Performer": (True, True),
    "Transformer": (True, True),
}


def make_config_grid(args):
    """Cartesian product of attention type and SNP chunk size."""
    chunks = sorted(args.chunk_sizes)
    return [(attention_type, c)
            for attention_type in args.attention_types
            for c in chunks]



class AdaptiveChunkedSNP_Decoder(nn.Module):
    def __init__(self, latent_dim, snp_dim, chunk_size=256, performer_dim=256,
                 dropout=0.4, attention_type="Performer"):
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
        self.attention_type = str(attention_type)
        self.attention = build_attention_stack(
            attention_type=self.attention_type, dim=self.chunk_size,
            depth=2, heads=4, dim_head=32, dropout=dropout,
            init_seed=torch.initial_seed() + 202
        )
        self.final_head = nn.Linear(self.chunk_size, self.chunk_size)
        # Kept to match the submitted model, even though its loss weight is zero.
        self.aux_classifier = nn.Linear(self.chunk_size, 3 * self.chunk_size)

    def forward(self, z, sample_indices=None):
        b = z.size(0)
        h = self.latent_proj(z)
        h = self.to_seq(h).reshape(b, self.num_chunks, self.chunk_size)
        h = self.attention(h)
        x_recon = self.final_head(h).reshape(b, -1)[:, :self.snp_dim]
        aux_logits = None
        if sample_indices is not None:
            aux_logits = self.aux_classifier(h).reshape(b, -1, 3)
            aux_logits = aux_logits[:, sample_indices, :].reshape(-1, 3)
        return x_recon, aux_logits


class EnhancedGeneticModel(nn.Module):
    def __init__(self, snp_dim, chunk_size=256, latent_dim=128, performer_dim=256,
                 dropout=0.4, adaptive_weighting=False, learnable_position=False,
                 weight_hidden=64, weight_temperature=1.0,
                 attention_type="Performer"):
        super().__init__()
        self.snp_encoder = AdaptiveChunkedSNP_Encoder(
            snp_dim, chunk_size=chunk_size, performer_dim=performer_dim,
            dropout=dropout, adaptive_weighting=adaptive_weighting,
            learnable_position=learnable_position,
            weight_hidden=weight_hidden, weight_temperature=weight_temperature,
            attention_type=attention_type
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
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.BatchNorm1d(64), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(64, 1)
        )
        self.decoder = AdaptiveChunkedSNP_Decoder(
            latent_dim, snp_dim, chunk_size=chunk_size,
            performer_dim=performer_dim, dropout=dropout,
            attention_type=attention_type
        )

    def reparameterize(self, mu, logvar):
        if self.training:
            return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return mu

    def forward(self, x, sample_indices=None):
        h_attention = self.snp_encoder(x)
        h_shortcut = self.linear_shortcut(x)
        h = torch.cat([h_attention, h_shortcut], dim=1)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        y_pred = self.predictor(z)
        x_recon, aux_logits = self.decoder(z, sample_indices)
        return x_recon, y_pred, mu, logvar, aux_logits


def get_traits(path):
    """Read whitespace/tab/comma trait table; require an explicit identifier column."""
    with open(path, 'r', encoding='utf-8-sig') as fh:
        head = fh.readline()
    sep = '\t' if '\t' in head else (',' if ',' in head else r'\s+')
    df = pd.read_csv(path, sep=sep, engine='python', dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    if '<Trait>' in df.columns:
        id_col = '<Trait>'
    else:
        candidates = [c for c in df.columns if c.lower() in ('iid', 'id', 'sampleid', 'line', 'lineid', 'taxa')]
        if len(candidates) != 1:
            raise ValueError(f'Cannot identify phenotype IID column. Found: {df.columns.tolist()}')
        id_col = candidates[0]
    if df[id_col].isna().any():
        raise ValueError('Missing phenotype IID values')
    df[id_col] = df[id_col].astype(str).str.strip()
    if df[id_col].eq('').any() or df[id_col].duplicated().any():
        duplicates = df.loc[df[id_col].duplicated(), id_col].head(5).tolist()
        raise ValueError(f'Phenotype ID column must be nonempty and unique; duplicate examples={duplicates}')
    return df, id_col


def load_aligned(bfile, trait_file, trait, *, expected_markers=80000):
    """Keep only lines with measured trait and PLINK genotype; preserve PLINK sample ordering."""
    try:
        from pandas_plink import read_plink1_bin
    except ImportError as exc:
        raise ImportError('Install pandas-plink before reading the maize panel') from exc
    prefix = str(bfile)
    for suffix in ('.bed', '.bim', '.fam'):
        if not Path(prefix + suffix).is_file():
            raise FileNotFoundError(prefix + suffix)
    bim = pd.read_csv(prefix + '.bim', sep=r'\s+', header=None, usecols=[0, 1, 3], dtype={0: str, 1: str, 3: 'int64'})
    if len(bim) != expected_markers:
        raise ValueError(f'Expected {expected_markers:,} SNPs but BIM contains {len(bim):,}. Check stage 1.')
    fam = pd.read_csv(prefix + '.fam', sep=r'\s+', header=None, usecols=[0, 1], dtype=str)
    iid = fam.iloc[:, 1].astype(str).str.strip()
    if iid.duplicated().any():
        raise ValueError('PLINK .fam has duplicate IID values; use unique FID/IID join rather than IID-only matching.')
    bed = Path(prefix + '.bed')
    with bed.open('rb') as fh:
        header = fh.read(3)
    expected_bytes = 3 + len(bim) * ((len(iid) + 3) // 4)
    if header != bytes((0x6c, 0x1b, 0x01)) or bed.stat().st_size != expected_bytes:
        raise ValueError(f'Invalid SNP-major BED or size mismatch: expected {expected_bytes:,} bytes')
    pheno, id_col = get_traits(trait_file)
    if trait not in pheno.columns:
        lookup = {c.lower(): c for c in pheno.columns}
        if trait.lower() in lookup:
            trait = lookup[trait.lower()]
        else:
            raise ValueError(f'Trait {trait} not present. Columns: {pheno.columns.tolist()}')
    phenotype = pd.Series(pd.to_numeric(pheno[trait], errors='coerce').to_numpy(), index=pheno[id_col])
    match = iid.map(phenotype)
    valid = np.isfinite(match.to_numpy(dtype=np.float64))
    rows = np.flatnonzero(valid)
    if len(rows) < 30:
        raise ValueError(f'Only {len(rows)} matched, nonmissing samples for {trait}; inspect IID format/trait data.')
    targets = match.iloc[rows].to_numpy(dtype=np.float32).reshape(-1, 1)
    log(f'[MATCH] {trait}: PLINK samples={len(iid)}, phenotype rows={len(pheno)}, '
        f'with measured matched trait={len(rows)}, SNPs={len(bim):,}')
    G = read_plink1_bin(prefix + '.bed', prefix + '.bim', prefix + '.fam', verbose=False)
    if len(G.sample) != len(iid) or len(G.variant) != len(bim):
        raise RuntimeError('pandas-plink sample/variant dimensions disagree with .fam/.bim.')
    # Verify ordering instead of silently assuming it when aligning phenotypes.
    g_ids = [str(s).strip() for s in (G.coords['iid'].values if 'iid' in G.coords else G.sample.values)]
    if g_ids != iid.tolist():
        raise RuntimeError('pandas-plink sample order does not match .fam IIDs; check FID/IID mapping.')
    if 'snp' in G.coords and [str(s) for s in G.coords['snp'].values] != bim.iloc[:, 1].tolist():
        raise RuntimeError('pandas-plink SNP order differs from BIM')
    # Read only the QC-pruned, 80k PLINK data, not the 11.8M parent file.
    X = np.asarray(G.isel(sample=rows).values, dtype=np.float32)
    if X.shape != (len(rows), expected_markers):
        raise RuntimeError(f'Unexpected genotype matrix shape: {X.shape}')
    X[~np.isfinite(X)] = np.nan
    for start in range(0, X.shape[1], 4096):
        a = X[:, start:start + 4096]
        if not np.all(np.isnan(a) | (a == 0) | (a == 1) | (a == 2)):
            raise ValueError('PLINK genotype contains values outside 0/1/2/NaN')
    if not np.isfinite(targets).all():
        raise ValueError('Nonfinite phenotype after float32 conversion')
    del G
    gc.collect()
    return X, targets, [iid.iloc[i] for i in rows], bim, trait


def impute_train_test(X_tr, X_te, block=4096):
    """Most-frequent genotype (0,1,2) imputation using TRAIN fold only.

    Equivalent to sklearn SimpleImputer(strategy='most_frequent') on conventional
    PLINK dosages, except that all-missing training-fold markers are set to zero
    (and not silently removed). Avoids sklearn's many-column memory overhead.
    """
    p = X_tr.shape[1]
    for start in range(0, p, block):
        stop = min(p, start + block)
        a = X_tr[:, start:stop]
        b = X_te[:, start:stop]
        # Input PLINK encoding is allele dosage 0/1/2 or NaN.
        # np.argmax breaks frequency ties in favor of 0, as SimpleImputer does.
        counts = np.stack([(a == i).sum(axis=0) for i in (0, 1, 2)], axis=0)
        mode = counts.argmax(axis=0).astype(np.float32)
        r, c = np.where(np.isnan(a))
        a[r, c] = mode[c]
        r, c = np.where(np.isnan(b))
        b[r, c] = mode[c]
    return X_tr, X_te


def make_fold_tensors(X, y, tr_idx, te_idx):
    # Recompute from raw genotypes each fold, without test-derived imputation/scaling.
    X_tr = np.array(X[tr_idx], dtype=np.float32, copy=True)
    X_te = np.array(X[te_idx], dtype=np.float32, copy=True)
    X_tr, X_te = impute_train_test(X_tr, X_te)
    scaler_X, scaler_y = MinMaxScaler(feature_range=(-1, 1), copy=False), StandardScaler()
    X_tr = scaler_X.fit_transform(X_tr)
    X_te = scaler_X.transform(X_te)
    y_tr = scaler_y.fit_transform(y[tr_idx])
    y_te = scaler_y.transform(y[te_idx])
    return (torch.from_numpy(np.ascontiguousarray(X_tr)), torch.from_numpy(np.ascontiguousarray(y_tr.astype(np.float32))),
            torch.from_numpy(np.ascontiguousarray(X_te)), torch.from_numpy(np.ascontiguousarray(y_te.astype(np.float32))), scaler_y)


@torch.inference_mode()
def chunk_weight_diagnostics_resident(model,X,batch_size,export_path=None):
    encoder=model.snp_encoder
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



def csv_write_atomic(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp.csv')
    df.to_csv(temp, index=False, encoding='utf-8-sig')
    os.replace(temp, path)


def json_write_atomic(data, path):
    path = Path(path)
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return 'not installed'


def file_signature(path):
    p = Path(path).resolve()
    st = p.stat()
    return {'path': str(p), 'size': st.st_size, 'mtime_ns': st.st_mtime_ns}


def get_device(args):
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; check your PyTorch/CUDA installation')
        torch.cuda.set_device(device.index if device.index is not None else 0)
        device = torch.device('cuda', torch.cuda.current_device())
    return device


def settings_for(args, trait, ids, X, device):
    # Fold selector and logging/output-only settings may change without mixing protocols.
    excluded = {'fold', 'traits', 'out_dir', 'resume', 'no_plot', 'epoch_log_interval'}
    config = {k: v for k, v in vars(args).items() if k not in excluded}
    config.update({
        'dataset': 'Maize1404', 'trait': trait, 'shape': list(X.shape),
        'data_files': [file_signature(str(args.bfile) + ext) for ext in ('.bed','.bim','.fam')]
                      + [file_signature(args.trait_file)],
        'iid_order_sha256': hashlib.sha256(json.dumps(ids, ensure_ascii=False).encode()).hexdigest(),
        # Hash executable code outside CONFIG so editing the fold selector/logging
        # does not invalidate an otherwise identical experiment.
        'code_sha256': hashlib.sha256(Path(__file__).read_text(encoding='utf-8').split('CONFIG = {',1)[0].encode()
                                      + Path(__file__).read_text(encoding='utf-8').split('\n}\n',1)[1].encode()).hexdigest(),
        'torch': str(torch.__version__), 'cuda': torch.version.cuda,
        'performer_pytorch': package_version('performer-pytorch'),
        'pandas_plink': package_version('pandas-plink'),
        'scikit_learn': package_version('scikit-learn'),
        'numpy': np.__version__,
        'hardware': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        'attention_depth': 2, 'attention_heads': 4, 'head_dim': 32,
        'adaptive_weighting': True, 'learnable_position': True,
        'early_stopping': False, 'validation_split': False, 'model_selection': 'final_epoch',
        'loss': {'prediction':1.5,'reconstruction':1.0,'KL':0.01,'auxiliary':0.0},
        'preprocessing': 'existing 80k panel; IID matching; train-only modal imputation and scaling',
        'precision': ('FP32; standard attention via eager matmul+softmax (SDPA disabled)'
                      if not USE_SDPA else
                      'FP32; standard attention via PyTorch SDPA if available'),
        'memory_metric': 'peak allocated GPU bytes during training including resident data/model/optimizer',
        'timing_metric': 'synchronized epoch wall time, excludes preprocessing/evaluation/exports',
    })
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
    return dict(config, Config_ID=signature)


def train_epoch(model, loss_fn, X, y, optimizer, scheduler, batch_size, epoch_seed):
    model.train()
    # Explicit per-epoch generator: identical minibatch order across attention
    # mechanisms regardless of their different internal RNG consumption.
    gen = torch.Generator(device=X.device).manual_seed(epoch_seed)
    order = torch.randperm(len(X), device=X.device, generator=gen)
    if len(order) % batch_size == 1:
        order = order[:-1]
    total = torch.zeros((), device=X.device)
    seen = 0
    for start in range(0, len(order), batch_size):
        ix = order[start:start+batch_size]
        bx, by = X[ix], y[ix]
        optimizer.zero_grad(set_to_none=True)
        xr, yp, mu, lv, _ = model(bx)
        loss = loss_fn(xr, bx, yp, by, mu, lv)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total += loss.detach() * len(ix)
        seen += len(ix)
    avg = float((total / seen).item())
    if not math.isfinite(avg):
        raise FloatingPointError('Nonfinite training loss; aborting this fold')
    return avg


@torch.inference_mode()
def evaluate(model, loss_fn, X, y, batch_size):
    model.eval()
    total = torch.zeros((), device=X.device)
    preds = []
    for start in range(0, len(X), batch_size):
        bx, by = X[start:start+batch_size], y[start:start+batch_size]
        xr, yp, mu, lv, _ = model(bx)
        total += loss_fn(xr, bx, yp, by, mu, lv) * len(bx)
        preds.append(yp.flatten())
    p = torch.cat(preds).cpu().numpy().astype(np.float64)
    t = y.flatten().cpu().numpy().astype(np.float64)
    loss = float((total / len(X)).item())
    if not np.isfinite(p).all() or not math.isfinite(loss):
        raise FloatingPointError('Nonfinite evaluation output')
    r = float(np.corrcoef(t, p)[0,1]) if np.std(t)>1e-8 and np.std(p)>1e-8 else np.nan
    sst = np.sum((t-t.mean())**2)
    r2 = float(1-np.sum((t-p)**2)/sst) if sst>1e-12 else np.nan
    return loss, r, r2, p, t


def run_fold(args, X, y, ids, trait, variant, C, fold, tr, te, device, output, signature):
    fold_seed = args.seed + fold
    seed_everything(fold_seed)
    assert not np.intersect1d(tr, te).size
    Xtr, Ytr, Xte, Yte, sy = make_fold_tensors(X, y, tr, te)
    Xtr, Ytr, Xte, Yte = [a.to(device) for a in (Xtr, Ytr, Xte, Yte)]
    steps = len(tr)//args.batch_size + int(len(tr)%args.batch_size>1)
    if steps < 1:
        raise ValueError('No valid training minibatches')
    model = EnhancedGeneticModel(
        snp_dim=X.shape[1], chunk_size=C, latent_dim=args.latent_dim,
        performer_dim=args.performer_dim, dropout=args.dropout,
        adaptive_weighting=True, learnable_position=True,
        weight_hidden=args.weight_hidden, weight_temperature=args.weight_temperature,
        attention_type=variant).to(device)
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    attention_params = sum(p.numel() for stack in (model.snp_encoder.attention, model.decoder.attention)
                           for p in stack.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.max_lr,
                  epochs=args.max_epochs, steps_per_epoch=steps)
    loss_fn = GeneticAwareLoss().to(device)
    flush_gpu(device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    epoch_times = []
    losses = []
    for epoch in range(1, args.max_epochs+1):
        flush_gpu(device)
        start = time.perf_counter()
        avg = train_epoch(model, loss_fn, Xtr, Ytr, optimizer, scheduler,
                          args.batch_size, fold_seed * 100000 + epoch)
        flush_gpu(device)
        epoch_times.append(time.perf_counter()-start)
        losses.append(avg)
        if epoch == 1 or epoch % args.epoch_log_interval == 0 or epoch == args.max_epochs:
            log(f'[{trait}/{variant}/C{C}/F{fold}] epoch {epoch}/{args.max_epochs} '
                f'loss={avg:.6f} time={epoch_times[-1]:.2f}s')
    # Capture training-only peak before testing, diagnostics and checkpoints.
    peak = torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else np.nan
    peak_reserved = torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else np.nan
    optimizer.zero_grad(set_to_none=True)
    train_loss, train_r, train_r2, _, _ = evaluate(model, loss_fn, Xtr, Ytr, args.batch_size)
    flush_gpu(device)
    start = time.perf_counter()
    test_loss, r, r2, p, t = evaluate(model, loss_fn, Xte, Yte, args.batch_size)
    flush_gpu(device)
    test_time = time.perf_counter()-start
    observed = sy.inverse_transform(t.reshape(-1,1)).ravel()
    predicted = sy.inverse_transform(p.reshape(-1,1)).ravel()
    stem = f'{variant}_C{C}_Fold{fold:02d}'
    csv_write_atomic(pd.DataFrame({'Attention_Type':variant,'Chunk_Size_C':C,'Fold':fold,
         'Sample_Index_0Based':te, 'Sample_ID':[ids[i] for i in te],
         'y_true':observed,'y_pred':predicted}), output/'predictions'/f'{stem}.csv')
    csv_write_atomic(pd.DataFrame({'Epoch':range(1,args.max_epochs+1),'Train_Loss':losses,
                                   'Epoch_Time_s':epoch_times}), output/'epoch_logs'/f'{stem}.csv')
    weight_path = output/'chunk_importance'/f'{stem}.csv' if args.export_chunk_weights else None
    wstd, went = chunk_weight_diagnostics_resident(model, Xte, args.batch_size, weight_path)
    if args.keep_checkpoints:
        path = output/'checkpoints'/f'{stem}_FinalEpoch.pt'
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)
    return {'Config_ID':signature,'Dataset':'Maize1404','Trait':trait,
            'Variant':variant,'Attention_Type':variant,'Chunk_Size_C':C,'Fold':fold,
            'SNP_Dimension_D':X.shape[1],'Num_Chunks_N':math.ceil(X.shape[1]/C),
            'Padding_P':(-X.shape[1])%C,'Train_N':len(tr),'Test_N':len(te),
            'Batch_Size':args.batch_size,'Fold_Seed':fold_seed,
            'Adaptive_Weighting':True,'Learnable_Positional_Encoding':True,
            'Pearson':r,'R2':r2,'RMSE':float(np.sqrt(np.mean((observed-predicted)**2))),
            'MAE':float(np.mean(np.abs(observed-predicted))),
            'Test_Loss':test_loss,'Train_Loss':train_loss,'Train_Pearson':train_r,'Train_R2':train_r2,
            'Training_Time_s':sum(epoch_times),'Epoch_Time_mean_s':float(np.mean(epoch_times)),
            'Peak_GPU_Memory_MB':peak,'Peak_GPU_Reserved_MB':peak_reserved,
            'Test_Evaluation_Time_s':test_time,'Test_Evaluation_ms_per_sample':1000*test_time/len(te),
            'Total_Params_M':params/1e6,'Trainable_Params_M':trainable/1e6,
            'Attention_Stack_Params_M':attention_params/1e6,
            'Chunk_Weight_Std':wstd,'Chunk_Weight_Entropy':went,
            'Model_Epoch':args.max_epochs,'Epochs_Run':args.max_epochs,'Early_Stopped':False}


def make_summary(df, folds):
    metrics = ['Pearson','R2','RMSE','MAE','Train_Pearson','Train_R2','Training_Time_s',
               'Epoch_Time_mean_s','Peak_GPU_Memory_MB','Peak_GPU_Reserved_MB',
               'Test_Evaluation_ms_per_sample','Chunk_Weight_Std','Chunk_Weight_Entropy']
    rows = []
    for (trait, att, C), g in df.groupby(['Trait','Attention_Type','Chunk_Size_C']):
        row = {'Dataset':'Maize1404','Trait':trait,'Variant':att,'Attention_Type':att,
               'Chunk_Size_C':C,'Completed_Folds':len(g),'Expected_Folds':folds,
               'Complete':len(g)==folds,'Pearson_Valid_Folds':int(g.Pearson.notna().sum())}
        for name in metrics:
            row[name+'_mean'] = g[name].mean()
            row[name+'_std'] = g[name].std(ddof=1)
        for name in ['SNP_Dimension_D','Num_Chunks_N','Padding_P','Total_Params_M',
                     'Trainable_Params_M','Attention_Stack_Params_M','Batch_Size']:
            row[name] = g[name].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def paired_comparison(df):
    # Only identical trait/chunk/fold pairs are compared; partial runs stay partial.
    keys = ['Trait','Chunk_Size_C','Fold']
    names = ['Pearson','R2','Epoch_Time_mean_s','Peak_GPU_Memory_MB']
    p = df.loc[df.Attention_Type=='Performer', keys+names]
    t = df.loc[df.Attention_Type=='Transformer', keys+names]
    pair = p.merge(t, on=keys, suffixes=('_Performer','_Transformer'), validate='one_to_one')
    for name in ['Pearson','R2']:
        pair[name+'_Delta_P_minus_T'] = pair[name+'_Performer']-pair[name+'_Transformer']
    pair['Epoch_Speedup_T_over_P'] = pair.Epoch_Time_mean_s_Transformer / pair.Epoch_Time_mean_s_Performer
    pair['Memory_Reduction_pct'] = 100*(1-pair.Peak_GPU_Memory_MB_Performer / pair.Peak_GPU_Memory_MB_Transformer)
    return pair


def plots(summary, output):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        log('matplotlib missing: skip plots')
        return
    for metric, label, filename in [
        ('Pearson','Pearson r (mean ± SD)','Pearson_by_chunk_size'),
        ('R2','R² (mean ± SD)','R2_by_chunk_size'),
        ('Epoch_Time_mean_s','Training time per epoch (s)','Epoch_time_by_chunk_size'),
        ('Peak_GPU_Memory_MB','Peak allocated GPU memory (MiB)','GPU_memory_by_chunk_size')]:
        fig, ax = plt.subplots(figsize=(6.5,4.3))
        plotted = False
        for att, g in summary.groupby('Attention_Type'):
            g = g.sort_values('Chunk_Size_C').dropna(subset=[metric+'_mean'])
            if g.empty:
                continue
            ax.errorbar(g.Chunk_Size_C, g[metric+'_mean'], yerr=g[metric+'_std'].fillna(0),
                        marker='o', capsize=3,label=att)
            plotted=True
        if plotted:
            ticks=sorted(summary.Chunk_Size_C.unique())
            ax.set_xscale('log',base=2); ax.set_xticks(ticks); ax.set_xticklabels(ticks)
            ax.set_xlabel('SNP chunk size C'); ax.set_ylabel(label)
            ax.set_title(f"Maize1404 / {summary.Trait.iloc[0]}" + ('' if summary.Complete.all() else ' (partial)'))
            ax.grid(alpha=.2); ax.legend(frameon=False); fig.tight_layout()
            fig.savefig(output/f'{filename}.png',dpi=650,bbox_inches='tight')
            fig.savefig(output/f'{filename}.pdf',bbox_inches='tight')
        plt.close(fig)


def save_results(rows, args, output):
    df = pd.DataFrame(rows).sort_values(['Attention_Type','Chunk_Size_C','Fold'])
    csv_write_atomic(df, output/'fold_results.csv')
    summary = make_summary(df, args.folds)
    csv_write_atomic(summary, output/'summary.csv')
    pairs = paired_comparison(df)
    csv_write_atomic(pairs, output/'paired_fold_comparison.csv')
    columns=['Pearson_Delta_P_minus_T','R2_Delta_P_minus_T','Epoch_Speedup_T_over_P','Memory_Reduction_pct']
    if not pairs.empty:
        group=pairs.groupby(['Trait','Chunk_Size_C'])
        s=group[columns].agg(['mean','std'])
        s.columns=['_'.join(x) for x in s.columns]
        s['Paired_Folds']=group.size()
        csv_write_atomic(s.reset_index(),output/'paired_summary.csv')
    return summary


def run_trait(args, X, y, ids, trait, device):
    output = Path(args.out_dir)/f'Maize1404_{safe_name(trait)}'
    output.mkdir(parents=True,exist_ok=True)
    settings = settings_for(args,trait,ids,X,device)
    signature = settings['Config_ID']
    settings_path = output/'settings.json'
    fold_path = output/'fold_results.csv'
    if settings_path.exists():
        if json.loads(settings_path.read_text(encoding='utf-8'))['Config_ID'] != signature:
            raise ValueError(f'Incompatible settings in {output}; use a new out_dir')
    elif fold_path.exists():
        raise ValueError('Existing fold results have no settings.json; use a new out_dir')
    json_write_atomic(settings, settings_path)
    rows=[]
    if fold_path.exists():
        if not args.resume:
            raise FileExistsError(f'{fold_path} exists; enable resume or use another out_dir')
        old=pd.read_csv(fold_path)
        if set(old.Config_ID.astype(str))!={signature} or old.duplicated(['Attention_Type','Chunk_Size_C','Fold']).any():
            raise ValueError('Existing results incompatible or contain duplicate folds')
        rows=old.to_dict('records')
    done={(r['Attention_Type'],int(r['Chunk_Size_C']),int(r['Fold'])) for r in rows}
    splits=list(KFold(n_splits=args.folds,shuffle=True,random_state=args.seed).split(X))
    membership=np.zeros(len(X),dtype=int)
    for fold, (_,te) in enumerate(splits,1): membership[te]=fold
    csv_write_atomic(pd.DataFrame({'Sample_Index_0Based':np.arange(len(X)),'Sample_ID':ids,
                                  'Test_Fold':membership}),output/'cv_splits.csv')
    for att,C in make_config_grid(args):
        log(f'[{trait}] {att} C={C} N={math.ceil(X.shape[1]/C)} padding={(-X.shape[1])%C}')
        for fold,(tr,te) in enumerate(splits,1):
            if args.fold and args.fold!=fold: continue
            if (att,C,fold) in done:
                if not (output/'predictions'/f'{att}_C{C}_Fold{fold:02d}.csv').exists():
                    raise FileNotFoundError('Completed fold missing prediction CSV; inspect output directory')
                log(f'  Fold {fold}: already complete'); continue
            try:
                row=run_fold(args,X,y,ids,trait,att,C,fold,tr,te,device,output,signature)
            except torch.cuda.OutOfMemoryError as exc:
                log(f'[OOM] {trait}/{att}/C{C}/fold{fold}: batch={args.batch_size}. '
                    'Use a larger GPU or reduce batch size for BOTH methods in a NEW output directory.')
                raise RuntimeError('OOM: no silent batch-size fallback or attention substitution') from exc
            finally:
                gc.collect()
                if device.type=='cuda': torch.cuda.empty_cache()
            rows.append(row); done.add((att,C,fold))
            save_results(rows,args,output)
            log(f"[RESULT] {trait}/{att}/C{C}/F{fold}: r={row['Pearson']:.5f}, R2={row['R2']:.5f}, "
                f"epoch={row['Epoch_Time_mean_s']:.2f}s, peak={row['Peak_GPU_Memory_MB']:.1f} MiB")
    summary=save_results(rows,args,output)
    pred=[]
    for att,C,fold in sorted(done):
        f=output/'predictions'/f'{att}_C{C}_Fold{fold:02d}.csv'
        g=pd.read_csv(f,dtype={'Sample_ID':str},keep_default_na=False)
        te=splits[fold-1][1]
        if (g.Sample_Index_0Based.tolist()!=te.tolist() or g.Sample_ID.tolist()!=[ids[i] for i in te]
                or not (g.Attention_Type==att).all() or not (g.Chunk_Size_C==C).all() or not (g.Fold==fold).all()):
            raise ValueError(f'OOF fold sample/config mismatch: {f}')
        pred.append(g)
    if pred:
        oof=pd.concat(pred,ignore_index=True)
        if oof.duplicated(['Attention_Type','Chunk_Size_C','Sample_Index_0Based']).any():
            raise ValueError('Duplicate OOF predictions')
        csv_write_atomic(oof,output/'oof_predictions.csv')
    if not args.no_plot: plots(summary,output)
    return summary


def validate(args):
    if not args.traits or len(set(t.lower() for t in args.traits))!=len(args.traits):
        raise ValueError('traits must be nonempty and unique')
    if not args.chunk_sizes or len(set(args.chunk_sizes))!=len(args.chunk_sizes) or any(c<4 or c%4 for c in args.chunk_sizes):
        raise ValueError('chunk_sizes must be unique positive multiples of 4')
    if not args.attention_types or len(set(args.attention_types))!=len(args.attention_types) or not set(args.attention_types)<=set(VARIANTS):
        raise ValueError('attention_types must be Performer and/or Transformer')
    if 'Performer' in args.attention_types and Performer is None:
        raise ImportError('Install performer-pytorch')
    if args.folds<2 or args.max_epochs<1 or args.batch_size<2 or not 0<=args.fold<=args.folds:
        raise ValueError('Invalid folds/epochs/batch size/fold selector')
    if args.epoch_log_interval<1 or args.weight_hidden<1 or args.weight_temperature<=0:
        raise ValueError('Invalid logging or chunk weighting settings')
    if args.expected_markers<1: raise ValueError('expected_markers must be positive')
    if not Path(args.trait_file).is_file(): raise FileNotFoundError(args.trait_file)


def main():
    args=SimpleNamespace(**CONFIG)
    validate(args)
    device=get_device(args)
    seed_everything(args.seed)
    Path(args.out_dir).mkdir(parents=True,exist_ok=True)
    log(f'Maize80K attention comparison | {args.traits} | {args.attention_types} | {args.chunk_sizes}')
    log(f'PLINK: {args.bfile} | trait file: {args.trait_file}')
    log(f'{args.folds}-fold, fixed {args.max_epochs} epochs, batch {args.batch_size}, final model, no ES')
    if device.type=='cuda':
        log(f'GPU: {torch.cuda.get_device_name(device)}, {torch.cuda.get_device_properties(device).total_memory/2**30:.2f} GiB')
    log(f'First shortcut FC weights alone: {args.expected_markers*4096/1e6:.2f} M; '
        f'FP32 weights+gradients+AdamW moments ~{args.expected_markers*4096*16/2**30:.2f} GiB')
    summaries=[]
    for requested in args.traits:
        X,y,ids,bim,trait=load_aligned(args.bfile,args.trait_file,requested,expected_markers=args.expected_markers)
        if len(ids)<3*args.folds: raise ValueError('Insufficient matched samples for CV')
        summaries.append(run_trait(args,X,y,ids,trait,device))
        del X,y,ids,bim
        gc.collect()
        csv_write_atomic(pd.concat(summaries,ignore_index=True),Path(args.out_dir)/'all_tasks_summary.csv')
    log('Finished. Summary: '+str(Path(args.out_dir)/'all_tasks_summary.csv'))


if __name__=='__main__':
    main()
