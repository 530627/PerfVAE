#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create journal-ready ABCD chunk-size sensitivity panels with Pearson r and train time.

Input is the 40-row ORIGINAL PerfVAE results CSV (8 tasks x 5 C):
    Table_X_ChunkSize_Original_40_Config_FINAL.csv
Required columns: Dataset, Trait, Variant, Chunk_Size_C, Completed_Folds,
                  SNP_Dimension_D, Pearson_mean, Pearson_std,
                  Training_Time_s_mean, Training_Time_s_std

Usage:
    python PerfVAE_Plot_ChunkSize_ABCD_Pearson_and_Time.py \
        --input Table_X_ChunkSize_Original_40_Config_FINAL.csv \
        --outdir ChunkSize_ABCD_Accuracy_Time

Optional:
    --show-sd            Plot faint mean +/- SD envelopes.
    --annotate-all-time  Place the numeric training time at every time data point.
    --no-label-256       Hide small callouts at C=256.

Outputs: Figure_ChunkSize_ABCD_Pearson_Time.(png|pdf|svg), plus
         Figure_A_Rice_LDFiltered... Figure_D_Maize1404...
Data are not altered; each curve uses the original variant only.
"""

from __future__ import annotations
import argparse
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.lines import Line2D

C_VALUES = [32, 64, 128, 256, 512]
X = np.arange(len(C_VALUES))
PANELS = [
    ("A", "Rice_LDFiltered", ["YLD", "PH"], "Rice (73,147 SNPs)"),
    ("B", "Wheat2000", ["TKW", "PROT"], "Wheat2000 (33,709 SNPs)"),
    ("C", "Wheat599", ["Env1", "Env2"], "Wheat599 (1,279 SNPs)"),
    ("D", "Maize1404", ["PH", "DTA"], "Maize1404 (80,000 SNPs)"),
]


def read_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = ["Dataset", "Trait", "Variant", "Chunk_Size_C", "Completed_Folds",
              "SNP_Dimension_D", "Pearson_mean", "Pearson_std",
              "Training_Time_s_mean", "Training_Time_s_std"]
    missing = [v for v in needed if v not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Found: {list(df.columns)}")
    df["Variant"] = df["Variant"].astype(str).str.strip().str.lower()
    df["Dataset"] = df["Dataset"].astype(str).str.strip()
    df["Trait"] = df["Trait"].astype(str).str.strip()
    # Protection against mixing the experimental and enhanced models.
    df = df[df["Variant"] == "original"].copy()
    if len(df) == 0:
        raise ValueError("No Variant=original rows found")
    for column in ["Chunk_Size_C", "Completed_Folds", "SNP_Dimension_D",
                   "Pearson_mean", "Pearson_std", "Training_Time_s_mean", "Training_Time_s_std"]:
        df[column] = pd.to_numeric(df[column], errors="raise")
    if not np.isfinite(df[["Pearson_mean", "Pearson_std", "Training_Time_s_mean", "Training_Time_s_std"]].to_numpy()).all():
        raise ValueError("Non-finite accuracy or timing values found")
    for letter, dataset, traits, _ in PANELS:
        for trait in traits:
            subset = df[(df["Dataset"] == dataset) & (df["Trait"].str.upper() == trait.upper())]
            if sorted(subset["Chunk_Size_C"].tolist()) != C_VALUES:
                raise ValueError(f"({letter}) {dataset}/{trait}: expected exactly five C values: {C_VALUES}; found {subset['Chunk_Size_C'].tolist()}")
            if (subset["Completed_Folds"] != 10).any():
                raise ValueError(f"({letter}) {dataset}/{trait}: not all settings completed 10 folds")
            if subset["SNP_Dimension_D"].nunique() != 1:
                raise ValueError(f"({letter}) {dataset}/{trait}: SNP dimensions vary between C values")
    if len(df) != 40:
        raise ValueError(f"Expected exactly 40 original rows (8 x 5), but found {len(df)}")
    return df


def get_curve(df, dataset, trait):
    subset = df[(df["Dataset"] == dataset) & (df["Trait"].str.upper() == trait.upper())]
    return subset.set_index("Chunk_Size_C").loc[C_VALUES]


def draw_dataset(df, meta, ax_r, ax_t, *, show_sd=False, annotate_all=False, mark256=True):
    letter, dataset, traits, panel_title = meta
    # Colors follow Matplotlib's default color cycle, and are consistent in the top/bottom axes.
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color_by_trait = {trait: palette[i % len(palette)] for i, trait in enumerate(traits)}

    curves = []
    for trait in traits:
        sub = get_curve(df, dataset, trait)
        pr = sub["Pearson_mean"].to_numpy(float)
        ps = sub["Pearson_std"].to_numpy(float)
        tm = sub["Training_Time_s_mean"].to_numpy(float)
        ts = sub["Training_Time_s_std"].to_numpy(float)
        c = color_by_trait[trait]
        ax_r.plot(X, pr, '-o', color=c, markersize=4.5, linewidth=1.8, label=trait, zorder=3)
        ax_t.plot(X, tm, '-s', color=c, markersize=4.1, linewidth=1.7, label=trait, zorder=3)
        if show_sd:
            ax_r.fill_between(X, pr-ps, pr+ps, color=c, alpha=.09, zorder=1)
            ax_t.fill_between(X, tm-ts, tm+ts, color=c, alpha=.1, zorder=1)
        curves.append((trait, pr, tm, ps, ts))

    if mark256:
        for ax in (ax_r, ax_t):
            ax.axvspan(2.79, 3.21, facecolor='0.9', alpha=.55, zorder=0)
            ax.axvline(3, linewidth=.8, color='0.50', linestyle=':', zorder=2)

    ax_r.set_title(f"({letter})  {panel_title}", loc='left', fontsize=10, fontweight='bold', pad=7)
    ax_r.set_ylabel('Pearson r', fontsize=9)
    ax_t.set_ylabel('Train time\n(s/fold)', fontsize=9)
    ax_r.legend(fontsize=8, frameon=False, ncol=2, loc='lower left', columnspacing=.8, handlelength=1.6)

    values_r = np.hstack([c[1] for c in curves]); values_t = np.hstack([c[2] for c in curves])
    range_r = np.ptp(values_r)
    range_t = np.ptp(values_t)
    # Make difference visible without extreme zoom, with a restrained minimum padding.
    ymin_r = max(-1, float(values_r.min() - max(.016, range_r*.10)))
    ymax_r = min(1, float(values_r.max() + max(.016, range_r*.10)))
    # Dataset-specific bounds reflect the datasets' very different correlation ranges.
    ax_r.set_ylim(ymin_r, ymax_r)
    pad_t = max(2., .12*range_t)
    ax_t.set_ylim(max(0, float(values_t.min()-pad_t)), float(values_t.max()+pad_t))
    for ax in (ax_r, ax_t):
        ax.set_xlim(-.25, 4.25)
        ax.set_xticks(X)
        ax.grid(axis='y', alpha=.20, linewidth=.7)
        ax.tick_params(axis='both', labelsize=8, length=3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    ax_r.tick_params(axis='x', bottom=False, labelbottom=False)
    ax_t.set_xticklabels([str(c) for c in C_VALUES], fontsize=9)
    ax_t.set_xlabel('Chunk size (C)', fontsize=9)

    if annotate_all:
        # Label each training point. This is optional because closely spaced lines (Wheat599)
        # can produce crowded annotations.
        offsets = [(0, 8), (0, -12)]
        for i, (trait, _, tm, _, _) in enumerate(curves):
            for j, val in enumerate(tm):
                ax_t.annotate(f'{val:.1f}', xy=(X[j], val), xytext=offsets[i],
                              textcoords='offset points', color=color_by_trait[trait],
                              fontsize=6.6, ha='center', clip_on=False)
    elif mark256:
        # Highlight the two measured training times at the reference C=256.
        ref_vals = ', '.join(f'{trait}: {tm[3]:.1f} s' for trait, _, tm, _, _ in curves)
        ax_t.text(.98, .95, f'C=256  {ref_vals}', transform=ax_t.transAxes, fontsize=7.2,
                  ha='right', va='top', bbox=dict(facecolor='white', edgecolor='0.88', alpha=.90,
                                                boxstyle='round,pad=.24'), zorder=4)


def save_three(fig, stem: Path, dpi: int):
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('png','pdf','svg'):
        fig.savefig(stem.with_suffix('.'+ext), dpi=dpi, bbox_inches='tight', pad_inches=.13)


def plot_all(df, outdir, dpi, show_sd, annotate_all, mark256):
    fig = plt.figure(figsize=(13.1, 10.0), constrained_layout=False)
    grid = gridspec.GridSpec(2, 2, figure=fig, hspace=.34, wspace=.20,
                             left=.080, right=.988, top=.95, bottom=.083)
    for index, meta in enumerate(PANELS):
        sg = grid[index//2, index%2].subgridspec(2,1, height_ratios=[1.14,1], hspace=.12)
        ar = fig.add_subplot(sg[0,0]); at = fig.add_subplot(sg[1,0], sharex=ar)
        draw_dataset(df, meta, ar, at, show_sd=show_sd,
                     annotate_all=annotate_all, mark256=mark256)
    fig.text(.5,.017, 'Original PerfVAE | 128-dimensional latent space | 10-fold CV | 150 fixed training epochs',
             ha='center', va='center', fontsize=9)
    save_three(fig, outdir/'Figure_ChunkSize_ABCD_Pearson_TrainingTime', dpi)
    plt.close(fig)


def plot_separate(df, outdir, dpi, show_sd, annotate_all, mark256):
    for meta in PANELS:
        fig = plt.figure(figsize=(7.0, 5.4), constrained_layout=False)
        sg = fig.add_gridspec(2, 1, height_ratios=[1.14,1], hspace=.12,
                              left=.13, right=.96, top=.92, bottom=.12)
        ar = fig.add_subplot(sg[0,0]); at = fig.add_subplot(sg[1,0], sharex=ar)
        draw_dataset(df, meta, ar, at, show_sd=show_sd,
                     annotate_all=annotate_all, mark256=mark256)
        save_three(fig, outdir / f'Figure_{meta[0]}_{meta[1]}_Pearson_TrainingTime', dpi)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', type=Path, default=Path(__file__).with_name('Table_X_ChunkSize_Original_40_Config_FINAL.csv'))
    ap.add_argument('--outdir', type=Path, default=Path(__file__).parent / 'ChunkSize_ABCD_Accuracy_Time')
    ap.add_argument('--dpi', type=int, default=400)
    ap.add_argument('--show-sd', action='store_true', help='Display translucent +/- SD ribbons')
    ap.add_argument('--annotate-all-time', action='store_true', help='Label all time points (may be crowded)')
    ap.add_argument('--no-label-256', action='store_true', help='Hide C=256 shaded reference and time label')
    args = ap.parse_args()
    df = read_data(args.input)
    plot_all(df, args.outdir, args.dpi, args.show_sd, args.annotate_all_time, not args.no_label_256)
    plot_separate(df, args.outdir, args.dpi, args.show_sd, args.annotate_all_time, not args.no_label_256)
    print('Created ABCD + individual A/B/C/D plots in:', args.outdir.resolve())


if __name__ == '__main__':
    main()
