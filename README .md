# PerfVAE for Genomic Prediction

PerfVAE combines a chunk-based Performer encoder, a parallel linear shortcut, and a variational latent representation for phenotype prediction from SNP genotypes. A Performer decoder reconstructs the genotype input during training. The `adaptive_pos` variant adds sample-dependent chunk weighting and learnable chunk positional embeddings.

This repository contains dataset-specific training scripts, nested cross-validation benchmarks, multi-environment Wheat599 experiments, and supplementary analyses. The scripts cover Wheat2000, Wheat599, Rice, and Maize1404, with different entry points and experimental settings for each workflow.

## Repository contents

### Model and benchmark scripts

| File | Purpose |
| --- | --- |
| [PerfVAE.py](PerfVAE.py) | Model definitions and a standalone, fixed-epoch cross-validation runner. The current variant registry contains `adaptive_pos`. |
| [PerfVAE_mainfest.py](PerfVAE_mainfest.py) | Wheat2000 shared-manifest creation and PerfVAE nested-CV tuning and evaluation. The filename is retained as supplied. |
| [Performer.py](Performer.py) | Wheat2000 Performer benchmark using the shared manifest. |
| [DNNGP.py](DNNGP.py) | Wheat2000 DNNGP benchmark using the shared manifest. |
| [DeepGS.py](DeepGS.py) | Wheat2000 DeepGS benchmark using the shared manifest. |
| [Cropformer.py](Cropformer.py) | Wheat2000 Cropformer benchmark using the shared manifest. |
| [Python_rrBLUP.py](Python_rrBLUP.py) | Wheat2000 Python Ridge benchmark with 20 regularization candidates. The legacy filename refers to rrBLUP; the estimator is implemented in Python/scikit-learn. |
| [SVR.py](SVR.py) | Wheat2000 LinearSVR benchmark with six candidates. |
| [XGBoost.py](XGBoost.py) | Maize1404 XGBoost benchmark requiring a compatible Maize1404 shared manifest. |
| [P0_protocol.md](P0_protocol.md) | Hyperparameter search spaces and the broader experimental protocol. |

### Dataset-specific and supplementary scripts

| File | Purpose |
| --- | --- |
| [PerfVAE_Rice_AllTraits_C256_adaptive_pos_metrics.py](PerfVAE_Rice_AllTraits_C256_adaptive_pos_metrics.py) | Seven Rice traits, fixed chunk size 256, out-of-fold predictions, and additional prediction metrics. |
| [prepare_maize80k.py](prepare_maize80k.py) | PLINK quality control, LD pruning, and deterministic physical-position sampling of 80,000 maize markers. |
| [perfVAE_maize80k.py](perfVAE_maize80k.py) | Maize80K training driver requiring the original companion `perfVAE` model module; see configuration notes below. |
| [Attention_Comparison_Maize80K_KNPR_KWPE.py](Attention_Comparison_Maize80K_KNPR_KWPE.py) | Performer versus exact softmax attention for the `KNPR` and `KWPE` traits. |
| [PerfVAE_Wheat2000__Additive_Epistatic_EffectRecovery.py](PerfVAE_Wheat2000__Additive_Epistatic_EffectRecovery.py) | Simulated additive and epistatic effect-recovery experiments using Wheat2000 genotypes. |
| [PerfVAE_Wheat2000_Epistatic_HardNeg_PostHoc.py](PerfVAE_Wheat2000_Epistatic_HardNeg_PostHoc.py) | Post-hoc interaction-specificity analysis using saved effect-recovery artifacts and checkpoints. |
| [PerfVAE_Plot_ChunkSize_ABCD_Pearson_and_Time.py](PerfVAE_Plot_ChunkSize_ABCD_Pearson_and_Time.py) | Chunk-size sensitivity figures from an existing results CSV. |
| [t-sen.py](t-sen.py) | Exploratory t-SNE visualization with a separate training implementation and local input paths. |

### Wheat599 multi-environment experiments

Scripts in [CV2_LOEO/](CV2_LOEO/) evaluate complementary sources of predictive information:

| Scheme | Inputs | Prediction setting |
| --- | --- | --- |
| A | Genotypes | CV2 uses environment-specific output heads. LOEO trains a shared scalar head on source environments and predicts the held-out environment from genotypes. |
| B | Genotypes and visible phenotype context | Masked phenotype-context prediction. In LOEO, observed source-environment phenotypes of test genotypes are available as inference-time context. |
| C | Visible phenotype context | Ridge regression on context values and availability indicators; SNP values are not predictor features. The loader still reads the genotype file for sample alignment. |

| File in `CV2_LOEO/` | Purpose |
| --- | --- |
| [PerfVAE_Wheat599_SchemeA_CV2_LOEO.py](CV2_LOEO/PerfVAE_Wheat599_SchemeA_CV2_LOEO.py) | Scheme A; runs CV2 and LOEO by default. |
| [PerfVAE_Wheat599_SchemeB_CV2_LOEO.py](CV2_LOEO/PerfVAE_Wheat599_SchemeB_CV2_LOEO.py) | Scheme B; runs CV2 and LOEO by default. |
| [PerfVAE_Wheat599_SchemeB_LOEO.py](CV2_LOEO/PerfVAE_Wheat599_SchemeB_LOEO.py) | Separate LOEO configuration of Scheme B. |
| [Wheat599_SchemeC_CV2.py](CV2_LOEO/Wheat599_SchemeC_CV2.py) | Phenotype-context-only CV2 baseline. |
| [Wheat599_SchemeC_LOEO.py](CV2_LOEO/Wheat599_SchemeC_LOEO.py) | Phenotype-context-only LOEO baseline. |
| [Wheat599_MT_GBLUP_CV2.py](CV2_LOEO/Wheat599_MT_GBLUP_CV2.py) | Multi-trait GBLUP with unstructured genetic and residual covariance. |
| [Wheat599_MT_GBLUP_FA2_UN_CV2.py](CV2_LOEO/Wheat599_MT_GBLUP_FA2_UN_CV2.py) | Multi-trait GBLUP with rank-2 factor-analytic genetic covariance and unstructured residual covariance. |
| [Wheat599_GxE_GBLUP_CV2.py](CV2_LOEO/Wheat599_GxE_GBLUP_CV2.py) | Shared genomic main effect plus environment-specific genomic deviations. |

## Environment setup

The accompanying protocol records Python 3.12, PyTorch 2.5.1 with CUDA 12.4, and `performer-pytorch` 1.1.4; it also records PyTorch 2.6.0 for the Maize1404 experiments. See [P0_protocol.md](P0_protocol.md) for the recorded software settings.

Create a Python environment and install a PyTorch build appropriate for your platform using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/). Then install the remaining Python dependencies:

```bash
python -m pip install performer-pytorch==1.1.4 numpy pandas scipy scikit-learn tqdm matplotlib joblib threadpoolctl
```

Additional dependencies for PLINK data loading, XGBoost, and t-SNE plotting:

```bash
python -m pip install pandas-plink xgboost seaborn
```

The maize preparation pipeline also requires the [PLINK 1.9 executable](https://www.cog-genomics.org/plink/1.9/), available through `PATH` or the `--plink` argument. Neural scripts generally default to CUDA; CPU support depends on the individual script. Several implementations keep complete folds on the GPU, so memory requirements depend on marker count and model configuration.

## Data preparation

Input datasets, pretrained checkpoints, and generated results are supplied separately. Create a local `data/` directory or set the corresponding data-path argument/configuration before running an experiment.

| Workflow | Required input files | Alignment |
| --- | --- | --- |
| Wheat2000 nested CV | `2000gene.pkl`; `2000_1_phe_tkw.txt`; `2000_2_phe_testw.txt`; `2000_3_phe_length.txt`; `2000_4_phe_width.txt`; `2000_5_phe_Hard.txt` or `2000_5_phe_hardness.txt`; `2000_6_phe_Prot.txt` | Genotype and phenotype row order must match. The manifest builder expects 2,000 samples and 33,709 SNPs. |
| Rice seven-trait script | `maf_0.05_ld_filtered_genotypes.txt`; `rice299_GL.csv`; `rice299_GW.csv`; `rice299_LA.csv`; `rice299_PH.csv`; `rice299_PnN.csv`; `rice299_YLD.csv`; `rice299_YPP.csv` | Sample IDs in the first column are used to join genotype and phenotype records. The aligned sample count is determined from the input files. |
| Wheat599 CV2/LOEO | `vmgp_wheat599_X.pkl.csv`; `vmgp_wheat1.Y`; `vmgp_wheat2.Y`; `vmgp_wheat3.Y`; `vmgp_wheat4.Y` | The genotype CSV has a saved sample/index column followed by SNP columns. Phenotype row order must match genotype row order; preserve missing phenotype positions. |
| Maize80K preparation | An input PLINK prefix with `.bed`, `.bim`, and `.fam` files | Marker chromosomes and physical positions are read from the PLINK files. Training and attention-comparison scripts additionally require a phenotype table with sample identifiers. |

The Rice seven-trait script uses the LD-filtered genotype file listed above. The general loader in `PerfVAE.py` instead expects `rice_geno2.txt` for its Rice tasks. Likewise, its general Maize loader selects markers by variant index, whereas `prepare_maize80k.py` performs QC, LD pruning, and physical-position sampling. Select the loader associated with the intended experiment.

For scripts inside `CV2_LOEO/`, the default data directory is `CV2_LOEO/data/`. To share a repository-root `data/` directory, update each script's `CONFIG["data_dir"]` to that location.

## Run the Wheat2000 benchmark

Run the following commands from the repository root.

### 1. Check the workflow with a short run

This example runs one trait, one candidate, one outer fold, and at most three epochs. All six phenotype files are still required because the manifest builder always creates or validates the complete six-trait manifest.

```bash
python PerfVAE_mainfest.py \
  --data-dir ./data \
  --perfvae-source ./PerfVAE.py \
  --manifest-root ./results/wheat2000_seed42/manifest \
  --out-root ./results/perfvae_smoke \
  --traits TKW --n-trials 1 --max-outer-folds 1 \
  --max-epochs 3 --patience 2 --device cuda
```

The shortened run checks the workflow and does not produce a complete benchmark result.

### 2. Run PerfVAE with the full search

```bash
python PerfVAE_mainfest.py \
  --data-dir ./data \
  --perfvae-source ./PerfVAE.py \
  --manifest-root ./results/wheat2000_seed42/manifest \
  --out-root ./results/perfvae_wheat2000 \
  --device cuda
```

The included Wheat2000 configuration uses:

- Six independent traits: `TKW`, `TESTW`, `LENGTH`, `WIDTH`, `HARD`, and `PROT`.
- Ten outer folds and three inner folds, with split seed 42.
- Five predeclared candidates varying maximum learning rate, dropout, and weight decay.
- Inner-validation RMSE selection in original phenotype units, with maximum 150 epochs and early-stopping patience 20.
- Outer refitting for the median best epoch of the selected candidate's three inner fits, followed by held-out test evaluation.
- Training-partition-only genotype imputation, genotype scaling, and phenotype standardization.

For this PerfVAE workflow, the loss weights for prediction, reconstruction, and KL divergence are `(1.5, 1.0, 0.01)`.

### 3. Run the Wheat2000 baselines

Reuse the exact same manifest for the corresponding dataset and seed. For the four neural baselines:

```bash
for model in Performer DNNGP DeepGS Cropformer; do
  python "${model}.py" \
    --manifest-root ./results/wheat2000_seed42/manifest \
    --out-root "./results/${model}_wheat2000" \
    --device cuda
done
```

For Python Ridge and LinearSVR:

```bash
python Python_rrBLUP.py \
  --manifest-root ./results/wheat2000_seed42/manifest \
  --out-root ./results/ridge_wheat2000 --n-trials 20

python SVR.py \
  --manifest-root ./results/wheat2000_seed42/manifest \
  --out-root ./results/svr_wheat2000 --n-trials 6
```

`XGBoost.py` in this repository targets Maize1404. It requires a separately prepared Maize1404 manifest matching its expected schema, including traits `PH`, `DTA`, `KWPE`, and `KNPR`. The supplied `PerfVAE_mainfest.py` builds Wheat2000 manifests.

## Other experiments

### Standalone PerfVAE

Edit the `CONFIG` dictionary near the top of `PerfVAE.py`, then run:

```bash
python PerfVAE.py
```

The current default is Wheat2000/TKW with `adaptive_pos`, chunk size 256, ten folds, and 150 epochs per fold. It evaluates the final epoch and uses no inner validation split or early stopping. Configuration is read from the dictionary rather than command-line arguments.

### Rice

Validate the seven-trait data inputs before training:

```bash
python PerfVAE_Rice_AllTraits_C256_adaptive_pos_metrics.py \
  --data-dir ./data --check-data-only

python PerfVAE_Rice_AllTraits_C256_adaptive_pos_metrics.py \
  --data-dir ./data --out-dir ./results/rice_adaptive_pos --device cuda
```

This script uses fixed-epoch ten-fold CV and its own loss configuration. Its default prediction/reconstruction/KL weights are `(1.5, 1.0, 0.8)`.

### Maize80K preparation and attention comparison

Prepare an 80,000-marker panel from the raw PLINK files:

```bash
python prepare_maize80k.py \
  --bfile ./data/cubic_1404_hmp2plink_maf0.02 \
  --out-dir ./data/maize80k_qc_ld_v2 \
  --plink plink
```

The output prefix is `maize80k_qc_ld_physical`. The default filters are MAF 0.05, SNP/sample missingness 0.20, and LD pruning with a 50 kb window, step 5, and r-squared threshold 0.8.

Set `CONFIG["bfile"]`, `CONFIG["trait_file"]`, and the output directory in the attention-comparison script, then run:

```bash
python Attention_Comparison_Maize80K_KNPR_KWPE.py
```

This comparison replaces attention in both the encoder and decoder. Its defaults are traits `KNPR`/`KWPE`, chunk sizes 32/64/128/256, seed 44, and fixed 150-epoch ten-fold CV. Trait labels must match the phenotype table; other maize scripts use `KNPE` in their defaults.

### Wheat599 CV2 and LOEO

Set the data and output paths in each script's `CONFIG` dictionary. Run the selected workflow, for example:

```bash
python CV2_LOEO/PerfVAE_Wheat599_SchemeA_CV2_LOEO.py
python CV2_LOEO/PerfVAE_Wheat599_SchemeB_CV2_LOEO.py
python CV2_LOEO/Wheat599_SchemeC_CV2.py
python CV2_LOEO/Wheat599_SchemeC_LOEO.py
```

The default CV2 setup uses three repeats of ten-fold observed-cell masking. LOEO holds out one environment and uses a fixed 539/60 train/test genotype split, with three repeat seeds. Schemes A, B, and C use different input information, as described above.

The GBLUP scripts expose optional `--reference-oof` and `--reference-manifest` arguments for checking matched prediction keys and splits. The FA2-UN script defaults to reference files from `Wheat599_MT_GBLUP_CV2.py`; run that baseline first or supply the intended references.

### Supplementary analyses

The effect-recovery and post-hoc scripts use `CONFIG` dictionaries. Run effect recovery first, then point the post-hoc script to the matching source file, results directory, and saved checkpoints. The current effect-recovery configuration runs folds 1 and 2; the post-hoc configuration requests folds 1–10. Set matching fold ranges for the intended analysis.

The chunk-size plotting script accepts an existing summary CSV:

```bash
python PerfVAE_Plot_ChunkSize_ABCD_Pearson_and_Time.py \
  --input ./Table_X_ChunkSize_Original_40_Config_FINAL.csv \
  --outdir ./results/chunk_size_figures
```

This CSV is supplied separately. The script expects `original`-variant results and writes combined and individual panels in PNG, PDF, and SVG formats.

## Outputs and configuration notes

The Wheat2000 PerfVAE benchmark saves candidate configurations, inner-fold results, selected parameters, per-fold test predictions, fold metrics, and software/protocol metadata under `--out-root`. A complete ten-fold run also produces per-trait out-of-fold predictions and summary statistics under `PerfVAE/Wheat2000/<TRAIT>/`.

Other scripts use their own output directories and file schemas. Checkpoint saving is script-specific; several fixed-epoch scripts disable it by default. Keep each experiment configuration in its own output directory, and retain its manifest and metadata alongside the results.
