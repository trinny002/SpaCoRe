# SpaCoRe

SpaCoRe learns spatial domains from paired RNA and ATAC counts. It uses similarities in both modalities to weight spatial edges. Each shared and modality-specific [SpaMV](https://github.com/ericcombiolab/SpaMV/tree/d7105ef70e9276350e8a12bddfbd3d396d1c33d2) encoder learns a correction from the difference between a spot and its weighted neighborhood.

This repository provides an end-to-end workflow for the **E13 mouse embryo (ME13)**. It trains from counts without pretrained weights or saved outputs.

## Install

Run these commands from the repository root. The environment targets Linux x86-64 with a CUDA 12.1 compatible NVIDIA driver. It includes Python, PyTorch, PyG, Scanpy, R and mclust.

```bash
conda env create -f environment.yml
conda activate spacore
export R_HOME="$(R RHOME)"
python scripts/install_backbone.py
python -m pip install --no-build-isolation -e .
spacore --help
```

The [installer](scripts/install_backbone.py) downloads the pinned SpaMV source, defers optional Squidpy imports and verifies the patched files against [SHA-256 checksums](scripts/backbone_sha256.json). Installation requires internet access.

## Prepare the inputs

Use the paired AnnData files from the [CANDIES mouse embryo tutorial](https://github.com/zouwanpeng/CANDIES/blob/main/CANDIES/tutorial/mouse_embryo.ipynb). If you have the `data_CANDIES.zip` archive, extract the two files from `data_CANDIES/mouse_embryo/` into `data/ME13/`.

```text
data/ME13/
├── s1_adata_rna.h5ad
└── s1_adata_atac.h5ad
```

Each file needs a spot-by-feature count matrix in `X`, unique barcodes in `obs_names` and two-dimensional coordinates in `obsm["spatial"]`. Keep the original barcode prefixes. The workflow filters both modalities, aligns their shared barcodes and checks the coordinates before training.

The [ME13 protocol](benchmark/protocol.json) lists checksums for these exact H5AD files. The [original sequencing study](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE205055) provides the source data. Independently processed files can differ from the tutorial inputs.

## Train and evaluate

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
spacore --rna data/ME13/s1_adata_rna.h5ad \
        --atac data/ME13/s1_adata_atac.h5ad \
        --mask benchmark/me13_mask.tsv \
        --verify-inputs benchmark/protocol.json \
        --seed 2026112001 --arm full \
        --output outputs/ME13/full-2026112001
```

Choose a new output directory for each run. For a quick CPU check, add `--device cpu --epochs 1` and change the output path. For a full CPU run, add only `--device cpu` in an environment with CPU-compatible PyTorch and PyG.

- `--verify-inputs` checks the supplied files before training. Omit it when using other compatible data.
- `--mask` supplies reference annotations and the subset of spots to score. Labels are used only for evaluation after clustering. Omit this option for unlabeled data.
- `--clusters 0` skips clustering and scoring. Omit `--mask` in this mode.

The [preprocessing code](src/spacore/preprocess.py) computes RNA principal components and ATAC latent semantic indexing features. The [spatial operator](src/spacore/operators.py) builds the residual inputs for the [encoders](src/spacore/model.py). The default ME13 configuration uses temperature 0.5, a boundary multiplier of 1, a second-modality weight multiplier of 1, a learning rate of 0.001 and up to 400 epochs. [Clustering](src/spacore/evaluation.py) uses 20 principal components and mclust with 14 domains, the EEE covariance model and seed 2025.

## Repeat a run

The [protocol](benchmark/protocol.json) records the training seeds. Use the same seed when comparing `full` (learned residual), `off` (residual removed) and `shuffle` (edge evidence permuted within distance bins). Each run writes its own files under `--output`.

| File | Contents |
| --- | --- |
| `embedding.npy` | One 96-dimensional embedding per retained spot |
| `barcodes.csv` | Spot identifiers in embedding row order |
| `predictions.csv` | Domain assignments when clustering is enabled |
| `metrics.json` | Configuration, input checksums, initialization hash, epoch count and optional evaluation metrics |

For strict initialization checks in the original environment, pass the seed-specific `initial_parameters_sha256` value to `--expected-initial-hash`. Dependency versions, hardware and floating-point operations can affect initialization and training. A matching seed alone does not guarantee identical embeddings.
