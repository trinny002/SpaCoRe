import inspect
import numpy as np
import scanpy as sc
from SpaMV.utils import preprocess_dc


def preprocess(adatas, names, scale):
    original = sc.pp.pca

    def named_pca(data, *args, key_added=None, **kwargs):
        result = original(data, *args, **kwargs)
        if key_added is not None:
            data.obsm[key_added] = data.obsm.pop("X_pca")
        return result

    # Scanpy 1.10 software compatibility: identical PCA call, only output-key rename.
    if "key_added" not in inspect.signature(original).parameters:
        sc.pp.pca = named_pca
    try:
        return preprocess_dc(adatas, names, scale=scale)
    finally:
        sc.pp.pca = original


def load_me13(rna_path, atac_path):
    """Apply the ME13 RNA PCA and ATAC LSI pipeline to raw count matrices."""
    modalities = []
    for path in (rna_path, atac_path):
        raw = sc.read_h5ad(path)
        if not raw.obs_names.is_unique:
            raise ValueError(f"Duplicate spot IDs in {path.name}")
        raw.var_names_make_unique()
        coordinates = np.asarray(raw.obsm["spatial"])
        if coordinates.shape != (raw.n_obs, 2) or not np.isfinite(coordinates).all():
            raise ValueError(f"Expected finite 2D coordinates in {path.name}")
        clean = sc.AnnData(raw.X.copy())
        clean.obs_names = raw.obs_names.copy()
        clean.var_names = raw.var_names.copy()
        clean.obsm["spatial"] = coordinates.copy()
        modalities.append(clean)
        del raw
    rna, atac = preprocess(modalities, ["Transcriptome", "Epigenome"], False)
    if not rna.obs_names.equals(atac.obs_names) or not np.allclose(
        rna.obsm["spatial"], atac.obsm["spatial"]
    ):
        raise ValueError("Paired spots must have matching barcodes and coordinates")
    return {
        "rna": np.asarray(rna.X, dtype=np.float32),
        "second": np.asarray(atac.X, dtype=np.float32),
        "spatial": np.asarray(rna.obsm["spatial"]),
        "barcodes": rna.obs_names.to_numpy(dtype=str),
    }
