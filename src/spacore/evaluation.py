"""PCA20/mclust clustering and common-spot, spatial-edge evaluation."""

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.metrics.cluster import pair_confusion_matrix
from sklearn.neighbors import NearestNeighbors


def cluster(embedding, clusters):
    import scanpy as sc
    from rpy2 import robjects as ro
    from rpy2.robjects import numpy2ri

    adata = sc.AnnData(embedding)
    sc.pp.pca(adata, n_comps=20)
    pcs = adata.obsm["X_pca"]
    matrix = numpy2ri.numpy2rpy(pcs)
    matrix = ro.r["colnames<-"](
        matrix, ro.StrVector([f"PC{i+1}" for i in range(pcs.shape[1])])
    )
    np.random.seed(2025)
    ro.r.library("mclust")
    ro.r["set.seed"](2025)
    result = ro.r["Mclust"](matrix, clusters, "EEE")
    labels = np.asarray(result.rx2("classification"), dtype=int)
    if len(np.unique(labels)) != clusters:
        raise ValueError("mclust returned fewer occupied clusters than requested")
    return labels


def score(pred, spatial, mask_path):
    mask = pd.read_csv(
        mask_path, sep="\t", dtype={"barcode": str, "reference": str}
    ).set_index("barcode")
    if not mask.index.is_unique or mask.included.dtype != bool:
        raise ValueError("Mask needs unique barcodes and a boolean included column")
    truth = mask.loc[mask.included, "reference"]
    if truth.empty or truth.isna().any():
        raise ValueError("Every included spot needs a reference label")
    scored = pred.loc[truth.index]
    _, fp, fn, tp = pair_confusion_matrix(truth, scored).ravel()
    neighbors = (
        NearestNeighbors(n_neighbors=6).fit(spatial).kneighbors(return_distance=False)
    )
    edges = np.column_stack([np.repeat(np.arange(len(pred)), 6), neighbors.ravel()])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    labels = truth.reindex(pred.index)
    a, b = edges[labels.notna().to_numpy()[edges].all(axis=1)].T
    target = labels.to_numpy()
    calls = pred.to_numpy()
    p, r, f, _ = metrics.precision_recall_fscore_support(
        target[a] != target[b], calls[a] != calls[b], average="binary", zero_division=0
    )
    return dict(
        ARI=metrics.adjusted_rand_score(truth, scored),
        AMI=metrics.adjusted_mutual_info_score(truth, scored),
        NMI=metrics.normalized_mutual_info_score(truth, scored),
        FMI=metrics.fowlkes_mallows_score(truth, scored),
        Jaccard=float(tp / (tp + fp + fn)) if tp + fp + fn else 0.0,
        Boundary_P=p,
        Boundary_R=r,
        Boundary_F1=f,
        n_common=len(truth),
        edges=len(a),
    )
