"""Build the evidence-weighted spatial operator and its distance-stratified null."""

import numpy as np
from scipy import sparse
from SpaMV.utils import construct_graph_by_coordinate


def operators(x, y, sp, temperature=0.25):
    from scipy import sparse

    edges = construct_graph_by_coordinate(sp, neighborhood_depth=2).numpy()
    i, j = edges
    off = i != j
    i, j = i[off], j[off]
    n = len(x)
    A = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1
    assert (A != A.T).nnz == 0
    i, j = A.nonzero()
    degree = 1 + np.asarray(A.sum(1)).ravel()
    f = [
        v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12) for v in [x, y]
    ]
    s = [np.clip((np.sum(v[i] * v[j], axis=1) + 1) / 2, 0, 1) for v in f]
    b = np.sqrt((1 - s[0]) * (1 - s[1])) * np.exp(-np.abs(s[0] - s[1]) / temperature)
    B = sparse.coo_matrix((b, (i, j)), shape=(n, n)).tocsr()
    mass = np.asarray(B.sum(1)).ravel()
    P = sparse.diags(1 / np.maximum(mass, 1e-12)) @ B
    empty = np.where(mass <= 1e-12)[0]
    P = P + sparse.coo_matrix((np.ones(len(empty)), (empty, empty)), shape=(n, n))
    weights = 1 / np.sqrt(degree[i] * degree[j])
    num = np.bincount(i, weights=weights * b, minlength=n)
    den = np.bincount(i, weights=weights, minlength=n)
    local = num / np.maximum(den, 1e-12)
    lo, hi = np.quantile(local, [0.1, 0.9])
    beta = 0.02 * (0.25 + 1.75 * np.clip((local - lo) / max(hi - lo, 1e-12), 0, 1))
    Q = sparse.diags(beta) @ (sparse.eye(n) - P)
    assert np.max(np.abs(np.asarray(P.sum(1)).ravel() - 1)) < 1e-6
    assert np.max(np.abs(Q @ np.ones(n))) < 1e-8
    p = P.tocoo()
    return dict(
        P_indices=np.vstack([p.row, p.col]),
        P_values=p.data.astype(np.float32),
        beta=beta.astype(np.float32),
        qx1=np.asarray(Q @ x, dtype=np.float32),
        qx2=np.asarray(Q @ y, dtype=np.float32),
        spatial_edges=np.vstack([i, j]),
        evidence=b.astype(np.float32),
        isolated_nodes=empty,
    )


def shuffled_features(op, data, seed, scale):
    # Work on undirected edges, preserving symmetry and the marginal weight distribution.
    edge_i, edge_j = op["spatial_edges"]
    mask = edge_i < edge_j
    u, v = edge_i[mask], edge_j[mask]
    n = len(data["rna"])
    original = op["evidence"][mask]
    dist = np.linalg.norm(data["spatial"][u] - data["spatial"][v], axis=1)
    bins = np.searchsorted(np.unique(np.quantile(dist, np.arange(1, 10) / 10)), dist)
    permuted = original.copy()
    rng = np.random.default_rng(seed)
    for group in np.unique(bins):
        idx = np.flatnonzero(bins == group)
        permuted[idx] = rng.permutation(original[idx])
    # A constant evidence vector is invariant to permutation.
    i, j = np.r_[u, v], np.r_[v, u]
    assert len(i) == len(edge_i)
    degree = np.bincount(i, minlength=n) + 1
    weights = 1 / np.sqrt(degree[i] * degree[j])

    def make_q(e):
        b = np.tile(e.astype(float), 2)
        B = sparse.csr_matrix((b, (i, j)), shape=(n, n))
        mass = np.asarray(B.sum(axis=1)).ravel()
        P = sparse.diags(1 / np.maximum(mass, 1e-12)) @ B + sparse.diags(
            (mass <= 1e-12).astype(float)
        )
        local = np.bincount(i, weights=weights * b, minlength=n) / np.maximum(
            np.bincount(i, weights=weights, minlength=n), 1e-12
        )
        lo, hi = np.quantile(local, [0.1, 0.9])
        beta = (
            scale
            * 0.02
            * (0.25 + 1.75 * np.clip((local - lo) / max(hi - lo, 1e-12), 0, 1))
        )
        return sparse.diags(beta) @ (sparse.eye(n) - P)

    original_q, shuffled_q = make_q(original), make_q(permuted)
    features = []
    for index, key in enumerate(["rna", "second"], 1):
        np.testing.assert_allclose(
            original_q @ data[key], op[f"qx{index}"], rtol=1e-4, atol=2e-6
        )
        features.append((shuffled_q @ data[key]).astype("float32"))
    return features
