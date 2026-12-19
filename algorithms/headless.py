# algorithms/headless.py
"""Headless NeedLR pipeline for parameter grid searches.

Composes the GUI-free stages from algorithms/ (downsampling, superpoint
graph, community detection) so NeedLR can run without mayavi/PyQt, with a
fixed seed for reproducibility. Used by grid_search.py; the GUI's
PointcloudView stage methods implement the same sequence with rendering.
"""

import random
import time
from typing import Optional

import laspy
import numpy as np
from scipy.spatial import cKDTree

from algorithms import community_detection as cd
from algorithms import downsampling, superpoint_graph

# Downsampling method name -> (function, extra kwargs), mirroring the names
# used in config/settings.py and the GUI.
_DOWNSAMPLERS = {
    "random": (downsampling.random_downsample, {}),
    "vanilla_fps": (downsampling.vanilla_fps, {}),
    "fps_npdu": (downsampling.fps_npdu, {}),
    "fps_npdu_kdtree": (downsampling.fps_npdu_kdtree, {}),
    "bucket_fps_kdline_small": (downsampling.bucket_fps_kdline, {"h": 4}),
    "bucket_fps_kdline_medium": (downsampling.bucket_fps_kdline, {"h": 7}),
    "bucket_fps_kdline_large": (downsampling.bucket_fps_kdline, {"h": 9}),
}

# Community detection name -> wrapper in algorithms.community_detection.
_CLUSTERERS = {
    "label_propagation": cd.label_propagation,
    "async_lpa": cd.asyn_lpa_communities,
    "louvain": cd.louvain,
    "girvan_newman": cd.girvan_newman,
    "modularity": cd.modularity,
    "kernighan_lin": cd.kernighan_lin,
}


def seed_all(seed: int) -> None:
    """Seed every RNG the pipeline can touch: numpy (random_downsample),
    stdlib random (networkx label propagation), and the explicit seeds
    passed to the community detection wrappers."""
    random.seed(seed)
    np.random.seed(seed)


def load_point_cloud(path: str) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Read a LAS/LAZ file into (features, feature_names, points).

    features holds all point-format dimensions with float x/y/z first
    (raw scaled ints X/Y/Z excluded, same as the GUI view); points is the
    Nx3 xyz cloud used for spatial downsampling and label assignment.
    """
    las = laspy.read(path)
    rest = [
        n for n in las.point_format.dimension_names if n.lower() not in ("x", "y", "z")
    ]
    names = ["x", "y", "z"] + list(rest)
    cols = [np.asarray(getattr(las, n), dtype=float) for n in names]
    features = np.column_stack(cols)
    return features, names, features[:, :3].copy()


def load_label_dim(path: str, label_dim: str) -> np.ndarray:
    """Read the ground-truth label dimension from a LAS/LAZ file."""
    las = laspy.read(path)
    if not hasattr(las, label_dim):
        available = list(las.point_format.dimension_names)
        raise ValueError(
            f'Label dimension "{label_dim}" not found in {path}. '
            f"Available dimensions: {available}"
        )
    return np.asarray(getattr(las, label_dim))


def clustering_matrix(
    features: np.ndarray,
    feature_names: list[str],
    cluster_dims: list[str],
    cluster_dim_weights: Optional[dict] = None,
) -> np.ndarray:
    """Sampled features restricted to the selected dims, each column scaled
    by its weight (default 1.0, clamped >= 0). Dim names match
    case-insensitively; falls back to unweighted xyz when nothing matches.
    Same semantics as PointcloudView._clustering_matrix."""
    cluster_dim_weights = cluster_dim_weights or {}
    lower = {n.lower(): i for i, n in enumerate(feature_names)}
    idx, weights = [], []
    for d in cluster_dims:
        i = feature_names.index(d) if d in feature_names else lower.get(str(d).lower())
        if i is not None and i < features.shape[1]:
            idx.append(i)
            w = cluster_dim_weights.get(
                feature_names[i], cluster_dim_weights.get(d, 1.0)
            )
            weights.append(max(0.0, float(w)))
    if not idx:
        idx = list(range(min(3, features.shape[1])))
        weights = [1.0] * len(idx)
    return features[:, idx] * np.asarray(weights, dtype=float)


def run_pipeline(
    points: np.ndarray,
    features: np.ndarray,
    feature_names: list[str],
    params: dict,
    seed: int,
) -> dict:
    """Run one headless NeedLR configuration: downsample -> graph -> cluster.

    params keys: subsampling, subsample_size, superpoint_graph, knn,
    community_detection, cluster_dims, cluster_dim_weights.

    Returns a dict with sampled_indices, clusters (node indices into the
    sampled cloud), and per-stage wall times in seconds.
    """
    seed_all(seed)
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    method = params["subsampling"]
    if method not in _DOWNSAMPLERS:
        raise ValueError(f"Unknown subsampling method: {method}")
    fn, extra = _DOWNSAMPLERS[method]
    sampled_indices = np.asarray(
        fn(points, params["subsample_size"], return_indices=True, **extra),
        dtype=np.int64,
    )
    sampled_features = features[sampled_indices]
    timings["downsample"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    matrix = clustering_matrix(
        sampled_features,
        feature_names,
        params.get("cluster_dims") or ["x", "y", "z"],
        params.get("cluster_dim_weights"),
    )
    graph_method = params["superpoint_graph"]
    if graph_method == "knn":
        graph = superpoint_graph.create_knn_graph(matrix, params["knn"])
    elif graph_method == "mst":
        graph = superpoint_graph.create_mst_graph(matrix)
    else:
        raise ValueError(f"Unknown superpoint graph method: {graph_method}")
    timings["graph"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    algo = params["community_detection"]
    if algo not in _CLUSTERERS:
        raise ValueError(f"Unknown community detection algorithm: {algo}")
    clusters = _CLUSTERERS[algo](graph, seed=seed)
    timings["cluster"] = time.perf_counter() - t0

    return {
        "sampled_indices": sampled_indices,
        "clusters": clusters,
        "timings": timings,
    }


def assign_clusters_to_full(
    original_points: np.ndarray,
    sampled_points: np.ndarray,
    clusters: list[list[int]],
) -> np.ndarray:
    """Map clusters (on the sampled cloud) onto every original point.

    Each original point gets the id of the cluster containing its nearest
    sampled point, so the result is one cluster id per original point.
    The cKDTree query is done here rather than via label_export's
    assign_labels_nearest because that helper casts to int8 (label ids are
    capped at 127) while cluster counts routinely exceed 127.
    """
    annotated_ids = np.empty(len(sampled_points), dtype=np.int64)
    for cluster_id, members in enumerate(clusters):
        annotated_ids[np.asarray(members, dtype=np.int64)] = cluster_id
    tree = cKDTree(sampled_points)
    _, nearest = tree.query(original_points, k=1)
    return annotated_ids[nearest]


def conditional_entropies(
    labels: np.ndarray, cluster_ids: np.ndarray
) -> tuple[np.ndarray, float]:
    """Per-cluster conditional entropy H(label | cluster) and the
    size-weighted mean across clusters.

    H(Y|c) = -sum_y p(y|c) log p(y|c), natural log. A pure cluster has
    entropy 0.
    """
    labels = np.asarray(labels)
    cluster_ids = np.asarray(cluster_ids)
    entropies = np.zeros(len(np.unique(cluster_ids)))
    total = 0.0
    for cid in np.unique(cluster_ids):
        mask = cluster_ids == cid
        _, counts = np.unique(labels[mask], return_counts=True)
        p = counts / counts.sum()
        entropies[cid] = float(-np.sum(p * np.log(p)))
        total += mask.sum() * entropies[cid]
    mean_entropy = float(total / len(labels)) if len(labels) else 0.0
    return entropies, mean_entropy


def grid_score(
    mean_entropy: float,
    n_clusters: int,
    n_subsampled: int,
    n_classes: int,
    beta: float,
) -> tuple[float, float, float]:
    """Multiplicative grid score: exponential homogeneity reward times a
    linear cluster-count penalty.

        homogeneity = exp(beta * (1 - H / log K))   (H normalized to [0, 1])
        count       = 1 - (C - K) / (N - K), clamped to [0, 1]
        score       = homogeneity * count

    C = cluster count, K = class count, N = subsampled point count.
    Returns (score, homogeneity, count).
    """
    h_norm = mean_entropy / np.log(n_classes) if n_classes > 1 else 0.0
    h_norm = min(max(h_norm, 0.0), 1.0)
    homogeneity = float(np.exp(beta * (1.0 - h_norm)))
    denom = max(n_subsampled - n_classes, 1)
    count = 1.0 - (n_clusters - n_classes) / denom
    count = min(max(count, 0.0), 1.0)
    return homogeneity * count, homogeneity, count


def export_cluster_ids_las(
    src_path: str, dst_path: str, cluster_ids: np.ndarray, dim_name: str = "needlr_cluster"
) -> None:
    """Write a copy of a LAS/LAZ file with per-point cluster ids in an int32
    extra dimension (cluster counts can exceed the int8 label range)."""
    las = laspy.read(src_path)
    existing = {d.name.lower() for d in las.point_format.extra_dimensions}
    if dim_name.lower() in existing or hasattr(las, dim_name):
        raise ValueError(f'Dimension name "{dim_name}" already exists in {src_path}')
    if len(cluster_ids) != len(las.points):
        raise ValueError(
            f"Cluster count ({len(cluster_ids)}) does not match point count "
            f"({len(las.points)}) of {src_path}"
        )
    las.add_extra_dim(laspy.ExtraBytesParams(name=dim_name, type=np.int32))
    setattr(las, dim_name, np.asarray(cluster_ids, dtype=np.int32))
    las.write(dst_path)
