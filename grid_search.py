#!/usr/bin/env python
"""Headless NeedLR parameter grid search against a labelled point cloud.

Runs NeedLR's pipeline (downsample -> graph -> community detection) over the
cartesian product of a parameter grid, with a fixed seed, maps the clusters
back onto the full cloud, and scores each run against the ground-truth LAS
label dimension. Results are written to a CSV sorted by score.

Example grid file:
{
  "subsampling": ["bucket_fps_kdline_medium", "random"],
  "subsample_size": [1024, 2048],
  "superpoint_graph": ["knn", "mst"],
  "knn": [8, 16],
  "community_detection": ["label_propagation", "louvain"],
  "cluster_dims": [["x", "y", "z"], ["x", "y", "z", "intensity"]],
  "cluster_dim_weights": [{}, {"intensity": 0.5}]
}

Usage:
  python grid_search.py --cloud scene.las --label-dim classification \
      --grid grid.json --out results.csv --best-labeled best.las
"""

import argparse
import csv
import itertools
import json
import sys
import time

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from algorithms import headless

# Grid keys and the settings defaults used when a key is omitted.
_GRID_DEFAULTS = {
    "subsampling": ["bucket_fps_kdline_medium"],
    "subsample_size": [2048],
    "superpoint_graph": ["mst"],
    "knn": [8],
    "community_detection": ["label_propagation"],
    "cluster_dims": [["x", "y", "z"]],
    "cluster_dim_weights": [{}],
    "tile_size": [None],
}

_CSV_FIELDS = [
    "run",
    "tile_size",
    "n_tiles",
    "subsampling",
    "subsample_size",
    "superpoint_graph",
    "knn",
    "community_detection",
    "cluster_dims",
    "cluster_dim_weights",
    "n_subsampled",
    "n_clusters",
    "n_classes",
    "mean_entropy",
    "homogeneity",
    "count_factor",
    "score",
    "ari",
    "nmi",
    "t_downsample",
    "t_graph",
    "t_cluster",
    "t_assign",
    "t_merge",
    "t_tile",
    "t_total",
]


def load_grid(path: str) -> dict[str, list]:
    """Load a grid spec JSON, filling missing keys with defaults. Every
    value must be a list; the grid is their cartesian product."""
    with open(path, "r") as f:
        spec = json.load(f)
    if not isinstance(spec, dict):
        raise ValueError(f"Grid file {path} must contain a JSON object")
    grid = {}
    for key, default in _GRID_DEFAULTS.items():
        values = spec.get(key, default)
        if not isinstance(values, list) or not values:
            raise ValueError(f'Grid key "{key}" must be a non-empty list')
        grid[key] = values
    unknown = set(spec) - set(_GRID_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown grid keys: {sorted(unknown)}")
    return grid


def run_grid(
    cloud_path: str, label_dim: str, grid: dict, seed: int, beta: float
) -> list[tuple[dict, np.ndarray]]:
    """Run every grid combination headless and return one (result row,
    full-cloud cluster ids) pair per combination, unsorted."""
    features, feature_names, points = headless.load_point_cloud(cloud_path)
    labels = headless.load_label_dim(cloud_path, label_dim)
    n_classes = int(len(np.unique(labels)))
    print(
        f"Loaded {len(points)} points, {len(feature_names)} dims, "
        f"label dim '{label_dim}' with {n_classes} classes",
        file=sys.stderr,
    )

    keys = list(grid.keys())
    combos = list(itertools.product(*(grid[k] for k in keys)))
    rows = []
    for i, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        t_start = time.perf_counter()
        result = headless.run_tiled_pipeline(points, features, feature_names, params, seed)
        full_ids = result["full_ids"]

        _, mean_entropy = headless.conditional_entropies(labels, full_ids)
        n_clusters = result["n_clusters"]
        n_subsampled = result["n_subsampled"]
        score, homogeneity, count_factor = headless.grid_score(
            mean_entropy, n_clusters, n_subsampled, n_classes, beta
        )
        timings = result["timings"]
        row = {
            "run": i,
            **{k: json.dumps(v) if isinstance(v, (list, dict)) or v is None else v for k, v in params.items()},
            "n_tiles": result["n_tiles"],
            "n_subsampled": n_subsampled,
            "n_clusters": n_clusters,
            "n_classes": n_classes,
            "mean_entropy": round(mean_entropy, 6),
            "homogeneity": round(homogeneity, 6),
            "count_factor": round(count_factor, 6),
            "score": round(score, 6),
            "ari": round(float(adjusted_rand_score(labels, full_ids)), 6),
            "nmi": round(float(normalized_mutual_info_score(labels, full_ids)), 6),
            "t_downsample": round(timings["downsample"], 4),
            "t_graph": round(timings["graph"], 4),
            "t_cluster": round(timings["cluster"], 4),
            "t_assign": round(timings["assign"], 4),
            "t_merge": round(timings["merge"], 4),
            "t_tile": round(timings["tile"], 4),
            "t_total": round(time.perf_counter() - t_start, 4),
        }
        rows.append((row, full_ids))
        print(
            f"[{i + 1}/{len(combos)}] score={row['score']} "
            f"clusters={n_clusters} entropy={row['mean_entropy']} "
            f"ari={row['ari']} nmi={row['nmi']}",
            file=sys.stderr,
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Headless NeedLR grid search against a labelled LAS/LAZ cloud.",
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--cloud", required=True, help="Labelled point cloud (.las/.laz)")
    parser.add_argument(
        "--label-dim",
        default="classification",
        help="LAS dimension holding ground-truth labels (default: classification)",
    )
    parser.add_argument("--grid", required=True, help="JSON file with lists of values per parameter")
    parser.add_argument("--seed", type=int, default=42, help="Fixed seed (default: 42)")
    parser.add_argument(
        "--beta", type=float, default=5.0,
        help="Homogeneity reward sharpness in exp(beta*(1-H)) (default: 5.0)",
    )
    parser.add_argument("--out", required=True, help="Output CSV path, sorted by score desc")
    parser.add_argument(
        "--best-labeled",
        default=None,
        help="Optional output LAS/LAZ with the best run's cluster ids as an extra dim",
    )
    args = parser.parse_args()

    grid = load_grid(args.grid)
    rows = run_grid(args.cloud, args.label_dim, grid, args.seed, args.beta)
    rows.sort(key=lambda r: r[0]["score"], reverse=True)

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for row, _ in rows:
            writer.writerow(row)
    print(f"Wrote {len(rows)} rows to {args.out}", file=sys.stderr)

    if args.best_labeled:
        best_row, best_ids = rows[0]
        headless.export_cluster_ids_las(args.cloud, args.best_labeled, best_ids)
        print(
            f"Best run {best_row['run']} (score={best_row['score']}) cluster ids "
            f"written to {args.best_labeled}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
