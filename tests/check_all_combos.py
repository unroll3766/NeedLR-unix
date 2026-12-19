# tests/check_all_combos.py
"""Exhaustive headless combination sweep: every subsampling method x graph
x community algorithm x tiling x dims/weights x subsample size must run
without crashing and produce valid full-cloud cluster ids. CUDA-dependent
paths are excluded (fpsample is not installed here, so the numpy FPS
fallbacks are what run).

Run from the repo root with the NeedLR env python:
    python tests/check_all_combos.py
Exits 0 on success. All artifacts go to a temp dir; the repo is untouched.
"""

import itertools
import os
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from algorithms import community_detection as cd  # noqa: E402
from algorithms import headless  # noqa: E402
from tests.check_grid_search import make_labelled_las  # noqa: E402

SUBSAMPLERS = [
    "random", "vanilla_fps", "fps_npdu", "fps_npdu_kdtree",
    "bucket_fps_kdline_small", "bucket_fps_kdline_medium", "bucket_fps_kdline_large",
]
GRAPHS = [("knn", 8), ("knn", 2), ("mst", None)]
CLUSTERERS = ["label_propagation", "async_lpa", "louvain", "girvan_newman", "modularity", "kernighan_lin"]
TILES = [None, 40.0]


def check_wrappers_accept_seed() -> None:
    """Regression for the reported crash: every wrapper must accept seed=."""
    import networkx as nx

    g = nx.karate_club_graph()
    for name in CLUSTERERS:
        fn = getattr(cd, {
            "label_propagation": "label_propagation",
            "async_lpa": "asyn_lpa_communities",
            "louvain": "louvain",
            "girvan_newman": "girvan_newman",
            "modularity": "modularity",
            "kernighan_lin": "kernighan_lin",
        }[name])
        clusters = fn(g, seed=123)
        assert clusters and all(isinstance(m, (int, np.integer)) for c in clusters for m in c), name
    print("ok: all 6 community wrappers accept seed= and return node indices")


def run_one(feats, names, pts, params, seed=42):
    r = headless.run_tiled_pipeline(pts, feats, names, params, seed)
    ids = r["full_ids"]
    assert ids.dtype == np.int64 and len(ids) == len(pts)
    assert r["n_clusters"] >= 1, params
    assert (ids >= 0).all(), f"unassigned points in {params}"
    return r


def main() -> int:
    check_wrappers_accept_seed()
    with tempfile.TemporaryDirectory() as tmp:
        las_path = os.path.join(tmp, "cloud.las")
        make_labelled_las(las_path, n_per_class=80)  # 240 points, 3 labelled blobs
        feats, names, pts = headless.load_point_cloud(las_path)
        assert "intensity" in names

        # Sweep A: subsampling x graph x clusterer x tile (252 combos)
        failures = []
        n = 0
        for sub, (gmethod, k), algo, tile in itertools.product(
            SUBSAMPLERS, GRAPHS, CLUSTERERS, TILES
        ):
            params = {
                "subsampling": sub, "subsample_size": 48,
                "superpoint_graph": gmethod, "knn": k or 8,
                "community_detection": algo,
                "cluster_dims": ["x", "y", "z"], "cluster_dim_weights": {},
                "tile_size": tile,
            }
            n += 1
            try:
                run_one(feats, names, pts, params)
            except Exception as e:  # noqa: BLE001
                failures.append((params, f"{type(e).__name__}: {e}"))
        print(f"sweep A: {n} combos, {len(failures)} failures")
        for params, err in failures[:10]:
            print("  FAIL", params, "->", err)
        assert not failures, f"{len(failures)} failing combos"

        # Sweep B: dims/weights variants x clusterer (12 combos)
        failures = []
        for dims, weights, algo in itertools.product(
            ([["x", "y", "z"]], [["x", "y", "z", "intensity"]]),
            ({}, {"intensity": 2.0}),
            CLUSTERERS,
        ):
            params = {
                "subsampling": "bucket_fps_kdline_medium", "subsample_size": 48,
                "superpoint_graph": "knn", "knn": 8,
                "community_detection": algo,
                "cluster_dims": dims, "cluster_dim_weights": weights,
                "tile_size": None,
            }
            try:
                run_one(feats, names, pts, params)
            except Exception as e:  # noqa: BLE001
                failures.append((params, f"{type(e).__name__}: {e}"))
        print(f"sweep B: 12 combos, {len(failures)} failures")
        for params, err in failures[:10]:
            print("  FAIL", params, "->", err)
        assert not failures

        # Sweep C: subsample_size >= n (all points kept) x graph x clusterer (8 combos)
        failures = []
        for size, (gmethod, k), algo in itertools.product(
            [500], GRAPHS[:2], ["louvain", "girvan_newman"]
        ):
            params = {
                "subsampling": "random", "subsample_size": size,
                "superpoint_graph": gmethod, "knn": k or 8,
                "community_detection": algo,
                "cluster_dims": ["x", "y", "z"], "cluster_dim_weights": {},
                "tile_size": None,
            }
            try:
                r = run_one(feats, names, pts, params)
                assert r["n_subsampled"] == len(pts)
            except Exception as e:  # noqa: BLE001
                failures.append((params, f"{type(e).__name__}: {e}"))
        print(f"sweep C: 8 combos, {len(failures)} failures")
        assert not failures

        # Determinism spot check across the fixed clusterers under seed.
        for algo in CLUSTERERS:
            params = {
                "subsampling": "random", "subsample_size": 48,
                "superpoint_graph": "knn", "knn": 8,
                "community_detection": algo,
                "cluster_dims": ["x", "y", "z"], "cluster_dim_weights": {},
                "tile_size": 40.0,
            }
            a = run_one(feats, names, pts, params, seed=42)["full_ids"]
            b = run_one(feats, names, pts, params, seed=42)["full_ids"]
            assert np.array_equal(a, b), f"{algo} not seed-deterministic"
        print("ok: all clusterers seed-deterministic under tiling")
    print("all combination checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
