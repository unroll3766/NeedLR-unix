# tests/check_grid_search.py
"""Checks for the headless grid search (algorithms/headless.py + grid_search.py).

Run from the repo root with the NeedLR env python:
    python tests/check_grid_search.py
Exits 0 on success. All artifacts go to a temp dir; the repo is untouched.
"""

import csv
import json
import os
import subprocess
import sys
import tempfile

import laspy
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from algorithms import community_detection as cd  # noqa: E402
from algorithms import headless  # noqa: E402

ENV_PYTHON = sys.executable


def make_labelled_las(path: str, n_per_class: int = 150, seed: int = 0) -> np.ndarray:
    """Three well-separated Gaussian blobs labelled 0/1/2 in a LAS file.

    Returns the (N, 3) xyz array so tests can reason about geometry."""
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [0.0, 50.0, 0.0]])
    xs, labels = [], []
    for c in range(3):
        xs.append(centers[c] + rng.normal(0, 1.0, size=(n_per_class, 3)))
        labels.extend([c] * n_per_class)
    points = np.vstack(xs)
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.offsets = points.min(axis=0)
    header.scales = [0.001, 0.001, 0.001]
    las = laspy.LasData(header)
    las.x, las.y, las.z = points[:, 0], points[:, 1], points[:, 2]
    las.classification = np.asarray(labels, dtype=np.uint8)
    las.write(path)
    return points


def check_seed_plumbing() -> None:
    import networkx as nx

    g = nx.karate_club_graph()
    a = cd.louvain(g, seed=123)
    b = cd.louvain(g, seed=123)
    assert a == b, "louvain with same seed must be deterministic"
    a = cd.asyn_lpa_communities(g, seed=123)
    b = cd.asyn_lpa_communities(g, seed=123)
    assert a == b, "asyn_lpa with same seed must be deterministic"
    headless.seed_all(7)
    a = cd.label_propagation(g)
    headless.seed_all(7)
    b = cd.label_propagation(g)
    assert a == b, "label_propagation must be deterministic under seed_all"
    print("ok: seed plumbing (louvain/asyn_lpa seed kwarg, label_propagation via seed_all)")


def check_clustering_matrix() -> None:
    feats = np.array([[1.0, 10.0, 100.0], [2.0, 20.0, 200.0]])
    names = ["x", "y", "z"]
    m = headless.clustering_matrix(feats, names, ["x", "z"], {"z": 0.5})
    assert np.allclose(m, [[1.0, 50.0], [2.0, 100.0]]), m
    m = headless.clustering_matrix(feats, names, ["X", "Y"])  # case-insensitive
    assert np.allclose(m, feats[:, :2]), m
    m = headless.clustering_matrix(feats, names, ["nonexistent"])
    assert np.allclose(m, feats), "unknown dims fall back to xyz"
    print("ok: clustering_matrix dim selection, weights, case-insensitivity, fallback")


def check_entropy_and_score() -> None:
    labels = np.array([0, 0, 1, 1])
    # Perfect clusters -> zero entropy.
    _, mean_h = headless.conditional_entropies(labels, np.array([0, 0, 1, 1]))
    assert mean_h == 0.0, mean_h
    # One mixed cluster -> H = log 2.
    _, mean_h = headless.conditional_entropies(labels, np.array([0, 0, 0, 0]))
    assert abs(mean_h - np.log(2)) < 1e-12, mean_h
    # grid_score: K=2, C=2, N=4, H=0 -> homogeneity e^beta, count factor 1.
    score, hom, cnt = headless.grid_score(0.0, n_clusters=2, n_subsampled=4, n_classes=2, beta=5.0)
    assert abs(hom - np.exp(5.0)) < 1e-9 and cnt == 1.0 and abs(score - np.exp(5.0)) < 1e-9
    # Worst case C=N -> count factor 0 -> score 0.
    score, hom, cnt = headless.grid_score(0.0, 4, 4, 2, 5.0)
    assert cnt == 0.0 and score == 0.0
    # C < K clamps the count factor to 1; H=log2 with K=2 normalizes to 1.
    score, hom, cnt = headless.grid_score(np.log(2), 1, 4, 2, 5.0)
    assert cnt == 1.0 and abs(hom - 1.0) < 1e-12 and abs(score - 1.0) < 1e-12
    # Log-scaled count: K=2, N=1024, C=256 -> 1 - log(128)/log(512) = 1 - 7/9.
    # The old linear factor gave 1 - 254/1022 ~= 0.751 here (nearly no penalty).
    score, hom, cnt = headless.grid_score(0.0, 256, 1024, 2, 5.0)
    assert abs(cnt - (1.0 - 7.0 / 9.0)) < 1e-9, cnt
    # N <= K with C > K -> count 0 (degenerate, no division by zero).
    score, hom, cnt = headless.grid_score(0.0, 3, 2, 2, 5.0)
    assert cnt == 0.0
    # grid_score with an explicit count_factor (budget window) uses it as-is.
    score, hom, cnt = headless.grid_score(0.0, 999, 1024, 2, 5.0, count_factor=0.25)
    assert cnt == 0.25 and abs(score - np.exp(5.0) * 0.25) < 1e-9
    print("ok: conditional_entropies and grid_score edge cases")

    # budget_window_factor: fraction of tiles inside the window + all-in flag.
    frac, all_in = headless.budget_window_factor([150, 180], 100, 200)
    assert frac == 1.0 and all_in
    frac, all_in = headless.budget_window_factor([150, 500], 100, 200)
    assert frac == 0.5 and not all_in
    frac, all_in = headless.budget_window_factor([50], 100, 200)
    assert frac == 0.0 and not all_in
    frac, all_in = headless.budget_window_factor([], 100, 200)
    assert frac == 0.0 and not all_in
    print("ok: budget_window_factor")

    # accuracy_at_budget: two pure clusters labeled by majority -> acc 1.0,
    # in budget; a third mixed/oversized tile flags over_budget and lowers
    # the count factor to the fraction of in-window tiles.
    labels = np.array([1, 1, 2, 2, 3, 3])
    ids = np.array([0, 0, 1, 1, 2, 2])
    acc = headless.accuracy_at_budget(labels, ids, [2, 2], 100, 200)
    assert acc["acc_all"] == 1.0 and acc["acc_all_excl0"] == 1.0
    assert acc["over_budget"] and acc["count_factor"] == 0.0  # 2 < 100
    acc = headless.accuracy_at_budget(labels, ids, [150], 100, 200)
    assert not acc["over_budget"] and acc["count_factor"] == 1.0
    # mixed cluster: labels [0,0,2] in cluster 0 -> majority 0, so the class-2
    # point is mislabeled; excl0 then only sees the class-2 points.
    labels0 = np.array([0, 0, 2, 2])
    ids0 = np.array([0, 0, 0, 1])
    acc0 = headless.accuracy_at_budget(labels0, ids0, [2], 1, 10)
    assert acc0["acc_all"] == 0.75 and acc0["acc_all_excl0"] == 0.5
    # labels not starting at 0: majority values must map back to original labels
    labels5 = np.array([5, 5, 7, 7])
    ids5 = np.array([0, 0, 1, 1])
    acc5 = headless.accuracy_at_budget(labels5, ids5, [2], 1, 10)
    assert acc5["acc_all"] == 1.0 and acc5["acc_all_excl0"] == 1.0
    labels5b = np.array([5, 5, 7, 5])
    acc5b = headless.accuracy_at_budget(labels5b, ids5, [2], 1, 10)
    # excl0 only drops label 0, and these labels are 5/7 -> same as acc_all here
    assert acc5b["acc_all"] == 0.75 and acc5b["acc_all_excl0"] == 0.75
    print("ok: accuracy_at_budget (majority labels, whole-cloud acc, per-tile window)")


def check_assign_clusters() -> None:
    original = np.array([[0.0, 0, 0], [0.1, 0, 0], [10.0, 0, 0], [10.1, 0, 0]])
    sampled = np.array([[0.0, 0, 0], [10.0, 0, 0]])
    clusters = [[0], [1]]
    ids = headless.assign_clusters_to_full(original, sampled, clusters)
    assert list(ids) == [0, 0, 1, 1], ids
    # Regression: cluster ids must survive beyond the int8 range. 300
    # singleton clusters on 300 sampled points; ids 128..299 would wrap
    # (and 256 would collide with cluster 0) if an int8 cast were used.
    rng = np.random.default_rng(1)
    sampled = rng.normal(size=(300, 3))
    original = sampled + rng.normal(scale=1e-6, size=sampled.shape)
    clusters = [[i] for i in range(300)]
    ids = headless.assign_clusters_to_full(original, sampled, clusters)
    assert ids.dtype == np.int64 and sorted(ids.tolist()) == list(range(300)), ids[:10]
    print("ok: assign_clusters_to_full nearest-neighbour mapping + >127 cluster ids")


def check_pipeline_determinism(tmp: str, points: np.ndarray) -> None:
    las_path = os.path.join(tmp, "cloud.las")
    features, names, pts = headless.load_point_cloud(las_path)
    # LAS stores scaled ints; scale is 0.001, so allow half a scale step.
    assert np.allclose(pts, points, atol=5e-4), "xyz round-trip through LAS"
    assert names[:3] == ["x", "y", "z"] and "classification" in names
    params = {
        "subsampling": "random",
        "subsample_size": 128,
        "superpoint_graph": "knn",
        "knn": 8,
        "community_detection": "louvain",
        "cluster_dims": ["x", "y", "z"],
        "cluster_dim_weights": {},
    }
    r1 = headless.run_pipeline(pts, features, names, params, seed=42)
    r2 = headless.run_pipeline(pts, features, names, params, seed=42)
    assert r1["clusters"] == r2["clusters"], "same seed must give identical clusters"
    assert list(r1["sampled_indices"]) == list(r2["sampled_indices"])
    assert len(r1["sampled_indices"]) == 128
    assert set(r1["timings"]) == {"downsample", "graph", "cluster"}
    print("ok: headless pipeline determinism with fixed seed (random subsampling + louvain)")


def check_tiling(tmp: str, points: np.ndarray) -> None:
    rng = np.random.default_rng(3)
    cloud = rng.uniform(0, 100, size=(500, 3))
    tiles = headless.tile_indices(cloud, 25.0)
    assert sum(len(t) for t in tiles) == 500, "tiles must partition the cloud"
    assert len(np.concatenate(tiles)) == len(np.unique(np.concatenate(tiles))), "no point in two tiles"
    assert len(headless.tile_indices(cloud, None)) == 1, "tile_size None -> single tile"
    assert len(headless.tile_indices(cloud, 0)) == 1

    las_path = os.path.join(tmp, "cloud.las")
    features, names, pts = headless.load_point_cloud(las_path)
    params = {
        "subsampling": "random",
        "subsample_size": 64,
        "superpoint_graph": "knn",
        "knn": 8,
        "community_detection": "louvain",
        "cluster_dims": ["x", "y", "z"],
        "cluster_dim_weights": {},
        "tile_size": 30.0,
    }
    r1 = headless.run_tiled_pipeline(pts, features, names, params, seed=42)
    r2 = headless.run_tiled_pipeline(pts, features, names, params, seed=42)
    assert np.array_equal(r1["full_ids"], r2["full_ids"]), "tiled run must be seed-deterministic"
    assert r1["n_tiles"] > 1 and (r1["full_ids"] >= 0).all(), "every point assigned a cluster"
    assert r1["n_clusters"] == len(np.unique(r1["full_ids"]))
    assert set(r1["timings"]) == {"downsample", "graph", "cluster", "assign", "tile", "merge"}
    # tile_size None must be exactly the untiled path (single tile, seed+0 == seed).
    params["tile_size"] = None
    rt = headless.run_tiled_pipeline(pts, features, names, params, seed=42)
    ru = headless.run_pipeline(pts, features, names, params, seed=42)
    ru_ids = headless.assign_clusters_to_full(pts, pts[ru["sampled_indices"]], ru["clusters"])
    assert np.array_equal(rt["full_ids"], ru_ids) and rt["n_tiles"] == 1
    # Regression: tiny tiles with knn k > tile size must not crash (k clamped),
    # and an empty cluster list must yield -1, not uninitialized memory.
    params["tile_size"] = 1.0
    rs = headless.run_tiled_pipeline(pts, features, names, params, seed=42)
    assert (rs["full_ids"] >= 0).all() and rs["n_tiles"] > 10
    assert (headless.assign_clusters_to_full(pts, pts, []) == -1).all()
    print("ok: tiling partitions cloud, per-tile seeds deterministic, untiled path unchanged")
    print("ok: tiny-tile knn clamp + empty-cluster assignment returns -1")


def check_cli_end_to_end(tmp: str, las_path: str) -> None:
    grid = {
        "subsampling": ["bucket_fps_kdline_medium", "random"],
        "subsample_size": [128],
        "superpoint_graph": ["knn"],
        "knn": [8],
        "community_detection": ["louvain", "label_propagation"],
        "cluster_dims": [["x", "y", "z"]],
        "cluster_dim_weights": [{}],
        "tile_size": [None, 30.0],
    }
    grid_path = os.path.join(tmp, "grid.json")
    with open(grid_path, "w") as f:
        json.dump(grid, f)
    out_csv = os.path.join(tmp, "results.csv")
    best_las = os.path.join(tmp, "best.las")
    cmd = [
        ENV_PYTHON,
        os.path.join(REPO, "grid_search.py"),
        "--cloud", las_path,
        "--label-dim", "classification",
        "--grid", grid_path,
        "--seed", "42",
        "--out", out_csv,
        "--best-labeled", best_las,
        # wide budget window so the tiny test cloud is not over budget
        "--budget-min", "1", "--budget-max", "100000",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp)
    assert proc.returncode == 0, proc.stderr
    with open(out_csv) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8, f"expected 8 grid rows, got {len(rows)}"
    accs = [float(r["acc_all"]) for r in rows]
    assert accs == sorted(accs, reverse=True), "CSV must be sorted by acc_all desc (default rank)"
    for r in rows:
        assert 0.0 <= float(r["score"])
        assert int(r["n_classes"]) == 3
        if r["tile_size"] == "null":
            assert int(r["n_subsampled"]) == 128
        else:
            # tiled: sum over tiles; each tile here is smaller than 128 points
            assert 0 < int(r["n_subsampled"]) <= 450
        assert 0.0 <= float(r["acc_all"]) <= 1.0
        assert 0.0 <= float(r["acc_all_excl0"]) <= 1.0
        assert r["over_budget"] == "0"
        assert 0.0 <= float(r["count_factor"]) <= 1.0
        if r["tile_size"] == "null":
            assert int(r["n_tiles"]) == 1
        else:
            assert float(r["tile_size"]) == 30.0 and int(r["n_tiles"]) > 1
        for t in ("t_downsample", "t_graph", "t_cluster", "t_assign", "t_merge", "t_tile", "t_total"):
            assert float(r[t]) >= 0.0
    best = laspy.read(best_las)
    assert "needlr_cluster" in best.point_format.dimension_names
    ids = np.asarray(best.needlr_cluster)
    assert len(ids) == 450 and ids.min() >= 0 and ids.max() < int(rows[0]["n_clusters"])
    # Well-separated blobs should be labeled near-perfectly by the best combo.
    assert float(rows[0]["acc_all"]) > 0.9, rows[0]

    # --rank-by score re-sorts the same grid by score and picks the score-best run.
    out_score = os.path.join(tmp, "results_score.csv")
    cmd2 = cmd + ["--out", out_score, "--rank-by", "score"]  # later --out wins
    proc = subprocess.run(cmd2, capture_output=True, text=True, cwd=tmp)
    assert proc.returncode == 0, proc.stderr
    with open(out_score) as f:
        rows_score = list(csv.DictReader(f))
    scores = [float(r["score"]) for r in rows_score]
    assert scores == sorted(scores, reverse=True)
    assert float(rows_score[0]["score"]) == max(float(r["score"]) for r in rows)

    # Tight default budget (100-200 per tile): the tiny cloud is over budget,
    # rows keep their accuracy columns but are flagged and sorted last.
    out_tight = os.path.join(tmp, "results_tight.csv")
    cmd3 = [c for c in cmd[:-4]] + ["--out", out_tight]  # drop budget flags
    proc = subprocess.run(cmd3, capture_output=True, text=True, cwd=tmp)
    assert proc.returncode == 0, proc.stderr
    with open(out_tight) as f:
        rows_tight = list(csv.DictReader(f))
    assert all(r["over_budget"] == "1" for r in rows_tight)
    assert all(r["acc_all"] != "" for r in rows_tight), "over-budget rows keep accuracy"
    assert all(float(r["count_factor"]) == 0.0 for r in rows_tight)
    print("ok: CLI end-to-end (8 combos incl. tiled, acc-sorted CSV, budget flags, best-combo LAS export)")
    print("ok: --rank-by score re-sorts by score and picks the score-best run")


def check_verbosity(tmp: str) -> None:
    import contextlib
    import io

    from algorithms import progress

    las_path = os.path.join(tmp, "cloud.las")
    features, names, pts = headless.load_point_cloud(las_path)
    params = {
        "subsampling": "random", "subsample_size": 64,
        "superpoint_graph": "knn", "knn": 8,
        "community_detection": "louvain",
        "cluster_dims": ["x", "y", "z"], "cluster_dim_weights": {},
        "tile_size": 30.0,
    }
    out, err = io.StringIO(), io.StringIO()
    progress.VERBOSE = False
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        headless.run_tiled_pipeline(pts, features, names, params, seed=42, verbose=False)
    assert "Creating KNN graph" not in out.getvalue() and "Applying" not in out.getvalue()
    assert "processing tile" not in err.getvalue()
    out, err = io.StringIO(), io.StringIO()
    progress.VERBOSE = True
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        r = headless.run_tiled_pipeline(pts, features, names, params, seed=42, verbose=True)
    assert "Creating KNN graph" in out.getvalue() and "Applying louvain" in out.getvalue()
    assert f"processing tile 1 of {r['n_tiles']}" in err.getvalue()
    assert f"processing tile {r['n_tiles']} of {r['n_tiles']}" in err.getvalue()
    progress.VERBOSE = True
    print("ok: stage prints silent by default, 'processing tile X of N' with verbose")


def check_jobs_argv_parsing() -> None:
    import grid_search
    old = sys.argv
    try:
        sys.argv = ["grid_search.py", "--jobs", "4"]
        assert grid_search._jobs_from_argv() == 4
        sys.argv = ["grid_search.py", "--jobs=7"]
        assert grid_search._jobs_from_argv() == 7
        sys.argv = ["grid_search.py"]
        assert grid_search._jobs_from_argv() == 1
        sys.argv = ["grid_search.py", "--jobs", "bogus"]
        assert grid_search._jobs_from_argv() == 1
    finally:
        sys.argv = old
    print("ok: --jobs argv parsing (--jobs N and --jobs=N forms)")


def check_parallel_and_resume(tmp: str, las_path: str) -> None:
    grid = {
        "subsampling": ["bucket_fps_kdline_medium", "random"],
        "subsample_size": [64],
        "superpoint_graph": ["knn"],
        "knn": [8],
        "community_detection": ["louvain", "label_propagation"],
        "cluster_dims": [["x", "y", "z"]],
        "cluster_dim_weights": [{}],
        "tile_size": [None, 30.0],
    }
    grid_path = os.path.join(tmp, "grid2.json")
    with open(grid_path, "w") as f:
        json.dump(grid, f)

    def run_cli(out_csv, extra):
        cmd = [
            ENV_PYTHON, os.path.join(REPO, "grid_search.py"),
            "--cloud", las_path, "--label-dim", "classification",
            "--grid", grid_path, "--seed", "42", "--out", out_csv, *extra,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp)
        assert proc.returncode == 0, proc.stderr
        with open(out_csv) as f:
            return list(csv.DictReader(f))

    serial = run_cli(os.path.join(tmp, "serial.csv"), [])
    parallel = run_cli(os.path.join(tmp, "par.csv"), ["--jobs", "2"])
    assert len(serial) == len(parallel) == 8
    # Parallel results must be identical to serial (fixed per-combo seeds).
    key = lambda r: tuple(r[k] for k in ("subsampling", "community_detection", "tile_size"))
    sm = {key(r): r for r in serial}
    pm = {key(r): r for r in parallel}
    for k in sm:
        assert sm[k]["score"] == pm[k]["score"], (k, sm[k]["score"], pm[k]["score"])
        assert sm[k]["n_clusters"] == pm[k]["n_clusters"]
        assert sm[k]["acc_all"] == pm[k]["acc_all"]
    print("ok: --jobs 2 gives identical results to serial (deterministic seeds)")

    # --best-labeled under --jobs 2: the pool no longer ships full_ids, so the
    # parent re-runs the best combo in-process; the export must match serial.
    best_serial = os.path.join(tmp, "best_serial.las")
    best_par = os.path.join(tmp, "best_par.las")
    run_cli(os.path.join(tmp, "bs.csv"), ["--best-labeled", best_serial])
    run_cli(os.path.join(tmp, "bp.csv"), ["--jobs", "2", "--best-labeled", best_par])
    ids_s = np.asarray(laspy.read(best_serial).needlr_cluster)
    ids_p = np.asarray(laspy.read(best_par).needlr_cluster)
    assert len(ids_s) == len(ids_p) and (ids_s == ids_p).all(), \
        "parallel --best-labeled export must equal serial export"
    print("ok: --jobs 2 --best-labeled export matches serial (ids re-run in parent)")

    # Parallel progress lines must carry the full metrics (not cut off at
    # score/error) and print the score as a rounded plain float.
    proc = subprocess.run(
        [ENV_PYTHON, os.path.join(REPO, "grid_search.py"), "--cloud", las_path,
         "--label-dim", "classification", "--grid", grid_path, "--seed", "42",
         "--out", os.path.join(tmp, "par2.csv"), "--jobs", "2"],
        capture_output=True, text=True, cwd=tmp,
    )
    assert proc.returncode == 0, proc.stderr
    starts = [l for l in proc.stderr.splitlines() if l.startswith("[start] run=")]
    assert len(starts) == 8 and all("pid=" in l for l in starts), starts
    # Pool start + fork-shared cloud: workers must NOT re-read the file.
    assert "[pool] starting 2 workers" in proc.stderr
    workers = [l for l in proc.stderr.splitlines() if l.startswith("[worker]")]
    assert any("cloud ready" in l and "shared=True" in l for l in workers), workers
    line = next(l for l in proc.stderr.splitlines()
                if l.startswith("[") and "score=" in l)
    assert " t=" in line and line.rstrip().endswith("error=-"), line
    assert "acc=" in line and "acc_excl0=" in line and "clusters=" in line, line
    score_txt = line.split("score=")[1].split()[0]
    assert len(score_txt.split(".")[1]) <= 6, score_txt
    print("ok: parallel progress line has full metrics, rounded score")

    # Resume: run a 2-combo grid, then resume the full 8-combo grid on that CSV.
    small = {k: v[:1] for k, v in grid.items()}
    small["subsampling"] = ["random"]
    small_path = os.path.join(tmp, "grid_small.json")
    with open(small_path, "w") as f:
        json.dump(small, f)
    resume_csv = os.path.join(tmp, "resume.csv")
    cmd = [
        ENV_PYTHON, os.path.join(REPO, "grid_search.py"), "--cloud", las_path,
        "--label-dim", "classification", "--grid", small_path, "--seed", "42",
        "--out", resume_csv,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp)
    assert proc.returncode == 0, proc.stderr
    resumed = run_cli(resume_csv, ["--grid", grid_path, "--resume"])
    assert len(resumed) == 8, f"resume must keep previous rows + new ones, got {len(resumed)}"
    for r in resumed:
        assert key(r) in sm
        assert r["score"] == sm[key(r)]["score"]
    print("ok: --resume keeps previous rows and skips done combos")

    # --resume on a non-grid-search CSV must fail with a clear error.
    foreign = os.path.join(tmp, "foreign.csv")
    with open(foreign, "w") as f:
        f.write("a,b\n1,2\n")
    proc = subprocess.run(
        [ENV_PYTHON, os.path.join(REPO, "grid_search.py"), "--cloud", las_path,
         "--label-dim", "classification", "--grid", grid_path, "--seed", "42",
         "--out", foreign, "--resume"],
        capture_output=True, text=True, cwd=tmp,
    )
    assert proc.returncode != 0 and "not a grid_search CSV" in proc.stderr, proc.stderr
    print("ok: --resume on a foreign CSV raises a clear error")

    # Error handling: one invalid combo must not kill the grid.
    bad = dict(grid)
    bad["subsampling"] = ["not_a_method", "random"]
    bad_path = os.path.join(tmp, "grid_bad.json")
    with open(bad_path, "w") as f:
        json.dump(bad, f)
    out_bad = os.path.join(tmp, "bad.csv")
    proc = subprocess.run(
        [ENV_PYTHON, os.path.join(REPO, "grid_search.py"), "--cloud", las_path,
         "--label-dim", "classification", "--grid", bad_path, "--seed", "42",
         "--out", out_bad, "--jobs", "2"],
        capture_output=True, text=True, cwd=tmp,
    )
    assert proc.returncode == 0, proc.stderr
    with open(out_bad) as f:
        bad_rows = list(csv.DictReader(f))
    errs = [r for r in bad_rows if r["error"]]
    oks = [r for r in bad_rows if not r["error"]]
    assert len(errs) == 4 and len(oks) == 4, (len(errs), len(oks))
    assert all(r["score"] == "" for r in errs), "error rows must sort last with empty score"
    assert all(float(r["score"]) >= 0 for r in oks)
    print("ok: failing combo produces an error row without killing the grid")


def check_serial_error_rows_and_empty_cloud(tmp: str, las_path: str) -> None:
    # A grid with one invalid subsampling method, run SERIALLY (default
    # --jobs 1): the bad combos must become error rows, not kill the run.
    grid_path = os.path.join(tmp, "grid_cli.json")
    grid = {
        "subsampling": ["not_a_method", "random"],
        "subsample_size": [64],
        "superpoint_graph": ["knn"],
        "knn": [8],
        "community_detection": ["label_propagation"],
    }
    with open(grid_path, "w") as f:
        json.dump(grid, f)
    out_bad = os.path.join(tmp, "bad_serial.csv")
    proc = subprocess.run(
        [ENV_PYTHON, os.path.join(REPO, "grid_search.py"), "--cloud", las_path,
         "--label-dim", "classification", "--grid", grid_path, "--seed", "42",
         "--out", out_bad],
        capture_output=True, text=True, cwd=tmp,
    )
    assert proc.returncode == 0, proc.stderr
    with open(out_bad) as f:
        rows = list(csv.DictReader(f))
    errs = [r for r in rows if r["error"]]
    oks = [r for r in rows if not r["error"]]
    assert len(errs) == 1 and len(oks) == 1, (len(errs), len(oks))
    assert "not_a_method" in errs[0]["error"]
    assert errs[0]["score"] == ""
    print("ok: serial mode turns a failing combo into an error row (exit 0)")

    # An empty LAS must fail fast with a clear message, not a raw crash.
    empty_path = os.path.join(tmp, "empty.las")
    header = laspy.LasHeader(point_format=3, version="1.2")
    laspy.LasData(header).write(empty_path)
    proc = subprocess.run(
        [ENV_PYTHON, os.path.join(REPO, "grid_search.py"), "--cloud", empty_path,
         "--label-dim", "classification", "--grid", grid_path, "--seed", "42",
         "--out", os.path.join(tmp, "empty.csv")],
        capture_output=True, text=True, cwd=tmp,
    )
    assert proc.returncode != 0, "empty cloud must exit nonzero"
    assert "contains no points" in proc.stderr, proc.stderr
    print("ok: empty cloud exits nonzero with a clear error")


def check_tiled_subsample_clamp(las_path: str) -> None:
    """tile_size=1.0 + subsample_size=1024 + knn k=16 (user-reported error):
    with CUDA fpsample present, small tiles made wrappers raise
    "n_pts should be >= n samples". Simulate that with a fake fpsample and
    require the clamp to kick in instead of an error row."""
    import algorithms.downsampling as ds

    class _FakeFpsample:
        def __getattr__(self, name):
            def _sampling(points, num_samples, **kw):
                if len(points) < num_samples:
                    raise ValueError("n_pts should be >= n samples")
                return np.arange(num_samples)

            return _sampling

    features, names, points = headless.load_point_cloud(las_path)
    params = {
        "subsampling": "bucket_fps_kdline_medium", "subsample_size": 1024,
        "superpoint_graph": "knn", "knn": 16,
        "community_detection": "louvain",
        "cluster_dims": ["x", "y", "z"], "cluster_dim_weights": {},
        "tile_size": 1.0,
    }
    real = ds._load_fpsample
    ds._load_fpsample = lambda: _FakeFpsample()
    try:
        r = headless.run_tiled_pipeline(points, features, names, params, seed=1)
    finally:
        ds._load_fpsample = real
    assert r["n_tiles"] > 1 and r["n_subsampled"] == len(points), (
        r["n_tiles"], r["n_subsampled"], len(points))
    print("ok: tiled run with subsample_size > tile size clamps instead of erroring")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        las_path = os.path.join(tmp, "cloud.las")
        points = make_labelled_las(las_path)
        check_seed_plumbing()
        check_clustering_matrix()
        check_entropy_and_score()
        check_assign_clusters()
        check_pipeline_determinism(tmp, points)
        check_tiling(tmp, points)
        check_verbosity(tmp)
        check_cli_end_to_end(tmp, las_path)
        check_jobs_argv_parsing()
        check_parallel_and_resume(tmp, las_path)
        check_serial_error_rows_and_empty_cloud(tmp, las_path)
        check_tiled_subsample_clamp(las_path)
    print("all grid-search checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
