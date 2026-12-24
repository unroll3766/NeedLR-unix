#!/usr/bin/env python
"""Headless NeedLR parameter grid search against a labelled point cloud.

Runs NeedLR's pipeline (downsample -> graph -> community detection) over the
cartesian product of a parameter grid, with a fixed seed, maps the clusters
back onto the full cloud, and scores each run against the ground-truth LAS
label dimension. Each run gets an accuracy-at-budget metric: every merged
cluster is labeled with its majority reference label (propagated to the full
cloud by nearest neighbor, as in the GUI export) and accuracy is measured on
the whole cloud; the labeling budget window [--budget-min, --budget-max] is
applied per tile, and runs with any tile outside it are flagged over_budget
and sorted last. Results are written to a CSV sorted by --rank-by (default
acc_all). The legacy score column is still computed (homogeneity times the
in-window tile fraction).

Example grid file:
{
  "subsampling": ["bucket_fps_kdline_medium", "random"],
  "subsample_size": [1024, 2048],
  "superpoint_graph": ["knn", "mst"],
  "knn": [8, 16],
  "community_detection": ["label_propagation", "louvain"],
  "cluster_dims": [["x", "y", "z"], ["x", "y", "z", "intensity"]],
  "cluster_dim_weights": [{}, {"intensity": 0.5}],
  "tile_size": [null, 50.0]
}

Usage:
  python grid_search.py --cloud scene.las --label-dim classification \
      --grid grid.json --out results.csv --best-labeled best.las --jobs 8
"""

import argparse
import csv
import itertools
import json
import os
import sys
import time


def _jobs_from_argv() -> int:
    """Extract --jobs from sys.argv, handling both '--jobs 4' and '--jobs=4'."""
    for a in sys.argv[1:]:
        if a.startswith("--jobs="):
            try:
                return int(a.split("=", 1)[1])
            except ValueError:
                return 1
    if "--jobs" in sys.argv:
        try:
            return int(sys.argv[sys.argv.index("--jobs") + 1])
        except (ValueError, IndexError):
            return 1
    return 1


def _limit_blas_threads_for_jobs() -> None:
    """With --jobs N, each worker process would otherwise spawn one BLAS
    thread per core (OpenBLAS default), oversubscribing the machine N-fold.
    Must run before numpy/scipy are imported, hence the sys.argv pre-scan."""
    if _jobs_from_argv() > 1:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(var, "1")


_limit_blas_threads_for_jobs()

import numpy as np  # noqa: E402

from algorithms import headless, progress  # noqa: E402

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
    "acc_all",
    "acc_all_excl0",
    "over_budget",
    "t_downsample",
    "t_graph",
    "t_cluster",
    "t_assign",
    "t_merge",
    "t_tile",
    "t_total",
    "error",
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


def _param_value(v) -> str:
    """Canonical string form of a grid value, as written to the CSV."""
    return json.dumps(v) if isinstance(v, (list, dict)) or v is None else str(v)


def _compute_row(
    run: int,
    params: dict,
    seed: int,
    beta: float,
    points: np.ndarray,
    features: np.ndarray,
    feature_names: list[str],
    labels: np.ndarray,
    n_classes: int,
    budget_min: int = 100,
    budget_max: int = 200,
    verbose: bool = False,
) -> tuple[dict, np.ndarray]:
    """Run one grid combination and build its result row. Shared by the
    serial and multiprocessing paths. A failing combo yields an error row
    (score None, error message set) instead of raising, in both modes."""
    try:
        return _compute_row_inner(
            run, params, seed, beta, points, features, feature_names, labels,
            n_classes, budget_min, budget_max, verbose,
        )
    except Exception as e:  # noqa: BLE001 - reported in the CSV row
        row = {
            "run": run,
            **{k: _param_value(v) for k, v in params.items()},
            "n_classes": n_classes,
            "score": None,
            "error": f"{type(e).__name__}: {e}",
        }
        return row, None


def _compute_row_inner(
    run: int,
    params: dict,
    seed: int,
    beta: float,
    points: np.ndarray,
    features: np.ndarray,
    feature_names: list[str],
    labels: np.ndarray,
    n_classes: int,
    budget_min: int,
    budget_max: int,
    verbose: bool,
) -> tuple[dict, np.ndarray]:
    t_start = time.perf_counter()
    result = headless.run_tiled_pipeline(
        points, features, feature_names, params, seed, verbose=verbose
    )
    full_ids = result["full_ids"]

    _, mean_entropy = headless.conditional_entropies(labels, full_ids)
    # Labeling-effort accuracy at budget: majority label per merged cluster,
    # compared on the whole cloud; the budget window is per tile.
    acc = headless.accuracy_at_budget(
        labels, full_ids, result["per_tile_clusters"], budget_min, budget_max
    )
    score, homogeneity, count_factor = headless.grid_score(
        mean_entropy, result["n_clusters"], result["n_subsampled"], n_classes, beta,
        count_factor=acc["count_factor"],
    )
    timings = result["timings"]
    row = {
        "run": run,
        **{k: _param_value(v) for k, v in params.items()},
        "n_tiles": result["n_tiles"],
        "n_subsampled": result["n_subsampled"],
        "n_clusters": result["n_clusters"],
        "n_classes": n_classes,
        "mean_entropy": round(mean_entropy, 6),
        "homogeneity": round(homogeneity, 6),
        "count_factor": round(count_factor, 6),
        "score": round(score, 6),
        "acc_all": round(acc["acc_all"], 6),
        "acc_all_excl0": round(acc["acc_all_excl0"], 6),
        "over_budget": int(acc["over_budget"]),
        "t_downsample": round(timings["downsample"], 4),
        "t_graph": round(timings["graph"], 4),
        "t_cluster": round(timings["cluster"], 4),
        "t_assign": round(timings["assign"], 4),
        "t_merge": round(timings["merge"], 4),
        "t_tile": round(timings["tile"], 4),
        "t_total": round(time.perf_counter() - t_start, 4),
        "error": "",
    }
    return row, full_ids


# Per-worker cloud cache for the multiprocessing pool (initializer runs once
# per worker process, so the LAS is not re-read for every grid combination).
# With the fork start method (Linux default) the parent fills _SHARED_CLOUD
# once and every worker inherits the arrays via copy-on-write -- no per-worker
# file reads. With spawn (macOS/Windows default) the child re-imports this
# module with an empty _SHARED_CLOUD and falls back to reading the file.
_WORKER_STATE: dict = {}
_SHARED_CLOUD: dict = {}


def _compact_params(params: dict) -> str:
    """One-line param summary for start/progress log lines."""
    return " ".join(
        f"{k}={_param_value(v)}" for k, v in params.items()
        if k not in ("cluster_dims", "cluster_dim_weights")
    )


def _init_worker(cloud_path: str, label_dim: str, verbose: bool = False) -> None:
    # spawn start methods re-import this module, so the parent process's
    # progress.VERBOSE setting does not carry over; set it here explicitly.
    progress.VERBOSE = verbose
    print(f"[worker] pid={os.getpid()} init start", file=sys.stderr)
    if _SHARED_CLOUD:
        _WORKER_STATE.update(_SHARED_CLOUD)
        shared = True
    else:
        features, feature_names, points = headless.load_point_cloud(cloud_path)
        labels = headless.load_label_dim(cloud_path, label_dim)
        _WORKER_STATE.update(
            features=features,
            feature_names=feature_names,
            points=points,
            labels=labels,
            n_classes=int(len(np.unique(labels))),
        )
        shared = False
    print(
        f"[worker] pid={os.getpid()} cloud ready ({len(_WORKER_STATE['points'])} "
        f"points, shared={shared})",
        file=sys.stderr,
    )


def _run_combo_worker(job: tuple) -> tuple[int, dict]:
    """Pool worker: run one combo, catching failures so one bad combo does
    not kill the whole grid. Returns (run index, row) only -- the full-cloud
    cluster-id array must NOT cross the result queue (it is N int64 values
    per combo; unpickling them single-threaded in the parent starves the
    workers). The best run's ids are re-computed in the parent on demand."""
    run, params, seed, beta, budget_min, budget_max, verbose = job
    print(
        f"[start] run={run} pid={os.getpid()} {_compact_params(params)}",
        file=sys.stderr,
    )
    row, _ = _compute_row(
        run, params, seed, beta,
        _WORKER_STATE["points"], _WORKER_STATE["features"],
        _WORKER_STATE["feature_names"], _WORKER_STATE["labels"],
        _WORKER_STATE["n_classes"], budget_min, budget_max, verbose=verbose,
    )
    return run, row


def _progress_line(done_i: int, total: int, row: dict) -> str:
    """One-line per-combo progress summary (stderr), shared by serial and
    parallel paths so both modes log the same fields."""
    return (
        f"[{done_i}/{total}] run={row['run']} score={row.get('score')} "
        f"clusters={row.get('n_clusters')} entropy={row.get('mean_entropy')} "
        f"acc={row.get('acc_all')} acc_excl0={row.get('acc_all_excl0')} "
        f"over={row.get('over_budget')} t={row.get('t_total')}s "
        f"error={row.get('error') or '-'}"
    )


def _load_existing_rows(out_path: str, keys: list[str]) -> list[dict]:
    """Rows from a previous run at --out (for --resume), with numeric fields
    converted back to numbers. Returns [] when there is no previous file."""
    if not os.path.exists(out_path):
        return []
    rows = []
    with open(out_path, newline="") as f:
        reader = csv.DictReader(f)
        missing = {"run", "score"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"--resume: {out_path} is not a grid_search CSV (missing columns: "
                f"{sorted(missing)})"
            )
        for row in reader:
            row["run"] = int(row["run"])
            for col in ("score", "acc_all", "acc_all_excl0"):
                try:
                    row[col] = float(row[col])
                except (TypeError, ValueError):
                    row[col] = None
            rows.append(row)
    return rows


def _param_tuple(row: dict, keys: list[str]) -> tuple:
    return tuple(row.get(k, "") for k in keys)


def _parse_param(raw: str):
    """Inverse of _param_value: turn a CSV cell back into a grid value."""
    if raw[:1] in ("[", "{", "n"):
        return json.loads(raw)
    try:
        return int(raw)
    except ValueError:
        try:
            return float(raw)
        except ValueError:
            return raw


def run_grid(
    cloud_path: str,
    label_dim: str,
    grid: dict,
    seed: int,
    beta: float,
    jobs: int = 1,
    resume: bool = False,
    out_path: str = "",
    budget_min: int = 100,
    budget_max: int = 200,
    verbose: bool = False,
) -> list[tuple[dict, object]]:
    """Run every grid combination headless and return one (result row,
    full-cloud cluster ids) pair per combination, unsorted. With jobs > 1
    the combinations run in a multiprocessing pool; results are identical to
    the serial run because every combo is seeded independently."""
    features, feature_names, points = headless.load_point_cloud(cloud_path)
    if len(points) == 0:
        raise ValueError(f"{cloud_path} contains no points")
    labels = headless.load_label_dim(cloud_path, label_dim)
    n_classes = int(len(np.unique(labels)))
    print(
        f"Loaded {len(points)} points, {len(feature_names)} dims, "
        f"label dim '{label_dim}' with {n_classes} classes",
        file=sys.stderr,
    )

    keys = list(grid.keys())
    combos = list(itertools.product(*(grid[k] for k in keys)))
    previous = _load_existing_rows(out_path, keys) if resume else []
    # Key results by param tuple, not run index: run indices are relative to
    # the current grid, so a resumed row from a smaller grid would otherwise
    # collide with an unrelated new combo.
    results: dict[tuple, tuple[dict, object]] = {
        _param_tuple(r, keys): (r, None) for r in previous
    }
    done = set(results)
    todo = [
        (i, dict(zip(keys, combo)), tuple(_param_value(v) for v in combo))
        for i, combo in enumerate(combos)
        if tuple(_param_value(v) for v in combo) not in done
    ]
    print(
        f"Grid has {len(combos)} combinations, {len(todo)} to run "
        f"(jobs={jobs}, {len(previous)} resumed)",
        file=sys.stderr,
    )
    if jobs > 1 and len(todo) > 1:
        from multiprocessing import Pool

        # Fork-inherit the already-loaded cloud instead of re-reading the LAS
        # once per worker (slow on network filesystems).
        _SHARED_CLOUD.update(
            features=features, feature_names=feature_names, points=points,
            labels=labels, n_classes=n_classes,
        )
        print(f"[pool] starting {jobs} workers", file=sys.stderr)
        with Pool(
            processes=jobs,
            initializer=_init_worker,
            initargs=(cloud_path, label_dim, verbose),
        ) as pool:
            jobs_list = [
                (i, params, seed, beta, budget_min, budget_max, verbose)
                for i, params, _ in todo
            ]
            for done_i, (run, row) in enumerate(
                pool.imap_unordered(_run_combo_worker, jobs_list), start=1
            ):
                params = dict(zip(keys, combos[run]))
                # full_ids stays None for pool results (see _run_combo_worker);
                # main re-runs the best combo in-process for --best-labeled.
                results[tuple(_param_value(params[k]) for k in keys)] = (row, None)
                print(_progress_line(done_i, len(todo), row), file=sys.stderr)
    else:
        for done_i, (i, params, key) in enumerate(todo, start=1):
            print(
                f"[start] run={i} pid={os.getpid()} {_compact_params(params)}",
                file=sys.stderr,
            )
            row, full_ids = _compute_row(
                i, params, seed, beta, points, features, feature_names, labels,
                n_classes, budget_min, budget_max, verbose=verbose,
            )
            results[key] = (row, full_ids)
            print(_progress_line(done_i, len(todo), row), file=sys.stderr)
    return list(results.values())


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
    parser.add_argument("--out", required=True, help="Output CSV path, sorted by the --rank-by column desc")
    parser.add_argument(
        "--best-labeled",
        default=None,
        help="Optional output LAS/LAZ with the best run's cluster ids as an extra dim",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Worker processes for the grid (default: 1 = serial). Results are "
        "identical for any jobs value because each combo is seeded independently.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip combinations already present in --out (requires a previous run)",
    )
    parser.add_argument(
        "--budget-min",
        type=int,
        default=100,
        help="Lower bound of the per-tile labeling budget window (default: 100)",
    )
    parser.add_argument(
        "--budget-max",
        type=int,
        default=200,
        help="Upper bound of the per-tile labeling budget window (default: 200)",
    )
    parser.add_argument(
        "--rank-by",
        choices=["acc_all", "acc_all_excl0", "score"],
        default="acc_all",
        help="Column used to sort the CSV and pick the best run for "
        "--best-labeled (default: acc_all)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show per-stage progress prints ('Creating KNN graph...', ...) and "
        "'processing tile X of N' lines; by default only per-combo summaries "
        "are printed to stderr",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be >= 1")

    progress.VERBOSE = args.verbose
    grid = load_grid(args.grid)
    rows = run_grid(
        args.cloud, args.label_dim, grid, args.seed, args.beta,
        jobs=args.jobs, resume=args.resume, out_path=args.out,
        budget_min=args.budget_min, budget_max=args.budget_max, verbose=args.verbose,
    )
    # Errors and over-budget rows sort last; otherwise the --rank-by column
    # desc, run asc for ties.
    rank = args.rank_by

    def sort_key(r):
        row = r[0]
        failed = bool(row.get(rank) is None or row.get("error"))
        over = row.get("over_budget") in (1, "1", True)
        return (failed, over and not failed, -(row.get(rank) or 0.0), row["run"])

    rows.sort(key=sort_key)

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for row, _ in rows:
            writer.writerow(row)
    print(f"Wrote {len(rows)} rows to {args.out}", file=sys.stderr)

    ok_rows = [r for r in rows if r[0].get(rank) is not None]
    if args.best_labeled:
        if not ok_rows:
            print("No successful run; skipping --best-labeled export", file=sys.stderr)
            return 1
        best_row, best_ids = ok_rows[0]
        print(
            f"Best run {best_row['run']} by {rank}={best_row.get(rank)}",
            file=sys.stderr,
        )
        if best_ids is None:
            # Best combo came from the pool or a resumed previous run; re-run
            # it serially to recover its cluster ids for the export.
            keys = list(grid.keys())
            params = {k: _parse_param(best_row[k]) for k in keys}
            features, feature_names, points = headless.load_point_cloud(args.cloud)
            labels = headless.load_label_dim(args.cloud, args.label_dim)
            _, best_ids = _compute_row(
                best_row["run"], params, args.seed, args.beta, points, features,
                feature_names, labels, int(len(np.unique(labels))),
                args.budget_min, args.budget_max,
            )
        headless.export_cluster_ids_las(args.cloud, args.best_labeled, best_ids)
        print(
            f"Best run's cluster ids written to {args.best_labeled}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
