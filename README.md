![NeedLR](ReadME_Assets/NeedLR.png)

# NeedLR

## Description

Welcome to NeedLR, a specialized tool for Needle-like precision in Labeling and Rendering point cloud data. NeedLR offers an intuitive interface for detailed annotation and visualization of pointcloud data, perfect for academic research, ecological studies, and forestry management. The application leverages advanced algorithms to efficiently process and annotate large-scale point cloud data, ensuring high accuracy and ease of use.

## Features

- **Advanced Downsampling**: Utilize various downsampling techniques for efficient point cloud processing.
- **Superpoint Graphs**: Create and utilize superpoint graphs for effective data segmentation.
- **Community Detection**: Implement community detection algorithms for enhanced data clustering.
- **Customizable Labeling**: Flexible labeling system with options for different classes and annotations.
- **Interactive Visualization**: Dynamic and interactive 3D visualization of point cloud data.
- **GPU Acceleration**: Leverages GPU acceleration for fast and efficient computations.

## Getting Started

NeedLR runs on **macOS and Linux** (and Windows). Install from source with conda using the information below. A legacy Windows `.exe` is also available [on SourceForge](https://sourceforge.net/projects/needlr/), but it is built from the old Windows-only environment (`environment-windows-legacy.yml`).

### Dependencies

- Python 3.11
- PyQt5 (conda)
- Mayavi + VTK (from PyPI — the conda-forge VTK build links Qt6, which would load a second Qt into the process; the PyPI wheels are Qt-free)
- NumPy, SciPy, scikit-learn, NetworkX, laspy + `lazrs-python` for `.laz` (conda-forge)
- All dependencies are listed in `environment.yml` (conda-forge for the compiled stack, PyPI for vtk/mayavi).
- Optional: `fpsample` (CUDA farthest-point sampling) — only on machines with a CUDA toolkit and GPU. Without it, NeedLR automatically uses the built-in pure-numpy FPS fallbacks.

### Installing

Clone the repository and create the conda environment (works on macOS — Intel and Apple Silicon — and Linux):

```bash
git clone https://github.com/unroll3766/NeedLR-unix.git
cd NeedLR-unix
conda env create -f environment.yml
conda activate NeedLR
# Optional, only on CUDA-capable machines:
# pip install fpsample==0.3.1
```

The original Windows-only Anaconda export is preserved in `environment-windows-legacy.yml`.

### Executing Program

To run NeedLR, execute the following command in the project directory:

```bash
python main.py
```

Platform notes:

- **macOS**: run from Terminal; no extra setup needed. Only Qt5 can ever load in this app: VTK comes from PyPI (Qt-free build) and `gui/__init__.py` pins `QT_API=pyqt5` — do not override `QT_API`.
- **Linux**: a display (X11 or Wayland) is required for the GUI and the Mayavi/VTK windows. On a headless machine, use `xvfb-run python main.py`.
- The 3D windows are positioned with VTK-native calls on macOS/Linux; on Windows the app additionally uses pywin32 if installed.

### Usage

![Screenshot of Application](ReadME_Assets/program_screenshot.png)

- Select a folder of point cloud files (`.las`, `.laz`, or `.txt`) to begin annotation.
- Select destination folder to store annotations in JSON format. 
- Choose downsampling and community detection algorithms as required.
- Use the GUI to navigate through point clusters and label them.
- Save annotated data for further analysis or model training.
- Use **Export Labels to Original Cloud** (Output Settings) to write a copy of the original `.las`/`.laz` with per-point labels in an extra dimension (default header `semantic`, int8), or a 4-column `.txt` for text clouds. Every original point gets the label of its nearest annotated point; existing extra dimensions are preserved, and a header-name conflict is reported as an error.

### Annotation Schema

- **Format**: Annotations are serialized in JSON, providing a standardized and machine-readable format.
- **Structure**: `{"label_map": {...}, "clusters": [...]}` (older files that are a plain cluster list are still read; their label map is derived deterministically).
- **Content**:
  - `label_map`: Maps each label string to a stable integer id (1..127, unlabeled is -1), used when exporting labels into an int8 extra dimension.
  - `clusters`: Each cluster includes a `cluster` key, a `label` key (user-assigned annotation, any string), and a `points` key with the (downsampled) coordinates (x, y, z) of each point in the cluster.

### Headless Grid Search

`grid_search.py` runs NeedLR without the GUI (no display needed) to find the parameterization that best matches a labelled point cloud. It sweeps a grid of pipeline parameters, runs each combination with a fixed seed, maps the clusters back onto the full cloud, and scores them against a ground-truth LAS label dimension. Use it to answer questions like "which features should we cluster on, how much should we subsample, and which clustering strategy fits this cloud?"

```bash
python grid_search.py --cloud scene.las --label-dim classification \
    --grid examples/grid_example.json --seed 42 --out results.csv \
    --best-labeled best.las --jobs 8
```

- `--cloud`: labelled `.las`/`.laz` file. `--label-dim`: the LAS dimension holding the ground-truth classes (any standard or extra dimension, e.g. `classification`, `semantic`).
- `--grid`: JSON object mapping each parameter to a **list of values**; the run covers the cartesian product. See `examples/grid_example.json`, which is centered on the settings that validated best on our tiles (random subsampling to 8192 points, KNN k 16-48, xyz dims with z up-weighted, label propagation / louvain, untiled). Recognized keys and values:
  - `subsampling`: `random`, `vanilla_fps`, `fps_npdu`, `fps_npdu_kdtree`, `bucket_fps_kdline_small`, `bucket_fps_kdline_medium`, `bucket_fps_kdline_large`
  - `subsample_size`: integer target sample count
  - `superpoint_graph`: `knn`, `mst` (MST is O(n^2) in the sample size — keep sizes small)
  - `knn`: integer k (only used with `knn`)
  - `community_detection`: `label_propagation`, `async_lpa`, `louvain`, `modularity`, `kernighan_lin`, `girvan_newman` (Girvan-Newman is slow — keep sizes small)
  - `cluster_dims`: list of lists of LAS dimension names to cluster on, e.g. `[["x","y","z"], ["x","y","z","intensity"]]`
  - `cluster_dim_weights`: list of objects with per-dimension weights, e.g. `[{}, {"intensity": 0.5}]` (an independent grid axis: every weights dict combines with every `cluster_dims` entry)
  - `tile_size`: list of XY cell sizes in cloud units, or `null` for the whole cloud, e.g. `[null, 50.0]`. Tiled runs cluster each cell independently and merge with globally unique cluster ids.
- `--seed`: fixed seed (default 42). Every combination is seeded independently, so results are fully reproducible and identical for any `--jobs` value.
- `--jobs`: worker processes for the grid (default 1 = serial). BLAS threads are capped to 1 per worker automatically.
- `--verbose`: show per-stage prints (`Creating KNN graph...`, `Applying ...`) and `processing tile X of N` lines. By default only one summary line per combination is printed to stderr.
- `--resume`: skip combinations already present in `--out` and keep their rows (useful to extend a grid incrementally).
- `--budget-min` / `--budget-max`: per-tile labeling budget window, default 100/200. A tile is in budget when its local cluster count falls inside the window.
- `--rank-by`: `{acc_all, acc_all_excl0, score}`, default `acc_all`. Sorts the CSV and picks the `--best-labeled` run.
- `--out`: CSV output, one row per combination, sorted by the `--rank-by` column descending (error rows and `over_budget` rows sort last). Columns include all parameters, `n_tiles`, `n_clusters`, `n_classes`, `mean_entropy`, `homogeneity`, `count_factor`, `score`, `acc_all`, `acc_all_excl0`, `over_budget`, per-stage timings (`t_downsample`, `t_graph`, `t_cluster`, `t_assign`, `t_merge`, `t_tile`, `t_total`), and `error`.
- `--best-labeled`: optional; writes a copy of the input cloud with the best run's per-point cluster ids in an int32 extra dimension `needlr_cluster`, ready to open in the GUI.

**Accuracy at budget.** Each run's clusters are assigned to every original point by nearest sampled neighbour, then every merged cluster is labeled with its majority label from `--label-dim` — simulating a perfect labeling session. `acc_all` / `acc_all_excl0` compare those predictions against the reference labels on the whole cloud, with and without the unclassified class 0. The budget window is per tile: `count_factor` is the fraction of tiles whose cluster count is inside `[--budget-min, --budget-max]`, and `over_budget` flags runs where any tile is outside it. Tiling itself is unchanged: tiles are clustered independently and merged with globally unique ids before scoring.

**Legacy score.** Still computed for reference: with K = number of distinct labels and H = size-weighted mean conditional entropy H(label | cluster) normalized by log K,

```
score = exp(beta * (1 - H)) * count_factor
```

where `count_factor` is now the in-window tile fraction (previously a log-scaled penalty `1 - log(C/K)/log(N/K)` against the subsampled count, which was nearly flat for C << N and let over-fragmented pure clusterings win). `--beta` (default 5.0) tunes the homogeneity sharpness. Note that a perfectly pure run scores e^beta, not 1 — only the ranking matters.

## Algorithms

### Downsampling Algorithms

- **Random**: Randomly selects a subset of points from the point cloud, reducing the number of points while maintaining a representation of the overall structure.
- **Farthest Point Sampling (FPS)**: Selects points iteratively, where each new point is the farthest away from all previously selected points. Useful for preserving spatial distribution.
- **FPS + NPDU**: FPS combined with Nearest-Point-Distance-Updating, enhancing performance by updating nearest point distances during the selection process.
- **FPS + NPDU + KDTree**: Integrates KDTree with FPS and NPDU, offering a balance between accuracy and computational efficiency.
- **QuickFPS (Small/Medium/Large)**: A bucket-based FPS variant that divides the point cloud into buckets for faster processing, suited for different data sizes.

### Graph Construction Algorithms

- **K-Nearest Neighbors (KNN)**: Creates a graph by connecting each point to its K nearest neighbors, preserving local structures.
- **Minimum Spanning Tree (MST)**: Constructs a tree that connects all points in such a way that the total length of the edges is minimized, capturing the essential structure of the point cloud.

### Clustering Algorithms

- **Label Propagation**: Identifies communities in a graph by propagating labels throughout the network and forming clusters based on the convergence of these labels.

- **Asynchronous Label Propagation**: An asynchronous variant of label propagation that improves performance and scalability. Utilizes edge weights to influence community formation.

- **Louvain**: Maximizes modularity through a two-step iterative process. Efficient for large networks, it groups nodes into communities and then aggregates nodes of the same community.

- **Modularity Maximization**: Finds communities by greedily optimizing modularity using Clauset-Newman-Moore algorithm, suitable for detecting communities in large networks.

- **Kernighan-Lin Bipartitions**: A network partitioning method that divides the graph into two communities by iteratively swapping pairs of nodes to reduce the edge cut between them.


## Reference
If you use this tool for a paper, please cite:
```
@incollection{stone2024needlr,
  title={NeedLR: Streamlining Point Cloud Annotation for Enhanced Machine Learning Integration},
  author={Stone, Gunner and Tavakkoli, Alireza},
  booktitle={Practice and Experience in Advanced Research Computing 2024: Human Powered Computing},
  pages={1--4},
  year={2024}
}
```


## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

Thanks to the contributors of the [fpsample library](https://github.com/leonardodalinky/fpsample) for efficient downsampling algorithms.
