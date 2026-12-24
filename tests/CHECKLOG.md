# CHECKLOG — NeedLR cross-platform port verification

Environment used for all checks: conda env `NeedLR` (Python 3.11.18, PyQt5 5.15.15,
mayavi 4.9.0, vtk 9.7.2, numpy 2.4.6, networkx 3.6.1, laspy 2.7.0), created from the
new `environment.yml` on linux-64. No display server on this machine; GUI checks use
`QT_QPA_PLATFORM=offscreen`.

- 2026-11-16 — `conda env create -f environment.yml` solves and installs cleanly from
  conda-forge on linux-64 (dry-run + real create, exit 0).
- 2026-11-16 — `python -m py_compile` passes on main.py, gui/*.py, config/*.py,
  algorithms/*.py.
- 2026-11-16 — Import + offscreen GUI smoke test (`QT_QPA_PLATFORM=offscreen`, run from a
  temp CWD): `config.settings.settings_file` resolves to the repo-root
  `app_settings.json` regardless of CWD; `MainWindow` constructs and shows; all five
  downsampling methods return the requested point count on a 5000-point cloud (numpy
  FPS fallbacks active, one-time warning on stderr); KNN graph (512 nodes, 40 clusters
  via label propagation) and MST graph (512 nodes, 511 edges) build correctly.
  Script: tests/smoke_port.py, exit 0.
- 2026-11-16 — `python main.py` under `QT_QPA_PLATFORM=offscreen` starts and stays in the
  Qt event loop until killed by timeout (exit 124), no high-DPI warning after deferring
  the gui import until after `AA_EnableHighDpiScaling` is set.
- 2026-11-16 — Entry point is CWD-independent: `python /home/theo/Documents/NeedLR-unix/main.py`
  launched from /tmp under `QT_QPA_PLATFORM=offscreen` runs in the Qt event loop until
  killed by timeout (exit 124), no warnings besides the offscreen plugin notice.
- 2026-11-16 — Numpy FPS fallbacks match a brute-force FPS reference exactly on a
  300-point cloud (both `_fps_numpy` and `_fps_numpy_kdtree`, 25 samples, identical
  index sequence, no duplicates); edge cases num_samples >= n and num_samples == 1 OK;
  2048 samples from a 200k-point cloud via the kdtree fallback in ~7 s.
  Script: tests/check_fps_fallbacks.py, exit 0.
- 2026-11-16 — notes.md issues 2-5 verified offscreen via `tests/smoke_gui.py`
  (QT_QPA_PLATFORM=offscreen, exit 0): (2) empty folder now shows "No point cloud files
  found" instead of stuck "Loading..."; (3) `label_color_map` accepts string/int/mixed
  labels, stable ordering, unlabeled -1 excluded; (4) controls wrapped in QScrollArea,
  window 480x560 fits 800x600 available screen; (5) `.laz` listed by the folder loader
  and loaded+downsampled+clustered through `load_and_display_pointcloud` (120 pts ->
  64 samples, 10 clusters), `.txt` path unchanged. laspy 2.7 + lazrs-python 0.8.2
  round-trip a .laz file correctly.
- 2026-11-16 — Review pass: all verification scripts promoted from /tmp into tests/
  (smoke_port.py, check_fps_fallbacks.py, smoke_gui.py) and re-run from the repo with
  the NeedLR env; all exit 0. `py_compile` clean on main.py, gui/, config/, algorithms/,
  tests/.
- 2026-11-16 — Issue 1 fix (Qt5/Qt6 objc duplicate-class warnings): root cause is
  matplotlib's conda-forge build hard-depending on pyside6 -> qt6-main, so Qt6 libs sit
  in the env; on the reporter's Mac pyface then bound pyside6 and libQt6Core loaded
  next to libQt5Core. Fix: new gui/__init__.py pins QT_API=pyqt5 (setdefault) before any
  mayavi/pyface import, since all mayavi imports go through gui submodules.
  tests/check_qt_backend.py verifies that after `import gui.window` only PyQt5 modules
  are in sys.modules (libQt6Core never enters the process), exit 0; all smoke suites
  still pass. Caveat: the Qt6 load could not be reproduced on this Linux container
  (pyside6 import fails here even when forced), so the disappearance of the macOS objc
  warnings still needs one confirmation on a Mac.
- 2026-11-16 — Issue 1 follow-up (Mac retest showed the objc warnings persist):
  conda-meta inspection showed full `matplotlib` depended on `pyside6` and `vtk-base`
  on `qt6-main`; pyside6 (auto-selected by pyface/matplotlib when QT_API was unset)
  was the libQt6Core loader. VTK's own Qt libs (libvtkRenderingQt/GUISupportQt) are
  never imported by mayavi. Fix: matplotlib removed from environment.yml (it was only
  used for `plt.get_cmap("plasma")`; pointcloud_view.py now has a built-in plasma
  gradient), QT_API=pyqt5 pin kept in gui/__init__.py. Local env updated with
  `conda env update --prune`: pyside6/matplotlib gone; qt6-main still installed via
  vtk-base but nothing loads it. tests/check_qt_backend.py exit 0 (only PyQt5 in
  sys.modules); all smoke suites pass, incl. new get_dynamic_colors assertions.
  Mac action: pull + recreate the env; with no pyside6 installed and the pin set,
  libQt6Core cannot enter the process. Confirm warnings are gone there.
- 2026-11-16 — Issue 1 root-caused for real (Mac warnings persisted after the first fix):
  LD_DEBUG=libs showed `import gui.window` loads libQt6Core via
  vtkmodules/vtkRenderingQt -> libvtkRenderingQt -> libQt6Core (conda-forge vtk links
  Qt6 since 9.3; vtk-base 9.2.6 is the last Qt-free conda build but mayavi needs
  vtk>=9.4). Fix: vtk + mayavi now come from PyPI (Qt-free wheels; macosx arm64 wheel
  verified to exist), conda keeps only python/pyqt/numpy/scipy/sklearn/networkx/laspy/
  lazrs-python. After rebuilding the env: `conda list` has no qt6-main/pyside6/vtk-base;
  readelf shows no libQt* NEEDED in pip vtk .so files; LD_DEBUG on both
  `import gui.window` and a full `python main.py` launch shows 0 libQt6Core loads and
  exactly 1 libQt5Core load — the objc duplicate-class warnings are now impossible.
  All smoke suites + qt-backend check pass on the rebuilt env.
- 2026-11-16 — Issue 6 implemented and verified (tests/test_label_export.py, exit 0, plus a
  persistence check in smoke_gui.py): nearest-neighbor label assignment via cKDTree onto the
  original cloud; LAS/LAZ output gains an int8 extra dim (default "semantic") while existing
  extra dims (tested with a pre-existing "foo" int32 dim) and xyz are preserved; name
  conflict with an existing extra dim raises LabelExportError and writes nothing; >127
  classes raises; .txt gets a 4th column; label_map persisted in the JSON (object schema,
  old list-format files still load with a derived sorted map; stored maps are honored).
  UI: "Export Labels to Original Cloud" button + header-name field in the Output groupbox.
- 2026-11-16 — Review pass on issue 6; three edge cases found and fixed: (a) label-id
  assignment used len(map)+1 which could collide with gappy stored maps — now
  max(values)+1 (tested: {"x":1,"y":5} + "z" -> 6); (b) label_map was not reset when
  switching files — now reset in display_current_file; (c) a cluster with an empty
  points list crashed cKDTree with a raw IndexError — points are reshaped to (-1, 3)
  and an empty annotation raises LabelExportError. The view's JSON load also tolerates
  >127-label old files (map re-derived at export, where the proper error is raised).
  All 5 test suites exit 0 after the fixes; test_label_export.py now has 9 checks.
- 2026-11-16 — Bugfix: `select_dest_folder` referenced `self.btn_export_labels` but the
  widget-creation block in initUI had been lost (never committed), so selecting a
  destination folder raised AttributeError (crash on macOS). Re-added the block
  (Header field + Export button in the Output groupbox). Regression test in
  smoke_gui.py: widgets exist after initUI, button starts disabled, and a monkeypatched
  select_dest_folder() enables it without error. All 5 suites exit 0.
- 2026-11-16 — Cluster-view crash fix (user-reported): closing the Cluster Zoom window
  manually detaches the figure from the mayavi engine, but fig_zoom stayed set, so the
  next render raised TypeError("Figure not attached to a mayavi engine"); toggling the
  view off with clusters=None raised TypeError('NoneType' object is not iterable), and
  the tail used a possibly-unbound `centroid`. Fixes in pointcloud_view.py:
  _figure_attached() check drops stale figures at the top of render_pointcloud so they
  are recreated; clusters normalized to [] when None; centroid initialized and the final
  set_camera_focal_point guarded; new PointcloudView.close_figure() makes the view
  toggles safe on stale figures. Regression test in smoke_gui.py uses fake figures
  (mlab.figure/clf monkeypatched, no GL needed): stale figures replaced, clusters=None
  render safe, close_figure no-op on stale. All 5 suites exit 0.
- 2026-11-16 — Review pass on the cluster-view fix: verified all intended changes are in
  commit 7401c63 and the working tree (grep-checked), removed the now-unused
  `from mayavi import mlab` import in controls.py (the toggles were its only users),
  re-ran all 5 suites (exit 0, unpiped) + py_compile + offscreen `python main.py`
  launch (exit 124 = event loop OK).
- 2026-11-16 — "All points render red" report diagnosed via tests/check_render_highlight.py
  (exit 0): the red highlight pass provably covers only clusters[current_cluster_index]
  (2-cluster case: red call got exactly 4/10 points; single-cluster case: all 10, by
  design). Not a regression — the label-color pass covers all points, the red pass only the
  current cluster. "All red" happens when community detection yields one giant cluster for
  the sampled cloud (sampling-dependent; the numpy FPS fallback samples differently than
  the CUDA fpsample did, so cluster structure on a given cloud can differ from before).
  On a uniform synthetic cloud the default pipeline gives ~630 clusters, largest ~11/2048.
- 2026-11-16 — Stale-cluster-highlight regression (user-reported: navigating clusters
  left prior clusters' red dots + green arrow stacked in both panes) root-caused to
  commit 7401c63: `_figure_attached` did `from mayavi.core.engine_manager import
  engine_manager`, a module that does not exist in mayavi 4.9.0 (it lives at
  `mayavi.tools.engine_manager`), so the import always raised and the function
  returned False for every figure. render_pointcloud then nulled both figures each
  call, skipped `mlab.clf`, and `mlab.figure("Full Model"/"Cluster Zoom")` re-attached
  to the same named scenes with old children intact, stacking a new red highlight +
  arrow per render. Fix in pointcloud_view.py: import from `mayavi.tools.engine_manager`
  with a `mayavi.core.engine_manager` fallback for older mayavi; also pass
  `figure=self.fig_full` to the centroid `mlab.quiver3d` so the arrow lands in the
  full pane deterministically instead of on whatever figure `gcf()` points to.
  Regression test tests/check_stale_highlight.py (fake mlab with name-based figure
  lookup, gcf/current_scene, children-clearing clf; real `_figure_attached` against a
  fake engine): fails on pre-fix code (`_figure_attached(live)` is False; red sets
  stack 1->2->3 across renders), passes after the fix (exactly 1 red set per pane and
  1 arrow in the full pane after every render, red set covering only the current
  cluster). All 7 test scripts exit 0, py_compile clean, offscreen `python main.py`
  launch OK (exit 124).
- 2026-11-20 — Separate background/cluster point sizes (notes.md "Thoughts" 1)
  implemented and verified: new `cluster_point_size` setting (default 1.0) in
  config/settings.py; `load_settings()` now merges the JSON file over
  `default_settings` so keys missing from older app_settings.json files fall back
  to defaults (previously the file was returned verbatim, so a new key would
  KeyError); key added to app_settings.json. render_pointcloud uses
  `point_size * 0.6` for background points (unchanged) and `cluster_point_size`
  for the red highlighted cluster in both panes. UI: new "Cluster Size" spinbox
  next to "Point Size" (controls.py) with its own handler that re-renders live;
  eco mode disables both selectors, and the eco checkbox now connects before
  setChecked so an initial eco_mode=true disables them at startup. Test
  tests/check_point_sizes.py (exit 0): defaults-merge with an old settings file,
  both spinboxes present with settings values, each writes only its own key,
  render mapping verified via recorded mlab calls (background 0.8*0.6, red 2.0
  in both panes), handler re-renders at the new cluster size, eco mode toggling.
  All 8 test scripts exit 0, py_compile clean, offscreen `python main.py` OK (124).
- 2026-11-20 — Review pass on the point-size commit found a test side effect:
  check_point_sizes.py mutates settings.current_settings and MainWindow.closeEvent
  saves settings when the window is destroyed at interpreter exit, so a test run
  overwrote the repo's app_settings.json with test values (caught via git status;
  file restored). Fixed: all tests that construct MainWindow (smoke_port.py,
  smoke_gui.py, check_point_sizes.py) now stub settings.save_settings to a no-op,
  and git status stays clean after running them. Also hardened load_settings() to
  fall back to defaults when the JSON file is valid but not an object. Re-ran all
  8 scripts (exit 0) + py_compile; app_settings.json untouched by the test runs.
- 2026-11-20 — Selectable clustering dimensions implemented and verified: the user
  picks which point-cloud columns feed the graph/cluster distance (e.g. reflectance
  for spectral clustering); any number of columns, at least one enforced. View now
  loads a full feature matrix (`self.features`, x/y/z first) alongside the xyz
  `self.points` (rendering/annotation-JSON/label-export unchanged, still Nx3):
  LAS/LAZ expose all point-format dimensions incl. extra dims via
  `las.point_format.dimension_names`; .txt exposes all columns as x,y,z,col3,col4...
  Downsampling stays spatial (xyz) and all public downsamplers gained a backward-
  compatible `return_indices=True` kwarg so the view slices features with the same
  indices. Graph construction uses `_clustering_matrix()` = sampled features
  restricted to `cluster_dims` (default ["x","y","z"], persisted in settings;
  unknown names fall back to xyz). UI: checkable "Clustering Dimensions (min 1)"
  list in the Graph Construction groupbox, populated per file from feature_names,
  saved selection applied, unchecking the last item is reverted, any change persists
  cluster_dims and reloads the pipeline. Test tests/check_cluster_dims.py (exit 0):
  return_indices == points[indices] for all 6 downsamplers + target>=n edge;
  5-col .txt and .laz-with-reflectance loading (points stay Nx3); knn graph captured
  receives exactly the selected columns; UI populate/min-1/reload checks. All 9
  test scripts exit 0, py_compile clean, offscreen `python main.py` OK (124),
  app_settings.json untouched by test runs.
- 2026-11-20 — Review pass on the clustering-dims commit: verified the full diff
  (downsampling return_indices on all 6 functions, controls list + handlers, view
  feature loading/graph matrix), confirmed load_xyz_file fully removed, re-ran all
  9 scripts (exit 0). Hardened one edge found in review: an empty .txt file now
  loads as a (0, 3) matrix instead of (1, 0) (test added to check_cluster_dims.py).
  Known limitation, accepted: on the prev/next-file path that loads an existing
  annotation JSON, the dims list keeps the previous file's columns (no
  re-clustering happens on that path, so cluster_dims is unused there).
- 2026-11-20 — Manual pipeline control implemented and verified: new
  `manual_pipeline` setting (default false, so existing behavior is unchanged).
  pointcloud_view.py's load_and_display_pointcloud is refactored into stage
  methods -- load_file (read only), apply_downsampling (spatial, invalidates
  graph/clusters), build_graph (on _clustering_matrix(), invalidates clusters),
  apply_clustering -- and load_and_display_pointcloud composes them, so the auto
  path is unchanged. controls.py gains a "Pipeline" groupbox with a "Manual
  Pipeline" checkbox (persisted, connect-before-setChecked) and four buttons
  (Load File, Downsample, Build Graph, Cluster) enabled only in manual mode;
  each button runs its stage and re-renders. In manual mode the downsampling/
  graph/community/dims handlers only store settings, and display_current_file
  just loads the file + renders (file auto-loads on selection, Load File
  re-reads). Stage buttons ask before invalidating annotations only when an
  annotation JSON exists for the current file. Test tests/check_manual_pipeline.py
  (exit 0): stages run independently with correct invalidation, auto path
  regression, button enable/disable per mode, manual mode does not auto-run on
  selector changes, buttons call exactly their stage, display_current_file
  branches per mode. All 10 test scripts exit 0, py_compile clean, offscreen
  `python main.py` OK (124), app_settings.json untouched by test runs.
- 2026-11-20 — Review pass on the manual-pipeline commit: read the full diff;
  confirmed the stage split preserves the auto path (guard + stages + render),
  each stage self-guards on empty state (buttons are safe no-ops with no file),
  and all five manual-mode branches sit in the right handlers
  (display_current_file, on_cluster_dims_changed, on_downsampling_changed,
  on_community_detection_changed, create_superpoint_graph). Re-ran all 10
  scripts from the committed tree (exit 0) + py_compile + offscreen main.py
  (124); app_settings.json untouched by test runs.
- Not verified here: actual on-screen Mayavi/VTK rendering and window positioning on
  macOS/Linux (needs a display; VTK SetPosition/SetSize path is used, win32gui fallback
  remains Windows-only). Worth a manual check on a Mac.
- 2026-11-20 — Full-model black-pane bug (user-reported: next/prev cluster click blacks
  the Full Model pane, clicking it stays black, wheel zoom revives it; Cluster Zoom
  unaffected) root-caused, proven, and fixed. Diagnosis proven by the new
  tests/check_full_pane_camera.py run against pre-fix code with a real tvtk camera on
  fake figures: render_pointcloud's tail called zoom_to_cluster(fig_full, 2) on every
  render and vtkCamera.zoom(2) halves the perspective view_angle (30 -> 15 -> 7.5 ->
  3.75 -> 1.875 across 4 renders) while the zoom pane stayed at 30; self.full_camera
  held the LIVE camera, so set_camera_focal_point's restore lines were self-assignments
  (manually setting view_angle=3.75 then calling it left it at 3.75). The collapsed
  frustum clips out the whole cloud => black pane; wheel zoom (Dolly toward the focal
  centroid) revives it. Fix in pointcloud_view.py: new _camera_snapshot() stores
  parameter copies instead of the live camera; full_camera/zoom_camera are reset in the
  clf block (previously dead locals), when a stale figure is dropped, and in
  close_figure, so a fresh snapshot is taken at each draw; the tail now always calls
  set_camera_focal_point, which restores position/view_angle/view_up/clipping_range
  from the snapshot and overrides only the focal point when a centroid exists. Test
  passes after the fix: view angles stable at 30/30 across renders, focal points track
  the current cluster, full_camera is a snapshot, restore works (3.75 -> 30). Bug
  predates the port (identical tail in original c61e50f). smoke_gui fake camera gained
  compute_view_plane_normal to match real cameras. All 11 test scripts exit 0,
  py_compile clean, offscreen main.py OK (124), app_settings.json untouched.
- 2026-11-20 — Three user-requested QOL changes implemented and verified
  (tests/check_dim_weights_labels.py, exit 0): (1) LAS feature names no longer
  duplicate the coordinate triple -- laspy exposes raw scaled ints as X/Y/Z in
  point_format.dimension_names, so _load_las_features now filters case-insensitively
  and keeps only the float x/y/z first; saved dim selections are also resolved
  case-insensitively (old "X","Y","Z" in app_settings.json maps to x/y/z) in both
  populate_cluster_dims and _clustering_matrix. (2) update_cluster_label now
  populates label_entry_textbox with the current cluster's saved label (or clears it
  when unlabeled, incl. no-clusters state), so prev/next buttons and the auto-advance
  after Enter show the code for easy reference; save_label_and_next no longer clears
  the box afterwards (the callback repopulates it with the next cluster's label).
  (3) Per-dimension clustering weights: new cluster_dim_weights setting ({} default,
  added to app_settings.json); each row of the dims list gets a QDoubleSpinBox
  (range [0, 1000], step 0.1, default 1.0) whose changes persist and re-run the
  pipeline via the shared _rerun_pipeline helper (auto mode reloads, manual mode
  stores only); _clustering_matrix scales each selected column by its weight
  (default 1.0, clamped >= 0; weight 0 mutes a column). Rendering/label export stay
  xyz-only. All 12 test scripts exit 0, py_compile clean, offscreen main.py OK (124),
  app_settings.json untouched by test runs.
- 2026-11-20 — User-reported UI bug in the dims list fixed: setItemWidget(spinbox)
  made the row widget cover the item text, so rows showed only a checkbox and the
  spinbox with no dimension name. Each row is now a container widget holding a
  QCheckBox whose label IS the dimension name, plus the weight spinbox; the item's
  check state stays the data model (selected_cluster_dims unchanged), synced both
  ways (cb.toggled -> item.setCheckState; itemChanged -> _sync_dim_row), and the
  min-1 revert re-syncs the row checkbox. Test updated in check_dim_weights_labels.py:
  asserts each row's checkbox text equals the item text and checked state matches,
  checkbox clicks drive selection, revert re-checks the row. All 12 test scripts
  exit 0, py_compile clean, offscreen main.py OK (124).
- 2026-11-20 — Dims-list layout reworked (user-reported: duplicate checkbox with the
  left one dead, row checkbox overlapping the name, spinbox under the scrollbar, big
  gap before the spinbox). The QListWidget + setItemWidget approach was the root cause
  (delegate-drawn check indicator plus a full-width row widget). Replaced with a
  QScrollArea (max height 120, widgetResizable) holding a QVBoxLayout of plain row
  widgets: one QCheckBox labeled with the dimension name immediately followed by a
  fixed-width (80) weight spinbox -- no stretch, no delegate artifacts, scrollbar
  handled by the scroll area. Item check state is gone; selection is read from the row
  checkboxes (cluster_dim_rows dict), toggles go through on_cluster_dim_toggled (min-1
  revert re-checks the box), weights unchanged (on_cluster_dim_weight_changed).
  QListWidget/QListWidgetItem imports removed. Tests updated (check_cluster_dims.py,
  check_manual_pipeline.py, check_dim_weights_labels.py) to drive cluster_dim_rows.
  All 12 test scripts exit 0, py_compile clean, offscreen main.py OK (124).
- 2026-11-20 — Startup crash with persisted manual_pipeline=true fixed
  (user-reported: AttributeError "ControlPanel" object has no attribute
  "btn_load_file"). Root cause: in initUI the Manual Pipeline checkbox was
  connected and setChecked BEFORE the four stage buttons were created, so with
  manual_pipeline=true in app_settings.json the toggled handler ran while the
  buttons did not exist yet (repo default false hid it locally). Fix: buttons
  are now created first; toggled.connect + setChecked happen last. Regression
  test in check_manual_pipeline.py constructs a MainWindow with
  manual_pipeline=true and asserts the buttons exist and are enabled; verified
  it fails with the exact AttributeError on the pre-fix ordering. All 12 test
  scripts exit 0, py_compile clean, offscreen main.py OK (124).
- 2026-12-19 — Headless grid search implemented and verified (tests/check_grid_search.py,
  exit 0): new algorithms/headless.py composes load(LAS/LAZ features+label dim) ->
  downsample -> graph -> community detection without mayavi/PyQt, with fixed-seed support
  (seed_all seeds random+numpy; community_detection wrappers gained optional seed=None
  kwargs for asyn_lpa/louvain/kernighan_lin, label_propagation covered via global seeds).
  Clusters are mapped to the full cloud via assign_labels_nearest; scoring is per-cluster
  conditional entropy + multiplicative grid score exp(beta*(1-H/logK)) * (1-(C-K)/(N-K))
  plus ARI/NMI cross-checks; per-stage timings logged. New CLI grid_search.py takes a
  JSON grid spec (cartesian product), writes a score-sorted CSV, and can export the best
  run's cluster ids as an int32 LAS extra dim "needlr_cluster". Tests cover seed
  determinism, clustering-matrix weights/case fallback, entropy/score edge cases, NN cluster
  assignment, and a 4-combo CLI end-to-end on a synthetic 3-blob LAS (ARI > 0.9 on best).
  All 13 test scripts exit 0, py_compile clean, app_settings.json untouched by test runs.
- 2026-12-19 — Review pass on the grid-search commit (22d681e) found a real bug:
  assign_clusters_to_full reused label_export.assign_labels_nearest, which casts ids
  to int8, so cluster ids >= 128 wrapped (id 256 collided with cluster 0), corrupting
  entropy/count/ARI for any run with >127 clusters (the common case; default pipeline
  yields ~630 clusters on 2048 points). Fixed by doing the cKDTree query in
  algorithms/headless.py with int64 ids; regression test with 300 singleton clusters
  passes (old int8 path demonstrably collapses to 256 distinct ids). Also fixed a
  tautological ARI range assertion and the run_grid return type hint. All 13 test
  scripts exit 0, py_compile clean, app_settings.json untouched.
- 2026-12-19 — Example grid added (examples/grid_example.json, 32 combos: 2 subsampling x
  2 sizes x knn k{8,16} x {label_propagation,louvain} x 2 dim-sets; mst/girvan_newman
  deliberately omitted for runtime). Verified by running grid_search.py end-to-end on a
  synthetic 3-blob LAS with an intensity dim: 32 CSV rows sorted by score desc, top score
  147.09 (~e^5, pure clusters), best-combo LAS export with needlr_cluster extra dim OK.
- 2026-12-19 — Tiling (subdivision) added to the headless grid search, per agreed design
  (plain XY grid, tile_size as a grid key, per-tile seed = seed + tile_index):
  headless.tile_indices partitions the cloud into non-empty XY cells;
  headless.run_tiled_pipeline runs run_pipeline per tile, assigns clusters to the
  tile's original points, and merges with a running cluster-id offset (P_i_C_j scheme);
  stage timings sum across tiles with new t_tile/t_assign/t_merge columns, CSV gains
  tile_size/n_tiles. tile_size null reproduces the untiled path exactly (tested).
  conditional_entropies fixed to not index by raw id (a -1 unassigned id would have
  wrapped to the last slot). Tests: partition property, per-tile determinism, untiled
  equivalence, 8-combo CLI run incl. tiled rows (n_tiles > 1, summed n_subsampled).
  Example grid gains "tile_size": [null, 50.0]. All 13 test scripts exit 0, py_compile
  clean, app_settings.json untouched.
- 2026-12-19 — Review pass on the tiling commit (4cd08a7) found two real edge-case
  bugs, both fixed: (1) knn with k > n-1 crashed on tiny tiles (ValueError from
  NearestNeighbors) — k is now clamped to max(1, min(k, n-1)) in headless.run_pipeline;
  (2) with clamped k=1 the KNN graph had zero edges and zero nodes (nodes were only
  added via edges), so singleton/2-point tiles produced zero clusters and their points
  got uninitialized ids — create_knn_graph/create_mst_graph now add all nodes
  explicitly (behavior unchanged when edges exist, which the smoke suite confirms),
  and assign_clusters_to_full initializes ids to -1 and returns all -1 for an empty
  cluster list. Regression tests: tile_size=1.0 on the 450-pt blob cloud (77 tiles,
  all points assigned, no crash) and empty-cluster assignment. All 13 test scripts
  exit 0, py_compile clean, app_settings.json untouched.
- 2026-12-19 — Multiprocessing added to grid_search.py (combo-level pool, serial by
  default): --jobs N runs grid combinations in a multiprocessing Pool with a per-worker
  cloud-cache initializer; BLAS thread env vars are set to 1 before numpy import when
  --jobs > 1 to avoid N x cores oversubscription. Results are bit-identical to serial
  because each combo is seeded independently (verified: --jobs 2 vs serial CSVs match
  on score/n_clusters/ari for all 8 combos). --resume skips combos already in --out and
  keeps their rows (keyed by param tuple, not run index — run indices are grid-relative
  and a resumed row from a smaller grid collided with an unrelated combo; caught by
  test). Failing combos produce an error row (sorted last) instead of killing the
  pool (tested with an invalid subsampling method, --jobs 2). All 13 test scripts
  exit 0, py_compile clean, app_settings.json untouched.
- 2026-12-19 — Review pass on the multiprocessing commit (cafd3e2): fixed the BLAS
  thread-limit pre-scan to also handle the "--jobs=N" form (previously only "--jobs N",
  so the = form silently skipped capping BLAS threads); added unit checks for both
  forms plus a bogus value. Rest of the commit re-verified by reading: results keyed by
  param tuple (resume collision fix), worker error rows carry an error column and sort
  last, serial/parallel share _compute_row, spawn-safe top-level worker/initializer.
  Known behavior, accepted: duplicate values within one grid list collapse to one row
  (same param tuple). All 13 test scripts exit 0, py_compile clean, app_settings.json
  untouched.
- 2026-12-19 — README documents the headless grid search (usage, grid JSON keys/valid values, scoring formula, CSV columns, tiling, --jobs/--resume, --best-labeled); claims cross-checked against code (method/algorithm names, grid keys, CSV columns) programmatically. Commit a581754.
- 2026-12-19 — Repo-wide review pass: environment.yml already includes scikit-learn
  (ARI/NMI) so no env change needed; grid_search.py docstring/README example grids
  include tile_size; README cross-checked against code again. Hardened: --resume on a
  CSV that is not a grid_search output now raises a clear ValueError instead of a raw
  TypeError (test added). Docstring of run_tiled_pipeline now documents tile_size;
  README notes the tool needs no display. Not changed, accepted: load_point_cloud and
  load_label_dim each read the LAS once per worker (not per combo), and the
  algorithms/* stage prints still go to stdout (pre-existing GUI-shared behavior).
  All 13 test scripts exit 0, py_compile clean, offscreen main.py still enters the
  Qt event loop (exit 124), git tree clean of test artifacts, app_settings.json
  untouched.
- 2026-12-19 — Exhaustive combination sweep (new tests/check_all_combos.py, exit 0,
  272 combos, ~37 s on a 240-pt synthetic LAS, numpy FPS fallbacks since no CUDA):
  7 subsamplers x {knn k=8, knn k=2, mst} x all 6 clusterers x {untiled, 40-unit tiles}
  (252), dims/weights variants x all clusterers (12), subsample_size>n x graph x
  clusterer (8) — 0 failures, plus seed-determinism of every clusterer under tiling.
  The sweep caught two real combination bugs, both fixed in community_detection.py:
  (1) modularity/girvan_newman wrappers had no seed kwarg while headless.run_pipeline
  passes seed= to every clusterer (user-reported crash); both now accept seed=None
  (ignored — both are deterministic); (2) girvan_newman returned lists of node SETS
  (networkx yields tuples of sets per split level), crashing id assignment with
  TypeError — it now returns the first partition (2-way split) as lists of node
  indices. All 14 test scripts exit 0, py_compile clean, app_settings.json untouched.
- 2026-12-19 — Quiet console for grid search: new algorithms/progress.py holds a
  VERBOSE flag (default True, so the GUI is unchanged); the stage prints in
  superpoint_graph.py and community_detection.py now go through progress.info().
  grid_search.py defaults to silent stages and prints one summary line per combo to
  stderr; --verbose re-enables stage prints and adds "processing tile X of N" per tile
  (run_tiled_pipeline verbose param; also set in the pool initializer so spawn-based
  start methods behave the same). Test captures stdout/stderr in-process for both
  modes. README documents --verbose. All 14 test scripts exit 0, py_compile clean,
  app_settings.json untouched.
- 2026-12-19 — Score calibration: the count factor in grid_score is now log-scaled,
  count = 1 - log(C/K)/log(N/K) (was linear 1-(C-K)/(N-K), which is nearly flat for
  C << N and let over-fragmented pure clusterings win on homogeneity alone — the
  user-observed score/ARI anti-correlation). Edge cases handled: C<=K -> 1,
  N<=K with C>K -> 0. New --rank-by {score,ari,nmi} CLI flag re-sorts the CSV and
  selects the --best-labeled run by any of the three columns (resumed rows get
  ari/nmi parsed back to floats too). Tests: updated grid_score expectations incl.
  K=2/N=1024/C=256 -> 1-7/9 (old linear gave ~0.751), plus a --rank-by ari CLI check.
  README formula updated. All 14 test scripts exit 0, py_compile clean,
  app_settings.json untouched.
- 2026-12-19 — Fixed the truncated parallel log line (user-reported): the --jobs>1
  progress print only showed run/score/error while the serial path showed
  score/clusters/entropy/ari/nmi; both now share _progress_line so every combo logs
  the same fields. Also grid_score now returns plain Python floats (the count factor
  was a numpy scalar, so round(score, 6) did not shorten its repr — the cause of
  7-decimal scores like 17.3390545 in the log). Regression test runs the CLI with
  --jobs 2 and asserts the stderr line contains ari=/nmi=/clusters= and a <=6-decimal
  score. All 14 test scripts exit 0, py_compile clean, app_settings.json untouched.
- 2026-12-19 — Adversarial review found serial/parallel error-handling asymmetry in
  grid_search.py: the try/except lived only in the pool worker, so under the default
  serial mode (--jobs 1) one failing combo crashed the whole run while --jobs 2 produced
  an error row (the existing test only exercised --jobs 2). Fix: the try/except moved
  into _compute_row itself (new _compute_row_inner holds the body), so serial and
  parallel share identical per-combo error rows; _run_combo_worker is now a plain
  passthrough. Also added an explicit empty-cloud guard in run_grid (ValueError
  "<path> contains no points") so a 0-point LAS fails fast with a clear message
  instead of a raw cKDTree/NearestNeighbors crash. Tests: new
  check_serial_error_rows_and_empty_cloud in check_grid_search.py runs the bad-method
  grid serially (exit 0, 1 error row + 1 ok row, error names the bad method) and an
  empty-LAS CLI run (nonzero exit, "contains no points" on stderr). All 14 test
  scripts exit 0, py_compile clean, app_settings.json untouched.
- 2026-12-19 — Parallel-mode bottleneck found and fixed (user-reported: on a large
  server with --jobs N, htop showed the PARENT grid_search.py busy while workers idled,
  after an initial multi-core spike at cloud load; cgroup cpu.max ruled out). Root cause:
  every pool worker returned (run, row, full_ids) where full_ids is an N-int64 array the
  size of the whole cloud; all results funnel through the pool's single result queue and
  are unpickled single-threaded by the parent, which then starves the workers. Fix:
  _run_combo_worker now returns (run, row) only and pool results store full_ids=None; for
  --best-labeled the parent re-runs just the winning combo in-process (same code path that
  already existed for resumed rows), so ids are regenerated deterministically without
  crossing the queue. Serial path unchanged (still returns ids directly). Regression
  test in check_grid_search.py: --jobs 2 --best-labeled export is byte-identical in ids to
  the serial export; existing serial==parallel CSV equality checks still pass. All 14
  test scripts exit 0, py_compile clean, app_settings.json untouched.
- 2026-12-19 — Self-diagnosing progress logging added to grid_search.py (for OOD
  troubleshooting where no external probes are available): each pool worker prints
  "[worker] pid=... cloud loaded (N points)" after its initializer, and every combo
  prints "[start] run=i pid=... sub=... size=... graph=... k=... cl=... tile=..." when
  it begins (both pool and serial paths); completion lines (_progress_line) now carry
  t=<t_total>s. Tests: parallel CLI stderr contains 8 [start] lines with pids and the
  completion line carries t= and error=-; all 14 test scripts exit 0, py_compile clean,
  app_settings.json untouched.
- 2026-12-19 — Pool workers no longer re-read the cloud file: run_grid fills a
  module-level _SHARED_CLOUD before Pool creation and _init_worker inherits it
  via fork copy-on-write (spawn start methods still fall back to reading the
  file, detected by empty _SHARED_CLOUD in the child). Previously each of J
  workers re-loaded the full LAS in its initializer -- on a network filesystem
  with parallel readers this serializes badly and showed up as a long silent
  phase after "Grid has X combinations" on the OOD server. Logging: parent
  prints "[pool] starting J workers", workers print "[worker] pid=... init
  start" and "[worker] pid=... cloud ready (N points, shared=True/False)". Tests:
  parallel CLI stderr contains the pool line and shared=True worker lines;
  serial==parallel CSV equality and --best-labeled parity still pass; all 14
  test scripts exit 0, py_compile clean, app_settings.json untouched.
- 2026-12-19 — User-reported error rows on the OOD server (subsample_size=1024,
  knn=16, tile_size=1 -> "n_pts should be >= n samples"): root cause is that the
  CUDA fpsample package RAISES when num_samples > len(points), while the numpy
  fallbacks silently return all points -- so the error only appears on GPU machines,
  and only for tiles smaller than subsample_size. Fix: new _clamp_num_samples in
  algorithms/downsampling.py, applied at the top of all 5 fpsample-backed wrappers
  (vanilla_fps, fps_npdu, fps_npdu_kdtree, kdtree_fps, bucket_fps_kdline); clamped
  behavior is identical to what the fallbacks already did, so results on
  no-CUDA machines are unchanged and CUDA/fallback paths now agree. Tests:
  check_fps_fallbacks.py drives all wrappers with a fake fpsample that raises on
  num_samples > n (asserts full-cloud indices returned); check_grid_search.py adds
  check_tiled_subsample_clamp running run_tiled_pipeline with tile_size=1.0,
  subsample_size=1024, knn=16 through the fake CUDA path (n_subsampled == N, no
  error). All 14 test scripts exit 0, py_compile clean, app_settings.json untouched.
- 2026-12-19 — GUI soft cap on K removed (user-requested): controls.py k_value
  spinbox range changed from (1, 40) to (1, 1000000), matching the headless grid
  search which never capped k. Because the GUI previously could not express
  k > n-1, pointcloud_view.build_graph now clamps k to max(1, min(k, n-1)) before
  create_knn_graph (same rule as algorithms/headless.py) so a large K degrades
  gracefully instead of crashing NearestNeighbors. Test in smoke_gui.py: spinbox
  max > 40 and build_graph("knn", 100000) on a 64-point cloud yields a graph with
  64 nodes and no crash. All GUI + headless suites exit 0, py_compile clean,
  app_settings.json untouched.
- 2026-12-22 — Manual-pipeline annotation-JSON bug fixed (user-reported: with Manual
  Pipeline on, the JSON was never (re)made after the Cluster stage, so labels had
  nowhere to go). Root cause: the JSON was only created in
  initialize_labels_file(), called from set_destination_folder (folder selection /
  prev-next file) -- in manual mode clusters don't exist yet at that point, so an
  empty JSON was written and save_labels_to_file() then silently no-oped. Fix in
  pointcloud_view.py: initialize_labels_file() no longer writes an empty file when no
  clusters exist (and no longer crashes when no file is loaded); new
  create_labels_file_if_missing() writes the JSON from the current clusters when it is
  missing or stale-empty, never clobbering a non-empty one; save_labels_to_file() creates
  a missing file before updating so labels are never dropped. controls.run_cluster()
  now calls create_labels_file_if_missing() after apply_clustering. Regression tests
  in check_manual_pipeline.py (create on Cluster stage, label+label_map persisted,
  remade on re-cluster, stale-empty remade, save-creates-missing, non-empty preserved,
  Cluster button wiring). notes.md item 7 records the VTK "3"-key anaglyph-stereo
  purple tint (press 3 again to revert; candidate for unbinding later). All 14 test
  scripts exit 0, py_compile clean, offscreen main.py OK (124), app_settings.json
  untouched.
- 2026-12-22 — grid_search.py reworked to accuracy-at-budget: new
  headless.budget_window_factor (fraction of tiles with local cluster count in
  [--budget-min,--budget-max], default 100/200) and headless.accuracy_at_budget
  (majority label per merged cluster, NN-propagated, acc_all + acc_all_excl0 on the
  whole cloud, over_budget flag); run_tiled_pipeline now also returns
  per_tile_clusters; tiling/merge logic itself unchanged. grid_score gained a
  count_factor override so score = exp(beta*(1-H)) * in-window tile fraction (legacy
  log-count kept when no override given). ARI/NMI removed entirely (columns,
  --rank-by choices, sklearn metrics import; sklearn stays only for
  NearestNeighbors in superpoint_graph). --rank-by is now {acc_all, acc_all_excl0,
  score}, default acc_all; error and over_budget rows sort last but keep accuracy
  columns. CLI gained --budget-min/--budget-max. tests/check_grid_search.py updated
  (budget/accuracy unit checks, acc-sorted CSV, tight-budget flagging, rank-by
  score, serial==parallel on acc_all, progress line fields). All 14 suites pass,
  py_compile clean. Validation on example_tile_10_10.las (size 8192, k{16,24,32} x
  z{2,3}, lp): top by acc_all is k=24 w={z:3} C=194 acc=0.916 (matches the
  param-search finding); k=16 rows (C=313) are over_budget, score 0, sorted last.
  README grid-search section rewritten for the new columns/flags/scoring.
- 2026-12-24 — Review pass on f878502 (accuracy-at-budget): diff re-read end to end;
  no ari/nmi leftovers in code/README/tests; --out help text updated to rank-by.
  accuracy_at_budget majority-label computation vectorized (single bincount over
  combined (cluster,label) keys instead of a flatnonzero scan per cluster; label
  offset handled, regression-checked with non-zero-based labels). Validation rerun
  on example_tile_10_10.las gives bit-identical acc values (k=24 z3 -> 0.91612).
  All 14 suites pass on main, py_compile clean, offscreen main.py exit 124,
  app_settings.json untouched.
- 2026-12-24 — Example grid reworked to match the param-search findings
  (examples/grid_example.json): random/8192 only, knn k{16,24,32,48},
  {label_propagation,louvain}, dims [["x","y","z"]], weights {{}, {"z":2}, {"z":3}},
  tile_size [null] (24 combos, untiled focus; old tiled/intensity/small-size axes
  dropped). Validated end-to-end on a 200k-point subset of example_tile_10_10.las
  (--jobs 4, exit 0, 51 s, 24 CSV rows sorted by acc_all desc; top row is the known
  winner k=24 z=3.0 label_propagation, acc_all 0.904 / acc_excl0 0.960 on the subset,
  over_budget=0). Full 5.1M-point tile run of all 24 combos exceeds the 300 s foreground
  limit (~35 s/combo at --jobs 4 for the full-cloud NN assignment) — run with --jobs or
  --resume on a bigger machine. README grid bullet now notes the example is centered on
  the validated settings. No test reads grid_example.json, so no suite changes.
