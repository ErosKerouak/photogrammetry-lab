# Source code and notebooks

The numbered notebooks in this directory guide the scientific workflow.
They retain the parameters, calculations used to explain the method,
intermediate tables and figures. Define new functions and classes in
`photogrammetry_lab/` and import them explicitly from the notebook.

In the `photogrammetry` environment, install the package from the repository
root with `python -m pip install -e . --no-deps`. For example, use
`from photogrammetry_lab.fotogrametria import CAM, ground_to_pixels`.
Pass the paths, parameters and session objects needed by a routine as
arguments. Use `photogrammetry_lab.paths.find_repository_root()` when a
notebook needs to locate its data and report directories.
Use `ProjectPaths()` from the same module for new consumers. It exposes
`raw`, `processed`, `results`, `diagnostic_stage()`, `publication()`,
`reviews()`, `paper_figures`, `paper_variables` and `catalog`.

Place new routines beside the existing code for their stage or scientific
purpose. `configuracoes_experimentais.py` holds the configuration planning
logic, `validacao_intersecao.py` holds check-point intersection diagnostics,
and `validacao_camera_colmap.py` holds the numerical and synthetic camera
checks. Shared figure and macro exports live in `plotting.py` and
`latex_utils.py`. Include the source paths of new publication helpers in the
stage's manifest when their output affects the products it records.

## Static figure previews

Use `photogrammetry_lab.notebook_display` for static figures. The notebook
stores a compressed preview with a longest side of up to 1,000 pixels.
Photographs, rasterized clouds and depth maps use JPEG at quality 75.
Charts, masks and images with transparency use optimized PNG. Pillow
resizes and encodes the previews in memory.

- Use `display_image_preview(path)` for an existing raster.
- Use `display_figure_preview(fig, source=exported_png)` after exporting a
  Matplotlib figure. Omit `source` to render a diagnostic figure in memory.
  The helper closes that figure before the inline backend can display it.
- Use `display_image_gallery(paths, limit=4)` for a set of figures.
  The gallery lists the originals beyond the limit under
  **Figuras sem miniatura**. Set `show=False` to see paths alone.

Set `notebook_display.PREVIEW_MAX_SIZE` or
`notebook_display.PREVIEW_JPEG_QUALITY` after importing the module to change
the defaults in the current kernel. Use `max_size=` and `jpeg_quality=` for
an individual display call. Set `notebook_display.SHOW_PREVIEWS = False` to
hide all static previews in that kernel. Open the linked PNG when checking
details, or copy its path into VS Code if the viewer blocks local links.

`plotting.py` still exports the scientific PDF and PNG at the stage's
original settings. The Jupyter compatibility bindings for 07C and 07E
preserve the notebook source and plotting hashes in existing publications.
Measurement and review widgets still use their original images and pixel
coordinates. Use `VISAO_GERAL_INTERATIVA = True` in 06A to explore its overview
with pan and zoom.

## SfM/MVS notebooks

[08D](08d-reconstrucao_esparsa.ipynb) uses the current full 08C publication
and the 07C selection. `reconstrucao_sfm.py` defines the epipolar geometry,
checks the input and output models, and publishes per-configuration
checkpoints and diagnostics. `pycolmap_worker.py` performs database, SIFT,
matching and triangulation operations in `colmap-test`. The notebook supports
planning and runs only C01 in pilot mode. Both orientation sets are fixed
in the sparse intersection.

[08E](08e-conversao_openmvs.ipynb) consumes the approved 08D publication.
`interface_openmvs.py` stages the inputs, invokes `InterfaceCOLMAP` and
validates the published scene. `openmvs_scene_reader.cpp` uses the installed
OpenMVS SDK to expose scene tables. `colmap_interchange_probe.py` reads the
original and audit binaries in `colmap-test` and records the order of point
records in the file. The dense pilot uses the verified scene and candidate
settings as inputs.

[08F](08f-reconstrucao_densa_piloto.ipynb) audits the approved 08E scene for
C01 and defaults to `plan`. Set `pilot` to run OpenMVS 2.4.0 CPU at a maximum
of 2,000 px. `reconstrucao_densa.py` runs the isolated process, verifies the
native checkpoint and binds review records to the published artifacts.
`mapas_profundidade.py` reads the binary DMAPs and checks reciprocal camera
depth. `analise_densa.py` reads the dense PLY with per-point view indices
and computes coverage from all points. `visualizacao_densa.py` exports
rasterized samples for review. The OpenMVS SDK reader also exports the
selected neighbors from the resulting Interface scene.

[08G](08g-reconstrucoes_experimentais.ipynb) coordinates the fixed-pose
experiments selected in 07C. The initial `plan` mode audits the approved
08F policy. Use `inspect` to read the current consolidation and
`consolidate` to generate a new summary. Select `review_sparse` to view
figures from existing sparse products.
Use `EXPERIMENTS` to select configurations and `REVIEW_FIGURE_LIMIT` to
adjust the four previews per configuration. Use `SHOW_REVIEW_FIGURES = False`
to see the inventory alone. Check the originals and use the displayed
full `review_id` when recording a decision.
`reconstrucoes_experimentais.py` orchestrates the existing sparse,
conversion and dense runners sequentially and publishes verified
references. `revisao_sfm.py` binds explicit decisions to immutable
manifests and review IDs. `visualizacao_experimental.py` builds common-scale
figures for approved results. Prepared rasters are shared and each
configuration keeps its own database, tracks, depth maps and cloud.

[08H](08h-filtragem_nuvens.ipynb) audits the eight native PLYs published in
08G and compares ROR, conventional SOR and robust SOR. `vizinhos_nuvens.py`
queries one exact XYZ tree per configuration in blocks and persists float64
statistics. `diagnosticos_filtragem.py` measures retention on the existing
metric grids and near the roof outlines. `filtragem_nuvens.py` handles
planning, checkpoints, pilot evidence, rule selection and production reviews.
`produtos_filtragem.py` binds packed keep masks to the original PLY records
and provides lossless optional PLY exports. `visualizacao_filtragem.py`
produces sensitivity, spatial and comparison figures for review and publication.
The initial `inspect` mode reads the reviewed snapshot. Enable
`PUBLISH_ARTICLE` to apply the publication checks and promote that bundle.
Use `consolidate` to prepare a snapshot after the applicable reviews.

Use `ProductCatalog` for the current results and retained-point iterator.
See the [results guide](../data/results/README.md) for product names and
OpenMVS working directories. See the [diagnostics guide](../diagnostics/README.md)
for the publication and compatibility rules.

See [Reproducing our results](../REPRODUCING.md) for the notebook order,
external Conda environments and handling of historical results. See
[Automated tests](../tests/README.md) for validation commands.
