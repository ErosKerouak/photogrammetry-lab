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

Place new routines beside the existing code for their stage or scientific
purpose. `configuracoes_experimentais.py` holds the configuration planning
logic, `validacao_intersecao.py` holds check-point intersection diagnostics,
and `validacao_camera_colmap.py` holds the numerical and synthetic camera
checks. Shared figure and macro exports live in `plotting.py` and
`latex_utils.py`. Include the source paths of new publication helpers in the
stage's manifest when their output affects the products it records.

See [Reproducing our results](../REPRODUCING.md) for the notebook order,
external Conda environments and handling of historical results. See
[Automated tests](../tests/README.md) for validation commands.
