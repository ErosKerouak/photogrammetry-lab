# Reproducing our results

You can download a copy of all the files in this repository by cloning the
[git](https://git-scm.com/) repository:

```
git clone https://github.com/compgeolab/NAME_OF_THIS_REPOSITORY
```

or downloading a zip archive from the provided DOI in the `README.md`.

The scientific notebooks are in `code/` and import the corresponding
algorithms, callbacks and publication routines from `code/photogrammetry_lab/`.
Automated tests are in `tests/`. The [code guide](code/README.md) explains
where to put new routines.

The LaTeX sources for the manuscript text and figures are in `paper`.

## Setting up your environment

Conda manages the scientific dependencies listed in `environment.yml`. From
the repository root, create the environment if needed and install the local
distribution in editable mode.

```bash
conda env create -f environment.yml
conda activate photogrammetry
python -m pip install -e . --no-deps
```

The distribution is named `photogrammetry-lab` and its import name is
`photogrammetry_lab`. The editable installation keeps imports available in
tests and notebooks launched from subdirectories. The PyCOLMAP and OpenMVS
environments are created separately below.

## Inspecting the existing results

Use the existing scientific products from the repository root or `code/`.

```bash
python -m photogrammetry_lab.catalogo_produtos inspect
python -m photogrammetry_lab.catalogo_produtos inspect --experiment C01
python -m photogrammetry_lab.catalogo_produtos validate
```

Use `refresh` after restoring the ignored products on another checkout.
Validation reads the published manifests, approval records and SHA-256
digests. It can take time because it reads the point clouds and depth maps.
For notebook inspection use the 08G `plan` or `inspect` mode and the 08H
`inspect` mode. See the [results guide](data/results/README.md) and
[diagnostics guide](diagnostics/README.md).

## Generating the results from the paper

All results and their associated figures are created by the notebooks in the
`code` folder. To fully reproduce them, run each notebook from top to bottom
following the numerical order of notebook file names.

In VS Code, select the Python interpreter from the `photogrammetry` Conda
environment as the notebook kernel. From that environment, you can also start
JupyterLab.

```
jupyter lab
```

Once in JupyterLab, open each notebook in turn and run them from top to bottom.
The notebooks locate `data/` and `paper/` by walking up from the kernel's
working directory. Start the kernel at the repository root, in `code/`, or
in another project subdirectory.

> Some notebooks might take several minutes to run, depending on the resources
> of your system.

For the intersection and review workflow, run 07A (intersection and adjustment),
07B (validation), 07C (experimental configurations), 07D (roof reconstruction),
07E (precision analysis), then 07F (observation review). The review interface in
07F requires the researcher's visual inspection and decisions.

The stationarity limit comes from `DEFAULT_OPTIMALITY_TOLERANCE_PX` in
`code/photogrammetry_lab/intersecao_fotogrametrica.py`. After changing it, regenerate the 07C
planning manifest because it records the intersection module's hash. The 07D
checkpoint name includes the effective adjustment options. A different
tolerance creates a new checkpoint, and archived review rounds retain their
original configurations.

### Tests and historical results

Run the [test suite](tests/README.md) from the repository root with
`python -m unittest discover -s tests`. The suite checks the active notebooks
with `nbformat` and the IPython input transformer before inspecting their AST.

Existing manifests retain the paths and SHA-256 digests recorded at
publication. `proveniencia_armazenamento.py` records the exact before-and-after
source hashes for the storage refactor. The readers accept those specific
pairs and continue checking the original digests of scientific inputs and
outputs. Historical round comparisons keep their recorded digests and
07D checkpoints remain tied to their source and plan.

After a change to scientific inputs, regenerate the affected stages in
dependency order. The 07E analysis consumes 07B and 07D. Run 08A
independently and run 08B after publishing the corresponding 07C plan.
Use the matching repository revision to reproduce a historical publication.

The ChatGPT source exporter reads the package tree and the active
notebooks. Preview the selection with
`python tools/export_chatgpt_sources.py --only code docs --dry-run`.

### Stage 08 computational audit and camera geometry

Use the `photogrammetry` kernel for [08A](code/08a-ambiente_computacional.ipynb)
and [08B](code/08b-modelo_camera_colmap.ipynb). The
[stage 08 index](code/08-sfm.ipynb) lists the planned continuation. Create the
two auxiliary environments separately.

```bash
conda env create -f envs/colmap.yml
conda env create -f envs/openmvs.yml
conda env list
conda run -n colmap-test python -c 'import pycolmap; print(pycolmap.__version__, pycolmap.has_cuda)'
```

`colmap-test` uses PyCOLMAP 4.2.1 from PyPI for the camera API and model I/O.
`openmvs-test` uses the community `tobiasrobotics` channel with the OpenMVS
2.4.0 CPU build `cpu_h59d1794_200` for Linux x86-64. Use a compatible CPU build
and record its version if reproducing on another platform. This workflow runs
on CPU and requires neither CUDA nor ROCm.

Run 08A first to inventory the current kernel, host and external programs. It
runs `InterfaceCOLMAP --help` and `DensifyPointCloud --help` in a temporary
directory. Both may return exit code 1 with a valid help screen in OpenMVS
2.4.0. Check the recorded help, version and options in the
`diagnostics/08_sfm/environment/audit/` outputs. The first audit remains
in `data/processed/08_sfm/environment/`. The `CondaSettings` cell in each
notebook accepts environment names and an executable path. By default, it
looks for Conda through `CONDA_EXE` and then `PATH`.

Run 08B with the original POE file in `data/raw/` and the current published
07C plan and its inputs. The numerical checks require only the photograph
names and open no original JPEGs. Python passes JSON requests to PyCOLMAP
using `conda run -n colmap-test`, then reads its structured responses.
The worker `code/photogrammetry_lab/pycolmap_probe.py` runs as a script and
loads its dependencies from that auxiliary environment. The
OpenMVS probe uses temporary synthetic images with matched 2D–3D tracks.
Missing external environments are recorded as checks not run. Both notebooks
leave installation to the shell commands above.

From the repository root, the same execution can be run in batch with
temporary notebook outputs.

```bash
conda activate photogrammetry
stage08_notebooks=$(mktemp -d)
jupyter nbconvert --execute --to notebook --output-dir "$stage08_notebooks" \
  code/08a-ambiente_computacional.ipynb code/08b-modelo_camera_colmap.ipynb
python -m unittest discover -s tests -p 'test_camera_colmap.py'
python -m unittest discover -s tests
```

The 08B manifest under `data/processed/08_sfm/camera/` records the numerical
and external validation independently. Its known-camera model contains
eight fixed poses, one shared ideal calibration and zero feature
observations or 3D points. The names in `images.txt` are reserved for future
ideal images. Camera reports are prepared in `diagnostics/08_sfm/camera/runs/`.
The publication step copies eligible PDFs, PNGs and snippets to `paper/`
and consolidates `paper/variables_all.tex`.
The [COLMAP model format](https://colmap.github.io/format.html) specifies the
text pose convention and how newer versions read models without rig files.

In the synthetic OpenMVS 2.4.0 check, the binary round trip preserved the
geometry within the stage 08B tolerances. The text re-export rounded the
camera and pose parameters and exceeded the projection tolerance. Both
exports reindexed the shared camera and used paths relative to the export
directory. The diagnostics compare geometry by synthetic image name and
record the IDs, paths and differences.

Stage 08C still needs to establish the ideal-image sampling, masks, crop
coverage and filename contract. Validate the converter again on the
sparse model that will be generated in later stages. The 08A options are a
candidate CPU configuration. A future dense pilot must test two photographs
and a fusion threshold of two agreeing views before processing the full plan.

## Generating the preprint PDF

The `paper` folder provides all of the LaTeX sources used to generate the paper
PDF. A `Makefile` in the base directory of this repository includes commands
that automatically build the preprint PDF from the LaTeX source files using
[Tectonic](https://tectonic-typesetting.github.io/). The GNU/Make program which
executes the `Makefile` should be installed in your conda environment from
above.

In the base folder of the cloned repository (or downloaded and unpacked
archive), run the `make` command to generate `paper/preprint.pdf`.

## Generating PDFs of marked differences between versions

The `Makefile` also includes rules for generating PDFs with marked changes
between version of the manuscript. This is used during the review process.
To do so, you'll need to **install
[latexdiff](https://github.com/ftilmann/latexdiff)**.

On Linux and Mac, it can be installed with `conda`:

```
conda install -c conda-forge latexdiff
```

But on Windows you'll need to install it separately (hence why it's not in the
`environment.yml` or `env/*` files).

Once install, you can use `make diff-submitted` for example to create
a manuscript with marked differences between the current version and one tagged
on git with the `submitted` tag (see the `Makefile` for details).
