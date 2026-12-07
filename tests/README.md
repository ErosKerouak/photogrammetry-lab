# Automated tests

Activate `photogrammetry`, install the project in editable mode, and run
the suite from the repository root.

```bash
conda activate photogrammetry
python -m pip install -e . --no-deps
python -m unittest discover -s tests
```

`test_notebook_package.py` checks the active notebooks in `code/` using
`nbformat` and the IPython input transformer. It also exercises path
discovery, selected helpers and callback state. The 07F session tests use
temporary copies of the scientific tables. The PyCOLMAP integration test
runs the package's worker in `colmap-test` and reports a skip if that
environment is unavailable.
