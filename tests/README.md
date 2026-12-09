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

`test_catalogo_produtos.py` covers path and link validation, repository
relocation, selection from manifests, publication gates, name collisions,
and rollback. The 08H integration test also verifies the catalog's
packed-mask reader and withdrawal of a product after a rejected review.

`test_terreno_09a.py` checks exact cell statistics on flat and inclined
terrain, sparse heights, boundary cells, false candidates on roofs,
reader equivalence, regional decisions, held-out cells, catalog release
and the article publication gate. These tests use synthetic clouds.
