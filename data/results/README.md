# Resultados científicos

Os diretórios por etapa conservam as tabelas e os resultados anteriores à
08G. O catálogo em `catalog.json` reúne as reconstruções e máscaras vigentes
de C01 a C08. Os manifestos científicos e as decisões registradas em cada
etapa determinam a seleção. Os metadados da interface incluem os caminhos
originais, SHA-256, tamanhos, IDs e limitações.

```text
data/results/experiments/C01/
├── manifest.json
├── sparse.ply
├── dense.ply
├── keep.bits
└── filter_mask.json
```

`dense.ply` aponta para a nuvem OpenMVS original. A máscara em `keep.bits`
tem um bit por vértice, empacotado em ordem `little`. O arquivo
`filter_mask.json` reproduz o registro da 08H que vincula os dois hashes,
o número de pontos e a política aplicada. `filtered` é a seleção lógica
da nuvem e `filtered_ply` representa uma exportação opcional já existente.
O catálogo atual usa a seleção lógica nas oito configurações.

## Consulta

```bash
python -m photogrammetry_lab.catalogo_produtos inspect
python -m photogrammetry_lab.catalogo_produtos inspect --experiment C01
python -m photogrammetry_lab.catalogo_produtos validate
python -m photogrammetry_lab.catalogo_produtos refresh
```

Use `--json` para obter o inventário estruturado ou o manifesto de uma
configuração. A atualização regenera os atalhos com a mesma seleção quando
as fontes e aprovações coincidem. Uma falha de integridade ou uma seleção
ambígua interrompe a atualização e preserva o catálogo anterior. A consulta
`validate` confere os destinos, o conteúdo e as decisões vigentes.

```python
from photogrammetry_lab.catalogo_produtos import ProductCatalog

catalog = ProductCatalog()
dense_path = catalog.resolve("C01", "dense")
mask_metadata = catalog.resolve("C01", "filter_mask")
points = catalog.iter_filtered_points("C01")
scene = catalog.resolve("C01", "openmvs_scene")
working_directory = scene.parent
```

O iterador retorna o índice original e os atributos de cada ponto. O
argumento `bounds=(xmin, ymin, xmax, ymax)` delimita a leitura em metros no
referencial local. O catálogo também resolve `colmap_model`, `known_cameras`,
`prepared_images`, `image_masks`, `openmvs_dense_scene` e `depth_maps`.
Os registros de diretório incluem a lista de arquivos da configuração.
Para OpenMVS, use a cena física e seu diretório de execução para preservar
as referências internas a `workspace/images/`. Para ferramentas que
exigem arquivos regulares, use `physical=True` ao resolver um PLY ou
`keep`.

Os atalhos são relativos. Mantenha os produtos de origem junto ao
repositório ao movê-lo. O Git preserva código e documentação. Em outro
checkout, restaure os dados locais e use `refresh` para materializar o
catálogo e seus atalhos.

Veja os [diagnósticos](../../diagnostics/README.md) e a
[auditoria do acervo](../../diagnostics/AUDITORIA.md).
