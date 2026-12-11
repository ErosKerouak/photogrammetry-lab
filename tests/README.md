# Testes automatizados

Ative o ambiente principal, instale o pacote em modo editável e execute a descoberta de testes a partir da raiz.

```bash
conda activate photogrammetry
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
```

| Conjunto | Abrangência |
|---|---|
| Geometria, seleção e ajuste | Projeção, interseção, jacobianos, resíduos, covariâncias, chaves e prontidão. |
| Notebooks e pacote | `nbformat`, transformação de células com IPython, importação a partir de outro diretório e pré-visualizações em kernel de teste. |
| Revisão 07F e catálogo | Sessões sobre tabelas e links de cópia temporária, transações e rollback, validação de caminhos, movimentação e portões de publicação. As sessões 07F leem os registros da seleção e usam os JPEGs do acervo. |
| SfM/MVS | Casos sintéticos e controles pequenos de PyCOLMAP, InterfaceCOLMAP e DensifyPointCloud. Os testes condicionais requerem `colmap-test` e `openmvs-test`, e alguns requerem o leitor C++ da cena OpenMVS. |
| Nuvens, terreno e ortofotos | Máscaras, índices nativos, superfícies sintéticas, ELM e SMRF, validação espacial, centros de pixels, origem radiométrica e leitura de GeoTIFF. |
| Digitalização, comparação e síntese | Sessões, chaves, contas do EMQ, amostras, vetores, releitura de GeoPackage, macro e integridade da publicação. Os testes vetoriais usam `ogr2ogr`. |

Os testes usam `unittest`. As integrações externas rodam com pequenas entradas sintéticas em área temporária. O grupo PDAL usa `pdal-test` por padrão e aceita um nome alternativo via `PHOTOGRAMMETRY_PDAL_ENV`. Consulte as [dependências dos ambientes](../docs/ENVIRONMENTS.md). A saída detalha casos ignorados por dependência opcional e distingue falhas, erros e testes concluídos.

A descoberta também aceita seleção por nome de arquivo.

```bash
python -m unittest discover -s tests -p 'test_classificacao_terreno.py' -v
python -m unittest discover -s tests -p 'test_ortorretificacao.py' -v
python -m unittest discover -s tests -p 'test_sintese_resultados.py' -v
```

A suíte cobre contratos e casos de referência. A validação do acervo real e a execução de ponta a ponta são verificações próprias do [guia de reprodução](../REPRODUCING.md).
