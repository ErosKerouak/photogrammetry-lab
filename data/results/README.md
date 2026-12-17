# Catálogo e resultados científicos

## Consultar e recuperar

Os CSVs físicos de 03 a 07F estão organizados por etapa em `data/results/`. Para os produtos 08–12C, restaure os arquivos físicos e os manifestos descritos no [guia de dados](../README.md). O catálogo derivado `data/results/catalog.json`, os manifestos de `experiments/` e os atalhos do catálogo são locais. O acesso a uma exportação de consulta pode ser feito diretamente pelos arquivos físicos, com o identificador da execução registrado na distribuição.

A partir da raiz ou de `code/`, com o pacote instalado.

```bash
python -m photogrammetry_lab.catalogo_produtos inspect
python -m photogrammetry_lab.catalogo_produtos inspect --experiment C01 --json
python -m photogrammetry_lab.catalogo_produtos validate
```

Após restaurar e conferir as entradas de um acervo, use `python -m photogrammetry_lab.catalogo_produtos refresh` para reconstruir o inventário e os atalhos locais. Ao iniciar sem `catalog.json`, a primeira passagem restabelece a base e a segunda inclui a síntese 12C, que verifica as autoridades já inventariadas. A validação lê manifestos, hashes, estado das decisões e links. Se a síntese ficar ausente da vista, confira primeiro suas fontes, inclusive o [enunciado em `docs/`](../../docs/trabalho_pratico_aquisicao_2026.md) com o SHA-256 registrado no manifesto. O [guia de diagnósticos](../../diagnostics/README.md) mostra como consultar os recibos.

## Experimentos C01–C08

| Configuração | Fotografias |
|---|---|
| C01 | I_356, I_575 |
| C02 | I_358, I_575 |
| C03 | I_356, I_357, I_575 |
| C04 | I_356, I_358, I_575 |
| C05 | I_264, I_356, I_357, I_575 |
| C06 | I_356, I_357, I_358, I_575 |
| C07 | I_264, I_265, I_356, I_357, I_575 |
| C08 | I_264, I_265, I_356, I_357, I_358, I_575 |

Em `data/results/experiments/C01/`, substitua `C01` pela configuração de interesse. Os atalhos mais comuns estão na tabela.

| Produto | Caminho ou chave de consulta |
|---|---|
| Manifesto, configuração, decisões e dependências | `manifest.json` da configuração e `inspect --experiment` |
| Nuvens esparsa e densa | `sparse.ply`, `dense.ply` |
| Modelo COLMAP, câmeras, imagens ideais e máscaras | Chaves `colmap_model`, `known_cameras`, `prepared_images`, `image_masks` |
| Cenas OpenMVS e mapas de profundidade | Chaves `openmvs_scene`, `openmvs_dense_scene`, `depth_maps` |
| Nuvem filtrada | `keep.bits` e `filter_mask.json` aplicados ao PLY nativo. Use `iter_filtered_points` ou a chave `filtered_ply` quando disponível. |
| Classificação do terreno | `ground_classification.npy` alinhado aos índices nativos e a chave `ground_classification_support` |
| MDT e suporte | `mdt.tif`, `mdt_support.tif`, `mdt_validity.tif` |
| Ortofotos individuais | Chave `orthophoto_individuals`. Consulte o manifesto para imagens, diagnósticos de cobertura e composição. |
| Mosaico convencional e proveniência | `ortofoto.tif`, `ortofoto_source.tif`, `ortofoto_angle.tif`, `ortofoto_validity.tif` e `ortofoto_view_count.tif` |

Por exemplo, `ProductCatalog().resolve("C01", "orthophoto", physical=True)` devolve o arquivo físico. O padrão devolve o atalho quando ele existe. A resolução verifica as dependências da chave consultada. `list_products("C01")` expõe as chaves e a disponibilidade. O caminho físico da cena OpenMVS deve viajar com os mapas, as imagens e o workspace registrados.

## Conjuntos por etapa

| Conjunto | Localização |
|---|---|
| Observações, estados e decisões | `data/processed/06_selecao_edificacoes/` e `data/processed/07_revisao_observacoes/`. Use a prontidão 06H e o estado 07F para identificar o conjunto vigente. |
| Interseções e contornos 3D | `data/results/07_intersecao_fotogrametrica/`, com `07d_reference_solutions.csv`, `07d_roof_vertices.csv`, `07d_roof_contours.csv` e resumos de precisão 07E. Resíduos e covariâncias individuais ficam em `data/processed/07_intersecao_fotogrametrica/`. |
| Verificações 07B, 09C e 10B | Resumos 07B e, após restauração, `verificacao_independente.csv` da 12C. Os cliques 10B e as verificações por mosaico estão em `diagnostics/10_ortofotos/check_points/`. |
| Digitalização 11C | `data/results/11_digitalizacao/`. Consulte vértices, contornos, arestas, controle, costuras e `digitalizacao_ortofotos.gpkg`. |
| Comparação planimétrica 12A | `data/results/12_comparacao/`. Consulte `discrepancias_vertices.csv`, `metricas_globais.csv`, `metricas_contornos.csv`, `comparacoes_pareadas.csv` e `comparacao_metodos.gpkg`. |
| Modelo de relevo 12B | `data/results/12_comparacao/relief/`. Consulte `deslocamento_relevo.csv`, `metricas_deslocamento.csv`, `inventario_modelagem.csv` e `deslocamento_relevo.gpkg`. |
| Síntese 12C | `data/results/12_comparacao/synthesis/`. Consulte a tabela abaixo e o [relatório vigente](../../diagnostics/README.md#síntese-e-publicação-12c). |

No Python, recupere as autoridades vigentes com `ProductCatalog.resolve_digitization`, `resolve_planimetric`, `resolve_relief` e `resolve_synthesis`. A chave `"geopackage"` abre os vetores de 11C, 12A e 12B. Para as tabelas de 12C, use o nome sem extensão, por exemplo `resolve_synthesis("matriz_evidencias")`.

No QGIS, adicione os GeoPackages como camadas vetoriais e as ortofotos ou MDTs como camadas raster. Use os eixos e unidades do referencial cartesiano local declarado nos metadados. Mantenha as camadas na mesma base local e evite atribuir EPSG ou combinar com mapas de fundo georreferenciados sem transformação conhecida.

## Síntese 12C

| Questão | Fonte na síntese |
|---|---|
| Ajustamento, resíduos, testes estocásticos e precisões | `sintese_intersecao.csv` |
| Fotos, esparsos, densos, terreno, MDTs e ortofotos | `configuracoes_experimentais.csv`, `sintese_mdt.csv` e `verificacao_independente.csv` |
| Discrepâncias e estratégias de referência | `sintese_comparacao_planimetrica.csv`, `metodos_referencia_fixa.csv`, `contrastes_configuracoes.csv` |
| Translação, dimensões, forma e IoU | `decomposicao_hierarquica.csv` e `sintese_contornos.csv` |
| Modelagem das discrepâncias e costuras | `sintese_deslocamento_relevo.csv`, `comparacao_modelos.csv`, `disponibilidade_modelagem.csv` e `sintese_costuras.csv` |
| Dependência, controle e sensibilidade | `dependencia_assistencia.csv`, `controle_individual.csv`, `sensibilidade_controle.csv`, `analises_sensibilidade.csv` e `sensibilidade_edificacoes.csv` |
| Proveniência, evidência e atendimento acadêmico | `manifest.json`, `auditoria_individuais.csv`, `matriz_evidencias.csv` e `atendimento_enunciado.csv` |

A estratégia A tem 312 pares válidos, com 39 vértices disponíveis em cada uma das oito configurações. B tem 336 e C, 333. O subconjunto de A elegível à modelagem tem 304 pares. A amostra modelada estrita, com previsão elegível nas três estratégias nas configurações comuns, contém 272 pares em A. O estudo também conserva a amostra primária de 12 medidas de controle da 11B. Consulte as [limitações](../../docs/LIMITATIONS.md) antes de relacionar os indicadores de conjuntos diferentes.

## Figuras do artigo

A [etapa 13](../../code/13-figuras_artigo.ipynb) grava o manifesto e os arquivos PDF e PNG em `diagnostics/13_figuras_artigo/runs/<id>/`. O identificador deriva do hash do manifesto, que registra entradas por figura, parâmetros, verificações e hashes de saída. As figuras ficam em `figures/` dentro da execução. Para recuperar a origem das figuras publicadas em `paper/figures/`, consulte `ArticlePublisher().current("13", slot="photogrammetric-block")` ou use o grupo `selected-roofs`. Cada recibo indica o manifesto de origem da publicação local.

Para os pares `13-results-*.pdf` e `13-results-*.png`, o recibo usa o nome-base sem `13-`. Por exemplo, `ArticlePublisher().current("13", slot="results-distortion-fields")`. O manifesto identifica também o rótulo LaTeX e os arquivos gráficos anteriores das revisões. Os outros recibos ficam disponíveis quando uma execução publica apenas as figuras selecionadas. Consulte o [procedimento de reprodução da etapa 13](../../REPRODUCING.md#reproduzir-as-figuras-do-artigo).
