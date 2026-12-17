# Código e notebooks

O pacote instalável `photogrammetry_lab` concentra os algoritmos, as interfaces interativas e as verificações de persistência. Os notebooks chamam o pacote e registram os parâmetros e as decisões de execução. Instale o pacote conforme o [guia de reprodução](../REPRODUCING.md) e consulte o [fluxo 00–13](../docs/WORKFLOW.md) para as entradas, módulos e produtos de cada etapa.

## Índice dos notebooks

Os cadernos sem letra 06, 08 e 09 contêm apenas Markdown. Abra-os como índices. Os notebooks com modo de consulta podem recuperar produtos existentes. As revisões e aprovações indicadas no fluxo exigem ação do pesquisador.

| Etapa | Notebook e finalidade |
|---|---|
| 00 | [Conferência de entradas](00-conferencia_dados.ipynb) |
| 01 | [Calibração e referenciais](01-calibracao_camera.ipynb) |
| 02 | [Consistência da orientação exterior](02-orientacao_exterior_sem_validacao.ipynb) |
| 03 | [Validação da projeção](03-validacao_geometrica.ipynb) |
| 04 | [Validação ampliada](04-validacao_ampliada.ipynb) |
| 05 | [Delimitação da região de estudo](05-recobrimentos.ipynb) |
| 06 | [Índice da seleção](06-selecao_edificacoes.ipynb) |
| 06A | [Reconhecimento da área](06a-reconhecimento_geral.ipynb) |
| 06B | [Identificar as edificações](06b-centros_edificacoes.ipynb) |
| 06C | [Definir os vértices](06c-contornos_telhados.ipynb) |
| 06D | [Revisar a presença das feições](06d-visibilidade_edificacoes.ipynb) |
| 06E | [Planejar a aquisição](06e-plano_medicoes.ipynb) |
| 06F | [Propor observações homólogas](06f-propostas_correspondencia.ipynb) |
| 06G | [Confirmar medições nas fotos](06g-revisao_correspondencias.ipynb) |
| 06H | [Consolidar a seleção](06h-exportacao_e_prontidao.ipynb) |
| 07A | [Experimentar a interseção](07a-intersecao_e_ajustamento.ipynb) |
| 07B | [Verificar a interseção](07b-validacao_intersecao.ipynb) |
| 07C | [Delinear as configurações de fotos](07c-configuracoes_imagens.ipynb) |
| 07D | [Ajustar os vértices](07d-reconstrucao_telhados.ipynb) |
| 07E | [Analisar precisão e estabilidade](07e-analise_precisao.ipynb) |
| 07F | [Revisar observações e documentar a evolução](07f-revisao_observacoes.ipynb) |
| 08 | [Índice SfM/MVS](08-sfm.ipynb) |
| 08A | [Auditar os executáveis e recursos](08a-ambiente_computacional.ipynb) |
| 08B | [Compatibilizar a câmera](08b-modelo_camera_colmap.ipynb) |
| 08C | [Preparar imagens e máscaras](08c-preparacao_imagens.ipynb) |
| 08D | [Triangular pontos com poses conhecidas](08d-reconstrucao_esparsa.ipynb) |
| 08E | [Converter a cena](08e-conversao_openmvs.ipynb) |
| 08F | [Validar a densificação no piloto C01](08f-reconstrucao_densa_piloto.ipynb) |
| 08G | [Executar as oito configurações](08g-reconstrucoes_experimentais.ipynb) |
| 08H | [Filtrar as nuvens densas](08h-filtragem_nuvens.ipynb) |
| 09 | [Índice do terreno](09-mdt.ipynb) |
| 09A | [Caracterizar a nuvem filtrada](09a-caracterizacao_terreno.ipynb) |
| 09B | [Classificar pontos de terreno](09b-classificacao_terreno.ipynb) |
| 09C | [Interpolar e verificar os MDTs](09c-geracao_mdt.ipynb) |
| 10 | [Produzir ortofotos convencionais](10-ortorretificacao.ipynb) |
| 10B | [Verificar ortofotos externamente](10b-verificacao_ortofotos.ipynb) |
| 11A | [Propor posições aparentes](11a-propostas_digitalizacao.ipynb) |
| 11B | [Medir e revisar os contornos](11b-revisao_digitalizacao.ipynb) |
| 11C | [Consolidar as feições](11c-consolidacao_digitalizacao.ipynb) |
| 12A | [Comparar os métodos](12a-comparacao_planimetrica.ipynb) |
| 12B | [Modelar o deslocamento](12b-analise_deslocamento_relevo.ipynb) |
| 12C | [Integrar e verificar as evidências](12c-sintese_resultados.ipynb) |
| 13 | [Produzir figuras científicas para o artigo](13-figuras_artigo.ipynb) |

## Interfaces do pacote

| Responsabilidade | Módulos e interfaces |
|---|---|
| Geometria, controle e ajustamento | `fotogrametria` fornece `ground_to_pixels` e `pixel_rays`. `intersecao_fotogrametrica` implementa `linear_intersection` e o ajuste com observações em pixels. `validacao_intersecao`, `reconstrucao_telhados` e `analise_precisao` trabalham sobre esses contratos. |
| Seleção, medições e revisões | `selecao_edificacoes`, `dados_selecao`, `medicao_pontos`, `interface_contornos`, `revisao_observacoes` e `rodadas_revisao` registram feições, homologias e decisões. |
| Reconstrução e nuvens | `sfm_environment.CondaSettings` seleciona os programas. `camera_colmap`, `preparacao_imagens`, `reconstrucao_sfm`, `interface_openmvs`, `reconstrucao_densa`, `reconstrucoes_experimentais` e `filtragem_nuvens` implementam as etapas 08. |
| Terreno, imagens e digitalização | `interface_pdal`, `classificacao_terreno`, `interpolacao_terreno`, `modelos_digitais_terreno`, `mosaicos`, `ortorretificacao`, `verificacao_ortofotos` e `interface_digitalizacao` suportam 09–11. `load_current_consolidation()` e `scientific_table(run, "vertices")` em `consolidacao_digitalizacao` dão acesso ao 11C. |
| Comparação, relevo e síntese | `comparacao_planimetrica`, `deslocamento_relevo`, `metricas_comparacao` e `metricas_relevo` mantêm as amostras e os sinais. `load_current_synthesis()` e `synthesis_table(run, name)` em `sintese_resultados` servem à consulta do 12C. |
| Figuras do artigo | `figuras_artigo` compõe as figuras de Dados e exporta os dois grupos em PDF e PNG com manifesto. `figuras_resultados` recupera as entradas pelo catálogo e monta três novas figuras e oito revisões dos Resultados. `ArticlePublisher` publica as figuras localmente no modo `figures_only`. |
| Armazenamento e publicação | `paths.ProjectPaths` descobre a raiz. `armazenamento.file_record` registra tamanho e hash, e `proveniencia_armazenamento` mantém compatibilidades históricas verificadas. `catalogo_produtos.ProductCatalog` recupera os produtos. `publicacao.ArticlePublisher` e `build_variables_tex.consolidated_tex` publicam e consolidam os insumos do artigo. |

Veja o [catálogo](../data/results/README.md) para exemplos dos métodos de consulta e os [testes](../tests/README.md) para verificar as interfaces.

## Pré-visualizações e saídas dos notebooks

`notebook_display.display_image_preview(path)`, `display_figure_preview(fig, source=...)` e `display_image_gallery(paths, limit=4)` exibem miniaturas estáticas. O padrão limita o maior lado a 1.000 px e usa JPEG de qualidade 75 para fotografias ou PNG otimizado para gráficos, máscaras e transparências. Abra o arquivo original para examinar detalhes. Configure `PREVIEW_MAX_SIZE`, `PREVIEW_JPEG_QUALITY` ou `SHOW_PREVIEWS` no kernel. As interfaces de medição preservam os pixels originais. No 06A, `VISAO_GERAL_INTERATIVA` habilita o zoom e a navegação.

Os notebooks versionados devem manter células, metadados funcionais e código, com saídas extensas nos arquivos da etapa. Para verificar se os notebooks já estão limpos, use o `nbstripout --verify` no ambiente principal. Se for necessário limpar apenas as saídas após conferir que as medições e os resultados estão persistidos, execute a partir da raiz.

```bash
git ls-files -z -- '*.ipynb' | xargs -0 -r nbstripout --verify
# Em uma futura revisão quando houver saídas a limpar:
git ls-files -z -- '*.ipynb' | xargs -0 -r nbstripout
```

O filtro da cópia de desenvolvimento foi instalado na configuração local do Git e pode exigir nova instalação após clonar ou mover o ambiente. Em uma clonagem nova, `nbstripout --install` configura o filtro local. A opção `--attributes .gitattributes` torna a associação ao tipo de arquivo distribuível e exige instalação do filtro em cada cópia que o utilizar. Confira `git check-attr filter diff -- code/12c-sintese_resultados.ipynb` antes de adotar essa configuração.
