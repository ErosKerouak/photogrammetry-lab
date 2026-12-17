# Fluxo de processamento

Os notebooks coordenam as operações, registram opções e apresentam diagnósticos. A coluna de intervenção indica o ponto em que uma reconstrução a partir das entradas exige conferência ou ação do pesquisador. Consulte o [guia de reprodução](../REPRODUCING.md) antes de iniciar uma nova execução.

```mermaid
flowchart LR
    geo["00–05 · Entradas e geometria"] --> obs["06 · Observações"]
    obs --> int["07 · Interseção e revisão"]
    int --> sfm["08 · SfM/MVS e filtro"]
    sfm --> mdt["09 · Terreno e MDT"]
    mdt --> orto["10 · Ortofotos e verificação"]
    orto --> dig["11 · Digitalização"]
    int --> cmp["12A · Comparação"]
    dig --> cmp
    cmp --> relevo["12B · Relevo"]
    mdt --> relevo
    relevo --> sint["12C · Síntese"]
    geo --> figuras["13 · Figuras do artigo"]
    obs --> figuras
    sint --> figuras
```

As verificações com pontos reservados de 07B, 09C e 10B alimentam a síntese em paralelo. Os ensaios da 07A, os pilotos de 08 e 09, a revisão auxiliar de sementes e os diagnósticos de sensibilidade têm seus próprios produtos. Sua função na recuperação depende das aprovações e dos manifestos. Por exemplo, a produção 08G adotou o piloto C01 da 08F. As versões de 06 e 07C–E podem ser revistas após 07F, com rodadas anteriores preservadas.

## Entradas, geometria e recobrimento

| Etapa e notebook | Entradas | Módulos principais | Operação e produtos | Intervenção | Uso seguinte |
|---|---|---|---|---|---|
| [00 · Conferência de entradas](../code/00-conferencia_dados.ipynb) | JPEGs e POEs fornecidos | `paths`, `fotogrametria` | Conferir dimensões, nomes, POEs e inventário. Inventário de fotos e POEs conferidos | Automático | 01, 02 |
| [01 · Calibração e referenciais](../code/01-calibracao_camera.ipynb) | POIs e 00 | `fotogrametria`, `plotting` | Conferir conversão px–mm e inversão da distorção. Tabelas de sensor e distorção | Automático | 02, 03, 08B |
| [02 · Consistência da orientação exterior](../code/02-orientacao_exterior_sem_validacao.ipynb) | 00, 01 e POEs | `fotogrametria` | Auditar rotações, eixos, ida e volta da projeção. Geometria e tabela persistida dos pontos de verificação | Usar as medições existentes | 03, 04, 05 |
| [03 · Validação da projeção](../code/03-validacao_geometrica.ipynb) | 02 e medidas dos pontos | `validacao_geometrica`, `medicao_pontos` | Comparar reprojeções previstas e observações. Presença, resíduos e plano de verificação | Aquisição e revisão históricas, análise a partir da tabela | 04, 07B |
| [04 · Validação ampliada](../code/04-validacao_ampliada.ipynb) | 02, 03 e medidas revisadas | `validacao_ampliada` | Examinar visibilidade, distribuição dos resíduos e relações exploratórias. Plano, resíduos e cópia das medições auditadas | Aquisição e revisão históricas, análise a partir da tabela | 07B e discussão |
| [05 · Delimitação da região de estudo](../code/05-recobrimentos.ipynb) | 02 e fotos | `recobrimentos`, `fotogrametria` | Projetar pegadas e analisar recobrimento e sensibilidade à cota. Regiões de triagem, pegadas e métricas | Revisão da região se refeita | 06, 07C, 08C |

## Medições nas fotografias

| Etapa e notebook | Entradas | Módulos principais | Operação e produtos | Intervenção | Uso seguinte |
|---|---|---|---|---|---|
| [06 · Índice da seleção](../code/06-selecao_edificacoes.ipynb) | 06A–H | — | Navegar pelas etapas. Mapa dos notebooks | Leitura | 06A–H |
| [06A · Reconhecimento da área](../code/06a-reconhecimento_geral.ipynb) | 05 e fotos | `selecao_edificacoes`, `notebook_display` | Explorar a vista geral e as edificações candidatas. Referência visual | Inspeção | 06B |
| [06B · Identificar as edificações](../code/06b-centros_edificacoes.ipynb) | 05, 06A e fotos | `selecao_edificacoes` | Registrar centros na foto de referência. Edificações identificadas | Cliques persistidos | 06C, 06D |
| [06C · Definir os vértices](../code/06c-contornos_telhados.ipynb) | 06B e fotos | `selecao_edificacoes`, `interface_contornos` | Editar a sequência de vértices de referência. Contornos, vértices e estado do editor | Edição e aprovação | 06D, 06E |
| [06D · Revisar a presença das feições](../code/06d-visibilidade_edificacoes.ipynb) | 05, 06B–C e fotos | `selecao_edificacoes` | Conferir visibilidade prevista por fotografia. Tabela de visibilidade revisada | Decisões de visibilidade | 06E |
| [06E · Planejar a aquisição](../code/06e-plano_medicoes.ipynb) | 06C–D | `selecao_edificacoes`, `dados_selecao` | Montar as tarefas por vértice e foto. Plano de medições | Conferência das tarefas | 06F, 06G |
| [06F · Propor observações homólogas](../code/06f-propostas_correspondencia.ipynb) | 06E e fotos | `selecao_edificacoes` | Gerar posições candidatas para revisão. Propostas persistidas | Automático | 06G |
| [06G · Confirmar medições nas fotos](../code/06g-revisao_correspondencias.ipynb) | 06E–F e fotos | `selecao_edificacoes`, `dados_selecao` | Aceitar, corrigir ou rejeitar a proposta por feição. Observações confirmadas e histórico | Revisão e cliques | 06H |
| [06H · Consolidar a seleção](../code/06h-exportacao_e_prontidao.ipynb) | 06B–G | `selecao_edificacoes`, `prontidao_intersecao` | Conferir completude e exportar os casos aptos. Edificações aprovadas, prontidão e resumo | Conferir a seleção vigente | 07A, 07C, 11A |

## Interseção fotogramétrica

| Etapa e notebook | Entradas | Módulos principais | Operação e produtos | Intervenção | Uso seguinte |
|---|---|---|---|---|---|
| [07A · Experimentar a interseção](../code/07a-intersecao_e_ajustamento.ipynb) | 02, 06H | `intersecao_fotogrametrica` | Comparar a interseção linear e o ajuste com reprojeção. Soluções, iterações e covariâncias do ensaio | Automático | Referência metodológica para 07B–D |
| [07B · Verificar a interseção](../code/07b-validacao_intersecao.ipynb) | 02–04 e pontos reservados | `validacao_intersecao`, `intersecao_fotogrametrica` | Ajustar e comparar pontos com coordenadas fornecidas. Discrepâncias XYZ, resíduos e testes | Reutilizar as medições persistidas | 07E, 12A, 12C |
| [07C · Delinear as configurações de fotos](../code/07c-configuracoes_imagens.ipynb) | 05, 06H e POEs | `configuracoes_experimentais`, `prontidao_intersecao` | Planejar combinações, geometrias, sequências e casos por vértice. Plano e composição C01–C08, com hashes | Conferir o plano | 07D, 08B–C |
| [07D · Ajustar os vértices](../code/07d-reconstrucao_telhados.ipynb) | 07C e observações consolidadas | `reconstrucao_telhados`, `intersecao_fotogrametrica` | Triangular, ajustar, registrar falhas e retomar por checkpoint. Soluções, contornos, covariâncias, diagnósticos e referências | Automático | 07E–F, 08C, 12A–B |
| [07E · Analisar precisão e estabilidade](../code/07e-analise_precisao.ipynb) | 07B–D | `analise_precisao` | Comparar resíduos, anisotropia, geometria e discrepâncias internas. Métricas por configuração e referência de comparação | Automático | 07F, 12A, 12C |
| [07F · Revisar observações e documentar a evolução](../code/07f-revisao_observacoes.ipynb) | 06, 07C–E e fotos | `revisao_observacoes`, `rodadas_revisao`, `interface_revisao_observacoes` | Diagnosticar e revisar suspeitas, aplicar alterações e comparar rodadas. Sessões, snapshots, transações e síntese da revisão | Decisões explícitas. Se mudarem os insumos, verificar a necessidade de atualizar 06H e 07C–E | 07C–E, 12C |

## Reconstruções SfM/MVS

| Etapa e notebook | Entradas | Módulos principais | Operação e produtos | Intervenção | Uso seguinte |
|---|---|---|---|---|---|
| [08 · Índice SfM/MVS](../code/08-sfm.ipynb) | 08A–H | — | Navegar pelas etapas. Mapa dos notebooks | Leitura | 08A–H |
| [08A · Auditar os executáveis e recursos](../code/08a-ambiente_computacional.ipynb) | Ambientes e hardware | `sfm_environment` | Sondar recursos e ferramentas em ambientes separados. Inventário técnico e ajuda dos executáveis | Conferência da plataforma | 08B–H |
| [08B · Compatibilizar a câmera](../code/08b-modelo_camera_colmap.ipynb) | 01–02, 07C e 08A | `camera_colmap`, `validacao_camera_colmap` | Converter convenções, verificar projeções e fazer teste sintético de intercâmbio. Modelo ideal de câmera, poses fixas e manifesto | Conferir validações | 08C |
| [08C · Preparar imagens e máscaras](../code/08c-preparacao_imagens.ipynb) | 05, 06, 07C–D, 08B e JPEGs | `preparacao_imagens`, `visualizacao_preparacao` | Retificar a distorção, recortar e criar máscaras de regiões. Imagens ideais, máscaras, calibração e poses | Inspecionar cobertura do piloto | 08D–E |
| [08D · Triangular pontos com poses conhecidas](../code/08d-reconstrucao_esparsa.ipynb) | 08C e composição 07C | `reconstrucao_sfm`, `pycolmap_worker` | Extrair feições, verificar pares e triangular, preservando câmeras. Banco COLMAP, tracks, PLY esparso, diagnósticos | Revisão e aprovação do piloto quando aplicável | 08E, 08G |
| [08E · Converter a cena](../code/08e-conversao_openmvs.ipynb) | 08C–D | `interface_openmvs`, `openmvs_scene_reader.cpp` | Rodar InterfaceCOLMAP, reexportar e verificar câmeras, pontos e caminhos. Cena MVS e auditoria de ida e volta | Aprovação de compatibilidade | 08F, 08G |
| [08F · Validar a densificação no piloto C01](../code/08f-reconstrucao_densa_piloto.ipynb) | 08E | `reconstrucao_densa`, `analise_densa` | Estimar mapas de profundidade e fundir pontos com apoio em ao menos duas vistas. Nuvem nativa, mapas, cena e revisão | Revisar o piloto e aprovar a adoção | 08G |
| [08G · Executar as oito configurações](../code/08g-reconstrucoes_experimentais.ipynb) | 07C, 08C–F | `reconstrucoes_experimentais`, `revisao_sfm` | Reusar o piloto apto e organizar os candidatos esparsos/densos. Consolidação aprovada, inventário, tempos e métricas | Revisão individual e aprovação de produção | 08H, 09A, 12C |
| [08H · Filtrar as nuvens densas](../code/08h-filtragem_nuvens.ipynb) | 08G e regiões/contornos | `filtragem_nuvens`, `produtos_filtragem` | Comparar sensibilidades SOR, aprovar política e preservar índices. Máscaras compactas, estatísticas e revisão por configuração | Pilotos, seleção da política e aprovação por configuração | 09A–B, 12C |

## Terreno e ortofotos

| Etapa e notebook | Entradas | Módulos principais | Operação e produtos | Intervenção | Uso seguinte |
|---|---|---|---|---|---|
| [09 · Índice do terreno](../code/09-mdt.ipynb) | 09A–C | — | Navegar pelos procedimentos. Mapa dos notebooks | Leitura | 09A–C |
| [09A · Caracterizar a nuvem filtrada](../code/09a-caracterizacao_terreno.ipynb) | 08H e regiões de pesquisa | `etapa_09a`, `caracterizacao_terreno`, `sementes_terreno` | Agregar cotas, analisar ocupação e descrever perfis. Grades e indicadores. Revisão de sementes auxiliar | Pilotos e seleção de sementes quando usada | 09B, diagnósticos |
| [09B · Classificar pontos de terreno](../code/09b-classificacao_terreno.ipynb) | 08H, 09A e PDAL | `classificacao_terreno`, `interface_pdal`, `revisao_classificacao` | Comparar candidatos, aplicar ELM/SMRF e tratamento local da política. Rótulos alinhados à nuvem, suporte, decisões e política | Revisar pilotos em C01, C02 e C08 e a produção | 09C, 12C |
| [09C · Interpolar e verificar os MDTs](../code/09c-geracao_mdt.ipynb) | 09B e pontos de verificação | `modelos_digitais_terreno`, `interpolacao_terreno`, `revisao_mdt` | Agregar medianas, triangular, interpolar e avaliar suporte/validação espacial. GeoTIFFs, máscaras, indicadores, manifesto e aprovação | Pilotos 0,50/1,00 m e aprovação por configuração | 10, 11A, 12B–C |
| [10 · Produzir ortofotos convencionais](../code/10-ortorretificacao.ipynb) | 09C, POEs e JPEGs | `ortorretificacao`, `mosaicos`, `revisao_ortofotos` | Projetar o MDT em cada foto, amostrar e compor pelo menor ângulo de visada. Ortorrasters, fonte radiométrica, ângulo, validade, número de vistas e costuras | Revisão e aprovação dos mosaicos | 10B, 11A–C, 12B |
| [10B · Verificar ortofotos externamente](../code/10b-verificacao_ortofotos.ipynb) | 10 e pontos reservados | `verificacao_ortofotos`, `interface_verificacao_ortofotos` | Medir P33 nos mosaicos elegíveis e comparar com a posição conhecida. Históricos, ponteiros e resumo planimétrico | Cliques e confirmações persistidos | 12A, 12C |

## Digitalização, comparação e síntese

| Etapa e notebook | Entradas | Módulos principais | Operação e produtos | Intervenção | Uso seguinte |
|---|---|---|---|---|---|
| [11A · Propor posições aparentes](../code/11a-propostas_digitalizacao.ipynb) | 06H, 09C e 10 | `propostas_digitalizacao`, `intersecao_raio_mdt` | Intersectar raios medidos com o MDT e filtrar pela origem radiométrica. Candidatos, fila e amostra de controle | Conferir cobertura e compatibilidade | 11B |
| [11B · Medir e revisar os contornos](../code/11b-revisao_digitalizacao.ipynb) | 11A, imagens e mosaicos | `interface_digitalizacao`, `revisao_digitalizacao` | Registrar amostra de controle, confirmar propostas e medir casos ambíguos. Observações e eventos, com contextos distintos | Interativa. Reutilizar a revisão consolidada | 11C |
| [11C · Consolidar as feições](../code/11c-consolidacao_digitalizacao.ipynb) | 11A–B, 06 e produtos 10 | `consolidacao_digitalizacao`, `auditoria_digitalizacao`, `vetores_digitalizacao` | Reconciliar eventos e coordenadas, validar contornos, controle e costuras. Vértices, arestas, contornos, concordância e GeoPackage | Verificar a publicação | 12A, 12B, 12C |
| [12A · Comparar os métodos](../code/12a-comparacao_planimetrica.ipynb) | 07B–E, 10B e 11C | `comparacao_planimetrica`, `metricas_comparacao` | Parear vértices e arestas, calcular discrepâncias e comparar forma. Inventários, estatísticas, IoU, decomposição e GeoPackage | Verificar a publicação | 12B, 12C |
| [12B · Modelar o deslocamento](../code/12b-analise_deslocamento_relevo.ipynb) | 12A, 06/07, 09C, 10 e 11C | `deslocamento_relevo`, `metricas_relevo`, `intersecao_raio_mdt` | Prever a posição no MDT condicionada à origem do mosaico e avaliar o residual. Previsões, disponibilidade, análise vetorial e GeoPackage | Verificar a publicação | 12C |
| [12C · Integrar e verificar as evidências](../code/12c-sintese_resultados.ipynb) | 07–12B, produtos e aprovações vigentes | `sintese_resultados`, `auditoria_sintese`, `diagnosticos_sintese` | Auditar amostras, agregar resultados, testar sensibilidades e registrar requisitos. Síntese, relatório, matriz, inventário editorial, figuras e macros | Conferir prontidão, relatório e publicação | 13 |

## Figuras para o artigo

| Etapa e notebook | Entradas | Módulos principais | Operação e produtos | Intervenção | Uso seguinte |
|---|---|---|---|---|---|
| [13 · Produzir figuras científicas para o artigo](../code/13-figuras_artigo.ipynb) | Dados de 00, 05 e 06, JPEG I_357 para os recortes, parâmetros de 01 e produtos persistidos de 07–12C para os Resultados | `figuras_artigo`, `figuras_resultados`, `catalogo_produtos`, `notebook_display`, `publicacao` | Compor os dois mapas e recortes de Dados, três novas figuras de Resultados e oito revisões. Exportar pares PDF e PNG com manifesto e publicação opcional em `paper/figures/` | Execução por grupo ou figura e conferência visual | Seções Dados e Resultados |

Os Resultados usam os rasters vigentes das etapas 09C e 10, as subamostras originais da 08G e os diagnósticos e tabelas de 07C, 07D, 07E e 12A–12C. Cada figura verifica as próprias entradas. A etapa 13 usa os experimentos persistidos e a publicação atualiza apenas os arquivos gráficos selecionados. Consulte as opções em [Reproduzir as figuras do artigo](../REPRODUCING.md#reproduzir-as-figuras-do-artigo).

## Retomada dos modos de produção

- **08C–F.** Confira a cobertura em `plan` e no piloto da 08C, depois recupere ou prepare o conjunto `full`. Nas etapas 08D e 08E, siga a revisão do piloto antes de aprovar a operação correspondente. Na 08F, `inspect` recupera o produto do piloto e `pilot` executa a densificação. A evidência de fusão exige apoio em duas vistas.
- **08G–H.** Comece por `plan` na 08G. A retomada passa por `sparse`, `review_sparse`, `convert`, `dense`, `review_dense` e `consolidate` conforme o trabalho pendente. `resume` reutiliza checkpoints compatíveis. Na 08H, passe por `pilot` e `review_pilot` para selecionar a política e por `production` e `review_production` para a seleção por configuração. `inspect` confere o que está publicado.
- **09A–C.** Use `plan` na 09A para conferir a associação entre as nuvens nativas e máscaras. `pilot` e `review_pilot` examinam as grades e os perfis. `review_seeds` é auxiliar e a classificação automática consome a caracterização de produção. Na 09B, compare os candidatos em C01, C02 e C08 e confirme a política. Os modos `pilot`, `review_pilot`, `production` e `review_production` também organizam a aprovação do MDT na 09C. A validação espacial e o relatório de suporte acompanham o produto.
- **10 e 10B.** Confira o vínculo do MDT à configuração e inspecione o mosaico, os rasters de validade/fonte e as costuras. A conclusão da revisão da produção precede a medição em 10B. Reabra as medições a partir dos registros do mosaico correspondente.
- **11A–B.** A 11A oferece `inspect`, `pilot` e `production`. Na 11B, reabra a fila e amostra do manifesto de propostas. Na aba de controle, localize a feição pela imagem original e salve a medida, registrando a exposição anterior à proposta. Na revisão assistida, inspecione propostas e alternativas, grave as correções ou a justificativa de feição não identificável e confirme o contorno antes de avançar. Salve as alterações pendentes e confira o inventário gravado antes de fechar. As sessões são vinculadas à versão da 11A.
- **11C–12C.** Mantenha `RERUN = False` para reaproveitar a execução compatível. A revisão do relatório precede a publicação. Confira `PREPARE_ARTICLE` e `PUBLISH_ARTICLE` da etapa antes de executar células que escrevem na área editorial. A 12C mantém as matrizes de evidências e atendimento vinculadas às versões utilizadas.

Parâmetros e comandos históricos pertencem aos manifestos e às células de configuração da etapa. Por exemplo, a tolerância de estacionariedade do ajuste integra o plano e o checkpoint 07D. Preserve esses vínculos para ler execuções anteriores.
