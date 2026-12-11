# Reorganização do armazenamento e da publicação

Este documento registra a reorganização anterior, centrada nos produtos até 08H. Os tamanhos, as contagens, os exemplos de catálogo e os estados do Git abaixo descrevem aquela execução. O [guia de diagnósticos](README.md) localiza os produtos vigentes até 12C, e o [guia de reprodução](../REPRODUCING.md) apresenta os comandos atuais.

## Ponto de partida

A auditoria de 9 de dezembro de 2026 partiu do enunciado da disciplina
CGEO7004, das configurações e da documentação do repositório, dos 30
notebooks ativos e do pacote `photogrammetry_lab`. Antes da geração dos
atalhos, `data/` tinha 1.219 diretórios, 5.517 arquivos regulares e
179 links. O estado inicial do Git incluía modificações do usuário nas
publicações 04, 05 e 07, no guia de código e na rodada
`round_a4f780acb7ee267e`. Esses produtos entraram na linha de base com
os bytes do diretório de trabalho.

Os manifestos e workspaces com IDs extensos sustentam a retomada e a
rastreabilidade. A dificuldade de consulta vinha do acesso direto a
esses detalhes e da convivência de produtos científicos, diagnósticos,
arquivos de trabalho e macros de artigo no mesmo nível.

## Inventário por finalidade

O inventário inicial local `diagnostics/inventario-inicial.jsonl` enumera
7.162 arquivos e links de `data/` e `paper/`. Cada registro inclui o
caminho, o tamanho e a finalidade. Quando disponível, inclui a
configuração, a aprovação e o manifesto de origem. O inventário registra
tanto o SHA-256 medido quanto os hashes encontrados nos manifestos.
O catálogo é a consulta corrente para os produtos de C01 a C08.

| Etapa ou acervo | Arquivos regulares iniciais | Bytes | Conteúdo e destino de trabalho |
|---|---:|---:|---|
| `data/raw/` | 12 | 178.738.407 | Fotografias, apoios e POEs de origem. Arquivo original no local de entrada |
| 00–02 em `data/processed/` | 11 | 9.521 | Inventário das imagens, calibração e orientação, incluindo medidas dos pontos de verificação |
| 03–05 em `data/processed/` | 20 | 136.601 | Resíduos, plano de observações, pegadas e geometrias. Resultados resumidos em `data/results/` |
| 06 em `data/processed/` | 10 | 306.887 | Edificações, contornos, medições, propostas e decisões. Aprovações e prontidão em `data/results/` |
| 07A–07E em `data/processed/07_intersecao_fotogrametrica/` | 66 | 635.353.969 | Soluções, covariâncias, resíduos, inventários, relatórios e 13 checkpoints SQLite. Resultados por etapa e arquivos de retomada |
| 07F em `data/processed/07_revisao_observacoes/` | 450 | 41.882.133 | Sessões, rodadas, transações, figuras históricas e decisões. Atalhos aos registros vigentes em `diagnostics/07_revisao_observacoes/` |
| 08A em `08_sfm/environment/` | 7 | 26.021 | Inventário do ambiente, textos de ajuda e parâmetros candidatos auditados. Novas auditorias em `diagnostics/` |
| 08B em `08_sfm/camera/` | 20 | 1.616.122 | Modelo de câmera, testes e relatórios. O modelo e seu manifesto servem à 08C |
| 08C em `08_sfm/preparation/` | 263 | 573.442.078 | Fotografias corrigidas, máscaras algorítmicas, mapeamento, modelos e diagnósticos. Atalhos para o relatório integral |
| 08D em `08_sfm/sparse/` | 2.047 | 2.764.801.168 | Bancos COLMAP, poses fixas, modelos triangulados, PLYs, figuras de revisão e checkpoints |
| 08E em `08_sfm/openmvs/` | 740 | 133.138.135 | Cenas `.mvs`, workspace, leitura binária de retorno, logs e validações de conversão |
| 08F e 08G em `08_sfm/dense/` | 718 | 12.936.686.644 | PLYs originais, DMAPs, cenas, análises e decisões. O catálogo fornece os produtos da execução vigente |
| 08G em `08_sfm/experiments/` | 416 | 46.980.057 | Quatro consolidações, inventários, comparações, macros candidatas, eventos e métricas. Uma consolidação integral |
| 08H em `08_sfm/filtering/` | 661 | 3.819.181.688 | Estatísticas de vizinhança, pilotos, máscaras, revisões, política e inspeção. Atalhos para comparações e revisões |
| `data/results/` anterior ao catálogo | 75 | 9.649.057 | Tabelas e resultados das etapas 03 a 07F |
| `paper/figures/` e `paper/variables/` | 1.440 | 155.820.358 | 247 figuras e 1.193 arquivos individuais de macros. Cópias físicas já publicadas |
| `paper/variables_all.tex` | 1 | 215.734 | Consolidação usada pela entrada editorial `article.tex` |

Os PNGs em `preparation/.../images/` e `masks/` são insumos da geometria
e dos algoritmos. As figuras de cobertura, caudas de cotas e sensibilidade
são diagnósticos. Resíduos e covariâncias usados por etapas a jusante
continuam dados científicos. Os CSVs de fila, exemplos de falhas e
controle visual têm uma interface de diagnóstico.

Os bancos de publicação COLMAP registram feições e correspondências.
Os bancos em `.cache` e os checkpoints SQLite de 07D permitem retomar
uma execução com suas entradas e parâmetros. Arquivos `-wal` e `-shm`
acompanham o respectivo banco até a verificação de consistência.
Locks coordenam o acesso concorrente. Diários, controles de execução
e logs documentam o que ocorreu, inclusive falhas. As estatísticas de
vizinhança são regeneráveis com a nuvem, a especificação e a versão
correspondentes, e a 08H também as referencia na validação das máscaras.
Decisões humanas, transações e snapshots integram o registro científico.

## Dependências e localização

- 00–03 conferem as imagens, a calibração e os POEs, fornecendo a medida e
  a validação geométrica usada nas etapas seguintes. 04 e 05 ampliam a
  avaliação e estabelecem os limites de recobrimento. A 06 utiliza as
  geometrias na seleção de edificações e no plano de medição.
- 07A e 07B estabelecem e verificam a interseção. 07C fixa a composição
  de cada configuração, 07D produz as soluções e 07E as avalia com os
  resultados independentes da 07B. A 07F vincula as decisões às versões
  dessas medições e às rodadas de revisão.
- A 08A documenta os programas e opções. A 08B usa o plano 07C e os POEs
  no modelo de câmera. A preparação 08C usa também as regiões de 05, as
  medições de 06 e as referências de 07D. O modelo COLMAP da 08D registra
  os nomes das imagens ideais de 08C.
- A 08E valida a conversão de 08D. As cenas esparsas e densas registram
  caminhos relativos a `workspace/images/`. O workspace também liga
  máscaras e, no caso da conversão, o modelo COLMAP. O resolvedor retorna
  o caminho físico e o diretório de execução da cena. Logs e relatórios
  antigos podem registrar caminhos absolutos de Conda, do SDK, dos
  executáveis e de workspaces. Esses caminhos descrevem o ambiente de
  origem. A interface do catálogo usa referências relativas e os hashes
  registrados.
- A 08G adota a execução C01 da 08F e referencia as demais execuções
  aprovadas. A 08H registra a origem 08G, os contornos, a política, as
  estatísticas de vizinhança e a máscara vinculada ao PLY original.
  A aprovação exige a decisão da execução inspecionada.
- O LaTeX agrega os fragmentos com `\input{variables_all}`. As figuras
  mantêm os nomes estáveis em `paper/figures/`. O corpo do artigo
  continua com o conteúdo inicial do template e o exemplo de
  `\includegraphics` está comentado. A compilação exercita as macros,
  o estilo, a bibliografia e as referências ativas. As saídas gravadas
  dos notebooks continuam com os caminhos da sessão de origem. As
  execuções novas preferem o caminho de diagnóstico correspondente
  quando ele aponta para a figura efetivamente exibida.

## Produtos vigentes e prontidão

| Configuração | ID na 07C | Fotografias | Pontos esparsos | Pontos densos | Pontos mantidos |
|---|---|---|---:|---:|---:|
| C01 | K02_022 | I_356 I_575 | 2.733 | 5.466.637 | 5.456.676 |
| C02 | K02_027 | I_358 I_575 | 1.189 | 4.881.585 | 4.867.606 |
| C03 | K03_049 | I_356 I_357 I_575 | 6.982 | 10.647.507 | 10.628.162 |
| C04 | K03_051 | I_356 I_358 I_575 | 5.085 | 10.269.618 | 10.250.414 |
| C05 | K04_028 | I_264 I_356 I_357 I_575 | 7.715 | 12.211.125 | 12.188.240 |
| C06 | K04_067 | I_356 I_357 I_358 I_575 | 9.923 | 13.228.986 | 13.204.516 |
| C07 | K05_013 | I_264 I_265 I_356 I_357 I_575 | 11.254 | 15.682.542 | 15.658.301 |
| C08 | K06_012 | I_264 I_265 I_356 I_357 I_358 I_575 | 13.846 | 17.932.812 | 17.901.352 |

A consolidação vigente da 08G é `d3d0afdf732a4400b0f5438c64a10463`.
A inspeção da 08H é
`b0b3ec6340f67533c08f1d4891150173726e45306e56b1c6b318d5d250bfca6c`.
A política selecionada
`7227c6bbad2efc145a7f30157b7b2a318afbadec30b67b087ceb8a1d3affaf65`
usa SOR convencional, 32 vizinhos e multiplicador de cinco desvios
padrão. As oito máscaras estão aprovadas com limitações. Os registros
descrevem extremos de cota e agrupamentos espúrios remanescentes. A
aprovação densa da C01 vem da 08F. As outras sete reconstruções densas
têm aprovação com limitações. A condição provisória registrada na
seleção 07C continua no catálogo em campo próprio.

Antes e depois da reorganização, as oito reconstruções somaram
90.320.812 pontos densos originais e as máscaras retiveram 90.155.267.
A comparação abrangeu os hashes, as contagens, os IDs de configuração,
execução, análise, política e decisão e as fotografias. Os indicadores
`inputs_ready_for_08h` e `inputs_ready_for_09` foram verdadeiros nas duas
leituras. A etapa 09 dispõe desses insumos e segue pendente de implementação.

## Implementação

`ProjectPaths` amplia a descoberta existente da raiz. O
`ProductCatalog` deriva a seleção dos manifestos, da política e das
decisões vigentes. Quando há múltiplas consolidações candidatas, ele
usa a publicação verificada ou declara ambiguidade. Os estados técnico
e de aprovação são distintos. A atualização valida os destinos, usa
um diário recuperável e grava o catálogo depois dos atalhos e manifestos
por configuração. A interface diária centraliza três links por
configuração, `sparse.ply`, `dense.ply` e `keep.bits`, além de
`filter_mask.json` e `manifest.json`.

Foram criados 24 links científicos relativos e 133 atalhos de
diagnóstico. Os oito PLYs densos somam 4.618.759.186 bytes em seus
destinos originais. O catálogo também referencia modelos de câmera,
imagens preparadas, máscaras de recorte, modelos COLMAP, cenas OpenMVS
e DMAPs. A leitura usa o empacotamento e o iterador de registros
originais de `produtos_filtragem.py`.

O publicador reaproveita as verificações de cada etapa e a exportação
de figuras e macros em `plotting.py` e `latex_utils.py`. Os candidatos
vigentes de 08G e 08H foram registrados por referência, depois de
conferir os 144 e 248 arquivos publicados com os manifestos respectivos.
Publicações futuras passam pelo mesmo preparador e gerador do agregado.
As rotinas anteriores à 08B continuam usando seus pontos de publicação
legados e o mesmo consolidador de LaTeX. Esse limite evita reidentificar
os notebooks que servem de fonte para publicações da 07C e da 07E.

As equivalências de código estão restritas aos pares exatos de SHA-256
em `proveniencia_armazenamento.py`. Elas mantêm os identificadores
históricos e a reutilização de checkpoints nas versões auditadas.
Os digests científicos e as validações de linhagem referem-se aos dados
existentes. A auditoria repetiu a leitura dos manifestos e dos produtos,
sem gerar novos produtos científicos.

## Histórico preservado e fase futura

O acervo original contém os três resumos parciais da 08G, as versões
esparsas e de conversão da C01 e os ensaios e abortos da 08F. A 08H
conserva pilotos, análises de regras alternativas, estatísticas e as
revisões que fundamentaram a escolha. Na 07F permanecem
`rounds/`, `transactions/`, `sessions/` e `historical_figures/`.
O local físico dos workspaces, a identidade vinculada aos manifestos
e a recuperação de sessões justificam preservar esses caminhos.

Para uma futura migração física, priorize as execuções com uma árvore
de dependências já verificada. Confira em uma cópia as referências das
cenas e dos DMAPs, o estado dos bancos e as rodadas de revisão, e
compare os inventários de hashes antes de mudar os apontadores.
Considere a limpeza de caches somente depois de comprovar quais
checkpoints e estatísticas ficaram fora das dependências vigentes e
históricas. Os novos relatórios ligados fisicamente a workspaces usam
hardlinks no mesmo sistema de arquivos. Ao distribuir uma cópia,
preserve esses hardlinks se precisar manter a mesma ocupação física.

## Consulta cotidiana

```bash
python -m photogrammetry_lab.catalogo_produtos inspect
python -m photogrammetry_lab.catalogo_produtos inspect --experiment C01
python -m photogrammetry_lab.catalogo_produtos validate
python -m photogrammetry_lab.catalogo_produtos refresh
tree -L 2 data
tree -L 2 -d data/results
tree -L 3 -d diagnostics
```

Veja o [guia de resultados](../data/results/README.md) para o consumo
programático e o [guia de publicação](README.md) para a recuperação de
uma atualização interrompida.

## Verificação final

| Verificação | Resultado |
|---|---|
| Suíte inicial | 185 executados, 184 aprovados, uma falha preexistente. O modo inicial da 08G era `inspect` e o teste exigia `plan` |
| Suíte final | 194 executados e aprovados, zero falhas, zero ignorados e zero testes descobertos pendentes |
| Notebooks | Os 30 notebooks passaram pelas verificações de esquema, importações e AST. Foram executadas as células de 08G em `plan` e de 08H em `inspect`, com as rotinas de processamento desabilitadas durante a verificação |
| Produtos científicos e publicação anterior | 6.981 arquivos preexistentes com SHA-256 idêntico e 179 links legados preservados. As duas alterações de documentação em `data/` e `paper/` ficaram fora da comparação de bytes |
| Cadeia 07C–07F | Manifestos e produtos lidos pelas rotinas de validação, incluindo 77 dependências da revisão |
| Cadeia 08G–08H | Mesmos IDs, fotografias, aprovações, contagens, hashes, política e máscaras antes e depois. O iterador leu a seleção da C01 com índice e atributos originais |
| Catálogo | `validate` confirmou a seleção e os links. A repetição de `refresh` preservou o catálogo, os manifestos, os atalhos e suas datas de modificação |
| Artigo | Tectonic compilou com quatro páginas antes e depois. A compilação também passou em uma cópia isolada de `paper/`. O consolidado reproduziu as 1.193 definições existentes, com a diferença limitada à retirada da data de geração |

A suíte usou dados sintéticos nas integrações com PyCOLMAP e OpenMVS.
Nos produtos reais, a verificação leu as publicações e os checkpoints
existentes. A formação de novas publicações 08A–08F com dados reais
segue o fluxo do pesquisador e ficou fora desta verificação.

## Arquivos e estado do Git

Os arquivos novos de código são `armazenamento.py`, `catalogo_produtos.py`,
`proveniencia_armazenamento.py` e `publicacao.py`. A documentação nova inclui
`data/results/README.md` e os guias em `diagnostics/`. A suíte ganhou
`tests/test_catalogo_produtos.py` e verificações no teste de integração
da 08H. O catálogo, os manifestos derivados, os atalhos e o inventário
inicial são produtos locais do checkout.

As 46 entradas do estado inicial do Git aparecem no estado final.
O resumo a seguir inclui as alterações preexistentes nos dados, que
foram verificadas a partir do diretório de trabalho. O resumo do
`git diff` cobre os arquivos rastreados e o `git status` também mostra
os arquivos novos.

### `git status --short`

```text
 M .gitignore
 M Makefile
 M README.md
 M REPRODUCING.md
 M code/00-conferencia_dados.ipynb
 M code/01-calibracao_camera.ipynb
 M code/02-orientacao_exterior_sem_validacao.ipynb
 M code/03-validacao_geometrica.ipynb
 M code/04-validacao_ampliada.ipynb
 M code/08a-ambiente_computacional.ipynb
 M code/08b-modelo_camera_colmap.ipynb
 M code/08g-reconstrucoes_experimentais.ipynb
 M code/08h-filtragem_nuvens.ipynb
 M code/README.md
 M code/photogrammetry_lab/analise_precisao.py
 M code/photogrammetry_lab/build_variables_tex.py
 M code/photogrammetry_lab/filtragem_nuvens.py
 M code/photogrammetry_lab/interface_openmvs.py
 M code/photogrammetry_lab/notebook_display.py
 M code/photogrammetry_lab/paths.py
 M code/photogrammetry_lab/preparacao_imagens.py
 M code/photogrammetry_lab/reconstrucao_densa.py
 M code/photogrammetry_lab/reconstrucao_sfm.py
 M code/photogrammetry_lab/reconstrucao_telhados.py
 M code/photogrammetry_lab/reconstrucoes_experimentais.py
 M code/photogrammetry_lab/revisao_observacoes.py
 M code/photogrammetry_lab/visualizacao_preparacao.py
 M code/photogrammetry_lab/visualizacao_sfm.py
 M data/README.md
 M data/processed/04_validacao_ampliada/configuracao.json
 M data/processed/04_validacao_ampliada/correlacoes_exploratorias.csv
 M data/processed/04_validacao_ampliada/plano_observacoes.csv
 M data/processed/04_validacao_ampliada/projecoes_pontos_verificacao.csv
 M data/processed/04_validacao_ampliada/residuos_ampliados.csv
 M data/processed/04_validacao_ampliada/residuos_diretos_com_posicao.csv
 M data/processed/05_recobrimentos/checagem_geom_pontos.csv
 M data/processed/05_recobrimentos/configuracao.json
 M data/processed/05_recobrimentos/pegadas_wkt.csv
 M data/processed/05_recobrimentos/regiao_comum_zref.wkt
 M data/processed/05_recobrimentos/zona_triagem_com_margem.wkt
 M data/processed/05_recobrimentos/zona_triagem_cotas.wkt
 M data/processed/07_intersecao_fotogrametrica/07b_validation_config.json
 M data/processed/07_intersecao_fotogrametrica/07c_configuration_overlap.csv
 M data/processed/07_intersecao_fotogrametrica/07c_experiment_config.json
 M data/processed/07_intersecao_fotogrametrica/07c_pairwise_image_overlap.csv
 M data/processed/07_intersecao_fotogrametrica/07c_selected_coverage_wkt.csv
 M data/processed/07_intersecao_fotogrametrica/07d_execution_state.json
 M data/processed/07_intersecao_fotogrametrica/07d_reconstruction_config.json
 M data/processed/07_intersecao_fotogrametrica/07d_vertex_solutions.csv
 M data/processed/07_intersecao_fotogrametrica/07e_analysis_config.json
 M data/processed/07_intersecao_fotogrametrica/07e_configuration_precision_metrics.csv
 M data/processed/07_revisao_observacoes/07f_review_config.json
 M data/processed/07_revisao_observacoes/07f_review_history.json
 M data/processed/07_revisao_observacoes/07f_review_state.json
 M data/results/04_validacao_ampliada/resumo_ampliado.csv
 M data/results/04_validacao_ampliada/resumo_por_regiao.csv
 M data/results/05_recobrimentos/pegadas_resumo.csv
 M data/results/05_recobrimentos/sensibilidade_cota.csv
 M data/results/07_intersecao_fotogrametrica/07b_comparison_stage04.csv
 M data/results/07_intersecao_fotogrametrica/07c_configuration_summary.csv
 M data/results/07_intersecao_fotogrametrica/07c_nested_sequences.csv
 M data/results/07_intersecao_fotogrametrica/07c_selected_configurations.csv
 M data/results/07_intersecao_fotogrametrica/07d_processing_summary.csv
 M data/results/07_intersecao_fotogrametrica/07d_selected_configuration_results.csv
 M data/results/07_intersecao_fotogrametrica/07d_summary_by_building.csv
 M data/results/07_intersecao_fotogrametrica/07d_summary_by_image_count.csv
 M data/results/07_intersecao_fotogrametrica/07e_camera_group_precision.csv
 M data/results/07_intersecao_fotogrametrica/07e_leave_one_image_out_summary.csv
 M data/results/07_intersecao_fotogrametrica/07e_nested_sequence_summary.csv
 M data/results/07_intersecao_fotogrametrica/07e_sequence_a_b_matched_summary.csv
 M data/results/07_revisao_observacoes/07f_experimental_readiness.csv
 M data/results/07_revisao_observacoes/07f_round_history.csv
 M paper/README.md
 M tests/README.md
 M tests/test_filtragem_nuvens.py
?? code/photogrammetry_lab/armazenamento.py
?? code/photogrammetry_lab/catalogo_produtos.py
?? code/photogrammetry_lab/proveniencia_armazenamento.py
?? code/photogrammetry_lab/publicacao.py
?? data/processed/07_revisao_observacoes/historical_figures/round_a4f780acb7ee267e/
?? data/processed/07_revisao_observacoes/rounds/round_a4f780acb7ee267e/
?? data/results/README.md
?? diagnostics/
?? tests/test_catalogo_produtos.py
```

### `git diff --stat`

```text
 .gitignore                                         |     9 +
 Makefile                                           |     5 +-
 README.md                                          |    28 +
 REPRODUCING.md                                     |    48 +-
 code/00-conferencia_dados.ipynb                    |    15 +-
 code/01-calibracao_camera.ipynb                    |    13 +-
 code/02-orientacao_exterior_sem_validacao.ipynb    |    15 +-
 code/03-validacao_geometrica.ipynb                 |     7 +-
 code/04-validacao_ampliada.ipynb                   |     9 +-
 code/08a-ambiente_computacional.ipynb              |     7 +-
 code/08b-modelo_camera_colmap.ipynb                |    32 +-
 code/08g-reconstrucoes_experimentais.ipynb         |    29 +-
 code/08h-filtragem_nuvens.ipynb                    |    33 +-
 code/README.md                                     |    95 +
 code/photogrammetry_lab/analise_precisao.py        |    14 +-
 code/photogrammetry_lab/build_variables_tex.py     |   117 +-
 code/photogrammetry_lab/filtragem_nuvens.py        |   216 +-
 code/photogrammetry_lab/interface_openmvs.py       |    72 +-
 code/photogrammetry_lab/notebook_display.py        |    12 +
 code/photogrammetry_lab/paths.py                   |    52 +
 code/photogrammetry_lab/preparacao_imagens.py      |    11 +-
 code/photogrammetry_lab/reconstrucao_densa.py      |    64 +-
 code/photogrammetry_lab/reconstrucao_sfm.py        |    20 +-
 code/photogrammetry_lab/reconstrucao_telhados.py   |     7 +-
 .../reconstrucoes_experimentais.py                 |   103 +-
 code/photogrammetry_lab/revisao_observacoes.py     |     8 +-
 code/photogrammetry_lab/visualizacao_preparacao.py |    73 +-
 code/photogrammetry_lab/visualizacao_sfm.py        |    59 +-
 data/README.md                                     |     5 +
 .../04_validacao_ampliada/configuracao.json        |     2 +-
 .../correlacoes_exploratorias.csv                  |    18 +-
 .../04_validacao_ampliada/plano_observacoes.csv    |    10 +-
 .../projecoes_pontos_verificacao.csv               |    20 +-
 .../04_validacao_ampliada/residuos_ampliados.csv   |    18 +-
 .../residuos_diretos_com_posicao.csv               |     8 +-
 .../05_recobrimentos/checagem_geom_pontos.csv      |    10 +-
 data/processed/05_recobrimentos/configuracao.json  |     6 +-
 data/processed/05_recobrimentos/pegadas_wkt.csv    |     4 +-
 .../05_recobrimentos/regiao_comum_zref.wkt         |     2 +-
 .../05_recobrimentos/zona_triagem_com_margem.wkt   |     2 +-
 .../05_recobrimentos/zona_triagem_cotas.wkt        |     2 +-
 .../07b_validation_config.json                     |    42 +-
 .../07c_configuration_overlap.csv                  |   376 +-
 .../07c_experiment_config.json                     |    74 +-
 .../07c_pairwise_image_overlap.csv                 |    26 +-
 .../07c_selected_coverage_wkt.csv                  |    16 +-
 .../07d_execution_state.json                       |     8 +-
 .../07d_reconstruction_config.json                 |   144 +-
 .../07d_vertex_solutions.csv                       | 19672 +++++++++----------
 .../07e_analysis_config.json                       |   122 +-
 .../07e_configuration_precision_metrics.csv        |   218 +-
 .../07_revisao_observacoes/07f_review_config.json  |   240 +-
 .../07_revisao_observacoes/07f_review_history.json |     2 +-
 .../07_revisao_observacoes/07f_review_state.json   |     6 +-
 .../04_validacao_ampliada/resumo_ampliado.csv      |     4 +-
 .../04_validacao_ampliada/resumo_por_regiao.csv    |     6 +-
 data/results/05_recobrimentos/pegadas_resumo.csv   |     4 +-
 .../05_recobrimentos/sensibilidade_cota.csv        |     8 +-
 .../07b_comparison_stage04.csv                     |     8 +-
 .../07c_configuration_summary.csv                  |   376 +-
 .../07c_nested_sequences.csv                       |    14 +-
 .../07c_selected_configurations.csv                |    16 +-
 .../07d_processing_summary.csv                     |     8 +-
 .../07d_selected_configuration_results.csv         |    20 +-
 .../07d_summary_by_building.csv                    |    20 +-
 .../07d_summary_by_image_count.csv                 |    52 +-
 .../07e_camera_group_precision.csv                 |    38 +-
 .../07e_leave_one_image_out_summary.csv            |    12 +-
 .../07e_nested_sequence_summary.csv                |     8 +-
 .../07e_sequence_a_b_matched_summary.csv           |     6 +-
 .../07f_experimental_readiness.csv                 |    16 +-
 .../07_revisao_observacoes/07f_round_history.csv   |     1 +
 paper/README.md                                    |    12 +-
 tests/README.md                                    |     5 +
 tests/test_filtragem_nuvens.py                     |    10 +
 75 files changed, 11595 insertions(+), 11275 deletions(-)
```

### `tree -L 2 -d data/results`

```text
data/results
├── 03_validacao_pontos
├── 04_validacao_ampliada
├── 05_recobrimentos
├── 06_selecao_edificacoes
├── 07_intersecao_fotogrametrica
├── 07_revisao_observacoes
└── experiments
    ├── C01
    ├── C02
    ├── C03
    ├── C04
    ├── C05
    ├── C06
    ├── C07
    └── C08

16 directories
```

### `tree -L 3 -d diagnostics`

```text
diagnostics
├── 07_revisao_observacoes
│   ├── reviews
│   └── tables
└── 08_sfm
    ├── camera
    │   ├── logs
    │   └── tables
    ├── dense
    │   ├── C01
    │   ├── C02
    │   ├── C03
    │   ├── C04
    │   ├── C05
    │   ├── C06
    │   ├── C07
    │   └── C08
    ├── environment
    │   ├── logs
    │   └── tables
    ├── experiments
    │   ├── figures -> ../../../data/processed/08_sfm/experiments/d3d0afdf732a4400b0f5438c64a10463/figures
    │   ├── publication
    │   └── tables
    ├── filtering
    │   ├── figures
    │   ├── publication
    │   ├── reviews
    │   └── tables
    ├── openmvs
    │   ├── C01
    │   ├── C02
    │   ├── C03
    │   ├── C04
    │   ├── C05
    │   ├── C06
    │   ├── C07
    │   └── C08
    ├── preparation
    │   ├── figures -> ../../../data/processed/08_sfm/preparation/full/fde26bfb468a4b0897dc3ad2a976d02a/figures
    │   └── tables
    └── sparse
        ├── C01
        ├── C02
        ├── C03
        ├── C04
        ├── C05
        ├── C06
        ├── C07
        └── C08

50 directories
```
