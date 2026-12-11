# Diagnósticos e proveniência

Os diagnósticos preservam evidências técnicas, registros de revisão e a preparação do artigo. Cada etapa associa os relatórios a uma execução ou decisão identificada. `data/processed/` mantém produtos e insumos físicos. O [catálogo](../data/results/README.md) resolve as autoridades vigentes e guarda localizações de diagnósticos por configuração. As notas da [reorganização anterior](AUDITORIA.md) documentam o histórico da migração.

| Registro | O que verifica |
|---|---|
| Manifesto | ID, configuração, arquivos e fontes. Tamanho e SHA-256 ajudam a verificar integridade. |
| Ponteiro ou política vigente | Seleção de uma execução e compatibilidade com suas dependências. |
| Sessão, decisão e transação | Quem interveio no procedimento, qual foi a decisão e que estado foi aplicado. A 07F conserva antes e depois, e a 11B conserva eventos distintos de controle e digitalização assistida. |
| Relatório e evidência | Métricas, níveis de suporte, artefatos geométricos e limitações. A interpretação científica usa a amostra e o procedimento registrados. |
| Recibo de publicação | Associação entre os produtos editoriais físicos, o relatório de origem e o estado de aprovação. |

Use os manifestos e os registros de revisão em conjunto. A verificação de um hash atesta a integridade dos bytes comparados. A validade científica depende das entradas, da metodologia, dos diagnósticos e da avaliação das limitações.

## Localização por etapa

| Caminho local | Evidências |
|---|---|
| `diagnostics/07_revisao_observacoes/` | Atalhos aos diagnósticos e figuras de revisão. Sessões, rodadas, snapshots e transações físicas estão em `data/processed/07_revisao_observacoes/`. |
| `diagnostics/08_sfm/` | Auditoria 08A, compatibilização, cobertura, exportações, nuvens, recursos, pilotos e decisões. Os logs antigos incluem caminhos de executáveis e workspaces da execução original. |
| `diagnostics/09_mdt/` | Perfis, sementes auxiliares, revisões de classificação e interpolação, validação espacial, suporte, pontos de verificação e aprovação dos MDTs. |
| `diagnostics/10_ortofotos/` | Comparação de pilotos, cobertura, radiometria de origem, costuras, aprovação de produção e medições 10B em `check_points/`. |
| `diagnostics/11_digitalizacao/` | Diagnóstico de propostas, consolidação e revisão da amostra de controle. Preserve os relatórios de feições ambíguas vinculados ao 12C. |
| `diagnostics/12_comparacao/` | Relatórios 12A, 12B e 12C, inventário para a redação, figuras, macros e recibos. |

## Síntese e publicação 12C

1. Consulte `data/processed/12_comparacao/synthesis/current.json` para identificar o manifesto científico vigente.
2. Leia `diagnostics/12_comparacao/synthesis/publication/current/published.json`. `origin.path` indica o manifesto do relatório publicado. Nesse relatório, confira que `request.synthesis` aponta para o mesmo manifesto vigente e registra seu hash.
3. Abra `relatorio.md`, `inventario_editorial.csv` e `referencias_manuscrito.csv` na pasta do relatório. O relatório resume as evidências e remete às tabelas de versão correspondente.
4. Compare `files` no recibo com as figuras e o fragmento em `paper/`. `paper/variables_all.tex` deve corresponder à consolidação das macros individuais.

A síntese registra `scientific_processing_completed` e `inputs_ready_for_13` no manifesto. O publicador deriva `article_products_published` e `latex_macros_verified` a partir do recibo, dos arquivos físicos e do consolidado. Consulte a [compilação](../paper/README.md) para a clausura editorial.

A geração dos relatórios e a publicação ocorrem nas etapas que os produzem. O publicador e o catálogo usam diários recuperáveis. Em caso de interrupção, consulte o estado do respectivo diário antes de executar `python -m photogrammetry_lab.publicacao recover` ou uma nova atualização do catálogo. A recuperação pode escrever arquivos. Arquivos históricos com caminhos absolutos mantêm o registro da execução original. As compatibilidades conhecidas para a reorganização são verificadas em `proveniencia_armazenamento.py`.
