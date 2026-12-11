# Fontes e compilação do artigo

O alvo editorial é `article.tex`. A versão em desenvolvimento produz uma prova de diagramação com o texto demonstrativo do template. A redação do trabalho, a seleção de figuras e os metadados definitivos pertencem à etapa 13.

| Arquivo | Função |
|---|---|
| `article.tex` e `article-style.sty` | Entrada editorial em A4, duas colunas, com controle de idioma e de resumos. O estilo agrega `natbibspacing.sty` e `orcidlink.sty`. |
| `information.tex`, `abstract.tex`, `content.tex` | Metadados, resumo principal e corpo compartilhado. |
| `abstract-plain.tex` | Resumo de linguagem acessível, carregado nas variantes que o solicitam. |
| `references.bib` e `apalike-doi.bst` | Base bibliográfica e estilo de citações da entrada editorial. |
| `variables_all.tex` | Consolidação automática incluída por `article.tex`. |
| `variables/` e `figures/` | Fragmentos-LaTeX individuais e figuras físicas publicados pelas etapas científicas. |
| `preprint.tex`, `manuscript.tex` e `cover-letter.tex` | Variantes herdadas. A compilação de `article.tex` tem seu próprio alvo. O Makefile mantém alvos auxiliares do template. |
| `article-demo.tex` e `demo/` | Entrada e material da demonstração de layout. Seus arquivos têm dependências próprias. |

## Compilação

Com Make e Tectonic no `PATH`, execute na raiz de `photogrammetry-lab/`.

```bash
make article
```

O Makefile chama `tectonic -X compile paper/article.tex` e gera `paper/article.pdf`. O Tectonic pode precisar baixar seu bundle na primeira execução. No caso de um diário pendente em `paper/.publication-update/`, o alvo solicita a recuperação com o pacote Python antes da compilação.

A prova atual lê `article.tex`, `article-style.sty`, `information.tex`, `abstract.tex`, `content.tex`, `references.bib`, `apalike-doi.bst`, `natbibspacing.sty`, `orcidlink.sty` e `variables_all.tex`, além do bundle TeX. O consolidado pode acompanhar as fontes no Git e é suficiente para suprir as macros na compilação. O alvo `make clean` remove somente os auxiliares LaTeX enumerados no Makefile, preservando PDFs, figuras e macros.

Para refazer a verificação após a redação, compile em uma cópia com os arquivos restaurados e gere a lista de dependências efetivamente lidas.

```bash
tectonic -X compile --keep-logs --keep-intermediates \
  --makefile-rules /tmp/photogrammetry-article-deps.mk paper/article.tex
```

Compare a lista com o [inventário editorial](../diagnostics/README.md#síntese-e-publicação-12c) do manuscrito, incluindo inclusões indiretas, caminhos montados por macros, imagens chamadas por estilos, bibliografia e arquivos de resumos. Faça uma nova compilação só com o conjunto destinado à distribuição. Verifique erros, referências e citações indefinidas, avisos e figura por figura no PDF. A entrada LaTeX usa PDFs vetoriais quando a figura existente é vetorial. Preserve os PNGs originais para consulta e os PDFs usados para impressão.

## Macros e publicação

Durante os notebooks, `latex_utils.py` exporta os valores com as unidades e o arredondamento definidos na etapa. O publicador copia os fragmentos e figuras dos relatórios aprovados. `build_variables_tex.consolidated_tex` concatena os fragmentos em ordem determinística e verifica redefinições. O diário de publicação associa o recibo e a origem aos arquivos físicos. Se o consolidado estiver ausente, `make article` usa o gerador quando encontra fragmentos em `paper/variables/`. Use o conjunto completo da mesma versão. Para atualizar explicitamente um consolidado existente, execute da raiz com o ambiente principal ativo.

```bash
python -m photogrammetry_lab.build_variables_tex
```

A regra `make paper/variables.tex` corresponde ao nome legado. O alvo editorial lê `variables_all.tex`. Gere e compare cópias em uma área de trabalho isolada ao fazer verificações de integridade. Atualize macros por meio da etapa e da publicação que as originaram.

## Fontes para a etapa 13

No relatório vigente 12C, abra `inventario_editorial.csv` para filtros de seção, prioridade, estado e uso ativo. Consulte `referencias_manuscrito.csv` para os vínculos já detectados. O arquivo `atendimento_enunciado.csv` registra os requisitos e `matriz_evidencias.csv` vincula as afirmações às amostras. O [guia de resultados](../data/results/README.md#síntese-12c) identifica as tabelas.

| Argumento | Evidência editorial recomendada pelo 12C |
|---|---|
| Geometria e precisão das interseções | `sintese_intersecao.csv` e `12c-intersecoes.pdf` |
| Discrepância e forma | `sintese_comparacao_planimetrica.csv`, `decomposicao_hierarquica.csv`, `sintese_contornos.csv`, `12c-comparacao.pdf`, `12c-decomposicao.pdf` e `12a-sobreposicao.pdf` |
| Predição do deslocamento de relevo | `sintese_deslocamento_relevo.csv`, `disponibilidade_modelagem.csv` e `12b-emqs.pdf`. As costuras E01 e o terreno sob E04 têm figuras complementares. |
| Controle, sensibilidade e avaliação externa | Tabelas de sensibilidade e `verificacao_independente.csv`. Figuras `12c-controle.pdf`, `12c-sensibilidade-edificacoes.pdf` e `12c-verificacao.pdf`. |

O README usa uma cópia do PNG analítico `12a-sobreposicao.png`, que contém pontos do gráfico e legenda sem pixels das imagens aéreas. A escolha final de figuras do artigo depende da redação e das permissões dos produtos que incorporam imagens. Os conjuntos auxiliares de layout permanecem documentados em `article-demo.tex` e no diretório `demo/`.

A edição preserva os créditos do [CompGeoLab Paper Template](https://github.com/compgeolab/paper-template) e os avisos nos estilos de terceiros. O desenho editorial consultou, entre outros, [Wu et al.](https://doi.org/10.1093/gji/ggae220) para a hierarquia da abertura e [Stanley e Laefer](https://par.nsf.gov/servlets/purl/10293986) para resumos e palavras-chave.
