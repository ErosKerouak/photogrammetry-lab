# Fontes e compilação do artigo

`article.tex` é a entrada oficial de *Interseção Fotogramétrica e Ortofotos Convencionais na Restituição de Bordas de Telhados*. O artigo usa papel A4, Resumo e Abstract em blocos consecutivos de largura integral e corpo em duas colunas. A versão de entrega inclui 19 figuras.

| Arquivo | Função |
|---|---|
| `article.tex` | Entrada oficial. Reúne a abertura, as seções e a bibliografia. |
| `article-style.sty` | Apresentação, idiomas e abertura bilíngue. O estilo agrega `natbibspacing.sty` e `orcidlink.sty`. |
| `information.tex` | Título, autoria, afiliação, palavras-chave, Keywords e endereço do repositório. |
| `00-abstract.tex` e `00-abstract-en.tex` | Resumo e Abstract. |
| `01-introduction.tex`, `02-methods.tex`, `03-data.tex` e `04-results.tex` | Introdução, Métodos, Dados e Resultados. |
| `05-discussion.tex`, `06-conclusions.tex`, `07-acknowledgements.tex` e `08-data_availability.tex` | Discussão, Conclusões, Agradecimentos e Disponibilidade de dados e códigos. |
| `references.bib` e `apalike-doi.bst` | Base bibliográfica e estilo de citações da entrada editorial. |
| `variables_all.tex` | Consolidação versionada das macros numéricas usada na compilação. |
| `figures/` | Arquivos gráficos físicos, incluindo os PDFs efetivamente incluídos no artigo. |
| `variables/` | Fragmentos LaTeX individuais produzidos nas etapas científicas. |

`article-demo.tex` e `demo/` documentam a demonstração do layout. `abstract.tex`, `abstract-plain.tex` e `content.tex` pertencem ao material legado do template e às variantes auxiliares `preprint.tex`, `manuscript.tex` e `cover-letter.tex`. A compilação do manuscrito oficial parte do alvo `article`.

## Compilação

Com Tectonic no `PATH`, execute na raiz de `photogrammetry-lab/`.

```bash
tectonic -X compile paper/article.tex
```

A saída é `paper/article.pdf`. O Tectonic pode precisar do bundle TeX na primeira execução. `make article` chama o mesmo compilador e, quando há um diário pendente em `paper/.publication-update/`, solicita a recuperação da publicação local antes de compilar.

Use as fontes e o consolidado `variables_all.tex` da mesma revisão. Restaure também os 19 PDFs incluídos a partir de `figures/`, que são arquivos locais ignorados pelo Git. Com esses insumos e o bundle TeX disponíveis, a compilação editorial prescinde do processamento fotogramétrico. O alvo `make clean` remove somente os auxiliares LaTeX enumerados no Makefile, preservando PDFs, figuras e macros.

Para registrar os insumos efetivamente lidos e preservar os auxiliares de conferência, use o comando a seguir.

```bash
tectonic -X compile --keep-logs --keep-intermediates \
  --makefile-rules /tmp/photogrammetry-article-deps.mk paper/article.tex
```

Use a lista para conferir inclusões indiretas, figuras, bibliografia e arquivos de resumos. Confira o log, as remissões, as citações e a apresentação do PDF página a página. Os [manifestos da etapa 13](../data/results/README.md#figuras-do-artigo) registram a origem das figuras preparadas para o artigo.

## Macros e publicação

Durante os notebooks, `latex_utils.py` exporta os valores com as unidades e o arredondamento definidos na etapa. O publicador copia os fragmentos e figuras dos relatórios aprovados. `build_variables_tex.consolidated_tex` concatena os fragmentos em ordem determinística e verifica redefinições. O diário de publicação associa o recibo e a origem aos arquivos físicos. Se o consolidado estiver ausente, `make article` usa o gerador quando encontra fragmentos em `paper/variables/`. Use o conjunto completo da mesma versão. Para atualizar explicitamente um consolidado existente, execute da raiz com o ambiente principal ativo.

```bash
python -m photogrammetry_lab.build_variables_tex
```

A regra `make paper/variables.tex` corresponde ao nome legado. O alvo editorial lê `variables_all.tex`. Gere e compare cópias em uma área de trabalho isolada ao fazer verificações de integridade. Atualize macros por meio da etapa e da publicação que as originaram.

## Rastreabilidade editorial

Os inventários e as matrizes da etapa 12C documentam o estado do projeto na data daquela execução. A indicação de redação pendente em `atendimento_enunciado.csv` corresponde a esse momento. `matriz_evidencias.csv` vincula as afirmações às amostras, e o [guia de resultados](../data/results/README.md#síntese-12c) identifica as tabelas. Para localizar as saídas individuais 07D e 07E, consulte o [nível de consulta do guia de reprodução](../REPRODUCING.md#nível-1--consultar-os-resultados).

| Argumento | Evidência editorial recomendada pelo 12C |
|---|---|
| Geometria e precisão das interseções | `sintese_intersecao.csv` e `12c-intersecoes.pdf` |
| Discrepância e forma | `sintese_comparacao_planimetrica.csv`, `decomposicao_hierarquica.csv`, `sintese_contornos.csv`, `12c-comparacao.pdf`, `12c-decomposicao.pdf` e `12a-sobreposicao.pdf` |
| Predição do deslocamento de relevo | `sintese_deslocamento_relevo.csv`, `disponibilidade_modelagem.csv` e `12b-emqs.pdf`. As costuras E01 e o terreno sob E04 têm figuras complementares. |
| Controle, sensibilidade e avaliação externa | Tabelas de sensibilidade e `verificacao_independente.csv`. Figuras `12c-controle.pdf`, `12c-sensibilidade-edificacoes.pdf` e `12c-verificacao.pdf`. |

O README do repositório usa uma cópia do PNG analítico `12a-sobreposicao.png`, com pontos do gráfico e legenda. A distribuição de figuras que incorporam imagens aéreas segue as [condições de uso e redistribuição](../data/README.md#origem-e-redistribuição).

A edição preserva os créditos do [CompGeoLab Paper Template](https://github.com/compgeolab/paper-template) e os avisos nos estilos de terceiros. O desenho editorial consultou, entre outros, [Wu et al.](https://doi.org/10.1093/gji/ggae220) para a hierarquia da abertura e [Stanley e Laefer](https://par.nsf.gov/servlets/purl/10293986) para resumos e palavras-chave.
