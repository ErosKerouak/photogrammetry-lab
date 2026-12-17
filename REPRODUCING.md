# Reprodução dos resultados

Comece na raiz de `photogrammetry-lab/`. Escolha o nível de acordo com os produtos disponíveis. O [guia de dados](data/README.md) identifica o conteúdo fornecido pelo Git e os arquivos que precisam ser restaurados.

## Nível 1 — Consultar os resultados

- Consulte as tabelas rastreadas de 03–07F em `data/results/`. O [guia de resultados](data/results/README.md) localiza as interseções, a síntese 12C, os relatórios e as tabelas de sensibilidade.
- Com o acervo restaurado, consulte a configuração `C01` a `C08` no catálogo. Use `validate` para verificar a consistência da seleção, os atalhos e os manifestos. Em uma distribuição destinada apenas à leitura, abra diretamente os CSVs e GeoPackages físicos fornecidos.
- No QGIS, abra `digitalizacao_ortofotos.gpkg`, `comparacao_metodos.gpkg` ou `deslocamento_relevo.gpkg` pelos nomes indicados no [catálogo](data/results/README.md). Use o referencial cartesiano local em metros e mantenha as camadas na mesma base local.
- Localize a publicação vigente da síntese e seu `relatorio.md` pelo [guia de diagnósticos](diagnostics/README.md#síntese-e-publicação-12c). As figuras publicadas para a redação ficam em `paper/figures/`.

```bash
python -m photogrammetry_lab.catalogo_produtos inspect --experiment C01
python -m photogrammetry_lab.catalogo_produtos validate
```

## Nível 2 — Compilar o artigo

Ative `photogrammetry` ou disponibilize `make` e `tectonic` em `PATH`. A primeira execução do Tectonic pode precisar do bundle TeX. Use o `paper/variables_all.tex` correspondente à revisão do manuscrito. Se ele estiver ausente, o Makefile pode gerá-lo com o conjunto completo de fragmentos. A prova atual usa o consolidado e tem zero figuras ativas. O [guia LaTeX](paper/README.md) indica os arquivos da prova e o procedimento para levantar as dependências após a redação.

```bash
make article
```

O alvo gera `paper/article.pdf`. Leia os avisos do compilador e confirme referências, citações, macros e figuras. Para registrar os insumos efetivamente lidos, use os comandos de verificação do [guia LaTeX](paper/README.md#compilação). Com os insumos editoriais restaurados e a publicação em estado estável, essa compilação prescinde de notebooks, produtos geométricos e ambientes auxiliares.

## Nível 3 — Reproduzir o processamento científico

1. **Ambientes e dados.** Instale o pacote editável no ambiente principal e crie os auxiliares que correspondem às etapas desejadas. Restaure entradas autorizadas em `data/raw/`, registros humanos, manifestos de origem e produtos com seus caminhos físicos. Para a 12C, use a cópia exata do [enunciado em `docs/`](docs/trabalho_pratico_aquisicao_2026.md). Siga a [configuração dos ambientes](docs/ENVIRONMENTS.md) e o [guia de dados](data/README.md).
2. **Escolha do ponto de partida.** Para reproduzir análises a partir das observações consolidadas, preserve 06/07F e 10B/11B e restaure as dependências do ponto de partida. Para reconstruir desde os dados originais, confira 00–05, restaure ou adquira as observações 06 e siga as dependências de 07 a 12C. A aquisição desde o início requer as sessões manuais e as aprovações listadas no [fluxo](docs/WORKFLOW.md).
3. **Verificação e reutilização.** Compare as versões dos manifestos com as dependências da etapa. Prefira os modos de consulta ou planejamento oferecidos pelos notebooks. Onde houver `RERUN`, mantenha `False` para reusar uma execução verificável. Após restaurar os produtos, execute `refresh` para reconstruir a vista derivada do catálogo e `validate` para conferi-la. `refresh` escreve atalhos e arquivos de inventário.
4. **Execução.** Abra o JupyterLab ou use o VS Code com o kernel `photogrammetry`. Execute o [fluxo por dependência](docs/WORKFLOW.md), revendo a célula de configuração antes de disparar cada modo de produção. Os cadernos 06, 08 e 09 sem letra são índices. Os modos interativos e os portões de aprovação requerem o pesquisador.
5. **Síntese e publicação.** A sequência 11C → 12A → 12B → 12C usa as observações consolidadas e as versões aprovadas do terreno e dos mosaicos. Na 12C, confira a auditoria individual, as versões e a prontidão. Os notebooks geram relatórios, figuras e fragmentos. Após conferir as aprovações, use a publicação da própria etapa para materializar seus arquivos em `paper/` e atualizar `variables_all.tex`. Consulte os [recibos e manifestos](diagnostics/README.md).
6. **Testes.** Execute a [suíte automatizada](tests/README.md) no ambiente principal. Ela verifica contratos de persistência, geometria e integrações pequenas. A reexecução integral do processamento em outra máquina permanece por demonstrar.

Ao recuperar o catálogo a partir de uma árvore sem `catalog.json`, a primeira execução de `refresh` materializa a seleção de base. A segunda permite incorporar a síntese 12C, que verifica essa seleção a partir do próprio catálogo. Os comandos abaixo mostram o caso de recuperação do zero.

```bash
conda activate photogrammetry
python -m pip install -e . --no-deps
python -m photogrammetry_lab.catalogo_produtos refresh
python -m photogrammetry_lab.catalogo_produtos refresh
python -m photogrammetry_lab.catalogo_produtos validate
python -m unittest discover -s tests -v
```

Uma nova sessão de medição pode gerar coordenadas subpixel diferentes, mudar correspondências ou resolver ambiguidades de outro modo. Para reproduzir numericamente a análise em sua amostra de origem, restaure as medições, as decisões e os históricos persistidos. Para consultar uma execução histórica, use a revisão compatível do código e as autoridades apontadas no manifesto.

## Reproduzir as figuras do artigo

No ambiente `photogrammetry` existente, execute o [notebook 13](code/13-figuras_artigo.ipynb) a partir da raiz ou de `code/`. Por padrão, `GERAR_NOVAS_RESULTADOS` e `GERAR_REVISOES_RESULTADOS` estão habilitados e `GERAR_DADOS` está desabilitado. Use `SOMENTE_RESULTADOS = ("distortion-fields",)` para selecionar um identificador curto, ou a tupla vazia para gerar todos os produtos dos grupos habilitados. Consulte `NEW_RESULTS` e `REVISED_RESULTS` para os identificadores. As figuras que necessitarem de entradas ausentes ou incompatíveis aparecerão na tabela de avisos.

Para gerar Dados, habilite `GERAR_DADOS` e selecione o mapa e os recortes com `GERAR_BLOCO` e `GERAR_TELHADOS`. O mapa usa `eop_conferidos.csv` da etapa 00, `pegadas_wkt.csv`, `regiao_comum_zref.wkt`, `zona_triagem_com_margem.wkt` e a configuração da etapa 05, além das coordenadas em `fotogrametria.CHECK_POINTS`. Ambos os produtos usam a seleção consolidada da etapa 06. Os recortes usam também `vertices_referencia.csv` e a cópia local de `data/raw/i_357.jpg`.

Para Resultados, restaure os rastros da calibração 01, a triagem 05, as tabelas 07C–E e 12A–C e os rasters e máscaras vigentes de 09C e 10, com seus manifestos e catálogo. A figura de nuvens também requer o manifesto e as tabelas do lote 08G que originou a figura do artigo e as três subamostras `preview.npy` verificadas por seus `stage.json`. A execução depende desses produtos locais. As demais figuras são geradas quando suas próprias entradas estão disponíveis.

O comando a seguir executa o notebook em um kernel limpo a partir da raiz do repositório.

```bash
conda activate photogrammetry
jupyter nbconvert --to notebook --execute --output-dir="$(mktemp -d)" code/13-figuras_artigo.ipynb
```

Os pares `13-data-photogrammetric-block`, `13-data-selected-roofs` e `13-results-*` são exportados em PDF e PNG. Com `PUBLICAR = True`, as figuras também são copiadas para `paper/figures/`. A distribuição dos recortes e mosaicos segue as condições de uso dos dados. [Manifestos e recibos](data/results/README.md#figuras-do-artigo), [condições de uso](data/README.md#origem-e-redistribuição).
