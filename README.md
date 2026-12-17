# Extração de bordas de telhados por fotogrametria

**Eros Kerouak C. Pereira · CGEO7004 — Aquisição de Dados Espaciais · PPGCG/UFPR · 2026**

Trabalho prático do Programa de Pós-Graduação em Ciências Geodésicas da Universidade Federal do Paraná. O estudo compara a interseção fotogramétrica de dois a oito raios com a digitalização de bordas de telhados em ortofotos convencionais produzidas com MDTs de reconstruções SfM/MVS de duas a seis fotografias.

O recobrimento, a composição das fotos e a geometria das visadas variam entre configurações. Quando a ortorretificação usa o terreno como superfície de referência, o raio que passa pelo telhado pode interceptar o MDT em outra posição planimétrica. O estudo mede essas discrepâncias e avalia quanto da forma dos contornos se preserva.

![IoU original e IoU após remover a translação média, por edificação](docs/12a-sobreposicao.png)

*Sobreposição dos 40 contornos da estratégia B, antes e após a translação diagnóstica. IoU é a razão entre a área de interseção e a área de união.*

## Fluxo e resultados

A preparação dos dados, a calibração e a verificação das orientações antecedem a medição dos vértices. O primeiro ramo ajusta as interseções. O segundo triangula com poses fixas, reconstrói as nuvens densas, classifica o terreno, interpola os MDTs, produz as ortofotos e consolida a digitalização assistida. Os dois ramos convergem na comparação planimétrica, na modelagem do deslocamento de relevo e na síntese científica. O processamento usa Python, NumPy, SciPy, Pandas, OpenCV, PyCOLMAP, OpenMVS e PDAL.

- **Interseção.** 247 configurações de fotografias e 9.836 soluções válidas para 42 vértices ativos. Desses vértices, 39 têm referência ajustada de oito raios.
- **Ortofotos.** oito configurações renderam cerca de 90,3 milhões de pontos densos, oito MDTs e oito ortofotos convencionais. A digitalização de cinco edificações totalizou 336 vértices e 40 contornos.
- **Posição e forma.** o EMQ planimétrico da estratégia A foi 1,579 m em 312 pares. Nos 40 contornos completos da estratégia B, as translações individuais responderam por 83,62% do MSE e a IoU mediana passou de 77,99% para 92,30% após a translação diagnóstica.
- **Deslocamento de relevo.** nos 304 pares modelados da estratégia A, o EMQ observado foi 1,586 m e o residual, 0,308 m. A redução de 96,23% do MSE descreve concordância geométrica condicionada às entradas e à disponibilidade da modelagem. O compartilhamento de observações limita a independência da avaliação. As 981 comparações válidas das três estratégias reutilizam vértices, imagens e referências.

Os resultados, as definições das amostras e a verificação externa estão no [guia de resultados](data/results/README.md) e nas [limitações](docs/LIMITATIONS.md).

## Instalação

```bash
git clone https://github.com/ErosKerouak/photogrammetry-lab.git
cd photogrammetry-lab
conda env create -f environment.yml
conda activate photogrammetry
python -m pip install -e . --no-deps
```

O [guia de reprodução](REPRODUCING.md) cobre a consulta, a compilação LaTeX e a execução científica. Os [ambientes auxiliares](docs/ENVIRONMENTS.md) são necessários para as etapas que chamam PyCOLMAP, OpenMVS ou PDAL.

## Repositório

```text
photogrammetry-lab/
├── code/          Notebooks e pacote Python
├── data/          Entradas, produtos físicos e catálogo
├── diagnostics/   Relatórios, evidências e recibos de publicação
├── docs/          Fluxo, metodologia, ambientes e limitações
├── envs/          Ambientes Conda auxiliares
├── paper/         Fontes LaTeX e área de publicação
└── tests/         Testes automatizados
```

- [Fluxo de processamento](docs/WORKFLOW.md) e [índice dos notebooks](code/README.md)
- [Metodologia](docs/METHODOLOGY.md) e [organização dos dados](data/README.md)
- [Catálogo de resultados](data/results/README.md) e [proveniência](diagnostics/README.md)
- [Compilação do artigo](paper/README.md), [testes](tests/README.md) e [citação do software](CITATION.cff)

O Git contém código, notebooks, configurações e parte dos dados e resultados até a etapa 07F. A restauração do catálogo completo, a consulta dos produtos 08–12C e a compilação editorial dependem de arquivos locais ou de distribuição suplementar. O pacote suplementar ainda está em preparação.

## Artigo e licenças

O processamento científico encerrou-se na etapa 12C. A etapa 13 preparou figuras para o manuscrito *Interseção Fotogramétrica e Ortofotos Convencionais na Restituição de Bordas de Telhados*. A entrada oficial é `paper/article.tex`. O [guia do artigo](paper/README.md) identifica as fontes, a abertura bilíngue e os insumos locais das 19 figuras.

O projeto declara MIT para o código Python e registra CC BY 4.0 como licença prevista para materiais autorais do artigo. A publicação de dados fornecidos, imagens e produtos que os incorporam depende da confirmação do escopo de redistribuição. Consulte as [licenças e a origem dos materiais](data/README.md#origem-e-redistribuição).

A estrutura editorial deriva do [CompGeoLab Paper Template](https://github.com/compgeolab/paper-template). Os avisos e créditos dos componentes LaTeX acompanham seus respectivos arquivos.
