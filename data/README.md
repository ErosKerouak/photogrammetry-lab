# Dados do projeto

| Diretório | Conteúdo |
|---|---|
| `data/raw/` | Entradas da disciplina, preservadas com os nomes originais. |
| `data/processed/` | Produtos científicos e intermediários, organizados por etapa, configuração e execução. Inclui estados e históricos das sessões manuais. |
| `data/results/` | Tabelas físicas das primeiras etapas e uma vista derivada dos produtos vigentes. O [catálogo](results/README.md) vincula atalhos a arquivos físicos e suas dependências. |
| `diagnostics/` | Relatórios, imagens de controle, logs, decisões de aprovação e recibos de publicação, descritos no [guia de proveniência](../diagnostics/README.md). |

## Entradas originais

A disciplina forneceu os oito JPEGs `i_264.jpg`, `i_265.jpg`, `i_266.jpg`, `i_356.jpg`, `i_357.jpg`, `i_358.jpg`, `i_574.jpg` e `i_575.jpg`, as imagens de apoio `Apoio.jpg` e `Apoio_35.jpg` e a tabela `Pa_exte_trabalho.txt`. Ao restaurar, coloque os arquivos diretamente em `data/raw/`, com a capitalização indicada. O [inventário 00](processed/00_conferencia_dados/inventario_fotografias.csv) registra dimensões e identificadores. Os POEs usam centros de perspectiva em metros e ângulos em radianos. Os POIs e as coordenadas de P33, P35 e P36 vêm do enunciado e estão codificados em [fotogrametria.py](../code/photogrammetry_lab/fotogrametria.py).

Dos arquivos de `raw/`, o Git inclui a tabela de POEs e o marcador do diretório. Os JPEGs são locais. Confirme as somas SHA-256 registradas nos manifestos que usam as entradas, em particular 08C e 10. Preserve a orientação, o formato e os bytes originais.

## Registros humanos e restauração

- **02–04 e 07B.** `data/processed/02_orientacao_exterior/medidas_pontos_verificacao.csv` e o backup de medições em `data/processed/04_validacao_ampliada/backups/` sustentam a validação e a leitura histórica. Preserve também o plano e as configurações correspondentes.
- **06 e 07F.** Em `data/processed/06_selecao_edificacoes/`, preserve centros, visibilidade, vértices de referência, observações confirmadas, estado do editor e do revisor e histórico. Preserve a revisão em `data/processed/07_revisao_observacoes/` com as sessões, as rodadas, os snapshots e as transações. Consulte as dependências e a [auditoria histórica](../diagnostics/AUDITORIA.md).
- **08–10.** Preserve as decisões vinculadas a nuvens, máscaras, classificação, MDT e ortofotos em `data/processed/` e `diagnostics/`. As medições 10B ficam em `diagnostics/10_ortofotos/check_points/`, vinculadas a cada versão do raster, com eventos e ponteiros.
- **11A–11C.** Preserve `data/processed/11_digitalizacao/review/<versão-11A>/` com `estado_revisao.csv`, `historico_revisao.csv`, `observacoes_controle.csv`, `observacoes_ortofotos.csv`, `manifest.json` e `history/`. A revisão aponta para o manifesto de propostas, as tarefas e a amostra de controle de 11A. A recuperação da sessão completa depende também dos originais, da seleção de vértices e dos ortorrasters compatíveis. O 11C registra uma cópia da revisão usada na consolidação.
- **12C.** As próximas execuções registram o enunciado em `docs/`. Para um manifesto legado, a verificação usa o caminho nele registrado. Se a cópia legada estiver ausente, aceita a cópia em `docs/` somente com o tamanho e o SHA-256 de `request.sources.files`. Os notebooks históricos da etapa 07 têm links no caminho antigo, e suas células Markdown integram a identificação de origem dos produtos. [Enunciado do trabalho prático](../docs/trabalho_pratico_aquisicao_2026.md)

Os identificadores de execução vinculam parâmetros, autoridades de origem e arquivos. Ao restaurar para análise, mantenha os caminhos físicos sob a raiz e os registros `current.json` ou políticas correspondentes. Para consulta em QGIS, cópias físicas autorizadas de camadas individuais podem ser abertas diretamente. A verificação do catálogo exige a clausura de dependências do conjunto selecionado.

## Origem e redistribuição

| Material | Situação documentada |
|---|---|
| Código Python do projeto e notebooks | O projeto declara MIT. O texto e o aviso de titularidade constam em [LICENSE-MIT.txt](../LICENSE-MIT.txt). |
| Template, estilos e dependências externas | Preserve os créditos do CompGeoLab e os avisos nos arquivos de origem. Dependências e componentes de terceiros mantêm seus próprios termos. |
| Documentação própria, texto do artigo e gráficos autorais | O projeto prevê CC BY 4.0 para materiais autorais abrangidos. O [texto da licença](../LICENSE-CC-BY.txt) acompanha o repositório. Confirme o escopo na distribuição final. |
| Fotografias, POIs, POEs, pontos de verificação, enunciado e referências | Materiais fornecidos pela disciplina ou obtidos de terceiros. A autorização de redistribuição permanece por confirmar, inclusive para os POEs já rastreados. |
| Ortofotos, recortes, texturas e outros derivados | Avalie a presença de pixels ou elementos de terceiros e registre o escopo autorizado por produto. Tabelas, vetores e gráficos analíticos também exigem identificação de origem e licença aplicável. |

A CC BY 4.0 se aplica ao material identificado pelo titular e aos direitos que ele pode licenciar. [Texto legal da Creative Commons](https://creativecommons.org/licenses/by/4.0/legalcode)

A transcrição do enunciado e sua imagem de referenciais são materiais da disciplina. A cópia examinada e as fontes públicas consultadas não documentam licença ou autorização para redistribuí-las. Confirme essa permissão com os titulares antes da inclusão em uma revisão pública. [Lei nº 9.610/1998, art. 29](https://www.planalto.gov.br/ccivil_03/leis/l9610.htm#art29)
