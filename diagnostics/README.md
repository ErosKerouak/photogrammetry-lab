# Diagnósticos e preparação do artigo

Consulte `08_sfm/experiments/figures/` para a comparação das reconstruções
e `08_sfm/filtering/figures/summary/` para o resumo da filtragem.
`08_sfm/filtering/figures/C01/` contém a revisão espacial da C01.
`08_sfm/filtering/reviews/C01.json` leva à decisão humana correspondente.
As subpastas `sparse/`, `openmvs/` e `dense/` organizam figuras, tabelas e
logs por configuração. A 07F expõe a fila, as tabelas de controle e os
registros vigentes em `07_revisao_observacoes/`.

```bash
python -m photogrammetry_lab.catalogo_produtos inspect --experiment C01
tree -L 3 diagnostics
```

Os atalhos gerados pelo catálogo dão acesso aos diagnósticos legados.
Os registros de revisão, transações e repetições permanecem no acervo
documentado na [auditoria](AUDITORIA.md).

## Novas execuções

A auditoria 08A grava em `08_sfm/environment/audit/`. A 08B grava
diagnósticos em `08_sfm/camera/runs/` e registra os modelos e as orientações
em `data/processed/`. As consolidações 08G e os relatórios e revisões de
filtragem 08H têm subdiretórios próprios em `diagnostics/08_sfm/`.
Figuras e macros das demais execuções SfM são geradas em `diagnostics/`.
Os workspaces que exigem entradas regulares em seus manifestos conservam
os nomes legados com hardlinks no mesmo sistema de arquivos.

Os logs e tabelas que integram a verificação de um workspace permanecem
junto da execução. A interface oferece atalhos para consulta enquanto o
workspace mantém as relações entre programas externos, manifestos e dados.

## Publicação

A preparação em `diagnostics/08_sfm/<etapa>/publication/` referencia os
arquivos candidatos e registra seus tamanhos, hashes e manifesto de origem.
O fluxo de cada etapa aplica as verificações técnicas e as decisões
humanas cabíveis. Os notebooks que oferecem `PUBLISH_ARTICLE` usam essa
opção para promover o conjunto elegível.

O publicador copia os originais para `paper/figures/` e os arquivos
individuais para `paper/variables/`. Ele confere colisões de nomes,
consolida as macros em ordem determinística e grava o recibo de
publicação. As aprovações da 08F, 08G e 08H continuam vinculadas aos
produtos inspecionados. As etapas 08B a 08E aplicam as verificações
técnicas e as condições de elegibilidade de cada etapa.

Os arquivos do conjunto anterior ficam protegidos por um diário durante
a substituição. Em caso de interrupção, o próximo publicador ou
`make article` recupera a atualização pendente. A recuperação também
pode ser acionada com `python -m photogrammetry_lab.publicacao recover`.
Os arquivos publicados permitem compilar uma cópia de `paper/` com Tectonic.
