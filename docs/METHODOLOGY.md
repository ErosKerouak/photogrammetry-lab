# Metodologia

## Referenciais e modelo de câmera

O terreno usa um referencial cartesiano local. Posições e diferenças no terreno usam metros, rotações exteriores usam radianos e a calibração métrica usa milímetros. A câmera Phase One tem sensor de 53,40 mm × 40,00 mm, 11.608 × 8.708 pixels, passo nominal de 0,0046 mm, distância focal calibrada de 50,000 mm e ponto principal `(-0,208; 0,046) mm`. Para uma coluna `c`, linha `r`, largura `W`, altura `H` e passo `p`, `pixel_to_mm` aplica as duas expressões abaixo.

```text
x = p [c − (W − 1)/2]
y = p [(H − 1)/2 − r]
```

O centro do pixel superior esquerdo é `(0, 0)` na imagem do projeto. O eixo métrico y cresce para cima. A correção de Brown calcula as parcelas radial simétrica e descentrada sobre as **coordenadas observadas** deslocadas do ponto principal. A função `undistort_mm` aplica `ideal = observado − Δ(observado)`. A projeção para a imagem observada resolve a relação inversa iterativamente em `distort_mm`. O código usa K1 = −0,15596010 × 10⁻⁴ mm⁻², K2 = 0,40695434 × 10⁻⁸ mm⁻⁴, K3 = 0, P1 = 0,29926884 × 10⁻⁵ mm⁻² e P2 = −0,70262407 × 10⁻⁶ mm⁻². Afinidade e refração ficam fora da parametrização adotada.

Em `fotogrametria.rotation_matrix`, a convenção de aula aplica `M = R(kappa) R(phi) R(omega)` com os sinais de seno implementados em `rotation_z`, `rotation_y` e `rotation_x`. Para centro de perspectiva `C` e ponto `P`, o caso oficial usa `q = M(P − C)`. As colinearidades ideais dão `x = x₀ − f qₓ/q𝓏` e `y = y₀ − f qᵧ/q𝓏`. A câmera fotogramétrica vê à frente com `q𝓏 < 0`. Na inversão do raio, aplica-se `Mᵀ` ao vetor de câmera `(x − x₀, y − y₀, −f)` e normaliza-se. As orientações exteriores (POEs) fornecidas são fixas, com variâncias nulas no modelo. Consulte o [código de geometria](../code/photogrammetry_lab/fotogrametria.py).

## Ajustamento e delineamento

A interseção linear minimiza as distâncias ortogonais aos raios e inicializa o ajustamento. O ajuste usa as coordenadas observadas em pixels e resíduos `observado − projetado` com a projeção de Brown. A precisão nominal de 0,5 pixel define os pesos. As covariâncias formais decorrem do jacobiano e do sistema normal. As tabelas distinguem precisões a priori e a posteriori, variância de referência, resíduos, condição geométrica e testes do modelo estocástico. A disponibilidade efetiva das observações e a convergência definem o inventário de soluções. A rejeição no teste global é registrada como diagnóstico em soluções geometricamente válidas.

A 07C planeja combinações de dois a oito raios com recobrimento, composição e geometria explícitos. C01–C08 são as composições compartilhadas com o ramo SfM/MVS. As comparações incluem sequências aninhadas, composições com o mesmo número de fotos e a referência fixa de oito raios para vértices que a possuem. Os pontos de verificação reservados permitem avaliação externa no domínio coberto. Consulte [interseção e ajuste](../code/photogrammetry_lab/intersecao_fotogrametrica.py) e [análise de precisão](../code/photogrammetry_lab/analise_precisao.py).

## SfM/MVS, terreno e ortofotos

- A 08B converte a calibração ideal em `PINHOLE`. Em COLMAP, a origem dos pixels fica no canto e a conversão do centro acrescenta 0,5 px. A rotação de mundo para câmera aplica `diag(1, −1, −1) M`, a profundidade à frente é positiva e a translação é `−R C`. A 08C amostra os JPEGs de origem com a inversão de Brown e aplica o recorte ao ponto principal da imagem ideal.
- PyCOLMAP extrai e associa feições, verifica pares e triangula observações com as poses e a calibração conhecidas. A identidade de câmeras, pontos e vistas é verificada na ida e volta COLMAP–OpenMVS. A densificação OpenMVS usa mapas de profundidade e fusão com suporte mínimo em duas vistas. A filtragem 08H aplica a política SOR aprovada sobre XYZ e guarda a máscara alinhada aos índices da nuvem nativa.
- A 09A caracteriza o terreno por células, cotas e perfis. A classificação 09B compara configurações com ELM, SMRF e tratamento de observações baixas conforme política. As sementes revisadas pertencem a um diagnóstico auxiliar. A 09C agrega pontos classificados pela mediana, interpola linearmente em uma triangulação irregular e registra cobertura e medidas de suporte. A validação espacial retira blocos antes da agregação.
- O fluxo de produção usa MDTs de 0,50 m e ortofotos de 0,05 m. A ortorretificação interpola a cota do MDT, projeta cada centro de pixel pela geometria fixa e amostra a fotografia original por interpolação bilinear. A composição escolhe o menor ângulo de visada em precisão dupla, com desempate pelo código global da foto. O raster de origem registra a foto escolhida, inclusive nos limites de costura. A cobertura e a origem radiométrica são verificadas com rasters auxiliares.

## Digitalização e comparação

A 11A intersecta com o MDT os raios das observações confirmadas nos JPEGs e testa a compatibilidade com a fonte radiométrica do mosaico. A 11B registra separadamente a amostra de controle, propostas confirmadas, alternativas e edições manuais. A 11C consolida as decisões na ordem ativa dos contornos. A diferença de controle tem sinal `controle manual − posição definitiva`.

No 12A, a estratégia **A** usa referência fixa de oito raios, **B** usa a melhor referência fixa disponível por vértice e **C** usa a interseção da mesma configuração de fotos da ortofoto. As discrepâncias por vértice são `interseção − ortofoto` em metros, enquanto as diferenças de área e perímetro seguem `ortofoto − interseção`. O MSE planimétrico é a média de ΔX² + ΔY² e sua raiz é o EMQ, em metros. A análise de forma decompõe a soma dos quadrados em translação média de cada contorno e dispersão residual. A IoU divide a área de interseção pela área de união e é avaliada antes e após realinhamento diagnóstico. O [guia de resultados](../data/results/README.md#síntese-12c) localiza as amostras e as tabelas.

## Modelagem do deslocamento de relevo e sensibilidade

Na 12B, a partir de um ponto de interseção ajustado `I`, a direção da foto de origem do pixel observado define um raio até a superfície bilinear do MDT. A escolha da previsão `T` depende da compatibilidade da raiz e da origem radiométrica. Para a posição digitalizada `O`, em XY, `I − O = (I − T) + (T − O)`. Os três termos são a discrepância observada, a prevista e o residual. A decomposição do MSE guarda o termo cruzado. A previsão no plano horizontal de comparação é avaliada sobre os mesmos pares elegíveis.

O 12C confere resultados individuais e reagrupa amostras com chaves explícitas. A análise usa pares por vértice e configuração, ponderação igual por edificação pela média dos MSEs, sensibilidade à retirada de edificações, comparação entre estratégias, disponibilidade da modelagem e versões com ou sem pares de controle revistos. As exclusões motivadas por inspeção posterior permanecem diagnósticas. Consulte [limitações e interpretação](LIMITATIONS.md).
