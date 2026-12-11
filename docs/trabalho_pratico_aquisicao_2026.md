**Universidade Federal do Paraná**
**Curso de Pós-Graduação em Ciências Geodésicas**
**Disciplina:** Aquisição de Dados – Segundo Semestre 2026
**Professor:** Edson Mitishita

# EXTRAÇÃO DE INFORMAÇÕES ESPACIAIS COM O USO DE IMAGENS

## 1.O INTRODUÇÃO

O presente trabalho prático tem por objetivo de fixar os conhecimentos teóricos das metodologias de extração de informações métricas com o uso de IMAGENS. O trabalho consiste em verificar os desempenhos, obtidos com a extração de **bordas de telhados de edificações urbanas**, empregando dois procedimentos fotogramétricos convencionais com diferentes recobrimentos entre fotos. Assim, no primeiro, empregar a digitalização de ortofotos convencionais e DTM, obtido com a tecnologia SfM (Structure from Motion) e no segundo a Interseção Fotogramétrica. Desta forma, é dado um bloco de imagens aérea digital, tomadas com uma câmera digital, instalada numa plataforma aérea convencional, POI do sensor e POEs das imagens.

## 2.0 CONSIDERAÇÕES GERAIS

- **a)** Utilizar, por exemplo o Programa MetaShape para a obtenção de ortofotos com diferentes recobrimentos entre fotos, de duas a seis imagens. Considerar a obtenção de ortoimagem convencional e a nuvem de pontos na região recoberta pelas imagens. Os pontos que definem as bordas dos telhados, das edificações estudadas, podem ser obtidos com o mesmo programa (MetaShape) ou outro de escolha livre;

- **b)** Utilizar o Programa LPS ou outro qualquer de escolha livre para o segundo procedimento fotogramétrico (Interseção Fotogramétrica com estudo de dois a oito raios). Recomenda-se a codificação do processo fotogramétrico visando o acréscimo do conhecimento no tópico estudado para a estimação de pontos que definem as bordas dos telhados estudadas no processo anterior;

- **c)** Comparar os resultados obtidos nos dois processos com diferentes configurações de imagens (recobrimentos);

- **d)** Escolher pelo menos 5 edificações, que aparecem nas oito configurações de recobrimentos solicitados;

- **e)** Considerar a precisão das medidas realizadas nas imagens o valor de 1/2 pixel. Apresentar e discutir as correções dos erros sistemáticos nas observações fotogramétricas no caso de ser adotada a codificação;

- **f)** Os valores dados para os EOPs devem ser considerados como sendo fixos (variâncias iguais a zero);

- **g)** Considerar a matriz de rotação M, obtida pelas sequências de rotações R(kappa).R(Phi).R(Omega);

- **h)** Análises das precisões do ajustamento (resíduos das observações e precisões das estimações) das interseções em todos os casos experimentados são obrigatórias;

- **i)** A análise de exatidão deve ser realizada com a cálculo dos Erros Médios Quadráticos das discrepâncias tendo como fundamento que as coordenadas dos vértices dos detalhados, obtidas pela interseção fotogramétrica, como sendo a mais exatas;

- **j)** Pontos de verificação são dados somente para verificar a exatidão dos processos empregados;

- **k)** Apresentar o estudo realizado na forma de um artigo completo, para a submissão para um evento científico da área de Ciências Geodésicas. Obrigatoriamente deve conter: Resumo, Abstract, Palavras-Chave, Introdução, Materiais e Métodos, Resultados e Discussões e Conclusões;

- **l)** Prazo de Entrega: Fim do semestre (Data de Entrega Aproximada: 20/12/2026);

## 3.0 DADOS DO SENSOR

### 3.1 CARACTERÍSTICAS DA CÂMERA

- **Fabricante:** PHASE ONE
- **Tipo de Sensor:** CCD (Charged-Coupled Device)
- **Dimensão do Sensor:** 53,40 x 40,00 mm
- **Número Efetivos de Pixels:** 11608 x 8708 pixels
- **Dimensão do Pixel:** 4,6 μm

### 3.2 PARÂMETROS DE ORIENTAÇÕES INTERIOR (POIS)

**Distância Focal Calibrada**

`C = 50,000 mm +/- 0,000 mm`

**Coordenadas do Ponto Principal no digital em milímetros**

- `xo = -0,208mm +/- 0,007 mm`
- `yo = 0,046mm +/- 0,007 mm`

**Coeficientes de distorção Radial Simétrica**

- `K1 = -0,15596010D-04 mm-2 +/- 0,78747315D-07 mm-6`
- `K2 = 0,40695434D-08 mm-4 +/- 0,67011883D-10 mm-8`
- `K3 = 0,0`

**Coeficientes de Distorção Descentrada**

- `P1 = 0,29926884D-05 mm-2 +/- 0,45275537D-06 mm-6`
- `P2 = -0,70262407D-06 mm-2 +/- 0,41162079D-06 mm-6`

### 3.3 ORIENTAÇÃO DA IMAGEM E REFERENCIAIS ENVOLVIDOS

![Orientação da imagem e referenciais em pixels e milímetros](orientacao_imagem_referenciais.png)

## 4.0 PONTOS DE VERIFICAÇÃO

| ID_P | Coor. X (m) | Coor. Y (m) | Coor. Z (m) |
|---|---:|---:|---:|
| 33 | 1373,022 | 873,959 | 2,338 |
| 35 | 1509,091 | 919,975 | 2,586 |
| 36 | 1338,604 | 1362,036 | 3,757 |
