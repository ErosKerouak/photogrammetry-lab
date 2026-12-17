# Ambientes computacionais

| Ambiente | Receita | Uso |
|---|---|---|
| `photogrammetry` | [environment.yml](../environment.yml) | Python 3.12, numérica, imagens, vetores, notebooks, testes e Tectonic. |
| `colmap-test` | [colmap.yml](../envs/colmap.yml) | PyCOLMAP 4.2.1 instalado de PyPI, Python 3.12.16, NumPy 2.5.5 e SciPy 1.18.1. Auditoria da câmera, modelos e reconstrução esparsa. |
| `openmvs-test` | [openmvs.yml](../envs/openmvs.yml) | OpenMVS 2.4.0 CPU, build `cpu_h59d1794_200` do canal `tobiasrobotics`. Conversão e densificação. Esse build foi usado em Linux x86-64. |
| `pdal-test` | [pdal.yml](../envs/pdal.yml) | Python 3.12.16, PDAL 2.10.2, `python-pdal` 3.5.5 e NumPy 2.5.5. Executa a classificação de terreno isolada. |

```bash
conda env create -f environment.yml
conda env create -f envs/colmap.yml
conda env create -f envs/openmvs.yml
conda env create -f envs/pdal.yml
conda activate photogrammetry
python -m pip install -e . --no-deps
python -c 'import photogrammetry_lab as p; print(p.__file__)'
```

Crie apenas os ambientes necessários para as etapas que pretende executar. A inspeção de CSV e GeoPackage usa leitores comuns. A compilação editorial usa Tectonic diretamente ou pelo alvo `make article`. Para os notebooks e testes, use o ambiente principal. A exportação de 11C, 12A e 12B usa `ogr2ogr` disponível em `PATH` e verificável com `ogr2ogr --version`. A instalação auditada fornece o binário em `libgdal-core` 3.13.3.

O histórico de Conda registra a criação de `pdal-test` com `python=3.12 pdal python-pdal numpy` em `conda-forge`. O YAML declara `libpdal`, o componente Conda instalado que traz a pilha para o CLI, e `python-pdal`, a interface Python. O binário `pdal` veio de `libpdal-core`. A receita principal é uma especificação de ambiente e admite versões transitivas dentro das restrições declaradas. Use os inventários 08A e os manifestos de cada etapa para associar versões ao processamento. Na máquina auditada, o ambiente principal usava Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1, Pandas 3.1.2, Matplotlib 3.11.2, OpenCV 5.0.0, Rasterio 1.5.2, Shapely 2.2.0 e Tectonic 0.17.0.

## Chamadas aos programas auxiliares

- O notebook 08A registra recursos, ajuda e opções dos executáveis. `CondaSettings` aceita outro nome de ambiente ou caminho de Conda e procura o executável em `CONDA_EXE` ou `PATH`. Sondas e workers usam `conda run -n colmap-test` para executar código PyCOLMAP com requisições e respostas estruturadas. A política de produção fixa as poses.
- `InterfaceCOLMAP` e `DensifyPointCloud` rodam via `conda run -n openmvs-test`. Na versão auditada, `--help` pode retornar 1 mesmo com a saída esperada. O leitor da cena binária requer `c++` no sistema, o header `OpenMVS/MVS/Interface.h` e headers OpenCV no ambiente auxiliar. O módulo compila o leitor em diretório temporário.
- `interface_pdal.py` chama o worker em `pdal-test` com a operação `audit` ou `classify`. A classificação transfere arrays NumPy temporários e usa os filtros ELM e SMRF com as opções da política. A versão do CLI é verificável com `conda run -n pdal-test pdal --version`. A versão da extensão é verificável com `conda run -n pdal-test python -c 'import pdal; print(pdal.__version__)'`.

## Recursos e mudança de pasta

A produção usou CPU, com oito núcleos físicos e 16 processadores lógicos no host auditado e cerca de 24 GiB de RAM instalada. Os modos de produção expõem paralelismo, memória e espaço livre. Os relatórios 08A e 08G registram a máquina, os tempos, os picos de RSS e o armazenamento nativo por configuração. Dimensione o disco para mais do que o tamanho do acervo restaurado, incluindo espaço de escrita e retomada para PLYs, mapas de profundidade, rasters e checkpoints. O build empregado prescinde de CUDA e ROCm.

Abra `photogrammetry-lab/` como pasta de trabalho no VS Code e selecione o Python de `photogrammetry` para os notebooks. No JupyterLab, inicie `jupyter lab` no mesmo ambiente a partir da raiz ou de `code/`. No pacote, `ProjectPaths` encontra a raiz pelo diretório corrente e ancestrais. Ao mover a árvore, refaça a instalação editável e confirme que `p.__file__` aponta para `code/photogrammetry_lab/` na nova localização. Uma instalação antiga pode continuar registrada no Conda mesmo com o import inoperante.

Os atalhos do catálogo e os workspaces científicos usam caminhos relativos e dependem dos respectivos arquivos físicos. `find . -xtype l` detecta links quebrados em sistemas com suporte a links simbólicos. Consulte os [dados](../data/README.md) para a dependência do 12C no enunciado e os [diagnósticos](../diagnostics/README.md) para interpretar caminhos absolutos históricos. Em outra plataforma, comece pela consulta a CSVs e camadas físicas e valide os binários auxiliares antes de processar.
