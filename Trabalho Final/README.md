# Trabalho Final — MLP e autos de infração do Ibama

**Mauro Roberto Barbosa Cahu — mrbc@cesar.school**  
Redes Neurais Artificiais e Deep Learning — CESAR School, 2026.01-A.

[Abrir o notebook final](Trabalho_Final_IBAMA_MLP_Mauro_Cahu_Final.ipynb).

[Abrir no Google Colab](https://colab.research.google.com/github/MRCahu/RNA-e-Deep-Learning---CESAR-School-2026.01-A/blob/main/Trabalho%20Final/Trabalho_Final_IBAMA_MLP_Mauro_Cahu_Final.ipynb). Os resultados já estão salvos para leitura sem executar. Ao reexecutar sem arquivos locais, o notebook obtém automaticamente o recorte congelado e sua proveniência, com hashes conferidos.

O trabalho classifica retrospectivamente a **presença de termo de embargo vinculado ao auto** no snapshot público. Utiliza uma rede densa com duas camadas escondidas, sem convolução, seguindo o pipeline do notebook 4.6 da disciplina. Os dados são relevantes para análise de registros ambientais; as predições não determinam a necessidade jurídica de medidas administrativas.

## Resultados executados

| Modelo — mesmo teste por componentes | Acurácia | F1-macro | Precisão positiva | Recall positivo |
|---|---:|---:|---:|---:|
| Classe majoritária | 76.43% | 0.4332 | 0.00% | 0.00% |
| Regressão logística | 84.11% | 0.8003 | 62.29% | 82.56% |
| MLP principal | 87.98% | 0.8478 | 68.89% | 89.35% |
| MLP sem apreensão | 88.00% | 0.8466 | 69.42% | 87.70% |

Perda da MLP: **0.2918** (ponderada) e **0.2867** (sem pesos).
O teste contém **24,869 autos**. Acurácia e F1-macro são métricas diferentes; um resultado acima de 70% deve ser comparado com a classe majoritária. O ganho de acurácia da MLP sobre essa referência foi **+11.55 pontos percentuais**.

Intervalos condicionais por bootstrap de componentes estão no notebook e em `resultados/intervalos_bootstrap_componentes.csv`. Eles não incorporam toda a incerteza do treinamento nem vieses da fonte.

![Curvas de aprendizagem](resultados/05_curvas_aprendizagem.png)

![Matriz de confusão](resultados/06_matriz_confusao.png)

## Dados e população

- Fonte: [Fiscalização — Auto de Infração, Ibama](https://dados.gov.br/dados/conjuntos-dados/fiscalizacao-auto-de-infracao).
- Extração: marca interna **27/11/2026, 01:29:16**, fuso não declarado pela fonte.
- Período: 2015–2026; 2026 é parcial.
- Registros carregados: **177,212**; elegíveis: **164,452**.
- Situações de cancelamento, exclusão e substituição são tratadas nos campos SICAFI e AI-e. O filtro é uma definição operacional da coorte, sem juízo de validade jurídica.
- Identificadores sequenciais ausentes em AI-e recebem identidade alternativa. Repetições de atributos não são deduplicadas automaticamente.
- Um recorte congelado anterior à elegibilidade, com **15.33 MiB**, acompanha o pacote. Nomes e CPF/CNPJ não são incluídos; identificadores operacionais recebem códigos e vínculos viram marcadores de presença.

[Instruções e hashes dos dados](dados/README.md) · [Fontes e limites do glossário](fontes/README.md).

## Desenho experimental

| Partição principal | Autos | Componentes |
|---|---:|---:|
| treino | 115,036 | 106,042 |
| validacao | 24,547 | 22,723 |
| teste | 24,869 | 22,724 |

Autos relacionados por ação fiscalizatória ou processo são conectados antes da divisão. Não há interseção dos identificadores disponíveis entre as partições. Relações ausentes na fonte podem persistir sem serem identificadas. A divisão é por componentes, e não estratificação exata por linhas.

O preparador aprende somente no treino: logaritmos e ausência de multa/área; escala de campos contínuos; categorias raras e inéditas; representação cíclica de mês/dia da semana; biomas multi-hot. Os campos que identificam autos, ações e processos, situações administrativas e a coluna que gera o alvo são excluídos da rede.

A MLP tem **120 atributos → 128 → 64 → 2**, **23,874 parâmetros**, ReLU, Dropout 0,2, custo NLL ponderado e Adam. StepLR reduz a taxa a cada oito épocas. F1-macro de validação seleciona a época; o teste não ajusta parâmetros. A semente principal é 1111, predefinida; sementes 42 e 2026 são verificadas apenas na validação. A melhor época restaurada foi **24**, entre **32** épocas executadas.

## Robustez e limites

- **Ablação de apreensão:** a retirada do atributo mudou a acurácia em **+0.02 pontos percentuais** e o F1-macro em **-0.0012**, no mesmo teste.
- **Transferência temporal:** treino até 2023, validação em 2024 e teste em 2025, com purga de componentes compartilhados. A MLP teve **76.66%** de acurácia e **0.7312** de F1-macro; a referência majoritária teve **79.11%** de acurácia.
- **Leitura temporal:** A acurácia da MLP temporal (76.66%) ficou abaixo da referência majoritária (79.11%).  Essa limitação é mantida; o teste não foi usado para reajustar limiares ou escolher outra configuração.
- A experiência temporal é retrospectiva, pois utiliza a mesma extração atualizada, sem reconstruir quais atributos existiam na data de cada auto.
- Ausência de vínculo não comprova ausência real de embargo. O snapshot pode refletir atrasos, atualizações e práticas de registro. O filtro inclui a situação observada após os fatos.
- Escores ponderados não foram calibrados para uso operacional. O modelo não fornece parecer jurídico, causalidade ou prova de erro administrativo.
- A proximidade das curvas não comprova ausência de sobreajuste ou subajuste. A reflexão usa as curvas observadas e reconhece esses limites.

## Reexecução

Python **3.11** é o ambiente de referência. Em um terminal na pasta `Trabalho Final`:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/executar_notebook.py
python scripts/validar_entrega.py
python scripts/documentar_entrega.py
python scripts/validar_entrega.py
```

Em Linux/macOS, a ativação correspondente é `source .venv/bin/activate`. Também é possível abrir o notebook em Jupyter ou Colab com os arquivos de entrada. Não há importação de módulos próprios no notebook. O executor usa um kernel limpo do mesmo Python do terminal e salva as saídas. O documentador sincroniza o resumo inicial e o README com os resultados; a última validação registra o hash da apresentação final. A execução requer alguns minutos em CPU, dependendo do equipamento; GPU pode produzir pequenas diferenças numéricas, mesmo com sementes controladas.

Os pesos e o JSON de pré-processamento são salvos em `artefatos/` e reconstruídos no notebook para verificar igualdade de atributos, escores e predições. As versões realmente usadas estão em `resultados/ambiente_execucao.json`.

## Atendimento ao enunciado

| Requisito | Evidência |
|---|---|
| Nome, e-mail, link do dataset no primeiro bloco | Capa do notebook |
| Carregamento e manipulação | Seções 3–6 |
| Rede sem convolução | Seção 7, classe `Net` |
| Treinamento | Seção 8, mini-batches, backpropagation, Adam, StepLR e restauração |
| Acurácia e perda | Seções 8–10 e síntese executada |
| Reflexão após treinamento | Seção 12 |
| Dataset relacionado ao Ibama e referência 4.6 | Fonte, protocolo e estrutura de treino |
| Pasta `Trabalho Final` e link no GitHub | [Arquivo de entrega](https://github.com/MRCahu/RNA-e-Deep-Learning---CESAR-School-2026.01-A/blob/main/Trabalho%20Final/Trabalho_Final_IBAMA_MLP_Mauro_Cahu_Final.ipynb) |

## Validação e autoria

O treinamento e as análises foram executados integralmente com saídas próprias. A adaptação posterior de acesso aos dados para o Colab foi testada separadamente em diretório vazio; modelo, atributos, partições e resultados foram preservados. A validação externa passou em **38 verificações**, com **6 arquivos originais locais preservados**. As conferências incluem execução sequencial, ausência de erros, recomputação das métricas pela matriz, escolha da época, hashes, esquema dos pesos e reconstrução do pipeline. A inspeção visual é registrada separadamente em `resultados/revisao_visual.json`.

Consolidação técnica e revisão de código com assistência de IA (Codex), sob responsabilidade e validação de Mauro Roberto Barbosa Cahu. Experimentos anteriores sem evidências reproduzíveis não foram apresentados como experiências desta versão.

**Destino da entrega:** `MRCahu/RNA-e-Deep-Learning---CESAR-School-2026.01-A`, pasta `Trabalho Final`.

**Limite da revisão de apresentação:** as sete figuras foram inspecionadas diretamente e a prévia HTML foi gerada com imagens embutidas e texto alternativo. A conferência completa em navegador não pôde ser concluída porque o host de navegação estava indisponível e a alternativa nativa foi interrompida pela ferramenta por não conseguir confirmar a URL atual. A prévia local `previa_notebook.html` está disponível para a revisão final e fica fora do versionamento.
