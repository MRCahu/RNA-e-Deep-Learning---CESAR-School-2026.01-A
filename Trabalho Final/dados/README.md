# Dados do experimento

## Entrada congelada

`recorte_modelagem_2015_2026.csv.gz` contém 177,212 registros de 2015–2026, **antes** da elegibilidade. O notebook executa o filtro, a análise e a preparação a partir dela.

- SHA-256 do recorte: `9d8d037a73d1117519c8d27061a62d94715ab10b43d95e5666a3bdfeb242dac4`.
- SHA-256 do ZIP de origem: `0dd7885adad5d782a321db3387733050f516c14aa10db60b00490d12bf520a6c`.
- Fonte: [recurso oficial do Ibama](https://dadosabertos.ibama.gov.br/dataset/fiscalizacao-auto-de-infracao/resource/b2aba344-95df-43c0-b2ba-f4353cfd9a00).

O recorte conserva a sequência de linhas, categorias, números e datas selecionados. Identificadores de auto, ação e processo recebem SHA-256 truncado em 128 bits por campo, com teste de colisões no arquivo. As igualdades necessárias ao agrupamento são preservadas. Vínculos de apreensão/embargo e unidade de conservação são substituídos por `PRESENTE` ou ausência, pois o modelo usa apenas sua existência. Não se afirma anonimização absoluta de combinações de atributos públicos.

O arquivo original não é redistribuído. O recorte não contém nomes ou CPF/CNPJ. Sua proveniência e operações estão em `../fontes/recorte_proveniencia.json`; a geração está em `../scripts/preparar_recorte.py`.

## Seleção da entrada

1. Se `IBAMA_ZIP` apontar para um ZIP local, o notebook o verifica e utiliza.
2. Também procura o ZIP na pasta de dados, na pasta do notebook e na pasta pai.
3. Na ausência do ZIP, utiliza o recorte congelado e verifica seu hash e a proveniência.
4. Sem os arquivos locais, baixa o recorte congelado e sua proveniência da revisão fixa `1794f48a5eae6b4f4d1803fe98afab730169e7c0` deste repositório. Os hashes dos downloads são conferidos antes da leitura; um arquivo divergente interrompe a execução.

Para forçar o recorte, sem mover ou alterar arquivos originais, defina `IBAMA_USAR_RECORTE=1` no ambiente antes da execução.

No Colab, basta abrir o notebook pelo link do README. As saídas estão salvas para leitura sem executar. Para reexecutar, rode as células em ordem: o carregamento obtém os arquivos de entrada automaticamente quando ausentes. Não é necessário montar o Google Drive, clonar o repositório nem copiar scripts. O ambiente de referência está em `../requirements.txt`; versões e hardware diferentes podem alterar os resultados numéricos.

`manifesto_snapshot.json` registra entrada efetivamente usada, coorte, partições, hashes, configuração e ambiente. `dicionario_variaveis.csv` é um glossário operacional, não substitui o dicionário oficial.
