# Fontes e proveniência

O conjunto escolhido é **Fiscalização — Auto de Infração**, publicado pelo Ibama.

- [Catálogo](https://dados.gov.br/dados/conjuntos-dados/fiscalizacao-auto-de-infracao).
- [Recurso oficial de autos e referência ao dicionário](https://dadosabertos.ibama.gov.br/dataset/fiscalizacao-auto-de-infracao/resource/b2aba344-95df-43c0-b2ba-f4353cfd9a00).
- [Tutorial oficial de consulta do Ibama](https://www.gov.br/ibama/pt-br/servicos/consultas/autuacoes-e-embargos/areas-embargadas/2025-10-10_tutorial_autos_embargos_apreensoes_suspensoes_e_destruicoes_a_b.pdf).
- [Notebook 4.6 indicado pelo integrante](https://drive.google.com/file/d/1U6PmIXTCLTO_ZjCOWUyQuius1CUf-U8x/view).

O ZIP de origem foi identificado pelo hash `0dd7885adad5d782a321db3387733050f516c14aa10db60b00490d12bf520a6c`, com atualização interna em 27/11/2026, 01:29:16, tal como informado pela fonte (fuso não declarado). Datas de atualização do catálogo não substituem essa marca interna. A extração original não é redistribuída neste pacote.

`recorte_proveniencia.json` registra seleção e transformações do recorte congelado. A seleção preserva os registros anteriores ao filtro de elegibilidade, a ordem e os valores de atributos relevantes. Igualdades dos identificadores operacionais são preservadas por códigos SHA-256 truncados em 128 bits, verificados contra colisões no recorte. As transformações são reproduzíveis com `scripts/preparar_recorte.py`, que apenas lê o ZIP original.

O catálogo foi identificado, mas suas APIs `resource_show` e `package_show` retornaram HTTP 403 durante a consolidação. Por isso, `dados/dicionario_variaveis.csv` é um **glossário operacional do experimento**, não uma transcrição certificada do dicionário oficial. A política de elegibilidade define uma coorte técnica conservadora com base nos valores observados e nos nomes dos campos, sem afirmar validade jurídica de autos ou medidas.

`originais_sha256.json` identifica os seis arquivos locais de referência. Eles foram preservados. Resultados das versões anteriores não foram reutilizados como saídas do notebook final. O destino da entrega é a pasta `Trabalho Final` do repositório indicado no notebook.

As referências técnicas de PyTorch e scikit-learn estão no notebook. O dataset conserva sua atribuição ao Ibama; este pacote não declara uma licença alternativa para dados de terceiros.

## Condições de uso conferidas

O [catálogo oficial do conjunto](https://dadosabertos.ibama.gov.br/pt_BR/dataset/fiscalizacao-auto-de-infracao) declara a licença **Outra (Aberta)**. O [Plano de Dados Abertos do Ibama 2024–2026](https://www.gov.br/ibama/pt-br/acesso-a-informacao/arquivos/2024/20241114_Anexo_21159982_PDA_2024_2026.pdf), seção IV e glossário, descreve o reuso e a redistribuição de dados abertos com atribuição e preservação das condições da licença. Esse conjunto de evidências fundamenta o recorte derivado para reprodutibilidade acadêmica. A identificação genérica da licença foi mantida; não se atribui CC0, MIT ou outro identificador específico que a fonte não declarou.

Atribuição do recorte: **Fonte: Ibama — Fiscalização / Auto de Infração, extração com marca interna de 27/11/2026. Recorte técnico e codificação de identificadores: Mauro Roberto Barbosa Cahu. Transformações detalhadas em `recorte_proveniencia.json`. Condições originais da fonte preservadas.** O pacote não é uma publicação oficial do Ibama nem sugere endosso institucional.
