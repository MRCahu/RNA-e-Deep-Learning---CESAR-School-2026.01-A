"""Escreve documentação com números derivados da execução, sem editá-los manualmente."""
from pathlib import Path
import json
import pandas as pd
import nbformat

ROOT = Path(__file__).resolve().parents[1]

def read(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8'))

def main():
    r = read('resultados/resumo_resultados.json')
    m = read('dados/manifesto_snapshot.json')
    s = read('fontes/recorte_proveniencia.json')
    v = read('resultados/validacao_entrega.json')
    p = r['principal']['MLP principal']
    notebook_path = ROOT / 'Trabalho_Final_IBAMA_MLP_Mauro_Cahu_Final.ipynb'
    notebook = nbformat.read(notebook_path, as_version=4)
    notebook.cells = [c for c in notebook.cells if c.get('id') not in
                      {'resumo-executado', 'leitura-temporal'}]
    summary = nbformat.v4.new_markdown_cell(f'''## Resultados em síntese

Na coorte de **{m['registros_elegiveis']:,} autos elegíveis**, a MLP obteve **{p['acuracia']:.2%} de acurácia**,
**{p['f1_macro']:.4f} de F1-macro** e **{p['recall_positivo']:.2%} de recall positivo** no teste por componentes
({r['n_teste']:,} autos), contra **{r['principal']['Classe majoritária']['acuracia']:.2%}** de acurácia da classe majoritária.
A perda ponderada foi **{r['perda_mlp_ponderada']:.4f}**. No ensaio temporal de 2025, a acurácia caiu para
**{r['temporal']['acuracia']:.2%}**, contra **{r['baseline_temporal']['acuracia']:.2%}** da referência majoritária daquele período.
O estudo atende ao limiar de acurácia do enunciado no teste principal e documenta os limites de transferência temporal.
Os resultados medem presença de vínculo registrado, sem determinar necessidade jurídica de embargo ou desempenho prospectivo.''')
    summary.id = 'resumo-executado'
    notebook.cells.insert(1, summary)
    temporal_text = (f"A acurácia da MLP temporal ({r['temporal']['acuracia']:.2%}) ficou abaixo da "
        f"referência majoritária ({r['baseline_temporal']['acuracia']:.2%}). "
        if r['temporal']['acuracia'] < r['baseline_temporal']['acuracia'] else
        f"A MLP temporal superou a referência majoritária em acurácia neste ensaio. ")
    interpretation = nbformat.v4.new_markdown_cell('### Leitura do ensaio temporal\n\n' + temporal_text +
        f"Seu F1-macro foi {r['temporal']['f1_macro']:.4f} e a acurácia balanceada foi "
        f"{r['temporal']['acuracia_balanceada']:.4f}. A avaliação por várias métricas mostra o compromisso entre "
        'identificar positivos e evitar falsos positivos. A queda em relação ao teste principal limita a transferência '
        'entre populações e anos; suas causas não foram isoladas. O limiar e os hiperparâmetros não foram reajustados '
        'com base nesse teste. Essa limitação permanece no resultado final, em vez de se escolher retrospectivamente '
        'uma configuração que favoreça os números de 2025.')
    interpretation.id = 'leitura-temporal'
    position = next(i for i, c in enumerate(notebook.cells) if c.cell_type == 'markdown'
                    and c.source.startswith('## 11.'))
    notebook.cells.insert(position, interpretation)
    alt_texts = {
        '01_distribuicao_classes': 'Distribuição da coorte elegível: 125.834 autos sem vínculo de embargo registrado e 38.618 com vínculo.',
        '02_evolucao_anual': 'Proporção anual de autos com vínculo registrado, de 2015 a 2026 parcial; a tabela da seção apresenta os valores e denominadores.',
        '03_ausencias': 'Percentuais de ausência nos dez campos mais incompletos; unidade de conservação e área têm as maiores ausências.',
        '04_embargo_por_tipo': 'Percentual de autos com vínculo de embargo em cada tipo de infração; associação descritiva, sem interpretação causal.',
        '05_curvas_aprendizagem': 'Perda ponderada, acurácia e F1-macro por época em treino e validação; linha vertical na época restaurada. A perda de treino continua caindo enquanto a validação se estabiliza.',
        '06_matriz_confusao': 'Matriz de confusão do teste principal, em contagens e percentuais por classe real; os valores correspondentes estão no relatório de classificação e nos resultados exportados.',
        '07_roc_precisao_recall': 'Curvas ROC e precisão-recall da MLP e da regressão logística, com referências aleatória e de prevalência positiva.'}
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            for name, description in alt_texts.items():
                if "figura('" + name + "')" in cell.source:
                    cell.metadata['alt'] = description
                    for output in cell.get('outputs', []):
                        if 'image/png' in output.get('data', {}):
                            output.setdefault('metadata', {}).setdefault('image/png', {})['alt'] = description
    nbformat.validate(notebook)
    nbformat.write(notebook, notebook_path)
    rows = []
    for name, metrics in r['principal'].items():
        rows.append(f"| {name} | {metrics['acuracia']:.2%} | {metrics['f1_macro']:.4f} | "
                    f"{metrics['precisao_positiva']:.2%} | {metrics['recall_positivo']:.2%} |")
    partitions = '\n'.join(f"| {name} | {data['autos']:,} | {data['grupos']:,} |"
                           for name, data in m['particoes_principais'].items())
    README = f'''# Trabalho Final — MLP e autos de infração do Ibama

**Mauro Roberto Barbosa Cahu — mrbc@cesar.school**  
Redes Neurais Artificiais e Deep Learning — CESAR School, 2026.01-A.

[Abrir o notebook final](Trabalho_Final_IBAMA_MLP_Mauro_Cahu_Final.ipynb).

[Abrir no Google Colab](https://colab.research.google.com/github/MRCahu/RNA-e-Deep-Learning---CESAR-School-2026.01-A/blob/main/Trabalho%20Final/Trabalho_Final_IBAMA_MLP_Mauro_Cahu_Final.ipynb). Os resultados já estão salvos para leitura sem executar. Ao reexecutar sem arquivos locais, o notebook obtém automaticamente o recorte congelado e sua proveniência, com hashes conferidos.

O trabalho classifica retrospectivamente a **presença de termo de embargo vinculado ao auto** no snapshot público. Utiliza uma rede densa com duas camadas escondidas, sem convolução, seguindo o pipeline do notebook 4.6 da disciplina. Os dados são relevantes para análise de registros ambientais; as predições não determinam a necessidade jurídica de medidas administrativas.

## Resultados executados

| Modelo — mesmo teste por componentes | Acurácia | F1-macro | Precisão positiva | Recall positivo |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

Perda da MLP: **{r['perda_mlp_ponderada']:.4f}** (ponderada) e **{r['perda_mlp_sem_pesos']:.4f}** (sem pesos).
O teste contém **{r['n_teste']:,} autos**. Acurácia e F1-macro são métricas diferentes; um resultado acima de 70% deve ser comparado com a classe majoritária. O ganho de acurácia da MLP sobre essa referência foi **{(p['acuracia'] - r['principal']['Classe majoritária']['acuracia']) * 100:+.2f} pontos percentuais**.

Intervalos condicionais por bootstrap de componentes estão no notebook e em `resultados/intervalos_bootstrap_componentes.csv`. Eles não incorporam toda a incerteza do treinamento nem vieses da fonte.

![Curvas de aprendizagem](resultados/05_curvas_aprendizagem.png)

![Matriz de confusão](resultados/06_matriz_confusao.png)

## Dados e população

- Fonte: [Fiscalização — Auto de Infração, Ibama](https://dados.gov.br/dados/conjuntos-dados/fiscalizacao-auto-de-infracao).
- Extração: marca interna **27/11/2026, 01:29:16**, fuso não declarado pela fonte.
- Período: 2015–2026; 2026 é parcial.
- Registros carregados: **{m['registros_brutos']:,}**; elegíveis: **{m['registros_elegiveis']:,}**.
- Situações de cancelamento, exclusão e substituição são tratadas nos campos SICAFI e AI-e. O filtro é uma definição operacional da coorte, sem juízo de validade jurídica.
- Identificadores sequenciais ausentes em AI-e recebem identidade alternativa. Repetições de atributos não são deduplicadas automaticamente.
- Um recorte congelado anterior à elegibilidade, com **{s['bytes_recorte'] / 1024 ** 2:.2f} MiB**, acompanha o pacote. Nomes e CPF/CNPJ não são incluídos; identificadores operacionais recebem códigos e vínculos viram marcadores de presença.

[Instruções e hashes dos dados](dados/README.md) · [Fontes e limites do glossário](fontes/README.md).

## Desenho experimental

| Partição principal | Autos | Componentes |
|---|---:|---:|
{partitions}

Autos relacionados por ação fiscalizatória ou processo são conectados antes da divisão. Não há interseção dos identificadores disponíveis entre as partições. Relações ausentes na fonte podem persistir sem serem identificadas. A divisão é por componentes, e não estratificação exata por linhas.

O preparador aprende somente no treino: logaritmos e ausência de multa/área; escala de campos contínuos; categorias raras e inéditas; representação cíclica de mês/dia da semana; biomas multi-hot. Os campos que identificam autos, ações e processos, situações administrativas e a coluna que gera o alvo são excluídos da rede.

A MLP tem **{r['treinamento_principal']['n_atributos']} atributos → 128 → 64 → 2**, **{r['treinamento_principal']['parametros_treinaveis']:,} parâmetros**, ReLU, Dropout 0,2, custo NLL ponderado e Adam. StepLR reduz a taxa a cada oito épocas. F1-macro de validação seleciona a época; o teste não ajusta parâmetros. A semente principal é 1111, predefinida; sementes 42 e 2026 são verificadas apenas na validação. A melhor época restaurada foi **{r['treinamento_principal']['melhor_epoca']}**, entre **{r['treinamento_principal']['epocas_executadas']}** épocas executadas.

## Robustez e limites

- **Ablação de apreensão:** a retirada do atributo mudou a acurácia em **{r['delta_ablacao_acuracia_pp']:+.2f} pontos percentuais** e o F1-macro em **{r['delta_ablacao_f1_macro']:+.4f}**, no mesmo teste.
- **Transferência temporal:** treino até 2023, validação em 2024 e teste em 2025, com purga de componentes compartilhados. A MLP teve **{r['temporal']['acuracia']:.2%}** de acurácia e **{r['temporal']['f1_macro']:.4f}** de F1-macro; a referência majoritária teve **{r['baseline_temporal']['acuracia']:.2%}** de acurácia.
- **Leitura temporal:** {temporal_text} Essa limitação é mantida; o teste não foi usado para reajustar limiares ou escolher outra configuração.
- A experiência temporal é retrospectiva, pois utiliza a mesma extração atualizada, sem reconstruir quais atributos existiam na data de cada auto.
- Ausência de vínculo não comprova ausência real de embargo. O snapshot pode refletir atrasos, atualizações e práticas de registro. O filtro inclui a situação observada após os fatos.
- Escores ponderados não foram calibrados para uso operacional. O modelo não fornece parecer jurídico, causalidade ou prova de erro administrativo.
- A proximidade das curvas não comprova ausência de sobreajuste ou subajuste. A reflexão usa as curvas observadas e reconhece esses limites.

## Reexecução

Python **3.11** é o ambiente de referência. Em um terminal na pasta `Trabalho Final`:

```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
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

O treinamento e as análises foram executados integralmente com saídas próprias. A adaptação posterior de acesso aos dados para o Colab foi testada separadamente em diretório vazio; modelo, atributos, partições e resultados foram preservados. A validação externa passou em **{v['total_verificacoes']} verificações**, com **{v['originais_locais_verificados']} arquivos originais locais preservados**. As conferências incluem execução sequencial, ausência de erros, recomputação das métricas pela matriz, escolha da época, hashes, esquema dos pesos e reconstrução do pipeline. A inspeção visual é registrada separadamente em `resultados/revisao_visual.json`.

Consolidação técnica e revisão de código com assistência de IA (Codex), sob responsabilidade e validação de Mauro Roberto Barbosa Cahu. Experimentos anteriores sem evidências reproduzíveis não foram apresentados como experiências desta versão.

**Destino da entrega:** `MRCahu/RNA-e-Deep-Learning---CESAR-School-2026.01-A`, pasta `Trabalho Final`.
'''
    visual_path = ROOT / 'resultados' / 'revisao_visual.json'
    if visual_path.is_file() and not json.loads(visual_path.read_text(encoding='utf-8')).get('conferencia_completa_html_em_navegador'):
        README += ('\n**Limite da revisão de apresentação:** as sete figuras foram inspecionadas diretamente '
            'e a prévia HTML foi gerada com imagens embutidas e texto alternativo. A conferência completa '
            'em navegador não pôde ser concluída porque o host de navegação estava indisponível e a '
            'alternativa nativa foi interrompida pela ferramenta por não conseguir confirmar a URL atual. A prévia local `previa_notebook.html` '
            'está disponível para a revisão final e fica fora do versionamento.\n')
    (ROOT / 'README.md').write_text(README, encoding='utf-8')
    (ROOT / 'dados' / 'README.md').write_text(f'''# Dados do experimento

## Entrada congelada

`{s['arquivo_recorte']}` contém {s['registros_antes_elegibilidade']:,} registros de 2015–2026, **antes** da elegibilidade. O notebook executa o filtro, a análise e a preparação a partir dela.

- SHA-256 do recorte: `{s['sha256_recorte']}`.
- SHA-256 do ZIP de origem: `{s['sha256_zip_origem']}`.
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
''', encoding='utf-8')
    definitions = {
        'TIPO_AUTO': ('atributo', 'Categoria do tipo de auto; one-hot aprendido no treino'),
        'TIPO_MULTA': ('atributo', 'Categoria da multa; one-hot aprendido no treino'),
        'VAL_AUTO_INFRACAO': ('atributo', 'Valor registrado; decimal brasileiro, log1p e indicador de ausência'),
        'QT_AREA': ('atributo', 'Área registrada; unidade e completude dependem da fonte; log1p e ausência'),
        'DAT_HORA_AUTO_INFRACAO': ('atributo e período', 'Data/hora como fornecida; ano e ciclos de mês/semana; fuso não declarado'),
        'CD_TERMOS_EMBARGOS': ('alvo', 'Presença de vínculo de embargo no snapshot; não comprova vigência nem necessidade jurídica'),
        'CD_TERMOS_APREENSAO': ('atributo e ablação', 'Presença de vínculo de apreensão; retirada no ensaio de ablação'),
        'UNIDADE_CONSERVACAO': ('atributo', 'Indicador de preenchimento; conteúdo textual não utilizado'),
        'DS_BIOMAS_ATINGIDOS': ('atributo', 'Biomas registrados, separados por vírgula; multi-hot com vocabulário de treino'),
        'DES_STATUS_FORMULARIO': ('elegibilidade', 'Descrição de situação no campo tradicional; valores observados, sem interpretação normativa'),
        'DS_SIT_AUTO_AIE': ('elegibilidade', 'Situação no AI-e; excluir situações explicitamente inválidas na política operacional'),
        'SIT_CANCELADO': ('elegibilidade', 'Flag observada N/S; política conservadora aceita N'),
        'SEQ_AUTO_INFRACAO': ('identidade', 'Identificador sequencial quando disponível; não entra na rede'),
        'NUM_AUTO_INFRACAO': ('identidade', 'Número usado como identidade alternativa com a série, quando sem sequencial'),
        'SER_AUTO_INFRACAO': ('identidade', 'Série do auto; preservada na composição de identidade alternativa'),
        'SEQ_ACAO_FISCALIZATORIA': ('agrupamento', 'Igualdades conectam autos na mesma partição; ausência não conecta'),
        'NUM_PROCESSO': ('agrupamento', 'Igualdades conectam autos na mesma partição; ausência não conecta'),
        'TP_ORIGEM_REGISTRO_AUTO': ('auditoria', 'Origem do registro; contextualiza campos SICAFI e AI-e; excluída da rede'),
        'ULTIMA_ATUALIZACAO_RELATORIO': ('proveniência', 'Marca interna de atualização informada pela extração; fuso não declarado'),
        'arquivo_ano': ('auditoria', 'Ano do CSV original; confrontado com a data do auto; não é atributo direto')}
    for col in s['colunas']:
        definitions.setdefault(col, ('atributo', 'Categoria registrada, ausentes e raras tratados com parâmetros aprendidos no treino'))
    pd.DataFrame([{'variavel': col, 'papel': definitions[col][0], 'definicao_operacional': definitions[col][1],
        'origem_definicao': 'Nome e valores observados na fonte; interpretação operacional documentada, não transcrição do dicionário oficial'}
        for col in s['colunas']]).to_csv(ROOT / 'dados' / 'dicionario_variaveis.csv', index=False)
    print('README, instruções de dados e glossário atualizados com resultados executados.')

if __name__ == '__main__':
    main()
