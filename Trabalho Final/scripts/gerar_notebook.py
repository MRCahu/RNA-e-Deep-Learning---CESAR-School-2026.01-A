"""Gera o notebook autocontido, sem executar ou alterar as referências originais."""
from pathlib import Path
import hashlib
import textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'Trabalho_Final_IBAMA_MLP_Mauro_Cahu_Final.ipynb'
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))

def code(text):
    cells.append(nbf.v4.new_code_cell(textwrap.dedent(text).strip()))

md('''
# Trabalho Final — Classificação de autos de infração do Ibama com MLP

**Disciplina:** Redes Neurais Artificiais e Deep Learning — CESAR School, 2026.01-A  
**Integrante:** Mauro Roberto Barbosa Cahu  
**E-mail acadêmico:** mrbc@cesar.school  
**Dataset escolhido:** Fiscalização — Auto de Infração (Ibama)  
**Link do dataset:** https://dados.gov.br/dados/conjuntos-dados/fiscalizacao-auto-de-infracao  
**Recurso oficial:** https://dadosabertos.ibama.gov.br/dataset/fiscalizacao-auto-de-infracao/resource/b2aba344-95df-43c0-b2ba-f4353cfd9a00

**Objetivo:** classificar retrospectivamente a presença de termo de embargo vinculado ao auto no snapshot público. Rede densa (MLP), sem convolução, com duas camadas escondidas.

[Abrir no Google Colab](https://colab.research.google.com/github/MRCahu/RNA-e-Deep-Learning---CESAR-School-2026.01-A/blob/main/Trabalho%20Final/Trabalho_Final_IBAMA_MLP_Mauro_Cahu_Final.ipynb)
''')
md('''
## 1. Pergunta, escopo e critérios de avaliação

**Pergunta:** os atributos tabulares de um auto permitem distinguir registros com e sem termo de embargo vinculado?

O problema é relevante por conectar aprendizado supervisionado a dados ambientais brasileiros. A unidade de análise é o **registro de um auto**, não o infrator, a área ou o processo. A classe positiva significa **termo de embargo registrado**. A ausência do vínculo na extração não comprova inexistência de embargo no mundo real. A predição não determina se uma medida seria juridicamente devida, se está vigente, nem substitui análise administrativa.

O experimento utiliza 2015–2026; 2026 é parcial. Os atributos e o alvo são observados na mesma extração, possivelmente após atualizações. Portanto, os resultados medem **classificação retrospectiva**, sem demonstrar antecipação de decisões futuras ou causalidade.

O professor solicita carregamento (2 pontos), definição da rede (2), treinamento (4) e acurácia (4 para pelo menos 70%; 2 abaixo disso), além de perda, reflexão e entrega do notebook no GitHub. A acurácia será apresentada, mas o **F1-macro de validação** selecionará a época para considerar as duas classes. Nenhum ajuste será escolhido olhando o teste.
''')
md('''
### Protocolo definido antes do treinamento

- Snapshot identificado por SHA-256; política de elegibilidade explícita e auditável.
- Identificação separada para registros SICAFI e AI-e; registros relacionados por auto, ação ou processo pertencem ao mesmo componente.
- Divisão principal por componentes: aproximadamente 70% treino, 15% validação e 15% teste. As proporções reais e das classes serão informadas; não serão procuradas sementes que produzam métricas melhores.
- Categorias, vocabulário de biomas, escala numérica e pesos de classe aprendidos **somente no treino**.
- MLP 128 → 64 → 2, Dropout 0,2, Adam, StepLR e early stopping. Arquitetura, paciência e sementes fixadas aqui.
- Referências: classe majoritária e regressão logística balanceada. Ablação de apreensão com o mesmo protocolo e partições. Duas sementes adicionais avaliadas **somente na validação**, sem eleger a melhor semente.
- Robustez temporal: treino até 2023, validação em 2024 e teste em 2025, removendo sobreposição de componentes entre períodos. É uma simulação retrospectiva, pois não temos snapshots históricos dos atributos.
- Testes consultados apenas após conclusão das escolhas de cada protocolo; os resultados de robustez não serão usados para substituir o modelo principal.
''')
md('''
## 2. Ambiente e reprodutibilidade

**Para visualizar no Google Colab:** os resultados, tabelas e sete figuras já estão salvos no notebook; não é necessário conectar a um ambiente nem executar as células para lê-los.

**Para reexecutar:** execute as células em ordem. Na ausência dos arquivos locais, a célula de carregamento baixa automaticamente o mesmo recorte congelado e sua proveniência de uma revisão fixa deste repositório, verificando os hashes antes da leitura. Não é necessário montar o Google Drive nem clonar o repositório. Recomenda-se CPU para a comparação com esta execução.

O ambiente de referência é Python 3.11 com as versões de [requirements.txt](https://github.com/MRCahu/RNA-e-Deep-Learning---CESAR-School-2026.01-A/blob/main/Trabalho%20Final/requirements.txt). As versões do ambiente Colab podem diferir; elas são registradas pela próxima célula, e diferenças de versões ou hardware podem alterar os resultados numéricos. Uma nova extração dos dados exige outro experimento e recálculo das conclusões.
''')
code('''
import copy
import hashlib
import json
import os
import platform
import random
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

# Configuração exigida para operações CUDA determinísticas, antes de inicializar CUDA.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from IPython.display import Markdown, display
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
    balanced_accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, TensorDataset

SEED = 1111
SEMENTES_VALIDACAO = [42, 2026]
EPOCAS = 40
PACIENCIA = 8
MIN_DELTA = 1e-4
LOTE = 512
TOP_N = 12
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)

def fixar_semente(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

fixar_semente(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BASE = Path.cwd()
SAIDA = BASE
for pasta in ['resultados', 'artefatos', 'dados', 'fontes']:
    (SAIDA / pasta).mkdir(exist_ok=True)

VERSOES = {'python': platform.python_version(), 'torch': torch.__version__,
    'numpy': np.__version__, 'pandas': pd.__version__,
    'scikit_learn': sklearn.__version__, 'matplotlib': plt.matplotlib.__version__,
    'device': str(device), 'threads_cpu': torch.get_num_threads()}
print(json.dumps(VERSOES, indent=2, ensure_ascii=False))
plt.rcParams.update({'figure.figsize': (9, 4), 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': False, 'figure.dpi': 110, 'savefig.bbox': 'tight'})
CORES = {'treino': '#245B8F', 'validacao': '#B45712', 'positivo': '#B45712',
         'negativo': '#245B8F'}

def salvar_json(objeto, caminho):
    Path(caminho).write_text(json.dumps(objeto, ensure_ascii=False, indent=2,
        allow_nan=False), encoding='utf-8')

def sha256_arquivo(caminho):
    h = hashlib.sha256()
    with Path(caminho).open('rb') as arquivo:
        for bloco in iter(lambda: arquivo.read(1024 * 1024), b''):
            h.update(bloco)
    return h.hexdigest()

def figura(nome):
    plt.tight_layout()
    plt.savefig(SAIDA / 'resultados' / (nome + '.png'))
    plt.show()
''')
md('''
## 3. Fonte, snapshot e carregamento

O ZIP oficial contém um CSV por ano, separado por `;`, codificado em UTF-8, com decimais no padrão brasileiro. Lemos somente campos necessários à modelagem e à auditoria, como texto para preservar identificadores. Nomes e documentos pessoais não são carregados.

O recorte congelado incluído no pacote preserva esses campos antes da elegibilidade, as linhas e as relações necessárias à divisão. Identificadores operacionais recebem SHA-256 truncado em 128 bits, com verificação de colisões na geração; vínculos e UC viram marcadores de presença. Essas transformações preservam os atributos efetivamente usados pela rede. A proveniência fica em `fontes/recorte_proveniencia.json`.

O glossário operacional em `dados/dicionario_variaveis.csv` explicita o uso dos campos. Ele não substitui o dicionário oficial: o catálogo foi identificado, mas sua API retornou HTTP 403 durante esta consolidação. As regras de situação abaixo definem uma **coorte operacional conservadora**, sem afirmar validade jurídica dos autos.
''')
code('''
URL_ZIP = ('https://stibamadadosabertosprd.blob.core.windows.net/dados-abertos/dados/'
           'SIFISC/auto_infracao/auto_infracao/auto_infracao_csv.zip')
SHA256_ESPERADO = '0dd7885adad5d782a321db3387733050f516c14aa10db60b00490d12bf520a6c'
ANOS = list(range(2015, 2027))
COLUNAS_ATRIBUTOS = ['TIPO_AUTO', 'TIPO_MULTA', 'VAL_AUTO_INFRACAO',
    'MOTIVACAO_CONDUTA', 'EFEITO_MEIO_AMBIENTE', 'EFEITO_SAUDE_PUBLICA',
    'PASSIVEL_RECUPERACAO', 'DAT_HORA_AUTO_INFRACAO', 'UF', 'TIPO_INFRACAO',
    'TP_PESSOA_INFRATOR', 'QT_AREA', 'INFRACAO_AREA', 'DS_BIOMAS_ATINGIDOS',
    'UNIDADE_CONSERVACAO', 'TIPO_ACAO', 'CD_TERMOS_APREENSAO']
COLUNAS_AUDITORIA = ['SEQ_AUTO_INFRACAO', 'NUM_AUTO_INFRACAO',
    'SER_AUTO_INFRACAO', 'SEQ_ACAO_FISCALIZATORIA', 'NUM_PROCESSO',
    'DES_STATUS_FORMULARIO', 'DS_SIT_AUTO_AIE', 'SIT_CANCELADO',
    'TP_ORIGEM_REGISTRO_AUTO', 'ULTIMA_ATUALIZACAO_RELATORIO']
COLUNAS = COLUNAS_ATRIBUTOS + COLUNAS_AUDITORIA + ['CD_TERMOS_EMBARGOS']
candidatos = [Path(os.environ['IBAMA_ZIP'])] if os.environ.get('IBAMA_ZIP') else []
candidatos += [BASE / 'dados' / 'auto_infracao_csv.zip',
               BASE / 'auto_infracao_csv.zip', BASE.parent / 'auto_infracao_csv.zip']
CAMINHO_ZIP = next((p for p in candidatos if p.is_file()), None)
CAMINHO_RECORTE = BASE / 'dados' / 'recorte_modelagem_2015_2026.csv.gz'
METADADOS_RECORTE = BASE / 'fontes' / 'recorte_proveniencia.json'
# A revisão fixa mantém o snapshot disponível ao abrir apenas o notebook no Colab.
URL_SNAPSHOT = ('https://raw.githubusercontent.com/MRCahu/'
    'RNA-e-Deep-Learning---CESAR-School-2026.01-A/'
    '1794f48a5eae6b4f4d1803fe98afab730169e7c0/Trabalho%20Final/')
ARQUIVOS_SNAPSHOT = [
    ('fontes/recorte_proveniencia.json', METADADOS_RECORTE,
     '548eba811d84db839e1601049752acf7e488a30a456879cda9495351a463cd91'),
    ('dados/recorte_modelagem_2015_2026.csv.gz', CAMINHO_RECORTE,
     '9d8d037a73d1117519c8d27061a62d94715ab10b43d95e5666a3bdfeb242dac4')]

def baixar_snapshot_verificado(relativo, destino, hash_esperado):
    if destino.is_file():
        return
    temporario = destino.with_name(destino.name + '.part')
    try:
        urllib.request.urlretrieve(URL_SNAPSHOT + relativo, temporario)
        if sha256_arquivo(temporario) != hash_esperado:
            raise ValueError('Download divergente do snapshot: ' + relativo)
        temporario.replace(destino)
    finally:
        temporario.unlink(missing_ok=True)

if os.environ.get('IBAMA_USAR_RECORTE') == '1':
    CAMINHO_ZIP = None
if CAMINHO_ZIP is None and not (CAMINHO_RECORTE.is_file() and METADADOS_RECORTE.is_file()):
    print('Obtendo o recorte congelado e a proveniência; hashes serão conferidos.')
    for relativo, destino, hash_esperado in ARQUIVOS_SNAPSHOT:
        baixar_snapshot_verificado(relativo, destino, hash_esperado)
hash_observado = SHA256_ESPERADO
if CAMINHO_ZIP is not None:
    hash_entrada = sha256_arquivo(CAMINHO_ZIP)
    if hash_entrada != SHA256_ESPERADO:
        raise ValueError('ZIP diferente do snapshot. Retire o arquivo divergente para usar o recorte '
                         'congelado ou declare um novo experimento. Não reutilize estas conclusões.')
    partes = []
    with zipfile.ZipFile(CAMINHO_ZIP) as arquivo_zip:
        nomes = set(arquivo_zip.namelist())
        for ano in ANOS:
            nome = f'auto_infracao_{ano}.csv'
            assert nome in nomes, f'Partição ausente: {ano}'
            parte = pd.read_csv(arquivo_zip.open(nome), sep=';', encoding='utf-8',
                                usecols=COLUNAS, dtype='string', low_memory=False)
            parte['arquivo_ano'] = ano
            partes.append(parte)
    brutos = pd.concat(partes, ignore_index=True)
    tipo_entrada = 'ZIP oficial identificado por hash'
    bytes_zip_origem = CAMINHO_ZIP.stat().st_size
else:
    origem_recorte = json.loads(METADADOS_RECORTE.read_text(encoding='utf-8'))
    hash_entrada = sha256_arquivo(CAMINHO_RECORTE)
    assert origem_recorte['sha256_zip_origem'] == SHA256_ESPERADO
    assert hash_entrada == origem_recorte['sha256_recorte'], 'Recorte alterado ou corrompido.'
    brutos = pd.read_csv(CAMINHO_RECORTE, sep=';', dtype='string', encoding='utf-8')
    brutos['arquivo_ano'] = brutos['arquivo_ano'].astype(int)
    assert len(brutos) == origem_recorte['registros_antes_elegibilidade']
    tipo_entrada = 'Recorte congelado derivado do ZIP declarado'
    bytes_zip_origem = 123898852
for coluna in COLUNAS:
    brutos[coluna] = brutos[coluna].str.strip().replace('', pd.NA)
print(f'Partições anuais: {brutos.arquivo_ano.nunique()} | Registros: {len(brutos):,} | Campos: {len(COLUNAS)}')
print('Entrada:', tipo_entrada)
print('SHA-256 da entrada conferido:', hash_entrada)
print('SHA-256 do ZIP de origem:', hash_observado)
print('Atualização informada:', brutos['ULTIMA_ATUALIZACAO_RELATORIO'].unique().tolist())
''')
md('''
### 3.1 Elegibilidade e identidade dos autos

Excluímos flags de cancelamento diferentes de `N`, bem como situações explícitas de cancelamento, exclusão ou substituição nos dois sistemas. Registramos os motivos sobrepostos e o fluxo sequencial de exclusão. Campo de status antigo vazio não é motivo isolado para excluir um auto AI-e.

Para SICAFI, usamos o identificador sequencial; para AI-e sem sequencial, o número e a série do auto. Identificadores são usados apenas para auditoria e agrupamento, nunca como atributos. Repetição de atributos não é tratada automaticamente como duplicação: autos diferentes podem ter descrições tabulares iguais.
''')
code('''
status_invalidos = {'Cancelado', 'Excluído', 'Substituído por outro'}
motivos = pd.DataFrame({
    'flag_cancelamento_ou_desconhecida': brutos['SIT_CANCELADO'].ne('N').fillna(True),
    'status_sicafi_invalido': brutos['DES_STATUS_FORMULARIO'].isin(status_invalidos),
    'status_aie_invalido': brutos['DS_SIT_AUTO_AIE'].isin(status_invalidos),
})
fluxo = [{'etapa': 'Carregamento 2015–2026', 'excluidos': 0, 'restantes': len(brutos)}]
mantidos = pd.Series(True, index=brutos.index)
for motivo in motivos:
    excluidos = int((mantidos & motivos[motivo]).sum())
    mantidos &= ~motivos[motivo]
    fluxo.append({'etapa': motivo, 'excluidos': excluidos, 'restantes': int(mantidos.sum())})
df = brutos.loc[mantidos].copy().reset_index(drop=True)
tem_seq = df['SEQ_AUTO_INFRACAO'].notna()
tem_numero = df['NUM_AUTO_INFRACAO'].notna()
assert (tem_seq | tem_numero).all(), 'Há registro sem identidade operacional.'
df['auto_id'] = np.where(tem_seq,
    'SEQ:' + df['SEQ_AUTO_INFRACAO'].fillna(''),
    'AIE:' + df['NUM_AUTO_INFRACAO'].fillna('') + ':' + df['SER_AUTO_INFRACAO'].fillna(''))
duplicados_id = int(df['auto_id'].duplicated().sum())
assert duplicados_id == 0, 'Identificador repetido exige investigação antes de modelar.'
df['tem_embargo'] = df['CD_TERMOS_EMBARGOS'].notna().astype('int64')
df['data_auto'] = pd.to_datetime(df['DAT_HORA_AUTO_INFRACAO'], errors='coerce', format='mixed')
assert df['data_auto'].notna().all(), 'Data inválida exige revisão da coorte.'
assert (df['data_auto'].dt.year == df['arquivo_ano']).all(), 'Ano do arquivo diverge da data.'
fluxo_df = pd.DataFrame(fluxo)
display(fluxo_df)
print('AI-e sem sequencial SICAFI, preservados com identidade alternativa:', int((~tem_seq).sum()))
print('Identificadores duplicados:', duplicados_id)
repeticoes_atributos = int(df[COLUNAS_ATRIBUTOS + ['CD_TERMOS_EMBARGOS']].duplicated().sum())
print('Repetições nas colunas de modelagem + alvo, sem deduplicação automática:', repeticoes_atributos)
print('Classes:', df['tem_embargo'].value_counts().sort_index().to_dict())
assert df['SIT_CANCELADO'].eq('N').all()
assert not df['DES_STATUS_FORMULARIO'].isin(status_invalidos).any()
assert not df['DS_SIT_AUTO_AIE'].isin(status_invalidos).any()
fluxo_df.to_csv(SAIDA / 'resultados' / 'fluxo_elegibilidade.csv', index=False)
''')
md('''
## 4. Análise exploratória e qualidade

As tabelas abaixo descrevem o snapshot e os cuidados de preparação. Elas não serão usadas para escolher categorias ou hiperparâmetros. As regras de transformação e a arquitetura já estão definidas no protocolo.
''')
code('''
contagem = df['tem_embargo'].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 3.5))
barras = ax.bar(['Sem vínculo registrado', 'Com vínculo registrado'], contagem.values,
               color=[CORES['negativo'], CORES['positivo']])
ax.bar_label(barras, fmt='%d', padding=3)
ax.set(ylabel='Quantidade de autos', title='Classes após elegibilidade — 2015–2026 parcial',
       ylim=(0, contagem.max() * 1.16))
figura('01_distribuicao_classes')
display(Markdown(f'A classe positiva representa **{df.tem_embargo.mean():.2%}** da coorte. '
    'A acurácia deve ser comparada com a classe majoritária e acompanhada por métricas por classe.'))
''')
code('''
anual = df.groupby('arquivo_ano')['tem_embargo'].agg(autos='size', com_embargo='sum', proporcao='mean')
display(anual.assign(percentual=lambda x: x.proporcao * 100).drop(columns='proporcao').round(2))
fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(anual.index, anual.proporcao * 100, marker='o', color=CORES['positivo'])
ax.set(xlabel='Ano do auto', ylabel='Autos com vínculo de embargo (%)',
       title='Variação anual da classe positiva — mesma extração, 2026 parcial', ylim=(0, 40))
ax.set_xticks(anual.index)
ax.grid(axis='y', alpha=.25)
figura('02_evolucao_anual')
display(Markdown(f'A proporção varia de **{anual.proporcao.min():.1%}** a '
    f'**{anual.proporcao.max():.1%}**. Não se assume estabilidade temporal. '
    'As diferenças podem refletir composição, registro ou atividade fiscalizatória; este estudo não identifica suas causas.'))
anual.to_csv(SAIDA / 'resultados' / 'distribuicao_anual.csv')
''')
code('''
ausencias = df[COLUNAS_ATRIBUTOS].isna().mean().mul(100).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9, 4))
ausencias.head(10).sort_values().plot.barh(ax=ax, color=CORES['negativo'])
ax.set(xlabel='Valores ausentes (%)', title='Dez campos com maior ausência — coorte elegível', xlim=(0, 105))
figura('03_ausencias')
display(ausencias.round(2).rename('ausentes_percentual').to_frame())
ausencias.to_csv(SAIDA / 'resultados' / 'ausencias.csv', header=['ausentes_percentual'])
display(Markdown('Ausência não será interpretada como valor zero observado. Multa e área terão '
    'indicadores de ausência; campos categóricos terão categoria própria. Indicadores de termos representam '
    'presença de vínculo no snapshot, e não uma verificação externa da medida.'))
''')
code('''
por_tipo = df.groupby('TIPO_INFRACAO', dropna=False)['tem_embargo'].agg(autos='size', proporcao='mean')
por_tipo = por_tipo.sort_values('proporcao')
fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(por_tipo.index.fillna('Não informado').astype(str), por_tipo.proporcao * 100,
        color=CORES['positivo'])
ax.set(xlabel='Autos com vínculo de embargo (%)', title='Associação por tipo de infração — sem interpretação causal', xlim=(0, 100))
figura('04_embargo_por_tipo')
display(por_tipo.assign(percentual=lambda x: x.proporcao * 100).drop(columns='proporcao').round(2))
''')
md('''
## 5. Componentes relacionados e divisão dos dados

Um componente conecta autos que compartilham ação fiscalizatória ou processo. Essa construção utiliza identificadores, não o alvo. Campos ausentes não conectam registros entre si. Assim, a avaliação principal mede generalização para componentes separados, reduzindo dependência entre treino e teste. A ausência de identificadores limita a garantia: relações não registradas na fonte podem persistir.
''')
code('''
def componentes_relacionados(quadro):
    parentes = np.arange(len(quadro))
    def raiz(i):
        while parentes[i] != i:
            parentes[i] = parentes[parentes[i]]
            i = parentes[i]
        return i
    def unir(a, b):
        ra, rb = raiz(a), raiz(b)
        if ra != rb:
            parentes[max(ra, rb)] = min(ra, rb)
    for campo in ['auto_id', 'SEQ_ACAO_FISCALIZATORIA', 'NUM_PROCESSO']:
        vistos = {}
        for i, valor in enumerate(quadro[campo]):
            if pd.isna(valor):
                continue
            valor = str(valor).strip()
            if not valor:
                continue
            if valor in vistos:
                unir(i, vistos[valor])
            else:
                vistos[valor] = i
    return np.array([raiz(i) for i in range(len(quadro))])

grupos = componentes_relacionados(df)
indices = np.arange(len(df))
split1 = GroupShuffleSplit(n_splits=1, test_size=.30, random_state=SEED)
idx_treino, idx_resto = next(split1.split(indices, groups=grupos))
split2 = GroupShuffleSplit(n_splits=1, test_size=.50, random_state=SEED)
pos_val, pos_teste = next(split2.split(idx_resto, groups=grupos[idx_resto]))
idx_val, idx_teste = idx_resto[pos_val], idx_resto[pos_teste]
PARTICOES = {'treino': idx_treino, 'validacao': idx_val, 'teste': idx_teste}

def validar_particoes(particoes):
    nomes = list(particoes)
    for i, a in enumerate(nomes):
        assert len(particoes[a]) > 0
        assert df.iloc[particoes[a]].tem_embargo.nunique() == 2
        for b in nomes[i + 1:]:
            assert not set(particoes[a]) & set(particoes[b])
            assert not set(grupos[particoes[a]]) & set(grupos[particoes[b]])
            for campo in ['auto_id', 'SEQ_ACAO_FISCALIZATORIA', 'NUM_PROCESSO']:
                assert not (set(df.iloc[particoes[a]][campo].dropna()) &
                            set(df.iloc[particoes[b]][campo].dropna()))
    return True

validar_particoes(PARTICOES)
resumo_particoes = pd.DataFrame([{'conjunto': nome, 'autos': len(idx),
    'percentual_autos': len(idx) / len(df) * 100,
    'grupos': len(np.unique(grupos[idx])),
    'percentual_com_embargo': df.iloc[idx].tem_embargo.mean() * 100}
    for nome, idx in PARTICOES.items()])
display(resumo_particoes.round(2))
print('Interseções de registros, componentes, ações e processos: zero.')
resumo_particoes.to_csv(SAIDA / 'resultados' / 'particoes.csv', index=False)
''')
md('''
## 6. Engenharia de atributos sem ajuste no teste

- Multa e área: conversão de decimal brasileiro, logaritmo `log1p` e indicador de ausência. Valores negativos são tratados como inválidos, com contagem auditada.
- Ano padronizado; mês e dia da semana representados por seno e cosseno para preservar a circularidade.
- Categorias raras: até 12 categorias por campo aprendidas no treino; UF preserva todas as categorias observadas. Ausentes e desconhecidas têm categorias próprias.
- Biomas: codificação multi-hot, separando combinações listadas por vírgula, com vocabulário aprendido no treino.
- Presença de unidade de conservação e vínculo de apreensão: indicadores binários; o segundo será removido na ablação.

Não entram no modelo: situação/cancelamento, identificadores, processo, ação identificadora, origem do registro, data de atualização ou coluna que origina o alvo. Esses campos podem servir à auditoria e à divisão, mas não à predição.
''')
code('''
CATEGORICAS = ['TIPO_INFRACAO', 'TIPO_AUTO', 'TIPO_MULTA', 'MOTIVACAO_CONDUTA',
    'EFEITO_MEIO_AMBIENTE', 'EFEITO_SAUDE_PUBLICA', 'PASSIVEL_RECUPERACAO',
    'UF', 'INFRACAO_AREA', 'TP_PESSOA_INFRATOR', 'TIPO_ACAO']
CONTINUAS = ['log_valor_multa', 'log_area', 'ano']
NAO_INFORMADO, OUTROS = '__NAO_INFORMADO__', '__OUTROS__'

def numero_br(serie):
    texto = serie.astype('string').str.strip().str.replace('.', '', regex=False).str.replace(',', '.', regex=False)
    return pd.to_numeric(texto, errors='coerce').astype(float)

qualidade_numerica = []
for campo in ['VAL_AUTO_INFRACAO', 'QT_AREA']:
    convertido = numero_br(df[campo])
    qualidade_numerica.append({'campo': campo,
        'falhas_em_nao_ausentes': int((df[campo].notna() & convertido.isna()).sum()),
        'negativos': int((convertido < 0).sum()), 'zeros_observados': int((convertido == 0).sum())})
display(pd.DataFrame(qualidade_numerica))

def campos_numericos(quadro, apreensao=True):
    valor = numero_br(quadro['VAL_AUTO_INFRACAO']).where(lambda s: s >= 0)
    area = numero_br(quadro['QT_AREA']).where(lambda s: s >= 0)
    datas = pd.to_datetime(quadro['DAT_HORA_AUTO_INFRACAO'], format='mixed', errors='coerce')
    campos = pd.DataFrame({
        'log_valor_multa': np.log1p(valor).fillna(0),
        'log_area': np.log1p(area).fillna(0), 'ano': datas.dt.year.fillna(0),
        'sem_valor_multa': valor.isna().astype(float), 'sem_area': area.isna().astype(float),
        'sem_data': datas.isna().astype(float),
        'mes_sen': np.sin(2 * np.pi * (datas.dt.month.fillna(1) - 1) / 12),
        'mes_cos': np.cos(2 * np.pi * (datas.dt.month.fillna(1) - 1) / 12),
        'semana_sen': np.sin(2 * np.pi * datas.dt.dayofweek.fillna(0) / 7),
        'semana_cos': np.cos(2 * np.pi * datas.dt.dayofweek.fillna(0) / 7),
        'tem_uc': quadro['UNIDADE_CONSERVACAO'].notna().astype(float),
    }, index=quadro.index)
    if apreensao:
        campos['tem_apreensao'] = quadro['CD_TERMOS_APREENSAO'].notna().astype(float)
    return campos

def categorias_texto(serie):
    return serie.fillna(NAO_INFORMADO).astype(str).str.strip().replace('', NAO_INFORMADO)

def tokens_biomas(valor):
    if pd.isna(valor) or not str(valor).strip():
        return [NAO_INFORMADO]
    return sorted(set(x.strip() for x in str(valor).split(',') if x.strip()))

class PreparadorTabular:
    """Parâmetros aprendidos no treino; serialização explícita em JSON."""
    def __init__(self, apreensao=True, top_n=12):
        self.apreensao, self.top_n = apreensao, top_n

    def fit(self, quadro):
        numericos = campos_numericos(quadro, self.apreensao)
        self.colunas_numericas = numericos.columns.tolist()
        escala = StandardScaler().fit(numericos[CONTINUAS])
        self.media, self.escala = escala.mean_.tolist(), escala.scale_.tolist()
        self.categorias = {}
        for campo in CATEGORICAS:
            serie = categorias_texto(quadro[campo])
            contagens = serie[serie.ne(NAO_INFORMADO)].value_counts()
            principais = contagens.index.tolist() if campo == 'UF' else contagens.head(self.top_n).index.tolist()
            self.categorias[campo] = sorted(set(principais) | {NAO_INFORMADO, OUTROS})
        biomas = {token for valor in quadro['DS_BIOMAS_ATINGIDOS'] for token in tokens_biomas(valor)}
        self.biomas = sorted(biomas | {NAO_INFORMADO, OUTROS})
        self.nomes_atributos = self.colunas_numericas + [
            campo + '=' + categoria for campo in CATEGORICAS for categoria in self.categorias[campo]
        ] + ['bioma=' + token for token in self.biomas]
        self.n_ajuste = len(quadro)
        return self

    def transform(self, quadro):
        numericos = campos_numericos(quadro, self.apreensao)
        numericos[CONTINUAS] = (numericos[CONTINUAS].to_numpy() - self.media) / self.escala
        blocos = [numericos[self.colunas_numericas].to_numpy(dtype=np.float32)]
        for campo in CATEGORICAS:
            serie = categorias_texto(quadro[campo])
            conhecidas = self.categorias[campo]
            serie = serie.where(serie.isin(conhecidas), OUTROS)
            codigos = pd.Categorical(serie, categories=conhecidas).codes
            assert (codigos >= 0).all()
            blocos.append(np.eye(len(conhecidas), dtype=np.float32)[codigos])
        mapa = {nome: i for i, nome in enumerate(self.biomas)}
        multi = np.zeros((len(quadro), len(mapa)), dtype=np.float32)
        for i, valor in enumerate(quadro['DS_BIOMAS_ATINGIDOS']):
            for token in tokens_biomas(valor):
                multi[i, mapa.get(token, mapa[OUTROS])] = 1
        blocos.append(multi)
        matriz = np.concatenate(blocos, axis=1).astype(np.float32)
        assert matriz.shape[1] == len(self.nomes_atributos) and np.isfinite(matriz).all()
        return matriz

    def to_dict(self):
        return {chave: valor for chave, valor in self.__dict__.items()}

    @classmethod
    def from_dict(cls, estado):
        objeto = cls(estado['apreensao'], estado['top_n'])
        objeto.__dict__.update(estado)
        return objeto

def preparar(particoes, apreensao=True):
    preparador = PreparadorTabular(apreensao, TOP_N).fit(df.iloc[particoes['treino']])
    matrizes = {nome: preparador.transform(df.iloc[idx]) for nome, idx in particoes.items()}
    alvos = {nome: df.iloc[idx].tem_embargo.to_numpy(dtype=np.int64) for nome, idx in particoes.items()}
    assert preparador.n_ajuste == len(particoes['treino'])
    return preparador, matrizes, alvos

preparador, matrizes, alvos = preparar(PARTICOES)
print('Atributos:', len(preparador.nomes_atributos), '| ajuste do preparador:', preparador.n_ajuste, 'registros de treino')
print({nome: matriz.shape for nome, matriz in matrizes.items()})
assert not any(campo in preparador.nomes_atributos for campo in COLUNAS_AUDITORIA + ['CD_TERMOS_EMBARGOS'])
# Checagem relevante: categoria inédita deve ser transformada sem alterar o esquema aprendido.
caso_inedito = df.iloc[idx_val[:1]].copy()
caso_inedito['UF'] = 'CATEGORIA_INEDITA'
antes = json.dumps(preparador.to_dict(), sort_keys=True)
assert np.isfinite(preparador.transform(caso_inedito)).all()
assert antes == json.dumps(preparador.to_dict(), sort_keys=True)
''')
md('''
## 7. Rede neural sem convolução

A arquitetura adapta a rede densa do notebook 4.6 ao vetor tabular: entrada → 128 → 64 → 2, com ReLU e Dropout 0,2. A saída usa `log_softmax`; a função de custo é `nll_loss` ponderada, equivalente à cross-entropy ponderada sobre os logits. Não se aplica uma segunda softmax à função de custo.

Pesos inversamente proporcionais à frequência no treino aumentam a contribuição da classe menos frequente. Isso muda o compromisso entre erros; não garante melhoria de todas as métricas. As probabilidades da rede ponderada **não são apresentadas como probabilidades calibradas de decisão administrativa**.
''')
code('''
class Net(nn.Module):
    def __init__(self, n_entrada):
        super().__init__()
        self.fc1 = nn.Linear(n_entrada, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 2)
        self.dropout1 = nn.Dropout(.2)
        self.dropout2 = nn.Dropout(.2)

    def forward(self, x):
        x = self.dropout1(F.relu(self.fc1(x)))
        x = self.dropout2(F.relu(self.fc2(x)))
        return F.log_softmax(self.fc3(x), dim=1)

rede_demonstracao = Net(matrizes['treino'].shape[1])
print(rede_demonstracao)
display(pd.DataFrame([{'parametro': nome, 'shape': str(tuple(p.shape)), 'quantidade': p.numel()}
                     for nome, p in rede_demonstracao.named_parameters()]))
print('Parâmetros treináveis:', sum(p.numel() for p in rede_demonstracao.parameters()))
with torch.no_grad():
    amostra = torch.from_numpy(matrizes['treino'][:4])
    print('Entrada:', tuple(amostra.shape), '| Saída:', tuple(rede_demonstracao(amostra).shape))
''')
md('''
## 8. Treinamento no padrão do notebook 4.6

`train` realiza uma época com mini-batches e retropropagação. `test` é uma função de **avaliação**, utilizada na validação durante o desenvolvimento; o nome preserva a referência da aula. A avaliação final de teste fica para uma etapa posterior.

As curvas de treino e validação são calculadas no fim de cada época com `model.eval()` e `torch.no_grad()`, usando a mesma definição de perda: soma das perdas ponderadas dividida pela soma dos pesos dos alvos. Assim, são comparáveis e independem do tamanho dos lotes. A perda sem pesos também será informada no teste.

Adam (`lr=0,001`, `weight_decay=0,0001`), StepLR (metade da taxa a cada 8 épocas), até 40 épocas e paciência 8. A melhor época é definida por melhora de pelo menos 0,0001 no F1-macro de validação. Regularização e parada antecipada reduzem risco de sobreajuste, sem comprovar sua ausência.
''')
code('''
def criar_loader(x, y, treino=False, seed=SEED):
    gerador = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=LOTE if treino else 2048, shuffle=treino, generator=gerador,
        num_workers=0, pin_memory=device.type == 'cuda')

def train(model, device, train_loader, optimizer, pesos):
    model.train()
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target, weight=pesos)
        loss.backward()
        optimizer.step()

def test(model, device, loader, pesos):
    model.eval()
    soma_ponderada, soma_pesos, soma_simples = 0., 0., 0.
    verdades, probabilidades = [], []
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            soma_ponderada += F.nll_loss(output, target, weight=pesos, reduction='sum').item()
            soma_pesos += pesos[target].sum().item()
            soma_simples += F.nll_loss(output, target, reduction='sum').item()
            verdades.append(target.cpu().numpy())
            probabilidades.append(output[:, 1].exp().cpu().numpy())
    y = np.concatenate(verdades)
    prob = np.concatenate(probabilidades)
    pred = (prob >= .5).astype(int)
    return {'perda': soma_ponderada / soma_pesos, 'perda_sem_pesos': soma_simples / len(y),
        'acuracia': accuracy_score(y, pred), 'f1_macro': f1_score(y, pred, average='macro'),
        'verdadeiro': y, 'probabilidade': prob, 'predito': pred}

def treinar_experimento(nome, matrizes, alvos, seed=SEED):
    fixar_semente(seed)
    model = Net(matrizes['treino'].shape[1]).to(device)
    contagem = np.bincount(alvos['treino'], minlength=2)
    pesos = torch.tensor(contagem.sum() / (2 * contagem), dtype=torch.float32, device=device)
    loader_treino = criar_loader(matrizes['treino'], alvos['treino'], True, seed)
    loader_avaliacao_treino = criar_loader(matrizes['treino'], alvos['treino'])
    loader_val = criar_loader(matrizes['validacao'], alvos['validacao'])
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=8, gamma=.5)
    melhor_f1, espera, melhor_epoca, melhor_estado = -1., 0, 0, None
    historico = []
    inicio = time.perf_counter()
    for epoch in range(1, EPOCAS + 1):
        lr_usada = optimizer.param_groups[0]['lr']
        train(model, device, loader_treino, optimizer, pesos)
        treino = test(model, device, loader_avaliacao_treino, pesos)
        validacao = test(model, device, loader_val, pesos)
        historico.append({'epoca': epoch, 'lr': lr_usada,
            'perda_treino': treino['perda'], 'perda_validacao': validacao['perda'],
            'acuracia_treino': treino['acuracia'], 'acuracia_validacao': validacao['acuracia'],
            'f1_macro_treino': treino['f1_macro'], 'f1_macro_validacao': validacao['f1_macro']})
        scheduler.step()
        if validacao['f1_macro'] > melhor_f1 + MIN_DELTA:
            melhor_f1, espera, melhor_epoca = validacao['f1_macro'], 0, epoch
            melhor_estado = copy.deepcopy(model.state_dict())
        else:
            espera += 1
        if epoch == 1 or epoch % 5 == 0 or espera >= PACIENCIA:
            print(f'{nome} | época {epoch:02d} | perda treino {treino["perda"]:.4f} '
                  f'| perda val {validacao["perda"]:.4f} | acc val {validacao["acuracia"]:.2%} '
                  f'| F1 val {validacao["f1_macro"]:.4f}', flush=True)
        if espera >= PACIENCIA:
            break
    assert melhor_estado is not None
    model.load_state_dict(melhor_estado)
    historico = pd.DataFrame(historico)
    historico.to_csv(SAIDA / 'resultados' / f'historico_{nome}.csv', index=False)
    final_val = test(model, device, loader_val, pesos)
    resumo = {'nome': nome, 'seed': seed, 'epocas_executadas': len(historico),
        'melhor_epoca': melhor_epoca, 'f1_macro_validacao': final_val['f1_macro'],
        'acuracia_validacao': final_val['acuracia'], 'perda_validacao': final_val['perda'],
        'duracao_segundos': time.perf_counter() - inicio,
        'pesos_classes': pesos.cpu().tolist(),
        'n_atributos': matrizes['treino'].shape[1],
        'parametros_treinaveis': sum(p.numel() for p in model.parameters())}
    print(f'{nome}: melhor época {melhor_epoca}; {resumo["duracao_segundos"]:.1f}s', flush=True)
    return model, pesos, historico, resumo

modelo, pesos, historico, resumo_principal = treinar_experimento('principal', matrizes, alvos)
display(pd.DataFrame([resumo_principal]).drop(columns='pesos_classes').round(4))
''')
code('''
fig, eixos = plt.subplots(1, 3, figsize=(15, 4))
for ax, medida, titulo, unidade in zip(eixos,
    ['perda', 'acuracia', 'f1_macro'], ['Perda ponderada', 'Acurácia', 'F1-macro'],
    ['NLL ponderada média', 'Fração de acertos', 'F1-macro']):
    for conjunto, cor in [('treino', CORES['treino']), ('validacao', CORES['validacao'])]:
        ax.plot(historico.epoca, historico[f'{medida}_{conjunto}'],
                label=conjunto, color=cor, linestyle='-' if conjunto == 'treino' else '--')
    ax.axvline(resumo_principal['melhor_epoca'], color='#555555', linestyle=':', label='época restaurada')
    ax.set(xlabel='Época', ylabel=unidade, title=titulo)
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
figura('05_curvas_aprendizagem')
melhor_linha = historico.loc[historico.epoca.eq(resumo_principal['melhor_epoca'])].iloc[0]
display(Markdown(f'Na época restaurada, a acurácia foi **{melhor_linha.acuracia_treino:.2%}** '
    f'no treino e **{melhor_linha.acuracia_validacao:.2%}** na validação; '
    f'o F1-macro foi **{melhor_linha.f1_macro_treino:.4f}** e **{melhor_linha.f1_macro_validacao:.4f}**. '
    'As diferenças e a evolução das perdas são evidências para discutir sobreajuste; '
    'não demonstram ausência de viés nem que a arquitetura atingiu o limite de informação dos dados.'))
''')
md('''
### 8.1 Sensibilidade à semente — somente validação

Mantemos as mesmas partições, atributos e hiperparâmetros. Variam apenas a inicialização, o embaralhamento e as máscaras de Dropout. O modelo principal continua sendo o de semente 1111, independentemente dos números abaixo. Três execuções não caracterizam toda a incerteza do problema.
''')
code('''
resumos_sementes = [resumo_principal]
for seed in SEMENTES_VALIDACAO:
    modelo_aux, _, _, resumo_aux = treinar_experimento(f'semente_{seed}', matrizes, alvos, seed)
    resumos_sementes.append(resumo_aux)
    del modelo_aux
sementes_df = pd.DataFrame(resumos_sementes)
display(sementes_df[['seed', 'melhor_epoca', 'acuracia_validacao', 'f1_macro_validacao']].round(4))
display(sementes_df[['acuracia_validacao', 'f1_macro_validacao']].agg(['mean', 'std']).round(4))
sementes_df.to_csv(SAIDA / 'resultados' / 'sensibilidade_sementes_validacao.csv', index=False)
''')
md('''
### 8.2 Ablação do vínculo de apreensão

Repetimos o treinamento sem `tem_apreensao`, preservando as partições e a receita de treinamento. Esse ensaio verifica a sensibilidade à retirada do atributo. Não prova ausência de outras formas de informação posterior ao evento, nem mede efeito causal de apreensão sobre embargo.
''')
code('''
prep_sem_apreensao, matrizes_sem_apreensao, alvos_sem_apreensao = preparar(PARTICOES, apreensao=False)
modelo_sem_apreensao, pesos_sem_apreensao, historico_sem_apreensao, resumo_sem_apreensao = treinar_experimento(
    'sem_apreensao', matrizes_sem_apreensao, alvos_sem_apreensao)
assert 'tem_apreensao' not in prep_sem_apreensao.nomes_atributos
''')
md('''
### 8.3 Robustez temporal com purga de componentes

Treino: 2015–2023; validação: 2024; teste: 2025. Componentes presentes no teste são removidos dos períodos anteriores; componentes da validação são removidos do treino. 2026 não participa deste ensaio por ser parcial. A purga usa relações identificadoras, não resultados do alvo. A receita de treinamento é mantida.

Este ensaio testa transferência entre anos **na mesma extração**, e não uma implantação prospectiva com atributos congelados na data do auto. Cancelamentos posteriores e atualização de vínculos podem produzir viés de seleção e de observação que o experimento não elimina.
''')
code('''
anos = df['data_auto'].dt.year.to_numpy()
temporal_teste = np.flatnonzero(anos == 2025)
grupos_teste_temporal = set(grupos[temporal_teste])
val_candidatos = np.flatnonzero(anos == 2024)
temporal_val = np.array([i for i in val_candidatos if grupos[i] not in grupos_teste_temporal])
proibidos_treino = grupos_teste_temporal | set(grupos[temporal_val])
treino_candidatos = np.flatnonzero(anos <= 2023)
temporal_treino = np.array([i for i in treino_candidatos if grupos[i] not in proibidos_treino])
PARTICOES_TEMPORAIS = {'treino': temporal_treino, 'validacao': temporal_val, 'teste': temporal_teste}
validar_particoes(PARTICOES_TEMPORAIS)
print('Removidos por sobreposição: treino', len(treino_candidatos) - len(temporal_treino),
      '| validação', len(val_candidatos) - len(temporal_val))
display(pd.DataFrame([{'conjunto': nome, 'autos': len(idx),
    'primeiro_ano': int(anos[idx].min()), 'ultimo_ano': int(anos[idx].max()),
    'percentual_com_embargo': df.iloc[idx].tem_embargo.mean() * 100}
    for nome, idx in PARTICOES_TEMPORAIS.items()]).round(2))
prep_temporal, matrizes_temporais, alvos_temporais = preparar(PARTICOES_TEMPORAIS)
modelo_temporal, pesos_temporais, historico_temporal, resumo_temporal = treinar_experimento(
    'temporal', matrizes_temporais, alvos_temporais)
''')
md('''
## 9. Referências simples e avaliação final

Agora as receitas e os modelos estão fixados. Avaliamos no teste principal a classe majoritária, a regressão logística balanceada (`C=1`, sem busca de hiperparâmetros), a MLP principal e a ablação. A perda da MLP é calculada com os pesos aprendidos no treino. A acurácia não é suficiente: a classe majoritária pode superar 70% sem reconhecer a classe positiva.

Para ROC-AUC e precisão média (AP), utilizamos escores contínuos. AP deve ser comparada com a prevalência positiva do próprio teste; ela não é uma probabilidade calibrada.
''')
code('''
dummy = DummyClassifier(strategy='most_frequent').fit(matrizes['treino'], alvos['treino'])
logistica = LogisticRegression(C=1., class_weight='balanced', max_iter=1000, random_state=SEED)
inicio_logistica = time.perf_counter()
logistica.fit(matrizes['treino'], alvos['treino'])
print(f'Regressão logística: {time.perf_counter() - inicio_logistica:.1f}s; iterações:', logistica.n_iter_.tolist())
assert int(logistica.n_iter_.max()) < logistica.max_iter, 'Regressão logística não convergiu.'

def metricas(y, pred, prob):
    return {'acuracia': float(accuracy_score(y, pred)),
        'acuracia_balanceada': float(balanced_accuracy_score(y, pred)),
        'f1_macro': float(f1_score(y, pred, average='macro')),
        'precisao_positiva': float(precision_score(y, pred, zero_division=0)),
        'recall_positivo': float(recall_score(y, pred, zero_division=0)),
        'f1_positivo': float(f1_score(y, pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y, prob)),
        'average_precision': float(average_precision_score(y, prob))}

avaliacao_principal = test(modelo, device, criar_loader(matrizes['teste'], alvos['teste']), pesos)
avaliacao_ablacao = test(modelo_sem_apreensao, device,
    criar_loader(matrizes_sem_apreensao['teste'], alvos_sem_apreensao['teste']), pesos_sem_apreensao)
y_teste = alvos['teste']
pred_dummy = dummy.predict(matrizes['teste'])
prob_dummy = dummy.predict_proba(matrizes['teste'])[:, 1]
prob_logistica = logistica.predict_proba(matrizes['teste'])[:, 1]
pred_logistica = logistica.predict(matrizes['teste'])
resultados = {
    'Classe majoritária': metricas(y_teste, pred_dummy, prob_dummy),
    'Regressão logística': metricas(y_teste, pred_logistica, prob_logistica),
    'MLP principal': metricas(y_teste, avaliacao_principal['predito'], avaliacao_principal['probabilidade']),
    'MLP sem apreensão': metricas(y_teste, avaliacao_ablacao['predito'], avaliacao_ablacao['probabilidade'])}
tabela_metricas = pd.DataFrame(resultados).T
display(tabela_metricas.round(4))
print('MLP — perda ponderada:', round(avaliacao_principal['perda'], 6),
      '| perda sem pesos:', round(avaliacao_principal['perda_sem_pesos'], 6))
print(classification_report(y_teste, avaliacao_principal['predito'], labels=[0, 1],
    target_names=['sem vínculo registrado', 'com vínculo registrado'], digits=4, zero_division=0))
tabela_metricas.to_csv(SAIDA / 'resultados' / 'metricas_teste_principal.csv')
np.savez_compressed(SAIDA / 'resultados' / 'auditoria_teste.npz',
    verdadeiro=y_teste, predito=avaliacao_principal['predito'],
    escore=avaliacao_principal['probabilidade'], predito_logistica=pred_logistica,
    escore_logistica=prob_logistica)
''')
md('''
### 9.1 Incerteza condicional ao teste observado

Usamos 1.000 reamostragens dos **componentes de teste**, com reposição e semente 2026, preservando os autos dentro de cada componente. O intervalo percentil de 95% descreve variação da população de componentes observados, condicionada aos modelos já treinados. Não inclui toda a variação do treinamento, vieses dos rótulos, relações não identificadas ou mudanças futuras. Não é uma garantia de desempenho operacional.
''')
code('''
_, grupos_inversos = np.unique(grupos[idx_teste], return_inverse=True)
n_grupos_teste = int(grupos_inversos.max()) + 1
contagens_grupos = []
for predicoes in [avaliacao_principal['predito'], pred_logistica]:
    for real, previsto in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        contagens_grupos.append(np.bincount(grupos_inversos,
            weights=((y_teste == real) & (predicoes == previsto)).astype(int), minlength=n_grupos_teste))
contagens_grupos = np.stack(contagens_grupos, axis=1)
def acc_f1_contagens(c):
    tn_b, fp_b, fn_b, tp_b = c
    acc_b = (tn_b + tp_b) / c.sum()
    f1_b = .5 * (2 * tn_b / (2 * tn_b + fp_b + fn_b) +
                 2 * tp_b / (2 * tp_b + fp_b + fn_b))
    return acc_b, f1_b
rng_bootstrap = np.random.default_rng(2026)
reamostragens = []
for _ in range(1000):
    sorteio = rng_bootstrap.integers(0, n_grupos_teste, n_grupos_teste)
    c = contagens_grupos[sorteio].sum(axis=0)
    acc_b, f1_b = acc_f1_contagens(c[:4])
    _, f1_log_b = acc_f1_contagens(c[4:])
    reamostragens.append([acc_b, f1_b, f1_b - f1_log_b])
limites = np.quantile(reamostragens, [.025, .975], axis=0)
intervalos = pd.DataFrame({'medida': ['Acurácia MLP', 'F1-macro MLP', 'Diferença F1: MLP − logística'],
    'inferior_95': limites[0], 'superior_95': limites[1]})
display(intervalos.round(4))
intervalos.to_csv(SAIDA / 'resultados' / 'intervalos_bootstrap_componentes.csv', index=False)
''')
code('''
matriz_confusao = confusion_matrix(y_teste, avaliacao_principal['predito'], labels=[0, 1])
fig, eixos = plt.subplots(1, 2, figsize=(11, 4))
for ax, matriz, titulo, percentual in [
    (eixos[0], matriz_confusao, 'Contagem de autos', False),
    (eixos[1], matriz_confusao / matriz_confusao.sum(axis=1, keepdims=True) * 100,
     'Percentual dentro da classe real', True)]:
    ax.imshow(matriz, cmap='Blues', vmin=0, vmax=100 if percentual else matriz.max())
    for i in range(2):
        for j in range(2):
            texto = f'{matriz[i, j]:.1f}%' if percentual else f'{matriz[i, j]:,}'
            ax.text(j, i, texto, ha='center', va='center',
                    color='white' if matriz[i, j] > (50 if percentual else matriz.max()/2) else 'black')
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['sem vínculo', 'com vínculo'],
           yticklabels=['sem vínculo', 'com vínculo'], xlabel='Previsto', ylabel='Registrado', title=titulo)
fig.suptitle('MLP principal — matriz de confusão no teste por componentes', y=1.03)
figura('06_matriz_confusao')
tn, fp, fn, tp = map(int, matriz_confusao.ravel())
display(Markdown(f'Falsos positivos: **{fp:,}**; falsos negativos: **{fn:,}**. '
    'O rótulo observado é o vínculo na base. Divergência com a predição não comprova erro administrativo. '
    'Os custos desses erros dependeriam de um uso operacional ainda não validado.'))
''')
code('''
fig, eixos = plt.subplots(1, 2, figsize=(11, 4))
for nome, prob, estilo in [('MLP', avaliacao_principal['probabilidade'], '-'),
                         ('Logística', prob_logistica, '--')]:
    fpr, tpr, _ = roc_curve(y_teste, prob)
    precisao, revocacao, _ = precision_recall_curve(y_teste, prob)
    eixos[0].plot(fpr, tpr, estilo, label=f'{nome}: AUC={roc_auc_score(y_teste, prob):.3f}')
    eixos[1].plot(revocacao, precisao, estilo, label=f'{nome}: AP={average_precision_score(y_teste, prob):.3f}')
eixos[0].plot([0, 1], [0, 1], ':', color='gray', label='Referência aleatória')
eixos[1].axhline(y_teste.mean(), linestyle=':', color='gray', label=f'Prevalência={y_teste.mean():.3f}')
eixos[0].set(xlabel='Taxa de falsos positivos', ylabel='Taxa de verdadeiros positivos', title='Curva ROC')
eixos[1].set(xlabel='Recall', ylabel='Precisão', title='Curva precisão-recall')
for ax in eixos:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=9)
    ax.grid(alpha=.2)
figura('07_roc_precisao_recall')
''')
md('''
## 10. Resultados dos testes de robustez

As comparações abaixo descrevem experiências diferentes. A ablação usa exatamente os mesmos autos de teste principal. O ensaio temporal usa outra população, e suas diferenças não podem ser atribuídas exclusivamente ao tempo. Nenhum desses resultados substitui retrospectivamente a definição do modelo principal.
''')
code('''
avaliacao_temporal = test(modelo_temporal, device,
    criar_loader(matrizes_temporais['teste'], alvos_temporais['teste']), pesos_temporais)
metricas_temporais = metricas(alvos_temporais['teste'], avaliacao_temporal['predito'],
                             avaliacao_temporal['probabilidade'])
classe_temporal = int(np.bincount(alvos_temporais['treino'], minlength=2).argmax())
pred_baseline_temporal = np.full_like(alvos_temporais['teste'], classe_temporal)
metricas_baseline_temporal = metricas(alvos_temporais['teste'], pred_baseline_temporal,
    np.full(len(pred_baseline_temporal), float(classe_temporal)))
display(pd.DataFrame({'MLP temporal': metricas_temporais,
                      'Majoritária temporal': metricas_baseline_temporal}).T.round(4))
delta_ab_acc = resultados['MLP sem apreensão']['acuracia'] - resultados['MLP principal']['acuracia']
delta_ab_f1 = resultados['MLP sem apreensão']['f1_macro'] - resultados['MLP principal']['f1_macro']
display(Markdown(f'Sem apreensão, a acurácia muda **{delta_ab_acc * 100:+.2f} pontos percentuais** '
    f'e o F1-macro muda **{delta_ab_f1:+.4f}** no mesmo teste. '
    'Essa comparação quantifica a sensibilidade ao atributo; outros vínculos posteriores ao evento podem continuar presentes.'))
display(Markdown(f'No teste temporal de 2025, a MLP alcança **{metricas_temporais["acuracia"]:.2%}** '
    f'de acurácia e **{metricas_temporais["f1_macro"]:.4f}** de F1-macro, contra '
    f'**{metricas_baseline_temporal["acuracia"]:.2%}** de acurácia da referência majoritária. '
    'O resultado é específico da coorte e do snapshot.'))
pd.DataFrame({'MLP temporal': metricas_temporais,
    'Majoritária temporal': metricas_baseline_temporal}).T.to_csv(SAIDA / 'resultados' / 'metricas_teste_temporal.csv')
''')
md('''
## 11. Persistência do pipeline e conferências

Salvamos os pesos da MLP principal e, separadamente, um JSON com **todo o estado do pré-processamento**: escala numérica, categorias, vocabulário de biomas e ordem dos atributos. Uma rede nova e um preparador reconstruído devem reproduzir os escores no teste. Não basta carregar pesos mantendo dados transformados em memória.
''')
code('''
salvar_json(preparador.to_dict(), SAIDA / 'artefatos' / 'preprocessamento.json')
torch.save({k: v.detach().cpu() for k, v in modelo.state_dict().items()},
           SAIDA / 'artefatos' / 'mlp_ibama_final.pt')
prep_recarregado = PreparadorTabular.from_dict(json.loads(
    (SAIDA / 'artefatos' / 'preprocessamento.json').read_text(encoding='utf-8')))
x_recarregado = prep_recarregado.transform(df.iloc[idx_teste])
assert np.array_equal(x_recarregado, matrizes['teste'])
modelo_recarregado = Net(len(prep_recarregado.nomes_atributos)).to(device)
modelo_recarregado.load_state_dict(torch.load(SAIDA / 'artefatos' / 'mlp_ibama_final.pt',
                                             map_location=device, weights_only=True))
avaliacao_recarregada = test(modelo_recarregado, device,
    criar_loader(x_recarregado, alvos['teste']), pesos)
assert np.allclose(avaliacao_principal['probabilidade'], avaliacao_recarregada['probabilidade'], atol=1e-7)
assert np.array_equal(avaliacao_principal['predito'], avaliacao_recarregada['predito'])
# A perda deve ser invariável ao particionamento em mini-batches, salvo arredondamento.
loader_alternativo = DataLoader(TensorDataset(torch.from_numpy(matrizes['teste']),
    torch.from_numpy(alvos['teste'])), batch_size=777, shuffle=False)
avaliacao_alternativa = test(modelo_recarregado, device, loader_alternativo, pesos)
assert np.isclose(avaliacao_alternativa['perda'], avaliacao_principal['perda'], rtol=1e-6)
print('Pipeline reconstruído do disco: atributos, escores e classes conferem.')
print('Perda ponderada: invariância ao tamanho do lote conferida.')

def resumo_divisao(particoes):
    return {nome: {'autos': len(idx), 'grupos': len(np.unique(grupos[idx])),
        'sha256_identidades_ordenadas': hashlib.sha256(
            '\\n'.join(sorted(df.iloc[idx].auto_id)).encode()).hexdigest()}
        for nome, idx in particoes.items()}

manifesto = {'dataset': 'Fiscalização — Auto de Infração (Ibama)',
    'url_zip': URL_ZIP, 'sha256_zip': hash_observado,
    'bytes_zip': bytes_zip_origem, 'anos': ANOS,
    'tipo_entrada': tipo_entrada, 'sha256_entrada': hash_entrada,
    'atualizacao_fonte': sorted(brutos.ULTIMA_ATUALIZACAO_RELATORIO.dropna().unique().tolist()),
    'min_data_auto': str(df.data_auto.min()), 'max_data_auto': str(df.data_auto.max()),
    'registros_brutos': len(brutos), 'registros_elegiveis': len(df),
    'fluxo_elegibilidade': fluxo, 'qualidade_numerica': qualidade_numerica,
    'duplicados_identidade': duplicados_id, 'repeticoes_atributos_alvo': repeticoes_atributos,
    'origem_registros': df.TP_ORIGEM_REGISTRO_AUTO.fillna('NA').value_counts().to_dict(),
    'particoes_principais': resumo_divisao(PARTICOES),
    'particoes_temporais': resumo_divisao(PARTICOES_TEMPORAIS),
    'intersecoes_componentes': 0, 'versoes': VERSOES,
    'execucao_utc': datetime.now(timezone.utc).isoformat(),
    'configuracao': {'seed_principal': SEED, 'sementes_validacao': SEMENTES_VALIDACAO,
        'epocas_maximas': EPOCAS, 'paciencia': PACIENCIA, 'min_delta_f1': MIN_DELTA,
        'lote_treino': LOTE, 'selecao': 'F1-macro validação', 'limiar': .5,
        'arquitetura': [len(preparador.nomes_atributos), 128, 64, 2]},
    'hashes_artefatos': {p.name: sha256_arquivo(p) for p in (SAIDA / 'artefatos').iterdir() if p.is_file()}}
resumo_resultados = {'principal': resultados, 'perda_mlp_ponderada': avaliacao_principal['perda'],
    'perda_mlp_sem_pesos': avaliacao_principal['perda_sem_pesos'],
    'matriz_confusao': matriz_confusao.tolist(), 'n_teste': len(y_teste),
    'treinamento_principal': resumo_principal, 'sementes_validacao': resumos_sementes,
    'treinamento_ablacao': resumo_sem_apreensao, 'treinamento_temporal': resumo_temporal,
    'temporal': metricas_temporais, 'baseline_temporal': metricas_baseline_temporal,
    'perda_temporal_ponderada': avaliacao_temporal['perda'],
    'delta_ablacao_acuracia_pp': delta_ab_acc * 100, 'delta_ablacao_f1_macro': delta_ab_f1,
    'intervalos_bootstrap_componentes': intervalos.to_dict(orient='records'),
    'recarregamento_equivalente': True, 'perda_invariante_ao_lote': True}
salvar_json(manifesto, SAIDA / 'dados' / 'manifesto_snapshot.json')
salvar_json(resumo_resultados, SAIDA / 'resultados' / 'resumo_resultados.json')
salvar_json(VERSOES, SAIDA / 'resultados' / 'ambiente_execucao.json')
print('Manifesto e resultados salvos sem identificadores individuais ou dados pessoais.')
''')
md('''
## 12. Reflexão sobre o processo e limitações

O desenvolvimento exigiu mais cuidado com a preparação e com o desenho da avaliação do que com a dimensão da rede. O ZIP reúne arquivos anuais, decimais brasileiros, ausências frequentes e registros de sistemas diferentes. Identificar os campos de situação do SICAFI e do AI-e evitou tratar a falta do identificador antigo como ausência de identidade. A exclusão passou a ser documentada, e o agrupamento por componentes evitou que ações e processos identificados atravessassem as partições. Outra dificuldade foi garantir que categorias e escala fossem aprendidas apenas no treino e que a perda ponderada tivesse a mesma definição em todas as avaliações.

Os ajustes empregados foram definidos no protocolo: representação logarítmica, indicadores de ausência, categorias desconhecidas, pesos de classe, Dropout, penalização L2, redução da taxa de aprendizado, parada antecipada e restauração da melhor época. Não se afirma que cada ajuste foi superior a sua ausência, pois isso exigiria ablações adicionais. A análise de sobreajuste deve considerar as curvas executadas e as diferenças entre treino e validação, e a análise de subajuste exigiria também comparar capacidade e alternativas. Proximidade entre curvas, isoladamente, não prova que nenhum dos problemas exista.

Na época 24, restaurada pelo F1-macro de validação, a acurácia foi de 89,08% no treino e 88,06% na validação, com perdas ponderadas de 0,2457 e 0,2819, respectivamente. A perda de treino continuou diminuindo enquanto a validação se estabilizou; essa diferença sugere algum sobreajuste, de magnitude limitada nas métricas observadas. A parada antecipada encerrou o treino na época 32 e restaurou a época 24. Não há evidência clara de subajuste acentuado nessas curvas, mas não foi realizado um estudo de capacidade que permita descartá-lo. Essas conclusões descrevem o experimento executado, sem afirmar que a regularização eliminou todos os problemas de generalização.

A experiência evidencia que resultado reproduzível requer definir a população, preservar o snapshot, separar registros relacionados e manter o pré-processamento junto aos pesos. A comparação com uma solução linear também permite avaliar se a complexidade adicional da MLP trouxe ganho neste experimento. Os experimentos documentados delimitam as conclusões, sem atribuir ao trabalho experiências ou testes não realizados.

**Limitações materiais:** ausência de vínculo não é ausência comprovada de embargo; histórico de atualizações não é reconstruído; o filtro usa a situação no snapshot, incluindo cancelamentos posteriores; identificadores ausentes limitam o agrupamento; não há validação externa dos rótulos; classes e registros mudam entre anos; dados públicos observados refletem práticas e cobertura de registro, sem representar necessariamente todas as infrações ocorridas. Escores não são pareceres e não foram calibrados para uso operacional. O resultado não autoriza decisões sobre pessoas ou processos.
''')
code("""
m = resultados['MLP principal']
baseline = resultados['Classe majoritária']
ganho_pp = (m['acuracia'] - baseline['acuracia']) * 100
dif_log_f1 = m['f1_macro'] - resultados['Regressão logística']['f1_macro']
display(Markdown(f'''### Síntese dos resultados efetivamente executados

A MLP principal obteve **{m['acuracia']:.2%} de acurácia**, **{m['f1_macro']:.4f} de F1-macro**
e **{m['recall_positivo']:.2%} de recall positivo** no teste separado por componentes
({len(y_teste):,} autos). A perda ponderada foi **{avaliacao_principal['perda']:.4f}**.
A referência majoritária obteve **{baseline['acuracia']:.2%}**, diferença de **{ganho_pp:+.2f} pontos percentuais**.
Em relação à regressão logística, a diferença de F1-macro da MLP foi **{dif_log_f1:+.4f}**;
o intervalo condicional por componentes para essa diferença está na seção 9.1.

O critério de acurácia de pelo menos 70% do enunciado foi **{'atingido' if m['acuracia'] >= .70 else 'não atingido'}**.
Isso não substitui a avaliação docente de carregamento, arquitetura e treinamento.
A conclusão se restringe à classificação retrospectiva da presença de vínculo no snapshot declarado.
Não há demonstração de necessidade jurídica do embargo, antecipação de decisões futuras ou desempenho de produção.
'''))
""")
md('''
## 13. Rastreabilidade da entrega e referências

| Requisito | Evidência no notebook |
|---|---|
| Nome, e-mail e link no primeiro bloco | Capa |
| Carregamento e manipulação dos dados | Seções 3–6 |
| Rede neural sem convolução | Seção 7, classe `Net` |
| Treinamento | Seção 8: mini-batches, backpropagation, otimizador, scheduler e checkpoint |
| Acurácia e perda | Seções 8–10 e síntese executada |
| Reflexão após treinamento | Seção 12 |
| Dataset relacionado ao Ibama | Recurso oficial e manifesto do snapshot |
| Estrutura do notebook 4.6 | `DataLoader` → `Net` → `train`/`test` → Adam/StepLR → avaliação → `state_dict` |
| GitHub, pasta `Trabalho Final` | Pasta de entrega indicada abaixo |

**Pasta de entrega no GitHub:**
https://github.com/MRCahu/RNA-e-Deep-Learning---CESAR-School-2026.01-A/tree/main/Trabalho%20Final

**Referências técnicas e de dados**

1. Ibama — [conjunto de dados](https://dados.gov.br/dados/conjuntos-dados/fiscalizacao-auto-de-infracao) e [recurso de autos](https://dadosabertos.ibama.gov.br/dataset/fiscalizacao-auto-de-infracao/resource/b2aba344-95df-43c0-b2ba-f4353cfd9a00).
2. Ibama — [Tutorial de autos, embargos, apreensões, suspensões e destruições](https://www.gov.br/ibama/pt-br/servicos/consultas/autuacoes-e-embargos/areas-embargadas/2025-10-10_tutorial_autos_embargos_apreensoes_suspensoes_e_destruicoes_a_b.pdf).
3. Material da disciplina — [4.6: pipeline completo no MNIST](https://drive.google.com/file/d/1U6PmIXTCLTO_ZjCOWUyQuius1CUf-U8x/view), referência de estrutura adaptada ao problema tabular; os exercícios de MNIST não são resultados deste trabalho.
4. PyTorch — [NLLLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.NLLLoss.html), [reprodutibilidade](https://docs.pytorch.org/docs/stable/notes/randomness.html) e [salvamento de modelos](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).
5. scikit-learn — [vazamento e pré-processamento](https://scikit-learn.org/stable/common_pitfalls.html), [divisão por grupos](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html), [regressão logística](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) e [métricas](https://scikit-learn.org/stable/modules/model_evaluation.html).

**Autoria e apoio:** consolidação técnica e revisão de código com assistência de IA (Codex), sob responsabilidade e validação de Mauro Roberto Barbosa Cahu. Os dois notebooks anteriores foram usados como referências e preservados; seus resultados não foram copiados como saídas desta versão. Todas as saídas numéricas desta versão são produzidas por suas próprias células.
''')

for i, cell in enumerate(cells):
    cell.id = f'ibama-{i:03d}-' + hashlib.sha256(cell.source.encode()).hexdigest()[:8]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name': 'Python 3.11', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3.11.9'},
    'colab': {'provenance': [], 'toc_visible': True}})
nbf.validate(nb)
nbf.write(nb, DEST)
print(f'Notebook gerado: {DEST} | {len(cells)} células')
