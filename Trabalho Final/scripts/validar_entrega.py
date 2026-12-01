"""Verificações externas de integridade, execução e resultados da entrega."""
from pathlib import Path
import hashlib
import json
import math
import sys
import nbformat
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
CHECKS = []

def check(nome, condicao, evidencia):
    CHECKS.append({'verificacao': nome, 'aprovada': bool(condicao), 'evidencia': evidencia})
    if not condicao:
        raise AssertionError(nome + ': ' + str(evidencia))

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    notebook_path = ROOT / 'Trabalho_Final_IBAMA_MLP_Mauro_Cahu_Final.ipynb'
    nb = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(nb)
    check('Formato nbformat válido', True, str(nb.nbformat))
    source = '\n'.join(c.source for c in nb.cells)
    code = [c for c in nb.cells if c.cell_type == 'code']
    for c in code:
        compile(c.source, '<celula>', 'exec')
    check('Sintaxe das células', True, len(code))
    check('Execução sequencial completa', [c.execution_count for c in code] == list(range(1, len(code) + 1)),
          [c.execution_count for c in code])
    errors = [o for c in code for o in c.outputs if o.output_type == 'error']
    check('Ausência de erros de execução', not errors, len(errors))
    warnings = [''.join(o.get('text', '')) for c in code for o in c.outputs
                if o.output_type == 'stream' and o.get('name') == 'stderr']
    check('Sem falha de convergência', not any('ConvergenceWarning' in w for w in warnings), warnings)
    check('Primeiro bloco solicitado pelo professor', all(x in nb.cells[0].source
        for x in ['Mauro Roberto Barbosa Cahu', 'mrbc@cesar.school', 'https://dados.gov.br/']), nb.cells[0].id)
    check('Arquitetura sem convolução', 'nn.Conv' not in source, 'MLP 128 → 64 → 2')
    check('Reflexão após treinamento', source.index('## 12. Reflexão') > source.index('def train('),
          'Seção 12')
    portable_cells = [c for c in code if c.metadata.get('validacao_portabilidade')]
    portability = portable_cells[0].metadata['validacao_portabilidade'] if portable_cells else None
    if portability is not None:
        check('Prova de portabilidade corresponde ao carregamento entregue',
              len(portable_cells) == 1 and hashlib.sha256(portable_cells[0].source.encode('utf-8')).hexdigest()
              == portability['sha256_codigo_carregamento'], portability['sha256_codigo_carregamento'])
    result = json.loads((ROOT / 'resultados' / 'resumo_resultados.json').read_text(encoding='utf-8'))
    manifest = json.loads((ROOT / 'dados' / 'manifesto_snapshot.json').read_text(encoding='utf-8'))
    meta = json.loads((ROOT / 'fontes' / 'recorte_proveniencia.json').read_text(encoding='utf-8'))
    check('Hash do recorte congelado', sha256(ROOT / 'dados' / meta['arquivo_recorte']) == meta['sha256_recorte'],
          meta['sha256_recorte'])
    check('Origem do recorte', meta['sha256_zip_origem'] == manifest['sha256_zip'], manifest['sha256_zip'])
    prep = json.loads((ROOT / 'artefatos' / 'preprocessamento.json').read_text(encoding='utf-8'))
    check('Ajuste do preparador somente no treino', prep['n_ajuste'] == manifest['particoes_principais']['treino']['autos'],
          prep['n_ajuste'])
    proibidas = ['CD_TERMOS_EMBARGOS', 'SIT_CANCELADO', 'NUM_PROCESSO', 'SEQ_', 'DES_STATUS_FORMULARIO']
    check('Atributos sem alvo e identificadores', not any(any(p in f for p in proibidas) for f in prep['nomes_atributos']),
          len(prep['nomes_atributos']))
    check('Partições sem interseção de componentes', manifest['intersecoes_componentes'] == 0, 0)
    check('Partições cobrem a coorte', sum(x['autos'] for x in manifest['particoes_principais'].values()) ==
          manifest['registros_elegiveis'], manifest['particoes_principais'])
    check('Pipeline recarregado do disco', result['recarregamento_equivalente'], True)
    check('Definição da perda independe dos lotes', result['perda_invariante_ao_lote'], True)
    arrays = np.load(ROOT / 'resultados' / 'auditoria_teste.npz', allow_pickle=False)
    y, pred, prob = arrays['verdadeiro'], arrays['predito'], arrays['escore']
    check('Classes por escore', np.array_equal(pred, (prob >= .5).astype(int)), len(pred))
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())
    check('Matriz de confusão independente', result['matriz_confusao'] == [[tn, fp], [fn, tp]], [[tn, fp], [fn, tp]])
    independent = {'acuracia': (tn + tp) / len(y), 'precisao_positiva': tp / (tp + fp),
        'recall_positivo': tp / (tp + fn),
        'f1_macro': .5 * (2 * tn / (2 * tn + fp + fn) + 2 * tp / (2 * tp + fp + fn))}
    check('Métricas principais recomputadas', all(math.isclose(v, result['principal']['MLP principal'][k], abs_tol=1e-12)
          for k, v in independent.items()), independent)
    check('Tamanho do teste', len(y) == result['n_teste'] == manifest['particoes_principais']['teste']['autos'], len(y))
    primeira_execucao = ROOT / 'fontes' / 'execucao_zip_original.json'
    if primeira_execucao.is_file():
        primeira = json.loads(primeira_execucao.read_text(encoding='utf-8'))
        check('Coorte equivalente: ZIP e recorte', primeira['coorte'] == manifest['registros_elegiveis'], primeira['coorte'])
        check('Partições equivalentes: ZIP e recorte', all(
            primeira['particoes'][nome]['autos'] == dados['autos'] and
            primeira['particoes'][nome]['grupos'] == dados['grupos']
            for nome, dados in manifest['particoes_principais'].items()), 'Contagens e componentes por partição')
        check('Matriz equivalente: ZIP e recorte', primeira['matriz_confusao'] == result['matriz_confusao'],
              result['matriz_confusao'])
        check('Métricas equivalentes: ZIP e recorte', all(math.isclose(valor,
            result['principal'][nome][metrica], abs_tol=1e-12)
            for nome, metricas in primeira['principal'].items() for metrica, valor in metricas.items()),
              'Todos os quatro modelos do teste principal')
        check('Métricas temporais equivalentes: ZIP e recorte', all(math.isclose(valor,
            result['temporal'][metrica], abs_tol=1e-12) for metrica, valor in primeira['temporal'].items()),
              'Todas as métricas do teste temporal')
    history = pd.read_csv(ROOT / 'resultados' / 'historico_principal.csv')
    best, epoch = -1., None
    for row in history.itertuples():
        if row.f1_macro_validacao > best + manifest['configuracao']['min_delta_f1']:
            best, epoch = row.f1_macro_validacao, row.epoca
    check('Restauração da época pelo critério declarado', epoch == result['treinamento_principal']['melhor_epoca'], epoch)
    check('Validação do estado restaurado', math.isclose(best, result['treinamento_principal']['f1_macro_validacao'], abs_tol=1e-10), best)
    weights = torch.load(ROOT / 'artefatos' / 'mlp_ibama_final.pt', map_location='cpu', weights_only=True)
    check('Pesos compatíveis com o esquema salvo', weights['fc1.weight'].shape == (128, len(prep['nomes_atributos'])) and
          weights['fc2.weight'].shape == (64, 128) and weights['fc3.weight'].shape == (2, 64),
          {k: list(v.shape) for k, v in weights.items()})
    for name, expected in manifest['hashes_artefatos'].items():
        check('Integridade do artefato ' + name, sha256(ROOT / 'artefatos' / name) == expected, expected)
    original_hashes = json.loads((ROOT / 'fontes' / 'originais_sha256.json').read_text(encoding='utf-8'))
    originals_present = 0
    for name, expected in original_hashes.items():
        p = ROOT.parent / name
        if p.is_file():
            originals_present += 1
            check('Original preservado: ' + name, sha256(p) == expected, expected)
    check('Arquivos abaixo do limite comum do GitHub', all(p.stat().st_size < 100 * 1024 ** 2
        for p in ROOT.rglob('*') if p.is_file() and '.venv' not in p.parts), '100 MiB por arquivo')
    payload = {'status': 'aprovado_nas_verificacoes_executadas', 'notebook_sha256': sha256(notebook_path),
        'total_verificacoes': len(CHECKS), 'originais_locais_verificados': originals_present,
        'validacao_portabilidade': portability,
        'verificacoes': CHECKS, 'escopo_publicacao': 'Este script verifica os arquivos locais; a publicação é conferida separadamente no GitHub',
        'limites': ['Inspeção visual registrada separadamente após renderização.',
            'Validação externa de rótulos e uso prospectivo não foram demonstrados.',
            'A autoria e a reflexão pessoal permanecem sob responsabilidade do integrante.']}
    (ROOT / 'resultados' / 'validacao_entrega.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': payload['status'], 'verificacoes': len(CHECKS),
        'originais_preservados': originals_present, 'metricas': independent}, indent=2, ensure_ascii=False))

if __name__ == '__main__':
    main()
