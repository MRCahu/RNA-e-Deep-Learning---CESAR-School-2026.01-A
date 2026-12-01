"""Cria entrada congelada compacta, preservando campos e relações necessários.

O ZIP original é somente lido. Identificadores operacionais recebem hash;
vínculos e unidade de conservação viram marcadores de presença.
"""
from pathlib import Path
import gzip
import hashlib
import io
import json
import os
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ZIP = Path(os.environ.get('IBAMA_ZIP', str(ROOT.parent / 'auto_infracao_csv.zip')))
SHA = '0dd7885adad5d782a321db3387733050f516c14aa10db60b00490d12bf520a6c'
OUT = ROOT / 'dados' / 'recorte_modelagem_2015_2026.csv.gz'
META = ROOT / 'fontes' / 'recorte_proveniencia.json'

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    assert sha256(ZIP) == SHA
    notebook = json.loads((ROOT / 'Trabalho_Final_IBAMA_MLP_Mauro_Cahu_Final.ipynb').read_text(encoding='utf-8'))
    import ast
    tree = ast.parse(next(c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
        for c in notebook['cells'] if c['cell_type'] == 'code' and
        'COLUNAS_ATRIBUTOS =' in ''.join(c['source'])))
    scope = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in
            {'COLUNAS_ATRIBUTOS', 'COLUNAS_AUDITORIA', 'COLUNAS'} for t in node.targets):
            exec(compile(ast.Module(body=[node], type_ignores=[]), '<colunas>', 'exec'), scope)
    columns = scope['COLUNAS']
    parts = []
    with zipfile.ZipFile(ZIP) as z:
        for year in range(2015, 2027):
            part = pd.read_csv(z.open(f'auto_infracao_{year}.csv'), sep=';', dtype='string',
                               encoding='utf-8', usecols=columns, low_memory=False)
            part['arquivo_ano'] = year
            parts.append(part)
    raw = pd.concat(parts, ignore_index=True)
    for col in columns:
        raw[col] = raw[col].str.strip().replace('', pd.NA)
    keys = ['SEQ_AUTO_INFRACAO', 'NUM_AUTO_INFRACAO', 'SER_AUTO_INFRACAO',
            'SEQ_ACAO_FISCALIZATORIA', 'NUM_PROCESSO']
    for col in keys:
        values = raw[col].dropna().unique()
        mapping = {v: hashlib.sha256((col + ':' + v).encode('utf-8')).hexdigest()[:32] for v in values}
        assert len(set(mapping.values())) == len(mapping), 'Colisão de identificadores codificados.'
        raw[col] = raw[col].map(mapping).astype('string')
    presence = ['CD_TERMOS_APREENSAO', 'CD_TERMOS_EMBARGOS', 'UNIDADE_CONSERVACAO']
    for col in presence:
        raw[col] = raw[col].where(raw[col].isna(), 'PRESENTE')
    with OUT.open('wb') as stream:
        with gzip.GzipFile(filename='', mode='wb', fileobj=stream, mtime=0, compresslevel=9) as gz:
            with io.TextIOWrapper(gz, encoding='utf-8', newline='') as text:
                raw[columns + ['arquivo_ano']].to_csv(text, sep=';', index=False, lineterminator='\n')
    metadata = {'versao': 1, 'sha256_zip_origem': SHA,
        'url_zip_origem': 'https://stibamadadosabertosprd.blob.core.windows.net/dados-abertos/dados/SIFISC/auto_infracao/auto_infracao/auto_infracao_csv.zip',
        'arquivo_recorte': OUT.name, 'sha256_recorte': sha256(OUT),
        'bytes_recorte': OUT.stat().st_size, 'registros_antes_elegibilidade': len(raw),
        'colunas': columns + ['arquivo_ano'], 'anos': list(range(2015, 2027)),
        'identificadores_com_sha256_128bits_por_campo': keys, 'campos_substituidos_por_presenca': presence,
        'operacoes': ['Seleção de colunas e anos', 'Normalização de espaços e vazios',
            'SHA-256 truncado em 128 bits por campo, com verificação de colisões e preservação de igualdade',
            'Preservação de presença/ausência para vínculos e UC',
            'CSV gzip com cabeçalho temporal determinístico'],
        'observacao': 'Recorte derivado para reexecução. Não contém nome ou CPF/CNPJ. Não se afirma anonimização absoluta. A sequência de linhas e as relações necessárias à divisão são preservadas.'}
    META.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: metadata[k] for k in ['registros_antes_elegibilidade', 'bytes_recorte', 'sha256_recorte']}, indent=2))

if __name__ == '__main__':
    main()
