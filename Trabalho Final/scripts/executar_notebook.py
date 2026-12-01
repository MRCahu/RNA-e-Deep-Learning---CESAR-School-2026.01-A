"""Executa o notebook em kernel limpo com o Python que chamou este script."""
import os
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'Trabalho_Final_IBAMA_MLP_Mauro_Cahu_Final.ipynb'

def main():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    manager = KernelManager(kernel_name='python3')
    manager.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
    def mostrar_inicio(cell, cell_index):
        if cell.cell_type == 'code':
            print(f'Executando célula {cell_index + 1}: {cell.source.splitlines()[0][:100]}', flush=True)
    def salvar_progresso(cell, cell_index, execute_reply):
        nbformat.write(notebook, NOTEBOOK)
        print(f'Concluída célula {cell_index + 1}', flush=True)
    client = NotebookClient(notebook, km=manager, timeout=1800,
        resources={'metadata': {'path': str(ROOT)}}, allow_errors=False,
        on_cell_start=mostrar_inicio, on_cell_executed=salvar_progresso)
    os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
    try:
        client.execute(cwd=str(ROOT))
    finally:
        nbformat.write(notebook, NOTEBOOK)
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    nbformat.validate(notebook)
    print('EXECUÇÃO INTEGRAL CONCLUÍDA:', NOTEBOOK, flush=True)

if __name__ == '__main__':
    main()
