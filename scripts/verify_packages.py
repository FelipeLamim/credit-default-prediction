#!/usr/bin/env python3
"""Testa arquivos locais extraídos: manifesto, ambiente, modelos e compilação Overleaf."""
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=ROOT.parent / 'entregaveis')
parser.add_argument('--record', type=Path, help='Registro JSON; padrão: pasta de entregáveis.')
args = parser.parse_args()
output = args.output.resolve()
record = args.record or output / 'verificacao_pacotes.json'
checks = []


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command, cwd):
    result = subprocess.run(command, cwd=cwd, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"Falhou {' '.join(command)}:\n{result.stdout}")
    return result.stdout


def extract(archive, destination):
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None, 'ZIP corrompido'
        for name in bundle.namelist():
            path = Path(name)
            assert not path.is_absolute() and '..' not in path.parts, name
            assert not any(part in {'.git', '.venv', 'venv', '__pycache__', '.pytest_cache',
                                   '.cache', 'backups', '.env'} for part in path.parts), name
            assert not name.endswith(('.pyc', '.aux', '.log', '.out', '.fls', '.fdb_latexmk',
                                      '.synctex.gz', '.pem', '.key')), name
        bundle.extractall(destination)
        return len(bundle.namelist())


with tempfile.TemporaryDirectory(prefix='credit_delivery_check_') as temporary:
    temporary = Path(temporary)
    overleaf = temporary / 'overleaf'
    submission = temporary / 'submission'
    overleaf_entries = extract(output / 'Overleaf_Supervisionado_Final.zip', overleaf)
    submission_entries = extract(output / 'Submissao_Supervisionado_Final.zip', submission)
    checks.append('Integridade ZIP e ausência de caminhos absolutos, caches, venv, Git, backups e intermediários.')
    project = submission / 'credit-default-prediction'
    manifest = json.loads((submission / 'SUBMISSION_MANIFEST.json').read_text())
    for name, expected in manifest.items():
        assert sha(submission / name) == expected, name
    assert {str(p.relative_to(submission)) for p in submission.rglob('*') if p.is_file()} == set(manifest) | {'SUBMISSION_MANIFEST.json'}
    checks.append(f'Manifesto SHA-256 de {len(manifest)} arquivos conferido integralmente.')
    assert sha(submission / 'Relatorio_Supervisionado_Final.pdf') == sha(output / 'Relatorio_Supervisionado_Final.pdf')
    assert sha(submission / 'Relatorio_Supervisionado_Final.pdf') == json.loads((submission / 'pdf_review.json').read_text())['pdf_sha256']
    checks.append('PDF distribuído idêntico ao PDF revisado e incluído no projeto.')
    print('Compilando o export Overleaf extraído...', flush=True)
    run(['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error', 'main.tex'], overleaf)
    log = (overleaf / 'main.log').read_text(errors='replace')
    assert not re.search(r'Overfull|Underfull|undefined|LaTeX Warning', log), 'Avisos no LaTeX extraído'
    original_text = run(['pdftotext', str(submission / 'Relatorio_Supervisionado_Final.pdf'), '-'], temporary)
    exported_text = run(['pdftotext', str(overleaf / 'main.pdf'), '-'], temporary)
    assert original_text == exported_text, 'Conteúdo compilado do export difere do PDF revisado'
    info = run(['pdfinfo', str(overleaf / 'main.pdf')], temporary)
    pages = int(re.search(r'Pages:\s+(\d+)', info).group(1))
    review = json.loads((submission/'pdf_review.json').read_text())
    assert pages == review['pages']
    assert review['content_pages'] <= 15
    for name,expected in review['source_sha256'].items():
        assert sha(submission/'relatorio'/name) == expected
    # Entradas da compilação precisam estar no export ou no sistema TeX, nunca no repositório original.
    assert str(ROOT) not in (overleaf / 'main.fls').read_text(), 'Dependência externa ao export'
    checks.append(f'Overleaf compilado isoladamente: {pages} páginas, texto idêntico, sem avisos ou dependência do repositório original.')
    print('Sincronizando e verificando o projeto extraído...', flush=True)
    sync = run(['uv', 'sync', '--frozen', '--offline'], project)
    tests = run(['uv', 'run', '--offline', 'pytest', '-q'], project)
    assert re.search(r'\d+ passed',tests), tests
    assert not (project/'report').exists()
    protected = {p:sha(p) for folder in ['models','results/predictions'] for p in (project/folder).rglob('*') if p.is_file()}
    protected.update({project/name:sha(project/name) for name in ['results/selection_frozen.json','results/final_metrics.csv','results/final_decisions.csv']})
    run(['uv','run','--offline','python','src/main.py','render'],project)
    for path,expected in protected.items():
        assert sha(path)==expected, str(path.relative_to(project))
    assert not (project/'report').exists()
    checks.append('Render executado sem fonte LaTeX, sem alterar modelos, seleção, previsões ou métricas finais.')
    verify = run(['uv', 'run', '--offline', 'python', 'src/main.py', 'verify'], project)
    assert json.loads((project / 'results/verification.json').read_text())['passed']
    final = run(['uv', 'run', '--offline', 'python', 'src/main.py', 'final'], project)
    assert 'mesma seleção' in final
    guard = subprocess.run(['uv', 'run', '--offline', 'python', 'src/main.py', 'all'], cwd=project,
                           text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert guard.returncode == 2 and 'já foi finalizada' in guard.stdout
    checks.append('Projeto extraído: uv sync --frozen --offline, testes, render sem LaTeX, verify, final idempotente e proteção contra sobrescrita de all aprovados.')
    result = {'passed': True, 'checked_at_utc': datetime.now(timezone.utc).isoformat(),
              'overleaf_entries': overleaf_entries, 'submission_entries': submission_entries,
              'pdf_pages': pages, 'checks': checks, 'pytest_output': tests.strip(),
              'scope': 'Verifica os artefatos executados e sua portabilidade; não repete as buscas e todos os ajustes.'}
record.parent.mkdir(parents=True, exist_ok=True)
record.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print('\n'.join('OK: ' + item for item in checks))
print(record)
