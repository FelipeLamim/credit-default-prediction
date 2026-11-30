#!/usr/bin/env python3
"""Monta entrega local com código autossuficiente e relatório externo; não publica."""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=ROOT.parent/'entregaveis')
parser.add_argument('--report-source', type=Path, required=True, help='Fonte externa autoritativa contendo main.tex e main.pdf revisado.')
args = parser.parse_args()
out = args.output.resolve()
source = args.report_source.resolve()
if source == ROOT or ROOT in source.parents:
    raise SystemExit('A fonte LaTeX deve ficar fora do repositório.')
out.mkdir(parents=True, exist_ok=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


verification = json.loads((ROOT/'results/verification.json').read_text())
if not verification['passed']:
    raise SystemExit('Verificação computacional não aprovada.')
review_path = out/'pdf_review.json'
review = json.loads(review_path.read_text())
if not review.get('passed') or review['pdf_sha256'] != sha(source/'main.pdf'):
    raise SystemExit('PDF não corresponde à versão revisada.')
for name, expected in review['source_sha256'].items():
    if sha(source/name) != expected:
        raise SystemExit(f'Fonte alterada após revisão: {name}')
assets = json.loads((ROOT/'results/report_assets.json').read_text())
for group, paths in assets.items():
    folder = 'generated' if group == 'tables' else 'figures'
    for name, expected in paths.items():
        if sha(ROOT/name) != expected or sha(source/folder/Path(name).name) != expected:
            raise SystemExit(f'Asset desatualizado: {name}')
report_files = sorted(p for p in source.rglob('*') if p.is_file() and p.suffix in {'.tex','.bib','.png','.jpg','.pdf'} and p.name != 'main.pdf')
export = out/'Trabalho_Supervisionado_Final'
if export != source:
    for file in report_files:
        target = export/file.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
shutil.copy2(source/'main.pdf', out/'Relatorio_Supervisionado_Final.pdf')
with zipfile.ZipFile(out/'Overleaf_Supervisionado_Final.zip','w',zipfile.ZIP_DEFLATED) as bundle:
    for file in report_files:
        bundle.write(file, file.relative_to(source))
allowed_dirs = {'configs','data','docs','figures','models','references','results','scripts','src','tests'}
allowed_files = {'README.md','pyproject.toml','uv.lock','.python-version','.gitignore'}
excluded_parts = {'__pycache__','.pytest_cache','.venv','.git','.cache','.ipynb_checkpoints','backups'}
excluded_suffixes = {'.pyc','.aux','.log','.out','.fls','.fdb_latexmk','.pdf','.zip','.tar','.pem','.key'}
payload = {}
for file in ROOT.rglob('*'):
    if not file.is_file():
        continue
    relative = file.relative_to(ROOT)
    if relative.parts[0] not in allowed_dirs | allowed_files:
        continue
    if any(part in excluded_parts for part in relative.parts):
        continue
    if file.suffix in excluded_suffixes or file.name.endswith('.synctex.gz') or file.name in {'.gitkeep','.env'}:
        continue
    payload[str(Path('credit-default-prediction')/relative)] = file
payload.update({str(Path('relatorio')/file.relative_to(source)):file for file in report_files})
payload['Relatorio_Supervisionado_Final.pdf'] = out/'Relatorio_Supervisionado_Final.pdf'
payload['pdf_review.json'] = review_path
manifest = {name:sha(file) for name,file in sorted(payload.items())}
with zipfile.ZipFile(out/'Submissao_Supervisionado_Final.zip','w',zipfile.ZIP_DEFLATED) as bundle:
    for name,file in sorted(payload.items()):
        bundle.write(file,name)
    bundle.writestr('SUBMISSION_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
archives = {name:{'sha256':sha(out/name),'bytes':(out/name).stat().st_size} for name in
            ['Relatorio_Supervisionado_Final.pdf','Overleaf_Supervisionado_Final.zip','Submissao_Supervisionado_Final.zip']}
(out/'SHA256.json').write_text(json.dumps(archives,indent=2)+'\n')
for name in archives:
    print(out/name)
