#!/usr/bin/env python3
"""Exporta fontes Overleaf e pacote local limpo; não publica nem envia arquivos."""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,default=root.parent/'entregaveis')
a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
required=[root/'report/main.pdf',root/'results/verification.json',root/'results/pdf_review.json']
for file in required:
    if not file.exists():raise SystemExit(f'Falta artefato validado: {file}')
if not json.loads((root/'results/verification.json').read_text())['passed']:raise SystemExit('Verificação falhou.')
review=json.loads((root/'results/pdf_review.json').read_text())
if not review.get('passed') or review.get('pdf_sha256') != hashlib.sha256((root/'report/main.pdf').read_bytes()).hexdigest():
    raise SystemExit('PDF diferente da versão revisada; compile e revise novamente.')
for name,sha in review.get('source_sha256',{}).items():
    if hashlib.sha256((root/name).read_bytes()).hexdigest()!=sha:
        raise SystemExit(f'Fonte alterada após revisão: {name}')
export=out/'Trabalho_Supervisionado_Final'
export.mkdir(exist_ok=True)
# Somente fontes e assets autossuficientes, sem saídas temporárias do TeX.
report_files=[p for p in (root/'report').rglob('*') if p.is_file() and p.suffix in ['.tex','.bib','.png','.jpg','.pdf'] and p.name!='main.pdf']
for file in report_files:
    target=export/file.relative_to(root/'report');target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(file,target)
shutil.copy2(root/'report/main.pdf',out/'Relatorio_Supervisionado_Final.pdf')
with zipfile.ZipFile(out/'Overleaf_Supervisionado_Final.zip','w',zipfile.ZIP_DEFLATED) as z:
    for file in sorted(report_files):
        relative=file.relative_to(root/'report')
        z.write(export/relative,relative)
allowed_dirs={'configs','data','docs','figures','models','references','report','results','scripts','src','tests'}
allowed_root={'README.md','pyproject.toml','uv.lock','.python-version','.gitignore'}
excluded_suffix={'.pyc','.aux','.log','.out','.fls','.fdb_latexmk','.synctex.gz'}
files=[]
for file in root.rglob('*'):
    if not file.is_file():continue
    rel=file.relative_to(root)
    if rel.parts[0] not in allowed_dirs|allowed_root:continue
    if any(x in {'__pycache__','.pytest_cache','.venv','.git','.cache','.ipynb_checkpoints'} for x in rel.parts):continue
    if file.suffix in excluded_suffix or file.name.endswith('.synctex.gz') or file.name=='.gitkeep':continue
    files.append(file)
manifest={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
with zipfile.ZipFile(out/'Submissao_Supervisionado_Final.zip','w',zipfile.ZIP_DEFLATED) as z:
    for file in sorted(files):z.write(file,Path('credit-default-prediction')/file.relative_to(root))
    z.writestr('credit-default-prediction/SUBMISSION_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
archives={f.name:{'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'bytes':f.stat().st_size} for f in out.iterdir() if f.suffix in ['.zip','.pdf']}
(out/'SHA256.json').write_text(json.dumps(archives,indent=2)+'\n')
for filename in archives:print(out/filename)
