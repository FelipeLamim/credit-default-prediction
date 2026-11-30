#!/usr/bin/env python3
"""Cria uma cópia limpa para reprodução, preservando a execução entregue."""
import argparse
import shutil
import subprocess
from pathlib import Path

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--destination',required=True,type=Path)
p.add_argument('--prepare-only',action='store_true')
a=p.parse_args();dest=a.destination.resolve()
if dest.exists():raise SystemExit('Destino já existe; escolha uma pasta nova para preservar os resultados.')
if root==dest or root in dest.parents:raise SystemExit('Escolha um destino fora do repositório fonte.')
dest.mkdir(parents=True)
for name in ['src','configs','data','tests','references','scripts','docs','report']:
    shutil.copytree(root/name,dest/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc','generated','figures','main.pdf','*.aux','*.log','*.out','*.fdb_latexmk','*.fls'))
for name in ['pyproject.toml','uv.lock','.python-version','README.md','.gitignore']:
    shutil.copy2(root/name,dest/name)
print('Cópia limpa:',dest,flush=True)
if not a.prepare_only:
    commands=[['uv','sync','--frozen'],['uv','run','pytest','-q']]
    commands += [['uv','run','python','src/main.py',s] for s in ['all','final','render','verify']]
    commands += [['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','-cd','report/main.tex']]
    for command in commands:
        print('Executando:',' '.join(command),flush=True)
        subprocess.run(command,cwd=dest,check=True)
