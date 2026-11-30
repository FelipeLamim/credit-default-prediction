# Fonte acadêmica externa e entrega local

A fonte autoritativa está em `../entregaveis/Trabalho_Supervisionado_Final/`, contendo `main.tex`, seis seções, referências, tabelas e figuras. Esse diretório é também o export Overleaf; o ZIP é uma distribuição derivada. O export original `../Trabalho___Supervisionado/` é histórico, não a versão de entrega. Os backups ficam em `../backups/`, fora do pacote.

O enunciado, na seção Entregáveis (páginas 7–8), exige PDF e código gerenciado por uv, mas não exige que o documento acadêmico esteja versionado no mesmo repositório. A página oficial continua em `references/instructor/projeto.html`; o PDF de referência local está em `../entregaveis/referencias/enunciado.pdf`.

## Fluxo computacional independente

`uv run python src/main.py render` gera `results/tables/*.tex` e `figures/*.png` sem acessar a fonte acadêmica. `verify` confere esses arquivos com `results/report_assets.json`. O README documenta a reprodução integral sem LaTeX. Uma nova cópia do Git tem todos os insumos computacionais.

## Atualização e compilação do relatório

A partir da raiz do repositório:

```bash
uv run python src/main.py render --report-source ../entregaveis/Trabalho_Supervisionado_Final
uv run python src/main.py verify --report-source ../entregaveis/Trabalho_Supervisionado_Final
latexmk -pdf -interaction=nonstopmode -halt-on-error -cd ../entregaveis/Trabalho_Supervisionado_Final/main.tex
```

O argumento opcional copia os assets gerados para `generated/` e `figures/` na fonte externa, sem editar o texto. São necessários latexmk/pdfLaTeX, babel português, Latin Modern, microtype e os pacotes listados em `main.tex`.

Após alterar fontes ou figuras, o PDF deve ser inspecionado renderizado. `../entregaveis/pdf_review.json` registra páginas, SHA-256 do PDF e hashes relativos das fontes/figuras revisadas. O empacotador recusa arquivos que mudaram desde a revisão. Não se deve atualizar esse registro apenas para contornar uma revisão pendente.

```bash
python3 scripts/package.py --report-source ../entregaveis/Trabalho_Supervisionado_Final --output ../entregaveis
python3 scripts/verify_packages.py --output ../entregaveis
```

A entrega completa contém código em `credit-default-prediction/`, fontes em `relatorio/`, `Relatorio_Supervisionado_Final.pdf`, registro de revisão e manifesto global. O ZIP Overleaf tem `main.tex` na raiz. Não inclui backups, Git, ambientes ou arquivos temporários. O verificador extrai ambos os ZIPs, valida hashes, recompila o Overleaf e confirma texto idêntico; executa ambiente, testes, render e verify no código sem fonte LaTeX. Ele não repete as buscas, e usa dependências já disponíveis no cache do uv.

Os arquivos LaTeX/PDF removidos da árvore atual continuam nos commits históricos, preservados conforme solicitado. Publicar os commits locais também publica esse histórico; as regras de ignore protegem apenas novas inclusões.
