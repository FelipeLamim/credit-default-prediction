# Previsão de inadimplência — MC846 / IC-UNICAMP

Felipe Santos — RA 247087; Felipe Capovilla — RA 174411.

Repositório de código, configuração, dados atribuídos, modelos ajustados, resultados executados e documentação técnica. `feat/capovilla` foi integrada ao `main` preservando commits e autoria. O relatório é entregue separadamente; nenhuma etapa publica ou envia arquivos.

## Ambiente e verificação da execução entregue

Requer `uv` e Python 3.12, fixado em `.python-version`. As versões exatas estão em `uv.lock`.

```bash
cd credit-default-prediction
uv sync --frozen
uv run pytest -q
uv run python src/main.py render
uv run python src/main.py verify
```

Esses comandos funcionam sem a fonte LaTeX e sem TeX instalado. `render` lê os resultados salvos e gera `results/tables/*.tex` e `figures/*.png`; não retreina, não seleciona modelos e não altera as previsões ou bandas bootstrap. `verify` confere checksum, índices, buscas, modelos, previsões, métricas, custos e hashes dos assets. A tabela adicional `results/threshold_metrics_05.csv` resume precisão, revocação e F1 no teste, no limiar fixo 0,5.

## Protocolo preservado

UCI Default of Credit Card Clients: 30.000 linhas, 23 atributos, ID excluído, inadimplência positiva. Dados e licença CC BY 4.0 atribuídos em [data/README.md](data/README.md). Arquivo bruto com SHA-256 e índices estratificados persistidos 60/20/20, seed 42; nenhum resorteio por modelo.

AP é a métrica primária, distinta de PR-AUC trapezoidal. Logística L1/L2, CART, SVM RBF, Random Forest e Gradient Boosting: 20 configurações por família. Logística/SVM comparam dez configurações pareadas entre PAY numérico e categórico; nominais são one-hot nas bases. Ensembles mantêm a representação original, cuja limitação está documentada.

Pré-processamento e modelos são ajustados apenas no treino; a calibração usa três folds internos com pipelines reajustados em cada fold. A validação escolhe o procedimento probabilístico por log loss e a família pela AP do score original. São mantidas duas saídas: score original para ranking e probabilidade final para avaliação probabilística e decisões. A isotônica pode criar empates e alterar AP. Custos hipotéticos FN=5, FP=1; limiares 0,5, Bayes 1/6 e empírico selecionado na validação. O campeão permanece congelado.

O gate oficial foi executado com sua função original nas 18.000 linhas de treino: cinco folds e F1 ponderado. Ele e o gate anterior passaram; o anterior usa validação fixa e F1 positivo, portanto não são protocolos numericamente equivalentes.

## Reprodução integral em uma pasta nova

A execução entregue já contém teste final. Etapas que alterariam os modelos congelados são recusadas nela. Para repetir o desenvolvimento completo sem sobrescrever a entrega:

```bash
python3 scripts/reproduce.py --destination ../reproducao_supervisionado
```

O destino deve ser novo. O script copia somente insumos computacionais e executa ambiente, testes, desenvolvimento, avaliação final explícita, geração de tabelas/figuras e verificação. Não depende de relatório privado nem compila LaTeX. Usa CPU, até quatro processos de busca, RF com quatro threads, bibliotecas numéricas internas limitadas a uma thread e cache SVM de 512 MB por ajuste. O tempo varia conforme a máquina; não pressupõe GPU.

Para executar as etapas individualmente:

```bash
python3 scripts/reproduce.py --destination ../reproducao_etapas --prepare-only
cd ../reproducao_etapas
uv sync --frozen
uv run python src/main.py prepare
uv run python src/main.py sanity
uv run python src/main.py bases
uv run python src/main.py ensembles
uv run python src/main.py diagnostics
uv run python src/main.py calibrate
uv run python src/main.py benchmark
uv run python src/main.py interpret
uv run python src/main.py uncertainty
uv run python src/main.py final
uv run python src/main.py render
uv run python src/main.py verify
uv run pytest -q
```

`all` executa o desenvolvimento de `prepare` até `uncertainty`; exclui `final`, `render` e `verify`. `final` é explícito e idempotente para a mesma seleção. Execute o benchmark sem outros treinos concorrentes. `--config` aceita outro YAML, mas dados/splits/config/lock devem coincidir com os metadados dos modelos usados.

## Organização e evidência

- `src/`, `configs/`, `tests/`: implementação modular, protocolo e testes.
- `data/`: base atribuída e índices compartilhados originais.
- `models/`: estimadores/calibradores, necessários para verificar a execução sem novas buscas; os arquivos dependem das versões do lock.
- `results/`: buscas, curvas, calibração, tempos, métricas finais, decisões, intervalos e tabelas LaTeX geradas.
- `results/predictions/`: índices, rótulos, scores, probabilidades e vetores bootstrap.
- `results/provenance/`: registros históricos de execução, versões, hashes, CPU e horários; os caminhos históricos de relatório refletem a organização daquela execução.
- `figures/`: figuras reproduzíveis a partir dos resultados salvos.
- `references/instructor/`: página, notebook oficial e exemplo de dependências, identificados como referências. O exemplo não substitui o ambiente do projeto.
- `docs/integration_changes.md`: alterações técnicas e impacto; `docs/assignment_checklist.md`: requisitos e evidências.

Os modelos somam cerca de 4,4 MiB e sua persistência é intencional. PDFs, fontes acadêmicas completas, exports Overleaf, arquivos de entrega, ambientes, caches e backups ficam fora da versão atual do Git. Os commits históricos permanecem intactos.

## Relatório local e montagem da submissão

O enunciado exige PDF e código reprodutível, sem exigir que PDF/fontes LaTeX residam no Git. A fonte local autoritativa é `../entregaveis/Trabalho_Supervisionado_Final/`. Ela também é o export Overleaf atualizado; não há outra cópia ativa dentro do repositório. Consulte [docs/relatorio_local.md](docs/relatorio_local.md) para compilação, revisão e montagem.

```bash
uv run python src/main.py render --report-source ../entregaveis/Trabalho_Supervisionado_Final
uv run python src/main.py verify --report-source ../entregaveis/Trabalho_Supervisionado_Final
latexmk -pdf -interaction=nonstopmode -halt-on-error -cd ../entregaveis/Trabalho_Supervisionado_Final/main.tex
python3 scripts/package.py --report-source ../entregaveis/Trabalho_Supervisionado_Final --output ../entregaveis
python3 scripts/verify_packages.py --output ../entregaveis
```

Os últimos comandos requerem a fonte externa e ferramentas TeX de sistema. O empacotador exige um registro de inspeção visual em `../entregaveis/pdf_review.json` correspondente ao PDF/fontes. O verificador dos ZIPs usa cache `uv --offline`, recompila Overleaf isoladamente e testa o código extraído sem relatório. O pacote completo reúne `credit-default-prediction/`, `relatorio/`, PDF e manifesto SHA-256, em diretórios separados.

## Limitações e assistência

A hipótese inicial não previa qual ensemble teria o maior ganho; sua cronologia em relação a todos os experimentos não foi confirmada. Isso não demonstra que tenha sido formulada depois. A hipótese prospectiva de representação PAY, informada pelos resultados anteriores, permanece registrada sem alteração em `docs/protocolo_congelado.md`.

Padrões repetidos, emissor único e janela histórica limitam independência e generalização temporal. Intervalos de previsões fixas não cobrem toda seleção/retreinamento nem corrigem multiplicidade. A decomposição Brier não identifica ruído de Bayes ou viés populacional. Importâncias e coeficientes não demonstram causalidade, justiça ou adequação operacional. Avisos de depreciação do SVC em scikit-learn 1.9.1 não são falhas de convergência; o lock fixa o comportamento executado.

As ferramentas de IA Generativa Claude Code (Anthropic) e Codex (OpenAI) foram utilizadas apenas como apoio ao desenvolvimento e à revisão do trabalho, incluindo esclarecimento de dúvidas, discussão de alternativas e verificação de código e do texto em LaTeX. A responsabilidade pelo conteúdo e pela interpretação dos resultados é dos autores.
