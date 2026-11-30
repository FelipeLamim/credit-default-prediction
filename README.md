# Previsão de inadimplência — MC846 / IC-UNICAMP

Felipe Santos — RA 247087; Felipe Capovilla — RA 174411.

Projeto local com dados, código, modelos ajustados, resultados executados e relatório em português. A branch `feat/capovilla` foi integrada ao `main` por fast-forward; o histórico original foi preservado. Nada foi publicado ou enviado.

## Protocolo

UCI Default of Credit Card Clients: 30.000 linhas e 23 atributos, ID excluído; inadimplência é a classe positiva. Arquivo bruto conferido por SHA-256; partições estratificadas persistidas de 60/20/20, seed42. Não há resorteio por modelo. AP (não PR-AUC trapezoidal) é a métrica primária. Custos hipotéticos FN=5 e FP=1; limiares 0,5, Bayes 1/6 e um corte empírico escolhido apenas na validação.

Logística L1/L2, CART, SVM RBF, Random Forest e Gradient Boosting: 20 configurações por família. Logística/SVM comparam dez configurações pareadas entre PAY numérico/categórico. Nominais são one-hot nos modelos base. Ensembles preservam a representação numérica original, uma limitação documentada. Modelos, preprocessadores e calibradores só usam o treino. A calibração emprega três folds internos ao treino; validação escolhe o método por log loss. A família final é escolhida pela AP original de validação; sua saída de ranking e sua probabilidade calibrada são reportadas separadamente, pois a isotônica cria empates.

## Ambiente e verificações rápidas

Requer `uv` e Python 3.12 (fixado em `.python-version`). O lock contém todas as versões exatas. Para compilar, instalar TeX Live com pdfLaTeX, latexmk, babel-portuguese, fontes e pacotes usuais (`amsmath`, `booktabs`, `caption`, `microtype`, `hyperref`). Essas ferramentas de sistema não fazem parte do ambiente Python.

```bash
cd credit-default-prediction
uv sync --frozen
uv run pytest -q
uv run python src/main.py verify
uv run python src/main.py render
latexmk -pdf -interaction=nonstopmode -halt-on-error -cd report/main.tex
```

`verify` confere dados, partições, busca, modelos persistidos, previsões, métricas, custos e hashes dos assets. `render` apenas gera tabelas/figuras a partir dos resultados; não seleciona modelos nem retreina. Os `.joblib` entregues foram produzidos localmente; a persistência depende das versões fixadas no lock.

## Reprodução integral sem sobrescrever a entrega

O diretório entregue já contém uma avaliação final. As etapas que poderiam alterar modelos congelados são recusadas nesse diretório. Crie uma cópia nova, sem resultados/modelos, e execute todo o protocolo:

```bash
python3 scripts/reproduce.py --destination ../reproducao_supervisionado
```

Esse comando copia somente os insumos do projeto para uma pasta ainda inexistente, executa `uv sync --frozen`, testes, todas as etapas de desenvolvimento, teste explícito, geração/verificação de assets e compilação. Não apaga resultados existentes, não acessa GitHub e não publica nada. Uma execução completa usa CPU e leva dezenas de minutos nesta máquina; a duração depende do hardware. Não usa GPU. Até quatro processos de busca, RF com quatro threads e bibliotecas numéricas internas limitadas a uma thread; cache SVM de 512 MB por ajuste.

Para executar separadamente, crie antes a cópia limpa:

```bash
python3 scripts/reproduce.py --destination ../reproducao_etapas --prepare-only
cd ../reproducao_etapas
uv sync --frozen
uv run python src/main.py prepare       # checksum, validação de índices, auditoria de duplicatas
uv run python src/main.py sanity        # baseline ingênuo + função oficial no treino
uv run python src/main.py bases         # 20 configurações de logística, CART e SVM
uv run python src/main.py ensembles     # RF/GB, sensibilidade, bootstrap, MDI/MDA e PDP
uv run python src/main.py diagnostics   # aprendizado e validação dos modelos base
uv run python src/main.py calibrate     # CV interna, validação e manifesto congelado
uv run python src/main.py benchmark     # medição sequencial; execute sem outros treinos concorrentes
uv run python src/main.py interpret     # coeficientes e comparação por variável original
uv run python src/main.py uncertainty   # ICs condicionais Brier e AP pareada de validação
uv run python src/main.py final         # única etapa de avaliação preditiva no teste
uv run python src/main.py render
uv run python src/main.py verify
uv run pytest -q
latexmk -pdf -interaction=nonstopmode -halt-on-error -cd report/main.tex
```

`uv run python src/main.py all` equivale às etapas de desenvolvimento até `uncertainty`; exclui `final`, `render` e `verify`. `final` é idempotente para o mesmo manifesto e não reabre seleção. `--config` permite outro YAML, mas modelos de uma execução são rejeitados quando dados, splits, configuração ou lock não coincidem com os hashes.

## Artefatos e rastreabilidade

- `data/raw/`, `data/splits/`: base e divisão compartilhada original, sem alterações.
- `src/credit_default/`: arquitetura original estendida; `src/main.py` centraliza as etapas.
- `models/`: estimadores e calibradores, metadados de identidade e hashes.
- `results/`: buscas, curvas, calibração, tempos, tabelas finais, decisões e comparações pareadas.
- `results/predictions/`: scores, probabilidades, índices, alvo e 20 vetores bootstrap por estimador.
- `results/provenance/`: configuração, hashes de código e insumos, versões, CPU e horários UTC de cada etapa. Tempos de busca podem incluir concorrência entre famílias durante esta execução; o benchmark final é separado.
- `figures/`: figuras geradas. `report/figures/` é a cópia de distribuição para fontes Overleaf autossuficientes.
- `report/`: **fonte final autoritativa**, incluindo `generated/`, referências e `main.pdf`.
- `references/instructor/`: materiais docentes originais, separados da autoria da equipe. O `pyproject.example.toml` não substitui o ambiente do projeto.
- `docs/integration_changes.md`: registro de correções e impacto.
- `docs/assignment_checklist.md`: requisitos, evidências e limitações.

O gate oficial foi executado com sua função original em 18.000 linhas de treino: cinco folds, F1 ponderado; passou. O gate anterior, que usa validação fixa e F1 positivo, também passou. Não são protocolos numericamente equivalentes.

## Relatório e pacotes locais

Após compilar e revisar as páginas, o registro da inspeção fica em `results/pdf_review.json`. Para regenerar os pacotes:

```bash
python3 scripts/package.py --output ../entregaveis
python3 scripts/verify_packages.py --output ../entregaveis
```

São produzidos `Relatorio_Supervisionado_Final.pdf`, `Overleaf_Supervisionado_Final.zip`, `Trabalho_Supervisionado_Final/`, `Submissao_Supervisionado_Final.zip` e `SHA256.json`. O ZIP Overleaf tem `main.tex` na raiz. `verify_packages.py` extrai ambos os ZIPs em uma pasta temporária, confere o manifesto, compila o Overleaf sem depender do repositório e executa ambiente, sete testes e verificações do projeto extraído. A sincronização desse verificador usa `--offline` e requer as dependências já presentes no cache do uv. O resultado fica em `../entregaveis/verificacao_pacotes.json`; uma verificação anterior também acompanha o projeto em `results/package_verification.json`. O pacote de código contém manifesto SHA-256; exclui `.git`, ambientes virtuais, caches, backups e intermediários de compilação. O export original em `../Trabalho___Supervisionado/` e o checkpoint em `../backups/` não entram na entrega.

## Limitações que devem acompanhar a entrega

O histórico não demonstra pré-registro da hipótese dos ensembles e não continha previsão de qual família ganharia mais. Isso é declarado, não reconstruído retrospectivamente. O novo teste de representação foi registrado antes de sua execução, já informado pelos resultados históricos. Há padrões repetidos entre partições, um único emissor e janela antiga compartilhada; não se demonstra independência de clientes ou generalização temporal. Os intervalos de previsões fixas não incluem toda incerteza de seleção/retreinamento e não são corrigidos por multiplicidade. A decomposição empírica Brier não identifica ruído de Bayes ou viés populacional. MDI, MDA, PDP e coeficientes não estabelecem causalidade, justiça ou adequação operacional.

Os avisos de depreciação do parâmetro `probability` do SVC no scikit-learn 1.9.1 não são falhas de convergência; a SVM usa margens e a calibração externa apropriada. O lock preserva o comportamento executado.

Claude Code e Codex foram utilizados como assistência, conforme agradecimentos no relatório. Os dois autores devem revisar e assumir responsabilidade pelo conteúdo antes da submissão.
