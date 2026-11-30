# Registro técnico de integração e alterações

Este documento é separado do relatório acadêmico. A integração foi iniciada em 29/11/2026 no repositório local `credit-default-prediction/` (workspace com usuário `felipe`, em minúsculas).

## Estado original, recuperação e histórico

O `main` local estava limpo, em `8301023`, sem arquivos não rastreados. `git fetch origin` confirmou `origin/feat/capovilla` em `b221b09`. O main era ancestral da branch: integração com `git merge --ff-only origin/feat/capovilla`, preservando integralmente commits e autoria. Foi criada a branch local `checkpoint/pre-integration-20261129`. Antes de modificar o projeto, foram copiados repositório completo com `.git`, export Overleaf e enunciado para `../backups/20261129_222600/`. Não houve push, reset destrutivo, remoção de branch ou reescrita de histórico.

O export original está em `../Trabalho___Supervisionado/`. As seis seções eram idênticas às de `report/`; apenas `main.tex` diferia na separação dos autores (`&` no export, `\and` no repo). As figuras do export correspondem ao trabalho anterior; foram preservadas no backup. A fonte final autoritativa é `report/`; o novo export é gerado dessa fonte, sem sobrescrever o original.

## 1. Trabalho novo

| Implementação | Arquivos principais | Execução/evidência | Impacto |
|---|---|---|---|
| Logística L1/L2, CART com poda, SVM RBF; 20 candidatos por família; indicadores nominais e comparação PAY | `base_models.py`, `configs/default.yaml` | `results/{logistic,cart,svm}_search.csv`, `base_best.json` | Completa três famílias. AP de validação 0,518751 / 0,489050 / 0,509875. |
| Curvas de aprendizado com 3 sementes e sensibilidade de capacidade | `base_models.py`, `reporting.py` | `learning_curves.csv`, `validation_curves.csv` | Diagnóstico condicional às configurações; sem reabrir busca pelo teste. |
| Calibração sigmoidal/isotônica em 3 folds internos ao treino; seleção por log loss na validação | `calibration.py` | `calibration_validation.csv`, modelos `*_final.joblib` | Completa probabilidades para SVM; a isotônica pode introduzir empates e alterar AP. |
| Seleção congelada, limiares 0,5, 1/6 e empírico na validação | `calibration.py`, `evaluation.py` | `selection_frozen.json`, `final_decisions.csv` | Família escolhida pela AP original de validação; teste não escolhe campeão. |
| Avaliação final e bootstrap pareado (1000), ROC/PR e bandas pontuais | `evaluation.py` | `final_metrics.csv`, `test_intervals.csv`, `test_paired_ap.csv` | Incerteza condicional às previsões fixas, não cobre todo retreinamento/seleção. |
| Coeficientes expandidos e agregação por variável original, MDA logística | `interpretation.py` | `logistic_coefficients.csv`, `interpretation_comparison.csv` | Compara associações e dependência preditiva, sem interpretação causal/fairness. |
| Persistência, hashes e proveniência | `artifacts.py`, `models/`, `results/provenance/` | Hash de dados, splits, config, lock, código; ambiente e tempos | Evita repetir buscas para calibração, teste e relatório. |
| Testes e verificação ponta a ponta | `tests/test_protocol.py`, `verification.py` | `results/verification.json`, `results/test_execution.txt` | Confere cálculos, modelos, previsões e artefatos acadêmicos. |

## 2. Correções do trabalho existente

| Antes | Alteração e justificativa | Arquivos afetados | Reexecução e efeito |
|---|---|---|---|
| `prepare` retornava quando CSV existia, sem validar índices. | Validar esquema, nulos, inteiros, rótulos, limites, cobertura, unicidade e disjunção em toda leitura. Não substituir a divisão. | `splits.py`, `main.py`, testes | Preparação reexecutada; os índices originais passaram e não mudaram. |
| Gate próprio era apresentado como aprovação; equivalência ao notebook ainda pendente. | Notebook oficial obtido e função executada no treino. Documentar 5 folds e F1 ponderado, distintos de validação fixa/F1 positivo. Não alegar equivalência numérica. | `audit.py`, referências, README, seção 1 | Ambos executados e aprovados. Oficial: acurácia 0,814; F1 ponderado 0,777; AUC 0,725. |
| Comentário atribuiu significado a -2; texto agrupou -2/0 como sem atraso. | UCI documenta -1 e códigos positivos, não -2/0. Manter códigos sem inventar semântica; comparar representações. | `data.py`, seções 1–3 | Nenhuma recodificação do bruto; buscas novas cobrem a decisão. |
| 35 duplicatas foram contadas sem investigar partições. | Diferenciar padrões X (56 repetições excedentes) e registros X+y (35); detectar sobreposições, sem inferir identidade de pessoas. | `audit.py`, `evaluation.py`, seções 1/3/6 | Auditoria executada; splits preservados. Sensibilidade final exclui apenas da métrica diagnóstica linhas de teste com X igual ao treino, sem refit/seleção. |
| `negative_bill_amounts` contava clientes, mas texto dizia faturas. | Renomear para `customers_with_negative_bill`; reportar 1930 clientes e 3932 entradas; saldo credor é hipótese. | `sanity.py`, `audit.py`, seção 1 | Sanidade reexecutada; contagem de clientes não mudou, unidade foi corrigida. |
| Linhas de clientes eram usadas para declarar ausência de dependência e teste “intocado” sem ressalvas. | Explicitar emissor/janela compartilhados, padrões repetidos e limite do split aleatório; auditar histórico de uso do teste. | `docs/protocolo_congelado.md`, seções 1/3/6 | Não se encontrou avaliação preditiva histórica no teste; estatísticas globais já existiam. Não se pode auditar ações fora do histórico. |
| Decomposição com `ddof=1` e subtração v/B era chamada de viés²+ruído identificado. | Álgebra preservada: Brier = termo centrado corrigido + variância. Renomear interpretação; persistir 20 vetores e intervalos condicionais reamostrando reajustes. | `diagnostics.py`, `ensembles.py`, `bias_variance.csv`, figura, seções 2/4/6 | Reexecutados 20 reajustes/modelo. Valores centrais anteriores são reproduzidos; a conclusão mecanística foi restringida. |
| Árvore rasa classificadora era descrita como aprendiz fraco do GB. | Identificar como comparador; GB usa árvores de regressão em pseudo-resíduos. | `ensembles.py`, seções 2/4 | Comparador numérico preservado; correção conceitual. |
| Fórmula RF era associada à convergência da AP e “mais árvores não sobreajustam”; GB “reduz viés”. | Fórmula se refere à variância de predição em hipótese idealizada; não prova trajetória da AP. Boosting também altera variância. | Seções 2/4 | Sensibilidades reexecutadas; curvas preservadas, interpretação corrigida. |
| MDI era Gini nos dois ensembles; PDP “supõe independência”; baixa MDA implicava ausência de efeito demográfico. | Distinguir Gini do RF e `friedman_mse` das árvores de regressão do GB. PDP definido sob marginal empírica; correlação pode gerar combinações improváveis. MDA não demonstra irrelevância, ausência de discriminação ou causalidade. | Seções 2/5/6 | MDI/MDA (10 permutações) e PDP reexecutados; rankings reproduzidos, alegações restringidas. |
| Árvores dispensariam escrutínio das caudas; verossimilhança garantiria calibração. | Qualificar invariância por ordenação; inspecionar extremos; medir probabilidades em validação. | Seções 1–3/5 | Não houve exclusão arbitrária de dados; calibração executada. |
| Sobreposição de ICs usada para dizer que ensembles não diferem. | Comparar diferenças em bootstrap pareado, distinguir ausência de evidência de equivalência. | `evaluation.py`, seções 4–6 | Nova análise; conclusões comparativas atualizadas a partir dos ICs pareados. |
| Tempo RF 0,2 s sem protocolo comparável; busca e ajuste não separados. | Repetir ajuste e inferência com procedimento definido; limitar RF a 4 threads; medir busca separadamente. | `ensembles.py`, `evaluation.py`, `computational_cost.csv`, seção 5 | Tempos mudam conforme máquina e paralelismo; não alteram previsões. |
| Alegação de hipótese registrada antes dos ensembles; sem previsão da família de maior ganho. | Histórico não comprova precedência. Declarar lacuna, preservar formulação original como retrospectiva e registrar somente comparação nova de PAY antes de executá-la. | `docs/protocolo_congelado.md`, seções 2/6 | Sem invenção de hipótese histórica; limitação material permanece. |
| Pedido de “campeão no teste” no placeholder. | Campeão congelado pela AP de validação antes do teste. | `calibration.py`, seções 3/5/6 | Corrige regra de seleção; não altera splits. |
| Agradecimento atribuía todas as conclusões aos autores. | Preservar assistência Claude Code e identificar assistência Codex, inclusive análise/redação. Não alegar revisão humana que não foi observada. | `report/main.tex` | Mudança de transparência; revisão dos autores continua necessária antes da submissão. |

## 3. Integração e apresentação

A arquitetura modular original foi estendida. As etapas `prepare`, `sanity` e `ensembles` foram preservadas; `all` agora é exclusivamente desenvolvimento e não expõe teste. Foram acrescentadas `bases`, `diagnostics`, `calibrate`, `benchmark`, `interpret`, `final`, `render` e `verify`. A avaliação final é idempotente para a mesma seleção. A recalibração é recusada após existir avaliação final.

As dependências originais foram mantidas e reconciliadas com o exemplo do professor; acrescentados por uv apenas joblib, threadpoolctl, scipy e pytest como dependências diretas/de desenvolvimento. `.python-version` continua 3.12. Os pacotes utilizados não pressupõem GPU.

O relatório usa as seis seções originais, completadas e revisadas como uma submissão conjunta. Números e tabelas são gerados dos resultados em `report/generated/`, figuras copiadas para `report/figures/`. A identificação Felipe Santos (247087), Felipe Capovilla (174411), MC846/IC-UNICAMP foi preservada. A versão Overleaf final é derivada desse diretório; o export anterior e os backups ficam fora da entrega.

Os resultados finais, mudanças quantitativas e verificações de PDF constam também em `docs/assignment_checklist.md`, `results/verification.json` e no próprio relatório. Tempos representam esta máquina; pequenas variações entre execuções são esperadas. O pacote não contém credenciais, cache, ambiente virtual, `.git` ou backups.

## Resultados finais executados

O GB foi congelado por AP original de validação 0,542439; a calibração isotônica foi escolhida por log loss 0,434561, mas introduz empates e reduz AP de validação a 0,521260. Por isso o teste apresenta duas saídas previamente congeladas: score original para ranking e probabilidades calibradas para risco. AP original de teste: GB 0,570578, RF 0,567760, logística L2 categórica 0,557523, SVM 0,540088, CART 0,513028. AP probabilística GB 0,548024; RF 0,567760. Não escondemos essa inversão nem escolhemos outro campeão no teste.

GB menos RF no ranking original: diferença 0,002818, IC pareado [-0,006300; 0,011778]. GB menos logística: 0,013055 [0,003160; 0,022814]. Esses ICs condicionais não são prova de equivalência e não corrigem multiplicidade. No GB, Brier final 0,132349, log loss 0,423452. O custo médio caiu de 0,736167 em 0,5 para 0,538833 em 1/6; revocação de 0,367747 para 0,734740. O limiar empírico da validação (0,154077) custou 0,551833 no teste e não foi reajustado.

A sensibilidade de RF por profundidade mostra oscilações e queda para cerca de 0,528 em algumas árvores profundas; corrigimos a afirmação anterior de curva praticamente plana em 0,535. A comparação Brier conserva os valores centrais, mas seus intervalos usam bootstrap básico dos vetores de reajustes para reduzir deslocamento do plug-in de variância com B=20. Esses intervalos não abrangem incerteza populacional.

A primeira medição de tempo coincidiu em seus últimos quatro segundos com o início da interpretação; foi repetida integralmente sem outros experimentos concorrentes, preservando ambos os registros de proveniência e utilizando a última tabela. Nenhum modelo ou escolha estatística foi alterado por essa repetição.

Na revisão visual, aumentamos fontes dos gráficos e refizemos figuras a partir dos CSVs. A curva PR passou a usar degraus consistentes com AP, inclusive suas bandas, evitando a linha interpolada enganosa do score constante. As métricas AP e PR-AUC trapezoidal não mudaram; nenhuma seleção ou ajuste foi repetido. Valores e decis dos PDPs passaram a ser persistidos para renderização sem novos cálculos de modelo.

A inspeção final cobriu as 16 páginas renderizadas (15 de conteúdo). A compilação não registra referências indefinidas, overflows ou warnings. Sete testes passaram, os hashes/modelos/previsões/custos foram reconferidos e a etapa final confirmou idempotência. `results/pdf_review.json` vincula a inspeção ao PDF e às fontes exatas; o empacotador recusa versões alteradas após essa revisão. A verificação dos arquivos extraídos consta em `results/package_verification.json`.

O novo `scripts/verify_packages.py` foi executado sobre as entregas extraídas: confere cada hash do manifesto, exclui conteúdos temporários, recompila o Overleaf sem depender do caminho original e exige texto idêntico ao PDF revisado. No código extraído, `uv sync --frozen --offline`, os sete testes, `verify`, a idempotência de `final` e o bloqueio de `all` passaram. Esse teste de distribuição não alterou modelos, métricas ou conclusões.
