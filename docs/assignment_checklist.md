# Checklist do enunciado e evidências

Fonte autoritativa: `references/instructor/enunciado.pdf`, leitura integral das dez páginas, confrontada com `projeto.html` e materiais vinculados. Estimativa de 10–15 páginas de conteúdo; nenhuma norma de outro curso foi importada.

| Requisito | Estado e evidência |
|---|---|
| Equipe de 2 ou 3 | Atendido: Felipe Santos, RA 247087; Felipe Capovilla, RA 174411; `report/main.tex`. |
| Base real, N≥1000, d≥8, não brinquedo | Atendido: UCI, N=30000, d=23; `sanity_gate.json`, referência UCI no relatório. |
| Baseline linear ≤0,92 | Atendido: gate próprio e função oficial; `instructor_gate.json`. Oficial executado apenas no treino para preservar teste. |
| Seção 1: problema, X/y, objetivo, custos, variáveis, anomalias, métrica, baseline | `report/sec1_contexto.tex`, `data_audit.json`, `sanity_gate.json`. |
| Três famílias distintas | Logística L1/L2, CART, SVM; `base_models.py`, três buscas de 20 configurações. |
| Seção 2: hipóteses distributivas, logit, MAP, CART, margem/hinge, adequação | `report/sec2_teoria.tex`. |
| Hipótese prévia, família que mais ganharia, falseamento | **Limitação histórica explicitada:** não há prova de registro anterior e faltou prever RF vs. GB. Não reparável retrospectivamente. Hipótese nova de representação PAY registrada antes dos novos ajustes em `docs/protocolo_congelado.md`; não é cega aos ensembles anteriores. |
| Seção 3: treino/val/teste, justificativa, prevenção de vazamento | `report/sec3_protocolo.tex`, `splits.py`, testes, manifesto congelado. Mesmos índices 60/20/20, seed42. |
| Categorias/preprocessamento aprendidos só no treino/fold | `base_models.py`, `calibration.py`, teste de categorias desconhecidas e escala. |
| Otimização sistemática e espaços de busca | Configurações, tabelas de busca e seção 3; 20/modelo, comparação PAY pareada dentro do orçamento. |
| Modelos base, convergência, aprendizado/validação | `base_best.json`, `*_search.csv`, `learning_curves.csv`, `validation_curves.csv`. |
| Ensembles obrigatórios RF e Boosting | `ensembles.py`, `ensembles_best.json`, modelos persistidos. |
| Sensibilidade número/profundidade/taxa | `random_forest_{n_estimators,max_depth}.csv`, `gradient_boosting_{stages,max_depth}.csv`. |
| Viés/variância e mecanismos | 20 reajustes por comparador/ensemble; `bias_variance.csv`, `predictions/bootstrap_*.npz`; identidade algébrica testada, interpretação condicional corrigida. |
| Seção 4: base/ensembles, ganho e teoria de erro | `report/sec4_ensembles.tex`; compara desempenho e limitações de atribuição mecanística. |
| Teste independente da seleção, tabela final | Etapa explícita `final`, `selection_frozen.json`, `final_evaluation.json`, `final_metrics.csv`. Estatísticas globais já existiam; não houve evidência de avaliação preditiva de teste no histórico disponível. |
| ROC/PR e incerteza | `figures/test_roc_pr.png`, `test_intervals.csv`, `test_paired_ap.csv`, bandas pontuais em `predictions/test_curve_bands.npz`. AP distinguida de PR-AUC trapezoidal. |
| Calibração, diagrama, SVM probabilística | `calibration_validation.csv`, `figures/calibration.png`, `reliability_bins.csv`; folds internos ao treino, escolha na validação. |
| Matriz de perdas e risco de Bayes | Seção 5 deriva 1/6; `final_decisions.csv`, matrizes em figura; compara 0,5, Bayes e limiar empírico de validação. |
| MDI vs MDA | `*_importances.csv`, 10 repetições, explicação correta dos critérios e correlação. |
| PDP dos 2 atributos mais influentes | `figures/gradient_boosting_pdp.png`, também RF; método brute, validação. |
| Contraste com coeficientes regulares | `logistic_coefficients.csv`, `interpretation_comparison.csv`, figura de contribuições por variável e PAY_0. |
| Trade-offs e tempos | `computational_cost.csv`, busca em JSON/CSV, seção 5. RF 4 threads; CPU; ajuste vs busca separados. |
| Seção 6: escolha, hipótese, limitações, próximos passos | `report/sec6_conclusao.tex`. Sem causalidade, justiça ou adequação a implantação inferidas. |
| uv / lock / Python fixo | `pyproject.toml`, `uv.lock`, `.python-version`; `uv sync --frozen`. Exemplo do professor preservado em separado. |
| Código modular, seeds, instruções | `src/`, `configs/default.yaml`, `README.md`, proveniência e modelos. |
| Correspondência código/resultados/relatório | `render` gera tabelas/figuras; `verify` recomputa métricas e custos das previsões e compara modelos e hashes; `results/verification.json`. |
| Integridade e ferramentas | Referências e agradecimentos a Claude Code/Codex; materiais docentes identificados; revisão dos autores não presumida. |
| Relatório PDF e fontes autossuficientes | `report/main.tex`, `report/main.pdf`, assets em `report/`; 16 páginas, das quais 15 de conteúdo; todas inspecionadas renderizadas. `results/pdf_review.json` registra SHA-256 e fontes; compilação sem referências indefinidas ou overflows. |
| Pacote de código limpo e export Overleaf | Produzidos por `scripts/package.py` em `../entregaveis/`, excluindo caches, venv, Git e backups. |
| Tudo local | Main integrado localmente; nenhum push, upload ou submissão. |

## Limitações materiais

O teste cobre a mesma origem histórica, não generalização futura. A amostra contém padrões repetidos. Os intervalos reamostram previsões fixas sob aproximação iid; não incorporam todo tuning/retreinamento e não têm ajuste de multiplicidade. Vinte configurações não esgotam nenhuma família; representações dos ensembles e bases diferem. A comparação Brier não identifica ruído de Bayes nem viés populacional. A previsão prévia exigida para os ensembles não pode ser reconstruída honestamente depois de observados os resultados. O documento precisa da leitura e aprovação intelectual dos dois autores antes da entrega.

## Verificação final executada

`uv sync --frozen` concluído; sete testes passaram (`results/test_execution.txt`). `verify` aprovou todos os controles de consistência, e uma nova chamada de `final` confirmou idempotência sem reajustar modelos. A cópia limpa de reprodução foi exercitada até `prepare` e `sanity`; não se alega uma segunda execução integral das buscas. A execução principal inclui as 100 configurações, 80 reajustes bootstrap, curvas, calibração interna, avaliação final e intervalos com 1000 reamostragens. Os testes dos pacotes extraídos são registrados separadamente em `results/package_verification.json`.

Os ZIPs foram extraídos e aprovados: manifesto conferido, compilação Overleaf isolada com texto idêntico ao PDF revisado e ambiente/testes/`verify` executados na cópia de código extraída. O bloqueio de `all` após a avaliação final também foi testado. `scripts/verify_packages.py` reproduz esses controles; não repete os ajustes completos.
