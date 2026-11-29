# Credit Default Prediction

Projeto final da disciplina MC846 — Aprendizado de Máquina Supervisionado,
do Instituto de Computação da UNICAMP.

## Objetivo

Comparar modelos supervisionados para previsão de inadimplência,
relacionando seus resultados às premissas teóricas, ao compromisso
viés-variância e aos custos de decisão.

O projeto inclui avaliação de ensembles, calibração de probabilidades
e interpretabilidade.

## Dataset proposto

Default of Credit Card Clients — UCI Machine Learning Repository.

- 30.000 observações.
- 23 atributos explicativos.
- Alvo: inadimplência no mês seguinte.
- A coluna de identificação não será utilizada como atributo.

A base foi aprovada no gate de sanidade (ver abaixo); a confirmação
com o notebook de apoio do professor ainda está pendente.

Fonte: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

## Modelos planejados

- Regressão logística regularizada.
- Árvore de decisão (CART).
- Support Vector Machine (SVM).
- Random Forest.
- Gradient Boosting.

## Protocolo experimental proposto

- Divisão estratificada: 60% treino, 20% validação e 20% teste.
- Semente aleatória: 42.
- Mesmos índices de particionamento para todos os modelos.
- Pré-processamento ajustado exclusivamente nos dados de treino.
- Seleção de modelos e hiperparâmetros pela validação.
- Teste reservado para avaliação final.
- Métrica principal: Average Precision (AP), como resumo da curva
  precisão-recall.
- Métricas complementares: ROC-AUC, F1, precisão, recall e
  matriz de confusão.
- Análise de calibração, incerteza, interpretabilidade e custo computacional.
- Comparação de decisões com limiar 0,5 e decisões baseadas em
  uma matriz de custos hipotética.

As hipóteses sobre o desempenho dos modelos serão registradas
antes dos experimentos com ensembles.

## Estrutura do repositório

```
configs/default.yaml        semente, frações de divisão, custos e limites do gate
data/raw/                   arquivo original da UCI (conferido por SHA-256)
data/splits/                índices treino/validação/teste versionados (seed 42)
src/main.py                 ponto de entrada e etapas do pipeline
src/credit_default/
  config.py                 caminhos, leitura do YAML e fixação de sementes
  data.py                   carregamento da base e grupos de atributos
  splits.py                 geração e leitura das partições compartilhadas
  metrics.py                AP, ROC-AUC, F1, precisão, recall, custo e limiar de Bayes
  sanity.py                 checagens de dados e gate de sanidade
  ensembles.py              Random Forest e Gradient Boosting
notebooks/                  exploração e verificações auxiliares
results/                    métricas exportadas (JSON/CSV)
figures/                    gráficos usados no relatório
report/                     arquivos do relatório
```

Todos os modelos devem obter os dados por `load_dataset()` e as partições por
`get_partitions()`, nunca re-sorteando a divisão.

## Ambiente e reprodução

O ambiente é gerenciado com [uv](https://docs.astral.sh/uv/): Python fixado em
`.python-version` (3.12) e dependências exatas em `uv.lock`.

```bash
# 1. Sincronizar o ambiente com o lockfile determinístico
uv sync

# 2. Executar o pipeline principal (todas as etapas)
uv run python src/main.py
#    ou uma etapa específica:
uv run python src/main.py prepare   # confere a base e gera/valida as partições
uv run python src/main.py sanity    # checagens de dados + gate de sanidade
uv run python src/main.py ensembles # RF e GB: busca, sensibilidade, viés-variância, MDI/MDA, PDP (~8 min)

# 3. (Opcional) Notebooks de apoio
uv run --with jupyter jupyter lab
```

### Gate de sanidade

Resultado em `results/sanity_gate.json` (baseline ajustado no treino e avaliado
na validação):

| Critério | Valor | Limite |
|---|---|---|
| N | 30.000 | ≥ 1.000 |
| d | 23 | ≥ 8 |
| Acurácia da logística ingênua | 0,803 | ≤ 0,92 |
| F1 da logística ingênua | 0,337 | ≤ 0,92 |
| ROC-AUC da logística ingênua | 0,703 | ≤ 0,92 |

Achados a tratar no pré-processamento: códigos não documentados em `EDUCATION`
(0, 5, 6) e `MARRIAGE` (0), 35 linhas duplicadas, `PAY_*` com valores −2 e 0
não descritos na documentação original e 1.930 clientes com fatura negativa.

## Autores

- Felipe Santos
- Felipe Capovilla
