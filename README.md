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

A adoção definitiva da base depende da aprovação nos critérios
de sanidade e não trivialidade estabelecidos no enunciado.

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

## Organização prevista

- `src/`: preparação dos dados, treinamento e avaliação.
- `configs/`: configurações dos experimentos.
- `notebooks/`: exploração e verificações auxiliares.
- `results/`: métricas e resultados exportados.
- `figures/`: gráficos utilizados no relatório.
- `report/`: arquivos do relatório.
- `README.md`: documentação e instruções de reprodução.

## Ambiente e reprodução

O ambiente será gerenciado com uv, com versão do Python e
dependências fixadas.

As instruções completas de instalação e execução serão adicionadas
conforme a implementação avançar.

## Autores

- Felipe Santos
- [Nome do colega]

## Status

Planejamento e implementação inicial.
