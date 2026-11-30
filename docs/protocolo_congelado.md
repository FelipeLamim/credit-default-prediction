# Protocolo registrado antes dos novos experimentos

Registro local de 29/11/2026, após inspeção dos resultados históricos dos ensembles e antes de executar os novos modelos. Não constitui pré-registro dos ensembles originais: o histórico disponível reúne texto e resultados no mesmo commit b221b09 e não demonstra precedência. A hipótese original não previu qual família de ensemble ganharia mais; essa lacuna é irrecuperável retrospectivamente.

Preservar dados, checksum, seed 42 e índices 60/20/20. Vinte configurações aleatórias por família. Para logística e SVM, sortear 10 configurações e comparar cada uma com PAY numérico e categórico (20 no total, comparação pareada de representação). Categorias nominais sempre one-hot nesses modelos e no CART. Ensembles mantêm representação original para preservar a comparação histórica; limiares em categorias nominais são limitação explícita.

Nova expectativa, informada pelos resultados antigos: PAY categórico deve melhorar AP da logística em relação a PAY numérico. Será refutada se a melhor configuração categórica não superar a melhor numérica na validação. Não é hipótese cega aos ensembles. Não usar novas curvas para ampliar busca após observar teste.

Calibração: scores out-of-fold em 3 folds estratificados internos ao treino, refazendo todo pipeline. Comparar sigmoid e isotônica e, quando existir, probabilidade original; escolher por menor log loss na validação. Escolher família final por AP de validação da configuração antes da calibração (critério primário); fixar seu método probabilístico escolhido por log loss. Sem reajuste em treino+validação. Congelar configuração e hashes dos modelos antes de avaliar teste.

Limiares: 0,5 e Bayes 1/6; limiar empírico adicional minimiza custo na validação, com desempate pela proximidade a 1/6. Custos FN=5, FP=1; nenhum custo real foi estimado. Comparações por bootstrap pareado de previsões fixas, 1000 reamostragens; intervalos percentis de 95%, não corrigidos para multiplicidade. Aprendizado: 20/40/60/80/100% do treino com 3 seeds; validação fixa. Sensibilidade e decomposição históricas reexecutadas no ambiente fixado, sem resorteio externo. Diagnóstico de duplicatas não exclui linhas nem muda a amostragem.

O código histórico avalia modelos em validação e só computa estatísticas descritivas globais; não foram encontrados resultados preditivos de teste. Não se pode atestar o que ocorreu fora do histórico disponível. A avaliação final será uma etapa explícita, separada de `all`.
