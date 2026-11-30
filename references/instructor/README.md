# Materiais do professor (referência, não autoria da equipe)

Página e arquivos baixados em 29/11/2026 da URL do enunciado fornecida pelo usuário. A página foi inacessível no navegador da ferramenta, mas acessível via HTTPS com curl. O PDF local é uma impressão de 10 páginas da mesma página; a leitura integral e comparação dos critérios, seis seções, prazo, ambiente e entregáveis não revelou conflito substantivo. O notebook acrescenta Breast Cancer à lista de exemplos proibidos; não afeta esta base.

- PDF local original: `../entregaveis/referencias/enunciado.pdf` a partir da raiz do repositório, entregue separadamente; a página HTML oficial abaixo mantém o enunciado acessível no clone.
- `projeto.html`: página oficial capturada.
- `projeto_apoio_gate_sanidade.ipynb`: referência intacta; somente células 1/2 são usadas por `audit.py`. Não executamos o exemplo de câncer. Removemos somente a supressão global de avisos ao carregar os imports.
- `pyproject.example.toml`: especificação de exemplo do professor, mantida separadamente. Inspecionada: inclui LightGBM/XGBoost/seaborn/Jupyter, desnecessários ao pipeline escolhido. O projeto mantém seus metadados, Python 3.12 e lock original, acrescentando apenas dependências diretas efetivamente usadas e pytest por uv.

O notebook usa 5 folds estratificados, F1 ponderado e logística L2 C=1 padronizada; o gate anterior usa validação fixa e F1 positivo. A função original é executada em 18.000 linhas de treino, protegendo o teste; os resultados não são declarados idênticos. O apoio menciona MC886, enquanto a identificação do projeto fornecida pelos autores é MC846, preservada no relatório.
