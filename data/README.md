# Dados e atribuição

**Default of Credit Card Clients**, I-Cheng Yeh. Citação indicada pela UCI: Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C55S3H.

Fonte oficial: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (consultada em 29/11/2026). A página identifica licença **Creative Commons Attribution 4.0 International (CC BY 4.0)**: https://creativecommons.org/licenses/by/4.0/ . A atribuição e a origem devem acompanhar a redistribuição.

O arquivo `raw/default of credit card clients.xls` está incluído, sem modificações no conteúdo original. SHA-256: `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`. Se ausente, obtenha o XLS pelo botão Download da página oficial e confira esse hash; o carregador recusa conteúdo diferente. Não é necessário acesso à rede para executar o projeto com o arquivo incluído.

O código exclui ID dos preditores, interpreta o alvo como inadimplência e aplica transformações dentro dos pipelines. Nenhuma linha foi removida. `splits/splits_seed42.csv` é derivado do conjunto, com índices estratificados persistidos de treino/validação/teste (60/20/20). O protocolo e as limitações de padrões repetidos estão nos documentos técnicos.
