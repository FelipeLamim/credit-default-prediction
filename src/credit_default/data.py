"""Carregamento da base Default of Credit Card Clients (UCI id 350).

O arquivo original é versionado em ``data/raw/`` e conferido pelo SHA-256
registrado na configuração antes de cada leitura.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from credit_default.config import load_config, resolve

TARGET = "default"
ID_COLUMN = "ID"
RAW_TARGET = "default payment next month"

# Grupos de atributos segundo a documentação da UCI.
CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE"]
# PAY_*: UCI documenta -1 = pagamento em dia e 1..9 = atraso.
# Os códigos -2 e 0 observados não têm semântica definida nessa documentação.
ORDINAL = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
CONTINUOUS = (
    ["LIMIT_BAL", "AGE"]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
)
FEATURES = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", *ORDINAL] + CONTINUOUS[2:]


def check_raw_data(cfg: dict | None = None) -> Path:
    """Confere se o .xls versionado é o arquivo original da UCI."""
    cfg = cfg or load_config()
    dcfg = cfg["data"]
    path = resolve(dcfg["raw_file"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != dcfg["sha256"]:
        raise RuntimeError(
            f"SHA-256 de {path} não confere ({digest} != {dcfg['sha256']}). "
            "A base pode ter mudado; os resultados não seriam reproduzíveis."
        )
    return path


def load_dataset(cfg: dict | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Retorna ``(X, y)``: 23 atributos explicativos e alvo binário (1 = inadimplente).

    A coluna ``ID`` é descartada. Nenhum tratamento dependente dos dados é feito aqui:
    recodificação, escalonamento etc. devem ser ajustados apenas no treino.
    O índice de ``X`` e ``y`` é a posição da linha no arquivo original (0..N-1),
    que é o que ``data/splits/`` referencia.
    """
    path = check_raw_data(cfg)
    df = pd.read_excel(path, header=1, engine="calamine")
    df = df.rename(columns={RAW_TARGET: TARGET}).drop(columns=[ID_COLUMN])
    df = df.reset_index(drop=True)

    missing = set(FEATURES) - set(df.columns)
    if missing:
        raise RuntimeError(f"Colunas esperadas ausentes: {sorted(missing)}")

    X = df[FEATURES].astype("int64")
    y = df[TARGET].astype("int64").rename(TARGET)
    return X, y
