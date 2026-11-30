"""Particionamento estratificado treino/validação/teste com índices versionados.

Os índices são gerados uma única vez (``uv run python src/main.py prepare``) e salvos em CSV.
Todos os modelos devem carregar as partições com :func:`load_splits` em vez de
re-sortear, garantindo que os dois integrantes usam exatamente os mesmos dados.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from credit_default.config import load_config, resolve

SPLITS = ("train", "val", "test")


def make_splits(
    y: pd.Series, train: float, val: float, test: float, seed: int
) -> dict[str, np.ndarray]:
    """Divide os índices de ``y`` em treino/validação/teste estratificados pelo alvo."""
    if not np.isclose(train + val + test, 1.0):
        raise ValueError("As frações de treino, validação e teste devem somar 1.")

    idx = y.index.to_numpy()
    idx_train, idx_rest = train_test_split(
        idx, train_size=train, stratify=y.loc[idx], random_state=seed
    )
    idx_val, idx_test = train_test_split(
        idx_rest,
        test_size=test / (val + test),
        stratify=y.loc[idx_rest],
        random_state=seed,
    )
    return {
        "train": np.sort(idx_train),
        "val": np.sort(idx_val),
        "test": np.sort(idx_test),
    }


def save_splits(splits: dict[str, np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.concat(
        [pd.DataFrame({"index": splits[s], "split": s}) for s in SPLITS], ignore_index=True
    ).sort_values("index")
    frame.to_csv(path, index=False)


def load_splits(cfg: dict | None = None, n_samples: int | None = None) -> dict[str, np.ndarray]:
    """Lê os índices versionados em ``data/splits/``."""
    cfg = cfg or load_config()
    path = resolve(cfg["split"]["file"])
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe. Rode `uv run python src/main.py prepare`.")
    frame = pd.read_csv(path)
    validate_split_frame(frame, n_samples)
    return {s: frame.loc[frame["split"] == s, "index"].to_numpy() for s in SPLITS}


def get_partitions(
    X: pd.DataFrame, y: pd.Series, cfg: dict | None = None
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Atalho: ``{"train": (X_tr, y_tr), "val": (...), "test": (...)}``."""
    if not X.index.equals(y.index):
        raise ValueError("Índices de X e y não coincidem.")
    splits = load_splits(cfg, len(X))
    return {s: (X.loc[splits[s]], y.loc[splits[s]]) for s in SPLITS}


def validate_split_frame(frame: pd.DataFrame, n_samples: int | None = None) -> None:
    """Rejeita duplicação, lacunas, rótulos inválidos e índices fora da base."""
    if set(frame.columns) != {"index", "split"} or frame.isna().any().any():
        raise ValueError("CSV de partições deve conter index/split sem faltantes.")
    if not pd.api.types.is_integer_dtype(frame["index"]):
        raise ValueError("Índices devem ser inteiros.")
    n = len(frame) if n_samples is None else n_samples
    if set(frame["split"]) != set(SPLITS):
        raise ValueError("Rótulos permitidos: train, val, test; todos devem estar presentes.")
    if frame["index"].duplicated().any() or not np.array_equal(np.sort(frame["index"]), np.arange(n)):
        raise ValueError("Partições precisam de cobertura exata, limites válidos e índices únicos/disjuntos.")
