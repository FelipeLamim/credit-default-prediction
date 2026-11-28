"""Caminhos do projeto e leitura da configuração YAML."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

DEFAULT_CONFIG = CONFIGS_DIR / "default.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Lê o YAML de configuração (caminhos relativos são relativos à raiz do projeto)."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(path: str | Path) -> Path:
    """Converte um caminho da configuração em absoluto a partir da raiz do projeto."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def set_seed(seed: int) -> None:
    """Fixa as fontes globais de aleatoriedade.

    Os estimadores do scikit-learn devem receber ``random_state`` explicitamente;
    isto cobre apenas código que usa os geradores globais.
    """
    random.seed(seed)
    np.random.seed(seed)
