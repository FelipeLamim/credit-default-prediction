"""Métricas de avaliação e regra de decisão por custos (risco de Bayes)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss, log_loss, precision_recall_curve, auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def bayes_threshold(cost_fn: float, cost_fp: float) -> float:
    """Limiar que minimiza o risco esperado para probabilidades calibradas.

    Prever positivo quando ``p * C_FN > (1 - p) * C_FP``, i.e. ``p > C_FP / (C_FP + C_FN)``.
    Com C_FN = 5 e C_FP = 1, o limiar é 1/6.
    """
    if cost_fn < 0 or cost_fp < 0 or cost_fn + cost_fp <= 0:
        raise ValueError("Custos devem ser não negativos e sua soma positiva.")
    return cost_fp / (cost_fp + cost_fn)


def expected_cost(y_true: np.ndarray, y_pred: np.ndarray, cost_fn: float, cost_fp: float) -> float:
    """Custo médio por cliente sob a matriz de perdas (acertos custam zero)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((fn * cost_fn + fp * cost_fp) / len(y_true))


def ap_interval(y_true, proba, seed: int, rounds: int = 1000) -> tuple[float, float]:
    """Intervalo de 95% para a AP por bootstrap das amostras avaliadas."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(rounds):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append(average_precision_score(y_true[idx], proba[idx]))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def evaluate(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float = 0.5,
    cost_fn: float | None = None,
    cost_fp: float | None = None,
) -> dict[str, float]:
    """Métricas do protocolo: AP (principal), ROC-AUC e métricas no limiar dado."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    if len(y_true) != len(proba) or not len(y_true) or not np.isfinite(proba).all() or np.any((proba < 0) | (proba > 1)):
        raise ValueError("Probabilidades devem ser finitas, em [0, 1], com tamanho do alvo.")
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    precision, recall, _ = precision_recall_curve(y_true, proba)
    out = {
        "average_precision": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc_trapezoid": auc(recall, precision),
        "brier": brier_score_loss(y_true, proba),
        "log_loss": log_loss(y_true, proba, labels=[0, 1]),
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    if cost_fn is not None and cost_fp is not None:
        out["expected_cost"] = expected_cost(y_true, y_pred, cost_fn, cost_fp)
    return {k: float(v) if isinstance(v, np.floating) else v for k, v in out.items()}
