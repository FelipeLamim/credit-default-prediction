"""Gate de sanidade do enunciado: N >= 1000, d >= 8 e baseline linear ingênuo <= 0,92.

Também reúne as checagens básicas da Seção 1 do relatório (faltantes, duplicatas,
códigos fora da documentação, proporção de classes).
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_default.config import RESULTS_DIR, load_config
from credit_default.data import ORDINAL, load_dataset
from credit_default.metrics import evaluate
from credit_default.splits import get_partitions

# Valores documentados pela UCI; o resto é tratado como anomalia a reportar.
DOCUMENTED_CODES = {
    "SEX": {1, 2},
    "EDUCATION": {1, 2, 3, 4},
    "MARRIAGE": {1, 2, 3},
}


def data_checks(X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    undocumented = {
        col: {
            int(v): int(n) for v, n in X[col].value_counts().sort_index().items() if v not in codes
        }
        for col, codes in DOCUMENTED_CODES.items()
    }
    pay_values = sorted({int(v) for c in ORDINAL for v in X[c].unique()})
    return {
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "missing_values": int(X.isna().sum().sum() + y.isna().sum()),
        "duplicated_rows": int(pd.concat([X, y], axis=1).duplicated().sum()),
        "positive_rate": float(y.mean()),
        "class_counts": {int(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "undocumented_codes": undocumented,
        "pay_status_values": pay_values,
        "customers_with_negative_bill": int((X.filter(like="BILL_AMT") < 0).any(axis=1).sum()),
    }


def baseline_scores(X: pd.DataFrame, y: pd.Series, cfg: dict) -> dict[str, dict[str, float]]:
    """Ajusta no treino e avalia na validação: classe majoritária e logística sem tuning."""
    parts = get_partitions(X, y, cfg)
    X_tr, y_tr = parts["train"]
    X_va, y_va = parts["val"]

    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logistic_naive": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=cfg["seed"])
        ),
    }
    out = {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        from credit_default.artifacts import save_model, save_predictions
        save_model(name, model, cfg)
        save_predictions(name, "val", y_va, model.predict_proba(X_va)[:, 1], model.predict_proba(X_va)[:, 1])
        out[name] = evaluate(y_va, model.predict_proba(X_va)[:, 1])
    return out


def run_sanity_gate(cfg: dict | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    gate = cfg["sanity_gate"]
    X, y = load_dataset(cfg)

    checks = data_checks(X, y)
    baselines = baseline_scores(X, y, cfg)
    lin = baselines["logistic_naive"]
    limit = gate["max_baseline_score"]

    criteria = {
        "n_samples_ok": checks["n_samples"] >= gate["min_samples"],
        "n_features_ok": checks["n_features"] >= gate["min_features"],
        "baseline_accuracy_ok": lin["accuracy"] <= limit,
        "baseline_f1_ok": lin["f1"] <= limit,
        "baseline_roc_auc_ok": lin["roc_auc"] <= limit,
    }
    report = {
        "checks": checks,
        "baselines_on_validation": baselines,
        "criteria": criteria,
        "passed": all(criteria.values()),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "sanity_gate.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nGate {'APROVADO' if report['passed'] else 'REPROVADO'} — salvo em {out_path}")
    if not report["passed"]:
        raise RuntimeError("Gate de sanidade reprovado.")
    return report
