"""Random Forest e Gradient Boosting: ajuste, sensibilidade, viés-variância e interpretabilidade."""

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler
from sklearn.tree import DecisionTreeClassifier

from credit_default.config import FIGURES_DIR, RESULTS_DIR
from credit_default.artifacts import save_model, save_predictions, write_json
from credit_default.diagnostics import decompose_predictions
from credit_default.data import load_dataset
from credit_default.metrics import ap_interval, evaluate
from credit_default.splits import get_partitions

MODELS = {
    "random_forest": (
        RandomForestClassifier(n_jobs=4),
        {
            "n_estimators": [100, 200, 300, 500],
            "max_depth": [None, 5, 10, 15, 20],
            "min_samples_leaf": [1, 2, 5, 10, 20],
            "max_features": ["sqrt", 0.3, 0.5],
        },
    ),
    "gradient_boosting": (
        GradientBoostingClassifier(),
        {
            "n_estimators": [100, 200, 300, 500],
            "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
            "max_depth": [2, 3, 4, 5],
            "subsample": [0.7, 0.85, 1.0],
            "min_samples_leaf": [1, 10, 50],
        },
    ),
}
NAMES = {"random_forest": "Random Forest", "gradient_boosting": "Gradient Boosting"}


def ap(model, X, y):
    return average_precision_score(y, model.predict_proba(X)[:, 1])


def save_fig(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=150)
    plt.close(fig)


def plot_train_val(ax, df, col, title):
    ax.plot(df[col], df["train"], "o-", label="treino")
    ax.plot(df[col], df["val"], "o-", label="validação")
    ax.set_xlabel(col)
    ax.set_ylabel("AP")
    ax.set_title(title)
    ax.legend()


def tune(name, parts, cfg):
    base, space = MODELS[name]
    X_tr, y_tr = parts["train"]
    X_va, y_va = parts["val"]
    sampler = ParameterSampler(space, n_iter=cfg["tuning"]["n_iter"], random_state=cfg["seed"])

    rows, best, best_params, best_ap, best_fit = [], None, None, -1.0, None
    search_start = time.perf_counter()
    for candidate_index, params in enumerate(sampler):
        model = clone(base).set_params(random_state=cfg["seed"], **params)
        start = time.perf_counter()
        model.fit(X_tr, y_tr)
        fit_seconds = time.perf_counter() - start
        ap_val = ap(model, X_va, y_va)
        print(f"{name} {candidate_index+1}: AP={ap_val:.4f}", flush=True)
        rows.append(
            {**params, "fit_seconds": fit_seconds, "ap_train": ap(model, X_tr, y_tr), "ap_val": ap_val}
        )
        if ap_val > best_ap:
            best, best_params, best_ap, best_fit = model, params, ap_val, fit_seconds

    table = pd.DataFrame(rows).sort_values("ap_val", ascending=False)
    table.to_csv(RESULTS_DIR / f"{name}_search.csv", index=False)
    print(f"{NAMES[name]}: melhor AP de validação = {best_ap:.4f} com {best_params}")
    return best, best_params, best_fit, time.perf_counter() - search_start


def sensitivity_rf(params, parts, cfg):
    X_tr, y_tr = parts["train"]
    X_va, y_va = parts["val"]
    base = RandomForestClassifier(n_jobs=cfg["execution"]["n_jobs"], random_state=cfg["seed"], **params)

    trees = []
    model = clone(base).set_params(warm_start=True)
    for n in [1, 5, 10, 25, 50, 100, 200, 300, 500]:
        model.set_params(n_estimators=n).fit(X_tr, y_tr)
        trees.append({"n_estimators": n, "train": ap(model, X_tr, y_tr), "val": ap(model, X_va, y_va)})

    depths = []
    for d in [2, 4, 6, 8, 10, 12, 15, 20, 30]:
        model = clone(base).set_params(max_depth=d).fit(X_tr, y_tr)
        depths.append({"max_depth": d, "train": ap(model, X_tr, y_tr), "val": ap(model, X_va, y_va)})

    trees, depths = pd.DataFrame(trees), pd.DataFrame(depths)
    trees.to_csv(RESULTS_DIR / "random_forest_n_estimators.csv", index=False)
    depths.to_csv(RESULTS_DIR / "random_forest_max_depth.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    plot_train_val(axes[0], trees, "n_estimators", "Random Forest: número de árvores")
    axes[0].set_xscale("log")
    plot_train_val(axes[1], depths, "max_depth", "Random Forest: profundidade máxima")
    save_fig(fig, "random_forest_sensitivity")


def sensitivity_gb(params, parts, cfg):
    X_tr, y_tr = parts["train"]
    X_va, y_va = parts["val"]
    base = GradientBoostingClassifier(random_state=cfg["seed"], **params)

    rows = []
    for lr in [0.01, 0.05, 0.1, 0.3]:
        model = clone(base).set_params(learning_rate=lr, n_estimators=1000).fit(X_tr, y_tr)
        stages = zip(model.staged_predict_proba(X_tr), model.staged_predict_proba(X_va))
        for m, (p_tr, p_va) in enumerate(stages, start=1):
            if m == 1 or m % 10 == 0:
                rows.append(
                    {
                        "learning_rate": lr,
                        "n_estimators": m,
                        "train": average_precision_score(y_tr, p_tr[:, 1]),
                        "val": average_precision_score(y_va, p_va[:, 1]),
                    }
                )
    stages = pd.DataFrame(rows)

    depths = []
    for d in [1, 2, 3, 4, 5, 6, 8]:
        model = clone(base).set_params(max_depth=d).fit(X_tr, y_tr)
        depths.append({"max_depth": d, "train": ap(model, X_tr, y_tr), "val": ap(model, X_va, y_va)})
    depths = pd.DataFrame(depths)

    stages.to_csv(RESULTS_DIR / "gradient_boosting_stages.csv", index=False)
    depths.to_csv(RESULTS_DIR / "gradient_boosting_max_depth.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for lr, df in stages.groupby("learning_rate"):
        line = axes[0].plot(df["n_estimators"], df["val"], label=f"η = {lr}")[0]
        axes[0].plot(df["n_estimators"], df["train"], "--", color=line.get_color(), alpha=0.6)
    axes[0].set_xlabel("n_estimators")
    axes[0].set_ylabel("AP")
    axes[0].set_title("Gradient Boosting: iterações (tracejado = treino)")
    axes[0].legend()
    plot_train_val(axes[1], depths, "max_depth", "Gradient Boosting: profundidade máxima")
    save_fig(fig, "gradient_boosting_sensitivity")


def bias_variance(models, parts, cfg):
    """Decomposição empírica em rótulos fixos, condicional aos hiperparâmetros.

    ddof=1 e correção v/B preservam exatamente Brier = termo centrado + v.
    Não identificam viés populacional ou ruído de Bayes.
    """
    X_tr, y_tr = parts["train"]
    X_va, y_va = parts["val"]
    y = y_va.to_numpy()
    rounds = cfg["ensembles"]["bootstrap_rounds"]
    rng = np.random.default_rng(cfg["seed"])
    samples = [rng.integers(0, len(X_tr), len(X_tr)) for _ in range(rounds)]

    rows = []
    for label, model in models.items():
        preds = np.array(
            [
                clone(model).fit(X_tr.iloc[idx], y_tr.iloc[idx]).predict_proba(X_va)[:, 1]
                for idx in samples
            ]
        )
        from credit_default.artifacts import PREDICTIONS_DIR
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(PREDICTIONS_DIR / f"bootstrap_{len(rows)}.npz", predictions=preds, y=y, index=y_va.index.to_numpy())
        rows.append({"model": label, **decompose_predictions(preds, y, cfg["seed"])})

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "bias_variance.csv", index=False)
    print(table.round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(table["centered_term"], table["model"], "o")
    axes[0].set_xlabel("termo centrado corrigido (rótulos fixos)")
    axes[0].invert_yaxis()
    axes[1].barh(table["model"], table["variance"], color="tab:orange")
    axes[1].set_xlabel("variância")
    axes[1].invert_yaxis()
    axes[1].set_yticklabels([])
    fig.suptitle(f"Decomposição do Brier na validação ({rounds} reamostragens bootstrap)")
    save_fig(fig, "bias_variance")


def interpret(name, model, parts, cfg):
    X_va, y_va = parts["val"]
    perm = permutation_importance(
        model,
        X_va,
        y_va,
        scoring="average_precision",
        n_repeats=cfg["ensembles"]["permutation_repeats"],
        random_state=cfg["seed"],
    )
    table = pd.DataFrame(
        {
            "mdi": model.feature_importances_,
            "mda": perm.importances_mean,
            "mda_std": perm.importances_std,
        },
        index=X_va.columns,
    ).sort_values("mda", ascending=False)
    table["rank_mdi"] = table["mdi"].rank(ascending=False).astype(int)
    table["rank_mda"] = table["mda"].rank(ascending=False).astype(int)
    table.to_csv(RESULTS_DIR / f"{name}_importances.csv", index_label="feature")

    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    mdi = table["mdi"].sort_values()
    axes[0].barh(mdi.index, mdi)
    axes[0].set_title("MDI (impureza, treino)")
    mda = table["mda"].sort_values()
    axes[1].barh(mda.index, mda, xerr=table.loc[mda.index, "mda_std"])
    axes[1].set_title("MDA (permutação, queda de AP na validação)")
    fig.suptitle(NAMES[name])
    save_fig(fig, f"{name}_importances")

    top2 = list(table.index[:2])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    PartialDependenceDisplay.from_estimator(
        model,
        X_va.astype(float),  # o scikit-learn não aceita colunas inteiras no PDP
        top2,
        response_method="predict_proba",
        method="brute",
        ax=axes,
    )
    for ax in axes:
        ax.set_ylabel("P(inadimplência) média")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 4))
    fig.suptitle(f"{NAMES[name]}: dependência parcial")
    save_fig(fig, f"{name}_pdp")


def run_ensembles(cfg):
    X, y = load_dataset(cfg)
    parts = get_partitions(X, y, cfg)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    X_va, y_va = parts["val"]

    best, summary = {}, {}
    for name in MODELS:
        model, params, fit_seconds, search_seconds = tune(name, parts, cfg)
        save_model(name, model, cfg)
        best[name] = model
        start = time.perf_counter()
        proba = model.predict_proba(X_va)[:, 1]
        predict_seconds = time.perf_counter() - start

        save_predictions(name, "val", y_va, proba, proba)
        summary[name] = {
            "search_wall_seconds": search_seconds,
            "params": params,
            "val": evaluate(y_va, proba),
            "val_ap_ci95": ap_interval(y_va, proba, cfg["seed"]),
            "fit_seconds": fit_seconds,
            "predict_seconds_val_batch": predict_seconds,
        }
    path = RESULTS_DIR / "ensembles_best.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    sensitivity_rf(summary["random_forest"]["params"], parts, cfg)
    sensitivity_gb(summary["gradient_boosting"]["params"], parts, cfg)

    rf, gb = best["random_forest"], best["gradient_boosting"]
    seed = cfg["seed"]
    models = {
        "árvore do RF": clone(rf).set_params(n_estimators=1, random_state=seed),
        "Random Forest": rf,
        "árvore rasa (comparador)": DecisionTreeClassifier(
            max_depth=gb.max_depth, min_samples_leaf=gb.min_samples_leaf, random_state=seed
        ),
        "Gradient Boosting": gb,
    }
    bias_variance(models, parts, cfg)

    for name, model in best.items():
        interpret(name, model, parts, cfg)
