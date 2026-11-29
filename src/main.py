"""Pipeline principal: ``uv run python src/main.py [etapa]``.

Etapas:
  prepare    confere a base e gera os índices de treino/validação/teste
  sanity     checagens de dados e gate de sanidade (baseline na validação)
  ensembles  Random Forest e Gradient Boosting: ajuste, sensibilidade,
             viés-variância, importâncias e dependência parcial
  all        executa todas as etapas em ordem (padrão)
"""

from __future__ import annotations

import argparse

from credit_default.config import DEFAULT_CONFIG, load_config, resolve, set_seed
from credit_default.data import load_dataset
from credit_default.ensembles import run_ensembles
from credit_default.sanity import run_sanity_gate
from credit_default.splits import make_splits, save_splits


def prepare(cfg: dict, force: bool = False) -> None:
    X, y = load_dataset(cfg)
    path = resolve(cfg["split"]["file"])
    if path.exists() and not force:
        print(f"Partições já existem em {path} (use --force para regerar).")
        return
    s = cfg["split"]
    splits = make_splits(y, s["train"], s["val"], s["test"], seed=cfg["seed"])
    save_splits(splits, path)
    for name, idx in splits.items():
        print(f"{name:>5}: {len(idx):>6} amostras, taxa de positivos = {y.loc[idx].mean():.4f}")
    print(f"Índices salvos em {path}")


STAGES = {
    "prepare": lambda cfg, args: prepare(cfg, force=args.force),
    "sanity": lambda cfg, args: run_sanity_gate(cfg),
    "ensembles": lambda cfg, args: run_ensembles(cfg),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("stage", nargs="?", default="all", choices=[*STAGES, "all"])
    parser.add_argument(
        "--config", default=str(DEFAULT_CONFIG), help="arquivo YAML de configuração"
    )
    parser.add_argument("--force", action="store_true", help="regerar artefatos existentes")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    stages = list(STAGES) if args.stage == "all" else [args.stage]
    for name in stages:
        print(f"\n=== {name} ===")
        STAGES[name](cfg, args)


if __name__ == "__main__":
    main()
