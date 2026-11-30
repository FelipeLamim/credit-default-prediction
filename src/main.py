"""Pipeline local. `all` desenvolve modelos sem avaliar teste; `final` é explícito."""
from __future__ import annotations
import argparse
from pathlib import Path
from threadpoolctl import threadpool_limits
from credit_default.config import DEFAULT_CONFIG, RESULTS_DIR, load_config, resolve, set_seed
from credit_default.data import load_dataset
from credit_default.splits import make_splits, save_splits, load_splits
from credit_default.artifacts import stage_run


def prepare(cfg):
    X,y = load_dataset(cfg)
    path = resolve(cfg['split']['file'])
    if not path.exists():
        s = cfg['split']
        save_splits(make_splits(y,s['train'],s['val'],s['test'],cfg['seed']),path)
    splits = load_splits(cfg,len(X))
    for name,idx in splits.items():
        print(f'{name}: {len(idx)} amostras, positivos={y.loc[idx].mean():.6f}')


def dispatch(stage,cfg,report_source=None):
    if stage=='prepare':
        prepare(cfg)
        from credit_default.audit import run_audit
        run_audit(cfg)
    elif stage=='sanity':
        from credit_default.sanity import run_sanity_gate
        from credit_default.audit import run_instructor_gate
        run_sanity_gate(cfg); run_instructor_gate(cfg)
    elif stage=='bases':
        from credit_default.base_models import run_base_models
        run_base_models(cfg)
    elif stage=='diagnostics':
        from credit_default.base_models import run_diagnostics
        run_diagnostics(cfg)
    elif stage=='ensembles':
        from credit_default.ensembles import run_ensembles
        run_ensembles(cfg)
    elif stage=='calibrate':
        from credit_default.calibration import run_calibration
        run_calibration(cfg)
    elif stage=='benchmark':
        from credit_default.evaluation import run_benchmark
        run_benchmark(cfg)
    elif stage=='interpret':
        from credit_default.interpretation import run_interpretation
        run_interpretation(cfg)
    elif stage=='uncertainty':
        from credit_default.diagnostics import run_uncertainty
        run_uncertainty(cfg)
    elif stage=='final':
        from credit_default.evaluation import run_final
        run_final(cfg)
    elif stage=='render':
        from credit_default.reporting import render
        render(cfg,report_source)
    elif stage=='verify':
        from credit_default.verification import verify
        verify(cfg,report_source)


def main(argv=None):
    stages=['prepare','sanity','bases','ensembles','diagnostics','calibrate','benchmark','interpret','uncertainty','final','render','verify']
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',nargs='?',default='all',choices=stages+['all'])
    parser.add_argument('--config',default=str(DEFAULT_CONFIG))
    parser.add_argument('--report-source',type=Path,help='Fonte LaTeX externa opcional, somente para render/verify.')
    args=parser.parse_args(argv)
    if args.report_source is not None and args.stage not in ['render','verify']:
        parser.error('--report-source é válido somente com render ou verify.')
    if (RESULTS_DIR/'final_metrics.csv').exists() and args.stage in ['all','sanity','bases','ensembles','calibrate']:
        parser.error('Esta execução já foi finalizada. Preserve-a e use scripts/reproduce.py --destination ../reproducao para uma reprodução limpa.')
    cfg=load_config(args.config);set_seed(cfg['seed'])
    selected=[s for s in stages if s not in ['final','render','verify']] if args.stage=='all' else [args.stage]
    for stage in selected:
        print(f'=== {stage} ===',flush=True)
        with stage_run(stage,cfg),threadpool_limits(limits=1):
            dispatch(stage,cfg,args.report_source)

if __name__=='__main__':
    main()
