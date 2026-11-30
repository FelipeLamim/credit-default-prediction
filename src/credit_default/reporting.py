"""Gera tabelas LaTeX e figuras a partir exclusivamente dos resultados executados."""
import json
import shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve
from credit_default.artifacts import PROJECT_ROOT, RESULTS_DIR, PREDICTIONS_DIR, digest, write_json
from credit_default.config import FIGURES_DIR
from credit_default.calibration import ALL_MODELS,FAMILIES

LABELS={'majority':'Majoritária','logistic_naive':'Logística ingênua','logistic':'Logística L1/L2',
        'cart':'CART','svm':'SVM RBF','random_forest':'Random Forest','gradient_boosting':'Gradient Boosting'}
METHODS={'raw':'original','sigmoid':'sigmoidal','isotonic':'isotônica'}
GENERATED=RESULTS_DIR/'tables'


def num(x,d=3):return f'{float(x):.{d}f}'.replace('.',',')
def tex(s):return str(s).replace('_',r'\_').replace('%',r'\%')


def table(filename,caption,label,headers,rows,align=None):
    align=align or 'l'+'r'*(len(headers)-1)
    content=['\\begin{table}[H]\\centering\\small',r'\setlength{\tabcolsep}{4pt}',
             f'\\caption{{{caption}}}\\label{{{label}}}',f'\\begin{{tabular}}{{{align}}}',r'\toprule',
             ' & '.join(headers)+r' \\',r'\midrule']
    content+=[' & '.join(map(str,row))+r' \\' for row in rows]
    content += [r'\bottomrule',r'\end{tabular}\end{table}']
    (GENERATED/f'{filename}.tex').write_text('\n'.join(content)+'\n')


def savefig(fig,name):
    fig.tight_layout();fig.savefig(FIGURES_DIR/f'{name}.png',dpi=180,bbox_inches='tight');plt.close(fig)


def reliability(y,p,bins=10):
    edges=np.unique(np.quantile(p,np.linspace(0,1,bins+1)))
    if len(edges)==1:
        assignments=np.zeros(len(p),dtype=int)
    else:
        assignments=np.searchsorted(edges[1:-1],p,side='right')
    rows=[]
    for group in np.unique(assignments):
        mask=assignments==group;n=int(mask.sum());rate=float(y[mask].mean())
        z=1.96;center=(rate+z*z/(2*n))/(1+z*z/n)
        half=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/(1+z*z/n)
        rows.append({'bin':int(group),'n':n,'mean_probability':float(p[mask].mean()),'positive_fraction':rate,
                     'wilson_low':center-half,'wilson_high':center+half})
    return pd.DataFrame(rows)


def render(cfg, report_source=None):
    plt.rcParams.update({'font.size':14,'axes.titlesize':14,'axes.labelsize':14,
                         'xtick.labelsize':13,'ytick.labelsize':13,'legend.fontsize':12})
    GENERATED.mkdir(parents=True,exist_ok=True);FIGURES_DIR.mkdir(exist_ok=True)
    render_ensemble_assets()
    final=pd.read_csv(RESULTS_DIR/'final_metrics.csv').set_index('model')
    intervals=pd.read_csv(RESULTS_DIR/'test_intervals.csv').set_index('model')
    raw_intervals=pd.read_csv(RESULTS_DIR/'test_raw_intervals.csv').set_index('model')
    decisions=pd.read_csv(RESULTS_DIR/'final_decisions.csv')
    base=json.loads((RESULTS_DIR/'base_best.json').read_text())
    ens=json.loads((RESULTS_DIR/'ensembles_best.json').read_text())
    frozen=json.loads((RESULTS_DIR/'selection_frozen.json').read_text());champ=frozen['champion']
    cal=pd.read_csv(RESULTS_DIR/'calibration_validation.csv')
    gate=json.loads((RESULTS_DIR/'sanity_gate.json').read_text())
    official=json.loads((RESULTS_DIR/'instructor_gate.json').read_text())
    audit=json.loads((RESULTS_DIR/'data_audit.json').read_text())
    macros={'TrainSkew':num(audit['train_pay_amt1_skew'],2),'OfficialAccuracy':num(official['mean_metrics']['test_accuracy']),
            'OfficialFone':num(official['mean_metrics']['test_f1_weighted']),'OfficialAuc':num(official['mean_metrics']['test_roc_auc']),
            'Champion':LABELS[champ],'ChampionTestAP':num(final.loc[champ,'average_precision']),
            'ChampionTestAuc':num(final.loc[champ,'roc_auc']),'ChampionTestBrier':num(final.loc[champ,'brier']),
            'ChampionAPLow':num(intervals.loc[champ,'ap_low']),'ChampionAPHigh':num(intervals.loc[champ,'ap_high'])}
    for label,key in [('Half','0.5'),('Bayes','bayes'),('Empirical','validation_empirical')]:
        row=decisions[(decisions.model==champ)&(decisions.rule==key)].iloc[0]
        macros['Champion'+label+'Cost']=num(row.expected_cost)
        macros['Champion'+label+'Recall']=num(row.recall)
        macros['Champion'+label+'Threshold']=num(row.threshold,4)
    (GENERATED/'values.tex').write_text('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k,v in macros.items())+'\n')
    table('gate_table','Linhas de base no treino/validação fixa; F1 refere-se à classe positiva.','tab:gate',
          ['Modelo','AP','ROC-AUC','Acurácia','F1','Revocação'],
          [[LABELS[n]]+[num(gate['baselines_on_validation'][n][k]) for k in ['average_precision','roc_auc','accuracy','f1','recall']]
           for n in ['majority','logistic_naive']])
    rows=[]
    for n in FAMILIES:
        if n in base: tr=base[n]['train_ap'];va=base[n]['val_ap']
        else:
            search=pd.read_csv(RESULTS_DIR/f'{n}_search.csv');r=search.loc[search.ap_val.idxmax()];tr=r.ap_train;va=r.ap_val
        rows.append([LABELS[n],num(tr),num(va),METHODS[frozen['models'][n]['method']]])
    table('validation_table','Desempenho na validação e procedimento de calibração selecionado.','tab:validation',
          ['Modelo','AP treino','AP validação','Procedimento probabilístico'],rows,align='lrrl')
    rows=[]
    for n in ALL_MODELS:
        r=final.loc[n];ci=intervals.loc[n]
        raw_ci=raw_intervals.loc[n]
        rows.append([LABELS[n],f"{num(r.raw_average_precision)} [{num(raw_ci.low)}; {num(raw_ci.high)}]",num(r.average_precision),num(r.roc_auc),num(r.brier),num(r.log_loss)])
    table('final_table',r'Teste: AP do score original (critério de escolha da família) e AP das probabilidades após seleção de calibração. IC 95\% de AP original por bootstrap fixo (1\,000); demais métricas usam probabilidades escolhidas.','tab:final',
          ['Modelo',r'AP original [IC 95\%]','AP prob.','AUC','Brier','Log loss'],rows)
    threshold=final.loc[ALL_MODELS,['method','threshold','precision','recall','f1']].reset_index()
    if not np.allclose(threshold.threshold,.5):
        raise ValueError('A tabela de classificação exige resultados salvos no limiar 0,5.')
    threshold.to_csv(RESULTS_DIR/'threshold_metrics_05.csv',index=False)
    procedure={'majority':'constante 0','logistic_naive':'original (sem calibração)'}
    table('threshold_table',r'Classificação no teste com limiar $t=0{,}5$ aplicado às probabilidades finais. Classe positiva: inadimplência. Precisão, revocação (recall) e F1 da classe positiva; quando não há predições positivas, a precisão é definida como zero.',
          'tab:threshold',['Modelo','Procedimento probabilístico','Precisão','Revocação','F1'],
          [[LABELS[row.model],procedure.get(row.model,METHODS[row.method]),num(row.precision),num(row.recall),num(row.f1)] for row in threshold.itertuples()],align='llrrr')
    rows=[]
    for n in FAMILIES:
        subset=cal[cal.model==n].set_index('method');selected=frozen['models'][n]['method']
        rows.append([LABELS[n]]+[num(subset.loc[m,'log_loss'],4) if m in subset.index else '---' for m in ['raw','sigmoid','isotonic']]+[METHODS[selected],num(subset.loc[selected,'brier'],4)])
    table('calibration_table','Log loss na validação para seleção probabilística; Brier do procedimento escolhido. A SVM original produz margem.','tab:calibration',
          ['Modelo','Original','Sigmoidal','Isotônica','Escolhido','Brier'],rows,align='lrrrlr')
    rows=[]
    for n in ALL_MODELS:
        subset=decisions[decisions.model==n].set_index('rule');a=subset.loc['0.5'];b=subset.loc['bayes'];ci=intervals.loc[n]
        rows.append([LABELS[n],num(a.expected_cost),num(b.expected_cost),
                    f"[{num(ci.cost_delta_bayes_minus_05_low)}; {num(ci.cost_delta_bayes_minus_05_high)}]",num(a.recall),num(b.recall)])
    table('cost_table',r'Custo médio no teste, $C_{FN}=5$, $C_{FP}=1$. IC pareado de $\Delta=C_{1/6}-C_{0,5}$; revocação da classe positiva.','tab:cost',
          ['Modelo','$C_{0,5}$','$C_{1/6}$',r'IC 95\% de $\Delta$','$R_{0,5}$','$R_{1/6}$'],rows)
    bv=pd.read_csv(RESULTS_DIR/'bias_variance.csv')
    table('bv_table','Decomposição empírica na validação, 20 reajustes bootstrap do treino. Intervalo da variância por reamostragem dos 20 vetores de predição (condicional aos rótulos fixos).','tab:bv',
          ['Modelo','Termo centrado',r'Variância [IC 95\%]','Brier médio'],
          [[tex(r.model),num(r.centered_term,4),f'{num(r.variance,4)} [{num(r.variance_low,4)}; {num(r.variance_high,4)}]',num(r.brier,4)] for r in bv.itertuples()])
    costs=pd.read_csv(RESULTS_DIR/'computational_cost.csv');rows=[]
    for n in FAMILIES:
        r=costs[(costs.model==n)&(costs.procedure=='selected_probability')].iloc[0]
        search=base[n]['search_wall_seconds'] if n in base else ens[n]['search_wall_seconds']
        rows.append([LABELS[n],num(search,1),num(r.base_fit_median_seconds,3),num(1000*r.inference_median_seconds,2),num(1000*r.inference_single_median_seconds,2)])
    table('timing_table','Tempos medidos nesta execução em CPU. Busca: tempo de parede; ajuste base: mediana de 3 repetições; inferência do procedimento probabilístico: mediana de 10 após aquecimento.','tab:timing',
          ['Modelo','Busca (s)','Ajuste base (s)',r'Lote 6\,000 (ms)','Uma linha (ms)'],rows)
    imp=pd.read_csv(RESULTS_DIR/'interpretation_comparison.csv').sort_values('gradient_boosting_mda',ascending=False)
    table('importance_table',r'Atributos de maior MDA do GB. MDI normalizada; MDA é queda de AP na validação. $s_{\ell}$ é desvio padrão da contribuição da variável no logit da logística, calculado no treino.','tab:importance',
          ['Atributo','RF MDI','RF MDA','GB MDI','GB MDA',r'$s_{\ell}$'],
          [[tex(r.feature)]+[num(getattr(r,c)) for c in ['random_forest_mdi','random_forest_mda','gradient_boosting_mdi','gradient_boosting_mda','linear_contribution_sd']] for r in imp.head(6).itertuples()])
    paired=pd.read_csv(RESULTS_DIR/'test_paired_ap.csv');rows=[]
    for n in ['logistic','cart','svm','random_forest']:
        r=paired[((paired.model_a==champ)&(paired.model_b==n))|((paired.model_b==champ)&(paired.model_a==n))].iloc[0]
        d,lo,hi=(r.ap_difference,r.low,r.high) if r.model_a==champ else (-r.ap_difference,-r.high,-r.low)
        rows.append([LABELS[champ]+' $-$ '+LABELS[n],num(d),f'[{num(lo)}; {num(hi)}]'])
    table('paired_table',r'Diferenças pareadas de AP das probabilidades finais no teste, após escolha de calibração na validação. IC por 1\,000 reamostragens pareadas, sem ajuste de multiplicidade. Scores originais são comparados no texto.','tab:paired',
          ['Comparação',r'$\Delta$ AP',r'IC 95\%'],rows)
    # Curvas de aprendizado: bandas de um desvio entre subamostras, não IC populacional.
    learning=pd.read_csv(RESULTS_DIR/'learning_curves.csv');valid=pd.read_csv(RESULTS_DIR/'validation_curves.csv')
    fig,axes=plt.subplots(1,3,figsize=(12,3.3))
    for ax,n in zip(axes,['logistic','cart','svm']):
        d=learning[learning.model==n].groupby('n')[['train','val']].agg(['mean','std'])
        for metric,label in [('train','treino'),('val','validação')]:
            mean=d[(metric,'mean')];std=d[(metric,'std')]
            ax.plot(d.index,mean,'o-',label=label);ax.fill_between(d.index,mean-std,mean+std,alpha=.15)
        ax.set_title(LABELS[n]);ax.set_xlabel('Amostras de treino');ax.set_ylabel('AP');ax.legend();ax.grid(alpha=.2)
    savefig(fig,'learning_curves')
    fig,axes=plt.subplots(1,3,figsize=(12,3.3))
    for ax,n in zip(axes,['logistic','cart','svm']):
        d=valid[valid.model==n]
        ax.plot(d.value,d.train,'o-',label='treino');ax.plot(d.value,d.val,'o-',label='validação')
        if n!='cart':ax.set_xscale('log')
        ax.set_xlabel(d.parameter.iloc[0]);ax.set_ylabel('AP');ax.set_title(LABELS[n]);ax.legend();ax.grid(alpha=.2)
    savefig(fig,'validation_curves')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    bands=dict(np.load(PREDICTIONS_DIR/'test_curve_bands.npz'))
    # Bandas já calculadas na avaliação final: renderização não altera previsões/reamostragens.
    for n in ALL_MODELS:
        frame=pd.read_csv(PREDICTIONS_DIR/f'{n}_test.csv');y=frame.y.to_numpy();p=frame.probability.to_numpy()
        fpr,tpr,_=roc_curve(y,p);precision,recall,_=precision_recall_curve(y,p)
        axes[0].plot(fpr,tpr,label=LABELS[n],lw=1.5)
        axes[1].step(recall[::-1],precision[::-1],where='pre',label=LABELS[n],lw=1.5)
    axes[0].fill_between(bands['grid'],bands['roc_low'],bands['roc_high'],color='grey',alpha=.2,label='IC pontual do campeão')
    axes[1].fill_between(bands['grid'],bands['pr_low'],bands['pr_high'],color='grey',alpha=.2)
    axes[0].set(xlabel='Taxa de falsos positivos',ylabel='Revocação',title='ROC — teste')
    axes[1].set(xlabel='Revocação',ylabel='Precisão',title='Precisão–revocação — teste')
    for ax in axes:ax.legend(fontsize=11);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.grid(alpha=.2)
    savefig(fig,'test_roc_pr')
    # Curvas de calibração: dados agrupados exportados, intervalos Wilson descritivos.
    reliability_rows=[];fig,axes=plt.subplots(1,2,figsize=(10,4))
    for method in ['raw',frozen['models'][champ]['method']]:
        path=PREDICTIONS_DIR/f'{champ}_{method}_val.csv'
        if not path.exists():continue
        f=pd.read_csv(path);r=reliability(f.y.to_numpy(),f.probability.to_numpy())
        r['model']=champ;r['split']='validation';r['method']=method;reliability_rows.append(r)
        axes[0].plot(r.mean_probability,r.positive_fraction,'o-',label=METHODS[method])
    for n in FAMILIES:
        f=pd.read_csv(PREDICTIONS_DIR/f'{n}_test.csv');r=reliability(f.y.to_numpy(),f.probability.to_numpy())
        r['model']=n;r['split']='test';r['method']=frozen['models'][n]['method'];reliability_rows.append(r)
        axes[1].plot(r.mean_probability,r.positive_fraction,'o-',label=LABELS[n])
    for ax in axes:ax.plot([0,1],[0,1],'k--',alpha=.5);ax.set(xlabel='Probabilidade média',ylabel='Frequência observada',xlim=(0,1),ylim=(0,1));ax.legend(fontsize=11);ax.grid(alpha=.2)
    axes[0].set_title('Campeão — validação');axes[1].set_title('Procedimentos escolhidos — teste')
    savefig(fig,'calibration');pd.concat(reliability_rows).to_csv(RESULTS_DIR/'reliability_bins.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(10,3))
    for ax,rule in zip(axes,['0.5','bayes','validation_empirical']):
        r=decisions[(decisions.model==champ)&(decisions.rule==rule)].iloc[0]
        matrix=np.array([[r.tn,r.fp],[r.fn,r.tp]],dtype=int)
        ax.imshow(matrix,cmap='Blues');ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predito',ylabel='Real',title=f't={r.threshold:.3f}; custo={r.expected_cost:.3f}')
        for i in range(2):
            for j in range(2):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
    savefig(fig,'confusion_matrices')
    coefficients=pd.read_csv(RESULTS_DIR/'logistic_coefficients.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    group=imp.nlargest(10,'linear_contribution_sd').sort_values('linear_contribution_sd')
    axes[0].barh(group.feature,group.linear_contribution_sd);axes[0].set_xlabel('Desvio da contribuição no logit (treino)')
    pay=coefficients[coefficients.original_feature=='PAY_0'].sort_values('level')
    axes[1].bar(pay.level.astype(int).astype(str),pay.contrast_to_reference)
    axes[1].set(xlabel='Código PAY_0',ylabel='Contraste no logit relativo a -1');axes[1].axhline(0,color='k',lw=.6)
    savefig(fig,'logistic_coefficients')
    write_json(RESULTS_DIR/'report_assets.json',{'tables':{str(p.relative_to(PROJECT_ROOT)):digest(p) for p in GENERATED.glob('*.tex')},
                                             'figures':{str(p.relative_to(PROJECT_ROOT)):digest(p) for p in FIGURES_DIR.glob('*.png')}})
    if report_source is not None:
        export_assets(report_source)
    print('Tabelas e figuras geradas a partir de resultados salvos.')


def render_ensemble_assets():
    for name in ['random_forest','gradient_boosting']:
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        depth=pd.read_csv(RESULTS_DIR/f'{name}_max_depth.csv')
        if name=='random_forest':
            d=pd.read_csv(RESULTS_DIR/'random_forest_n_estimators.csv')
            for k,label in [('train','treino'),('val','validação')]:axes[0].plot(d.n_estimators,d[k],'o-',label=label)
            axes[0].set_xscale('log');axes[0].set_title('RF: número de árvores')
        else:
            d=pd.read_csv(RESULTS_DIR/'gradient_boosting_stages.csv')
            for lr,group in d.groupby('learning_rate'):
                line=axes[0].plot(group.n_estimators,group.val,label=f'η={lr}')[0]
                axes[0].plot(group.n_estimators,group.train,'--',color=line.get_color(),alpha=.6)
            axes[0].set_title('GB: etapas (tracejado = treino)')
        axes[0].set(xlabel='Número de árvores / etapas',ylabel='AP');axes[0].legend()
        for k,label in [('train','treino'),('val','validação')]:axes[1].plot(depth.max_depth,depth[k],'o-',label=label)
        axes[1].set(xlabel='Profundidade máxima',ylabel='AP',title='RF: profundidade' if name=='random_forest' else 'GB: profundidade');axes[1].legend()
        savefig(fig,name+'_sensitivity')
        frame=pd.read_csv(RESULTS_DIR/f'{name}_pdp.csv');deciles=json.loads((RESULTS_DIR/f'{name}_pdp_deciles.json').read_text())
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,(feature,d) in zip(axes,frame.groupby('feature',sort=False)):
            ax.plot(d.value,d.partial_probability,'o-' if feature.startswith('PAY_') else '-')
            ax.plot(deciles[feature],np.full(9,.02),'|',color='k',transform=ax.get_xaxis_transform(),markersize=8)
            ax.set(xlabel=feature,ylabel='P(inadimplência) média')
            ax.ticklabel_format(axis='x',style='sci',scilimits=(-3,4))
        fig.suptitle(LABELS[name]+': dependência parcial');savefig(fig,name+'_pdp')


def export_assets(report_source):
    """Copia tabelas/figuras geradas para uma fonte LaTeX externa já existente."""
    source=Path(report_source).resolve()
    if not (source/'main.tex').is_file():
        raise ValueError('A fonte externa precisa conter main.tex.')
    if source==PROJECT_ROOT or PROJECT_ROOT in source.parents:
        raise ValueError('Mantenha a fonte do relatório fora do repositório.')
    for origin,name in [(GENERATED,'generated'),(FIGURES_DIR,'figures')]:
        target=source/name;target.mkdir(exist_ok=True)
        for path in origin.iterdir():
            if path.suffix in {'.tex','.png'}:
                shutil.copy2(path,target/path.name)
