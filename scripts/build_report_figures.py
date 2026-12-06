"""Reformat saved results for the report. No model import, inference or training."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
OUT = ROOT / 'report/figures'
BLUE = '#235789'
TEAL = '#178577'
ORANGE = '#c46a35'
GRAY = '#657487'


def read(name):
    return pd.read_csv(RESULTS / name)


def save(fig, name):
    fig.savefig(OUT / (name + '.png'), dpi=200, facecolor='white')
    fig.savefig(OUT / (name + '.pdf'), facecolor='white')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.titlesize': 10, 'axes.labelsize': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .16, 'axes.axisbelow': True,
                         'legend.frameon': True, 'legend.facecolor': 'white', 'legend.framealpha': 1.0, 'legend.edgecolor': 'none', 'legend.fontsize': 8,
                         'pdf.fonttype': 42})
    hist = read('phase1/history/training_history.csv')
    best = hist.loc[hist.validation_loss.idxmin()]
    fig, ax = plt.subplots(figsize=(7.1, 2.85), layout='constrained')
    ax.plot(hist.epoch, hist.train_loss, color=BLUE, label='Training')
    ax.plot(hist.epoch, hist.validation_loss, color=ORANGE, label='Validation')
    ax.scatter([best.epoch], [best.validation_loss], color=TEAL, zorder=5,
               label=f'Best validation checkpoint: epoch {int(best.epoch)}')
    ax.set(xlabel='Epoch', ylabel='Mean pinball loss (standardized target)',
           title='Training history from the recorded run')
    ax.legend(loc='upper right')
    save(fig, '01_training')

    preds = {s: read(f'phase2/calibration/calibrated_{s}.csv') for s in ['test_id', 'test_ood']}
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.25), layout='constrained')
    limit = max(max(df.y_exec_us.max(), df.Q50_pred_us.max()) for df in preds.values()) / 1000 * 1.03
    for ax, (split, df), color in zip(axes, preds.items(), [BLUE, ORANGE]):
        ax.scatter(df.y_exec_us / 1000, df.Q50_pred_us / 1000, s=6, alpha=.32,
                   color=color, edgecolors='none', rasterized=True)
        ax.plot([0, limit], [0, limit], ls='--', lw=1, color=GRAY)
        ax.set(xlim=(0, limit), ylim=(0, limit), xlabel='Simulator target (ms)',
               ylabel='Predicted Q50 (ms)', title=f'{split}: 50 DAGs / 2,100 records')
        ax.set_aspect('equal')
    save(fig, '02_predictions')

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), layout='constrained')
    qnames = ['Q50', 'Q90', 'Q95', 'Q99'];nominal = np.array([50,90,95,99])
    for ax, (split, df), color in zip(axes, preds.items(), [BLUE, ORANGE]):
        actual = np.array([(df.y_exec_us <= df[q + '_pred_us']).mean() * 100 for q in qnames])
        bars = ax.bar(qnames, actual - nominal, color=color, width=.6)
        ax.axhline(0, color=GRAY, lw=1)
        ax.bar_label(bars, fmt='%+.2f', fontsize=8, padding=3)
        ax.set(ylim=(-2,9), ylabel='Coverage error\n(percentage points)', title=split)
    save(fig, '03_quantile_coverage')

    cov=read('phase2/calibration/coverage_by_criticality.csv')
    fig, axes = plt.subplots(1,2,figsize=(7.1,2.85),layout='constrained')
    for ax,crit,target in zip(axes,['HI','LO'],[.99,.95]):
        sub=cov[(cov.criticality==crit)&cov.eval_split.isin(['test_id','test_ood'])].set_index('eval_split').loc[['test_id','test_ood']]
        ax.plot([0,1],sub.raw_coverage*100,'o',color=GRAY,label='Raw Q95',ms=7)
        ax.plot([0,1],sub.calibrated_coverage*100,'D',color=TEAL,label='Calibrated bound',ms=5)
        for x,(_,row) in enumerate(sub.iterrows()):
            ax.plot([x,x],[row.raw_coverage*100,row.calibrated_coverage*100],color=TEAL,lw=2)
        ax.axhline(target*100,ls='--',color=ORANGE,label=f'Target: {target:.0%}')
        ax.set(xticks=[0,1],xticklabels=['ID','OOD'],xlim=(-.35,1.35),ylim=(94,101),
               ylabel='Empirical coverage (%)',title=f'{crit} criticality; 1,050 records per split')
        ax.legend(loc='lower left')
    save(fig,'04_conformal')

    size=read('phase2/ood/accuracy_vs_graph_size.csv').set_index('num_nodes_bin').loc[['<=100','101-200','201-300','301-400','401-500','501-700','701-1000']]
    dvfs=read('phase2/ood/grouped_ood_metrics_by_dvfs_level.csv').sort_values('dvfs_level')
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.0),layout='constrained',gridspec_kw={'width_ratios':[1.35,1]})
    axes[0].plot(range(7),size.mae/1000,'o-',color=BLUE)
    axes[0].axvline(4.5,ls='--',color=GRAY)
    axes[0].set(xticks=range(7),xticklabels=size.index,ylim=(0,20),ylabel='Q50 MAE (ms)',title='Graph-size groups: ID | OOD')
    axes[0].tick_params(axis='x',rotation=40)
    axes[1].bar(dvfs.dvfs_level.astype(str),dvfs.mae/1000,color=ORANGE)
    axes[1].set(xlabel='DVFS level (0 = lowest frequency)',ylabel='Q50 MAE (ms)',title='Hardware condition: OOD')
    save(fig,'05_subgroups')

    base=read('phase2/baselines/model_comparison.csv')
    labels=['MLP: 150 DAGs, 8 epochs','GNN mean: 150 DAGs, 8 epochs','GNN mean, no z_t: 150 DAGs, 8 epochs','GNN quantile: 400 DAGs, 103 epochs']
    fig,ax=plt.subplots(figsize=(7.1,2.9),layout='constrained')
    bars=ax.barh(labels,base.mae/1000,color=[GRAY,BLUE,ORANGE,TEAL],height=.62)
    ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=9)
    ax.invert_yaxis();ax.set(xlim=(0,80),xlabel='Q50 / point-prediction MAE (ms)',title='Recorded runs with unequal training budgets (test-ID)')
    save(fig,'06_baselines')

    scale=read('phase2/scalability/core_scalability_summary.csv')
    over=read('phase2/drift/synthetic_overload_comparison.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.9),layout='constrained')
    axes[0].plot(scale.active_core_count,scale.mean_Q50_us/1000,'o-',color=BLUE,label='Mean Q50')
    axes[0].plot(scale.active_core_count,scale.mean_C_e_us/1000,'s-',color=TEAL,label='Mean calibrated bound')
    axes[0].set(xticks=[4,8,16,32],xlabel='Overridden active_core_count',ylabel='Prediction (ms)',title='Input sensitivity; no new runtime targets')
    axes[0].legend(loc='center right')
    vals=over.mean_C_e_us/1000
    bars=axes[1].bar(['Original ID inputs','Overload inputs'],vals,color=[BLUE,ORANGE])
    axes[1].bar_label(bars,fmt='%.1f',padding=3)
    axes[1].set(ylim=(0,610),ylabel='Mean calibrated bound (ms)',title='Synthetic overload; no new runtime targets')
    save(fig,'07_input_stress')

    adaptive=read('phase2/drift/static_vs_sliding_window_calibration.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.9),layout='constrained')
    x=np.arange(2)
    for ax,crit in zip(axes,['HI','LO']):
        row=adaptive.set_index('criticality').loc[crit]
        ax.scatter(x,[row.static_coverage*100,row.sliding_window_coverage*100],color=[BLUE,TEAL],s=55)
        ax.plot(x,[row.static_coverage*100,row.sliding_window_coverage*100],color=GRAY,lw=1)
        ax.axhline(row.target_coverage*100,ls='--',color=ORANGE,label=f'Target {row.target_coverage:.0%}')
        ax.set(xticks=x,xticklabels=['Static','Expanding history'],xlim=(-.25,1.25),ylim=(94,100),ylabel='Empirical coverage (%)',title=f'{crit}: retrospective OOD sequence')
        ax.legend(loc='lower left')
    save(fig,'08_adaptation')

    sched=read('phase2/scheduling/scheduling_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.9),layout='constrained')
    costs=['Q50_pred_us','Q95_pred_us','C_e_us'];x=np.arange(3)
    for i,(name,color) in enumerate([('HEFT',BLUE),('DeadlineAwareList',ORANGE)]):
        sub=sched[sched.scheduler==name].set_index('cost_estimator').loc[costs]
        label='Rank-based list (HEFT-like)' if name=='HEFT' else 'Deadline-partitioned list'
        axes[0].bar(x+(i-.5)*.33,sub.DMR*100,.33,label=label,color=color)
        axes[1].bar(x+(i-.5)*.33,sub.mean_tardiness_us/1e6,.33,label=label,color=color)
    for ax in axes:ax.set(xticks=x,xticklabels=['Q50','Q95','Calibrated']);ax.set_xlabel('Assumed node-duration estimator')
    axes[0].set(ylabel='Predicted deadline misses (%)',ylim=(0,110),title='Planning calculation only')
    axes[1].set(ylabel='Predicted mean tardiness (s)',title='No independent execution replay')
    axes[0].legend(loc='lower left',fontsize=7)
    save(fig,'09_scheduling')
    print(f'Wrote 9 figures as PNG and vector PDF to {OUT}')


if __name__ == '__main__':main()
