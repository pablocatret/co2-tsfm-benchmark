"""Scientific figures for the fixed calibration robustness experiments."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from render_review_figures import panel_labels

ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'results/figures'
DATA=ROOT/'results/calibration_robustness'


def clean(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.15)
    ax.set_ylim(bottom=0)


def main():
    summary=pd.read_csv(DATA/'summary.csv')
    pairs=pd.read_csv(DATA/'paired_summary.csv')
    fig,axs=plt.subplots(2,2,figsize=(10.2,7.2))
    for col,(family,variants,labels,xlabel) in enumerate([
        ('learning',['3','5','all'],['3','5','All'],'Number of donor stations'),
        ('distance',['0','250','500','1000'],['0','250','500','1000'],'Minimum donor distance (km)')]):
        d=pairs[pairs.family.eq(family)&pairs.scope.eq('available')&pairs.reference.eq('raw')&
                pairs.model_key.eq('sundial')&pairs.block.eq('year')].set_index('variant').loc[variants]
        for row,metric in enumerate(['coverage','interval_score']):
            ax=axs[row,col];x=np.arange(len(d))
            ax.plot(x,d[metric],'-s',color='#2878B5',label='Transferred calibration',lw=1.8)
            ax.fill_between(x,d[metric+'_ci_lower'],d[metric+'_ci_upper'],color='#2878B5',alpha=.12)
            ax.plot(x,d[metric]-d['delta_'+metric],'--o',color='#666666',label='Original interval',lw=1.6)
            ax.set(xticks=x,xticklabels=labels);ax.set_xlabel(xlabel,fontsize=12);clean(ax)
            if metric=='coverage':
                ax.set_ylim(0,1.04);ax.axhline(.9,color='black',lw=.8,ls=':')
    axs[0,0].set_ylabel('90% interval coverage',fontsize=13)
    axs[1,0].set_ylabel('90% interval score (µmol mol⁻¹)',fontsize=13)
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False)
    fig.subplots_adjust(left=.11,right=.985,bottom=.13,top=.94,hspace=.36,wspace=.22);panel_labels(fig,axs)
    fig.savefig(FIG/'figure_10_calibration_transfer_robustness.png',dpi=300,bbox_inches='tight',pad_inches=.14);plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(10.4,6.2))
    variants=[f'n{n}_b{b}_a{a}' for n in [0,1] for b in [0,1] for a in [0,1]]
    labels=[f"{'IQR' if n else 'Raw units'} / {'Blocks' if b else 'Pooled'} / {'Asymmetric' if a else 'Symmetric'}"
            for n in [0,1] for b in [0,1] for a in [0,1]]
    for ax,model in zip(axs,['chronos_2','sundial']):
        d=summary[summary.family.eq('ablation')&summary.model_key.eq(model)&summary.block.eq('year')].set_index('variant')
        a=d.loc[variants];y=np.arange(8)
        colors=['#2878B5' if v=='n1_b1_a1' else '#6F8390' for v in variants]
        ax.barh(y,a.interval_score,color=colors,height=.65)
        ax.errorbar(a.interval_score,y,xerr=[a.interval_score-a.interval_score_ci_lower,
                    a.interval_score_ci_upper-a.interval_score],fmt='none',ecolor='black',capsize=2,lw=.8)
        ax.axvline(d.loc['raw','interval_score'],color='black',ls=':',lw=1.)
        ax.set(yticks=y,yticklabels=labels if model=='chronos_2' else [],xlim=(0,None))
        ax.invert_yaxis();ax.set_xlabel('90% interval score (µmol mol⁻¹)',fontsize=12)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15)
    fig.subplots_adjust(left=.33,right=.985,bottom=.12,top=.92,wspace=.18);panel_labels(fig,axs)
    fig.savefig(FIG/'supp_figure_S19_calibration_factorial.png',dpi=300,bbox_inches='tight',pad_inches=.14);plt.close(fig)
    if (ROOT/'results/external_validation/summary.csv').exists():
        import render_interval_calibration as original
        original.DATA=ROOT/'results/external_validation'
        original.comparison_figure('transfer_population','supp_figure_S20_external_calibration.png','interval_score',['raw','transfer'])


if __name__=='__main__':main()
