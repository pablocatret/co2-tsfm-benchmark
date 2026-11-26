"""Manuscript figures for the evidence revision, using archived predictions."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'results/figures'
OUT=ROOT/'results/revision_20261016'
COLORS={'chronos_2':'#2878B5','sundial':'#2B8A66','timesfm_2_5':'#E07A27'}
LABELS={'chronos_2':'Chronos-2','sundial':'Sundial','timesfm_2_5':'TimesFM 2.5'}


def panel_labels(fig,axes):
    for ax,ch in zip(np.ravel(axes),'abcdefghijklmnopqrstuvwxyz'):
        p=ax.get_position()
        fig.text(p.x0,p.y1+.018,f'{ch})',fontsize=12,fontweight='bold',ha='left',va='bottom')


def study_diagram():
    from render_study_design_closure import draw
    draw()


def interval_profiles():
    p=pd.read_csv(OUT/'interval_lead_blocks_station.csv')
    fig,axs=plt.subplots(2,2,figsize=(9.5,6.6))
    labels=['1–7','8–30','31–90','91–180','181–365']
    for col,exp in enumerate(['terminal_year','seasonal_rolling']):
        for model in ['chronos_2','sundial']:
            g=p[p.experiment.eq(exp)&p.model_key.eq(model)]
            for row,metric in enumerate(['coverage_90','mean_width_90']):
                s=g.groupby('lead_start')[metric]
                mean=s.mean();lo=s.quantile(.25);hi=s.quantile(.75);x=np.arange(len(mean))
                ax=axs[row,col]
                ax.plot(x,mean,color=COLORS[model],marker='o',label=LABELS[model],lw=2,
                        ls='-' if model=='chronos_2' else '--')
                ax.fill_between(x,lo,hi,color=COLORS[model],alpha=.13)
                ax.set_xticks(x,labels);ax.grid(axis='y',alpha=.2)
                if row==0:ax.set_ylim(0,1);ax.axhline(.9,c='black',lw=1,ls=':')
                else:ax.set_ylim(bottom=0);ax.set_xlabel('Forecast lead block (days)')
                ax.spines[['top','right']].set_visible(False)
    axs[0,0].set_ylabel('Observed 90% coverage',fontsize=13)
    axs[1,0].set_ylabel('90% interval width (µmol mol⁻¹)',fontsize=13)
    axs[0,1].legend(frameon=False,loc='lower right',fontsize=10)
    fig.subplots_adjust(left=.095,right=.985,bottom=.09,top=.94,hspace=.32,wspace=.21)
    panel_labels(fig,axs)
    fig.savefig(FIG/'figure_04_interval_calibration.png',dpi=300,bbox_inches='tight');plt.close(fig)


def contexts():
    d=pd.read_csv(ROOT/'results/context_ablation/context_ablation_metrics.csv')
    d=d[d.horizon_days.eq(365)]
    st=d.groupby(['experiment','station_id','model_key','context_days'],as_index=False).mae.mean()
    s=st.groupby(['experiment','model_key','context_days'],as_index=False).mae.mean()
    fig,axs=plt.subplots(1,2,figsize=(9.4,4))
    for ax,exp in zip(axs,['terminal_year','seasonal_rolling']):
        for model,g in s[s.experiment.eq(exp)].groupby('model_key'):
            g=g.sort_values('context_days')
            ax.plot(g.context_days,g.mae,label=LABELS[model],color=COLORS[model],
                    ls='-',marker='o',lw=2)
        ax.set(xlabel='Historical context (days)',xticks=[365,730,1024],ylim=(0,float(s.mae.max())*1.07))
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.2)
    axs[0].set_ylabel('Station-weighted MAE (µmol mol⁻¹)',fontsize=12)
    axs[1].legend(frameon=False,fontsize=9,loc='lower right')
    fig.subplots_adjust(left=.085,right=.99,bottom=.15,top=.86,wspace=.21);panel_labels(fig,axs)
    fig.savefig(FIG/'figure_06_context_sensitivity.png',dpi=300,bbox_inches='tight');plt.close(fig)


def normalized_associations():
    d=pd.read_csv(OUT/'normalized_station_outcomes.csv')
    fig,axs=plt.subplots(2,2,figsize=(9,6.6))
    for exp,g in d.groupby('experiment'):
        c='#2878B5' if exp=='terminal_year' else '#E07A27';m='o' if exp=='terminal_year' else 's'
        for ax,(x,y) in zip(axs.flat,[('context_residual_sd','Chronos-2'),('context_residual_sd','mase_365'),
                                     ('context_harmonic_r2','Chronos-2'),('context_harmonic_r2','skill_vs_seasonal_naive')]):
            ax.scatter(g[x],g[y],c=c,marker=m,s=35,label='Terminal' if exp=='terminal_year' else 'Rolling',alpha=.85)
            ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
            ax.set_xlabel('Context residual SD (µmol mol⁻¹)' if x=='context_residual_sd' else 'Context trend + harmonic R²')
    axs[0,0].set_ylabel('Chronos-2 MAE (µmol mol⁻¹)',fontsize=12)
    axs[0,1].set_ylabel('Chronos-2 seasonal MASE',fontsize=12)
    axs[1,0].set_ylabel('Chronos-2 MAE (µmol mol⁻¹)',fontsize=12)
    axs[1,1].set_ylabel('Chronos-2 skill vs Seasonal Naive',fontsize=12)
    for ax in [axs[0,0],axs[0,1],axs[1,0]]:ax.set_ylim(bottom=0)
    axs[1,1].axhline(0,c='black',lw=.8,ls=':');axs[0,0].legend(frameon=False)
    fig.subplots_adjust(left=.10,right=.98,bottom=.09,top=.94,hspace=.40,wspace=.30);panel_labels(fig,axs)
    fig.savefig(FIG/'supp_figure_S9_normalized_skill.png',dpi=300,bbox_inches='tight');plt.close(fig)


if __name__=='__main__':
    plt.rcParams.update({'font.size':10,'savefig.dpi':300})
    study_diagram();interval_profiles();contexts();normalized_associations()
