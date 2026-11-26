"""Render update, uncertainty-resolution and hourly-support figures."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from render_environmental_capabilities import METHODS, NAMES, COLORS, STYLES, EXPS, clean, finish

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'results/forecast_trust'


def main_figure():
    d = pd.read_csv(DATA/'common_date_origin_summary.csv')
    r = pd.read_csv(DATA/'uncertainty_resolution_summary.csv')
    fig, axs = plt.subplots(1,2,figsize=(10.4,4.8))
    origins = sorted(d.cutoff_date.unique())
    for m,n,c,ls in zip(METHODS,NAMES,COLORS,STYLES):
        a = d[d.method.eq(m)].sort_values('cutoff_date')
        axs[0].plot(range(4),a.mae,color=c,ls=ls,marker='o',label=n,lw=1.8)
    axs[0].set(xticks=range(4),xticklabels=['Nov 2022','Feb 2023','May 2023','Aug 2023'],ylim=(0,None))
    axs[0].tick_params(axis='x',rotation=20)
    axs[0].set_xlabel('Forecast origin',fontsize=11)
    axs[0].set_ylabel('Common-date MAE (µmol mol⁻¹)',fontsize=12)
    for j,exp in enumerate(EXPS):
        for k,m in enumerate(['chronos_2','sundial']):
            row = r[r.experiment.eq(exp)&r.method.eq(m)].iloc[0]
            value = row.partial_rank_correlation
            axs[1].errorbar(k+(j-.5)*.22,value,
                           yerr=[[value-row.partial_rank_correlation_ci_lower],
                                 [row.partial_rank_correlation_ci_upper-value]],
                           fmt='o' if j==0 else 's',color='#2878B5' if j==0 else '#E07A27',
                           capsize=4,label=('Terminal' if j==0 else 'Rolling') if k==0 else None)
    axs[1].set(xticks=[0,1],xticklabels=['Chronos-2','Sundial'])
    axs[1].axhline(0,color='black',lw=.8,ls=':')
    axs[1].set_ylabel('Width–error partial rank correlation',fontsize=12)
    axs[1].legend(frameon=False,fontsize=10)
    for ax in axs:clean(ax)
    handles,labels = axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=5,frameon=False,fontsize=10)
    fig.subplots_adjust(left=.085,right=.985,bottom=.23,top=.90,wspace=.31)
    finish(fig,axs,'figure_08_forecast_updates_and_resolution.png')


def revisions():
    d = pd.read_csv(DATA/'revision_summary.csv')
    fig,axs = plt.subplots(1,2,figsize=(10.4,4.7))
    for ax,mode in zip(axs,['common_four_origins','adjacent_overlap']):
        for m,n,c,ls in zip(METHODS[:4],NAMES[:4],COLORS[:4],STYLES[:4]):
            a = d[d['mode'].eq(mode)&d.method.eq(m)].sort_values('new_origin')
            ax.plot(range(3),a.mae_gain,color=c,ls=ls,marker='o',label=n,lw=1.8)
        ax.axhline(0,color='black',lw=.8)
        ax.set(xticks=range(3),xticklabels=['Nov → Feb','Feb → May','May → Aug'])
        ax.set_xlabel('Successive forecast update',fontsize=11)
        clean(ax)
    axs[0].set_ylabel('MAE reduction after update (µmol mol⁻¹)',fontsize=12)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False)
    fig.subplots_adjust(left=.09,right=.985,bottom=.23,top=.90,wspace=.25)
    finish(fig,axs,'supp_figure_S14_forecast_revisions.png')


def width_bins():
    d=pd.read_csv(DATA/'uncertainty_width_bin_summary.csv')
    fig,axs=plt.subplots(2,2,figsize=(10.2,7.5))
    for i,m in enumerate(['chronos_2','sundial']):
        for j,exp in enumerate(EXPS):
            ax=axs[i,j]
            for k,(lo,hi) in enumerate([(1,30),(31,90),(91,180),(181,365)]):
                a=d[d.experiment.eq(exp)&d.method.eq(m)&d.lead_start.eq(lo)&d.lead_end.eq(hi)].sort_values('width_quartile')
                ax.plot(a.width_quartile,a.mae,color=COLORS[k],ls=STYLES[k],marker='o',lw=1.8,label=f'{lo}–{hi} days')
            ax.set(xticks=[1,2,3,4],xticklabels=['Narrowest','Q2','Q3','Widest'],ylim=(0,None))
            ax.set_xlabel('Issued interval-width group',fontsize=11)
            clean(ax)
    axs[0,0].set_ylabel('Chronos-2 MAE (µmol mol⁻¹)',fontsize=12)
    axs[1,0].set_ylabel('Sundial MAE (µmol mol⁻¹)',fontsize=12)
    axs[0,1].legend(frameon=False,fontsize=9)
    fig.subplots_adjust(left=.095,right=.985,bottom=.09,top=.94,wspace=.24,hspace=.37)
    finish(fig,axs,'supp_figure_S15_uncertainty_resolution.png')


def hourly():
    d=pd.read_csv(DATA/'hourly_support_summary.csv')
    rules=['all_observed','at_least_12_hours','at_least_18_hours','all_24_hours','at_least_18_hours_all_quarters']
    fig,axs=plt.subplots(1,2,figsize=(10.3,4.9))
    for ax,exp in zip(axs,EXPS):
        for m,n,c,ls in zip(METHODS,NAMES,COLORS,STYLES):
            a=d[d.experiment.eq(exp)&d.method.eq(m)].set_index('support_rule').loc[rules]
            change=100*(a.mae/a.loc['all_observed','mae']-1)
            ax.plot(range(5),change,color=c,ls=ls,marker='o',lw=1.8,label=n)
        ax.axhline(0,color='black',lw=.8)
        ax.set(xticks=range(5),xticklabels=['All days','≥12 h','≥18 h','24 h','≥18 h\n4 periods'])
        ax.set_xlabel('Hourly support required for scoring',fontsize=11)
        clean(ax)
    axs[0].set_ylabel('Change from all-day MAE (%)',fontsize=12)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=5,frameon=False,fontsize=10)
    fig.subplots_adjust(left=.08,right=.985,bottom=.25,top=.90,wspace=.23)
    finish(fig,axs,'supp_figure_S16_hourly_support.png')


if __name__=='__main__':
    plt.rcParams.update({'font.size':10})
    main_figure();revisions();width_bins();hourly()
