"""Figures for empirical historical interval calibration, using saved scores."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
import pandas as pd
from render_review_figures import panel_labels

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/interval_calibration'
FIG=ROOT/'results/figures'
COLORS={'raw':'#666666','transfer':'#2878B5','local':'#E07A27'}
LABELS={'raw':'Original interval','transfer':'Transfer calibration','local':'Local calibration'}
STYLES={'raw':('--','o'),'transfer':('-','s'),'local':('-.','^')}
MODELS=['chronos_2','sundial']


def clean(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.17)


def curves(ax,df,model,metric,modes):
    for mode in modes:
        a=df[df.model_key.eq(model)&df['mode'].eq(mode)&df.block.ne('year')].sort_values('lead_start')
        style,marker=STYLES[mode]
        ax.plot(range(4),a[metric],color=COLORS[mode],ls=style,marker=marker,label=LABELS[mode],lw=1.9)
        ax.fill_between(range(4),a[metric+'_ci_lower'],a[metric+'_ci_upper'],color=COLORS[mode],alpha=.10)
    ax.set(xticks=range(4),xticklabels=['1–30','31–90','91–180','181–365'])
    ax.set_xlabel('Forecast lead (days)',fontsize=11)
    if metric=='coverage':
        ax.set_ylim(0,1.04);ax.axhline(.9,color='black',ls=':',lw=.9)
    else:ax.set_ylim(bottom=0)
    clean(ax)


def comparison_figure(scope,filename,second_metric,modes):
    d=pd.read_csv(DATA/'summary.csv');d=d[d.scope.eq(scope)]
    fig,axs=plt.subplots(2,2,figsize=(10.2,7.5))
    for j,model in enumerate(MODELS):
        curves(axs[0,j],d,model,'coverage',modes)
        curves(axs[1,j],d,model,second_metric,modes)
    axs[0,0].set_ylabel('90% interval coverage',fontsize=12)
    axs[1,0].set_ylabel('90% interval score (µmol mol⁻¹)' if second_metric=='interval_score'
                        else '90% interval width (µmol mol⁻¹)',fontsize=12)
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=len(modes),frameon=False)
    fig.subplots_adjust(left=.10,right=.985,bottom=.13,top=.94,wspace=.23,hspace=.35)
    panel_labels(fig,axs)
    fig.savefig(FIG/filename,dpi=300,bbox_inches='tight',pad_inches=.14);plt.close(fig)


def workflow():
    fig,ax=plt.subplots(figsize=(8.1,8.1));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def box(x,y,w,h,text,size=12):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.004,rounding_size=.012',
                                  facecolor='white',edgecolor='black',lw=1.3,zorder=3))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,linespacing=1.3,zorder=4)
    def arrow(a,b):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=14,color='black',lw=1.3,zorder=2))
    def line(a,b):ax.plot([a[0],b[0]],[a[1],b[1]],color='black',lw=1.3,zorder=2)
    box(.12,.87,.76,.09,'Earlier 730-day histories\nPreprocessing fitted within each history')
    box(.12,.70,.76,.11,'365-day historical forecasts\nCalibration target dates end at evaluation cutoff')
    arrow((.5,.87),(.5,.81))
    line((.5,.70),(.5,.66));line((.26,.66),(.74,.66))
    arrow((.26,.66),(.26,.62));arrow((.74,.66),(.74,.62))
    box(.04,.49,.44,.13,'Local donors\nSame physical station')
    box(.52,.49,.44,.13,'Transferred donors\nExclude every inlet of\nthe target station',11.5)
    line((.26,.49),(.26,.455));line((.74,.49),(.74,.455));line((.26,.455),(.74,.455))
    arrow((.5,.455),(.5,.42))
    box(.07,.28,.86,.14,'Normalize historical tail errors by context IQR\nBalance donor stations and inlet series\nEstimate each historical tail expansion')
    arrow((.5,.28),(.5,.24))
    box(.12,.14,.76,.10,'Rescale and expand fresh 90% bounds\nRetain the point forecast')
    arrow((.5,.14),(.5,.085))
    box(.12,.015,.76,.07,'Score identical observed future days')
    fig.subplots_adjust(left=.02,right=.98,bottom=.01,top=.99)
    fig.savefig(FIG/'supp_figure_S18_calibration_workflow.png',dpi=300,bbox_inches='tight',pad_inches=.12);plt.close(fig)


if __name__=='__main__':
    plt.rcParams.update({'font.size':10})
    comparison_figure('transfer_population','figure_09_historical_interval_calibration.png','interval_score',['raw','transfer'])
    comparison_figure('local_common_population','supp_figure_S17_local_transfer_calibration.png','width',['raw','local','transfer'])
    workflow()
