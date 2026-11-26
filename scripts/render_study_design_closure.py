"""Monochrome study overview including the separately processed external release."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT=Path(__file__).resolve().parents[1]


def draw():
    fig,ax=plt.subplots(figsize=(8.4,8.9))
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def box(x,y,w,h,title,body,body_size=12):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.003,rounding_size=.009',
                                  ec='black',fc='white',lw=1.3,zorder=3))
        ax.text(x+w/2,y+h-.014,title,ha='center',va='top',fontsize=13,fontweight='bold',zorder=4)
        if body:ax.text(x+w/2,y+h-.045,body,ha='center',va='top',fontsize=body_size,linespacing=1.3,zorder=4)
    def line(a,b):ax.plot([a[0],b[0]],[a[1],b[1]],c='black',lw=1.3,zorder=2)
    def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=14,lw=1.3,color='black',zorder=2))
    box(.04,.91,.92,.075,'Shared cohort: 28 stations, 70 inlet-height series',
        'Same station and inlet selection across releases',12.5)
    box(.04,.795,.44,.075,'Original snapshot','Archived NRT and L2-2024.1',11.8)
    box(.52,.795,.44,.075,'External release','L2-2026.1, with revised history',11.8)
    line((.5,.907),(.5,.89));line((.26,.89),(.74,.89))
    arrow((.26,.89),(.26,.874));arrow((.74,.89),(.74,.874))
    line((.26,.792),(.26,.775));line((.74,.792),(.74,.775));line((.26,.775),(.74,.775))
    arrow((.5,.775),(.5,.754))
    box(.04,.65,.92,.10,'Process each release separately at every cutoff',
        '730-day context: historical filtering and short-gap interpolation\n365-day targets: observed days only, at least 90% coverage',12.1)
    line((.5,.647),(.5,.625));line((.18,.625),(.82,.625))
    for x in [.18,.5,.82]:arrow((x,.625),(x,.60))
    box(.04,.44,.28,.155,'Terminal year','45 inlet-height windows\n20 physical stations\nOriginal snapshot',11.7)
    box(.36,.44,.28,.155,'Seasonal rolling','4 origins, 90 days apart\n144 inlet-height windows\n15 physical stations',11.5)
    box(.68,.44,.28,.155,'External 2025','40 inlet-height series\n20 physical stations\nSeparate target year',11.7)
    line((.5,.437),(.5,.415));line((.82,.437),(.82,.415));line((.5,.415),(.82,.415))
    arrow((.66,.415),(.66,.389))
    box(.36,.23,.60,.155,'Historical calibration comparisons',
        'Earlier hindcasts and observations by cutoff\nBalance donors; exclude entire target station\nSeparate tails, controls and donor restrictions',11.3)
    arrow((.18,.437),(.18,.174));arrow((.66,.227),(.66,.174))
    box(.04,.04,.92,.13,'Matched evaluation and station-level summaries',
        'Original forecasts and corrected intervals on identical observed targets\nAverage inlets and origins within station; weight stations equally\nAssess accuracy, environmental fidelity and uncertainty',11.8)
    fig.subplots_adjust(left=.005,right=.995,bottom=.005,top=.995)
    fig.savefig(ROOT/'results/figures/figure_01_study_design.png',dpi=300,bbox_inches='tight',pad_inches=.12,facecolor='white')
    plt.close(fig)


if __name__=='__main__':draw()
