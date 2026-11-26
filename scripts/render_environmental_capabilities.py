"""Publication figures for secondary diagnostics, from saved results only."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from render_review_figures import panel_labels

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'results/environmental_capabilities'
FIG = ROOT/'results/figures'
METHODS = ['chronos_2', 'timesfm_2_5', 'sundial', 'Prophet', 'Seasonal Naive']
NAMES = ['Chronos-2', 'TimesFM 2.5', 'Sundial', 'Prophet', 'Seasonal Naive']
COLORS = ['#2878B5', '#E07A27', '#2B8A66', '#944B91', '#696969']
STYLES = ['-', '--', '-.', ':', (0, (5, 2))]
EXPS = ['terminal_year', 'seasonal_rolling']


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.17)
    ax.tick_params(labelsize=10)


def finish(fig, axs, name):
    panel_labels(fig, axs)
    fig.savefig(FIG/name, dpi=300, bbox_inches='tight', pad_inches=.14)
    plt.close(fig)


def scale_plot(ax, data, exp):
    for m, name, c, ls in zip(METHODS, NAMES, COLORS, STYLES):
        a = data[data.experiment.eq(exp) & data.method.eq(m)].sort_values('block_days')
        ax.plot([0, 1, 2], a.mae, label=name, color=c, ls=ls, marker='o', ms=5, lw=1.8)
    ax.set(xticks=[0, 1, 2], xticklabels=['Daily', '7-day mean', '30-day mean'], ylim=(0, None))
    ax.set_ylabel('Concentration MAE (µmol mol⁻¹)', fontsize=12)
    clean(ax)


def main_figure():
    scale = pd.read_csv(DATA/'temporal_summary.csv')
    vertical = pd.read_csv(DATA/'vertical_summary.csv')
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 8.1))
    for j, exp in enumerate(EXPS):
        scale_plot(axs[0, j], scale, exp)
        ax = axs[1, j]
        for k, (m, c) in enumerate(zip(METHODS, COLORS)):
            r = vertical[vertical.experiment.eq(exp) & vertical.method.eq(m)].iloc[0]
            ax.errorbar(k, r.mae, yerr=[[r.mae-r.mae_ci_lower], [r.mae_ci_upper-r.mae]],
                        fmt='o', color=c, capsize=3, ms=6)
        ax.set(xticks=range(5), xticklabels=NAMES, ylim=(0, None))
        ax.tick_params(axis='x', rotation=27)
        ax.set_ylabel('Inlet-difference MAE (µmol mol⁻¹)', fontsize=12)
        clean(ax)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, frameon=False, fontsize=10)
    fig.subplots_adjust(left=.09, right=.985, bottom=.14, top=.94, hspace=.32, wspace=.28)
    finish(fig, axs, 'figure_07_environmental_capabilities.png')


def complementarity():
    d = pd.read_csv(DATA/'complementarity_summary.csv')
    fig, axs = plt.subplots(2, 2, figsize=(10.1, 7.5))
    for j, exp in enumerate(EXPS):
        for k, m in enumerate(METHODS[:3]):
            a = d[d.experiment.eq(exp) & d.method.eq(m) & ~((d.lead_start.eq(1)) & d.lead_end.eq(365))].sort_values('lead_start')
            axs[0, j].plot(range(5), a.opposite_sign_fraction, color=COLORS[k], ls=STYLES[k], marker='o', label=NAMES[k])
            axs[1, j].plot(range(5), a.mae_gain_vs_tsfm, color=COLORS[k], ls=STYLES[k], marker='o')
        axs[0, j].set_ylim(0, 1)
        axs[1, j].axhline(0, color='black', lw=.8)
        for ax in axs[:, j]:
            ax.set(xticks=range(5), xticklabels=['1–7', '8–30', '31–90', '91–180', '181–365'])
            ax.set_xlabel('Forecast lead (days)', fontsize=11)
            clean(ax)
    axs[0, 0].set_ylabel('Opposite-sign error fraction', fontsize=12)
    axs[1, 0].set_ylabel('MAE reduction by averaging (µmol mol⁻¹)', fontsize=12)
    axs[0, 1].legend(frameon=False, fontsize=10)
    fig.subplots_adjust(left=.11, right=.985, bottom=.08, top=.94, hspace=.35, wspace=.24)
    finish(fig, axs, 'supp_figure_S10_complementarity.png')


def vertical_diagnostics():
    d = pd.read_csv(DATA/'vertical_summary.csv')
    fig, axs = plt.subplots(2, 2, figsize=(10.2, 7.6))
    for j, exp in enumerate(EXPS):
        for i, metric in enumerate(['variability_ratio', 'temporal_correlation']):
            ax = axs[i, j]
            for k, (m, c) in enumerate(zip(METHODS, COLORS)):
                r = d[d.experiment.eq(exp) & d.method.eq(m)].iloc[0]
                ax.errorbar(k, r[metric], yerr=[[r[metric]-r[metric+'_ci_lower']], [r[metric+'_ci_upper']-r[metric]]], fmt='o', color=c, capsize=3)
            ax.set(xticks=range(5), xticklabels=NAMES)
            ax.tick_params(axis='x', rotation=27)
            if metric == 'variability_ratio':
                ax.set_ylim(bottom=0)
                ax.axhline(1, c='black', ls=':', lw=.8)
            else:
                ax.axhline(0, c='black', ls=':', lw=.8)
                ax.set_ylim(min(0, ax.get_ylim()[0]), max(.5, ax.get_ylim()[1]))
            clean(ax)
    axs[0, 0].set_ylabel('Predicted / observed difference SD', fontsize=12)
    axs[1, 0].set_ylabel('Difference temporal correlation', fontsize=12)
    fig.subplots_adjust(left=.10, right=.985, bottom=.13, top=.94, hspace=.47, wspace=.24)
    finish(fig, axs, 'supp_figure_S11_vertical_diagnostics.png')


def runs():
    d = pd.read_csv(DATA/'interval_run_station_scores.csv')
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.3))
    for j, exp in enumerate(EXPS):
        ax = axs[j]
        for k, m in enumerate(['chronos_2', 'sundial']):
            a = d[d.experiment.eq(exp) & d.method.eq(m)].sort_values('station_id')
            offsets = np.linspace(-.13, .13, len(a))
            for q, metric in enumerate(['longest_lower_run', 'longest_upper_run']):
                ax.scatter(np.full(len(a), k*3+q)+offsets, a[metric], c=COLORS[0 if k==0 else 2], marker='o' if q==0 else '^', s=26, alpha=.8)
        ax.set(xticks=[0, 1, 3, 4], xticklabels=['Lower', 'Upper', 'Lower', 'Upper'], ylim=(0, None))
        ax.set_xlabel('Chronos-2                         Sundial', fontsize=11)
        clean(ax)
    axs[0].set_ylabel('Longest consecutive miss (days)', fontsize=12)
    fig.subplots_adjust(left=.08, right=.985, bottom=.20, top=.88, wspace=.21)
    finish(fig, axs, 'supp_figure_S12_interval_runs.png')


def complete_sensitivity():
    d = pd.read_csv(DATA/'temporal_complete_target_summary.csv')
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.6))
    for ax, exp in zip(axs, EXPS):
        scale_plot(ax, d, exp)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, frameon=False, fontsize=10)
    fig.subplots_adjust(left=.085, right=.985, bottom=.22, top=.90, wspace=.24)
    finish(fig, axs, 'supp_figure_S13_complete_target_scales.png')


if __name__ == '__main__':
    plt.rcParams.update({'font.size': 10, 'axes.unicode_minus': True})
    main_figure()
    complementarity()
    vertical_diagnostics()
    runs()
    complete_sensitivity()
