"""Plot exact BKC+Kerr full-Gibbs free energies and cutoff differences from data/ to pdf/.

Run python plot_results.py. Requires NumPy, Matplotlib and pdflatex/PGF with
amsmath/amssymb. --no-tex is a nonpublication preview. No prepared circuit is
evaluated here. --differences-only redraws only the difference figure. The two interactions use their fixed production beta grids.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
sys.dont_write_bytecode=True
BASE=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'cv_tepid_bkc_cutoff_fonts'))
import numpy as np
import matplotlib
NO_TEX='--no-tex' in sys.argv
matplotlib.use('Agg' if NO_TEX else 'pgf')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, NullFormatter


def differences(meta,arrays):
    """Use each case's largest saved cutoff as its common thermal reference."""
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.05))
    fig.subplots_adjust(left=.10,right=.987,bottom=.19,top=.93,wspace=.28)
    colors=('#CC79A7','#E69F00','#0072B2','#009E73')
    for i,(ax,slug) in enumerate(zip(axes,('um05','um10'))):
        beta=arrays[f'{slug}__beta_J']; u=meta['cases'][slug]['case']['interaction_U_over_J']
        prefix=f'{slug}__D'
        cutoffs=sorted(int(key[len(prefix):-2]) for key in arrays
                       if key.startswith(prefix) and key.endswith('_F')
                       and key[len(prefix):-2].isdigit())
        reference=cutoffs[-1]
        for d,color in zip(cutoffs[:-1],colors,strict=True):
            values=np.abs(arrays[f'{slug}__D{d}_F']-arrays[f'{slug}__D{reference}_F'])
            ax.plot(beta,np.maximum(values,1e-12),color=color,lw=1.25,label=rf'$D={d}$')
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(5e-13,None)
        ax.yaxis.set_minor_locator(NullLocator()); ax.set_xlim(beta[0]*.9,beta[-1]*1.12)
        ax.set_xticks([.06,.1,.2,.4,.8]); ax.set_xticklabels(['0.06','0.1','0.2','0.4','0.8'])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(rf'$|F_{{G,D}}-F_{{G,{reference}}}|/J$',labelpad=2)
        ax.grid(True,which='major',color='.8',alpha=.35,lw=.45)
        ax.tick_params(which='both',direction='in',length=3,width=.7,pad=2)
        ax.text(0,1.025,f'({chr(97+i)})',transform=ax.transAxes,va='bottom',clip_on=False)
        ax.text(.96,.96,rf'$U/J={u:g}$',transform=ax.transAxes,ha='right',va='top')
    axes[1].legend(loc='lower left',fancybox=False,framealpha=1,facecolor='white',
        edgecolor='.6',labelspacing=.25,borderpad=.35,handlelength=1.6)
    lo=min(ax.get_ylim()[0] for ax in axes); hi=max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:ax.set_ylim(lo,hi)
    fig.text(.54,.025,r'Inverse temperature $\beta J$',ha='center')
    (BASE/'pdf').mkdir(exist_ok=True)
    fig.savefig(BASE/'pdf/bkc_thermal_cutoff_differences.pdf'); plt.close(fig)
    print('Saved pdf/bkc_thermal_cutoff_differences.pdf')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--no-tex',action='store_true')
    p.add_argument('--differences-only',action='store_true'); args=p.parse_args()
    plt.rcParams.update({'text.usetex':not NO_TEX,'pgf.texsystem':'pdflatex','pgf.rcfonts':False,
        'pgf.preamble':r'\usepackage{amsmath,amssymb}','text.latex.preamble':r'\usepackage{amsmath,amssymb}',
        'font.family':'serif','font.serif':['Computer Modern Roman','CMU Serif','DejaVu Serif'],
        'mathtext.fontset':'cm','font.size':9,'axes.labelsize':9,'legend.fontsize':9,
        'xtick.labelsize':9,'ytick.labelsize':9,'axes.linewidth':.7,'figure.dpi':180})
    meta=json.loads((BASE/'data/analysis.json').read_text())
    with np.load(BASE/'data/cutoff_curves.npz',allow_pickle=False) as a: arrays={k:a[k] for k in a.files}
    if args.differences_only:
        differences(meta,arrays); return
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.05))
    fig.subplots_adjust(left=.10,right=.987,bottom=.19,top=.93,wspace=.28)
    colors=('#CC79A7','#E69F00','#0072B2','#009E73','#333333')
    for i,(ax,slug) in enumerate(zip(axes,('um05','um10'))):
        beta=arrays[f'{slug}__beta_J']; u=meta['cases'][slug]['case']['interaction_U_over_J']
        for d,color in zip((6,8,10,12,14),colors):
            ax.plot(beta,arrays[f'{slug}__D{d}_F'],color=color,lw=1.25,label=rf'$D={d}$')
        ax.set_xscale('log'); ax.set_xlim(beta[0]*.9,beta[-1]*1.12)
        ax.set_xticks([.06,.1,.2,.4,.8]); ax.set_xticklabels(['0.06','0.1','0.2','0.4','0.8'])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(r'$F_{G,D}/J$',labelpad=2)
        ax.grid(True,which='major',color='.8',alpha=.35,lw=.45)
        ax.tick_params(which='both',direction='in',length=3,width=.7,pad=2)
        ax.text(0,1.025,f'({chr(97+i)})',transform=ax.transAxes,va='bottom',clip_on=False)
        ax.text(.96,.05,rf'$U/J={u:g}$',transform=ax.transAxes,ha='right',va='bottom')
    key=axes[1].legend(loc='upper left',fancybox=False,framealpha=1,facecolor='white',
        edgecolor='.6',labelspacing=.25,borderpad=.35,handlelength=1.6)
    lo=min(ax.get_ylim()[0] for ax in axes); hi=max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:ax.set_ylim(lo,hi)
    fig.text(.54,.025,r'Inverse temperature $\beta J$',ha='center')
    (BASE/'pdf').mkdir(exist_ok=True)
    fig.savefig(BASE/'pdf/bkc_thermal_cutoff_checks.pdf'); plt.close(fig)
    print('Saved pdf/bkc_thermal_cutoff_checks.pdf')
    differences(meta,arrays)

if __name__=='__main__':main()
