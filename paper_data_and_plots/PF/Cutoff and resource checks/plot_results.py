"""Regenerate the five PF appendix PDFs using only data/ exports.

Run python plot_results.py; add --cutoff-only to redraw only the full-Gibbs
free-energy cutoff figure; --differences-only redraws the differences/lifts figure.
Use --thermal-differences-only for the standalone thermal-difference panel,
without a panel letter. Requires NumPy, Matplotlib and pdflatex/PGF with
amsmath and amssymb. Use --no-tex for a nonpublication preview. No optimizer,
original solver archive or cluster is used. Only pdf/ is written; font caches
stay in the system temporary directory.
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
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'cv_tepid_pf_appendix_fonts'))
import numpy as np
import matplotlib
NO_TEX='--no-tex' in sys.argv
matplotlib.use('Agg' if NO_TEX else 'pgf')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator, NullFormatter

FONT=9
COLORS=('#009E73','#CC79A7','#E69F00','#0072B2')
FLOOR=1e-12

def style():
    plt.rcParams.update({'text.usetex':not NO_TEX,'pgf.texsystem':'pdflatex','pgf.rcfonts':False,
        'pgf.preamble':r'\usepackage{amsmath,amssymb}',
        'text.latex.preamble':r'\usepackage{amsmath,amssymb}',
        'font.family':'serif','font.serif':['Computer Modern Roman','CMU Serif','DejaVu Serif'],
        'mathtext.fontset':'cm','font.size':FONT,'axes.labelsize':FONT,'legend.fontsize':FONT,
        'xtick.labelsize':FONT,'ytick.labelsize':FONT,'axes.linewidth':.7,'figure.dpi':180})

def figure(height=3.05):
    fig,axes=plt.subplots(1,2,figsize=(7.1,height))
    fig.subplots_adjust(left=.105,right=.987,bottom=.19,top=.93,wspace=.29)
    for i,ax in enumerate(axes):
        ax.text(0,1.025,f'({chr(97+i)})',transform=ax.transAxes,va='bottom',fontsize=FONT,clip_on=False)
        ax.grid(True,which='major',color='.8',alpha=.35,lw=.45,zorder=0)
        ax.tick_params(which='both',direction='in',length=3,width=.7,pad=2)
    return fig,axes

def legend(ax,handles,**kwargs):
    return ax.legend(handles=handles,loc=kwargs.pop('loc','upper right'),fancybox=False,framealpha=1,
        facecolor='white',edgecolor='.6',handlelength=1.6,labelspacing=.25,
        borderpad=.35,borderaxespad=.5,**kwargs)

def reserve(fig,axes,legends):
    fig.canvas.draw(); renderer=fig.canvas.get_renderer()
    limits=[ax.get_ylim() for ax in axes]
    for ax,key,(lo,hi) in zip(axes,legends,limits):
        if key is None: continue
        box=key.get_window_extent(renderer)
        overlap=any(box.padded(3).contains(*p) for line in ax.lines
                    for p in ax.transData.transform(line.get_xydata()) if np.isfinite(p).all())
        overlap=overlap or any(box.overlaps(patch.get_window_extent(renderer)) for patch in ax.patches)
        if not overlap: continue
        fraction=(key.get_window_extent(renderer).height+10)/ax.bbox.height
        transform=ax.yaxis.get_transform(); low,high=transform.transform([lo,hi])
        ax.set_ylim(lo,transform.inverted().transform([low+(high-low)/(1-fraction)])[0])
    fig.canvas.draw()

def save(fig,name):
    for ax in fig.axes: ax.xaxis.set_minor_formatter(NullFormatter())
    (BASE/'pdf').mkdir(exist_ok=True)
    fig.savefig(BASE/f'pdf/{name}.pdf')
    plt.close(fig); print(f'Saved pdf/{name}.pdf',flush=True)

def budgets(meta):
    fig,axes=figure()
    for d,marker in ((16,'o'),(32,'^')):
        cells=meta['cases'][str(d)]['cells']
        for m,color in zip((3,5,7,9),COLORS):
            points=[c['budget'] for c in cells if c['budget']['m']==m]
            for ax,key in zip(axes,('free_energy_ratio','infidelity_ratio')):
                ax.plot([p['beta_Eh'] for p in points],[p[key] for p in points],ls='None',
                        marker=marker,ms=4.5,mfc='none' if d==32 else color,mew=.7,color=color,zorder=3)
    for ax in axes:
        ax.set_xscale('log'); ax.set_yscale('log'); ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlim(.16,5.1); ax.set_xticks([.2,.5,1,2,4]); ax.set_xticklabels(['0.2','0.5','1','2','4'])
        ax.margins(y=.15)
    axes[0].axhline(.01,color='black',ls=':',lw=1,zorder=1)
    axes[1].axhline(1,color='.35',ls=':',lw=1,zorder=1)
    axes[0].set_ylabel(r'$\Delta F_{\rm opt}/\Delta F_{\rm trunc}$',labelpad=2)
    axes[1].set_ylabel(r'$[1-\mathcal F(\hat\rho_V,\hat\rho_m)]/(1-w_m)$',labelpad=2)
    rank_key=[Line2D([],[],ls='None',marker='s',ms=4,color=c,label=rf'$m={m}$')
              for m,c in zip((3,5,7,9),COLORS)]
    cutoff_key=[Line2D([],[],ls='None',marker=k,ms=4.5,mfc=f,color='black',label=rf'$D={d}$')
                for d,k,f in ((16,'o','black'),(32,'^','none'))]
    keys=[legend(axes[0],rank_key,ncol=2),legend(axes[1],cutoff_key)]
    reserve(fig,axes,keys)
    fig.text(.54,.025,r'Inverse temperature $\beta E_h$',ha='center')
    save(fig,'pf_preparation_rank_budgets')

def cutoff(meta,arrays):
    fig,axes=figure()
    beta=arrays['beta_Eh']
    cutoffs=(16,32,48,64,96,128,160)
    colors=('#CC79A7','#E69F00','#0072B2','#009E73','#56B4E9','#D55E00','#333333')
    for ax in axes:
        for d,color in zip(cutoffs,colors):
            ax.plot(beta,arrays[f'D{d}_F'],color=color,lw=1.25,label=rf'$D={d}$')
        ax.set_ylabel(r'$F_{G,D}/E_h$',labelpad=2)
    axes[0].set_xscale('log'); axes[0].set_xlim(.16,5.1)
    axes[0].set_xticks([.2,.5,1,2,4]); axes[0].set_xticklabels(['0.2','0.5','1','2','4'])
    axes[1].set_xlim(beta[0],.22)
    axes[1].set_xticks([.19,.20,.21,.22])
    axes[1].set_xticklabels(['0.19','0.20','0.21','0.22'])
    warm=(beta>=beta[0]) & (beta<=.22)
    warm_values=np.concatenate([arrays[f'D{d}_F'][warm] for d in cutoffs])
    warm_pad=.06*(warm_values.max()-warm_values.min())
    axes[1].set_ylim(warm_values.min()-warm_pad,warm_values.max()+warm_pad)
    axes[1].text(.05,.96,'Warm end',transform=axes[1].transAxes,
                 ha='left',va='top',fontsize=FONT)
    legend(axes[0],[Line2D([],[],color=c,lw=1.25,label=rf'$D={d}$')
                    for d,c in zip(cutoffs,colors)],loc='lower right')
    fig.text(.54,.025,r'Inverse temperature $\beta E_h$',ha='center')
    save(fig,'pf_photon_cutoff_checks')


def differences(meta,arrays):
    """Compare every lower thermal cutoff to the largest saved cutoff.

    The separate frozen-circuit diagnostic retains its actually evaluated
    lift destination; it is not a full-Gibbs cutoff comparison.
    """
    fig,axes=figure()
    beta=arrays['beta_Eh']
    cutoffs=sorted(int(key[1:-2]) for key in arrays if key.startswith('D') and key.endswith('_F'))
    reference=cutoffs[-1]
    colors=('#CC79A7','#E69F00','#0072B2','#009E73','#56B4E9','#D55E00')
    for d,color in zip(cutoffs[:-1],colors,strict=True):
        delta=np.abs(arrays[f'D{d}_F']-arrays[f'D{reference}_F'])
        axes[0].plot(beta,np.maximum(delta,FLOOR),color=color,lw=1.25,label=rf'$D={d}$')
    handles=[]
    targets={p['lift']['target_D'] for case in meta['cases'].values() for p in case['cells']}
    if len(targets)!=1:
        raise ValueError('Frozen-circuit lift destinations must agree')
    target=targets.pop()
    for d,color,marker in ((16,'#0072B2','o'),(32,'#D55E00','^')):
        values=[]; betas=meta['cases'][str(d)]['betas']
        for b in betas:
            subset=[p['lift']['abs_delta_F_Eh'] for p in meta['cases'][str(d)]['cells']
                    if p['lift']['beta_Eh']==b]
            values.append(max(subset))
        clipped=np.array(values)<FLOOR
        axes[1].plot(betas,np.maximum(values,FLOOR),ls='None',marker=marker,ms=4.5,
                     mfc='none',mew=.8,color=color)
        if clipped.any():
            axes[1].plot(np.asarray(betas)[clipped],np.full(clipped.sum(),FLOOR),ls='None',
                         marker='v',ms=3.5,color=color)
        handles.append(Line2D([],[],color=color,ls='None',marker=marker,ms=4.5,mfc='none',label=rf'$D={d}$'))
    for ax in axes:
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(.16,5.1)
        ax.set_xticks([.2,.5,1,2,4]); ax.set_xticklabels(['0.2','0.5','1','2','4'])
        ax.set_ylim(FLOOR/2,None); ax.yaxis.set_minor_locator(NullLocator())
    axes[0].set_ylabel(rf'$|F_{{G,D}}-F_{{G,{reference}}}|/E_h$',labelpad=2)
    axes[1].set_ylabel(rf'$\max_m|F_{{V,D\to{target}}}-F_{{V,D}}|/E_h$',labelpad=2)
    keys=[legend(axes[0],[Line2D([],[],color=c,lw=1.25,label=rf'$D={d}$')
                            for d,c in zip(cutoffs[:-1],colors,strict=True)]),
          legend(axes[1],handles,loc='upper left')]
    reserve(fig,axes,keys)
    fig.text(.54,.025,r'Inverse temperature $\beta E_h$',ha='center')
    save(fig,'pf_photon_cutoff_differences_and_lifts')


def thermal_differences(arrays):
    """Export the thermal cutoff comparison alone, with no panel letter."""
    fig,ax=plt.subplots(figsize=(3.55,3.05))
    fig.subplots_adjust(left=.21,right=.987,bottom=.19,top=.95)
    beta=arrays['beta_Eh']
    cutoffs=sorted(int(key[1:-2]) for key in arrays if key.startswith('D') and key.endswith('_F'))
    reference=cutoffs[-1]
    colors=('#CC79A7','#E69F00','#0072B2','#009E73','#56B4E9','#D55E00')
    for d,color in zip(cutoffs[:-1],colors,strict=True):
        delta=np.abs(arrays[f'D{d}_F']-arrays[f'D{reference}_F'])
        ax.plot(beta,np.maximum(delta,FLOOR),color=color,lw=1.25,label=rf'$D={d}$')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(.16,5.1)
    ax.set_xticks([.2,.5,1,2,4]); ax.set_xticklabels(['0.2','0.5','1','2','4'])
    ax.set_ylim(FLOOR/2,None); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel(rf'$|F_{{G,D}}-F_{{G,{reference}}}|/E_h$',labelpad=2)
    ax.set_xlabel(r'Inverse temperature $\beta E_h$',labelpad=3)
    ax.grid(True,which='major',color='.8',alpha=.35,lw=.45,zorder=0)
    ax.tick_params(which='both',direction='in',length=3,width=.7,pad=2)
    key=legend(ax,[Line2D([],[],color=c,lw=1.25,label=rf'$D={d}$')
                   for d,c in zip(cutoffs[:-1],colors,strict=True)])
    reserve(fig,[ax],[key])
    save(fig,'pf_photon_cutoff_differences')


def resources(meta):
    fig,axes=figure()
    specs=(('electronic','#009E73',r'Electronic'),('mode','#E69F00',r'Mode'),
           ('CD_Z','#0072B2',r'Hybrid $\mathrm{CD}_Z$'))
    for ax,d in zip(axes,(16,32)):
        cells=[p['resource'] for p in meta['cases'][str(d)]['cells'] if p['resource']['m']==9]
        b=np.array([c['beta_Eh'] for c in cells]); bottom=np.zeros(len(b))
        for key,color,_ in specs:
            heights=np.array([c[key] for c in cells])
            ax.bar(b,heights,width=.28*b,bottom=bottom,color=color,edgecolor='white',lw=.4,zorder=2)
            bottom+=heights
        ax.set_xscale('log'); ax.set_xlim(.14,5.6); ax.set_xticks([.2,.5,1,2,4])
        ax.set_xticklabels(['0.2','0.5','1','2','4']); ax.set_ylabel(r'Native gates $N_g$',labelpad=2)
        ax.text(.04,.96,rf'$D={d},\ m=9$',transform=ax.transAxes,ha='left',va='top')
        ax.set_ylim(0,max(bottom)*1.1)
    handles=[Patch(facecolor=c,label=label) for _,c,label in specs]
    keys=[None,legend(axes[1],handles)]
    reserve(fig,axes,keys)
    upper=max(ax.get_ylim()[1] for ax in axes)
    for ax in axes: ax.set_ylim(0,upper)
    fig.text(.54,.025,r'Inverse temperature $\beta E_h$',ha='center')
    save(fig,'pf_native_resources')

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--no-tex',action='store_true')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--cutoff-only',action='store_true')
    group.add_argument('--differences-only',action='store_true')
    group.add_argument('--thermal-differences-only',action='store_true')
    args=parser.parse_args(); style()
    meta=json.loads((BASE/'data/analysis.json').read_text())
    with np.load(BASE/'data/exact_cutoff_curves.npz',allow_pickle=False) as a:
        arrays={k:a[k] for k in a.files}
    if args.thermal_differences_only:
        thermal_differences(arrays)
    elif args.differences_only:
        differences(meta,arrays)
    elif args.cutoff_only:
        cutoff(meta,arrays)
    else:
        budgets(meta); cutoff(meta,arrays); resources(meta); differences(meta,arrays); thermal_differences(arrays)

if __name__=='__main__':main()
