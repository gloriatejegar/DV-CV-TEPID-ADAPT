"""Shared article style and validation; reads only portable BH JSON exports."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,FuncFormatter,LogLocator,NullFormatter

BASE=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(BASE/'.mplconfig'))
CASES=('bh_lambda_m1','bh_lambda_p1','bh_lambda_m3','bh_lambda_p3')
RANKS=(3,5,7,9)
COLORS=dict(zip(RANKS,('#009E73','#CC79A7','#E69F00','#0072B2')))
MARKERS={'fresh_start':'*','adaptive_temperature_continuation':'o','adaptive_rank_continuation':'^'}
SIZES={'*':65,'o':29,'^':36}
FONT=9

def style(tex=True):
    plt.rcParams.update({'text.usetex':tex,'text.latex.preamble':r'\usepackage{amssymb}' if tex else '',
        'font.family':'serif','font.serif':['Computer Modern Roman','CMU Serif','DejaVu Serif'],
        'mathtext.fontset':'cm','font.size':FONT,'axes.labelsize':FONT,'xtick.labelsize':FONT,
        'ytick.labelsize':FONT,'legend.fontsize':FONT,'axes.linewidth':.75,
        'figure.dpi':180,'savefig.facecolor':'white'})

def thermal(levels,beta,rank=None):
    levels=np.asarray(levels)
    e=levels if rank is None else levels[:rank]
    z=np.exp(-beta*(e-levels[0]));p=z/z.sum()
    return dict(free_energy_J=float(levels[0]-np.log(z.sum())/beta),energy_J=float(p@e),
        entropy_S_over_kB=float(-np.sum(p*np.log(p))),
        full_gibbs_fidelity=float(z.sum()/np.exp(-beta*(levels-levels[0])).sum()))

def load(slug):
    p=json.loads((BASE/'data'/f'{slug}.json').read_text(encoding='utf-8'))
    assert p['model']=='bh' and p['ranks']==list(RANKS) and p['case']['sector_dimension']==55
    assert len(p['selected_cells'])==24 and len(p['beta_grid_J'])==6
    assert len(p['exact_eigenvalues_J'])==55
    assert len({(x['beta_J'],x['rank']) for x in p['selected_cells']})==24
    for x in p['selected_cells']:
        assert x['strategy'] in MARKERS and x['rank'] in RANKS
        assert abs(x['free_energy_J']-(x['energy_J']-x['entropy_S_over_kB']/x['beta_J']))<1e-9
        rank=thermal(p['exact_eigenvalues_J'],x['beta_J'],x['rank'])['free_energy_J']
        full=thermal(p['exact_eigenvalues_J'],x['beta_J'])['free_energy_J']
        assert abs(x['delta_F_opt_J']-(x['free_energy_J']-rank))<1e-9
        assert abs(x['delta_F_trunc_J']-(rank-full))<1e-9
        assert x['met_target']==(x['delta_F_opt_J']<=x['rank_target_J'])
        assert x['tournament_finalized']==(x['record_kind']=='selected_tournament_winner')
    return p

def inside_legend(ax,extra_axes=(),**kwargs):
    """Choose an inset placement with marker clearance; all legends stay inside."""
    for location in ('lower right','lower left','lower center','center left','upper right','upper left','center right'):
        legend=ax.legend(loc=location,fancybox=False,framealpha=.97,edgecolor='.6',
                         borderpad=.35,labelspacing=.25,handlelength=1.65,**kwargs)
        ax.figure.canvas.draw();renderer=ax.figure.canvas.get_renderer()
        box=legend.get_window_extent(renderer);frame=ax.get_window_extent(renderer)
        clear=box.x0>=frame.x0 and box.x1<=frame.x1 and box.y0>=frame.y0 and box.y1<=frame.y1
        for axis in (ax,*extra_axes):
            for coll in axis.collections:
                xy=coll.get_offset_transform().transform(coll.get_offsets())
                radius=(math.sqrt(float(max(coll.get_sizes())))/2+1)*ax.figure.dpi/72
                clear=clear and not any(box.x0-radius<=x<=box.x1+radius and box.y0-radius<=y<=box.y1+radius for x,y in xy)
        if clear:return dict(location=location,inside=True,clear_of_markers=True)
    raise AssertionError('No clear inset legend location')

def save(fig,stem):
    out=BASE/'pdf';out.mkdir(exist_ok=True)
    fig.savefig(out/f'{stem}.pdf')
    plt.close(fig)


#!/usr/bin/env python3
"""Plot four BH thermodynamics PDFs from adjacent JSON; no solver or cluster."""
import argparse
import json
import numpy as np

def plot(slug, *, free_energy_only=False):
    p=load(slug);betas=p['beta_grid_J'];levels=p['exact_eigenvalues_J']
    grid=np.unique(np.r_[np.geomspace(betas[0],betas[-1],601),betas])
    curves={r:[thermal(levels,b,r) for b in grid] for r in (None,*RANKS)}
    specs=(('free_energy_J',r'Free energy $F/J$'),('energy_J',r'Energy $\langle H\rangle/J$'),
           ('entropy_S_over_kB',r'Entropy $S/k_{\rm B}$'),('full_gibbs_fidelity',r'Full-Gibbs fidelity $\mathcal F$'))
    if free_energy_only:
        specs=specs[:1]
        fig,axes=plt.subplots(1,1,figsize=(3.55,2.65),squeeze=False)
        fig.subplots_adjust(left=.18,right=.97,bottom=.22,top=.91)
    else:
        fig,axes=plt.subplots(2,2,figsize=(7.1,4.75),sharex=True)
        fig.subplots_adjust(left=.092,right=.989,bottom=.12,top=.95,hspace=.16,wspace=.25)
    for k,(ax,(key,ylabel)) in enumerate(zip(axes.flat,specs)):
        for rank in (None,*RANKS):
            ax.plot(grid,[x[key] for x in curves[rank]],color='black' if rank is None else COLORS[rank],
                ls='-' if rank is None else '--',lw=1.7 if rank is None else 1.25,
                label='Exact full rank' if rank is None else rf'$m={rank}$',zorder=2)
        for x in p['selected_cells']:
            marker=MARKERS[x['strategy']]
            ax.scatter(x['beta_J'],x[key],marker=marker,s=SIZES[marker],color=COLORS[x['rank']],
                       edgecolor='white',linewidth=.55,zorder=4)
            if not x['met_target']:
                ax.annotate(r'$\dagger$',(x['beta_J'],x[key]),xytext=(4,5),textcoords='offset points',fontsize=FONT,zorder=5)
        ax.set_xscale('log');ax.set_xlim(betas[0]*.88,betas[-1]*1.22)
        ticks=[x for x in (.05,.07,.1,.2,.4,.8,1.6) if betas[0]*.88<=x<=betas[-1]*1.1]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
        ax.xaxis.set_minor_locator(LogLocator(base=10,subs=np.arange(2,10)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which='major',direction='in',length=3,width=.7)
        ax.tick_params(which='minor',direction='in',length=1.8,width=.5)
        ax.grid(True,which='major',color='.8',alpha=.35,lw=.45)
        ax.margins(y=.12);ax.set_ylabel(ylabel,labelpad=2)
        ax.text(0,1.025,f"({'abcd'[k]})",transform=ax.transAxes,ha='left',va='bottom',fontsize=FONT,clip_on=False)
        if k==3:ax.set_ylim(-.02,1.08)
    check=inside_legend(axes[0,0],ncol=1)
    fig.text(.54,.027,r'Inverse temperature $\beta J$',ha='center',fontsize=FONT)
    suffix='free_energy' if free_energy_only else 'four_panel'
    save(fig,f'{slug}_{suffix}')
    return dict(slug=slug,legend=check,rows=24,met=sum(x['met_target'] for x in p['selected_cells']))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=CASES);parser.add_argument('--no-tex',action='store_true')
    parser.add_argument('--free-energy-only',action='store_true',help='Export panel (a) as a standalone free-energy PDF.')
    a=parser.parse_args();style(not a.no_tex)
    checks=[plot(slug,free_energy_only=a.free_energy_only) for slug in ((a.case,) if a.case else CASES)]
    print(checks)

if __name__=='__main__':main()
