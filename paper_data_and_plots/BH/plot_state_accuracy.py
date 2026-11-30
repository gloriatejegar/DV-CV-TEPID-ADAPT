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
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import IdentityTransform
from matplotlib.ticker import FixedLocator,FuncFormatter,LogLocator,NullFormatter

BASE=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(BASE/'.mplconfig'))
CASES=('bh_lambda_m1','bh_lambda_p1','bh_lambda_m3','bh_lambda_p3')
RANKS=(3,5,7,9)
COLORS=dict(zip(RANKS,('#009E73','#CC79A7','#E69F00','#0072B2')))
MARKERS={'fresh_start':'*','adaptive_temperature_continuation':'o','adaptive_rank_continuation':'^'}
SIZES={'*':65,'o':29,'^':36}
FONT=9


class _AccuracyAxisLabel(Text):
    """Draw an axis-label symbol with the legend's exact marker geometry."""

    def __init__(self, fig, x, prefix, marker):
        size = math.sqrt(11 if marker == 's' else 14)
        gap = (r'\hspace{' + f'{size + 3:.8f}' + 'pt}'
               if plt.rcParams['text.usetex'] else '   ')
        super().__init__(x=x, y=.59, text=prefix + gap + ')',
                         rotation=90, ha='center', va='center', fontsize=FONT,
                         transform=fig.transFigure)
        self._prefix = prefix
        self._symbol = Line2D([], [], linestyle='None', marker=marker,
                              markersize=size, color='black',
                              markerfacecolor='black' if marker == 's' else 'none',
                              markeredgewidth=1 if marker == 's' else .7,
                              transform=IdentityTransform(), clip_on=False)
        self._symbol.set_figure(fig)
        self.set_gid('accuracy-axis-label-' + marker)

    def draw(self, renderer):
        super().draw(renderer)
        # Measure with the current renderer so PDF, PGF and PNG use the same
        # point-sized marker, including when savefig changes the output DPI.
        widths = []
        for content in (self._prefix, ')'):
            measure = Text(text=content, fontsize=self.get_fontsize(),
                           fontproperties=self.get_fontproperties(),
                           usetex=self.get_usetex())
            measure.set_figure(self.figure)
            widths.append(measure.get_window_extent(renderer).width)
        box = self.get_window_extent(renderer)
        gap = box.height - sum(widths)
        center = (box.x0 + box.width/2, box.y0 + widths[0] + gap/2)
        self._symbol.set_data([center[0]], [center[1]])
        self._symbol.draw(renderer)


def accuracy_axis_labels(fig):
    """Match both y-axis label symbols to the paired rank-legend symbols."""
    fig.add_artist(_AccuracyAxisLabel(fig, .028, r'Infidelity $1-\mathcal F$ (', 's'))
    fig.add_artist(_AccuracyAxisLabel(fig, .978, 'Relative (free-)energy error (', 'o'))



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

def inside_legend(ax,extra_axes=(),handlelength=1.65,**kwargs):
    """Choose an inset placement with marker clearance; all legends stay inside."""
    for location in ('lower right','lower left','lower center','center left','upper right','upper left','center right'):
        legend=ax.legend(loc=location,fancybox=False,framealpha=.97,edgecolor='.6',
                         borderpad=.35,labelspacing=.25,handlelength=handlelength,**kwargs)
        ax.figure.canvas.draw();renderer=ax.figure.canvas.get_renderer()
        box=legend.get_window_extent(renderer);frame=ax.get_window_extent(renderer)
        clear=box.x0>=frame.x0 and box.x1<=frame.x1 and box.y0>=frame.y0 and box.y1<=frame.y1
        clear=clear and not any(box.overlaps(label.get_window_extent(renderer)) for label in ax.texts)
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
"""Two paper cases: BH Lambda=-3,+3; matched axes, inset legend, explicit stall."""
import argparse
import json

DISPLAY_FLOOR=1e-15

def plot(*, single_panel=None):
    inputs=[load(s) for s in ('bh_lambda_m3','bh_lambda_p3')]
    positive=[v for p in inputs for row in p['state_accuracy']
              for v in (row['infidelity'],row['relative_energy_error']) if v>0]
    lower=max(DISPLAY_FLOOR/2,10.**math.floor(math.log10(min(positive)))/2)
    exponents=range(2*math.ceil(math.log10(lower)/2),1,2)
    indexed_inputs=list(enumerate(inputs))
    if single_panel is not None:
        indexed_inputs=[indexed_inputs[single_panel]]
    fig,grid=plt.subplots(1,len(indexed_inputs),
        figsize=(3.55 if single_panel is not None else 7.1,2.75),sharex=True,squeeze=False)
    axes=grid[0]
    if single_panel is None:
        fig.subplots_adjust(left=.10,right=.90,bottom=.22,top=.91,wspace=.08)
    else:
        fig.subplots_adjust(left=.19,right=.81,bottom=.22,top=.91)
    twins=[];checks=[]
    for ax,(k,p) in zip(axes,indexed_inputs):
        right=ax.twinx();twins.append(right)
        rows=p['state_accuracy']
        assert len(rows)==sum(RANKS)+2*len(RANKS)
        for rank in RANKS:
            subset=[x for x in rows if x['rank']==rank]
            assert len(subset)==rank+2
            xs=[x['state_index'] if x['state_index'] is not None else 9.7 if x['point']=='rho_G_m' else 11.6 for x in subset]
            ax.scatter(xs,[max(DISPLAY_FLOOR,x['infidelity']) for x in subset],marker='s',s=11,
                color=COLORS[rank],label=rf'$m={rank}$',zorder=3)
            right.scatter(xs,[max(DISPLAY_FLOOR,x['relative_energy_error']) for x in subset],
                marker='o',s=14,facecolors='none',edgecolors=COLORS[rank],lw=.7,zorder=4)
        for axis in (ax,right):
            axis.set_yscale('log');axis.set_ylim(lower,1.6)
            axis.set_yticks([10.**e for e in exponents])
            axis.tick_params(which='major',direction='in',length=2.5,width=.6,pad=2)
            axis.tick_params(which='minor',direction='in',length=1.3,width=.4)
            for spine in axis.spines.values():spine.set_linewidth(.6)
        ax.tick_params(axis='y',labelleft=single_panel is not None or k==0)
        right.tick_params(axis='y',labelright=single_panel is not None or k==1)
        right.grid(False);ax.grid(True,which='major',color='.75',alpha=.28,lw=.4)
        ax.set_xlim(-.6,12.2)
        ax.set_xticks([0,2,4,6,8,9.7,11.6])
        ax.set_xticklabels(['0','2','4','6','8',r'$\hat\rho_m$',r'$\hat\rho_G$'])
        ax.axvline((max(RANKS)-1+9.7)/2,color='.5',linestyle='--',linewidth=.6,zorder=1)
        panel_letter='b' if single_panel is not None else 'ab'[k]
        ax.text(0,1.025,f'({panel_letter})',transform=ax.transAxes,ha='left',va='bottom',fontsize=FONT,clip_on=False)
        lam=p['case']['lambda_bh']
        label=rf'$\Lambda_{{\rm BH}}={lam:+d}$'
        if k==1:label+=r'\quad $(m=9^{\dagger})$'
        label_x=.035
        label_align='left'
        if single_panel is not None:
            label=rf'$\Lambda_{{\rm BH}}{{=}}{{{lam:+d}}}$'
            if k==1:
                label+='\n'+r'$(m=9^{\dagger})$'
                label_x=.965
                label_align='right'
        case_label=ax.text(label_x,.965,label,transform=ax.transAxes,ha=label_align,va='top',fontsize=FONT)
        if single_panel is not None:
            fig.canvas.draw()
            box=case_label.get_window_extent(fig.canvas.get_renderer())
            for axis in (ax,right):
                for collection in axis.collections:
                    xy=collection.get_offset_transform().transform(collection.get_offsets())
                    radius=(math.sqrt(float(max(collection.get_sizes())))/2+1)*fig.dpi/72
                    if any(box.x0-radius<=x<=box.x1+radius and box.y0-radius<=y<=box.y1+radius for x,y in xy):
                        raise AssertionError('Case label overlaps accuracy data')
        if single_panel is not None or k==0:
            handles=[]
            for rank in RANKS:
                square=Line2D([],[],linestyle='None',marker='s',markersize=math.sqrt(11),
                              color=COLORS[rank])
                circle=Line2D([],[],linestyle='None',marker='o',markersize=math.sqrt(14),
                              markerfacecolor='none',markeredgecolor=COLORS[rank],markeredgewidth=.7)
                handles.append((square,circle))
            checks.append(inside_legend(ax,extra_axes=(right,),handles=handles,
                labels=[rf'$m={rank}$' for rank in RANKS],handler_map={tuple:HandlerTuple(ndivide=None,pad=0)},
                ncol=2,handlelength=1.15,handletextpad=.4,columnspacing=1.))
    accuracy_axis_labels(fig)
    fig.text(.5,.025,'State index / Gibbs state',ha='center',fontsize=FONT)
    assert all(ax.get_ylim()==axes[0].get_ylim() for ax in (*axes,*twins))
    stem='bh_state_accuracy_lambda_m3_p3'
    if single_panel is not None:
        stem=f"bh_state_accuracy_lambda_{('m3','p3')[single_panel]}"
    save(fig,stem)
    print(f'Saved {stem}.pdf')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--no-tex',action='store_true')
    parser.add_argument('--single-panels',action='store_true',help='Export each case with its own legend and a (b) label.')
    a=parser.parse_args();style(not a.no_tex)
    if a.single_panels:
        for panel in range(2):plot(single_panel=panel)
    else:
        plot()

if __name__=='__main__':main()
