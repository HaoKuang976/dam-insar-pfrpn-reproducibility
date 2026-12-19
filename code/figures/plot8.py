from pathlib import Path
import argparse
import sys, re, io, json, warnings
from zipfile import ZipFile, ZIP_DEFLATED
from functools import lru_cache
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch, FancyArrowPatch, Polygon, Circle
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import RendererPdf
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib import patheffects as pe
from lxml import etree as et
from PIL import Image, ImageChops, ImageStat
import numpy as np
import pandas as pd
import pymupdf as fitz
import resvg_py

parser = argparse.ArgumentParser(description="Redraw Figure 8 from baseline_decisions.csv.")
parser.add_argument("decisions", type=Path, help="Baseline decisions CSV from the reproduction archive")
parser.add_argument("output", type=Path, help="Directory for SVG, PDF and PNG files")
args = parser.parse_args()
if not args.decisions.is_file():
    parser.error(f"decision table not found: {args.decisions}")
w = args.output
w.mkdir(parents=True, exist_ok=True)

def paths(self,gc,x,y,s,prop,angle,ismath=False,mtext=None):
    self._draw_text_as_path(gc,x,y,s,prop,angle,ismath)
RendererPdf.draw_text=paths
ink='#172F40'; blue='#155A91'; rust='#C75225'; teal='#007E74'; violet='#805395'
slate='#596F7D'; grid='#D7E1E6'; mist='#EFF4F6'; gold='#EFC071'; green='#007D2F'
track=[blue,rust]
sitecols=[teal,rust,blue]
names=['Pangduo','Zangmu','Dagu']
sites=['Site 1','Site 2','Site 3']
zones=['core','north','east','south','west','mapped_dam']
actions=['Priority','Check reference','Routine','Add data']
colors=[teal,'#EFC071','#E7EFF4','#A0ADB7']
def tr(a,b):return b if cn else a
def init(language):
    global lang,cn,labels,zn,tracks
    lang=language
    cn=lang=='CN'
    labels=tr(names,['旁多','藏木','大古'])
    zn=tr(['Core','North','East','South','West','Dam area'],['核心区','北区','东区','南区','西区','标绘坝区'])
    tracks=tr(['Ascending','Descending'],['升轨','降轨'])
    mpl.rcParams.update({'font.family':tr('Arial','Microsoft YaHei'),'font.size':9.6,'axes.labelsize':9.4,'xtick.labelsize':8.7,'ytick.labelsize':8.7,'text.color':ink,'axes.edgecolor':'#879BA7','axes.labelcolor':ink,'xtick.color':slate,'ytick.color':slate,'xtick.major.size':2.4,'ytick.major.size':2.4,'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'legend.fontsize':9,'svg.fonttype':'path','svg.hashsalt':'tibet-screening','pdf.fonttype':42,'axes.unicode_minus':False,'lines.solid_capstyle':'round','lines.linewidth':1.55,'lines.markersize':4.2,'path.simplify':False})

def finish(fig,i,credit=''):
    key=f'{lang}_Fig{i:02d}'
    fig.savefig(w/(key+'.svg'),metadata={'Description':credit,'Date':None})
    fig.savefig(w/(key+'.pdf'),metadata={'Subject':credit})
    plt.close(fig)
    xml=et.parse(w/(key+'.svg'))
    assert not xml.xpath('//*[local-name()="image" or local-name()="text"]')
    doc=fitz.open(w/(key+'.pdf'));p=doc[0]
    assert not p.get_images() and not p.get_text().strip()
    pix=p.get_pixmap(matrix=fitz.Matrix(4.6,4.6))
    pic=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
    pic.save(w/(key+'.png'))
    svg=xml.getroot();svg.set('width','1000');svg.set('height',str(round(1000*p.rect.height/p.rect.width)))
    alt=Image.open(io.BytesIO(resvg_py.svg_to_bytes(svg_string=et.tostring(svg,encoding='unicode'),background='white'))).convert('RGB')
    small=pic.resize(alt.size,Image.Resampling.LANCZOS)
    small.save(w/(key+'-preview.png'))
    diff=np.mean(ImageStat.Stat(ImageChops.difference(small,alt)).mean)
    print(key,'SVG/PDF diff',round(diff,2),flush=True)
    assert diff<12

def canvas(height):
    fig=plt.figure(figsize=(8,height));return fig

def panel(ax,letter,title):
    ax.set_title(f'({letter})  {title}',loc='left',pad=6,weight='bold',size=10.2)

def guide(ax,direction='y'):
    ax.set_axisbelow(True);ax.grid(axis=direction,lw=.6,color=grid)

def line(label,c,ls='-',marker='',**kw):
    return Line2D([],[],color=c,label=label,ls=ls,marker=marker,**kw)

def legend(fig,handles,y=.99,n=None,**kw):
    fig.legend(handles=handles,ncols=n or len(handles),loc='upper center',bbox_to_anchor=(.5,y),borderaxespad=0,columnspacing=1.35,handlelength=2,handletextpad=.48,**kw)

for language in ['EN','CN']:
    init(language)
    counts=pd.read_csv(args.decisions)
    counts=counts[~counts.reset].copy()
    fig=canvas(5.47)
    ax=fig.add_axes([.18,.692,.77,.219]);ax.set_xlim(0,48);ax.set_ylim(-.5,2.52)
    ax.set_xticks(np.arange(0,48,6),[f'{y}-{m}' for y in range(2020,2024) for m in ['01','07']]);ax.set_yticks([2,1,0],['A','B','C']);ax.set_axisbelow(True);ax.grid(axis='x',color=grid)
    panel(ax,'a',tr('Fitting periods and matched evaluation windows','拟合时段与共同评价期'))
    for y,start,end in [(2,0,24),(1,6,24),(0,18,36)]:
        ax.barh(y,end-start,left=start,color=blue,height=.57)
        if y>0:ax.barh(y,12,left=30,color='#A7CFC5',height=.57)
        ax.barh(y,6,left=42,color=teal,height=.57)
    ax.axvspan(15,17,color=gold,alpha=.65,zorder=4)
    ax.legend(handles=[Patch(fc=blue,label=tr('Fit','拟合期')),Patch(fc=gold,label=tr('Dagu, Apr–May 2021','大古蓄水及并网期')),Patch(fc='#A7CFC5',label=tr('A and B','A与B')),Patch(fc=teal,label=tr('A, B and C','A、B与C'))],loc='upper center',bbox_to_anchor=(.46,-.22),ncols=4,handlelength=1.1,columnspacing=1.4,fontsize=8.8)
    ax=fig.add_axes([.18,.146,.77,.375]);panel(ax,'b',tr('Core selections at identical monthly cutoffs','相同月度截止日下的核心区入选情况'))
    ax.set_xlim(0,18);ax.set_ylim(9,0);ax.set_xticks(np.arange(.5,18,2),pd.date_range('2022-07-01',periods=18,freq='MS').strftime('%y-%m')[::2]);ax.set_yticks(np.arange(.5,9),['A','B','C']*3);ax.tick_params(length=0);ax.spines[:].set_visible(False)
    for idx,site in enumerate(names):
        ax.text(-1.45,idx*3+1.5,labels[idx],va='center',ha='right',size=9.5,weight='bold')
        for j,model in enumerate('ABC'):
            for col,date in enumerate(pd.date_range('2022-07-01',periods=18,freq='MS').strftime('%Y-%m-%d')):
                color='#D4DCE0' if model=='C' and col<12 else '#E9F3F3'
                if model!='C' or col>=12:
                    sub=counts[(counts.site==site)&(counts.model==model)&(counts.date==date)]
                    assert len(sub)==1
                    if sub.action.iloc[0]=='优先复查':color=teal
                ax.add_patch(Rectangle((col,3*idx+j),1,1,fc=color,ec='white',lw=.8))
        if idx:ax.axhline(idx*3,lw=1.1,color=slate)
    ax.add_patch(Rectangle((12,0),6,9,fill=False,ec=rust,lw=2,zorder=10,clip_on=False))
    fig.legend(handles=[Patch(fc=teal,label=tr('Priority','优先复查')),Patch(fc='#E9F3F3',label=tr('Other action','其他分类')),Patch(fc='#D4DCE0',label=tr('Outside comparison','未纳入对照')),Patch(fc='none',ec=rust,label=tr('Common to all fits','三方案共同评价期'))],loc='lower center',ncols=4,handlelength=1.25,columnspacing=1.2,fontsize=9)
    finish(fig,8,'Cutoff-specific core decisions from baseline_decisions.csv. Dagu milestones from references 7 and 28.')
