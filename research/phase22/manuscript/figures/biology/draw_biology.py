"""Build the attribution and screening figure from verified public study tables."""
from pathlib import Path
from argparse import ArgumentParser
import hashlib
import json
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / 'evidence' / 'biology'
NAVY, TEAL, GOLD = '#173550', '#00736A', '#A65707'
INK, GRAY, GRID = '#142D41', '#41586C', '#DCE5EB'
STEM = 'Biological_evidence_and_peer_transfer'
TITLE = 'Where receptor evidence changes a ten-target prediction'
mpl.rcParams.update({'font.family':'DejaVu Sans', 'font.size':8, 'pdf.fonttype':42,
    'svg.fonttype':'path', 'svg.hashsalt':'aigis22-roles', 'axes.linewidth':.6,
    'axes.edgecolor':'#8395a1', 'text.color':INK, 'xtick.color':GRAY, 'ytick.color':INK,
    'axes.labelcolor':GRAY, 'axes.spines.right':False, 'axes.spines.top':False})
pins = {}


def digest(f):
    return hashlib.sha256(f.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def read(key):
    f = ROOT / (key+'.tsv')
    record = json.loads((f.parent/'receipt.json').read_bytes())['tables'][f.name]
    assert digest(f)==record['export']
    with f.open(newline='', encoding='utf8') as stream:
        items=list(csv.DictReader(stream,delimiter='\t'))
    assert len(items)==record['rows']
    pins[key]=record['export']
    return items


def find(data, **criteria):
    matches=[z for z in data if all(z[k]==v for k,v in criteria.items())]
    assert len(matches)==1, criteria
    return matches[0]


def line(panel,ax,y,z,hue,mark,label=None):
    lo,mid,hi=[100*float(z[k]) for k in ['low','mean','high']]
    assert lo<=mid<=hi
    ax.plot([lo,hi],[y,y],color=hue,lw=1.3,solid_capstyle='round')
    ax.plot([mid],[y],color=hue,marker=mark,ms=5,mec='white',mew=.55,
            label=label,linestyle='None')
    return mid


def panel(fig,x,y,letter,title,sub):
    fig.text(x,y,letter,color=TEAL,weight='bold',size=11)
    fig.text(x+.032,y,title,color=NAVY,weight='bold',size=10.0)
    fig.text(x+.032,y-.027,sub,color=GRAY,size=7.7)


def grid(ax):
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=6)
    ax.tick_params(axis='x',length=3)
    ax.grid(axis='x',color=GRID,lw=.6)
    ax.set_axisbelow(True)
    ax.axvline(0,color='#8295a3',lw=.7)


def draw(folder):
    records=read('molecular/contrasts')
    parts=read('peer/components')
    detail=read('slices/slices')
    plans=read('conditional/summary')
    fig=plt.figure(figsize=(9.3,7.6))
    fig.text(.031,.952,TITLE,weight='bold',size=15,color=NAVY)
    fig.text(.032,.92,'Later development bank   /   18,323 queries   /   14,631 positive queries   /   2,117 competing receptors',color=GRAY,size=8.7)
    fig.add_artist(plt.Line2D([.031,.966],[.896,.896],transform=fig.transFigure,color=TEAL,lw=1.15))
    panel(fig,.032,.856,'A','Independent Prediction','Correct assignment versus moving both receptor axes')
    ax=fig.add_axes([.174,.548,.292,.239])
    names=['Annotation','Functional mixture','Family','Sequence mixture','Sequence','Extended biology',
           'Domain','Language model','Assay history','Physical interaction']
    methods=['annotation','functional','family','sequence','seq','full','domain','esm','panel','physical']
    grid(ax)
    for i,k in enumerate(methods):
        z=find(records,subset='all',method=k,reference=k+'.placement',metric='ap')
        line('A',ax,9-i,z,TEAL if k in ('full','functional') else NAVY,'o')
    ax.set(xlim=(-.15,2.58),xticks=[0,.5,1,1.5,2,2.5],yticks=list(range(10)),yticklabels=names[::-1],
           ylim=(-.55,9.6),xlabel='Change in MAP@10 × 100')
    panel(fig,.517,.856,'B','Joint Prediction','Average contribution across all six insertion orders')
    ax=fig.add_axes([.646,.548,.316,.202])
    grid(ax)
    for i,k in enumerate(['combined','sender','recipient','contact']):
        for j,(start,c,m,label)in enumerate([('direct',TEAL,'o','Chemical baseline'),('full.placement',NAVY,'s','Reassignment')]):
            z=find(parts,layout='official',start=start,end='full',component=k,metric='ap')
            line('B',ax,3-i+.112*(1-2*j),z,c,m,label if i==0 else None)
    ax.set(xlim=(-.24,3.11),xticks=[0,1,2,3],ylim=(-.48,3.47),yticks=[0,1,2,3],
           yticklabels=['Contact','Recipient','Sender','Total'],xlabel='Contribution to MAP@10 × 100')
    ax.legend(frameon=False,bbox_to_anchor=(-.18,1.19),loc='upper left',ncol=2,
              borderaxespad=0,handletextpad=0,columnspacing=.6,fontsize=7.6)
    panel(fig,.032,.415,'C','Which targets enter the top ten?','Functional similarity to chemically nominated neighbours')
    ax=fig.add_axes([.127,.137,.337,.177]);grid(ax)
    for i,level in enumerate(['low','middle','high']):
        for j,(sign,hue,marker,legend)in enumerate([('active',TEAL,'o','Measured active'),('weak',GOLD,'D','Measured weak')]):
            z=find(detail,method='functional',reference='direct',axis='functional_witness',level=level,outcome=sign)
            y=i+.124*(1-2*j)
            line('C',ax,y,z,hue,marker,legend if i==0 else None)
            ax.text(float(z['high'])*100+.38,y,format(int(z['difference']),'+d').replace('-','−'),
                    color=hue,va='center',size=7.5,weight='bold')
    ax.set(xlim=(-3.2,16.7),ylim=(-.44,2.45),xticks=[0,4,8,12,16],yticks=[0,1,2],
           yticklabels=['Low','Middle','High'],xlabel='Change in top-ten inclusion, percentage points')
    ax.legend(loc='upper left',bbox_to_anchor=(-.07,1.24),ncol=2,borderaxespad=0,
              frameon=False,handletextpad=0,columnspacing=.7,fontsize=7.6)
    panel(fig,.517,.415,'D','Screening trade-offs after voting','Active and weak pairs retrieved among the first ten')
    ax=fig.add_axes([.608,.137,.348,.206])
    ax.grid(color=GRID,lw=.6)
    ax.set_axisbelow(True)
    for label,m,g,hue,mark in [('Functional','functional','protein',TEAL,'o'),('Chemical','direct','chem',NAVY,'s')]:
        values=[]
        for policy in ['expected_yield','logit','active']:
            z=find(plans,layout='official',molecule=m,contact=g,sender=policy,receiver=policy)
            values.append((int(z['w10']),int(z['a10'])))
        x,y=zip(*values)
        ax.plot(x,y,color=hue,marker=mark,ms=5.5,mew=.55,mec='white',lw=1.15,label=label)
        for j,((u,v),txt)in enumerate(zip(values,['Yield','Sign','Raw'])):
            offset=(0,7)if j<2 else(0,-12)
            ax.annotate(txt,(u,v),xytext=offset,textcoords='offset points',ha='center',fontsize=7.5,color=hue)
    ax.set(xlim=(5080,7380),ylim=(13610,14625),xticks=[5300,5800,6300,6800,7300],
           yticks=[13700,13900,14100,14300,14500],xlabel='Returned weak pairs',ylabel='Recovered active pairs')
    fmt=FuncFormatter(lambda x,pos:f'{x:,.0f}')
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.legend(loc='upper left',frameon=False,handletextpad=.5,borderaxespad=.33,fontsize=7.3)
    fig.add_artist(plt.Line2D([.031,.966],[.065,.065],transform=fig.transFigure,color=GRID,lw=.8))
    fig.text(.032,.036,'Bars in A–C show nominal 95% intervals clustered by chemical group. Counts in C are net changes. The same development outcomes recur across panels.',size=7.5,color=GRAY)
    output={}
    for ext,extra in [('pdf',{'CreationDate':None,'ModDate':None}),('svg',{'Date':None})]:
        path=folder/(STEM+'.'+ext)
        fig.savefig(path,metadata=dict(Title=TITLE,Creator='AIGIS research',**extra))
        if ext=='svg':
            lines=path.read_text(encoding='utf8').splitlines()
            path.write_bytes(('\n'.join(line.rstrip() for line in lines)+'\n').encode('utf8'))
        output[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    plt.close(fig)
    (folder/'manifest.json').write_text(json.dumps(dict(inputs=pins,outputs=output,
                  renderer=mpl.__version__,generator=digest(Path(__file__))),indent=2,sort_keys=True)+'\n',encoding='utf8',newline='\n')


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('output',type=Path)
    result=ap.parse_args().output
    result.mkdir(exist_ok=True,parents=True)
    draw(result)
