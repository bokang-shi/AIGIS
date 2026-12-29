"""Render a comparative plate from the published tables only."""
from pathlib import Path
import hashlib,json,csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

BASE=Path(__file__).resolve().parent
DIR=BASE.parents[2]/'evidence/biology/modes'
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else BASE
OUT.mkdir(parents=True,exist_ok=True)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def load(key):
    stamp=json.loads((DIR/'verified.json').read_text())['tables'][key]
    path=DIR/(key+'.tsv')
    assert digest(path)==stamp['sha256']
    with path.open(encoding='utf-8') as stream:
        v=list(csv.DictReader(stream,delimiter='\t'))
    assert len(v)==stamp['rows']
    return [r for r in v if r['policy']=='maximum']
def item(data,**keys):
    r,=[r for r in data if all(r[k]==str(s)for k,s in keys.items())]
    return r
v=load('components'); p=load('paired'); c=load('cost')
green='#00664C'; blue='#136999';amber='#AA520F';dark='#123A31';minor='#3E5D5B';grid='#D1DEDA'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'text.color':dark,
 'axes.labelcolor':dark,'xtick.color':minor,'ytick.color':minor,'pdf.fonttype':42,
 'svg.fonttype':'none','svg.hashsalt':'paired-mode-22','axes.linewidth':.5})
f=plt.figure(figsize=(184/25.4,142/25.4))
def panel(rect,letter,label,orient='x',offset=-.045):
    ax=f.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=3,labelsize=7.4)
    ax.set_axisbelow(True)
    ax.grid(axis=orient,color=grid,lw=.55)
    f.text(rect[0]+offset,rect[1]+rect[3]+.046,letter,color=green,size=11,weight='bold')
    f.text(rect[0]+offset+.032,rect[1]+rect[3]+.046,label,size=8.8,weight='bold')
    return ax
ax=panel([.209,.617,.267,.289],'A','Joint advantage at ten',offset=-.184)
bands=[('all','All positives'),('low_similarity','Below .50'),('moderate_similarity','.50 to <.70'),
 ('high_similarity','.70 or above'),('mixed','Both signs'),('two_to_four','2–4 actives'),('five_plus','5+ actives')]
for i,(k,lab) in enumerate(bands):
    r=item(p,scope=k,k=10,metric='ap');x,a,b=[float(r[j])for j in ('delta','lo','hi')]
    color=green if i in (0,1)else blue
    ax.plot([a,b],[i,i],lw=1.4,c=color,solid_capstyle='round')
    ax.scatter(x,i,s=20,color=color,zorder=3)
ax.set(yticks=range(7),yticklabels=[q[1]for q in bands],ylim=(6.6,-.6),xlim=(-.014,.159),xticks=[0,.05,.10,.15],xlabel='Change in MAP@10')
ax.axvline(0,color=minor,lw=.8)
ax=panel([.604,.617,.36,.289],'B','Credit by target membership','y',-.081)
ks=np.arange(1,11)
def column(name):
    return np.array([float(item(v,k=k,scope='all')[name])for k in ks])
extra=column('exchange');shared=column('shared')
assert np.allclose(column('ap'),extra+shared,rtol=0,atol=1.e-12)
ax.bar(ks,extra,width=.73,color=green,label='One list only')
ax.bar(ks,shared,width=.73,bottom=extra,color=blue,label='Both lists')
ax.set(xlim=(.4,10.6),ylim=(0,.068),yticks=[0,.02,.04,.06],xticks=ks,xlabel='Target budget K')
ax.legend(ncol=2,frameon=False,loc='upper right',fontsize=7.1,handlelength=1.,columnspacing=.9,borderaxespad=.12)
ax=panel([.111,.118,.363,.29],'C','Additional measured returns','y',-.086)
active=column('active');weak=column('weak')
ax.plot(ks,active,'o-',color=green,lw=1.65,ms=3.6,label='Active')
ax.plot(ks,weak,'s--',color=amber,lw=1.45,ms=3.5,label='Weak')
ax.set(xlim=(.7,11.85),ylim=(0,1160),xticks=ks,yticks=[0,250,500,750,1000],xlabel='Target budget K')
for z,col in [(active,green),(weak,amber)]:ax.text(10.26,z[-1],str(int(z[-1])),color=col,va='center',size=7.5,weight='bold')
ax.legend(loc='lower right',ncol=2,borderaxespad=.1,frameon=False,fontsize=7.2,handlelength=1.5)
ax=panel([.604,.118,.36,.29],'D','Cost of additional weak returns','y',-.081)
for row in c:
    if row['scope']!='all' or row['k']!='10':continue
    t,a,b,d=[float(row[k])for k in ('penalty','lo','hi','net')]
    assert abs(d-(active[-1]-t*weak[-1]))<1.e-8
    ax.vlines(t,a,b,color=blue,lw=1.55);ax.scatter(t,d,color=blue,s=23,zorder=3)
ax.axhline(0,color=minor,lw=.8)
ax.set(xlim=(-.16,2.15),ylim=(-1330,1200),xticks=[0,.25,.5,1,2],xticklabels=['0','.25','.5','1','2'],
       yticks=[-1000,-500,0,500,1000],xlabel='Penalty per weak pair at ten')
for suf,meta in [('pdf',{'CreationDate':None,'ModDate':None}),('svg',{'Date':None})]:
    f.savefig(OUT/('Joint_prediction_tradeoffs.'+suf),metadata=meta)
svg=OUT/'Joint_prediction_tradeoffs.svg'
svg.write_text('\n'.join(x.rstrip()for x in svg.read_text(encoding='utf8').splitlines())+'\n',encoding='utf8',newline='\n')
plt.close(f)
print('Verified five policy pairs and both accounting identities.')
