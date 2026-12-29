"""Seven aligned rows and degree-preserving diagnostics from the public kinase tables."""
from pathlib import Path
import json,csv,hashlib,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

BASE=Path(__file__).resolve().parent
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else BASE
OUT.mkdir(parents=True,exist_ok=True)
SRC=BASE.parents[2]/'evidence/kinase/family_check'
receipt=json.loads((SRC/'receipt.json').read_text())
def table(key):
    path=SRC/(key+'.tsv')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['tables'][path.name]['export']
    with path.open(encoding='utf-8')as f:
        return {(r['study'],r['method']):r for r in csv.DictReader(f,delimiter='\t')}
raw=table('scores')
controls=table('controls')
order=['pkis1','pkis2','hotspot','kirhub','gao','hms']
names=['PKIS1','PKIS2','Hotspot','KirHub','Gao','HMS','Equal mean']
def series(model,source=raw):
    a=np.array([float(source[s,model]['map10'])for s in order+['equal_study']])
    assert abs(a[-1]-a[:-1].mean())<1.e-10
    return a
def omit(x):
    a=x[:-1]
    return (a.sum()-a)/(len(a)-1)
methods=['ppb3_mean','ppb4_max','tournament','family_12','split_support','coupled_full','tight']
data={k:series(k) for k in methods}
n=np.array([int(raw[s,'family_12']['with_hits'])for s in order])
assert n.sum()==744
comparison=[]
for model in ['family_12','split_support','coupled_full']:
    for ref in ['tournament','ppb3_mean','ppb4_max','tight']:
        diff=data[model]-data[ref];reduced=omit(diff)
        comparison.append(dict(method=model,reference=ref,lead_count=int((diff[:-1]>0).sum()),
           gain=float(diff[-1]),no_gao=float(reduced[4]),omission_min=float(reduced.min()),
           omission_max=float(reduced.max()),positive_weighted=float(n@diff[:-1]/n.sum())))
for kind in ['global','degree']:
    draws=np.array([series(kind+'_'+str(i).zfill(3),controls)for i in range(255)])
    if kind=='degree':matched=draws
    tail=(draws>=data['family_12']).sum(0)
    print(kind,tail.tolist())
    assert (tail[0],tail[-1])==((4,2)if kind=='degree'else(1,0))
stats=dict(comparisons=comparison,studies=order,positive=n.tolist(),
           family_equal_control_exceedances=(matched>=data['family_12']).sum(0).tolist())
(OUT/'sensitivity.json').write_text(json.dumps(stats,indent=2,sort_keys=True)+'\n',encoding='utf-8',newline='\n')
charcoal='#213638';green='#046448';jade='#12937B';sage='#597877';grey='#D4E0DE';umber='#AC541A'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'text.color':charcoal,
 'axes.labelcolor':charcoal,'xtick.color':charcoal,'ytick.color':charcoal,'pdf.fonttype':42,
 'svg.fonttype':'none','svg.hashsalt':'aigis-family-v1','axes.linewidth':.5})
fig=plt.figure(figsize=(184/25.4,139/25.4))
def axis(x,y,w,h,t,label,off):
    ax=fig.add_axes([x,y,w,h])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=4,labelsize=7.6)
    ax.grid(axis='x',lw=.5,c=grey)
    fig.text(x-off,y+h+.037,t,fontsize=11,weight='bold',color=green)
    fig.text(x-off+.033,y+h+.037,label,fontsize=8.8,weight='bold')
    return ax
def guide(ax):
    ax.axhspan(5.54,6.46,color='#E5F4EC',zorder=-4)
    ax.axhline(5.5,color=grey,lw=.65)
    ax.set(yticks=np.arange(7),ylim=(6.53,-.53))
y=np.arange(7)

a=axis(.168,.62,.34,.291,'A','Screen performance',.147)
guide(a)
traces=[('PPB3',charcoal,'^','ppb3_mean'),('PPB4',umber,'x','ppb4_max'),('Full sum',green,'o','coupled_full')]
for label,c,m,z in traces:
    a.scatter(data[z],y+{'PPB3':-.18,'PPB4':0,'Full sum':.18}[label],c=c,marker=m,s=18.5,lw=.95)
a.set(yticklabels=[label+'  '+str(value) for label,value in zip(names,n)]+['Equal mean'],xticks=[0,.2,.4,.6],
      xlabel='MAP@10',xlim=(-.018,.62))
b=axis(.615,.62,.354,.291,'B','Improvement over tournament',.051)
guide(b)
for label,c,m,z in [('Split',sage,'s','split_support'),('Full sum',green,'o','coupled_full')]:
    values=data[z]-data['tournament']
    b.scatter(values,y+(.15 if z=='coupled_full'else -.15),color=c,marker=m,s=22)
b.axvline(0,c=charcoal,lw=.7)
b.set(yticklabels=[],xticks=[0,.01,.02,.03],xlabel='Change in MAP@10',xlim=(-.0015,.031))
for ix,items in [(.135,[(v[0],v[1],v[2])for v in traces]),(.616,[('Split',sage,'s'),('Full sum',green,'o')])]:
    fig.legend(handles=[Line2D([0],[0],color=c,marker=m,label=s,linestyle='',ms=5)for s,c,m in items],
            loc='upper left',bbox_to_anchor=(ix,.528),fontsize=7.4,ncol=3,handlelength=.75,
            columnspacing=1.15,handletextpad=.46,frameon=False)
for k,t,h,idx in [(0,'C','Family links on PKIS1',.168),(6,'D','Family links across six studies',.615)]:
    a=axis(idx,.107,.34 if k==0 else .354,.287,t,h,.147 if k==0 else .051)
    val=matched[:,k]
    aligned=data['family_12'][k]
    bins=np.linspace(min(val.min(),aligned),max(val.max(),aligned),20)
    heights,_,_=a.hist(val,bins=bins,color='#8BC5B5',edgecolor='white',lw=.7)
    a.axvline(aligned,ymax=.765,lw=1.7,c=green)
    a.axvline(data['tournament'][k],ymax=.765,lw=1.25,ls='--',c=charcoal)
    a.set(xlabel='MAP@10 under reassignment',ylim=(0,heights.max()*1.41))
    a.text(.04,.90,'Original families',color=green,weight='bold',fontsize=7.15,transform=a.transAxes)
    a.text(.04,.805,'Tournament',color=charcoal,fontsize=7.15,transform=a.transAxes)
    a.text(.96,.90,str(sum(val>=aligned))+' / 255 at or above',color=green,ha='right',fontsize=7.15,transform=a.transAxes)
    if k==0:a.set_ylabel('Reassignments')
    else:a.set_xticks([.292,.294,.296,.298])
for suffix,metadata in [('pdf',{'CreationDate':None,'ModDate':None}),('svg',{'Date':None})]:
    fig.savefig(OUT/('Kinase_families.'+suffix),metadata=metadata)
plt.close(fig)
svg=OUT/'Kinase_families.svg'
svg.write_text('\n'.join(s.rstrip()for s in svg.read_text(encoding='utf8').splitlines())+'\n',encoding='utf8',newline='\n')
