"""Compare fresh frozen contact networks with the same 50 historical probes."""
from extended_review22 import *
def review(names,tag):
    h=Audit();panel0=opportunities(h);p=panel0.pairs
    claims={};pins={}
    for name in names:
        if name.startswith('extended_'):
            d=issue(name[9:]);x=branch(d,'cp')
            pins[name]=dict(weights=d.weights,packet=d.capture,source=d.seal)
        else:
            x=contact(name,32)
            pins[name]=dict(weights=x.weights,packet=x.evaluation,source=x.stamp)
        ids,values=panel(x)
        eq(ids,panel0.ids);eq(x.q,panel0.q)
        claims[name]=conditional_rows(values,p)
    subsets=conditions(h,panel0.q,p)
    subsets['ex_top']=~np.isin(h.groups[p.query],[10,20,21])
    subsets['ex_top_distant']=subsets['ex_top']&subsets['novel']
    summary=report_conditionals(h,claims,p,subsets)
    for key in ('all','novel','ex_top','ex_top_distant'):
        s=summary[key];u=s['scores']['sign']
        print(key,s['ligands'],*[m+'='+str(round(u['accuracy'][m],5))for m in names])
        print('effects',*[m+'['+str(round(v['lo'],4))+','+str(round(v['hi'],4))+']'for m,v in u['delta'].items()])
    report(SCOPE/(tag+'.json'),dict(code=sha(Path(__file__)),roles=pins,reference=names[0],probe=sig(panel0.address),
          source=INDEP,evaluation=BANK,conditions=summary))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('models',nargs='+')
    a=p.parse_args();review(a.models,a.tag)
