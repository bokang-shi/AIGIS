"""Concentration and paired contrasts for the support-preservation experiment."""
from role_scores import *
from summary import concentration
def main():
    r=data();decisions=read(r)
    by=[];testing=[];effect_rows=[];balance=[];identities=[];receptors=[]
    for panel in ('offaxis','supported_late'):
        a=cohort(r,panel);b=calc(a,r.stable['reference'])
        primary={k:calc(a,r.stable[k]) for k in ('consensus','tail')}
        forecasts={k:calc(a,x) for k,x in decisions.items()}
        testing.extend(adjusted(a,forecasts,b,panel,'independent'))
        testing.extend(adjusted(a,forecasts,primary,panel,'released'))
        one=np.isin(a.loc,r.rep)
        for k,m in forecasts.items():
            method,policy,role=k
            tags=dict(panel=panel,method=method,policy=policy,role=role)
            ref=primary[policy]
            if role in ('preserve','order_only') and a.which:assert np.array_equal(m.rank,ref.rank)
            row=comparison(a,m,b);by.append({**tags,**row})
            identities.append({**tags,**brief(a,m,b,one)})
            controls={'released':ref}
            if role=='preserve':
                controls['order_only']=forecasts[method,policy,'order_only']
                if method.endswith('_diverse'):
                    for suffix in ('_center','_redundant'):
                        label=method.split('_')[0]+suffix
                        controls[label]=forecasts[label,policy,role]
                if method=='thin_diverse':controls['degree_matched_near']=forecasts['thin_near',policy,role]
            for label,x in controls.items():
                delta=comparison(a,m,x)
                effect_rows.append({**tags,'vs':label,**delta})
            for kind in ('opposed','responses'):
                values,_=compare(a,m,b,kind)
                balance.append({**tags,'kind':kind,**values})
            if policy=='consensus' and (method in TRIALS or method=='thin_redundant') and role=='preserve':
                mask_a=(m.rank<=10)&a.y;mask_b=(b.rank<=10)&a.y
                app=(m.ap-b.ap);winner=np.unique(a.t[mask_a|mask_b])
                for t in winner:
                    yes=(a.t==t)&a.y;bad=(a.t==t)&~a.y
                    if not ((m.rank!=b.rank)&(a.t==t)).any() and not a.which:continue
                    scope=np.ones(a.n,bool);scope[a.local_q[a.t==t]]=False
                    stats=brief(a,m,b,scope)
                    receptors.append({**tags,'target':a.acc[t],'actives':yes.sum(),'weak':bad.sum(),
                       'gained':(yes&(m.rank<=10)&(b.rank>10)).sum(),'lost':(yes&(m.rank>10)&(b.rank<=10)).sum(),
                       'first_a':(yes&(m.rank==1)).sum()-(yes&(b.rank==1)).sum(),
                       'first_w':(bad&(m.rank==1)).sum()-(bad&(b.rank==1)).sum(),
                       'omit_positive':stats['positive'],'omit_map':stats['delta_map10'],'omit_active':stats['delta_a']})
            if method in TRIALS and role=='preserve':
                print(panel,policy,method,round(row['map10'],6),row['delta_a'],row['delta_w'],row['delta_a1'],row['delta_w1'],
                  round(row['lo'],5),round(row['hi'],5))
    tables=dict(results=by,decisions=effect_rows,adjustment=testing,preference=balance,identity=identities,target_omission=receptors)
    for k,v in tables.items():table(DEST/(k+'.tsv'),v)
    write(DEST/'receipt.json',dict(code=sha(Path(__file__)),helpers=sha(HERE/'diversity_analysis.py'),
      inputs=sha(DEST/'predictions.json'),tables={k:sha(DEST/(k+'.tsv')) for k in tables}))
if __name__=='__main__':main()
