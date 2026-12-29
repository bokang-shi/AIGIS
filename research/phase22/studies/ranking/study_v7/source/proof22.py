"""Trace every supporting retrospective comparison back to its external assay records."""
from ruling22 import *
from scipy.stats import binomtest
PROFILE='e87faab2d88c1b4eca7fc1d6cb616ce165332d02e8b36cec5b29cc7003b3dbd3'
def dated():
    q=read(check(EARLY/'completion/episodes.npz',EPISODES),'alias','i','t','y','eligible','representative')
    z=read(check(EARLY/'direction/direction18.npz',PROFILE),'assay_lig','assay_doc','assay_t','assay_y','assay_e','assay_source','assay_px','assay_year','eligible')
    c=read(check(EARLY/'series/series_wide.npz',WIDE),'broad_index','temporal_keep','identity_group')
    use=c['temporal_keep']&z['eligible'][z['assay_t']]
    rows=np.flatnonzero(use)
    t=z['assay_t'][rows];a=z['assay_y'][rows]
    ligand=np.searchsorted(c['broad_index'],z['assay_lig'][rows])
    eq(c['broad_index'][ligand],z['assay_lig'][rows])
    identity=c['identity_group'][ligand]
    key=identity.astype('i8')*P+t
    order=np.lexsort((ligand,z['assay_doc'][rows],z['assay_year'][rows],key))
    starts=np.r_[0,np.flatnonzero(np.diff(key[order]))+1]
    select=order[starts[np.minimum.reduceat(a[order],starts)==np.maximum.reduceat(a[order],starts)]]
    eq(identity[select],q['alias'][q['i']]);eq(t[select],q['eligible'][q['t']]);eq(a[select],(q['y']>0).astype('i1'))
    return NS(i=q['i'],label=q['y'],target=t[select],entry=rows[select],ligand=ligand[select],representative=q['representative'],
       **{k:z['assay_'+k][rows[select]]for k in ('doc','year','e','source','px')})
def paired_donors(x,a,b):
    u,v=[np.flatnonzero(x.target==t)for t in (a,b)]
    matched,first,second=np.intersect1d(x.i[u],x.i[v],return_indices=True)
    left,right=u[first],v[second]
    assert np.array_equal(x.i[left],x.i[right])
    return left,right
def describe(x,left,right,shell,external):
    y=x.label[left];z=x.label[right]
    w=(y>0)&(z<0);l=(y<0)&(z>0)
    same_lig=x.ligand[left]==x.ligand[right]
    same_doc=x.doc[left]==x.doc[right];same_source=x.source[left]==x.source[right];same_endpoint=x.e[left]==x.e[right]
    both=same_doc&same_endpoint&same_source
    paired=both&np.isfinite(x.px[left])&np.isfinite(x.px[right])
    def stat(c):
        n=int((c&(w|l)).sum());up=int((c&w).sum())
        return dict(shared=int(c.sum()),wins=up,losses=n-up,sign_two_sided=float(binomtest(up,n,.5).pvalue)if n else None)
    result=dict(ligands=len(left),series=len(np.unique(shell)),rows=stat(np.ones(len(left),bool)),
        equal_input=stat(same_lig),same_document=stat(same_doc),same_endpoint=stat(same_endpoint),
        same_report_endpoint_source=stat(both),matched_quantitative=stat(paired),
        different_document=stat(~same_doc),exact_labels=stat(paired&same_lig),without_query_identity=stat(external))
    for field,clusters in [('receptor_literature',x.doc[left]),('incumbent_literature',x.doc[right]),('parent_scaffold',shell)]:
        tag,code,count=np.unique(clusters[w|l],return_inverse=True,return_counts=True)
        up=np.bincount(code.ravel(),weights=w[w|l].astype(float))
        wn=int((up>0).sum());lost=int((up==0).sum())
        margin=up*2-count
        best=np.argmax(margin) if len(tag) else None
        result[field]=dict(discordant_units=len(tag),units_with_win=wn,units_without_win=lost,
                             omit_largest_margin=dict(wins=int(w.sum()-up[best]),losses=int(l.sum()-count[best]+up[best])) if best is not None else {})
    return result
def main():
    cards=file(OUT/'certification/served.json')
    a=read(check(OUT/'certification/served.npz',cards['forecasts']))
    x=dated();z=episodes();p=packet()[0]
    served=a['disjoint_joint__orders'];base=starts()['joint'][:N]
    affected=np.flatnonzero(a['disjoint_joint__changed']);assert len(affected)>0
    pairs=np.column_stack((served[affected,0],base[affected,0]))
    keys,count=np.unique(pairs,axis=0,return_counts=True)
    pairset={};payload={}
    for j,(a,b)in enumerate(keys):
        i,u=paired_donors(x,a,b)
        name=f't{a}_vs_t{b}'
        row=x.i[i];shell=p['murcko'][x.representative[row]]
        one=dict(changes=int(count[j]))
        for tag in ('inclusive','archival','disjoint','series'):
            keep=~z[tag][row]
            one[tag]=describe(x,i[keep],u[keep],shell[keep],~z['disjoint'][row[keep]])
        pairset[name]=one
        payload[name+'_indeces']=np.column_stack((x.entry[i],x.entry[u]))
        payload[name+'_identity']=row
    out=OUT/'certification'
    npz(out/'donors.npz',**payload)
    report(out/'donors.json',dict(input=PROFILE,archive=EPISODES,eligible=sha(FOLDER/'eligibility.json'),
                   forecasts=cards['forecasts'],script=sha(Path(__file__)),rows=sha(out/'donors.npz'),comparisons=pairset))
    for name,v in pairset.items():
        print(name,v['changes'],v['disjoint']['rows'],v['disjoint']['same_report_endpoint_source'])
if __name__=='__main__':main()
