"""Read paired analogues and expose compact, transferable decision features."""
from matched_ligand22 import *
def baseline(scope):
    p=OUT/'certification/companions.npz'
    data=read(check(p,file(p.with_suffix('.json'))['predictions']),scope+'_ind_combined__together',
          scope+'_joint_endorsement__together')
    return {k:list(data.values())[j]for j,k in enumerate(('ind','joint'))}
def windows(scope):
    path=BOX/scope
    spec=file(path/'index.json')
    assert spec['source']==sha(HERE/'matched_ligand22.py')and spec['scope']==scope
    for k,ver in spec['blocks'].items():
        yield read(check(path/k,ver)),spec['columns']
def align(scope,src,ids):
    assert len(ids)==len(src)==N
    addr=ids.astype('i8')+np.arange(N)[:,None]*P
    valid=ids>=0
    unique,back=np.unique(addr[valid],return_inverse=True)
    profile=None
    for part,names in windows(scope):
        q,lead,t,values=[part[k]for k in ('sample','leader','receiver','features')]
        rows=np.flatnonzero(src[q,0]==lead)
        address=t[rows].astype('i8')+q[rows]*P
        j=np.searchsorted(unique,address).clip(max=len(unique)-1)
        ix=unique[j]==address
        if profile is None:profile=np.zeros((len(unique),len(names)),'f2')
        location=j[ix]
        assert not np.any(profile[location,0])
        profile[location]=values[rows[ix]]
    card=np.zeros((*valid.shape,len(names)),'f2')
    card[valid]=profile[back.ravel()]
    return {k:card[:,:,j].astype('f')for j,k in enumerate(names)}
def observed(v):
    n=v['observations']
    win=v['wins'];loss=v['losses']
    local,study,near= [v[k+'_preference']for k in ('local','paper','near')]
    assay=v['local_potency'];report=v['local_coverage']
    weighted=.4*v['average_moment']+.4*v['local_moment']+.2*v['near_moment']
    return NS(n=n,games=win+loss,win=win,loss=loss,prior=v['sign_shift'],docs=v['papers'],
       potency=assay,local=local,paper=study,near=near,coverage=report,
       first=v['closest_win'],against=v['closest_loss'],both=v['both'],
       support=v['local_power'],quality=v['local_matched'],peak=v['closest'],fit=weighted,
       chemical=weighted+.4*(v['closest_win']-v['closest_loss'])+.4*np.tanh(assay),
       mean=.4*local+.3*study+.3*near,relative=local-v['sign_shift'],variation=assay-v['quantitative_shift'])
def sample():
    p=baseline('disjoint')
    z=read(OUT/'certification/locations.npz')
    q=z['q'];t=z['t'];key='joint'
    src=p[key];menu=np.column_stack([src[:,1:],p['ind'][:,1:]])
    edges=observed(align('disjoint',src,menu))
    claims=file(OUT/'certification/locations.json')['targets'][key]['restore']
    print('medians in leaders with single correct alternative')
    for row in claims[:20]:
        anchor=row['wrong'];dst=row['target']
        subject=q[(z['counts']==1)&(t==dst)&(src[q,0]==anchor)]
        r,c=np.nonzero(menu[subject,:9]==dst)
        if not len(r):continue
        print(dst,anchor,len(r),*[round(float(np.median(getattr(edges,k)[subject[r],c])),2)for k in
           ('n','games','win','loss','prior','peak','first','against','local','paper','near','potency','coverage','support')])
if __name__=='__main__':sample()
