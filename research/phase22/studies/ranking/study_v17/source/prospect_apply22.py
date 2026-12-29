"""Final 2023 diagnostic and 18,323 historical-development predictions.

The model scores all 2,117 receptors before any experimental address is
read. The compact output preserves full-axis nominee orders, both fixed
ten-target lists and unsigned assay requests for independent evaluation.
"""
from prospect_load22 import *
from prospect_model22 import Forecast
from prior_full22 import INPUT,IDS
from tetrad_apply22 import PACK,LIST
def scores(x):
    report,active,response,dose,rank=x.unbind(2)
    p=active.sigmoid()
    joint=report.sigmoid()*response.sigmoid()
    blended=.5*(p+joint)
    drug=report.sigmoid()*(.69*response+.54*dose).sigmoid()
    normalized=blended/blended.sum(1,keepdim=True).clamp(min=.0001)
    return dict(active=active,tested=report,measured=joint,likelihood=blended,dose=drug,order=rank,
         combined=.55*normalized+.45*torch.softmax(rank,1),
         approved=.65*normalized+.35*torch.softmax(rank/.62,1))
def predict(b,model,profile):
    material=model.targets(profile,b.annual)
    outputs=[]
    for j in range(0,b.n,448):
        s=slice(j,j+448)
        entries=model(b.fingerprints[s],b.local[s],b.features[s],material)
        assert entries.isfinite().all()
        outputs.append(entries)
    all_=torch.cat(outputs)
    return all_
def order(tensor,n=12):
    # Stable target-axis ordering resolves exact ties.
    return torch.argsort(tensor,dim=1,descending=True,stable=True)[:,:n]
def validation(model,m,profile):
    b=m.groups[END]
    target=torch.repeat_interleave(torch.arange(b.n,device=profile.device),b.degree)
    yes=torch.zeros((b.n,S),device=profile.device)
    no=yes.clone()
    yes[target,b.t]=b.y
    no[target,b.t]=1.-b.y
    positive=yes.sum(1)
    covered=positive>0
    rank=torch.arange(1,11,device=profile.device)
    values={}
    for k,f in scores(predict(b,model,profile)).items():
        top=order(f,10)
        truth=yes.gather(1,top)
        metric=((truth*truth.cumsum(1))/rank).sum(1)/positive.clamp(min=1.)
        values[k]=dict(active=int(truth.sum()),weak=int(no.gather(1,top).sum()),a1=int(truth[:,0].sum()),
              map10=float(metric[covered].mean()),hit10=float((truth[covered].sum(1)>0).float().mean()),
              recall10=float((truth[covered].sum(1)/positive[covered]).mean()))
    return dict(year=END,queries=b.n,positive=int(covered.sum()),measured=len(b.y),values=values)
def requests(m):
    src=Path(os.environ['XXII'])/'inputs/ranking'
    eq=np.testing.assert_array_equal
    held=data(src/'lists.npz',INPUT,['q','axis','target'])
    eq(held['q'],m.q);eq(held['axis'],m.axis)
    assert digest(held['target'])==IDS
    candidates=np.searchsorted(m.axis,held['target'])
    eq(m.axis[candidates],held['target'])
    gaps=data(src/'unsigned.npz',PACK,['gaps'])
    keys=gaps['gaps'].astype('i8').cumsum()
    assert digest(keys)==LIST and len(keys)==31224
    row,col=np.divmod(keys,A)
    i=np.searchsorted(m.q,row);t=np.searchsorted(m.axis,col)
    eq(m.q[i],row);eq(m.axis[t],col)
    return candidates,i,t
@torch.inference_mode()
def apply(m,device,root,seal):
    check=root/'sealed.json';assert sha(check)==seal
    card=json.loads(check.read_bytes());cfg=card['conditions']['model']
    source=root/'network.pt';assert sha(source)==card['weights']
    status=root/'forecast.json';result=root/'final.npz'
    if status.is_file():
        old=json.loads(status.read_bytes())
        assert old['model']==seal and sha(result)==old['archive']
        return sha(status)
    state=torch.load(source,map_location='cpu',weights_only=True)
    model=Forecast(**cfg['net']).to(device)
    model.load_state_dict(state['network'],strict=True);model.eval()
    assert digest(state['profile'].numpy())==card['conditions']['receptors']['source']
    profile=state['profile'].to(device)
    validation_report=validation(model,m,profile)if cfg['last']<END else None
    b=m.groups[FUTURE]
    assert len(m.q)==b.n==18323 and not hasattr(b,'y')
    raw=predict(b,model,profile)
    assert raw.shape==(len(m.q),S,5)
    heads=scores(raw)
    ordered=torch.stack([order(s,10)for s in heads.values()],1)
    favorite=order(heads['combined'],24)
    provenance=dict(scored=digest(raw.cpu().numpy()),nominees=digest(ordered.int().cpu().numpy()),
                    device=torch.cuda.get_device_name(),model=seal)
    record(root/'issued.json',provenance)
    lists,i,t=requests(m)
    idx=torch.as_tensor(lists,device=device)
    row=torch.arange(len(m.q),device=device)
    packet=dict(q=m.q,axis=m.axis,order=m.axis[ordered.cpu().numpy()],shortlist=m.axis[favorite.cpu().numpy()],
             nominees=raw[row[:,None],favorite].half().cpu().numpy(),
             controls=raw[row[:,None,None],idx].half().cpu().numpy(),assays=raw[i,t].cpu().numpy())
    assert np.isfinite(packet['assays']).all() and np.isfinite(packet['nominees']).all()
    atomic(result,lambda f:np.savez_compressed(f,**packet))
    record(status,dict(source=sha(Path(__file__)),model=seal,issued=provenance,inputs=INPUT,assay=PACK,
                      heads=list(heads),archive=sha(result),controls=IDS,addresses=LIST,diagnostics=validation_report,
                      tables={k:digest(v)for k,v in packet.items()}))
    log('issued',cfg['name'],sha(status),result.stat().st_size)
    return sha(status)
