"""Post-fit prediction on the full target axis, then read blind indexed probes."""
from tetrad_net22 import FourWay,torch
from tetrad_data22 import sha,digest,np,os,Path,log,record,atomic,json
PACK='b5e1e08c5644c21125402e85739d178590a2d63880206d7dc9493fce9c675aa1'
LIST='8932cdf8959ec6d631919d26e0b041e67d763bb18f9d11604d0bbb2389c8a702'
def questions(b):
    p=Path(os.environ['XXII'])/'inputs/ranking/unsigned.npz'
    assert sha(p)==PACK
    with np.load(p,allow_pickle=False)as z:
        assert z.files==['gaps']
        keys=z['gaps'].astype('i8').cumsum()
    assert digest(keys)==LIST and len(keys)==31224 and np.all(np.diff(keys)>0)
    row,t=np.divmod(keys,2637)
    q=np.searchsorted(b.addresses,row);col=np.searchsorted(b.axis,t)
    np.testing.assert_array_equal(b.addresses[q],row)
    np.testing.assert_array_equal(b.axis[col],t)
    return q,col
@torch.inference_mode()
def forecast(net,b,features):
    # Compute each full axis before any probe is read. Indexed values are
    # gathered from this tensor, with no effect on the scored ranking.
    references={};order=[];archive=[]
    receptor=net.receptor(features)
    blocks=[]
    for i in range(0,len(b.addresses),512):
        v=net.rank(net.ligand(b.query[i:i+512]),receptor)
        assert v.isfinite().all()
        report,pos,sign,px=v.unbind(2)
        joint=report.sigmoid()*sign.sigmoid()
        norm=report.sigmoid()*(.62*sign+.56*px).sigmoid()
        keys=torch.stack([pos,report,joint,.56*pos.sigmoid()+.44*joint,.53*pos.sigmoid()+.47*norm],1)
        ids=torch.argsort(keys,dim=2,descending=True,stable=True)[:,:,:10]
        order.append(ids.cpu().numpy())
        ref=b.controls[i:i+len(v)]
        archive.append(v.gather(1,ref[:,:,None].expand(-1,-1,4)).half().cpu().numpy())
        blocks.append(v)
    tables=torch.cat(blocks)
    q,t=questions(b)
    idx=torch.as_tensor(q,device=tables.device),torch.as_tensor(t,device=tables.device)
    actual=tables[idx].cpu().numpy()
    payload=dict(q=b.addresses,axis=b.axis,orders=b.axis[np.concatenate(order)],
        values=actual,probes=np.concatenate(archive))
    assert np.isfinite(payload['probes']).all() and np.isfinite(actual).all()
    return payload
def evaluate(b,folder,receipts,device):
    assert json.loads((folder/'training.json').read_bytes())['seals']==receipts
    factors={}
    for name,seal in receipts.items():
        p=folder/name/'sealed.json'
        assert sha(p)==seal
        note=json.loads(p.read_bytes())
        cfg=note['protocol']['fit']
        assert name==cfg['name']and cfg['epochs']==len(note['history'])
        w=p.parent/'best.pt'
        assert sha(w)==note['model']
        state=torch.load(w,map_location='cpu',weights_only=True)
        net=FourWay(b.prior.clone(),**cfg['net']).to(device)
        net.load_state_dict(state['model'],strict=True);net.eval()
        features=state['receptors'].to(device)
        assert digest(state['receptors'].numpy())==note['protocol']['receptors']['content']
        out=forecast(net,b,features)
        result=p.parent/'final.npz'
        atomic(result,lambda f:np.savez_compressed(f,**out))
        meta=dict(checkpoint=seal,query_keys=LIST,compact=PACK,script=sha(Path(__file__)),
             heads=['positive','report','joint','mixed','strength'],network=note['model'],
             outputs=sha(result),forecasts={k:digest(v)for k,v in out.items()},dtype='float32')
        final=p.parent/'forecast.json'
        record(final,meta);factors[name]=sha(final)
        log('issued',name,sha(result),sha(final),result.stat().st_size)
        del state,net,out
    record(folder/'complete.json',dict(sealed=receipts,outputs=factors,release=os.environ['REL']))
