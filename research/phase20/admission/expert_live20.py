"""Read-only CPU inference over a native candidate packet and screened molecule.

Requires a pinned Wave Gallery and the calibrated upstream orders. The live
sessions open only the explicit model and feature assets, never a development
roster, answer or query cache. Caller-provided role identifiers are supported
only for engineering replication. Fresh prediction averages all four roles.
"""
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
import torch
import admit20 as c
import expert_data20 as data
import expert_model20 as net
import expert_orders20 as policy

class Session:
    def __init__(self,gallery,root,stamp,strategy):
        self.g=gallery
        self.root=Path(root)
        h=c.note(self.root/'live.json',stamp)
        if h['outcomes']or h['queries']or h['strategy']!=strategy or h['source']!=c.code(h['source']):
            raise ValueError('Incompatible implementation or input packet.')
        if sorted(h['models'])!=['0','1','2','3']:raise ValueError('Incomplete calibration')
        self.eligible=self.g.eligible
        self.names=h['names']
        self.models=h['models']
        self.cache={}
        self.picks=torch.tensor(net.columns(self.names),dtype=torch.long)
        self.inv=np.full(c.T+1,-1,'i2')
        self.inv[self.eligible]=np.arange(c.S)
        assay=gallery.exposure.astype('f2')
        assignment=gallery.reassign
        if any(c.sig(x)!=h['static'][k]for k,x in
               [('assay',assay),('placement',assignment),('eligible',self.eligible)]):
            raise ValueError('Incorrect receptor mappings or prior weights')
        self.refs=(torch.from_numpy(data.biological(self.eligible).astype('f')),
                   torch.from_numpy(assay.astype('f')),torch.from_numpy(assignment.astype('i8')))
    def checked(self,fp,clear,native,x,names,current,role):
        take=np.flatnonzero(self.g.authorize(fp,clear))
        if list(names)!=self.names:raise KeyError('expected complete native name vector')
        if native.shape!=(len(fp),72)or x.shape!=(len(fp),72,net.NATIVE)or current.shape!=(len(fp),10):
            raise ValueError('shape of upstream outputs')
        if native.dtype.kind not in 'iu' or current.dtype.kind not in 'iu':raise ValueError('integer receptor identifiers')
        if np.any((native[take]<-1)|(native[take]>=c.T)):raise ValueError('native addresses')
        if np.any((current[take]<0)|(current[take]>=c.T)):raise ValueError('ordered addresses')
        if np.any(np.diff(np.sort(current[take],axis=1),axis=1)==0):raise ValueError('duplicate upstream forecast')
        if np.any(self.inv[current[take]]<0):raise ValueError('unknown incumbent')
        compact=self.inv[native[take]]
        c.eq(compact>=0,native[take]>=0)
        if not np.isfinite(x[take]).all():raise ValueError('non-finite features')
        if role=='mean':folds=tuple(range(4))
        elif isinstance(role,(int,np.integer))and role in range(4):folds=(int(role),)
        else:raise ValueError('Fresh mean or one historical role.')
        return NS(address=take,ids=compact,folds=folds)
    def load(self,k,mode):
        key=k,mode
        if key not in self.cache:
            models=[]
            for item in self.models[str(k)][mode]:
                model=self.network(mode)
                state=torch.load(c.pin(self.root/item['file'],item['key']),map_location='cpu',weights_only=True)
                model.load_state_dict(state,strict=True)
                models.append(model.eval())
            self.cache[key]=models
        return self.cache[key]

class Expert(Session):
    def __init__(self,gallery,root,stamp):
        super().__init__(gallery,root,stamp,'expert')
    @staticmethod
    def network(mode):return net.Model(mode)
    @torch.inference_mode()
    def forecasts(self,ids,x,context,folds,mode='fused'):
        assert ids.shape==x.shape[:2]==context.shape[:2]
        valid=torch.from_numpy(ids>=0)
        slots=torch.as_tensor(ids,dtype=torch.long)
        raw=torch.from_numpy(np.ascontiguousarray(np.concatenate((x,context),axis=2),dtype='f2'))
        raw.masked_fill_(~valid[:,:,None],0.)
        if not torch.isfinite(raw).all():raise ValueError('input out of range')
        pre=net.ballots(raw,valid,self.picks).half()
        estimates=[]
        for k in folds:
            for model in self.load(k,mode):
                normalized=model.prepare(raw,valid,pre).half().float()
                y,_=model(normalized,valid,pre,slots,*self.refs)
                estimates.append(y)
        scores=torch.stack(estimates)
        out=torch.cat((scores.mean(0),scores[:,:,:,0].std(0,unbiased=False)[:,:,None]),2)
        return out.half().numpy()
    @torch.inference_mode()
    def predict(self,fp,clear,native,x,names,entry,utility,current,*,role='mean',mode='fused',
                rule=policy.Rule(),batch=24):
        if rule.scorer!='fused':raise ValueError('Single score path expected.')
        if not 1<=batch<=64:raise ValueError('batch')
        d=self.checked(fp,clear,native,x,names,current,role)
        if entry.shape!=native.shape or utility.shape!=native.shape:raise ValueError('calibrated native scores')
        out=current.copy()
        use=np.zeros(len(out),bool)
        for j in range(0,len(d.address),batch):
            sl=slice(j,j+batch)
            row=d.address[sl]
            permitted=self.g.offer(fp[row],clear[row],native=native[row],rank=False,batch=batch)
            assert permitted.use.all()
            c.eq(d.ids[sl],permitted.ids)
            values=self.forecasts(d.ids[sl],x[row],permitted.context,d.folds,mode)
            out[row]=policy.active(native[row],utility[row],entry[row],current[row],values,rule)
            use[row]=True
        c.eq(out[~use],current[~use])
        return NS(order=out,use=use)

