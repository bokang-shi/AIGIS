"""Raw-query baseline for the retrospective historical receptor task."""
from pathlib import Path
import json,re
import numpy as np
from scipy.special import log_softmax
import lightgbm as lgb
from carrier20 import Carriers,c,check,sha,need,BANK,ARCHIVE,chemistry
from carrier_features20 import ARMS,features,historical

NAMES=('reports','presence','assigned','permuted')
COLUMNS=('first_exposure','first_positive','nearest_margin','excess_margin',
         'reports','presence','assigned','permuted',
         'conditional_presence','conditional_assigned','conditional_permuted',
         'mixture','shuffled_mixture')
HERE=Path(__file__).resolve().parent

class CarrierScores:
    """Load only signed text models, never the reviewed rankings."""
    def __init__(self,package,pin,threads=1):
        self.threads=threads
        p=Path(package)
        setup=json.loads(check(p/'model.json',pin).read_text())
        need(set(setup['fits'])==set(NAMES) and setup['bank']==BANK and setup['role']==0,
             'Unsupported training campaign')
        for key in ('carrier20','carrier_features20','carrier_live20'):
            check(HERE/(key+'.py'),setup['source'][key],lf=True)
        self.eligible=np.asarray(setup['eligible'],'i2')
        need(self.eligible.shape==(2117,)and (np.diff(self.eligible)>0).all(),'Bad target axis')
        self.fit={}
        for mode in NAMES:
            m=setup['fits'][mode]
            self.fit[mode]={}
            for field in ['list','sign']:
                src=check(p/mode/(field+'.txt'),m[field])
                self.fit[mode][field]=lgb.Booster(model_file=str(src))
        self.provenance=setup
    def logits(self,x):
        need(x.dtype==np.float16 and x.shape[1:]==(2117,12,11),'Bad audit block')
        z={}
        for mode in ARMS:
            f=features(x,mode).reshape(len(x)*2117,-1)
            for field,model in self.fit[mode].items():
                need(f.shape[1]==model.num_feature(),'Model layout mismatch')
                z[mode+'_'+field]=model.predict(f,raw_score=True,num_threads=self.threads).reshape(len(x),2117)
            del f
        need(all(np.isfinite(v).all()for v in z.values()),'Invalid likelihood')
        return z

    @staticmethod
    def decide(x,z):
        result=historical(x)
        result.update({k:z[k+'_list']for k in NAMES})
        report=log_softmax(z['reports_list'],axis=1)
        for mode in NAMES[1:]:
            # Evidence of reporting is held fixed. Condition on the recorded
            # sign only. Absence of a measurement is never a sign label.
            result['conditional_'+mode]=report-np.logaddexp(0.,-z[mode+'_sign'])
        for name,mode in (('mixture','assigned'),('shuffled_mixture','permuted')):
            a=log_softmax(z[mode+'_list'],axis=1)
            b=log_softmax(result['conditional_'+mode],axis=1)
            result[name]=np.logaddexp(a,b)-np.log(2.)
        need(tuple(result)==COLUMNS,'Unexpected model variants')
        return result

    def issue(self,x,top=10):
        need(isinstance(top,int) and 1<=top<=2117,'Bad target budget')
        a=self.logits(x)
        score=self.decide(x,a)
        # Ties break in ascending original receptor order.
        order={k:self.eligible[np.argsort(-v,axis=1,kind='stable')[:,:top]]for k,v in score.items()}
        return order,a

class Predictor:
    """Fresh chemistry requires explicit authorization against donor aliases.

    The guard is a boolean per input from the registered alias checker. A
    molecule without clearance is refused. The exact primary fingerprint
    exclusion is checked again here. This is the retrospective role-zero model.
    """
    def __init__(self,package,pin,threads=1,root=None):
        self.carrier=Carriers(threads,root)
        self.scorer=CarrierScores(package,pin,threads)
        c.eq(self.carrier.eligible,self.scorer.eligible)
        self.eligible=self.carrier.eligible

    def predict(self,smiles,clear,*,top=10,chunk=32):
        return self.score(chemistry(smiles),clear,top=top,chunk=chunk)
    def score(self,fp,clear,*,top=10,chunk=32):
        need(isinstance(chunk,int)and 1<=chunk<=128 and len(fp)>0,'Bad batch size')
        need(self.carrier.permitted(fp,clear).all(),'Uncleared identity')
        orders=[];logits=[]
        for start in range(0,len(fp),chunk):
            sl=slice(start,start+chunk)
            block=self.carrier.scan(fp[sl],clear[sl])
            rank,z=self.scorer.issue(block,top)
            orders.append(rank);logits.append(z)
        join=lambda items:{k:np.concatenate([v[k]for v in items])for k in items[0]}
        return join(orders),join(logits)

