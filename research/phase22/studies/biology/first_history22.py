"""Can a second, previously issued ranking corroborate an expert challenge?"""
import sys
from pathlib import Path
import numpy as np
from direct_replay22 import h, HERE, sha
from early_issue22 import BANK, PACK, ROOT
from first_issue22 import baseline, PRINCIPAL, ANCHOR
SCORE={'ind':'4bec8fbcc9f7be37bcae13c265d217273df6b364a968bf5d59914428e9ce371f',
       'joint':'21fee4bf53922df5e5cd316cc6ef521ce1fe18a1bdcc8e4b542012d77b42799a'}


def issue(root,origin):
    sealed=h.file(origin/'sealed.json')
    assert sealed['labels'] is False and sealed['prior']==ANCHOR
    assert sha(HERE/'first_issue22.py')==sealed['operator']
    root.mkdir(exist_ok=False,parents=True)
    receipts={}
    witnesses={}
    for unit,r in sealed['forecasts'].items():
        mode=r['mode']
        ticket=h.read(h.check(origin/(unit+'.npz'),r['actions']))
        slate=baseline(mode)
        assert h.sig(slate)==r['start']
        development=h.check(h.EARLY/'bank_dev.npz',h.BANK)
        field={'ind':'rank_original','joint':'rank_full_0_0__balanced_display'}[mode]
        before=h.read(development,field)[field]
        assert h.sig(before)==SCORE[mode]
        prior=h.read(h.check(BANK/'reconstructed.npz',PACK),mode+'_xx',mode+'_lists_target')
        xx=prior[mode+'_xx']
        prefix=prior[mode+'_lists_target']
        witnesses[mode]=[h.sig(v)for v in (before,xx,prefix)]
        def evidence(x):
            agree=slate[:,:,None]==x[:,None,:]
            return np.where(agree.any(2),agree.argmax(2)+1,11)
        a,b,c=[evidence(y)for y in (before,xx,prefix)]
        def wins(x):return x<x[:,0,None]
        def close(x):return x<=2
        historic=wins(a)|wins(b)
        earlier=close(a)&close(b)
        stable=c[:,0,None]==1
        options={'historic':historic,'initial':wins(a),'xx':wins(b),
                 'consensus':wins(a)&wins(b),'endorse':earlier&historic,'stable':stable,
                 'support':stable&historic,'early':(a==1)&stable,
                 'steady':(a<=3)&(b<=3)&stable,'rescue':~stable&historic}
        i=np.arange(len(slate))
        outputs={}
        for k in (PRINCIPAL,'duo_3_070_080','vote_5_035_030','gain_3_070_080',
                  'isolated_council_2_200','isolated_opposition_3_100','isolated_margin_3_050',
                  'isolated_logodds_3_100','isolated_broad_3_100'):
            codes=ticket[k]
            for tag,rule in options.items():
                active=np.broadcast_to(rule,slate.shape)[i,codes]
                outputs[k+'_'+tag]=np.where(active,codes,0).astype('u1')
        for n in [2,3,5]:
            for density in ['light','hard']:
                votes=[]
                for model in ['opposition','logodds','margin','council','residual','broad']:
                    step='050'if density=='light'else'100'
                    pick=ticket[f'isolated_{model}_{n}_{step}']
                    votes.append(pick[:,None]==np.arange(1,11))
                votes=np.sum(votes,axis=0)
                index=votes.argmax(1)+1
                for limit in [3,5]:
                    code=np.where(votes.max(1)>=limit,index,0).astype('u1')
                    for tag in ['support','historic','stable','endorse','steady']:
                        valid=np.broadcast_to(options[tag],slate.shape)[i,code]
                        outputs[f'committee_{n}_{density}_{limit}_'+tag]=np.where(valid,code,0).astype('u1')
        outputs[PRINCIPAL]=outputs[PRINCIPAL+'_support']
        path=root/(unit+'.npz')
        h.npz(path,**outputs)
        receipts[unit]=dict(r,actions=sha(path),count=len(outputs))
        print(mode,r['setting'],len(outputs),int((outputs[PRINCIPAL]!=0).sum()),flush=True)
    h.report(root/'sealed.json',dict(sealed,forecasts=receipts,original=sha(origin/'sealed.json'),
            sensitivity=sha(__file__),historical=witnesses,
            followup='Exploratory after earlier primary test. Historical support and stable initial leader.'))


if __name__=='__main__':
    assert __debug__ and sys.argv[1].isalnum() and sys.argv[2].isalnum()
    issue(ROOT/sys.argv[1],ROOT/sys.argv[2])
