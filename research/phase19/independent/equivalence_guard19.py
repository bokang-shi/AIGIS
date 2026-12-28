"""Portable conservative operating options for the conditional graph scorer."""
import numpy as np
import trade19 as risk
import skeleton_guard19 as tail

PREFIX=('paired','permuted','joined')
EXCHANGE=('admitted','native')

def leader(packet,prior,candidate):
    result=candidate.copy()
    rows=np.flatnonzero(prior[:,0]!=candidate[:,0])
    if len(rows)==0:return result
    risk.require(not packet.blocked[rows].any(),'Protected identity changed')
    before,after=prior[rows,0],candidate[rows,0]
    proposals=packet.native[rows]
    def metrics(ids):
        match=proposals==ids[:,None]
        risk.require(np.all(match.sum(1)==1),'Incomplete leader evidence')
        address=match.argmax(1)
        return risk.measures({k:packet.raw[k][rows,address]for k in risk.FLAGS})
    change=metrics(after)-metrics(before)
    decline=(change[2:]>0).all(0)&(change[:2]<=0).all(0)
    exclude=rows[decline]
    if not len(exclude):return result
    contained=candidate[exclude]==prior[exclude,:1]
    risk.require((contained.sum(1)<=1).all(),'Duplicate earlier leader')
    seen=contained.any(1)
    result[exclude[~seen]]=prior[exclude[~seen]]
    elected=exclude[seen]
    column=contained[seen].argmax(1)
    result[elected,column]=candidate[elected,0]
    result[elected,0]=prior[elected,0]
    risk.require(np.all(result[exclude,0]==prior[exclude,0]),'Failed weak dominance choice')
    risk.require((np.diff(np.sort(result,1),axis=1)>0).all(),'Leader duplicated')
    return result

def propose(packet,distant,old,candidate):
    risk.require(distant.shape==(len(old),)and distant.dtype==bool,'Missing chemistry guard')
    risk.require(np.array_equal(old[packet.blocked],candidate[packet.blocked]),'Identity veto failed')
    far=np.where(distant[:,None],candidate,old)
    balanced=leader(packet,old,far)
    risk.require(np.array_equal(balanced[~distant],old[~distant]),'Familiar leader changed')
    return {'all':candidate,'distant':far,'dominated':balanced}

def choices(packet,temporal,old,candidate,distant):
    selected=propose(packet,distant,old,candidate)
    result=dict(selected)
    for name in ('distant','dominated'):
        temp=tail.options(packet,temporal,selected[name])
        for supply in EXCHANGE:
            result[name+'_'+supply]=temp[supply+'__guarded']
    return result
