"""Independent historical receptor contrasts for named challenge pairs."""
from vault import *
from scipy.sparse import csr_matrix
def history():
    q=read(check(EARLY/'completion/episodes.npz',EPISODES),'i','t','eligible','y')
    i=q['i'];t=q['eligible'][q['t']];y=q['y']
    def co(keep):
        return csr_matrix((np.ones(keep.sum(),'f'),(i[keep],t[keep])),shape=(int(i.max())+1,P+1))
    return co(y>0),co(y<0)
def contrast(challenger,rival,full=True):
    a,w=history()
    report=a+w
    support=np.asarray(report.sum(0))[0];positive=np.asarray(a.sum(0))[0]
    rival=np.broadcast_to(rival,challenger.shape)
    assert np.all((challenger>=0)&(challenger<=P))
    assert np.all((rival>=0)&(rival<=P))
    def values(x,y,rev=False):
        c=(x.T@y).toarray()
        return c[(rival,challenger)if rev else(challenger,rival)]
    exposure=values(report,report)
    win=values(a,w);loss=values(a,w,True)
    support1=support[challenger];support2=support[rival]
    prior=(1.+positive)/(support+2)
    gain=prior[challenger]-prior[rival]
    observed=(win-loss+4*gain)/(win+loss+4)
    info=dict(games=win+loss,wins=win,losses=loss,sign_margin=observed,margin=gain,challenger=support1,rival=support2,
              exposure=exposure,overlap=exposure/(np.minimum(support1,support2)+5.),
              divided=exposure/np.sqrt((support1+5.)*(support2+5.)))
    if full:
        q=read(check(EARLY/'biology.npz',BIO))
        for k in ('seq','esm','family','mf','pathway','physical'):
            v=np.maximum(q[k],0);np.fill_diagonal(v,0.)
            v/=v.max(1,keepdims=True).clip(.02)
            v=np.pad(v,((0,1),(0,1)))
            u=v[challenger,rival]
            info[k]=u
    return info
