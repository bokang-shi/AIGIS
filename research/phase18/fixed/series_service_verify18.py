"""Blind chronological replay of screened-panel candidates and numerical scores.

Rebuild each row using the signed service and only its structure inputs.
Archived IDs, rankings and scores are opened only after all batches finish.
The validator also reports within-query rank changes much deeper than K=10.
"""
from series_paths18 import *
import series_service18 as rt
import series_search18 as search
from scipy.special import log_expit
SER=SERIES/'registered';SCORES=SER/'heads'
VERSION='9e3886434e4dc79234526641137e4689e6e1fa111cf34502af96415fd329998c'
SMOKE='4531b999c202735813f428f9fb7566af04037394eda7882419d0b76f8fb84d81'
ARCHIVE={
 'prior_active_5.npz':'abfe0afb79d0a1e7c58cdaa4ab9b8e7ed486393ef0a3e14eb1ff566df26c66b2',
 'prior_observed_5.npz':'9db07ca998c7c70a72d96b73ee5c5f88c21fa1d193599bf2926e25039a928c8a',
 'prior_conditional_5.npz':'1a21c5caf5cc0bec35f139ee7efc9e4f61bef9b60596b030029656b84bb9ed9b',
 'sequence_panel_5.npz':'a37c54615ae4a4338466d6b92176929a24477988c082ee97c6f6ccd65c012e4b',
 'registered_5_orders.npz':'88645f76572a883e5c03a8dbddcba53699ad7ddfb130ed533c93d3d9328536ec',
 'registered_5_handoff.npz':'08ddd4168693b015a7c732d26970ffd0d45b8ad71aa1008c6c280b049892f9df'}
VIEWS=PANEL.with_name('supported_late_features.npz')
VHASH='1961634b30745257e62eb27be3a2ea7f5473de07516784c223355177c133489b'
FOLDER=PERSIST/'service'if ON_CX3 else OUT.parent/'remote/models/fixed/series/service'
OLDER=REPORT if ON_CX3 else OUT.parent/'remote/reports/fixed'
STEP=128
def load_model():
 cert=OLDER/'series_live_smoke.json'
 assert sha(cert)==SMOKE
 rec=json.loads(cert.read_text())
 assert rec['service']==sha(HERE/'series_service18.py')and rec['model']==VERSION
 lib,kernel=search.native()
 assert kernel['code']==rec['native']['code']
 rt.torch.set_num_threads(min(4,THREADS))
 s=rt.TemporalPanel(FOLDER,receipt=VERSION,native=Path(lib._name),native_digest=kernel['runtime'],threads=THREADS)
 return s,kernel
def subject(q):
 assert sha(PANEL)==PINS[PANEL.name]and sha(VIEWS)==VHASH
 v=read(VIEWS,'panel_sha256','valid')
 assert str(v['panel_sha256'])==PINS[PANEL.name]and v['valid'].all()
 def item(file,k):return read(file,k)[k][q]
 return dict(words=item(PANEL,'smiles'),packed=item(PANEL,'five'),graph=item(VIEWS,'graph'),text=item(VIEWS,'language'))
def forecast(s,data,q):
 z=s.predict(data['packed'][q],data['graph'][q],data['text'][q],smiles=data['words'][q].astype(str).tolist())
 assert all(np.isfinite(z[tag]).all()for tag in ('candidate_scores','candidate_conditional'))
 np.testing.assert_array_equal(z['legacy'],take(z['candidate_ids'],np.argsort(-z['candidate_scores'],axis=1,kind='stable')[:,:10]))
 return z
def archive(name,*fields):
 path=(SER/'evaluation'if name.startswith('registered_')else SCORES)/name
 assert sha(path)==ARCHIVE[name],path
 return read(path,*fields)
def original(q):
 reference=archive('registered_5_handoff.npz','ids','panel_mixture')
 truth=reference['ids'][q]
 recorded=archive('registered_5_orders.npz','panel_mixture')['panel_mixture'][q]
 if not ON_CX3:return truth,recorded,None,reference['panel_mixture'][q].astype('f')
 def prior(tag):
  filename='prior_'+tag+'_5.npz'
  return archive(filename,'scores')['scores'][q].astype('f')
 seq=archive('sequence_panel_5.npz','scores','heads')
 assert tuple(seq['heads'])==('reported','observed','conditional','weak','priority','trial_active')
 values=seq['scores'][q].astype('f')
 conditional=prior('conditional')
 prior_rank=.62*log_expit(prior('active'))+.38*(log_expit(prior('observed'))+log_expit(conditional))
 ranking=.6*prior_rank+.4*values[:,:,4]
 strength=.6*conditional+.4*values[:,:,2]
 np.testing.assert_array_equal(take(truth,np.argsort(-ranking,axis=1,kind='stable')[:,:10]),recorded)
 np.testing.assert_array_equal(strength.astype('f2'),reference['panel_mixture'][q])
 return truth,recorded,ranking,strength
def errors(expected,actual):
 assert expected.shape==actual.shape and np.isfinite(actual).all()
 delta=np.abs(expected-actual)
 quantiles=np.quantile(delta,[.5,.90,.95,.99,.999,.9999,1.])
 result=dict(zip(('median','p90','p95','p99','p999','p9999','maximum'),quantiles.tolist()))
 result.update(count=delta.size,changed=int(np.count_nonzero(delta)),mean=float(delta.mean(dtype='d')),
   over_1e_5=int(np.count_nonzero(delta>1.e-5)),over_1e_3=int(np.count_nonzero(delta>1.e-3)))
 return result
def ranks(expected,actual):
 assert expected.shape==actual.shape and expected.ndim==2
 a=np.argsort(-expected,axis=1,kind='stable');b=np.argsort(-actual,axis=1,kind='stable')
 stats={}
 for k in (1,3,10,20,50,128):
  same=a[:,:k]==b[:,:k]
  unchanged=np.sort(a[:,:k],axis=1)==np.sort(b[:,:k],axis=1)
  stats[str(k)]=dict(rows_equal=int(same.all(1).sum()),rank_differences=int((~same).sum()),
    set_changes=int((~unchanged.all(1)).sum()))
 return stats
def compare(expected,observed):
 ids,order,value,response=expected
 np.testing.assert_array_equal(observed['candidate_ids'],ids)
 assert ids.shape==(len(order),128)
 changed=np.any(order!=observed['legacy'],axis=1)
 result=dict(rows=len(order),exact=int((~changed).sum()),changed=int(changed.sum()),query_ids=np.flatnonzero(changed)[:150].tolist(),
   candidates=int(ids.size),protected_repeats=int((~observed['safe']).sum()),identities_equal=True)
 for key,prior in [('candidate_scores',value),('candidate_conditional',response)]:
  if prior is None:continue
  result[key]=dict(errors=errors(prior,observed[key]),ranks=ranks(prior,observed[key]))
 return result
def run():
 start=time.time()
 if ON_CX3:
  import resource
  peak=lambda:resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
  origin=np.arange(FRESH,dtype='i4')
 else:
  import psutil
  peak=lambda:psutil.Process().memory_info().rss/2**20
  origin=np.random.default_rng(4459).choice(FRESH,10,replace=False)
 source=subject(origin)
 s,kernel=load_model()
 version=dict(code=sha(Path(__file__)),model=VERSION,smoke=SMOKE,native=kernel,panel=PINS[PANEL.name],
  features=VHASH,size=len(origin),step=STEP,source=sha(HERE/'series_service18.py'),threads=THREADS)
 signature=hashlib.sha256(json.dumps(version,sort_keys=True).encode()).hexdigest()
 responses=[];tic=time.time()
 for start0 in range(0,len(origin),STEP):
  sl=slice(start0,min(len(origin),start0+STEP))
  path=TEMP/'service_check'/signature[:24]/f'step_{start0}.npz'
  meta=path.with_suffix('.json')
  if ON_CX3 and path.exists()and meta.exists()and json.loads(meta.read_text())==dict(signature=signature,sha=sha(path)):
   v=read(path)
  else:
   v=forecast(s,source,sl)
   if ON_CX3:
    compressed(path,**v)
    jwrite(meta,dict(signature=signature,sha=sha(path)))
  responses.append(v)
  if len(responses)%12==1:log('blind molecular replay',sl.stop,'elapsed',round(time.time()-tic,1),'peak MiB',round(peak()))
 duration=time.time()-tic
 complete={key:np.concatenate([v[key]for v in responses])for key in responses[0]}
 del responses;gc.collect()
 test=np.random.default_rng(13798).choice(len(origin),min(49,len(origin)),replace=False)
 order=np.r_[test,test[:4],len(origin)-1]
 tiny=forecast(s,source,order)
 for field in ('candidate_ids','matches','legacy','supplement'):
  np.testing.assert_array_equal(complete[field][order],tiny[field])
 retry={key:errors(complete[key][order],tiny[key])for key in ('candidate_scores','candidate_conditional')}
 singleton=forecast(s,source,slice(0,1))
 np.testing.assert_array_equal(singleton['candidate_ids'],complete['candidate_ids'][:1])
 np.testing.assert_array_equal(singleton['legacy'],complete['legacy'][:1])
 report=compare(original(origin),complete)
 if not ON_CX3:
  print('CPU parity fixture. Local sign reference rounded to f2.',report,round(peak()))
  assert not report['changed']and not report['protected_repeats']
  return
 novel=compressed(SERIES/'service_supported.npz',origin=origin,**complete)
 small=compressed(SERIES/'service_supported_top.npz',origin=origin,**{key:complete[key]for key in
    ('legacy','supplement','priority','response','safe','matches')})
 done('series_complete_replay',[novel,small],verification=report,configuration=version,signature=signature,inputs=ARCHIVE,
  seconds=time.time()-start,peak_mib=peak(),prediction_seconds=duration,reordered=len(order),retry=retry,singleton=1,
  role='Only SMILES, archived frozen molecular views and the chronological model enter prediction. No dose or held labels read. Signed scoring records opened only after forward pass.')
 log('all candidate comparisons',report)
if __name__=='__main__':run()
