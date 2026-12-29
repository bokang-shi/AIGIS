"""Repeat the 2025 comparison and test a matched change of objective."""
import sys
from anchored20 import *
import anchored20 as foundation
MODE=sys.argv[1]
assert MODE in ('repeat','opposed')
SEEDS=(84223,102769,112199,160141,378757)
SHELF=core.SHELF.parent/(MODE+'_a');WEIGHT=core.WEIGHT.parent/(MODE+'_a')
PLAN=dict(core.PLAN)
assert len(PLAN)==12 and PLAN['sham'][1]=='isometry'
def stamp():
 return dict(seeds=list(SEEDS),plan={k:list(v)for k,v in PLAN.items()},episodes=EPOCHS,
    pretrain=BASE_EPOCHS,batch=BATCH,reader=core.stamp(),tag=MODE+'_a',
    common=io.sha(HERE/'anchored20.py'),model=io.sha(HERE/'response_cost20.py'),protocol=io.sha(HERE/'OPPOSED.md'))
def path(tag,seed):
 name=f'{tag}_{seed}'
 return WEIGHT/(name+'.pt'),SHELF/(name+'.npz'),SHELF/(name+'.json')
def read_graph(tag,e,dev,dtype):
 name=PLAN[tag][1]
 if name=='none':return None
 g=e['edge_'+name];peak=e['peak_'+name]
 assert g.shape==(N,N) and np.max(g.diagonal())==0
 power=(g**2).sum(1)
 return (torch.as_tensor(g,device=dev,dtype=dtype),
   torch.as_tensor(np.stack((peak,power,g.sum(1)),1),device=dev,dtype=dtype))
historical=foundation.loss
def loss(z,y,signed):
 baseline=historical(z,y,signed)
 if not signed or MODE=='repeat':return baseline
 score,report,sign=z.unbind(-1)
 active=y>0;weak=y<0
 p=active.sum(1);q=weak.sum(1)
 signed_fit=.77*score+.23*(report+F.logsigmoid(sign))
 hardness=.65*signed_fit+.35*sign
 # Compare every positive against all weak responses on its own molecule.
 # Normalise by the number of weak responses. Padding has zero derivative.
 own=torch.logsumexp(hardness.masked_fill(~weak,-90.),1)-torch.log(q.clamp_min(1))
 contrast=(F.softplus(own[:,None]-hardness+.38)*active).sum(1)/p.clamp_min(1)
 use=((p>0)&(q>0)).float()
 opposite=(contrast*use).sum()/use.sum().clamp_min(6.)
 # Penalise high absolute weak scores even on a molecule with no recorded active.
 # Against a stopped partition term. No unmeasured cell becomes an activity label.
 score_diff=signed_fit-torch.logsumexp(signed_fit.detach(),1,keepdim=True)
 bad=((F.softplus(score_diff+3.4)*weak).sum(1)/q.clamp_min(1)).sum()/(q>0).sum().clamp_min(16.)
 return baseline+.32*opposite+.22*bad
def fit(*args,**kwargs):
 # The teacher and optimiser are shared. Change only the supervised objective.
 foundation.loss=loss
 return foundation.fit(*args,**kwargs)

def work(index):
 assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()and index in range(1,len(SEEDS)+1)
 device=torch.device('cuda');dtype=torch.bfloat16
 torch.backends.cuda.matmul.allow_tf32=False
 for p in (SHELF,WEIGHT):p.mkdir(exist_ok=True,parents=True)
 meta,origin=read_meta();seed=SEEDS[index-1]
 rows=torch.as_tensor(np.flatnonzero(~meta.exclude[:FIRST]),device=device)
 assert len(rows)==20876
 archive={}
 with np.load(io.verified(core.SHELF/'edges.npz',origin['edges']))as e:
  for family in BASES:
   selected=[s for s in PLAN if key(s)==family]
   if all(path(tag,seed)[2].exists()for tag in selected):
    for tag in selected:
     w,r,h=path(tag,seed);m=read(h);assert m['config']==dict(spec=stamp(),tag=tag,seed=seed)
     io.verified(w,m['model']);io.verified(r,m['values']);archive[f'{tag}_{seed}']=io.sha(h)
    continue
   signed=PLAN[family][0]
   labels=meta.earlier.copy()
   if not signed:labels=np.maximum(labels,0)
   if family=='scrambled':
    change=io.npfile(io.verified(core.SHELF/'meta.npz',origin['metadata']),'earlier_q earlier_i swapped')
    labels[change.earlier_q,change.earlier_i]=2*change.swapped.astype('i1')-1
    assert (labels>0).sum()==21487 and not np.array_equal(labels,meta.earlier)
   y=torch.as_tensor(labels,device=device)
   x=core.source(device,dtype,origin,family)
   folder=WEIGHT/f'base_{family}_{seed}.pt'
   tag0=SHELF/f'base_{family}_{seed}.json'
   torch.manual_seed(seed);teacher=Encoder().to(device)
   if tag0.exists():
    header=read(tag0);assert header['spec']==stamp()
    state=torch.load(io.verified(folder,header['model']),weights_only=True,map_location=device)
    teacher.load_state_dict(state);teacher.eval();past=header['losses']
   else:
    teacher,past=fit(teacher,x,y,rows,seed,BASE_EPOCHS,signed)
    io.note(tag0,dict(model=save_pt(folder,teacher.state_dict()),spec=stamp(),losses=past))
   io.say('ANCHOR',family,seed,past[0],past[-1],io.sha(folder))
   for tag in selected:
    w,r,h=path(tag,seed);conf=dict(spec=stamp(),tag=tag,seed=seed)
    if h.exists():
     m=read(h);assert m['config']==conf
     io.verified(w,m['model']);io.verified(r,m['values']);archive[f'{tag}_{seed}']=io.sha(h)
     continue
    start=time.monotonic();torch.manual_seed(seed+32)
    net=Adjustment().to(device);graph=read_graph(tag,e,device,dtype)
    net,steps=fit(net,x,y,rows,seed,EPOCHS-BASE_EPOCHS,signed,teacher,graph)
    model=save_pt(w,dict(params=net.state_dict(),config=conf,anchor=io.sha(folder),family=family))
    forecasts,check=apply(x,teacher,signed,graph,net)
    values=deliver(r,forecasts)
    card=io.note(h,dict(model=model,config=conf,anchor=io.sha(folder),values=values,losses=past+steps,gap=check,
             training_rows=len(rows),late_outcomes=False,time=time.monotonic()-start,
             release=str(torch.__version__),device=torch.cuda.get_device_name()))
    archive[f'{tag}_{seed}']=card
    io.say('CORRECTION',tag,seed,round(steps[0],4),round(steps[-1],4),round(check,7),card)
    del forecasts,net
   del x,teacher
 assert len(archive)==len(PLAN)
 io.say('ANCHORED',io.note(SHELF/f'pack_{index}.json',dict(cards=archive,spec=stamp(),late_outcomes=False)))
if __name__=='__main__':
 torch.set_num_threads(1)
 with threadpool_limits(1):work(int(sys.argv[2]))
