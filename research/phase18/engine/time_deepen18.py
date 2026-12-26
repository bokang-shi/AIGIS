"""Common-depth replication for the two conditional admission experiments."""
from time_nominate18 import *
from collections import defaultdict
@torch.inference_mode()
def main():
 assert LOCAL and SCOPE=='publication'
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.24)
 torch.backends.cuda.matmul.allow_tf32=False;dev='cuda'
 name='supported_late';tag='time_wider_'+name
 if (J/(tag+'.json')).exists():verified(tag);return
 key='time_nominate_'+name
 order=verified(key);assert order['source']==sha(Path(__file__).with_name('time_nominate18.py'))
 keys=['shared','time_conditional']
 old=read(O/'timeline'/('slate_'+name+'.npz'),'origin',*keys)
 surface=ContactSurface();h,fp,phys=inputs()
 priors,source,risk=historical(dev)
 assert torch.equal(~surface.known,risk)
 m={k:moments(k,dev)for k in ('site','cover_standard')}
 rows=np.flatnonzero(h['panel']==1);assert np.array_equal(h['origin'][rows],old['origin'])
 scores=defaultdict(list)
 for a in range(0,len(rows),128):
  i=rows[a:a+128];x=surface.predict(surface.encode(fp[i],phys[i]))
  d=sides(m['site'],m['cover_standard'],x,surface.known)
  for k,z in ranks(priors,d):
   if k not in keys:continue
   y=leaders(z.masked_fill(surface.known[None],-1.e6),184)
   assert not surface.known[y].any()
   scores[k].append(y.short().cpu().numpy())
 out={k:np.vstack(scores[k])for k in keys}
 gaps={k:int(np.sum(out[k][:,:12]!=old[k]))for k in keys}
 stamp('wider',len(rows),gaps);assert not any(gaps.values())
 dst=O/'timeline'/('wider_'+name+'.npz');part=tmp(dst)
 with part.open('wb')as f:np.savez_compressed(f,origin=old['origin'],**out)
 part.replace(dst)
 done(tag,[dst],source=sha(Path(__file__)),original=sha(J/(key+'.json')),predictions=source,changes=gaps)
if __name__=='__main__':main()
