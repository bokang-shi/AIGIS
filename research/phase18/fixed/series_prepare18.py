"""Build the transferable chemistry index, independent of any scored outcome."""
from series_paths18 import *
from edit_index import Chem,rdBase,props,GEN,fp,features
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
STEP=2048
MORGAN=fp.GetMorganGenerator(radius=3,includeChirality=True)
FEATURES=fp.GetMorganGenerator(radius=3,atomInvariantsGenerator=fp.GetMorganFeatureAtomInvGen(),includeChirality=False)
def inputs():
 labels=read(SOURCE,'smiles_bytes','smiles_offset','broad_index','fingerprint_digest','metadata')
 assert len(labels['broad_index'])==HISTORICAL
 parts=labels.pop('smiles_bytes');edges=labels.pop('smiles_offset')
 words=[parts[i:j].tobytes().decode('utf8')for i,j in zip(edges[:-1],edges[1:])]
 words+=read(PANEL,'smiles')['smiles'].astype(str).tolist()
 x=vectors(labels)
 assert len(words)==UNION and x.dtype==np.uint8
 assert digest(np.asarray([hashlib.sha256(r).hexdigest()for r in x[:HISTORICAL,0]],dtype='S64'))==str(labels['fingerprint_digest'])
 return labels,words,x
def encode(words,firstfp,include_core):
 number=len(words)
 tags=[[],[]];freq=[[],[]];counts=np.zeros((number,2),'u2')
 descriptors=np.zeros((number,12),'f')
 sizes=np.zeros(number,'i4');cores=[]
 for i,(line,key,use_core)in enumerate(zip(words,firstfp,include_core)):
  m=Chem.MolFromSmiles(line)
  if m is None:raise ValueError('invalid registered molecule')
  actual=np.packbits(GEN.GetFingerprintAsNumPy(m),bitorder='little')
  if not np.array_equal(key,actual):raise ValueError('radius-two identity drift')
  for j,g in enumerate((MORGAN,FEATURES)):
   terms=g.GetSparseCountFingerprint(m).GetNonzeroElements()
   assert 0<len(terms)<65536
   tags[j].extend(terms);freq[j].extend(terms.values());counts[i,j]=len(terms)
  descriptors[i]=(m.GetNumHeavyAtoms(),props.CalcNumHBA(m),props.CalcNumHBD(m),props.CalcTPSA(m),
    props.CalcNumRotatableBonds(m),props.CalcNumRings(m),props.CalcNumAromaticRings(m),props.CalcFractionCSP3(m),
    props.CalcNumHeteroatoms(m),Chem.GetFormalCharge(m),props.CalcNumAmideBonds(m),props.CalcNumSpiroAtoms(m))
  if use_core:
   status,result=features(line,key)
   if status:raise ValueError('unable to verify core features')
   terms=sorted(result[-1])
   cores.extend(terms);sizes[i]=len(terms)
 result=dict(counts=counts,descriptor=descriptors,cores=np.asarray(cores,'V16'),sizes=sizes)
 for j,name in enumerate(LABELS[:2]):
  result[name+'_term']=np.asarray(tags[j],'u4')
  result[name+'_freq']=np.minimum(np.asarray(freq[j],'i4'),15).astype('u1')
 return result
def worker(first,start,words,x,stamp,folder):
 path=folder/(str(first)+'.npz');receipt=path.with_suffix('.json')
 if path.exists()and receipt.exists():
  item=json.loads(receipt.read_text())
  if item['key']==stamp and item['file']==sha(path):return first
 result=encode(words,x,np.arange(first,first+len(words))>=start)
 put(path,**result)
 jwrite(receipt,dict(key=stamp,file=sha(path),first=first,rows=len(words)))
 return first
def historical_keys(rows):
 selected=np.full(658360,-1,'i4');selected[rows]=np.arange(len(rows))
 keys=[];indices=[]
 with np.load(CUTS,allow_pickle=False)as z:
  info=json.loads(str(z['metadata']))
  assert info['engine']==rdBase.rdkitVersion and sha(HERE/'edit_index.py')==info['extractor']
  for j in range(info['shards']):
   block=z['part_'+str(j)];hit=selected[block['lig']]
   mask=hit>=0
   keys.append(block['core'][mask]);indices.append(hit[mask])
 row=np.concatenate(indices);all_keys=np.concatenate(keys)
 order=np.lexsort((all_keys,row))
 row=row[order];all_keys=all_keys[order]
 assert not np.any((row[1:]==row[:-1])&(all_keys[1:]==all_keys[:-1]))
 return np.bincount(row,minlength=len(rows)).astype('i4'),all_keys
def vocabulary(path,all_keys,freq,sizes):
 # The dictionary is fitted to the historical source only. A future query
 # can contain unseen keys, which carry no matching history. Episode-specific
 # donor frequencies and support are always recomputed on the allowed subset.
 cut=int(np.sum(sizes[:HISTORICAL]))
 assert sizes.sum()==len(all_keys)==len(freq)
 vocab,old=np.unique(all_keys[:cut],return_inverse=True)
 old=old.ravel().astype('i4')
 add=all_keys[cut:]
 loc=np.searchsorted(vocab,add).clip(max=len(vocab)-1)
 inside=vocab[loc]==add
 later=loc[inside].astype('i4')
 nlate=np.bincount(np.repeat(np.arange(FRESH),sizes[HISTORICAL:])[inside],minlength=FRESH)
 indices=np.r_[old,later]
 values=np.r_[freq[:cut],freq[cut:][inside]]
 offset=np.r_[0,np.cumsum(np.r_[sizes[:HISTORICAL],nlate])].astype('i4')
 assert len(indices)==len(values)==offset[-1]and len(offset)==UNION+1
 assert np.array_equal(vocab[indices[:cut]],all_keys[:cut])and np.array_equal(vocab[indices[cut:]],add[inside])
 compressed(path,vocabulary=vocab,indices=indices,values=values,offset=offset,sizes=sizes.astype('i4'))
 return dict(features=len(vocab),training_occurrences=cut,later_occurrences=len(add),supported_later=len(later))
def main(fixture=False):
 start=time.time();check_material()
 assert rdBase.rdkitVersion=='2024.03.4'
 if fixture:
  rows=np.arange(96)
  words=read(PANEL,'smiles')['smiles'][rows].astype(str).tolist()
  x=read(PANEL,'five')['five'][rows,0]
  info=encode(words,x,np.ones(len(rows),bool))
  log('fixture',info['counts'].sum(0),info['sizes'].sum(),info['descriptor'].shape)
  return
 assert ON_CX3
 data,words,all_fp=inputs()
 raw=TEMP/'raw';raw.mkdir(parents=True,exist_ok=True)
 key=hashlib.sha256(json.dumps({**PINS,'paths':sha(HERE/'series_paths18.py'),'program':sha(Path(__file__))},
                              sort_keys=True).encode()).hexdigest()
 files=[]
 with ProcessPoolExecutor(max_workers=max(1,THREADS-1))as pool:
  work=[]
  for i in range(0,UNION,STEP):
   job=pool.submit(worker,i,HISTORICAL,words[i:i+STEP],all_fp[i:i+STEP,0].copy(),key,raw)
   work.append(job)
  for done0 in as_completed(work):
   first=done0.result();files.append((first,raw/(str(first)+'.npz')))
   if len(files)%16==0:log('verified structures',len(files),'of',len(work),'blocks',round(time.time()-start,1))
 assert len(files)==len(work)
 files.sort()
 stats={};paths=[]
 def field(name):return np.concatenate([read(f,name)[name]for _,f in files])
 counts=field('counts')
 desc=field('descriptor')
 assert desc.shape==(UNION,12)and np.isfinite(desc).all()
 bitcount=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
 pop=np.empty((UNION,5),'u2')
 for i in range(0,len(desc),2048):pop[i:i+2048]=bitcount[all_fp[i:i+2048]].sum(2)
 paths.append(compressed(MODEL/'descriptors.npz',descriptor=desc,population=pop))
 del words,all_fp;gc.collect()
 for j,name in enumerate(LABELS[:2]):
  file=MODEL/(name+'.npz')
  stats[name]=vocabulary(file,field(name+'_term'),field(name+'_freq'),counts[:,j])
  paths.append(file)
  log(name,stats[name])
 n,core=historical_keys(data['broad_index']);full=np.r_[core,field('cores')]
 counts=np.r_[n,field('sizes')[HISTORICAL:]]
 file=MODEL/'core.npz'
 stats['core']=vocabulary(file,full,np.ones(len(full),'u1'),counts)
 paths.append(file)
 done('series_index',paths,source=sha(Path(__file__)),paths_source=sha(HERE/'series_paths18.py'),
  signature=key,inputs=PINS,stats=stats,engine=rdBase.rdkitVersion,historical=HISTORICAL,scored=FRESH,
  seconds=round(time.time()-start,2),note='Sealed historical sparse index with fresh structural projections. No evaluation outcome fields loaded.')
 log('finished molecular index',stats['core'],round(time.time()-start,2))
if __name__=='__main__':main('--fixture'in sys.argv)

