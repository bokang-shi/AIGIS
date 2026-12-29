"""Freeze the principal reviewed-human catalogue, appending all reviewed proteins absent from the FASTA."""
from core import *
from collections import Counter
def main():
 F=Z/'full';U0=Z/'uniprot';F.mkdir(exist_ok=True)
 source=[Z/'axis.npz',Z/'working.tsv']
 for name in ['human_count.tsv','human.tsv.gz','up_count.tsv','up.tsv.gz']:
  p=U0/name;m=U0/(name+'.receipt.json')
  d=json.loads(m.read_bytes());assert d['release']==RELEASE and d['sha256']==sha(p)
  source.extend([p,m])
 a=load_axis()
 work={r['acc']:r for r in tsv(Z/'working.tsv')};ref=list(a['acc'])
 human={r['Entry']:r for r in tsv(U0/'human.tsv.gz')}
 tagged={r['Entry']for r in tsv(U0/'up.tsv.gz')}
 assert len(human)==20429 and len(tagged)==20414 and set(ref)<tagged<human.keys()
 assert all(r['Organism (ID)']=='9606' and r['Reviewed']=='reviewed' for r in human.values())
 extra=sorted(human.keys()-set(ref))
 assert len(extra)==102 and len(set(extra)&set(work))==2
 ids=ref+extra
 seq={k:human[k]['Sequence']for k in ids}
 d={k:digest(s)for k,s in seq.items()}
 assert all(len(s)==int(human[k]['Length']) and s.isalpha() for k,s in seq.items())
 assert all(d[k]==work[k]['seq_sha256'] and work[k]['seq_version']==human[k]['Sequence version'] for k in ids if k in work)
 idx={k:i for i,k in enumerate(ids)};tid={k:i for i,k in enumerate(a['legacy_acc'])}
 oldhash={v['seq_sha256']:int(v['seq_group']) for v in work.values()}
 group=oldhash.copy()
 for s in sorted(set(d.values())-oldhash.keys()):group[s]=len(group)
 assert len(set(group.values()))==len(group) and min(group.values())==0 and max(group.values())==len(group)-1
 t=np.asarray([tid.get(k,-1)for k in ids],'i4');back=np.asarray([idx.get(k,-1)for k in a['legacy_acc']],'i4')
 assert (back[t[t>=0]]==np.flatnonzero(t>=0)).all() and (t[back[back>=0]]==np.flatnonzero(back>=0)).all()
 axis_hash=digest('\n'.join(ids)+'\n')
 new={k:v for k,v in a.items()if k.startswith('legacy_') or k=='release'}
 new.update(acc=np.array(ids),global_id=np.asarray([int(work[k]['global_id'])if k in work else -1 for k in ids],'i4'),t=t,legacy_to_row=back,seq_sha256=np.array([d[k] for k in ids]),length=np.array([len(seq[k]) for k in ids],'i4'),seq_group=np.asarray([group[d[k]] for k in ids],'i4'),axis_sha256=np.array(axis_hash),sv=np.asarray([int(human[k]['Sequence version']) for k in ids],'i4'),entry_version=np.asarray([int(human[k]['Entry version'])for k in ids],'i4'),reference=np.arange(len(ids))<len(ref),tagged=np.asarray([k in tagged for k in ids],bool))
 for k in ('acc','t','seq_group','seq_sha256','length','sv','global_id'):assert np.array_equal(new[k][:len(ref)],a[k]),k
 assert np.array_equal((back>=0),a['legacy_reviewed'])
 npz(F/'axis.npz',**new)
 write(F/'reviewed.fasta',''.join('>'+k+' SV='+human[k]['Sequence version']+'\n'+seq[k]+'\n'for k in ids))
 def rows(k):
  i=idx[k];h=human[k]
  return dict(acc=k,global_id=int(new['global_id'][i])if new['global_id'][i]>=0 else '',row=i,t=tid.get(k,''),legacy_ok=int(a['legacy_ok'][tid[k]])if k in tid else '',reference=int(i<len(ref)),tagged=int(k in tagged),reviewed=1,taxon=9606,gene=h['Gene Names (primary)'],name=h['Protein names'],length=len(seq[k]),entry_version=h['Entry version'],seq_version=h['Sequence version'],seq_sha256=d[k],seq_group=group[d[k]],protein_existence=h['Protein existence'],primary_chembl=work.get(k,{}).get('primary_chembl',''),chembl_seq_equal=work.get(k,{}).get('chembl_seq_equal',''))
 table(F/'reviewed.tsv',map(rows,ids));table(F/'additions.tsv',map(rows,extra))
 off=t<0;v=Counter(d.values());hlegacy=set(a['legacy_seq_sha256'])
 dup=[rows(k)for k in ids if v[d[k]]>1];table(F/'duplicate_sequences.tsv',sorted(dup,key=lambda r:(r['seq_group'],r['row'])))
 counts=dict(reviewed_human=len(ids),reviewed_reference=len(ref),reviewed_tagged=len(tagged),appended=len(extra),tagged_outside_reference=len(tagged-set(ref)),outside_tagged=len(ids)-len(tagged),direct_overlap=int((t>=0).sum()),off_axis=int(off.sum()),on_axis_eligible=int((a['legacy_ok']&(back>=0)).sum()),n_unreviewed_legacy=int((back<0).sum()),supplement_reviewed=sorted(set(extra)&tid.keys()),unique_sequences=len(v),duplicate_sequence_groups=sum(n>1 for n in v.values()),proteins_with_duplicate_sequence=len(dup),off_axis_identical_legacy=sum(d[k]in hlegacy for k in ids if k not in tid),identical_versions_shared=len(human.keys()&work.keys()))
 print(axis_hash,counts,flush=True)
 final('full/catalogue',[W/'full_axis.py',W/'uniprot.py'],source,[F/n for n in ['axis.npz','reviewed.fasta','reviewed.tsv','additions.tsv','duplicate_sequences.tsv']],axis_sha256=axis_hash,counts=counts,order='UniProt reference FASTA Swiss-Prot IDs in ascending ASCII order, then all other 9606 Swiss-Prot IDs in ascending ASCII order',taxon=9606)
if __name__=='__main__':main()
