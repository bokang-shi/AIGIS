"""Human function, process, compartment and pathway matrices. No interaction outcome or training labels."""
from feature_core import *
import functools,re
ROOTS={'GO:0003674','GO:0008150','GO:0005575','GO:0005515'}
EXP={'EXP','IDA','IMP','IGI','IEP','HTP','HDA','HMP','HGI','HEP'}
ASPECT={'F':'mf','P':'bp','C':'cc'}
NAMES={'molecular_function':'F','biological_process':'P','cellular_component':'C'}
def function(r):
 terms=BA/'go_terms.tsv.gz';rel=BA/'go_relationships.tsv.gz';r.src.extend([terms,rel])
 r.raw(C/'raw/go/go-basic.obo')
 ns={};alias={};parents=defaultdict(set);dropped=set()
 for t in tsv(terms):
  if t['is_obsolete']=='true' or t['namespace']not in NAMES:continue
  k=t['id'];ns[k]=NAMES[t['namespace']]
  for e in re.findall(r'GO:[0-9]+',t['alt_id']):alias[e]=k
 for t in tsv(rel):
  a=t['source_go_id'];b=t['target_go_id']
  if a in ns and b in ns and ns[a]==ns[b] and t['relationship']in ('is_a','part_of'):parents[a].add(b)
 @functools.lru_cache(None)
 def family(term):
  # Decay by shortest within-aspect path. Never propagate a negative annotation.
  out={};current={term}
  for depth in range(1,5):
   current=set().union(*(parents[k]for k in current))-out.keys()-ROOTS
   if not current:break
   out.update({t:.65**depth for t in current})
  return out
 counts=Counter();evidence=Counter();rows={a:defaultdict(dict)for a in ASPECT}
 invalid={a:defaultdict(set)for a in ASPECT}
 old={a:defaultdict(dict)for a in ASPECT};experimental={a:defaultdict(dict)for a in ASPECT}
 # Distinguish unavailable data and explicit negation. Treat unreported pairs as unknown throughout.
 src=r.raw(C/'raw/go/HUMAN-uniprot.gaf.gz');header=[]
 with gzip.open(src,'rt',encoding='utf8')as f:
  for line in f:
   if line.startswith('!'):header.append(line.strip());continue
   x=line.rstrip('\r\n').split('\t');assert len(x)==17
   counts['input']+=1
   if x[12].split('|')[0]!='taxon:9606':counts['other_taxon']+=1;continue
   a=x[8];k=r.aliases.get(x[1]);ev=x[6];term=alias.get(x[4],x[4])
   if not k:counts['outside_or_ambiguous']+=1;continue
   if ns.get(term)!=a:counts['term_unavailable']+=1;continue
   if term in ROOTS or ev=='ND':counts['root_or_no_data']+=1;continue
   if 'NOT'in x[3].split('|'):
    invalid[a][k].add(term);counts['negated']+=1;continue
   evidence[ev]+=1;counts['positive']+=1
   direct=rows[a][k]
   weight=1. if ev in EXP else .5 if ev=='IEA'else .65 if ev in ('ISS','ISO','ISA','ISM','IGC','IBA','IBD','IKR','IRD','RCA')else .85
   direct[term]=max(weight,direct.get(term,0.))
   if ev in EXP:experimental[a][k][term]=1.
   if x[13].isdigit() and len(x[13])==8 and int(x[13])<=20231231:old[a][k][term]=max(weight,old[a][k].get(term,0.))
 for a,suffix in ASPECT.items():
  negatives=defaultdict(dict);prop=defaultdict(dict)
  for k,bad in invalid[a].items():
   negatives[k].update({t:1. for t in bad})
   for term in bad:
    if term in rows[a][k]:counts['conflict_removed']+=1
    for dct in (rows,old,experimental):dct[a][k].pop(term,None)
  for k,orig in rows[a].items():
   v=prop[k];v.update(orig)
   for term,w in orig.items():
    for ancestor,decay in family(term).items():
     if ancestor not in invalid[a][k]:v[ancestor]=max(v.get(ancestor,0.),w*decay)
  r.features('go_'+suffix,rows[a],'Positive direct annotations, weighted by provenance. Current annotation and literature exposure.')
  r.features('ontology_'+suffix,prop,'Within-aspect GO hierarchy up to four steps. Includes inferred and literature-derived terms.')
  r.features('exp_'+suffix,experimental[a],'Direct experimental evidence subset excluding IPI. Literature and assay confounding remain.')
  r.features('before24_'+suffix,old[a],'Current GAF annotations dated on or before 2023-12-31. Contemporary ontology, sensitivity only.')
  if negatives:r.features('negated_'+suffix,negatives,'Explicitly negated GO associations. Audit only, never positive model features.')
 return dict(go_header=header,go_filter=dict(counts),evidence_codes=dict(evidence),ontology_relation=['is_a','part_of'],damping_per_step=.65,max_depth=4,experimental_codes=sorted(EXP))
def pathways(r):
 info={}
 for name,filename in [('reactome','UniProt2Reactome.txt'),('reactome_all','UniProt2Reactome_All_Levels.txt')]:
  src=r.raw(C/'raw/reactome'/filename);out=defaultdict(dict);counts=Counter()
  with src.open(encoding='utf8')as f:
   for line in f:
    if not line.rstrip().endswith('\tHomo sapiens'):continue
    y=line.rstrip().split('\t');assert y[5]=='Homo sapiens'
    k=r.aliases.get(y[0]);counts['human']+=1
    if k:out[k][y[1]]=1.
    else:counts['outside_or_ambiguous']+=1
  r.features(name,out,'Human pathway membership. Literature-exposed, contemporaneous curated pathways.')
  info[name]=dict(counts)
 cp=defaultdict(dict);m=defaultdict(dict);b=defaultdict(dict);c=defaultdict(dict)
 for item in tsv(F/'uniprot_annotations.tsv'):
  k=item['acc'];src=item['source']
  if k not in r.idx:continue
  if src=='ComplexPortal':cp[k][item['identifier']]=1.
  elif src in ('GO_F','GO_P','GO_C') and item['identifier'] not in ROOTS:
   y={'GO_F':m,'GO_P':b,'GO_C':c}[src];y[k][item['identifier']]=1.
 r.features('complex',cp,'ComplexPortal memberships from reviewed cross-references. Contextual evidence, not direct physical edges.')
 for a,x in [('mf',m),('bp',b),('cc',c)]:
  r.features('uniprot_'+a,x,'UniProt 2026_04 GO cross-references for coverage sensitivity, with separate annotation dates.')
 return info
def main():
 r=Registry();info=function(r);info['pathway_filters']=pathways(r)
 r.record('functional',info)
if __name__=='__main__':main()
