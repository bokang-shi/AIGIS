"""Public, aggregate evidence for selectivity, chronology and geometry."""
from vault import *
def build(dest):
    dest.mkdir(exist_ok=True,parents=True)
    files={};receipts={}
    def load(p):
        receipts[p.relative_to(OUT).as_posix()]=sha(p)
        return file(p)
    def tab(label,rows):
        fields=list(rows[0]);assert all(list(row)==fields for row in rows)
        p=dest/(label+'.tsv')
        with p.open('w',encoding='utf8',newline='')as f:
            w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n')
            w.writeheader()
            for row in rows:w.writerow({k:'%.10f'%v if isinstance(v,float)else v for k,v in row.items()})
        files[p.name]=dict(sha256=sha(p),rows=len(rows))
    def subset(x,keys):return {k:x.get(k,'')for k in keys.split()}
    core=OUT/'retrospective';screen=core/'inspection';blind=core/'selectivity'
    audit=load(screen/'expanded_audit.json');history=load(screen/'origins.json')
    timed=load(screen/'dated.json');entries=load(blind/'keys.json')
    assert audit['conflicting_queries']==0 and audit['potential_conflicting_pairs']==dict(pos=0,neg=0)
    assert audit['events']==BANK and timed['screen']==sha(screen/'expanded_audit.json')
    assert entries['input']==OBS and entries['rows']==31224 and entries['ligands']==18049
    a=load(blind/'assessment/fullB.json');b=load(blind/'assessment/supportB.json')
    assert a['input']==b['measurements']==sha(blind/'keys.json') and a['bank']==b['bank']==BANK
    assert a['sources']==b['sources'] and a['ref']==b['reference']=='common'
    check(HERE/'extended_blindread22.py',a['program'])
    check(HERE/'extended_strata22.py',b['source'])
    assert (a['main']['all']['n'],a['main']['all']['pairs'])==(6119,10753)
    assert (a['main']['probe']['n'],a['main']['probe']['pairs'])==(4719,6853)
    rows=[];digests={}
    for method,checksum in a['sources'].items():
        if method=='pair':
            p=blind/'response.json';check(p,checksum);card=load(p)
            digests['fixed_response']={k:s['weights']for k,s in card['models'].items()}
            check(p.with_suffix('.npz'),card['file']);continue
        p=blind/(method+'.json');check(p,checksum)
        o=load(p);check(p.with_suffix('.npz'),o['files'])
        check(HERE/'extended_replay22.py',o['source'])
        trained=core/method/'e19.json';check(trained,o['evidence'])
        card=load(trained)
        spec=card['protocol'];assert spec['method']['name']==method and card['epoch']==19
        assert len(card['history'])==19 and card['files']['e19.pt']==o['weights']
        check(trained.with_suffix('.pt'),o['weights'])
        for k,h in spec['scripts'].items():check(HERE/k,h)
        record=spec['input']
        rows.append(dict(method=method,epochs=19,seed=spec['method']['seed'],assignment=spec['method']['assignment'],
           scope=record['scope'],molecules=record['n'],measurements_and_reports=record['records'],
           all_quantitative=record['quantified'],unsigned=record['unsigned'],cp_donors=record['sources'][0]['donors'],
           other_donors=record['sources'][1]['donors'],model_sha256=o['weights'],offer_sha256=card['files']['e19.npz'],
           all_measurements_sha256=o['files'],mae_replay=o['audit']['mean'],max_replay=o['audit']['max']))
    tab('models',rows)
    for k in ('all','novel','no_kit'):
        for arm in ('common','chemical','pair_strict','documented'):
            assert abs(a['main'][k]['results'][arm]['mean']-b['strata'][k]['scores'][arm]['mean'])<1.e-10
    tab('calendar',[dict(source=k,**subset(v,'first last total undated after_2023 through_2019'))
              for k,v in history['calendar'].items()])
    tab('identity',[dict(population=k,**v)for k,v in audit['cohorts'].items()])
    rows=[]
    for cut,values in a['main'].items():
        for method,v in values['results'].items():
            rows.append(dict(subset=cut,method=method,**subset(values,'n pairs groups first second'),
                **subset(v,'mean delta lo hi equalgroup minusbest minusthree up down'),
                common_wins=v['changes'][0],common_losses=v['changes'][1]))
    tab('selectivity',rows)
    rows=[]
    for cut,values in b['strata'].items():
        if cut not in ('all','novel','against_prior','aligned_known','distant_omit','omit_winners','one_way','reversible',
                'pair_conflict','dual_unknown','cpempirical_unknown','cpempirical_agree','cpempirical_contradict',
                'wideempirical_unknown','wideempirical_agree','wideempirical_contradict'):continue
        for method,v in values['scores'].items():
            if method not in ('common','chemical','pair_strict','documented','cp_prior','cp_pair','pooled','pool_pair','wide_prior'):continue
            rows.append(dict(subset=cut,method=method,**subset(values,'count pairs groups'),
                       **subset(v,'mean delta lo hi equalgroup minusbest minusthree')))
    tab('controls',rows)
    tab('reversal',[dict(minimum_each_direction=k,**subset(record,'queries target_pairs measured comparisons groups'),
        method=method,**v)for k,record in b['reversals'].items()for method,v in record['scores'].items()])
    tab('discrimination',[dict(subset=k,**subset(z,'active weak targets'),method=m,**v)
            for k,z in a['discrimination'].items()for m,v in z['results'].items()])
    rows=[]
    for ex in b['series']:
        top=ex['contrasts'][0]
        cp=top['historical']['cp'];w=top['historical']['w']
        rows.append(dict(**subset(ex,'group role n pairs receiver weight'),common=ex['accuracy']['common'],
           chemical=ex['accuracy']['chemical'],documented=ex['accuracy']['documented'],
           **subset(top,'active weak active_support weak_support'),exemplar_pairs=top['n'],exemplar_effect_mass=top['mass'],
           historical_cp_forward=cp[1],historical_cp_reverse=cp[2],historical_w_forward=w[1],historical_w_reverse=w[2]))
    tab('groups',rows)
    v=load(core/'specialists/heavyB.json')
    check(HERE/'extended_prestige22.py',v['code'])
    assert v['source']==INDEP and v['evaluation']==BANK
    digests['contact']=v['roles']
    geometry=load(OUT/'geometry/refit/spatialC.json')
    check(HERE/'geo_read22.py',geometry['source'])
    assert geometry['test']==BANK and geometry['reference']=='combined'
    digests['geometry']=geometry['program']
    tab('geometry',[dict(name=k,head=j,**subset(row,'n positive map10 hit1 hit10 recall10 a1 w1 a10 w10'),
        delta=geometry['effects'][j]['all']['map10']['delta'].get(k,{}).get('delta',0.),
        lo=geometry['effects'][j]['all']['map10']['delta'].get(k,{}).get('lo',0.),
        hi=geometry['effects'][j]['all']['map10']['delta'].get(k,{}).get('hi',0.))
        for k,u in geometry['summary'].items()for j,row in u.items()])
    rows=[]
    for name,table,ref in [('contact',v['conditions'],v['reference']),
                            ('geometry',geometry['measured'],geometry['reference'])]:
        for subgroup,r in table.items():
            if subgroup not in ('all','novel','ex_top','ex_top_distant','outside_priority','low','broad','kinase'):continue
            for channel in ('sign','positive','potency','signed_potency'):
                field=r['scores'][channel]
                for method,score in field['accuracy'].items():
                    effect=field['delta'].get(method,{})
                    rows.append(dict(panel=name,reference=ref,subset=subgroup,method=method,score=channel,
                         **subset(r,'ligands pairs groups'),mean=score,**subset(effect,'delta lo hi equalgroup minusthree')))
    tab('probe',rows)
    code=('vault.py readout.py extended_fit22.py extended_net22.py extended_material22.py extended_labels22.py '
         'extended_cut22.py extended_dates22.py extended_calendar22.py extended_period22.py extended_identity22.py '
         'extended_atoms22.py extended_query22.py extended_firewall22.py extended_blindread22.py extended_strata22.py '
         'extended_replay22.py extended_window22.py extended_response22.py extended_prestige22.py extended_specialists22.py '
         'portable/signed_tail22.py molecular_attribution22.py molecular_read22.py geo_read22.py geom_fit22.py '
         'geo_net22.py molecular_geometry22.py contact_scale22.py contact_fit22.py contact22.py extended_pairs22.py')
    record=dict(development=True,production_changes=False,reserved_open=False,study=sha(Path(__file__)),
       inputs=receipts,checks=dict(full=BANK,roles=SLATES,blind_keys=entries['keys'],outcomes=OBS,probes=INDEP),
       source={k:sha(HERE/k)for k in code.split()},artifacts=digests,outputs=files)
    p=dest/'evidence.json';p.write_text(json.dumps(record,sort_keys=True,indent=1)+'\n',encoding='utf8',newline='\n')
    for name,entry in files.items():print(name,entry['rows'])
if __name__=='__main__':build(HERE/'evidence_v7')
