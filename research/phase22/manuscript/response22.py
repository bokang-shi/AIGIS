"""Verify development response records and rebuild matched comparison tables.

The default operation checks the published, aggregate-only evidence.
--export requires explicit private roots and performs no model fitting or scoring.
"""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import csv
import io
import json
import re
import math

HERE = Path(__file__).resolve().parents[1] / 'evidence' / 'response'
PANELS = '91c285b992f3202fe142a8ab0d13b23190dbd0d2a2da00e4550481565b0aae68'
REFERENCE = '230db764108943804f9830ede320a8bac43ad30edfe459991fba1b3c65341dd5'
BATCHES = ('baseline', 'doseA', 'focusA', 'curveG', 'strongG', 'replayG', 'twinsGradeProto', 'twinsGradeA', 'scaleG',
           'remixG', 'offsetG', 'migrateG', 'levelG', 'multiG', 'repeatG', 'kernelG', 'priorityG', 'analogueG', 'lensG', 'fractionG')
CONTROL = r'scrambl|permut|reassign|rotat|relabel|decoy|control|sham|ordinal[RD](Mean|Margin)|turnoverR(Mean|Margin)|shape(place|reshuffle)|^average(Margin|Mean)|Mix_average|^counter_|^shuffled_|^random_|kernelDmoved|shuffle|relabel|reassigned'
EARLY = ('aigis_D','dense_D','choice','paired','separate','binary','moleculeV')
OTHERS = ('ppb3_refit','caster')


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def rows(p):
    with p.open('r',encoding='utf-8-sig',newline='') as fh:
        yield from csv.DictReader(fh,delimiter='\t')


def check(p, code):
    if digest(p) != code:
        raise ValueError(f'Hash mismatch in {p.name}')


def eq(a,b):
    if not math.isclose(float(a),float(b),abs_tol=2e-9):
        raise ValueError(f'Ill-matched scores {a}, {b}')


def number(s):
    x = float(s)
    assert math.isfinite(x)
    return f'{x:.10f}'


def save(base,name,data,update):
    buf = io.StringIO()
    if isinstance(data,dict):
        buf.write(json.dumps(data,sort_keys=True,indent=2)+'\n')
    else:
        w = csv.DictWriter(buf,fieldnames=list(data[0]),lineterminator='\n',delimiter='\t')
        w.writeheader()
        w.writerows(data)
    path = base / name
    raw = buf.getvalue().encode()
    if update:
        path.write_bytes(raw)
    elif path.read_bytes() != raw:
        raise ValueError(f'Published table differs from reconstruction in {name}')
    return sha256(raw).hexdigest()


def arm(b,k):
    if k in OTHERS:
        return 'other'
    if k in EARLY:
        return 'prior'
    if re.search(CONTROL,k,re.I):
        return 'control'
    if k.startswith('single_') or (b=='replayG' and re.search('run[0-9]+s[0-9]',k)):
        return 'single'
    if 'cohort' in k.lower():
        return 'cohort'
    return 'study'


def export(private,external,base):
    check(private/'history.json',REFERENCE)
    check(external/'summary.json',PANELS)
    assert load(private/'history.json')['grading']==PANELS
    meta = load(external/'summary.json')
    for name,h in meta['files'].items():
        check(external/name,h)
    panels,absolute,rev,paired,opp,provenance = {},[],[],[],[],{}
    matched = {}
    configurations = set()
    for batch in BATCHES:
        folder = private/batch
        signed = load(folder/'signed.json')
        assert signed['development'] and signed['strict_repeat'] and signed['reference']==REFERENCE
        for name,code in signed['files'].items():
            check(folder/name,code)
        provenance[batch] = dict(grading=digest(folder/'signed.json'),files=signed['files'],
                                 sources=signed['sources'],driver=signed['driver'])
        def include(k):
            return batch=='baseline' or k not in EARLY+OTHERS
        for x in rows(folder/'absolute.tsv'):
            t,k = x['task'],x['method']
            p = {s:x[s] for s in 'task n clusters comparisons source_pairs drugs proteins papers order'.split()}
            assert p == panels.setdefault(t,p)
            if not include(k):
                eq(x['auc'],matched[t,k])
                continue
            if batch=='baseline':
                matched[t,k]=x['auc']
            configurations.add((batch,k))
            absolute.append(dict(batch=batch,method=k,role=arm(batch,k),task=t,auc=number(x['auc']),
                                 lo=number(x['lo']),hi=number(x['hi']),pooled=number(x['pooled'])))
        for x in rows(folder/'rectangles.tsv'):
            k=x['method']
            if include(k):
                rev.append(dict(batch=batch,method=k,role=arm(batch,k),group=x['group'],
                                drug_pairs=x['drug_pairs'],target_pairs=x['target_pairs'],n=x['n'],
                                macro_drug_pair=number(x['macro_drug_pair']),
                                macro_target_pair=number(x['macro_target_pair']),entry=number(x['entry'])))
        # Keep paired uncertainty on all batch leaders plus the matched attribution checks.
        estimates = {}
        for x in absolute:
            if x['batch']!=batch:
                continue
            tag = (x['task'],x['role'])
            if tag not in estimates or float(x['auc'])>float(estimates[tag]['auc']):
                estimates[tag] = x
        keep = {(x['task'],x['method']) for x in estimates.values()}
        for x in rows(folder/'paired.tsv'):
            k,t = x['model'],x['test']
            if not include(k):
                continue
            if (t,k) in keep or (t=='query_mixed' and ('ordinal' in k or batch=='baseline')):
                if x['ref'].startswith('avg_') or x['ref'] in ('choice','paired','moleculeV'):
                    eq(x['delta'],float(x['auc'])-float(x['reference']))
                    assert x['rows']==panels[t]['n'] and x['groups']==panels[t]['clusters']
                    paired.append(dict(batch=batch,**x))
        for x in rows(folder/'opposite.tsv'):
            k=x['model']
            if include(k) and x['ref']=='moleculeV' and x['group']=='all':
                eq(x['delta'],float(x['mean'])-float(x['baseline']))
                opp.append(dict(batch=batch,**x))
    assert len(panels)==17 and len(absolute)==len(configurations)*17
    assert len(rev)==len(configurations)*3
    assert len({(x['batch'],x['method'],x['task']) for x in absolute})==len(absolute)
    atlas = list(rows(external/'group.tsv'))
    for x in atlas:
        assert all(x[c]==v for c,v in panels[x['task']].items())
    tables = dict(panels=list(panels.values()),responses=absolute,selectivity=rev,paired=paired,
                  reversal=opp,atlas=atlas,atlas_reversal=list(rows(external/'rect.tsv')))
    written = {k+'.tsv':save(base,k+'.tsv',v,True) for k,v in tables.items()}
    save(base,'verified.json',dict(archive=PANELS,history=REFERENCE,inputs=provenance,
                                  variants=len(configurations),aggregate=written),True)


def rebuild(base, update=False):
    status = load(base/'verified.json')
    assert status['archive']==PANELS and status['history']==REFERENCE
    for f,h in status['aggregate'].items():
        check(base/f,h)
    def data(name):
        return list(rows(base/(name+'.tsv')))
    a = data('responses')
    ex = data('atlas')
    b = data('paired')
    def peak(p, metric='auc'):
        return max(p,key=lambda r:float(r[metric]))
    def one(items):
        if len(items)!=1:
            raise ValueError('Non-unique or missing comparison')
        return items[0]
    assert len(a)==17*status['variants']
    report = []
    records = []
    for p in data('panels'):
        t=p['task']
        now=[x for x in a if x['task']==t]
        previous=peak(x for x in now if x['role']=='prior')
        current=peak(x for x in now if x['role'] in ('prior','study'))
        for label in ('single','control','cohort'):
            sub=peak(x for x in now if x['role']==label)
            records.append(dict(task=t,origin=label,batch=sub['batch'],method=sub['method'],auc=sub['auc']))
        paired=one([x for x in b if x['test']==t and x['model']==current['method']
                    and x['batch']==current['batch'] and x['ref'].startswith('avg_')])
        eq(current['auc'],paired['auc'])
        raw=[x for x in ex if x['task']==t and x['method'].startswith('avg_')]
        eq(one([x for x in raw if x['method']==paired['ref']])['auc'],paired['reference'])
        advanced=peak(x for x in ex if x['task']==t)
        raw=peak(raw)
        q=float(current['auc'])
        report.append(dict(task=t,n=p['n'],groups=p['clusters'],pairs=p['comparisons'],
                           prior=previous['method'],before=previous['auc'],
                           batch=current['batch'],leader=current['method'],auc=current['auc'],
                           change=number(q-float(previous['auc'])),
                           atlas=paired['ref'],published_axis=number(paired['reference']),
                           delta=number(paired['delta']),lo=number(paired['lo']),hi=number(paired['hi']),
                           wins=paired['wins'],losses=paired['losses'],tied=paired['tied'],
                           raw=raw['method'],raw_auc=raw['auc'],vs_raw=number(q-float(raw['auc'])),
                           processed=advanced['method'],best_atlas=advanced['auc'],
                           vs_processed=number(q-float(advanced['auc']))))
    rev,other,unc=data('selectivity'),data('atlas_reversal'),data('reversal')
    effects=[]
    for g in ('all','same_endpoint','cross_scaffold'):
        for k in ('macro_drug_pair','macro_target_pair','entry'):
            x=peak([r for r in rev if r['group']==g and r['role'] in ('prior','study')],k)
            old=peak([r for r in rev if r['group']==g and r['role']=='prior'],k)
            aux=[z for z in other if z['group']==g]
            raw=peak([z for z in aux if z['method'].startswith('avg_')],k)
            comp=peak(aux,k)
            q=float(x[k])
            for s in ('n','drug_pairs','target_pairs'):
                assert x[s]==raw[s]==comp[s]
            effects.append(dict(group=g,metric=k,n=x['n'],drug_pairs=x['drug_pairs'],target_pairs=x['target_pairs'],
                                previous=old['method'],before=old[k],batch=x['batch'],leader=x['method'],score=x[k],
                                change=number(q-float(old[k])),raw=raw['method'],raw_score=raw[k],
                                vs_raw=number(q-float(raw[k])),processed=comp['method'],atlas=comp[k],
                                vs_processed=number(q-float(comp[k]))))
    primary=effects[0]
    for unit in ('drug','scaffold'):
        u=one([x for x in unc if x['model']==primary['leader'] and x['batch']==primary['batch'] and x['unit']==unit])
        eq(primary['score'],u['mean'])
        eq(primary['before'],u['baseline'])
    alignment=[]
    for m in ['choice','order_nextordinalNMeanKd','order_nextordinalMeanKd','order_nextordinalRMeanKd',
              'order_nextordinalDMeanKd']+['order_run32s'+v+'_ordinalNMeanKd' for v in ('83117','21109','19993','75521','Mean')]:
        x=one([z for z in a if z['task']=='query_mixed' and z['method']==m])
        s=one([z for z in b if z['test']=='query_mixed' and z['model']==m and z['ref']=='avg_ic50'])
        alignment.append(dict(method=m,auroc=x['auc'],atlas=number(s['reference']),delta=number(s['delta']),
                              lo=number(s['lo']),hi=number(s['hi']),groups_ahead=s['wins'],groups_behind=s['losses']))
    eq(alignment[1]['auroc'],.8613957675066404)
    eq(alignment[1]['auroc'],alignment[-1]['auroc'])
    for name,v in [('comparison',report),('selectivity_comparison',effects),('ordinal',alignment),('sensitivity',records)]:
        save(base,name+'.tsv',v,update)
    print('Verified',status['variants'],'named records,',len(a),'panel scores,',len(rev),'reversal scores')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--export',nargs=2,type=Path,metavar=('ISSUED_RESPONSES','ATLAS_ENDPOINTS'))
    parser.add_argument('--out',type=Path,default=HERE)
    opt=parser.parse_args()
    if opt.export:
        opt.out.mkdir(parents=True,exist_ok=True)
        export(*opt.export,opt.out)
    rebuild(opt.out,opt.export is not None)
