"""Lock conditional orders before assessment. All decisions apply to both populations."""
from diversity_analysis import *
from joint_roles import preserve,locked_head,guard,combine
DEST=BASE/'roles'
TRIALS=('digest_32749','fixed_diverse','thin_diverse','thin_center','digest_mean')
def generate(r):
    values,_=load_orders(r)
    signed=r.stable['reference']
    trusted=r.known[signed[:,0]]
    recent=r.known[r.ids[:,10]]
    for policy in ['consensus','tail']:
        parent=r.stable[policy]
        known_head=r.known[parent[:,0]]
        sources={k:v for (k,m,h),v in values.items() if m==policy and h=='raw'}
        sources['digest_mean']=combine([sources[k] for k in METHODS if k.startswith('digest_')],r.known)
        if policy=='tail':
            assert np.array_equal(sources['digest_mean'][:,:5],signed[:,:5])
        for method,secondary in sources.items():
            if method=='fixed_near':continue
            locks=['preserve','order_only']
            variants={'preserve':preserve(parent,secondary,r.known,5 if policy=='tail' else 0),
                      'order_only':preserve(parent,secondary,r.known,5 if policy=='tail' else 0,True)}
            if policy=='consensus' and method in TRIALS:
                variants.update(head=guard(parent,secondary,r.known,known_head),both=guard(parent,secondary,r.known,known_head&trusted),
                    recent=guard(parent,secondary,r.known,recent),first=locked_head(parent,secondary,r.known))
            for role,o in variants.items():
                if policy=='tail':assert np.array_equal(o[:,:5],signed[:,:5])
                assert np.array_equal(o[~r.stable['active']],signed[~r.stable['active']]) or role not in locks
                yield (method,policy,role),o
def read(r):
    out=dict(generate(r))
    meta=note(DEST/'predictions.json')
    assert meta['hashes']=={'__'.join(k):dig(x) for k,x in out.items()}
    return out
def main():
    r=data();out=dict(generate(r))
    hashes={'__'.join(k):dig(x) for k,x in out.items()}
    write(DEST/'predictions.json',dict(guards=sha(T/'replay.json'),source=sha(Path(__file__)),
       selector=sha(HERE/'joint_roles.py'),plan=sha(HERE/'SUPPORT_PLAN.md'),base=sha(BASE/'forecasts.json'),hashes=hashes))
    print(len(out),sha(DEST/'predictions.json'))
if __name__=='__main__':main()
