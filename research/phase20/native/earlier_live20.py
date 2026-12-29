"""Clean earlier-clock comparator. No dependency on development examples.

Use a model package whose digest is supplied independently. The application
must verify donor aliases before asking for predictions. Every query is scored
independently over the full set of 2,117 registered receptors.
"""
from pathlib import Path
import json
import numpy as np
import lightgbm as lgb
from carrier20 import c, census, Carriers, hash_rows, chemistry, check, sha, need, STATIC, FIELDS
from carrier_live20 import CarrierScores, NAMES

SOURCE = Path(__file__).resolve().parent
DRIVERS = ('earlier_live20.py','carrier20.py','carrier_live20.py','carrier_features20.py')
HISTORICAL = 'e9792b6a0bf496880d3b60713ca945acb5bd00f3b95ca232be33d728770dd840'


def package(path, pin):
    data = json.loads(check(Path(path)/'model.json', pin).read_text())
    need(data['axis'] == 'early' and data['inputs'] == HISTORICAL and
         data['registry'] == STATIC and c.code(STATIC) == STATIC and
         data['files'] == census.SIGNED and not data['includes_queries'] and
         not data['includes_evaluation_labels'] and not data['old_candidates'],
         'Incompatible historical package')
    for file in DRIVERS:
        check(SOURCE/file, data['source'][file], lf=True)
    return data


class Chemistry(Carriers):
    def __init__(self, path, pin, threads):
        need(1 <= threads <= 64, 'Invalid number of threads')
        card = package(path, pin)
        self.threads = threads
        bank = c.read(check(Path(path)/'bank.npz', card['bank']), *FIELDS)
        for key in FIELDS:
            need(c.sig(bank[key]) == card['fields'][key], 'Corrupt historical library')
        self.primary = bank['primary']
        self.eligible = bank['eligible']
        self.sc = census.Scanner()
        self.info = self.sc.bind(bank, census.bank(bank['address']), threads)
        need(self.info.stats['assignment']==card['assignment'], 'Unknown reassignment')
        c.eq(hash_rows(np.ascontiguousarray(self.sc.z[:,0])), self.primary)
        c.eq(self.primary, np.unique(self.primary))
        need(len(self.primary)==794027 and len(self.eligible)==2117 and
             np.all(np.diff(self.eligible)>0), 'Wrong bank or target axis')


class Role(CarrierScores):
    def __init__(self, path, pin, role, threads):
        need(type(role) is int and role in range(4), 'Choose one omitted role')
        data = package(path, pin)
        self.threads = threads
        self.eligible = np.asarray(data['eligible'], 'i2')
        self.fit = {}
        record = data['roles'][str(role)]
        need(set(record)==set(NAMES), 'Missing fitted mode')
        for mode in NAMES:
            self.fit[mode] = {}
            for key in ('list', 'sign'):
                filename = Path(path)/f'group{role}'/mode/(key+'.txt')
                self.fit[mode][key] = lgb.Booster(model_file=str(check(filename, record[mode][key])))
        self.provenance = data


def representation(smiles, remove_stereo=False):
    """Primary service takes isomeric inputs. An explicit compatibility arm
    reproduces the earlier convention from raw expression strings only.
    """
    need(type(remove_stereo) is bool, 'Select a known representation')
    if not remove_stereo:
        return chemistry(smiles)
    from rdkit import Chem
    from contract20 import inputs
    values = []
    for word in inputs(smiles):
        mol = Chem.MolFromSmiles(word)
        need(mol is not None and mol.GetNumAtoms(), 'Invalid molecular expression')
        mol = max(Chem.GetMolFrags(mol,asMols=True),key=lambda v:v.GetNumHeavyAtoms())
        Chem.RemoveStereochemistry(mol)
        values.append(Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True))
    return chemistry(values)


class Earlier:
    """Evaluate a specific role, or the mean of the four fitted logit vectors."""

    def __init__(self, folder, pin, threads=1):
        self.threads = threads
        self.carrier = Chemistry(folder, pin, threads)
        self.eligible = self.carrier.eligible
        self.models = [Role(folder, pin, i, threads) for i in range(4)]
        for model in self.models:
            c.eq(self.eligible, model.eligible)

    def evaluate(self, x, role, top):
        if role is not None:
            need(type(role) is int and role in range(4), 'Unsupported role')
            return self.models[role].issue(x, top)
        logits = [m.logits(x) for m in self.models]
        mean = {key:np.mean([z[key] for z in logits], axis=0) for key in logits[0]}
        values = CarrierScores.decide(x, mean)
        ranking = {key:self.eligible[np.argsort(-z,axis=1,kind='stable')[:,:top]]
                   for key,z in values.items()}
        return ranking, mean

    def predict(self, smiles, clear, *, role=None, top=10, chunk=32, remove_stereo=False):
        return self.score(representation(smiles, remove_stereo), clear, role=role, top=top, chunk=chunk)

    def score(self, fp, clear, *, role=None, top=10, chunk=32):
        need(type(top) is int and 1<=top<=2117 and 1<=chunk<=128 and len(fp)>0,
             'Invalid target or input size')
        need(self.carrier.permitted(fp, clear).all(), 'Alias or query not cleared')
        ranked, scores = [], []
        for start in range(0,len(fp),chunk):
            sl = slice(start, start+chunk)
            x = self.carrier.scan(fp[sl], clear[sl])
            order, raw = self.evaluate(x, role, top)
            ranked.append(order)
            scores.append(raw)
        def merge(items):
            return {key:np.concatenate([v[key] for v in items]) for key in items[0]}
        return merge(ranked), merge(scores)

