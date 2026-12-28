"""Frozen canonical Independent and Joint API with restored proposal groups.

The service requires direct molecular inference from the paired encoder. It
rejects prior recipes, diagnostic omissions and signatures from other builds.
All fitted parameter files are external to the source tree.
"""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DETERMINISTIC = '6e3b4d65b46248f56333f0af1fb4df2ba19c9389f6639cc65172bdd362a43e95'
ENCODER = '635d89b37ded735571756435df5351a913b51bfe659768be92c25126f1f28c52'
POPULATION = 'expert448'
STAGED = True
GIB = 5.5
RDKIT = '2024.03.4'


def _check(name, digest):
    path = HERE / (name + '.py')
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Unexpected native service version for ' + name)
    if name in sys.modules and Path(sys.modules[name].__file__).resolve() != path:
        raise ValueError('Ambiguous native service module ' + name)


_check('deterministic20', DETERMINISTIC)
import deterministic20 as ordinary
_check('deterministic20', DETERMINISTIC)

contract = ordinary.contract
need = contract.need
Session = ordinary.Session
OPERATION = ordinary.OPERATION
check_smiles = ordinary.check_smiles
ALGORITHM = 'proposal-populations-singleton-v1'
EXTRAS = dict(
    deterministic20=DETERMINISTIC,
    population_encode20=ENCODER,
    role_stages20='e17e871123d02ae2069deeded051fc5cdbd571d645a6315bc2cf63177d27217a',
)
if STAGED:
    EXTRAS.update(
        history_encode20='ceaed411e9ebab283cce97be798fc8a0e15fe19c1fd7f78795c201844be04dd1',
        history_vectors20='4f914ad1e6a0bebd42682bd109949309112a9814666b733865b108794bc5cea7',
    )
SOURCES = {**ordinary.SOURCES, **EXTRAS}


def metadata(rdkit):
    """Record every caller-visible option affecting the numerical calculation."""
    need(rdkit == RDKIT, 'Use the approved chemistry preprocessing version')
    need(POPULATION in ('source', 'groups', 'molecular', 'set384', 'expert448', 'expert32'),
         'No authorized population specification')
    tiles = dict(ordinary.TILES)
    if POPULATION in ('molecular', 'set384', 'expert448', 'expert32'):
        tiles['molecular'] = 768
    if POPULATION in ('set384', 'expert448', 'expert32'):
        tiles['attention'] = [384, 102]
    if POPULATION in ('expert448', 'expert32'):
        tiles['wide'] = 448
    return dict(algorithm=ALGORITHM, encoding=1, canonical=True,
                tiles=tiles, source=SOURCES, service=contract.sha(__file__),
                population=POPULATION, origin='head == 1',
                features='all' if POPULATION == 'source' else 'head <= 5, head > 5',
                auxiliary_precision='highest' if POPULATION == 'expert32' else 'high',
                distance='maximum Tanimoto on primary view', rdkit=rdkit,
                staged=STAGED, budget_gib=GIB if STAGED else None)


def check_encoder():
    """Verify the entire molecular-side Python bundle before initializing CUDA."""
    ordinary.check_encoder()
    for name, digest in EXTRAS.items():
        _check(name, digest)
    metadata(RDKIT)


def bridge(folder, receipt_sha256, smiles, source_sha256):
    """Check the caller's canonical request against the independent CUDA receipt."""
    root = Path(folder)
    check_smiles(smiles)
    card = json.loads(contract.check(root / 'receipt.json', receipt_sha256).read_text())
    meta = metadata(RDKIT)
    key = dict(resources=meta, source=source_sha256, held_role=None, paired=False)
    n = len(smiles)
    need(isinstance(source_sha256, str) and len(source_sha256) == 64 and
         all(c in '0123456789abcdef' for c in source_sha256), 'Use the caller-computed request digest')
    need(contract.ident(key) == contract.ident(card['key']) and card['labels'] == 0 and
         card['molecules'] == n and set(card['roles']) == {'frozen'},
         'Unmatched request, source or role')
    role = card['roles']['frozen']
    prefix = root / 'frozen'
    contract.check(prefix / 'request.json', role['request'])
    fields, record = contract.read_request(prefix)
    need(record['mode'] == 'frozen' and record['fold'] is None and record['count'] == n and
         record['shape'] == record['verified']['algorithm'] == ALGORITHM and
         record['verified']['code'] == contract.ident(meta) and
         record['encoder'] == SOURCES['encode20'] and record['packet']['file'] == role['payload'] and
         fields['input_smiles'].tolist() == list(smiles), 'Invalid molecular handoff')
    aliases = []
    owners = {}
    for j, word in enumerate(smiles):
        if word in owners:
            first = owners[word]
            need(contract.codec.identity(contract.select(fields, [first])) ==
                 contract.codec.identity(contract.select(fields, [j])), 'Unstable repeated input')
            aliases.append(dict(rows=[first, j], different=[]))
        else:
            owners[word] = j
    need(role['count'] == n and aliases == role['duplicates'], 'Incorrect repeat integrity record')
    return fields
