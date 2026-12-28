"""Fresh, single-molecule Independent calls and one complete-library Joint call.

Use this as a replacement for importing serve20 in the isolated established
backend. The signed molecular inputs are produced by resolved20.py with width
one and its default canonical normalization. No training, selected historical
addresses, or pre-computed answers enter either interface.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

CPU='0806494f924b41324cfb4426ed2c53dc614b9b75b73583c0e3517dfd1a286e8f'
CONTRACT='fdc480cbdfe7b2737cdaa0b7d2564f5b4749e8309678abf96696c81f422a5d12'
ENCODER='8458432470bfefdbd2cb223f206143856b8eb1c0ad2daa99f3b94e1d9b3abd92'
ALGORITHM='direct-morgan-source-v1'
TILES=dict(direct=384,auxiliary=512,general=192,broad=160)
SOURCES=dict(resolved20=ENCODER,contract20=CONTRACT,
    encode20='ac129df18bf6f9e8f796ff35ededd2b9b42a2b08c0f9836dbe3933c3944209d8',
    tanimoto20='5d3aa6d2d1a8875c3e13c2b3fdae8b18103395cce78102c8399af2857b2bf854',
    source_kernels20='51a29514f8b5b609f5d3e5225891df3f5ad6fd4fcb0f7a5c7db2bee934d06613',
    bounded20='0f4a2aad190a9051884db239b3d6ac398d2fe11501d02c572d44ecc765802a8d',
    emit20='5bd6cc69a4f528b0ad8b665c5d312331329cc7710eb8815f86554876e4e572ab')
HERE=Path(__file__).resolve().parent

def _pinned(name,digest):
    path=HERE/(name+'.py')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('Wrong source version '+name)
    if name in sys.modules and Path(sys.modules[name].__file__).resolve()!=path:
        raise ValueError('Ambiguous service module '+name)

_pinned('contract20',CONTRACT)
_pinned('serve20',CPU)
import contract20 as contract
import serve20 as base
_pinned('contract20',CONTRACT)
_pinned('serve20',CPU)
need=contract.need
OPERATION=base.OPERATION

def check_encoder():
    """Call in a checkout containing the encoder before launching the CUDA phase."""
    for name,digest in SOURCES.items():_pinned(name,digest)

def check_smiles(words):
    """Detect accidental use of historical spellings at the public boundary."""
    from rdkit import Chem
    need(isinstance(words,(list,tuple)) and 1<=len(words)<=160,'Supply 1 to 160 input strings')
    for j,word in enumerate(words):
        need(isinstance(word,str) and word.strip()==word,'Malformed molecular input')
        molecule=Chem.MolFromSmiles(word)
        need(molecule is not None and molecule.GetNumAtoms()>0 and
             Chem.MolToSmiles(molecule,isomericSmiles=True,canonical=True)==word,
             'Expected canonical isomeric SMILES at position '+str(j))

def bridge(folder,receipt_sha256,smiles,source_sha256):
    """Verify signed structure-to-prefix inputs and match the calling request.

    source_sha256 is the SHA-256 of the actual canonical .smi bytes supplied
    by the calling adapter. The returned mapping is the unchanged 27 fields.
    """
    root=Path(folder)
    receipt=json.loads(contract.check(root/'receipt.json',receipt_sha256).read_text())
    key=receipt['key'];meta=key['resources']
    check_smiles(smiles)
    need(receipt['labels']==0 and receipt['molecules']==len(smiles) and
         key['held_role'] is None and key['paired'] is False and
         key['source']==source_sha256 and set(receipt['roles'])=={'frozen'},
         'Only a single fresh receipt for these molecules is allowed')
    need(meta['algorithm']==ALGORITHM and meta['canonical'] is True and
         type(meta['encoding']) is int and meta['encoding']==1 and
         meta['tiles']==TILES and meta['source']==SOURCES,'Unexpected molecular configuration')
    entry=receipt['roles']['frozen']
    need(entry['count']==len(smiles) and all(not d['different']for d in entry['duplicates']),
         'Mismatched or inconsistent replicate count')
    src=root/'frozen'
    contract.check(src/'request.json',entry['request'])
    fields,info=contract.read_request(src)
    need(info['mode']=='frozen' and info['fold'] is None and
         info['shape']==info['verified']['algorithm']==ALGORITHM and
         info['verified']['code']==contract.ident(meta) and info['encoder']==SOURCES['encode20'] and
         info['packet']['file']==entry['payload'] and tuple(fields['input_smiles'].tolist())==tuple(smiles),
         'Molecular payload does not match the expected request')
    return fields

class Session(base.Session):
    """A drop-in serving session for validated frozen prefixes only."""
    def __init__(self,config):
        need(isinstance(config,dict) and config.get('mode')=='frozen' and
             config.get('fold') is None and config.get('local_policy','historical')=='historical',
             'The fresh service does not accept development weights or diagnostic controls')
        super().__init__(config)

    def predict(self,inputs):
        need(isinstance(inputs,dict) and set(inputs)==contract.codec.SCHEMA,
             'Use bridge() or contract20.read_request() on the signed molecular directory')
        words=inputs['input_smiles'].tolist()
        check_smiles(words)
        packet,orders=self.submit(inputs,role=None,limit=1)
        need(packet.strings==words and packet.role is None,'Unexpected molecular assignment')
        np.testing.assert_array_equal(packet.fp,inputs['fp'])
        return packet,orders
