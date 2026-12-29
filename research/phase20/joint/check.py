"""Authenticate a source-only installation, optionally including its private deployment."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

SIGNATURE='0360cc8a1dcdad64ca7c250e0cdda352cdc4b9d9b32c261dbbf3c7fa6b901b21'


def verify(path,expected,*,lf=False):
    with path.open('rb') as f:
        digest=(hashlib.sha256(f.read().replace(b'\r\n',b'\n')) if lf
                else hashlib.file_digest(f,'sha256')).hexdigest()
    if digest!=expected:
        raise ValueError(f'Unexpected contents of {path.name}')
    return path


def check(folder,*,assets=False,instantiate=True):
    if not __debug__:
        raise RuntimeError('Please enable Python assertions')
    root=Path(folder).resolve()
    receipt=json.loads(verify(root/'manifest.json',SIGNATURE).read_text(encoding='utf8'))
    for name,source in receipt['sources'].items():
        p=(root/name).resolve()
        if p.parent!=root:
            raise ValueError('Unapproved source path')
        verify(p,source['sha256'])
    if assets:
        for name,key in receipt['private_bindings'].items():
            env,location=name.split('/',1)
            if location.startswith('models/joint/') and location.endswith('/index.json'):
                continue  # Verified by the digest-bound resolver on model construction.
            verify(Path(os.environ[env])/location,key)
        for name,key in receipt['imported_lf'].items():
            impl=importlib.import_module(name.removesuffix('.py').replace('/','.'))
            verify(Path(impl.__file__),key,lf=True)
    sys.path.insert(0,str(root))
    try:
        for name in receipt['sources']:
            if name.endswith('.py'):
                module=importlib.import_module(name[:-3])
                if Path(module.__file__).resolve()!=root/name:
                    raise ImportError(f'Another {name} is already loaded')
        pair=importlib.import_module('pair_service20')
        if assets and instantiate:
            pair.Library(Path(os.environ['XX']),threads=1)
    finally:
        sys.path.pop(0)
    print('Authenticated',len(receipt['sources']),'source files',SIGNATURE,
          'private assets checked' if assets else 'source only')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dir',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--assets',action='store_true')
    args=p.parse_args()
    check(args.dir,assets=args.assets)
