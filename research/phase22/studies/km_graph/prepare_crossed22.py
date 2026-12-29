"""Build a private compatibility directory from the two checked-in revisions."""
from hashlib import file_digest
from pathlib import Path
from tempfile import mkdtemp
import json
import os
import shutil

HERE = Path(__file__).resolve().parent


def restore(parent):
    folder = Path(mkdtemp(dir=parent, prefix='aigis-crossed-'))
    digests = json.loads((HERE / 'proof.json').read_bytes())['scripts']
    for p in sorted((HERE / 'crossed').iterdir()):
        if p.suffix not in ('.py', '.json'):
            continue
        rel = 'crossed/' + p.name
        sig = digests[rel]
        src = HERE.parents[2] / 'phase20' / rel if 'original_sha256' in sig else p
        dest = folder / p.name
        shutil.copyfile(src, dest)
        with dest.open('rb') as f:
            if file_digest(f, 'sha256').hexdigest() != sig.get('original_sha256', sig['sha256']):
                raise ValueError(f'Use a checkout or archive with LF line endings for {src.name}')
    if len(list(folder.iterdir())) != 8:
        raise ValueError('Incomplete crossed dependencies')
    return folder


if __name__ == '__main__':
    print(restore(Path(os.environ['SCR'])))
