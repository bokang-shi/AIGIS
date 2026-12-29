"""Fresh canonical inference with the proposal populations used during fitting.

Use the literal width 1. A single installed model can serve a sequence of
separate requests. Only immutable historical reference data and loaded weights
are shared. There is no role, row number or predictor override in this API.
"""
from copy import copy
from pathlib import Path
import argparse
import gc
import os
import shutil
import time
import numpy as np

from contract20 import Config, codec, need, durable, ident, sha, select
from emit20 import Headroom, available, GiB, log, load_lines, validate
from encode20 import issue
from resolved20 import Resolved, normalize
from role_stages20 import calibrated, Tile
import population_service20 as policy


class _Proposals:
    def __init__(self, entry):
        self.head = entry.proposal
        self.propose = self.head.propose

    def first(self, five, m, hits, mol, coordinates):
        need(len(five) == 1, 'Independent inference requires one query per call')
        return calibrated(self.head, five, m, hits, mol, coordinates, mode=policy.POPULATION)


class _Placement:
    def __init__(self, entry):
        self.previous = entry.base

    def rank(self, m, q, t, h, estimates, evidence, bio, mol, *, development):
        need(len(q) and not q.any() and mol.memo is not None and mol.memo[2] is evidence,
             'Placement does not belong to a single calibrated query')
        # The pre-panel portfolio is required for the 72-way receiver. No
        # historical chemistry or receiver ID is supplied by this setting.
        need(development is True, 'The receiver requires the full portfolio')
        if policy.POPULATION in ('molecular', 'set384', 'expert448', 'expert32'):
            same = Tile(mol.mol)
            same.memo = mol.memo
            mol = same
        return self.previous.rank(m, q, t, h, estimates, evidence, bio, mol, development=True)


class Encoder:
    """Load once inside a dedicated CUDA process and expose frozen prediction only."""
    def __init__(self, config, event=None):
        need(config.fold is None and config.mode == 'frozen', 'Frozen installation required')
        policy.check_encoder()
        self.worker = worker = Resolved(config, event=event)
        entry = copy(worker.default)
        entry.proposal = _Proposals(worker.default)
        entry.base = _Placement(worker.default)
        worker.default = entry

    def predict(self, words, packed):
        policy.check_smiles(words)
        w = self.worker
        before = w.reader.rows
        if policy.STAGED:
            from history_encode20 import stage
            payload, info = stage(w, words, packed, policy.GIB)
            need(w.reader.rows - before == sum(x['W'] for x in info['groups']),
                 'Unexpected historical row count')
        else:
            payload = w.issue(words, width=1, paired=False)[None]
            info = None
        need(w.reader.rows > before and len(words) == len(w.panels), 'Missing molecular stage')
        np.testing.assert_array_equal(packed, payload['fp'])
        need(words == payload['input_smiles'].tolist(), 'Request order changed')
        return payload, info


def _repeats(words, payload):
    first = {}
    duplicates = []
    for i, word in enumerate(words):
        if word in first:
            a = codec.identity(select(payload, [first[word]]))
            b = codec.identity(select(payload, [i]))
            need(a == b, 'Repeated molecule changed')
            duplicates.append(dict(rows=[first[word], i], different=[]))
        else:
            first[word] = i
    return duplicates


def run(config, requests, *, launch=False, initial=6.8):
    need(config.fold is None and config.mode == 'frozen', 'No development weights')
    need(initial >= 5.8, 'Unsafe startup memory bound')
    need(os.getenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8') == ':4096:8', 'Unverified CUDA policy')
    policy.check_encoder()
    config.install()
    from rdkit import rdBase
    metadata = policy.metadata(rdBase.rdkitVersion)
    proof = {}
    work = []
    seen = set()
    for source, output, width in requests:
        source, output = Path(source), Path(output)
        need(str(width) == '1' and not output.exists() and output.parent.is_dir() and
             output.resolve() not in seen, 'Use an unused destination and width 1')
        seen.add(output.resolve())
        pin = sha(source)
        supplied = load_lines(source)
        words = normalize(supplied)
        need(supplied == words, 'Apply canonical preprocessing before submitting')
        policy.check_smiles(words)
        checked, words, packed = validate(config, words)
        need((not proof or checked == proof) and sha(source) == pin, 'Input or installation changed')
        proof = checked
        key = dict(resources=metadata, source=pin, held_role=None, paired=False)
        work.append((output, words, packed, key))
        log('Verified', len(words), pin)
    need(len(work) > 0, 'No requests')
    if not launch:
        return
    need(available() >= initial * GiB, 'Insufficient memory before CUDA launch')
    start = time.monotonic()

    def trace(*items):
        log(*items, 'spare GiB', round(available() / GiB, 3))

    with Headroom() as headroom:
        model = Encoder(config, event=trace)
        w = model.worker
        need(w.proof == proof, 'Model verification changed')
        for folder, words, packed, key in work:
            need(not folder.exists() and shutil.disk_usage(folder.parent).free > GiB,
                 'Use a new destination with spare disk')
            mark = time.monotonic()
            count = w.reader.rows
            w.torch.cuda.reset_peak_memory_stats()
            payload, staging = model.predict(words, packed)
            duplicates = _repeats(words, payload)
            need(available() >= 2 * GiB, 'Insufficient physical memory after the encoder')
            counts = w.reader.rows - count
            elapsed = round(time.monotonic() - mark, 4)
            folder.mkdir(exist_ok=False)
            target = folder / 'frozen'
            target.mkdir()
            verified = dict(proof, algorithm=policy.ALGORITHM, code=ident(metadata))
            card = issue(target, payload, config, verified, kind=policy.ALGORITHM, seconds=elapsed)
            record = dict(request=sha(target / 'request.json'), payload=card['packet']['file'],
                          count=len(words), duplicates=duplicates)
            manifest = dict(key=key, labels=0, molecules=len(words), seconds=elapsed,
                            total=round(time.monotonic() - start, 4),
                            minimum_free_host=headroom.minimum, staging=staging,
                            peak_cuda=int(w.torch.cuda.max_memory_allocated()), molecular_reads=counts,
                            versions=dict(numpy=np.__version__, torch=str(w.torch.__version__),
                                          cuda=str(w.torch.version.cuda),
                                          device=str(w.torch.cuda.get_device_name())),
                            roles=dict(frozen=record))
            durable(folder / 'receipt.json', manifest)
            log('Sealed', sha(folder / 'receipt.json'), len(words), elapsed)
            del payload
            w.panels = []
            gc.collect()
    log('Complete', len(work))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--request', nargs=3, action='append', required=True,
                        metavar=('SMI', 'OUTPUT', 'WIDTH'))
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--headroom', type=float, default=6.8)
    arguments = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1, user_api='blas'):
        run(Config.read(arguments.config), arguments.request, launch=arguments.launch,
            initial=arguments.headroom)


if __name__ == '__main__':
    main()
