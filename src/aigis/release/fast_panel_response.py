"""Private, persistent CPU response scorer for the calibrated and reviewed panels.

The chemistry process applies the response model's own stereochemistry policy.
Only packed bits travel to the separate torch environment. The one-entry
in-memory cache contains a digest and numeric responses on the full signed
axis. A change of ranking or coverage triggers a fresh accession lookup.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
from time import perf_counter

import numpy as np


def _prepare(scorer):
    """Materialise each fixed protein projection once in evaluation precision."""
    import torch

    with torch.inference_mode():
        for ensemble in scorer.models:
            for series in ensemble:
                for weight, net in series:
                    if net.training or net.protein.training:
                        raise ValueError("Response projection requires evaluation mode.")
                    # The checked EndpointModel consumes rel only through
                    # protein(rel). Keep the original multiplication and
                    # addition order of the receptor mixture in forward().
                    values = net.protein(net.rel)
                    if values.shape != net.target.shape or not torch.isfinite(values).all():
                        raise ValueError("Invalid static response projection.")
                    net.rel = values
                    net.protein = torch.nn.Identity().eval()


def _worker():
    """Run as a script so the torch environment need not import RDKit."""
    from research.phase20.response import MixedResponseScorer

    source, sink = sys.stdin.buffer, sys.stdout.buffer
    paths = json.loads(source.readline())
    if (set(paths) != {"original_weights", "graded_weights", "axis"}
            or not all(type(p) is str and Path(p).is_absolute() for p in paths.values())):
        raise ValueError("Invalid response installation.")
    scorer = MixedResponseScorer(**paths)
    _prepare(scorer)
    sink.write(json.dumps(scorer.accessions).encode("ascii") + b"\n")
    sink.flush()
    while header := source.read(4):
        n, = struct.unpack("<I", header)
        if not 1 <= n <= 512:
            raise ValueError("Invalid response batch.")
        raw = source.read(n * 5 * 256)
        packed = np.frombuffer(raw, dtype="u1").reshape(n, 5, 256).copy()
        # Preserve the inherited ResponseScorer.score() batch boundary.
        scores = scorer.score_packed(packed, batch_size=96)
        if scores.dtype != np.float32 or scores.shape != (n, len(scorer.accessions)):
            raise ValueError("Invalid response model result.")
        sink.write(scores.tobytes(order="C"))
        sink.flush()


class FastResponse:
    """Use inside the private chemistry worker, once per installation."""

    def __init__(self, installation, work):
        if not installation.response or not installation.auxiliary_python:
            raise ValueError("The optional response installation is required.")
        start = perf_counter()
        work = Path(work).resolve(strict=True)
        settings = installation.locations("response")
        self.clear_cache()
        self._process = proc = subprocess.Popen(
            [installation.auxiliary_python, "-B", "-P", str(Path(__file__).resolve()), "--resident"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=work, env=installation.worker_env(work),
        )
        try:
            proc.stdin.write(json.dumps(settings).encode("ascii") + b"\n")
            proc.stdin.flush()
            axis = json.loads(proc.stdout.readline())
            if not isinstance(axis, list) or len(axis) != 2607 or len(set(axis)) != len(axis):
                raise ValueError("Invalid response accession axis.")
            self.index = dict(zip(axis, range(len(axis)), strict=True))
        except BaseException:
            self.close()
            raise
        self.timings = {"response_startup": perf_counter() - start}

    def clear_cache(self):
        self._key = self._scores = None
        self.cache_hit = False

    def close(self):
        self.clear_cache()
        if self._process is not None:
            proc, self._process = self._process, None
            try:
                proc.stdin.close()
            finally:
                proc.stdout.close()
                proc.wait()

    def annotate(self, smiles, targets):
        from research.phase19.response import chemistry

        if self._process is None or self._process.poll() is not None:
            raise RuntimeError("Response worker is closed.")
        n = len(smiles)
        if n != len(targets) or n > 512:
            raise ValueError("Response input and target rows must align.")
        self.cache_hit = False
        self.timings = {}
        if not n:
            return []
        start = perf_counter()
        raw = chemistry.encode(list(smiles))
        if len(raw) != n * 5 * 256:
            raise ValueError("Invalid response fingerprint encoding.")
        key = sha256(raw).digest()
        self.timings["response_chemistry"] = perf_counter() - start
        start = perf_counter()
        if key != self._key:
            proc = self._process
            proc.stdin.write(struct.pack("<I", n) + raw)
            proc.stdin.flush()
            expected = 4 * n * len(self.index)
            payload = proc.stdout.read(expected)
            if len(payload) != expected:
                self.clear_cache()
                raise RuntimeError("The private response worker returned an incomplete result.")
            matrix = np.frombuffer(payload, dtype="f4").reshape(n, len(self.index))
            if not np.isfinite(matrix).all():
                raise ArithmeticError("Invalid response margins.")
            self._key, self._scores = key, matrix
        else:
            self.cache_hit = True
        self.timings["response_scores"] = perf_counter() - start
        return [
            [float(row[self.index[name]]) if name in self.index else None for name in names]
            for row, names in zip(self._scores, targets, strict=True)
        ]


if __name__ == "__main__":
    if sys.argv[1:] != ["--resident"]:
        raise SystemExit("This worker is reserved for the local prediction process.")
    _worker()
