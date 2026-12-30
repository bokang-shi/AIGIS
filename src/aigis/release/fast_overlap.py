"""Reuse the same signed four-fold posterior across the two release consumers.

The projection uses the individual half-precision role values. The calibrated
ranker needs the half cast of the mean of four *single*-precision logits. Capture
the values before the projection cast. Averaging the projection itself would
silently change decisions near ties. No cross-request intermediates survive.
"""
from __future__ import annotations

from copy import copy
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np

COLUMNS = ("direct", "protein", "scrambled", "consensus", "relocated", "panel")


def signature(model):
    """Require the same six fitted models for all four roles and same ordered axis."""
    digests = [[model.digests[str(k)][name] for k in range(4)] for name in COLUMNS]
    data = json.dumps([COLUMNS, digests, model.eligible.tolist()], separators=(",", ":"))
    return sha256(data.encode("ascii")).hexdigest()


class Capture:
    """Collect the original projection's intermediate values, one tile at a time."""
    def __init__(self, session):
        self.model = session.service.post
        self.signature = signature(self.model)
        self._predict = session.priors
        self._get = self.model.get
        self.rows = None
        session.priors = self.priors

    def priors(self, fp):
        if self.rows is None:
            return self._predict(fp)
        # The original call supplies four untouched versions of each column.
        scores = {}

        def get(k, name):
            tree = self._get(k, name)
            if name not in COLUMNS:
                return tree

            def record(*args, **kwargs):
                result = tree.predict(*args, **kwargs)
                scores[k, name] = result.reshape(len(fp), 2117).astype("f")
                return result

            return SimpleNamespace(predict=record)

        try:
            self.model.get = get
            result = self._predict(fp)
        finally:
            del self.model.get
        if len(scores) != 4 * len(COLUMNS):
            raise ArithmeticError("Unexpected posterior column count.")
        combined = np.stack([np.mean([scores[k, name] for k in range(4)], axis=0, dtype="f")
                             for name in COLUMNS], axis=2).astype("f2")
        if not np.isfinite(combined).all():
            raise ArithmeticError("Invalid posterior transfer.")
        for x, row in zip(fp, combined, strict=True):
            key = x.tobytes()
            if key in self.rows and self.rows[key].tobytes() != row.tobytes():
                raise ArithmeticError("Inconsistent identical-fingerprint posterior.")
            self.rows[key] = row.copy()
        return result

    def export(self, keys):
        valid = np.array([k in self.rows for k in keys], dtype=bool)
        subset = [self.rows[k] for k in keys if k in self.rows]
        data = np.stack(subset) if subset else np.empty((0, 2117, len(COLUMNS)), "f2")
        return dict(valid=valid, posterior=data)


class Posterior:
    """Adapter consumed through the release's ordinary identity and alias guards."""
    def __init__(self, original, rows, hits):
        self.original = original
        self.loader, self.carrier = original.loader, original.carrier
        self.eligible, self.threads = original.eligible, original.threads
        self.rows, self.hits = rows, hits

    def offer(self, fp, clear, *, role, modes, batch):
        use = self.loader.authorize(fp, clear)
        positions = np.flatnonzero(use)
        keys = [fp[i].tobytes() for i in positions]
        if (role != "mean" or tuple(modes) != COLUMNS or batch != 16 or not keys
                or not all(key in self.rows for key in keys)):
            # The normal implementation handles e.g. partial overlap with
            # the independent historical identity screen.
            source = copy(self.original)
            source.loader, source.carrier = self.loader, self.carrier
            return source.offer(fp, clear, role=role, modes=modes, batch=batch)
        for lo in range(0, len(positions), batch):
            bits = fp[positions[lo:lo + batch]]
            # Keep the release's complete head scoring and position checks.
            self.carrier.project(bits, self.threads)
            self.loader._features(bits)
        posterior = np.stack([self.rows[key] for key in keys]).astype("f")
        self.hits["posterior_rows"] = len(keys)
        return SimpleNamespace(raw=posterior, positions=positions, use=use,
                               eligible=self.eligible, names=COLUMNS)


def receive(scans):
    """Only private verified packets enter this function. Check each row layout too."""
    rows, base, key = {}, [], None
    for pin, fp, summary, local, receipt, valid, data in scans:
        if key is None:
            key = receipt
        if (key != receipt or valid.dtype != np.bool_ or valid.shape != (len(fp),)
                or data.dtype != np.float16 or data.shape != (int(valid.sum()), 2117, len(COLUMNS))
                or not np.isfinite(data).all()):
            raise ValueError("Malformed posterior transfer.")
        for x, row in zip(fp[valid], data, strict=True):
            identity = x.tobytes()
            if identity in rows:
                raise ValueError("Duplicate posterior row.")
            rows[identity] = row
        base.append((pin, fp, summary, local))
    return base, key, rows
