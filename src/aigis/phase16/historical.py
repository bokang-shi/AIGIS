"""Apply the fitted historical witness before any exchange of query predictions."""

import json
from pathlib import Path

import numpy as np


def witness_block(batch, model, *, forced_ids=None):
    """Return the full candidate panel, including the response margin before selection."""
    from ..phase15.witness.features import candidates, families
    from ..phase15.witness.messages import MessageBank
    from ..phase15.witness.policy import accept, correction_terms
    from ..phase15.witness.retrieval import search

    history = model.history
    neighbors = search(batch, history)
    panel = families(
        candidates(
            batch, history, neighbors, supply=model.supply, forced_ids=forced_ids
        ),
        history,
    )
    reader = MessageBank(history, model.device, neighbors[0].ids)
    donor = model.reader.predict(panel, reader.messages(batch, panel))
    estimates = model.trees.predict(panel)
    terms = correction_terms(batch, history, panel, estimates, {"donor": donor})
    entry, front, _ = accept(batch, panel, terms, model.policy)
    response = np.zeros_like(entry)
    response[panel.valid] = estimates["margin_response"]
    scores = np.stack([entry, front], -1)
    scores[~panel.valid] = -1e4
    if not np.array_equal(panel.ids[:, :32], batch.core):
        raise RuntimeError("The history stage changed the base target coordinates")
    return panel.ids.astype("i2"), scores.astype("f"), response.astype("f")


def history_features(batch, model):
    """Fetch labelled evidence exclusively from the supplied historical training bank."""
    if not model.history.eligible[batch.t].all():
        raise ValueError("Candidates outside the historical target catalogue")
    blocks = [
        witness_block(batch.take(np.arange(i, min(i + 96, len(batch)))), model)
        for i in range(0, len(batch), 96)
    ]
    return dict(
        zip(
            ("history_ids", "history_logits", "history_response"),
            (np.concatenate(x) for x in zip(*blocks, strict=True)),
            strict=True,
        )
    )


def read_policy(path):
    """The series model fitted with history has different coefficients from the 32-target model."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("version") != 1 or config.get("anchor") != "specific_witness":
        raise ValueError("Expected a series policy fitted with specific_witness")
    w = np.asarray(config["coeff"], "f")
    beta = float(config["dose"])
    if (
        w.shape != (2, 32)
        or not np.isfinite(w).all()
        or not np.isfinite(beta)
        or beta < 0
    ):
        raise ValueError("Invalid coefficients or dose correction in history policy")
    return w, beta
