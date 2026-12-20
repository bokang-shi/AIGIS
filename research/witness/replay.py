"""Replay specific_witness on all four development folds.

The two original Python environments chose different indices for some equal-mass
extra nominees. Cross-fit replay therefore restores the original neural candidate
coordinates, scores them with the saved weights, and joins by protein. A fresh fit
uses the same nomination routine for both expert types.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from aigis.phase15.witness.features import candidates, families
from aigis.phase15.witness.history import History, default_location
from aigis.phase15.witness.policy import development_policy
from aigis.phase15.witness.predict import score_panel
from aigis.phase15.witness.retrieval import search
from aigis.phase15.witness.trees import Trees
from development import frozen, load, native_search


def align(requested, proposed, values):
    match = (requested[:, :, None] == proposed[:, None, :]) & (
        requested[:, :, None] >= 0
    )
    if not match[:, :32].any(2).all():
        raise ValueError("The core 32 nominations must be identical")
    choice = match.argmax(2)
    out = values[np.arange(len(choice))[:, None], choice]
    return np.where(match.any(2)[..., None], out, np.nan)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def replay_dose(root, targets, scores, packed, block=512):
    from aigis.phase15.molecular.dose import order

    out = np.empty_like(targets)
    for i in range(0, len(targets), block):
        sl = slice(i, i + block)
        out[sl] = order(
            root,
            packed[sl],
            targets[sl],
            scores[sl],
            cohort="23",
            variant="count",
            beta=5.0,
        )
        if i % (block * 8) == 0:
            print("dose", i, "of", len(out), flush=True)
    return out


def replay(root, *, directory=None, accelerator=None, saved=False, with_dose=True):
    k = frozen(root)
    support = k / "support"
    start = time.monotonic()
    model = default_location(root) if directory is None else directory
    history = (
        History.load(model / "history.npz")
        if (model / "history.npz").is_file()
        else None
    )
    batch, history, src = load(root, history=history)
    neighbors = search(batch, history, accelerator=accelerator)
    with np.load(support / "neighbours.npz") as reference:
        for name in ("ids", "morgan", "views"):
            np.testing.assert_array_equal(getattr(neighbors[0], name), reference[name])
    print("matched chemical donors", neighbors[0].ids.size, flush=True)
    if not saved:
        import torch
        from aigis.phase15.witness.reader import Reader
        from aigis.phase15.witness.messages import MessageBank

        if not torch.cuda.is_available():
            raise RuntimeError(
                "Use --saved-readers without CUDA to replay the original bfloat16 outputs"
            )
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        cache = MessageBank(history, "cuda")

    before = np.full((len(batch), 10), -1, np.int16)
    scores = np.full(before.shape, np.nan, np.float32)
    touched = np.zeros(len(batch), np.int8)
    stats = {
        "mode": "saved reader logits" if saved else "CUDA reader checkpoints",
        "total_queries": len(batch),
        "chemical_donors": int(neighbors[0].ids.size),
        "folds": [],
    }
    for j in range(4):
        archive = support / "calibration/full" / f"fold{j}.npz"
        with np.load(archive) as z:
            index, ids = z["index"], z["ids"]
        np.testing.assert_array_equal(index, np.flatnonzero(batch.fold == j))
        policy = development_policy(support, j)
        trees = Trees(support, j)
        arms = ("donor", "rank", "selective")
        reference = {}
        readers = {}
        for arm in arms:
            with np.load(support / "neural/full" / arm / f"fold{j}.npz") as z:
                np.testing.assert_array_equal(z["index"], index)
                if arm == arms[0]:
                    net_ids = z["ids"]
                np.testing.assert_array_equal(z["ids"], net_ids)
                reference[arm] = z["v"]
            if not saved:
                readers[arm] = Reader(support, arm, "cuda", j)
        row = {
            "fold": j,
            "n": len(index),
            "different_extra_layouts": int(np.any(ids != net_ids, axis=1).sum()),
            "reader_values": 0,
            "reader_mismatch": 0,
            "max_reader_error": 0.0,
        }
        for b in range(0, len(index), 224):
            sl = slice(b, b + 224)
            selected = index[sl]
            features = batch.take(selected)
            nb = tuple(w.take(selected) for w in neighbors)
            panel = families(candidates(features, history, nb), history)
            np.testing.assert_array_equal(panel.ids, ids[sl])
            layout = net_ids[sl]
            if not saved:
                net_panel = candidates(features, history, nb, forced_ids=layout)
                messages = cache.messages(features, net_panel)
            outputs = {}
            for arm in arms:
                expected = reference[arm][sl]
                if saved:
                    values = expected
                else:
                    values = readers[arm].predict(net_panel, messages)
                    diff = np.abs(values[net_panel.valid] - expected[net_panel.valid])
                    row["reader_values"] += int(diff.size)
                    row["reader_mismatch"] += int(np.count_nonzero(diff))
                    row["max_reader_error"] = max(
                        row["max_reader_error"], float(diff.max())
                    )
                outputs[arm] = align(panel.ids, layout, values)
            result = score_panel(features, history, panel, trees, outputs, policy)
            before[selected], scores[selected] = result[:2]
            touched[selected] += 1
        print("fold", row, "elapsed", round(time.monotonic() - start, 1), flush=True)
        stats["folds"].append(row)

    if not np.all(touched == 1) or not np.isfinite(scores).all():
        raise ValueError("Missing or duplicated queries")
    with np.load(support / "reliability/orders.npz") as archive:
        truth = archive["specific_witness"]
    old = src != 2
    with np.load(support / "reliability/dose.npz") as z:
        prior = z["specific_witness_score"]
        np.testing.assert_array_equal(truth[old], z["specific_witness_order"])
    stats.update(
        pre_dose_matched_queries=int((before == truth).all(1).sum()),
        pre_dose_score_matches=int((scores[old] == prior).sum()),
        pre_dose_score_count=int(prior.size),
        max_pre_dose_error=float(np.max(np.abs(scores[old] - prior))),
        order_sha256=sha(before),
        historical_scores_sha256=sha(scores[old]),
    )
    print(
        "before dose",
        stats["pre_dose_matched_queries"],
        stats["max_pre_dose_error"],
        flush=True,
    )
    with np.load(k / "Final.npz") as archive:
        final = archive["dev_specific_witness"]
    np.testing.assert_array_equal(before[~old], final[~old])
    if with_dose:
        after = before.copy()
        after[old] = replay_dose(root, before[old], scores[old], batch.fp[old])
        stats["dose_matches"] = int((after[old] == final[old]).all(1).sum())
        stats["final_matches"] = int((after == final).all(1).sum())
        stats["final_sha256"] = sha(after)
    stats["elapsed_seconds"] = round(time.monotonic() - start, 2)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--directory", type=Path)
    parser.add_argument(
        "--native", type=Path, help="Compiled nearest.cpp, or use NumPy"
    )
    parser.add_argument("--saved-readers", action="store_true")
    parser.add_argument("--before-dose-only", action="store_true")
    parser.add_argument("--out", type=Path, help="New private JSON summary file")
    args = parser.parse_args()
    result = replay(
        args.root,
        directory=args.directory,
        accelerator=native_search(args.native) if args.native else None,
        saved=args.saved_readers,
        with_dose=not args.before_dose_only,
    )
    content = json.dumps(result, indent=2)
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(content + "\n")
    print(content)
    if (
        result["pre_dose_matched_queries"] != result["total_queries"]
        or result["max_pre_dose_error"] != 0
        or result.get("final_matches", result["total_queries"])
        != result["total_queries"]
    ):
        raise SystemExit("Replay differs from the archived selector")


if __name__ == "__main__":
    main()
