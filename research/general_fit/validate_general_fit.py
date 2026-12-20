"""Validate the original General policy and optional development refits. Writes no models."""

import argparse
import json
from pathlib import Path

import numpy as np
from aigis.phase15.general_fit import corrections, gate, policy, trees
from aigis.phase15.general_fit.data import PANEL, SOURCES, Bank, read
from threadpoolctl import threadpool_limits


def verify_policy(bank):
    file = bank.root / "phase15_promotion_2026-12-20/locked_portable.json"
    info = json.loads(file.read_text(encoding="utf8"))
    for k in SOURCES:
        fixed = [info["prechosen"][p + "_" + k] for p in ("aigis", "fixed")]
        coeff = np.array([a["coef"] for a in fixed], "f")
        initial = policy.grid(10)
        historical = read(bank.port / f"select/{k}_choices.npz", "weights")["weights"]
        np.testing.assert_array_equal(initial, historical[: len(initial)])
        scores = [policy.engine(policy.prep(bank, k, ds), coeff, 1) for ds in PANEL]
        result = policy.statistics(coeff, scores)
        for i, row in enumerate(fixed):
            err = max(
                abs(result.loc[i, col] - v) for col, v in row["development"].items()
            )
            print(k, row["proposal"], "maximum metric difference", err)
            if err > 5.0e-5:
                raise AssertionError("Check native floating point and feature order")


def small_refits(bank):
    import lightgbm as lgb

    z = gate.train(bank)
    gold = read(bank.legacy / "regime/combined/all.npz", "train", "b")
    np.testing.assert_array_equal(z["train"], gold["train"])
    print("gate", np.max(abs(z["b"] - gold["b"])))
    np.testing.assert_allclose(z["b"], gold["b"], atol=5.0e-5, rtol=1.0e-5)
    x, y, w, cols, config = trees.design(bank, "cb", "activity")
    model = lgb.train(
        config,
        lgb.Dataset(x, label=y, weight=w, feature_name=cols),
        num_boost_round=170,
    )
    prior = lgb.Booster(model_file=str(bank.port / "cb/models/human/activity_7013.txt"))
    actual = model.predict(x, raw_score=True, num_threads=1)
    expected = prior.predict(x, raw_score=True, num_threads=1)
    print("activity trees", np.max(np.abs(actual - expected)))
    np.testing.assert_allclose(actual, expected, atol=1.0e-6)
    d = corrections.populations(bank)
    a, fields = corrections.basis(bank, "cb", "global")
    b, models = corrections.coefficients(a, d, "all", "global")
    ref = read(bank.port / "correction/cb_global.npz")
    np.testing.assert_array_equal(ref["models"], models)
    np.testing.assert_array_equal(ref["fields"], fields)
    print("paired correction", np.max(np.abs(b - ref["coeff"][-1])))
    np.testing.assert_allclose(b, ref["coeff"][-1], atol=1.0e-5, rtol=1.0e-5)


def check_inputs(bank, device):
    import torch
    from aigis.phase15._stack.portable_select import features0
    from aigis.phase15._stack.portbank import rows
    from aigis.phase15._stack.portmix import matrix0
    from aigis.phase15.general_fit import rebuild as rb

    n = 192 if torch.device(device).type == "cuda" else 16
    for ds in ("calib", *PANEL):
        early = ds == "calib"
        fp = bank.features(ds)
        tags = None if early else rb._source_tags(bank, ds, len(fp))
        for k in SOURCES:
            base = bank.port / k / ds
            models = rb.direct_models(bank.root, k, early, device)
            z = read(base / "index.npz")
            selected = z["q"] < n
            q, t = z["q"][selected], z["t"][selected]
            h = {
                s: {
                    name: value[:n]
                    for name, value in read(
                        bank.legacy / f"analogues/hits/{s}/{ds}.npz"
                    ).items()
                }
                for s in ("B", "C", "P21" if early else "P23")
            }
            scores = {key: u[:n] for key, u in rb.raw(models, fp[:384], device).items()}
            ids, cols, _, pr = rows(k, early, scores, h, q, t)
            expected = z["ids"][:n]
            overlap = sum(
                len(np.intersect1d(a, b)) for a, b in zip(expected, ids, strict=True)
            )
            print(
                ds,
                k,
                "membership",
                overlap,
                "of",
                n * 96,
                "probe error",
                np.max(abs(pr - z["probe"][selected])),
            )
            if overlap < 0.99 * n * 96:
                raise AssertionError("Mismatch in the nomination set")
            np.testing.assert_allclose(
                pr, z["probe"][selected], atol=0.025, rtol=1.0e-4
            )
            del models
            if early:
                continue
            x = np.load(base / "main.npy", mmap_mode="r")[:n]
            g = rb._gate(bank, fp[:n], tags[:n])
            score = rb._tree_scores(bank.port, k, cols)
            pref = rb._preference(bank.port, k, cols)
            broad, _ = rb._auxiliary(bank, fp[:512], z["ids"][:512], q, t, device)
            broad = {s: v[:n] for s, v in broad.items()}
            u, c = matrix0(score(x), x, cols, g)
            features = features0(u, x, cols, *pref(x, tags[:n]), broad)
            data = read(bank.port / f"select/{k}_{ds}.npz", "x", "c")
            print("selector maximum error", np.max(np.abs(features - data["x"][:n])))
            np.testing.assert_allclose(c, data["c"][:n], atol=1.0e-5)
            np.testing.assert_allclose(features, data["x"][:n], atol=0.025, rtol=1.0e-4)
            del data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--inputs", action="store_true")
    parser.add_argument("--small-refits", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    bank = Bank(args.root)
    bank.bind()
    with threadpool_limits(1):
        verify_policy(bank)
        if args.small_refits:
            small_refits(bank)
        if args.inputs:
            from aigis.phase15.molecular.encoders import matmul

            with matmul("high" if args.device.startswith("cuda") else "highest"):
                check_inputs(bank, args.device)
