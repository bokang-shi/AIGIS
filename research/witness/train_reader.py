"""Refit the attention reader on cross-fitted historical donor features."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F

from aigis.phase15.witness.features import candidates, extract
from aigis.phase15.witness.messages import MessageBank, feature_order
from aigis.phase15.witness.reader import Reading, precision, reader_file


def configuration(arm):
    config = dict(
        arm=arm,
        width=112,
        relation=32,
        groups=4,
        layers=1,
        drop=0.19,
        edge=0.18,
        lr=0.00245,
        decay=0.097,
        epochs=13,
        batch=224,
        prior=0.68,
        budget=0.31,
        front=0.78,
        match=0.38,
        vs=0.45,
        weak=1.42,
        distant=0.27,
        seed=58241,
        use="link",
        weigh=[1.0, 2.0, 1.7],
        factor=0.46,
    )
    changes = {
        "donor": {},
        "rank": dict(
            use="both",
            prior=0.32,
            front=1.6,
            budget=0.18,
            epochs=16,
            match=0.20,
            vs=0.18,
            weak=1.15,
            width=160,
            seed=8025,
        ),
        "selective": dict(
            use="both",
            prior=0.76,
            front=0.52,
            budget=0.40,
            match=1.3,
            vs=1.38,
            weak=2.2,
            epochs=14,
            seed=7262,
        ),
    }
    config.update(changes[arm])
    return config


def tensors(batch, history, src, neighbors, device, *, fold=None):
    bank = MessageBank(history, device)
    n = len(batch)
    data = {}
    for start in range(0, n, 192):
        rows = np.arange(start, min(start + 192, n))
        block = batch.take(rows)
        panel = candidates(
            block,
            history,
            tuple(nb.take(rows) for nb in neighbors),
            excluded_fold=-1 if fold is None else fold,
        )
        if not data:
            keys, width = feature_order(panel)
            data.update(names=keys, width=width)
            shape = (n, 46)
            for field in ("valid", "sparse"):
                data[field] = torch.empty(shape, dtype=torch.bool, device=device)
            for field in ("gold", "weak"):
                data[field] = torch.empty(shape, dtype=torch.float, device=device)
            data["x"] = torch.empty(
                (*shape, len(keys)), dtype=torch.float, device=device
            )
            data["edge"] = torch.empty(
                (*shape, 12, 32), dtype=torch.half, device=device
            )
        keep = slice(start, start + len(rows))
        data["x"][keep] = bank.on(panel.matrix(keys))
        data["valid"][keep] = bank.on(panel.valid)
        data["sparse"][keep] = bank.on(history.support[panel.ids] <= 25)
        data["gold"][keep] = bank.on(
            extract(history.pos[rows], panel.ids) * panel.valid
        )
        data["weak"][keep] = bank.on(
            extract(history.neg[rows], panel.ids) * panel.valid
        )
        data["edge"][keep] = bank.messages(block, panel)
    train = bank.on(batch.fold != (-1 if fold is None else fold))
    data["train"] = torch.where(train)[0]
    data["active"] = bank.on(history.npos).float()
    data["early"] = bank.on(batch.distance["distW"] < 0.35)
    data["source"] = bank.on(src).long()
    del bank
    valid_train = data["x"][data["valid"] & train[:, None]]
    data["center"] = valid_train.mean(0)
    data["scale"] = valid_train.std(0).clamp_min(0.075)
    del valid_train
    data["prior"] = data["x"][:, :, [keys.index("anchor"), keys.index("order")]]
    data["x"].sub_(data["center"]).div_(data["scale"]).clamp_(-6.0, 6.0)
    if not torch.isfinite(data["x"]).all() or not torch.isfinite(data["edge"]).all():
        raise ValueError("Nonfinite donor training features")
    return data


def loss(outputs, data, rows, config):
    """Set membership, conditional pharmacology, panel preference and early retrieval."""
    member, order, report, condition = outputs
    y, w = data["gold"][rows], data["weak"][rows]
    valid = data["valid"][rows]
    count = data["active"][rows]
    observed = y + w
    amount = count.clamp_min(1.0)
    factor = amount ** (-config["factor"])
    sparse = (data["sparse"][rows] * y).sum(1) / amount
    emphasis = 1.0 + config["distant"] * (
        0.54 * sparse + 0.48 * data["early"][rows].float()
    )

    def bce(logits, target, weights):
        return (
            F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            * weights
        ).sum(1)

    member_loss = bce(member, y, valid * (1.0 + w * (config["weak"] - 1.0)))
    report_loss = bce(report, observed, valid)
    response_loss = bce(condition, y, observed) / observed.sum(1).clamp_min(1.0).sqrt()

    def ranked(temperature):
        z = order / temperature
        competitors = z.masked_fill(~valid | (y > 0), -100.0).logsumexp(1, keepdim=True)
        return (F.softplus(competitors - z) * y).sum(1) / amount

    first = ranked(1.0) + 0.24 * ranked(0.55)
    z = (0.55 * condition + 0.45 * order).masked_fill(~valid, -60.0)
    rival = z.masked_fill(w < 0.5, -100.0).logsumexp(1, keepdim=True)
    preference = (F.softplus(rival - z) * y).sum(1) / amount
    boundary = (
        member.detach()
        .masked_fill(~valid, -70.0)
        .topk(11, dim=1)
        .values[:, 9:11]
        .mean(1, keepdim=True)
    )
    budget = (F.softplus((boundary - member) * 1.55) * y).sum(1) / amount
    main = (count > 0).float() * (
        member_loss * factor + config["front"] * first + config["budget"] * budget
    )
    out = (
        main
        + 0.38 * report_loss * factor
        + config["match"] * response_loss
        + config["vs"] * preference
    )
    return (out * emphasis * data["weights"][rows]).mean()


def fit(data, directory, *, arm="donor", fold=None):
    device = data["x"].device
    cfg = configuration(arm)
    j = 4 if fold is None else fold
    seed = cfg["seed"] + j * 10101
    torch.manual_seed(seed)
    path = reader_file(directory, arm, fold)
    if path.is_file():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    model = Reading(len(data["names"]), data["width"], cfg).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["decay"],
        fused=device.type == "cuda",
    )
    train = data["train"]
    size = cfg["batch"]
    steps = math.ceil(len(train) / size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=cfg["lr"],
        epochs=cfg["epochs"],
        steps_per_epoch=steps,
        pct_start=0.16,
        div_factor=12,
        final_div_factor=12,
    )
    data["weights"] = torch.tensor(cfg["weigh"], device=device)[data["source"]]
    curve = []
    for epoch in range(cfg["epochs"]):
        model.train()
        losses = []
        for rows in train[torch.randperm(len(train), device=device)].split(size):
            opt.zero_grad(set_to_none=True)
            with precision(device):
                pred = model(
                    data["x"][rows],
                    data["valid"][rows],
                    data["edge"][rows],
                    data["prior"][rows],
                )
            value = loss(pred, data, rows, cfg)
            value.backward()
            losses.append(value.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.1)
            opt.step()
            schedule.step()
        risk = torch.stack(losses).mean().item()
        if not math.isfinite(risk):
            raise ValueError("Diverged donor fit")
        curve.append(risk)
        print("epoch", epoch + 1, "training loss", round(risk, 6), flush=True)
    checkpoint = dict(
        c=cfg,
        j=j,
        mode="full",
        seed=seed,
        names=data["names"],
        parameters=model.state_dict(),
        center=data["center"],
        scale=data["scale"],
        dimensions=data["width"],
        loss=curve,
    )
    tmp = path.with_suffix(".part")
    torch.save(checkpoint, tmp)
    tmp.rename(path)
    return curve
