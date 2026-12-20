"""Private file layout. Only catalogue metadata is read from the competition registry."""

import csv
import hashlib
from pathlib import Path

import numpy as np

TARGETS = 2637
VIEWS = ("r2", "feat", "path", "pairs", "torsion")


def read(file, *keys):
    """Load only requested columns. Prediction never needs a stored outcome array."""
    with np.load(file, allow_pickle=False) as z:
        return {key: z[key] for key in (keys or z.files)}


def sha256(path):
    with open(path, "rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


class Assets:
    def __init__(self, root, *, model_dir=None):
        self.root = Path(root)
        self.pursuit = self.root / "phase11/2026-12-12/pursuit"
        self.graph = self.pursuit / "molecules/CheMeleon"
        self.language = self.pursuit / "molecules/MoLFormer"
        self.expansion = self.root / "phase12_expansion_2026-12-16"
        self.vectors = self.expansion / "represent/vectors"
        self.outputs = self.root / "phase13_2026-12-18/competition/outputs"
        self.w = self.outputs / "breadth"
        self.catalogue = self.outputs / "ppb36/axes.tsv"
        self.prior = self.root / "phase14_2026-12-19/fusion"
        self.work = self.root / "phase15_2026-12-19"
        self.mol = self.work / "molecular"
        self.fusion = self.work / "fusion"
        self.models = Path(model_dir) if model_dir is not None else self.fusion
        self.frozen = (
            Path(model_dir) if model_dir is not None else self.mol
        ) / "fusion01"
        self.w_graph = self.mol / "w_input"

    def axis(self):
        with self.catalogue.open(encoding="utf8") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        if [int(row["t"]) for row in rows] != list(range(TARGETS)):
            raise ValueError("Catalogue is not aligned to the 2,637-protein model axis")
        shared = np.array([r["both"] == "True" for r in rows])
        if shared.sum() != 2117:
            raise ValueError("This predictor uses the 2,117 shared proteins")
        ids = np.array([int(row["global_id"]) for row in rows])
        if len(np.unique(ids[shared])) != 2117:
            raise ValueError("Duplicate target identifiers")
        eligible = np.flatnonzero(shared)
        return shared, eligible[np.argsort(ids[eligible])], [r["target"] for r in rows]

    def parents(self, group):
        if group == "23":
            a = read(self.prior / "broad23.npz", "wide_rank__both")["wide_rank__both"][
                :, :30
            ]
            b = read(self.prior / "general23.npz", "aigis_expand__both")[
                "aigis_expand__both"
            ][:, :30]
            return a, b
        if group == "public_dev":
            return tuple(
                read(self.prior / "general34.npz", "wide_rank", "aigis_expand").values()
            )
        if group == "blind":
            return tuple(
                read(
                    self.prior / "external_inputs.npz", "wide_rank", "aigis_expand"
                ).values()
            )
        raise ValueError("Unknown molecular query cache")

    def joint(self, era):
        return self.models / "joint/shared" / era / "cycle1.pt"

    def adapter(self, era, tag):
        return self.models / "adapt" / tag / era / "model.pt"

    def teacher(self, era):
        return self.w / "models" / era / "competitive_7153/model.pt"


def inventory(root, *, early=False, replay=False, training=False, blind=False):
    """Yield required local paths. No files are downloaded, fitted or changed."""
    a = Assets(root)
    era = "early" if early else "all"
    yield a.catalogue
    yield a.graph / "chemeleon_mp.pt"
    yield a.language / "model.safetensors"
    yield a.language / "tokenizer.json"
    yield a.frozen / "model.pt"
    yield a.mol / "mapping.npz"
    yield a.joint(era)
    yield a.adapter(era, "coupled")
    yield a.adapter(era, "hard")
    yield a.teacher(era)
    yield a.w / "table.npz"
    yield a.w / era / "links.npz"
    yield a.graph / "encoded/layer6.npy"
    yield a.w_graph / "observations.npz"
    for lane in ["C", "P23"]:
        yield a.outputs / f"study_context/{lane}.npz"
        yield a.outputs / f"local/{lane}/matrix.npy"
    for i in range(0, 743295, 2048):
        yield a.w_graph / f"{i:06d}.npz"
    blocks = read(a.mol / "mapping.npz", "pat")["pat"]
    for i in np.unique(blocks // 2048) * 2048:
        yield a.vectors / f"{i:06d}.npz"
    if training:
        yield a.expansion / "library_C.npz"
        yield a.expansion / "library_P21.npz"
        yield a.outputs.parent.parent / "reference21/inputs.npz"
        yield a.outputs.parent.parent / "reference21/molecule.npz"
        early_idx = read(a.outputs.parent.parent / "reference21/inputs.npz", "pat")[
            "pat"
        ]
        early_ids = read(a.expansion / "library_P21.npz", "id")["id"][early_idx]
        yield a.expansion / "library_P23.npz"
        yield a.expansion / "drugmatrix/allowP.npz"
        yield a.expansion / "assay_evidence/thresholds.npz"
        yield a.outputs.parent.parent / "contrast/molecule.npz"
        yield a.language / "extension/layer11.npy"
        for name in VIEWS:
            yield a.pursuit / f"pretrain/packed_{name}.npy"
        for i in (
            np.unique(
                np.r_[early_ids, read(a.mol / "mapping.npz", "patid")["patid"]] // 4096
            )
            * 4096
        ):
            yield a.expansion / f"chem/{i:07d}.npz"
        for i in (
            np.unique(read(a.w_graph / "observations.npz", "raw")["raw"] // 8192) * 8192
        ):
            yield a.w / f"blocks/{i:07d}.npz"
    if blind:
        yield a.prior / "external_inputs.npz"
        yield a.frozen / "readout.npz"
        for file in ("index.npz", "hidden.npy", "spread.npy"):
            yield a.frozen / "blind" / file
        yield a.fusion / "blind_coords.npz"
        for stem in ("blind_graph", "blind_w_graph"):
            for suffix in ("npy", "json"):
                yield a.mol / f"dense/{stem}.{suffix}"
        for k in range(0, 107869, 2048):
            yield a.mol / f"representation/blind/graph{k:06d}.npz"
            yield a.mol / f"representation/blind/inputs{k:06d}.npz"
        for k in (
            np.unique(
                read(a.frozen / "blind/index.npz", "original")["original"] // 1024
            )
            * 1024
        ):
            yield a.outputs / f"ppb36/features/{k:06d}.npz"
    if replay:
        group = "public_dev" if early else "23"
        for file in ("index.npz", "hidden.npy", "spread.npy"):
            yield a.frozen / group / file
        yield a.frozen / "readout.npz"
        if early:
            yield a.prior / "general34.npz"
        else:
            yield a.prior / "general23.npz"
            yield a.prior / "broad23.npz"
        for filename in (
            "dev_graph.npz",
            "dev_w_graph.npz",
            "dev_extra_graph.npy",
            "dev_extra_w_graph.npy",
        ):
            yield a.mol / "dense" / filename
        yield a.fusion / "dev_extra.npz"
        yield a.joint(era).with_name("pred1.npz")
        for name in ["coupled", "hard"]:
            yield a.adapter(era, name).with_name("prediction.npz")
        yield a.fusion / "combined_anchor.npz"
