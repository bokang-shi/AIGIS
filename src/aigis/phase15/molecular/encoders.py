"""Frozen CheMeleon-6 and MoLFormer-11 forwards from the pinned encoder weights.

No remote model code runs. The atom/bond ordering matches Chemprop v2.3.1 and the
network inputs match the largest-fragment route used for the Phase XV challenge.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .assets import Assets, sha256

GRAPH_SHA256 = "c376624d3407204e780a0ed13a9ac097cc9bb1c13ef89cdbc633c1715c183651"
LANGUAGE_SHA256 = "0795977fe7192c4acdaf052f0e8464af57bc4bb59211271c5e61aaba2637b9c6"
TOKENIZER_SHA256 = "3df1f2219653c44fac9fa03b7f788b372eb2544ecc176737bb9aca8411b471a5"


@dataclass(frozen=True)
class Features:
    """Bit-packed little-endian fingerprints and two unnormalised frozen states."""

    packed: np.ndarray
    graph: np.ndarray
    text: np.ndarray
    valid: np.ndarray

    def __post_init__(self):
        n = len(self.packed)
        if self.packed.shape != (n, 5, 256) or self.packed.dtype != np.uint8:
            raise ValueError("Expected five 2048-bit views")
        if (
            self.graph.shape != (n, 2048)
            or self.text.shape != (n, 768)
            or self.valid.shape != (n,)
        ):
            raise ValueError("Unaligned frozen embeddings")
        if not np.isfinite(self.graph).all() or not np.isfinite(self.text).all():
            raise ValueError("Non-finite embedding")

    def __len__(self):
        return len(self.packed)

    def take(self, index):
        return Features(
            *(v[index] for v in (self.packed, self.graph, self.text, self.valid))
        )


@contextmanager
def matmul(policy):
    """Use a local precision policy and restore the caller's settings."""
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision(policy)
        yield
    finally:
        torch.set_float32_matmul_precision(old)


def structures(smiles):
    from rdkit import Chem, DataStructs

    from aigis._molecule import clean_smiles, fingerprints

    if isinstance(smiles, str):
        smiles = [smiles]
    molecules = []
    words = []
    packed = []
    for row, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(clean_smiles(s))
        if not mol or not mol.GetNumAtoms():
            raise ValueError(f"Invalid SMILES at row {row}")
        parent = max(
            Chem.GetMolFrags(mol, asMols=True), key=lambda m: m.GetNumHeavyAtoms()
        )
        canonical = Chem.MolToSmiles(parent, isomericSmiles=True)
        molecules.append(Chem.MolFromSmiles(canonical))
        words.append(Chem.MolToSmiles(parent, isomericSmiles=False))
        packed.append(
            [
                np.frombuffer(DataStructs.BitVectToBinaryText(fp), np.uint8)
                for fp in fingerprints(canonical)
            ]
        )
    if not molecules:
        raise ValueError("At least one SMILES is required")
    return np.asarray(packed, np.uint8), molecules, words


def atom_bond_inputs(molecules):
    """The last category in each atomic field is reserved for an unknown value."""
    from rdkit.Chem import BondType as B
    from rdkit.Chem import HybridizationType as H

    groups = [
        [*range(1, 37), 53],
        list(range(6)),
        [-1, -2, 1, 2, 0],
        list(range(4)),
        list(range(5)),
        [H.S, H.SP, H.SP2, H.SP2D, H.SP3, H.SP3D, H.SP3D2],
    ]
    columns = []
    offset = 0
    for values in groups:
        columns.append(
            ({v: offset + i for i, v in enumerate(values)}, offset + len(values))
        )
        offset += len(values) + 1
    types = {B.SINGLE: 1, B.DOUBLE: 2, B.TRIPLE: 3, B.AROMATIC: 4}
    atoms = []
    bonds = []
    edges = []
    index = []
    for row, mol in enumerate(molecules):
        start = len(atoms)
        for a in mol.GetAtoms():
            x = np.zeros(72, "f")
            for v, (lookup, unknown) in zip(
                (
                    a.GetAtomicNum(),
                    a.GetTotalDegree(),
                    a.GetFormalCharge(),
                    int(a.GetChiralTag()),
                    a.GetTotalNumHs(),
                    a.GetHybridization(),
                ),
                columns,
                strict=True,
            ):
                x[lookup.get(v, unknown)] = 1.0
            x[70] = a.GetIsAromatic()
            x[71] = 0.01 * a.GetMass()
            atoms.append(x)
            index.append(row)
        for bond in mol.GetBonds():
            x = np.zeros(14, "f")
            if bond.GetBondType() in types:
                x[types[bond.GetBondType()]] = 1.0
            x[5] = bond.GetIsConjugated()
            x[6] = bond.IsInRing()
            x[7 + min(6, int(bond.GetStereo()))] = 1.0
            bonds.append(x)
            i = start + bond.GetBeginAtomIdx()
            j = start + bond.GetEndAtomIdx()
            edges.extend(((i, j), (j, i)))
    return (
        np.asarray(atoms, "f"),
        np.asarray(bonds, "f").reshape(-1, 14),
        np.asarray(edges, np.int64).reshape(-1, 2).T,
        np.asarray(index, np.int64),
    )


def load_graph(assets, device):
    path = assets.graph / "chemeleon_mp.pt"
    if sha256(path) != GRAPH_SHA256:
        raise ValueError("Unexpected CheMeleon checkpoint")
    state = torch.load(path, map_location=device, weights_only=True)["state_dict"]
    return tuple(
        state[k] for k in ("W_i.weight", "W_h.weight", "W_o.weight", "W_o.bias")
    )


@torch.inference_mode()
def graph_layer6(inputs, weights):
    wi, wh, wo, bo = weights
    x, e, edges, index = (torch.as_tensor(a, device=wi.device) for a in inputs)
    i, j = edges.long()
    index = index.long()
    initial = F.linear(torch.cat([x[i], e.repeat_interleave(2, dim=0)], 1), wi)
    h = initial.relu()
    reverse = torch.arange(len(i), device=x.device) ^ 1
    for depth in range(1, 7):
        msg = h.new_zeros((len(x), h.shape[1])).index_add_(0, j, h)
        if depth < 6:
            h = (F.linear(msg[i] - h[reverse], wh) + initial).relu_()
    atoms = F.linear(torch.cat([x, msg], 1), wo, bo).relu()
    counts = torch.bincount(index)
    pooled = atoms.new_zeros((len(counts), atoms.shape[1])).index_add_(0, index, atoms)
    return pooled / counts[:, None]


def graph_block(path, rows, weights, batch=96):
    """Encode only the requested W rows, preserving their order and bond reversals."""
    with np.load(path, allow_pickle=False) as z:
        a = z["a"]
        b = z["b"]
        vt, et = z["vt"], z["et"]
        atoms = np.column_stack(
            [np.unpackbits(vt, axis=1, count=71, bitorder="little"), z["mass"]]
        ).astype("f")
        bonds = np.unpackbits(et, axis=1, count=14, bitorder="little").astype("f")
        edges = z["bond"]

    def offsets(start, counts):
        group = np.repeat(np.arange(len(start)), counts)
        base = np.cumsum(counts) - counts
        return start[group] + np.arange(len(group)) - base[group], group, base

    for i in range(0, len(rows), batch):
        ids = rows[i : i + batch]
        aa, ii, origin = offsets(a[ids], a[ids + 1] - a[ids])
        ee, jj, _ = offsets(b[ids], b[ids + 1] - b[ids])
        local = edges[:, ee] + (origin - a[ids])[jj]
        data = (atoms[aa], bonds[ee[::2] // 2], local, ii)
        yield ids, graph_layer6(data, weights)


class Language:
    """Deterministic rotary random-feature attention pooled after transformer block 11."""

    def __init__(self, assets, device):
        from safetensors.torch import load_file
        from tokenizers import Tokenizer

        weights = assets.language / "model.safetensors"
        tokens = assets.language / "tokenizer.json"
        if sha256(weights) != LANGUAGE_SHA256 or sha256(tokens) != TOKENIZER_SHA256:
            raise ValueError("Unexpected MoLFormer checkpoint or tokenizer")
        self.device = torch.device(device)
        self.tokenizer = Tokenizer.from_file(str(tokens))
        self.w = {
            k.removeprefix("molformer."): v
            for k, v in load_file(str(weights), device=str(self.device)).items()
            if k.startswith("molformer.")
        }
        freq = torch.arange(202)[:, None] * (
            1.0 / (10000.0 ** (torch.arange(0, 64, 2).float() / 64))
        )
        phase = torch.cat([freq, freq], dim=1)
        self.cos = phase.cos().to(device)
        self.sin = phase.sin().to(device)
        self.qkv = []
        for i in range(11):
            base = f"encoder.layer.{i}.attention.self."
            self.qkv.append(
                tuple(
                    torch.cat(
                        [
                            self.w[base + field + "." + key]
                            for field in ["query", "key", "value"]
                        ]
                    )
                    for key in ["weight", "bias"]
                )
            )

    def rotate(self, q):
        a, b = q.chunk(2, -1)
        return (
            q * self.cos[: q.shape[2]] + torch.cat([-b, a], -1) * self.sin[: q.shape[2]]
        )

    def forward(self, ids):
        n = len(ids)
        length = max(map(len, ids))
        tok = torch.tensor(
            [row + [2] * (length - len(row)) for row in ids], device=self.device
        )
        x = self.w["embeddings.word_embeddings.weight"][tok]
        mask = (tok != 2).float()

        def linear(z, key):
            return F.linear(z, self.w[key + ".weight"], self.w[key + ".bias"])

        def norm(z, key):
            return F.layer_norm(
                z, (768,), self.w[key + ".weight"], self.w[key + ".bias"], 1.0e-12
            )

        for j, (w, b) in enumerate(self.qkv):
            block = f"encoder.layer.{j}."
            attn = block + "attention."
            q, k, v = (
                F.linear(x, w, b).reshape(n, length, 3, 12, 64).permute(2, 0, 3, 1, 4)
            )
            omega = self.w[attn + "self.feature_map.weight"]
            query = F.relu(self.rotate(q) @ omega)
            key = F.relu(self.rotate(k) @ omega) * mask[:, None, :, None]
            num = query @ (key.transpose(-2, -1) @ v)
            den = query @ key.sum(2).unsqueeze(-1)
            h = (num / den.clamp_min(1.0e-6)).transpose(1, 2).reshape(n, length, -1)
            x = norm(x + linear(h, attn + "output.dense"), attn + "output.LayerNorm")
            hidden = F.gelu(linear(x, block + "intermediate.dense"))
            x = norm(
                x + linear(hidden, block + "output.dense"), block + "output.LayerNorm"
            )
        return (x * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)

    @torch.inference_mode()
    def __call__(self, words):
        unique, back = np.unique(words, return_inverse=True)
        # Single-word encoding avoids allocating a tokenizer worker pool for small batches.
        ids = [self.tokenizer.encode(word).ids for word in unique.tolist()]
        unknown = self.tokenizer.token_to_id("<unk>")
        selected = sorted(
            [j for j, x in enumerate(ids) if 2 < len(x) <= 202 and unknown not in x],
            key=lambda j: len(ids[j]),
        )
        out = torch.zeros((len(unique), 768), device=self.device)
        for start in range(0, len(selected), 96):
            group = selected[start : start + 96]
            out[group] = self.forward([ids[j] for j in group])
        return out[torch.as_tensor(back.reshape(-1), device=self.device)]


class Encoders:
    def __init__(self, root, device="cpu"):
        self.assets = Assets(root)
        self.graph = load_graph(self.assets, device)
        self.text = Language(self.assets, device)

    @torch.inference_mode()
    def __call__(self, smiles):
        packed, molecules, words = structures(smiles)
        with matmul("highest"):
            graph = torch.cat(
                [
                    graph_layer6(atom_bond_inputs(molecules[j : j + 96]), self.graph)
                    for j in range(0, len(molecules), 96)
                ]
            )
            text = self.text(words)
        return Features(
            packed, graph.cpu().numpy(), text.cpu().numpy(), np.ones(len(words), bool)
        )


def encode_smiles(root, smiles, device="cpu"):
    """Encode a SMILES string or iterable. Invalid rows raise before any prediction."""
    return Encoders(root, device)(smiles)
