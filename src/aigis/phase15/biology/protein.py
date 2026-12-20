"""Prepare the six protein-only matrices on the frozen 2,637-target axis."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from ._graph import RELATIONS
from ._resources import axis, competition, read, tissue
from .prepare import verify


def align_views(matrices, idx):
    """Gather global receiver columns or use an already square, index-checked panel.

    Rows are already in target order. A rectangular array must span all global
    receiver positions. A square array uses the target order on both axes.
    """
    idx = np.asarray(idx)
    if (
        idx.ndim != 1
        or idx.dtype.kind not in "iu"
        or len(np.unique(idx)) != len(idx)
        or not len(idx)
        or idx.min() < 0
    ):
        raise ValueError("Expected distinct global protein positions.")
    if not np.array_equal(matrices["idx"], idx):
        raise ValueError("Donor rows differ from the frozen target order.")
    out = {"idx": idx.astype(np.int32)}
    for key in RELATIONS:
        field = "path" if key == "pathway" and "pathway" not in matrices else key
        matrix = matrices[field]
        if matrix.ndim != 2 or matrix.shape[0] != len(idx):
            raise ValueError(f"Unexpected {key} matrix size.")
        if matrix.shape[1] != len(idx):
            if matrix.shape[1] <= idx.max():
                raise ValueError(f"{key} does not span the full receiver index.")
            matrix = matrix[:, idx]
        if not np.all(np.isfinite(matrix)) or np.any(np.diag(matrix) != 0):
            raise ValueError(f"Invalid {key} matrix or nonzero self-links.")
        out[key] = np.ascontiguousarray(matrix, dtype="f")
    return out


def _table(processed, name, columns, **kwargs):
    import pandas as pd

    return pd.read_table(
        processed / (name + ".tsv.gz"),
        keep_default_na=False,
        usecols=list(columns),
        **kwargs,
    )


def _sequences(processed, uniprot, accessions):
    from Bio import SeqIO

    digests = _table(
        processed, "uniprot_sequence_md5", ("uniprot_accession", "sequence_md5")
    )
    expected = digests.set_index("uniprot_accession").sequence_md5.to_dict()
    seq = {}

    def accept(key, value):
        if (
            key in expected
            and hashlib.md5(value.encode("ascii"), usedforsecurity=False).hexdigest()
            == expected[key].lower()
        ):
            seq[key] = value

    with gzip.open(uniprot / "UP000005640_9606.fasta.gz", "rt") as stream:
        for record in SeqIO.parse(stream, "fasta"):
            accept(record.id.split("|")[1], str(record.seq))
    for record in SeqIO.parse(str(processed / "target_sequences.fasta"), "fasta"):
        accept(record.id, str(record.seq))
    if not set(accessions).issubset(seq):
        reading = False
        accession = None
        with gzip.open(uniprot / "UP000005640_9606.dat.gz", "rt") as stream:
            for line in stream:
                if line.startswith("AC   ") and accession is None:
                    accession = line[5:].split(";")[0]
                elif line.startswith("SQ   ") and accession not in seq:
                    reading = True
                    parts = []
                elif line.startswith("//"):
                    if reading:
                        accept(accession, "".join(parts))
                    reading, accession = False, None
                elif reading:
                    parts.append("".join(line.split()))
    if not set(accessions).issubset(seq):
        raise ValueError("Could not reproduce the frozen protein sequence checksums.")
    return [seq[accession] for accession in accessions]


def _annotations(processed, name, lookup):
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfTransformer

    fields = {
        "family": (
            "domain_family_human_annotations",
            "annotation_id",
            ["source_database"],
        ),
        "mf": ("go_molecular_function_human", "go_id", ["qualifier"]),
        "pathway": ("reactome_all_levels_human", "pathway_id", []),
    }
    filename, key, extra = fields[name]
    table = _table(processed, filename, ("uniprot_accession", key, *extra))
    if "qualifier" in table:
        table = table[~table.qualifier.str.contains("NOT")]
    if "source_database" in table:
        table = table[table.source_database.isin(["InterPro", "Pfam"])]
    table = table[table.uniprot_accession.isin(lookup) & table[key].ne("")]
    table = table.drop_duplicates(["uniprot_accession", key])
    row = table.uniprot_accession.map(lookup).to_numpy()
    col = pd.factorize(table[key])[0]
    matrix = csr_matrix(
        (np.ones(len(row), "f"), (row, col)), shape=(len(lookup), col.max() + 1)
    )
    return TfidfTransformer().fit_transform(matrix).astype("f")


def _similarity(matrix, ids):
    """Match the training multiplication order before projecting the square block."""
    right = matrix.T.tocsr()
    result = np.empty((len(ids), len(ids)), "f")
    for offset in range(0, len(ids), 120):
        sl = slice(offset, offset + 120)
        result[sl] = (matrix[ids[sl]] @ right).toarray()[:, ids]
    np.fill_diagonal(result, 0.0)
    return result


def _physical(processed, selected):
    source = _table(
        processed,
        "string_physical_human",
        ("source_uniprot", "target_uniprot", "weight"),
        chunksize=165000,
    )
    result = np.zeros((len(selected), len(selected)), "f")
    for batch in source:
        use = (
            batch.weight.ge(0.4)
            & batch.source_uniprot.isin(selected)
            & batch.target_uniprot.isin(selected)
            & batch.source_uniprot.ne(batch.target_uniprot)
        )
        a = batch.source_uniprot[use].map(selected).to_numpy(dtype=int)
        b = batch.target_uniprot[use].map(selected).to_numpy(dtype=int)
        v = batch.weight[use].to_numpy()
        np.maximum.at(result, (a, b), v)
        np.maximum.at(result, (b, a), v)
    return result


def embedding_kernel(means, ids):
    """Cosines on three separately centred ESM views, averaged in float32."""
    if means.ndim != 3 or means.shape[1] != 3:
        raise ValueError("Expected three aligned ESM views.")
    score = np.zeros((len(ids), len(ids)), "f")
    for j in range(3):
        # Centre on every human protein. A higher-precision sum avoids a CPU reduction
        # drift when replacing the original parallel reduction on the training GPU.
        vectors = means[ids, j].astype("f")
        vectors -= means[:, j].mean(0, dtype=np.float64).astype("f")
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(1.0e-12)
        score += (vectors @ vectors.T) / 3.0
    np.fill_diagonal(score, 0.0)
    return score


def _esm(folder, total, targets):
    means = np.empty((total, 3, 1280), "f")
    seen = np.zeros(total, bool)
    for i in range(0, total, 400):
        data = read(folder / f"block_{i:05}.npz", "idx", "mean")
        ids = data["idx"]
        if (
            np.any((ids < 0) | (ids >= total))
            or np.any(seen[ids])
            or len(np.unique(ids)) != len(ids)
            or data["mean"].shape != (len(ids), 3, 1280)
        ):
            raise ValueError("Incorrect ESM block order or repeated row.")
        seen[ids] = True
        means[ids] = data["mean"]
    if not seen.all():
        raise ValueError("Missing protein embeddings.")
    return embedding_kernel(means, targets)


def build_protein_views(root, processed, uniprot, embeddings=None):
    """Prepare directly from aligned protein annotations and pre-computed ESM means."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    _, ids, _ = axis(root)
    proteins = _table(
        processed, "protein_index", ("protein_index", "uniprot_accession")
    )
    proteins = proteins.sort_values("protein_index")
    accessions = proteins.uniprot_accession.to_numpy()
    if (
        not np.array_equal(proteins.protein_index, np.arange(len(proteins)))
        or len(proteins) != 20662
        or not proteins.uniprot_accession.is_unique
    ):
        raise ValueError("Expected the aligned human proteome index.")
    with (competition(root) / "ppb36" / "axes.tsv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        target_names = [row["accession"] for row in csv.DictReader(f, delimiter="\t")]
    if not np.array_equal(accessions[ids], target_names):
        raise ValueError("Protein index and target catalogue disagree.")
    lookup = {name: i for i, name in enumerate(accessions)}
    selected = {name: i for i, name in enumerate(target_names)}
    out = {"idx": ids}
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(4, 4),
        lowercase=False,
        dtype=np.float32,
        binary=True,
    )
    out["seq"] = _similarity(
        vectorizer.fit_transform(_sequences(processed, uniprot, accessions)), ids
    )
    for key in ("family", "mf", "pathway"):
        out[key] = _similarity(_annotations(processed, key, lookup), ids)
    out["physical"] = _physical(processed, selected)
    folder = (
        Path(embeddings) if embeddings else root / "phase12_2026-12-15" / "human_esm"
    )
    out["esm"] = _esm(folder, len(accessions), ids)
    return align_views(out, ids)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--aligned", type=Path, help="NPZ with aligned idx and six similarity matrices."
    )
    src.add_argument(
        "--processed",
        type=Path,
        help="Directory containing processed protein annotations.",
    )
    parser.add_argument(
        "--uniprot", type=Path, help="Local UniProt source directory for --processed."
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        help="Optional external directory of ESM mean blocks.",
    )
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--output", type=Path, help="Destination NPZ in a new private workspace."
    )
    args = parser.parse_args(argv)
    if not args.verify and not args.output:
        parser.error("Specify --verify or --output.")
    if args.processed and not args.uniprot:
        parser.error("--processed requires --uniprot.")
    frozen = tissue(args.root)
    if args.output and (
        args.output.exists() or args.output.resolve() == frozen.resolve()
    ):
        raise FileExistsError("Choose a new private output file.")
    if args.aligned:
        with np.load(args.aligned, allow_pickle=False) as data:
            prepared = align_views(data, axis(args.root)[1])
    else:
        prepared = build_protein_views(
            args.root, args.processed, args.uniprot, args.embeddings
        )
    if args.verify:
        verify(frozen, prepared)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, **prepared)


if __name__ == "__main__":
    main()
