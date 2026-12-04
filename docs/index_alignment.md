# Chemical-vector and biological-matrix alignment

The frozen reference has two index spaces:

| Space | Size | Contract |
|---|---:|---|
| Compact chemical vector | 2,637 | Exact row order from the existing target index and Phase II-C prediction columns. |
| Original global network order | 20,662 | Original mapped human protein order; target positions have gaps. |

`predictor.protein_index.records` provides `vector_index`, `global_index`, `chembl_target_id`, `uniprot_accession` and `gene_symbol`. No gene-symbol-based joining or inferred reordering is performed. `global_indices` gives the exact ordered projection into existing matrices.

Validated compact index SHA-256:

```text
0ef62f7c4a6f14c67be5426864fb6859fd3fb6e9403cd2ec85c610f4edf6b1d7
```

Validated global-order SHA-256:

```text
65ab9de65a01686d82b7ee19d6f8a6f153600e4ed4daa4c49a1384ec4ac33f4a
```

The compact digest is SHA-256 of UTF-8 JSON arrays `[vector_index,global_index,chembl_target_id,uniprot_accession,gene_symbol]`, in file order, with separators `(',',':')` and ASCII escaping. The global digest uses ordered `[global_index,uniprot_accession]` rows under the same compact JSON separators. These hashes are separate from source-file hashes. The manifest records both and the source files' hashes/version.

```python
from aigis import ChemicalPredictor

with ChemicalPredictor(
    "/path/to/aigis-reference",
    expected_index_sha256="0ef62f7c4a6f14c67be5426864fb6859fd3fb6e9403cd2ec85c610f4edf6b1d7",
) as predictor:
    result = predictor.analyze("CCOc1ccccc1")
    index = predictor.protein_index
    C_compact = result.vector
    C_global = index.to_global(C_compact)

    index.assert_network_index(
        global_order_sha256=matrix_metadata["global_order_sha256"],
        shape=A_global.shape,
    )
    A_compact = A_global[index.global_indices][:, index.global_indices]
    index.assert_network_index(
        global_order_sha256=matrix_metadata["global_order_sha256"],
        shape=A_compact.shape,
        target_indices=index.global_indices,
    )
```

The checks validate metadata and order, not the biological meaning of an arbitrary matrix. Do not invent a checksum from shape: obtain it from the actual preparation index/provenance. The equivalence script checks the existing PPI global metadata, target indices, archived sequence matrix provenance and compact projection. Matrices without usable index provenance must be reviewed rather than assumed aligned.

`to_global` is zero embedding only. It performs no propagation, normalization, reweighting or biological prediction. Unsupported target entries and all out-of-target global positions remain zero. `chemical_evidence(..., global_index=True)` is a convenience for the same embedding.
