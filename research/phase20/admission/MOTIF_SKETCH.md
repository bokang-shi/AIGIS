# Extension after the input-only timing probe

The original parser probe in 343642 (release `ede0bc952c4c6e8d`) processed 4,800 structures without a fingerprint mismatch. Among them, 4,767 exceeded the planned 256 most frequent triple tokens, averaging 2,458 occupied bins before clipping. No evaluation responses were loaded. The highest-frequency-only representation would therefore suppress many rare patterns.

Keep the tested sparse branch as specified. Add a second 2,048-coordinate signed count sketch that includes **every occupied bin**. Use the square root of multiplicity before projecting to the fixed bucket and sign. Every molecule starts with a fresh accumulator. Its contribution may cancel another token in the same bucket. The encoder checks the total before hashing for all three molecular treatments. The local-only control receives its original primary fingerprint through the same projection layer. The training risk, development holdout and planned biological comparisons do not change.

The combined source validates identity and sparse-token equality on a fixture before writing the augmented table. Only historical address and graph references, source commitments and processing diagnostics enter the training manifest. The graph features are retrospective abstractions of topology, not binding poses.
