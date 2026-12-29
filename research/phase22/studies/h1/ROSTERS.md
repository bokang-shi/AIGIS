# Library composition across 12 partitions

This follow-up repeats the [common-supply development experiment](../../evidence/h1_libraries/) with 12 new seeds. Use the same environment and fixed menu files. The code requires the four earlier graph and voting sources in this directory. The different-scaffold full search is already deterministic and is excluded. Partition replicates vary the composition of smaller libraries. The same queries and labelled outcomes recur. These are sensitivity analyses.

For each seed, sort molecules by their three closest landmarks, then similarity to the closest landmark. Construct chemistry blocks of 16, 128 and 1,024 distinct speakers and randomly assign those same speakers to groups of the same nominal sizes. Mix the chemistry blocks of 16 into larger groups of 128 and 1,024. The 16-member block for a given molecule persists through both additions. A short last block is retained. The added molecules represent heterogeneity. Some can be informative and confer a closer neighbour. The output reports that fraction.

Run the following in a compute allocation with independent temporary directories for parallel generators. The reader needs all twelve completed forecast receipts. Keep the current historical archives read-only.

```sh
python roster22.py repeatA 4198,29171,127076,174719,291071,720337
python roster22.py repeatA 891829,1232321,4527599,5105477,6801311,8416319
python replicate22.py repeatA repeatsA 4198,29171,127076,174719,291071,720337,891829,1232321,4527599,5105477,6801311,8416319
```

The analysis compares four operators for six starting predictors. Mean query AP across partitions supplies the paired scaffold contrast. The spread across partitions records how the library design matters. Seeds are never counted as additional molecules.
