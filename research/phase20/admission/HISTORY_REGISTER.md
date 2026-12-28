# Date-screened analogue reconstruction

The 440,544 eligible historical molecules gave 768,905 signed event rows and 684,959 distinct molecule–receptor pairs under the publication and chemistry restrictions in RELIABILITY.md. The 451,759 active and 233,200 weak pairs involve 1,914 receptors and 21,954 contributing documents from 1976 to 2023. Registered chemical and article links can form large connected components. The largest contains 217,886 eligible molecules, 49.46% of the reconstruction set. This connectivity is why the more conservative control matters.

The screen searched for the 64 closest eligible distinct chemical components for each of the 440,544 molecules, covering all of them under both definitions. Independent reference sorts and checks for all retained component and identity addresses verified exclusion and order. Paper disjointness under the direct definition was checked on a fixed 700-recipient sample in addition to the exclusion in the search. The transitive definition was verified on all 28,194,816 retained neighbour addresses. No original development labels were read in either job.

| Held historical molecules | Direct paper and chemistry exclusions | Fully connected exclusions |
|---|---:|---:|
| Molecules with any first nominee | 440,536 | 440,543 |
| First nominee active | 217,064 | 176,217 |
| First nominee measured weak | 33,251 | 25,523 |
| Active within ten, observations | 345,689 | 299,215 |
| Measured weak within ten, observations | 91,479 | 74,415 |
| Molecules with at least one active returned within ten | 279,403 | 243,104 |
| Matched reassignment moved | 440,385 | 440,374 |
| Matched reassignment changed the predicted leader | 431,676 | 431,450 |

Rows count direct observations. A historical carrier may have several active observations and may lack a measurement at most nominees. The tighter exclusion reduced molecules with any retrieved active by 36,299. That comparison describes the effect of historical exclusions on retrieval opportunities. It cannot estimate the change on the original 21,856 molecules. Reassignment retains all prior profiles exactly once and matches only nearest chemical opportunity and graded profile size. It does not preserve every publication family and can retain a reassigned profile in the same large component.

Verified CX3 receipts under results/admission/reliability_A

| Job | Result | SHA-256 of receipt |
|---|---|---|
| 342754 | registry.json | 47fb2dc320c68b437be873dc5fafbec797a9cf9d29c85027571f7e6031e476f9 |
| 342754 | history.json | 52b7ba608685482e235f7328c6b31f1f3d15438d1359fefc944a9c58f2c7f0f7 |
| 342793 | errors.json | 0747290c2fa8fd279a1b386c65b9f688ff8911c127b8b828b256791d9162fdb9 |
| 342793 | fresh.json | 196a3606a7376dd7bbd93aab9138e60600a6b15418d9d71b52315c3711d8f9b5 |
| 342833 | addresses.json | ae35a1fdf683799551fa2bf0d35a1d5ae6e543c9a4728bcdf9305c53d09411c8 |

The reconstruction's first attempt rejected a row digest because its registration used native integers before storage as int32. The correction casts only the already range-checked address vector back to the signed format for verification. No statistical threshold or data selection changed. The addresses receipt commits 5,091,994 candidate–molecule feature rows with 96 fields each. These can be regenerated from the signed neighbour lists. Original development labels and hard-case tags remain outside the lookup.

