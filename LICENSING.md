# Licensing and intellectual-property status

No licence is assigned to AIGIS by this update. No MIT, GPL or other grant should be inferred. Publication, institutional IP, authorship and upstream reuse permissions remain unresolved review matters. GitHub was observed **public** during Phase III-B inspection, superseding the historical private-status assumption in these documents. This update does not change repository visibility or publish a release. Public readability does not itself grant software or data reuse rights.

The archived `the614/Compare-target-prediction-methods` checkout at commit `736477318c1f26299c7696d7eb94d393596f0732` contains no explicit LICENSE/LICENCE/COPYING file, and no licence grant was found in its README. Public source availability is not assumed to permit relicensing. AIGIS does not copy those upstream implementation files. It consolidates the project's own Phase II-C generator, retrieval, maximum-evidence and ranking code, with provenance in [the methodology document](docs/methodology.md). This does not settle possible derivation or institutional ownership questions; retain the research record and obtain the necessary review.

Dependencies are installed normally, not vendored:

| Dependency | Checked version | Licence/status |
|---|---|---|
| RDKit | 2024.3.4 | BSD-3-Clause, verified in the installed distribution; [official overview](https://www.rdkit.org/docs/Overview.html). |
| NumPy | 1.26.4 | BSD-3-Clause terms in the installed distribution; [official licence](https://numpy.org/doc/stable/license.html). Its binary distribution includes additional notices. |
| psycopg2-binary, export only | 2.9.13 | LGPL with exceptions, as stated by the installed distribution. No PostgreSQL client binary is copied into AIGIS. |
| SciPy, optional biology/ML/validation | 1.17.1 | BSD-3-Clause, with binary dependency notices retained by its distribution. |
| scikit-learn, optional ML | 1.2.0 | BSD-3-Clause, verified in installed COPYING. |
| joblib, optional ML | 1.6.0 | BSD-3-Clause, verified in installed licence and metadata. |
| pandas, optional pharmacology adapters | 2.2.2 | BSD-3-Clause, verified in installed licence. |
| Biopython, optional structure adapters | 1.85 | Biopython License Agreement; individual-file exceptions and included notices remain applicable. |
| Pillow, transitive RDKit dependency | 13.0.0 in the clean environment | MIT-CMU as identified by the installed wheel metadata; no Pillow source/binary is vendored. |

Dependency licence obligations still apply when distributing packages or deployments. Their licences do not automatically determine the licence of project-authored AIGIS code.

The v0.3.0 candidate adds generic project-authored evidence, graph, artifact and conventional learner interfaces. It distributes no unpublished scientific recipes, trained research models, biological databases or pharmacological measurements. Optional dependencies are installed as separate distributions, not copied into AIGIS. Adding an interface for local data does not establish redistribution permission for those data or for a model trained from them.

[ChEMBL's official terms](https://chembl.gitbook.io/chembl-interface-documentation/frequently-asked-questions/general-questions) identify the database as CC BY-SA 3.0 Unported: attribution, release identification and share-alike conditions apply to adaptations redistributed under those terms. Reference bundles include corrected/filtered ChEMBL-derived data and UniProt-derived mapping, so data redistribution requires separate review of those sources. No real database, derived reference, identity catalogue, protein mapping or fingerprint cache is committed here. No commercial calculated-property fields are exported. ChEMBL_34 is cited explicitly; later releases are not substituted.

UniProt identifies its copyrightable database content as CC BY 4.0 in its [official API documentation](https://www.uniprot.org/api-documentation/proteomes) and [dataset licence metadata](https://sparql.uniprot.org/.well-known/void). Preserve attribution/release and review the combined derived mapping's redistribution obligations separately from AIGIS software licensing.

This is an implementation/provenance inventory, not a legal determination of ownership or permission. Keep upstream source and data licences distinct from a future decision about AIGIS licensing.

The public GUI upgrade adds project-authored generic application and website code plus explicitly synthetic fixtures. Flask is an optional separately installed BSD-3-Clause dependency; it is not vendored. No private feature provider, trained weight or real database is redistributed, and no new project software licence is assigned.


## Open fallback fonts

The academic visual revision includes self-hosted Carlito Regular/Bold and Cousine Regular, under their exact SIL Open Font License 1.1 notices retained in `src/aigis/gui/static/fonts/` and copied to website assets. [FONT_ASSETS.md](FONT_ASSETS.md) records pinned upstream sources and file hashes. Calibri, Calibri Light and Consolas are local-only system font requests; no proprietary font files or glyph outlines are redistributed. These separate font licences do not assign a licence to AIGIS.
