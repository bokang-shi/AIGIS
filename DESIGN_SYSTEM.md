# AIGIS green design system

<img src="website/assets/brand/aigis-wordmark.svg" width="420" alt="Approved AIGIS shield and wordmark">

The user-approved green shield is the identity authority. Its segmented silhouette, protein helix, chemical motif, four-node network, central hollow hexagon and Y-shaped dividers are retained in the vector reconstruction. Geometry is cleaned and mirrored, with flat colours and consistent strokes. No replacement emblem, game artwork, gradients or metallic effects are introduced.

## Colour roles

| Role | Colour | Use |
| --- | --- | --- |
| Forest | `#173D2D` | Wordmark, primary controls, navigation and integration |
| Jade | `#36785B` | Links, network nodes and protein evidence |
| Sage | `#91AC87` | Secondary geometry, borders and diagram details |
| Celadon | `#E3EBE1` | Secondary surfaces, tables and selection |
| Porcelain | `#F8FAF7` | Dominant page/workspace surface |
| Charcoal | `#202923` | Ordinary text and chemical evidence |

Darkened green-grey borders are used where control boundaries need stronger contrast. Errors retain a distinct red, warnings may use amber, and molecular atom conventions are unchanged. No previous gold, brass, beige or blue branding remains in active CSS or diagrams. Historical comparison images remain explicitly labelled as previous versions.

## Typography

Body text uses local Calibri with self-hosted Carlito fallback. The overview wordmark and GUI headings use Calibri Light. The project pages use a local Georgia, Times or generic serif face for article and section headings. Carlito has no Light face, so its regular face is the documented fallback. SMILES, identifiers, code and numerical results use Consolas with self-hosted Cousine fallback. Font synthesis is disabled. No Microsoft font files or glyph outlines are distributed.

Computed styles and successful local FontFace loads verified Calibri, Calibri Light and Consolas. Forced Carlito and Cousine loads verified the open fallbacks. [Font provenance and notices](FONT_ASSETS.md) are unchanged. Standalone SVG text wordmarks require the named fonts in their viewer; the live site uses the loaded page font stack.

## Logo variants

Canonical assets are in `src/aigis/gui/static/brand/` and copied into website/demo assets by the builder.

| Use | Asset |
| --- | --- |
| Emblem on light/dark surfaces | `aigis-mark.svg`, `aigis-mark-inverse.svg` |
| Reference-style stacked emblem and wordmark | `aigis-full.svg`, `aigis-full-inverse.svg` |
| Horizontal combination | `aigis-horizontal.svg`, `aigis-horizontal-inverse.svg` |
| Existing wordmark asset contract | `aigis-wordmark.svg`, `aigis-wordmark-inverse.svg` |
| Monochrome emblem/full combinations | `aigis-mark-mono*.svg`, `aigis-monochrome*.svg` |
| Small icon | `favicon.svg`, `favicon-inverse.svg` |

The favicon omits the fine helix/chemistry/network details, retaining the segmented shield and central junction. Preserve aspect ratios and clear space. The chemical and network elements are logo motifs, not asserted molecules, interactions or benchmark results. The README and social-preview metadata use the approved design.

## Layout and components

The masthead pairs the shield and wordmark with project navigation. The overview opens with the full name beside a comparison of two synthetic rankings. Selecting a molecule or following a target opens the same example in the walkthrough. Methods, software, research and installation pages include section links. The chemical benchmark uses labelled values alongside recall bars with a common zero baseline.

The workspace is near-white with forest navigation, celadon secondary areas and sage boundaries. Tables remain dense, technical values use tabular monospace figures and wide tables scroll locally. Mobile rankings follow the molecule. On the public walkthrough, small screens group seven values under each target. Focus, selected navigation, hover, disabled and error states remain distinct. The application uses 17-pixel body text. The site uses 18-pixel body text and smaller labels for tables and secondary details.

`design-tokens.css` is canonical. Existing scientific interfaces and resource requirements are unchanged. [Figure conventions](FIGURE_STYLE_GUIDE.md) extend this identity to future scientific reports. [Design history](DESIGN_HISTORY.md) records the preserved prior version. This review is not a formal accessibility certification.
