# AIGIS design system

The identity combines an original shield/network emblem with ivory work surfaces, graphite navigation, thin gold rules and blue interaction states. The character reference images informed the palette only and are not distributed.

## Typography

Calibri is used throughout, including controls, code examples, tables and SVG labels, following the final user instruction. The shared stack is `Calibri, "Segoe UI", Arial, sans-serif`. Calibri is supplied by the operating system; no font files are embedded or redistributed. On systems without Calibri, the fallback will change text metrics. Numeric columns use tabular figures and right alignment. SVG wordmarks use live text from the same stack.

## Shared tokens

The canonical file is `src/aigis/gui/static/design-tokens.css`. `python scripts/build_website.py` synchronises it and the brand assets into the website and static demonstration. Modify the canonical files first.

| Role | Colour |
| --- | --- |
| Ivory background | `#F4F1E8` |
| Warm ivory | `#EAE6DA` |
| Panel | `#FAF8F2` |
| Graphite | `#20252B` |
| Deep graphite | `#15191E` |
| Decorative gold | `#B5A06B` |
| Brass labels | `#78663C` |
| Mechanical blue | `#417B9D` |
| Blue text/action | `#2D6481` |
| Ice blue | `#C8DCE5` |
| Error | `#913B42` |

Gold is primarily decorative. Body text uses graphite on ivory, or ivory on graphite. Input borders use darker brass-grey. Keyboard focus uses an explicit blue outline. Hover, disabled, error and selected states are separate; reduced-motion preferences are respected. Existing skip links and semantic labels remain.

## Composition

Desktop website content is 1280 CSS pixels at a 1440-pixel viewport. Desktop GUI controls occupy a 300-pixel query pane beside results at widths of 1280 pixels and above. Narrow layouts stack content and contain wide tables in local scroll regions. Mobile diagrams use an original vertical SVG. Corners are restrained at 2 pixels; spacing and component states are tokenised. Avoid decorative shadows, fabricated instrument readings and repetitive promotional cards.

## Identity and assets

`static/brand/` contains light/dark shield emblems, Calibri wordmarks and an SVG favicon. Use the inverse emblem on graphite; preserve aspect ratio and breathing room. The emblem is a geometric shield carrying three evidence nodes and a central inference axis. Website hero and architecture illustrations are conceptual diagrams, not measured scientific results. Application captures contain clearly labelled synthetic fixtures.

This is a visual and functional review, not a formal accessibility certification. Additional assistive-technology and cross-platform font testing would be appropriate before a formal accessibility claim.
