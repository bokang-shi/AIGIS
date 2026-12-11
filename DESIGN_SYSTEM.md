# AIGIS design system

AIGIS uses an academic software layout with persistent project navigation, a prominent project name, a concise methods description, installation commands and documentation links. Conventional scientific headings replace slogans and promotional bands. The architecture diagram is integrated into the overview column.

## Typography

| Role | Preferred face | Open fallback |
| --- | --- | --- |
| Body text, labels and controls | Calibri | Carlito Regular/Bold |
| Large headings and wordmark | Calibri Light, 300 | Carlito Regular |
| Identifiers, SMILES, results and code | Consolas | Cousine Regular |

Microsoft faces are resolved with CSS `local()` only. No Microsoft font files or glyph outlines are redistributed. Carlito has no Light face; its regular face is the documented substitute. Font synthesis is disabled. The actual homepage wordmark uses HTML text so it shares the page's loaded fonts. SVG text wordmark variants retain live text and require a matching installed font in standalone vector applications.

Browser verification combined computed styles with successful local FontFace loads for Calibri, Calibri Light and Consolas. Forced fallback samples also loaded the self-hosted Carlito and Cousine WOFF2s. This verifies the named faces on the tested Windows system instead of relying only on a declared font list. [Font provenance and notices](FONT_ASSETS.md).

## Colour

| Role | Colour | Use |
| --- | --- | --- |
| Porcelain white | `#F7F6F2` | Page surface |
| White | `#FFFFFF` | Controls, figures and result panels |
| Mechanical black | `#17191C` | Text and application navigation |
| Brushed silver | `#D5D8DC` | Rules, separators and secondary surfaces |
| Metallic gold | `#C5A35B` | Emblem and selected structural details |
| Ribbon crimson | `#A72D38` | Signature rule, selection and emblem centre |
| Eye blue | `#639DBD` | Diagram and network accents |
| Dark blue | `#285D7C` | Readable links and controls |
| Dark brass | `#765D27` | Occasional text on white |

Crimson is part of the identity rather than solely an error colour. Gold is decorative and is not used for small body text. White and silver replace the previous beige surfaces. The supplied character references informed colour and mechanical geometry only; they are never public assets.

## Identity

The original emblem uses a symmetric octagonal frame, paired mechanical brackets, three blue evidence nodes, gold connections and a small crimson inference centre. The design does not copy a character silhouette, game logo or game asset. Light and inverse SVG variants, live-text wordmarks and an SVG favicon are in `src/aigis/gui/static/brand/`. Preserve their proportions and use the inverse emblem on mechanical black.

## Layout and components

The desktop page has 1280 pixels of usable content within a 1344-pixel shell, including padding. A 196-pixel navigation column is separated from the main content by 44 pixels. The project title uses Calibri Light; the full project name sits directly below it. On small screens, navigation wraps into a compact block and content follows in one column.

Scientific tables use dense rows, monospace data and right-aligned numerical columns. Wide tables scroll within their own region. The desktop GUI places query controls beside the result area; mobile views show the molecule and rankings before the summary metadata. Website application figures use separate actual desktop and mobile captures, with a full-size image link. The mobile architecture SVG stacks the same processing stages vertically.

The canonical tokens live in `src/aigis/gui/static/design-tokens.css`. The website builder synchronises tokens, font files, notices and brand assets to the website and browser demonstration. Keyboard focus, disabled controls, selected navigation and errors remain visibly distinct. Existing semantic labels, skip links and reduced-motion support remain. This review is not a formal accessibility certification.
