# Font assets and provenance

Calibri, Calibri Light and Consolas are requested from the user's device with CSS `local()`. Their files are not copied, embedded, outlined or redistributed. The open fallback fonts below are self-hosted, with their exact notices retained alongside them.

Source: the official [Google Fonts repository](https://github.com/google/fonts/tree/0971bed9ebd93c249db44ee5a31ec097da47fe24), pinned to commit `0971bed9ebd93c249db44ee5a31ec097da47fe24`.

- [Carlito source and licence](https://github.com/google/fonts/tree/0971bed9ebd93c249db44ee5a31ec097da47fe24/ofl/carlito). Regular 400 and Bold 700 are included. Upstream provides no Light face; regular is used when Calibri Light is absent.
- [Cousine source and licence](https://github.com/google/fonts/tree/0971bed9ebd93c249db44ee5a31ec097da47fe24/ofl/cousine). Regular 400 is included as the monospace fallback. This pinned version's exact SIL OFL 1.1 notice is retained; older versions' licensing is not assumed.

The original TTFs were compressed losslessly to WOFF2 using fontTools. Names, glyph order and character mappings were checked unchanged. Source downloads and conversion tooling remain in the private task record; only the three WOFF2s and their two OFL notices are distributed. These font licences do not assign a licence to AIGIS itself.

Files are canonical under `src/aigis/gui/static/fonts/`, copied to website assets and the static walkthrough by the builder, and included in the installed package and source distribution.

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `carlito/Carlito-Regular.woff2` | 189,964 | `72b632427b3df7de5be941a8f26203944b2469cb9176e2399a47cd5ea190f8ec` |
| `carlito/Carlito-Bold.woff2` | 198,052 | `00782ced2dd91358ab56a22ac5a36c3f00747282f503ad1fddf95d57dccf7c16` |
| `cousine/Cousine-Regular.woff2` | 109,792 | `9cf4fab974026c0537117ffd30de259e76b29ce517f6eb6e3e9af72e36145518` |

The typography QA page successfully loaded all three local Microsoft faces and both open fallback families. Computed styles were Calibri/Carlito for body text, Calibri Light/Calibri/Carlito at weight 300 for large headings, and Consolas/Cousine for technical text. Forced fallback samples loaded their actual WOFF2 files. Systems without Microsoft fonts use the bundled fallbacks. Other operating systems were not exhaustively browser-tested.
