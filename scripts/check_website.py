"""Check the public Pages build offline, including the archive and figure."""
from html.parser import HTMLParser
from pathlib import Path
import re
import tomllib
from urllib.parse import unquote, urlsplit

if __package__:
    from .build_website import ROOT, STUDIES, examples, shared_assets
else:
    from build_website import ROOT, STUDIES, examples, shared_assets

SITE = ROOT / "website"
PAGES = {"index", "examples", "methodology", "documentation", "research", "software"}


class Page(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.links = []
        self.ids = []
        self.titles = 0
        self.headings = 0
        self.text = []
        self.controls = []
        self.options = []
        self.feed(source)
        self.close()

    def handle_data(self, data):
        self.text.append(data)

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        self.titles += tag == "title"
        self.headings += tag == "h1"
        if tag in {"input", "textarea", "select", "form"}:
            self.controls.append((tag, attrs.get("id")))
        if tag == "option":
            self.options.append(attrs.get("value"))
        for key in ("href", "src"):
            if key in attrs:
                self.links.append(attrs[key])


def check_link(path, link, pages):
    url = urlsplit(link)
    if url.scheme or url.netloc:
        if url.scheme != "https":
            return f"expected HTTPS for {link}"
        return
    target = (path.parent / unquote(url.path)).resolve() if url.path else path
    if url.path.startswith("/") or not target.is_relative_to(SITE):
        return f"link outside the project Pages directory {link}"
    if target.is_dir():
        target /= "index.html"
    if not target.is_file():
        return f"missing {link}"
    if url.fragment and target in pages and unquote(url.fragment) not in pages[target].ids:
        return f"missing anchor {link}"


def main():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    pages = {p: Page(p.read_text(encoding="utf-8")) for p in SITE.rglob("*.html")}
    errors = []
    if not PAGES <= {p.stem for p in pages}:
        errors.append("One or more public pages are missing.")
    for path, page in pages.items():
        if page.titles != 1 or page.headings != 1 or len(set(page.ids)) != len(page.ids):
            errors.append(f"{path.name}: check title, heading and element IDs")
        text = " ".join(page.text)
        if f"AIGIS {version}" not in text or "aigis-research" in text:
            errors.append(f"{path.name}: outdated release or launch command")
        # Only archived runs and their compounds may be selected on Pages.
        explorer = path.name == "examples.html"
        controls = [("select", "case"), ("select", "query")] if explorer else []
        if page.controls != controls or (explorer and page.options != list(STUDIES)):
            errors.append(f"{path.name}: unexpected controls in the public archive")
        for link in page.links:
            if problem := check_link(path, link, pages):
                errors.append(f"{path.name}: {problem}")
    for source, destination in shared_assets():
        if not destination.is_file() or destination.read_bytes() != source.read_bytes():
            errors.append(f"Refresh {destination.name} with scripts/build_website.py")
    for css in SITE.rglob("*.css"):
        for relative in re.findall(r"""url\(["']?([^)\"']+)""", css.read_text(encoding="utf-8")):
            if not relative.startswith("data:") and (problem := check_link(css, relative, pages)):
                errors.append(f"{css.name}: {problem}")
    if (SITE / "assets/rankings.json").read_text(encoding="utf-8") != examples():
        errors.append("Published rankings differ from the verified examples.")
    for name in range(1, 7):
        if not (SITE / f"assets/example-{name:02d}.svg").is_file():
            errors.append(f"Missing example structure {name}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"AIGIS {version}: checked {len(pages)} pages, links, assets and {len(STUDIES)} archived runs.")


if __name__ == "__main__":
    main()
