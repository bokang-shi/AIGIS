"""Validate local assets, page anchors and shared-demo synchronisation."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit, unquote
import json

ROOT=Path(__file__).resolve().parents[1]
SITE=ROOT/'website'


class Page(HTMLParser):
    def __init__(self,text):
        super().__init__();self.links=[];self.ids=set();self.titles=0;self.feed(text)
    def handle_starttag(self,tag,attributes):
        attrs=dict(attributes)
        if 'id' in attrs:self.ids.add(attrs['id'])
        if tag=='title':self.titles+=1
        for key in ['href','src']:
            if key in attrs:self.links.append(attrs[key])


def main():
    pages={p:Page(p.read_text(encoding='utf-8')) for p in SITE.rglob('*.html')}
    errors=[]
    for path,page in pages.items():
        if page.titles!=1:errors.append(f'{path.name}: missing/duplicate title')
        for link in page.links:
            url=urlsplit(link)
            if url.scheme or url.netloc:continue
            if url.path.startswith('/'):errors.append(f'Root-relative asset breaks project Pages: {link}');continue
            target=(path.parent/unquote(url.path)).resolve() if url.path else path
            if target.is_dir():target=target/'index.html'
            if not target.is_file():errors.append(f'{path.name}: missing {link}')
            elif url.fragment and target in pages and url.fragment not in pages[target].ids:errors.append(f'{path.name}: missing anchor {link}')
    source=ROOT/'src/aigis/gui'
    for subdirectory,original in [('assets','static'),('data','demo')]:
        for p in (source/original).rglob('*'):
            if p.name in {'workbench.js', 'workbench.css'}:
                if (SITE/'demo'/subdirectory/p.relative_to(source/original)).exists():
                    errors.append('Local model client in the static demonstration: '+p.name)
                continue
            if p.is_file() and (SITE/'demo'/subdirectory/p.relative_to(source/original)).read_bytes()!=p.read_bytes():errors.append('Stale demo asset: '+p.name)
    if (SITE/'assets/design-tokens.css').read_bytes() != (source/'static/design-tokens.css').read_bytes():
        errors.append('Website and GUI token files differ')
    import re
    for css in SITE.rglob('*.css'):
        for relative in re.findall(r'url\([\"\']?([^\)\"\']+)',css.read_text(encoding='utf-8')):
            if relative.startswith(('data:', 'http:','https:')):continue
            if not (css.parent/relative).is_file():errors.append('Missing CSS asset: '+relative)
    data=json.loads((source/'demo/examples.json').read_text())
    assert len(data['examples'])==3
    assert all(p['synthetic'] for e in data['examples'] for p in e['predictions'].values())
    try:
        from scripts.build_website import examples
    except ModuleNotFoundError:
        from build_website import examples
    if (SITE/'assets/rankings.json').read_text(encoding='utf-8') != examples():
        errors.append('Published rankings differ from the verified examples.')
    for name in range(1, 7):
        if not (SITE/f'assets/example-{name:02d}.svg').is_file():
            errors.append(f'Missing example structure {name}')
    if errors:raise SystemExit('\n'.join(errors))
    print(f'{len(pages)} HTML pages, links/anchors/assets and synthetic boundaries checked.')


if __name__=='__main__':main()
