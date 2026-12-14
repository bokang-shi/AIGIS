"""Synchronise the actual GUI frontend into the buildless static walkthrough."""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT/'src/aigis/gui'
    destination = ROOT/'website/demo'
    for subdirectory, origin in [('assets','static'),('data','demo')]:
        target = destination/subdirectory
        target.mkdir(parents=True,exist_ok=True)
        for p in (source/origin).rglob('*'):
            if p.is_file() and p.name not in {'workbench.js', 'workbench.css'}:
                relative = p.relative_to(source/origin)
                (target/relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p,target/relative)
    # Site, installed GUI and static walkthrough share the exact same tokens/assets.
    site_assets = ROOT/'website/assets'
    shutil.copyfile(source/'static/design-tokens.css', site_assets/'design-tokens.css')
    for directory in ['fonts', 'brand']:
        if (source/'static'/directory).is_dir():
            shutil.copytree(source/'static'/directory,site_assets/directory,dirs_exist_ok=True)
    html = (source/'templates/index.html').read_text(encoding='utf-8')
    html = html.replace('data-backend="http"','data-backend="static"').replace('href="demo/','href="data/').replace('href="static/','href="assets/').replace('src="static/','src="assets/')
    html = html.replace('href="#page-heading" class="brand"','href="../index.html" class="brand"')
    html = html.replace('<a class="brand" href="#page-heading">','<a class="brand" href="../index.html">')
    # The Pages walkthrough can open a named fixture and link back to its guide.
    html = html.replace(
        '</head>',
        '<link rel="stylesheet" href="../assets/walkthrough.css">'
        '<script defer src="../assets/open-example.js"></script></head>',
    ).replace(
        '<span>AIGIS application</span>',
        '<span class="demo-help"><a href="../index.html">AIGIS</a> / '
        '<a href="../documentation.html#demo">Demo guide</a></span>',
    )
    (destination/'index.html').write_text(html,encoding='utf-8',newline='\n')
    (ROOT/'website/.nojekyll').touch()
    print('Static walkthrough synchronised from the installed GUI frontend.')


if __name__ == '__main__': main()
