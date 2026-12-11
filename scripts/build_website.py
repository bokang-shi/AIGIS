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
        for p in (source/origin).iterdir():
            if p.is_file(): shutil.copyfile(p,target/p.name)
    html = (source/'templates/index.html').read_text(encoding='utf-8')
    html = html.replace('data-backend="http"','data-backend="static"').replace('href="demo/','href="data/').replace('href="static/','href="assets/').replace('src="static/','src="assets/')
    html = html.replace('href="#page-heading" class="brand"','href="../index.html" class="brand"')
    html = html.replace('<a class="brand" href="#page-heading">','<a class="brand" href="../index.html">')
    (destination/'index.html').write_text(html,encoding='utf-8',newline='\n')
    (ROOT/'website/.nojekyll').touch()
    print('Static walkthrough synchronised from the installed GUI frontend.')


if __name__ == '__main__': main()
