"""Synchronise the actual GUI frontend into the buildless static walkthrough."""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def examples():
    """Project only fields from the published, receipt-checked example folders."""
    import hashlib
    import json

    base = ROOT / "examples/research"
    output = {}
    for group in ("agreement", "outputs"):
        examples = json.loads((base / group / "verification.json").read_bytes())["examples"]
        names = ["single", "library", "selective-response"]
        if group == "outputs":
            names.append("reviewed")
        for name in names:
            directory = base / group / name
            def checked(file, pin):
                data = file.read_bytes()
                if hashlib.sha256(data).hexdigest() != pin:
                    raise ValueError("Changed public example " + str(file))
                return json.loads(data)
            receipt = checked(directory / "complete.json", examples[name]["receipt_sha256"])
            packet = checked(directory / "predictions.json", receipt["files"]["predictions.json"])
            inputs = json.loads((base / (name + ".json")).read_bytes())
            raw = (json.dumps(inputs, sort_keys=True, separators=(",", ":")) + "\n").encode()
            if (hashlib.sha256(raw).hexdigest() != receipt["request_sha256"]
                    or packet["request_sha256"] != receipt["request_sha256"]):
                raise ValueError("Changed public request")
            structures = {q["query_id"]: q["smiles"] for q in inputs["queries"]}
            entries = []
            for row in packet["results"]:
                targets = [[t[k] for k in ("accession", "molecular_score", "ranking_score",
                                            "selection_score", "response_margin")] for t in row["targets"]]
                entries.append(dict(id=row["query_id"], smiles=structures[row["query_id"]], targets=targets))
            output[group + "/" + name] = dict(release=receipt["release"], rows=entries)
    return json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n"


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
    (destination/'index.html').write_text(html,encoding='utf-8',newline='\n')
    (site_assets / "rankings.json").write_text(examples(), encoding="utf-8", newline="\n")
    (ROOT/'website/.nojekyll').touch()
    print('Static walkthrough synchronised from the installed GUI frontend.')


if __name__ == '__main__': main()
