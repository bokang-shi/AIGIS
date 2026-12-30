"""Build the static example data and copy the shared style and brand assets."""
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
    assets = ROOT / "website/assets"
    source = ROOT / "src/aigis/gui/static"
    for name in ("design-tokens.css", "brand/aigis-mark.svg", "brand/favicon.svg"):
        shutil.copyfile(source / name, assets / name)
    (assets / "rankings.json").write_text(examples(), encoding="utf-8", newline="\n")
    (ROOT / "website/.nojekyll").touch()
    print("Published examples and website assets refreshed.")


if __name__ == "__main__":
    main()
