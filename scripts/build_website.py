"""Generate the public example explorer from four published receipts. No inference."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "1.0.0rc1"
STUDIES = {
    "single": "agreement",
    "library": "agreement",
    "selective-response": "agreement",
    "reviewed": "outputs",
}


def checked(file, pin):
    data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError("Changed public example " + str(file))
    return json.loads(data)


def examples():
    """Project only the fields displayed by the public, read-only explorer."""
    base = ROOT / "examples/research"
    output = {}
    compounds = {}
    for name, group in STUDIES.items():
        directory = base / group / name
        proof = json.loads((directory.parent / "verification.json").read_bytes())["examples"][name]
        receipt = checked(directory / "complete.json", proof["receipt_sha256"])
        packet = checked(directory / "predictions.json", receipt["files"]["predictions.json"])
        inputs = json.loads((base / (name + ".json")).read_bytes())
        raw = (json.dumps(inputs, sort_keys=True, separators=(",", ":")) + "\n").encode()
        if (hashlib.sha256(raw).hexdigest() != receipt["request_sha256"]
                or packet["request_sha256"] != receipt["request_sha256"]
                or packet["release"] != receipt["release"] or receipt["release"] != ARCHIVE
                or any(receipt[key] != inputs[key] for key in ("mode", "coverage", "objective", "response"))
                or any(packet[key] != receipt[key] for key in ("mode", "coverage", "objective", "response"))):
            raise ValueError("Request or release differs from the archived receipt")
        structures = {q["query_id"]: q["smiles"] for q in inputs["queries"]}
        if ([r["query_id"] for r in packet["results"]] != list(structures)
                or len(structures) != proof["issued"]):
            raise ValueError("Unexpected public query list")
        count = 6 if name in {"library", "selective-response"} else 1
        if list(structures) != [f"example-{i:02d}" for i in range(1, count + 1)]:
            raise ValueError("Unexpected public structure identifier")
        for key, smiles in structures.items():
            if compounds.setdefault(key, smiles) != smiles:
                raise ValueError("Cannot compare runs with different structures for " + key)
        entries = []
        for row in packet["results"]:
            targets = []
            for rank, t in enumerate(row["targets"], 1):
                if t["rank"] != rank:
                    raise ValueError("Unexpected target order")
                if name == "reviewed":
                    values = [t["evidence"][k] for k in ("direct_historical_support", "registered_in_2024")]
                elif inputs["response"]:
                    values = [t[k] for k in ("selection_score", "response_margin")]
                else:
                    values = [t[k] for k in ("molecular_score", "ranking_score")]
                targets.append([t["accession"], *values])
            if len(targets) != 10 or len({t[0] for t in targets}) != 10:
                raise ValueError("Expected ten distinct accessions")
            entries.append(dict(id=row["query_id"], smiles=structures[row["query_id"]], targets=targets))
        output[name] = dict(release=receipt["release"], source=f"{group}/{name}", rows=entries,
                            **{key: receipt[key] for key in ("mode", "coverage", "objective", "response")})
    return json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n"


def shared_assets():
    """The site uses the same identity and figure as the application and guides."""
    assets = ROOT / "website/assets"
    source = ROOT / "src/aigis/gui/static"
    for name in ("design-tokens.css", "brand/aigis-mark.svg", "brand/favicon.svg"):
        yield source / name, assets / name
    yield ROOT / "docs/study/architecture.svg", assets / "aigis-architecture.svg"


def main():
    assets = ROOT / "website/assets"
    for source, destination in shared_assets():
        shutil.copyfile(source, destination)
    (assets / "rankings.json").write_text(examples(), encoding="utf-8", newline="\n")
    (ROOT / "website/.nojekyll").touch()
    print("Published examples and website assets refreshed.")


if __name__ == "__main__":
    main()
