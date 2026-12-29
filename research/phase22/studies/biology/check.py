"""Check aggregate biology tables and independent accounting identities with the standard library."""
from pathlib import Path
from collections import defaultdict
import hashlib
import csv
import json
import math

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "evidence" / "biology"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(section, key):
    path = DATA / section / (key + ".tsv")
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def close(x, y):
    if not math.isclose(float(x), float(y), rel_tol=0, abs_tol=2e-10):
        raise ValueError((x, y))


def verify():
    tables = count = 0
    for path in sorted(DATA.glob("*/receipt.json")):
        for name, b in json.loads(path.read_bytes())["tables"].items():
            p = path.parent / name
            assert digest(p) == b["export"]
            with p.open(encoding="utf8") as stream:
                size = sum(1 for line in stream) - 1
            assert size == b["rows"]
            tables += 1
            count += size
    for path in ("recipes.json", "signed.json", "blocks.json", "competition.json"):
        p = HERE / path
        if not p.is_file():
            continue
        for rel, sha in json.loads(p.read_bytes())["programs"].items():
            assert digest(HERE.parent / rel) == sha, rel
    mol = {x["method"]: x for x in rows("molecular", "summary") if x["subset"] == "all"}
    assert len(mol) == 55
    peer = {(x["layout"], x["policy"]): x for x in rows("peer", "summary")}
    assert len(peer) == 5 * 219
    for line in rows("peer", "paired"):
        if line["metric"] != "ap":
            continue
        for group in (("method", "a"), ("reference", "b")):
            key = line[group[0]]
            value = peer[line["layout"], key]
            close(line[group[1]], value["ap"])
            if key in mol:
                close(mol[key]["ap"], value["ap"])
        close(line["mean"], float(line["a"]) - float(line["b"]))
    parts = defaultdict(dict)
    for x in rows("peer", "components"):
        parts[tuple(x[k] for k in ("layout", "start", "end", "metric"))][x["component"]] = float(x["mean"])
    assert len(parts) == 120
    for v in parts.values():
        close(v["recipient"] + v["sender"] + v["contact"], v["combined"])
    labels = {
        "joint_aligned": "full__protein__full", "joint_chem": "direct__chem__direct",
        "joint_misplaced": "full.placement__reassign__full.placement",
        "joint_fixed": "full__chem__full", "joint_protein": "biology__protein__biology"
    }
    bank = {**mol, **{key: peer["official", name] for key, name in labels.items()}}
    sums = defaultdict(list)
    for x in rows("slices", "slices"):
        assert int(x["gained"]) - int(x["lost"]) == int(x["difference"])
        assert int(x["hits"]) - int(x["before"]) == int(x["difference"])
        sums[x["method"], x["reference"], x["axis"], x["outcome"]].append(x)
    for (m, r, axis, outcome), chunk in sums.items():
        active = outcome == "active"
        assert sum(int(x["pairs"]) for x in chunk) == (18125 if active else 13099)
        key = "a10" if active else "w10"
        assert sum(int(x["hits"]) for x in chunk) == int(bank[m][key])
        assert sum(int(x["before"]) for x in chunk) == int(bank[r][key])
        close(sum(float(x["map_share"]) for x in chunk),
              float(bank[m]["ap"]) - float(bank[r]["ap"]) if active else 0)
    # Reconstruct both matched-assignment references from their individual scores.
    base = rows("blocks", "scores")
    assert len(base) == 130 * 2 * 5
    paired = rows("blocks", "effects")
    assert len(paired) == 60
    for item in paired:
        key = item["metric"]
        subset = [r for r in base if r["role"] == "all" and r["graph"] == item["graph"]
                  and r["strategy"] == item["strategy"]]
        control = [r for r in subset if r["block"] == item["block"]]
        assert sorted(int(r["draw"]) for r in control) == list(range(32))
        aligned, = [float(r[key]) for r in subset if r["block"] == "original"]
        scores = [float(r[key]) for r in control]
        sign = -1 if key in {"w1", "w10"} else 1
        close(item["aligned"], aligned)
        close(item["control"], sum(scores) / 32)
        close(item["net"], sign * (aligned - sum(scores) / 32))
        assert sum(sign * (x - aligned) >= -1e-11 for x in scores) == int(item["as_good"])
        close(item["tail"], (int(item["as_good"]) + 1) / 33)
        if key == "ap":
            assert int(item["n"]) == 14631 and int(item["as_good"]) == 0
            assert float(item["minimum_omission"]) > 0
    comp = {(x["layout"], x["method"]): x for x in rows("competition", "summary")}
    assert len(comp) == 5 * 408
    for item in rows("competition", "contrasts"):
        a = comp[item["layout"], item["method"]]
        b = comp[item["layout"], item["reference"]]
        key = item["metric"]
        diff = float(a[key]) - float(b[key])
        if key in ("ap", "recall", "pref"):
            close(diff, item["mean"])
        else:
            close(diff, item["net"])
    for key in ["ind", "chem"]:
        for ref in ["direct", "matched"]:
            scores = [item for item in rows("competition", "roles")
                      if item["layout"] == "official" and item["metric"] == "ap" and
                      item["method"] == f"multiview__{key}__contest__contest" and
                      item["reference"] == f"{ref}__{key}__contest__contest"]
            assert len(scores) == 4 and sum(int(x["n"]) for x in scores) == 14631
            close(sum(float(x["net"]) for x in scores) / 14631,
                  float(comp["official", scores[0]["method"]]["ap"]) -
                  float(comp["official", scores[0]["reference"]]["ap"]))
    print(f"Verified {tables} tables, {count:,} rows, {len(parts)} component sums and {len(sums)} pair partitions.")


if __name__ == "__main__":
    verify()
