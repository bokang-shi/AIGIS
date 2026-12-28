"""Rebuild proposed manuscript panels from committed aggregate development records."""
from pathlib import Path
from html import escape
from collections import Counter
import argparse
import csv
import hashlib
import json

SOURCE = Path(__file__).resolve().parents[1]
TEAL, RUST, BLUE = "#007366", "#AC471A", "#365C99"
INK, SOFT, LINE = "#132E42", "#456279", "#DCE5E9"
W = 1060


def read(path):
    with (SOURCE / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def single(items, **filters):
    [item] = [r for r in items if all(r[k] == v for k, v in filters.items())]
    return item


def put(path, data):
    path.write_bytes(data.encode("utf8"))


def table(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def svg(path, heading, caption, values, ticks, note, *, legend, decimals):
    """Label, counts, effect size, bounds and series colour. All endpoints are visible."""
    start, x0, x1 = 144, 352, 766
    bottom = start + 55 * len(values)
    height = bottom + 118
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" '
         f'viewBox="0 0 {W} {height}" role="img" aria-labelledby="title description">',
         f'<title id="title">{escape(heading)}</title>',
         f'<desc id="description">{escape(caption)} {escape(note)}</desc>',
         f'<rect width="{W}" height="{height}" fill="#FFFFFF"/>',
         '<g font-family="Arial, Helvetica, sans-serif">']

    def text(x, y, word, size=16, weight=400, color=INK, anchor="start"):
        p.append(f'<text x="{x}" y="{y}" fill="{color}" font-weight="{weight}" '
                 f'font-size="{size}" text-anchor="{anchor}">{escape(str(word))}</text>')

    def line(a, b, c, d, col, width=1):
        p.append(f'<line x1="{a}" y1="{b}" x2="{c}" y2="{d}" stroke="{col}" stroke-width="{width}"/>')

    def x(t):
        assert ticks[0] <= t <= ticks[-1], (path, t)
        return round(x0 + (x1 - x0) * (t - ticks[0]) / (ticks[-1] - ticks[0]), 2)

    def num(t):
        return f"{t:+.{decimals}f}".replace("-", "−") if abs(t) > 5e-10 else f"{0:.{decimals}f}"

    text(30, 33, "AIGIS     /     DEVELOPMENT EVIDENCE", 14, 700, TEAL)
    text(30, 70, heading, 28, 700)
    text(30, 99, caption, 17, 400, SOFT)
    text(30, 131, legend[0], 14, 700, SOFT)
    text(305, 131, legend[1], 14, 700, SOFT, "end")
    text((x0 + x1) / 2, 131, legend[2], 14, 700, SOFT, "middle")
    text(1028, 131, "Change  [95% interval]", 14, 700, SOFT, "end")
    for i in range(0, len(values), 2):
        p.append(f'<rect x="20" y="{start + i*55}" width="1020" height="55" fill="#F4F8F9"/>')
    for tick in ticks:
        line(x(tick), start, x(tick), bottom, LINE if tick else SOFT, 1 if tick else 1.8)
        text(x(tick), bottom + 23, f"{tick:g}".replace("-", "−"), 14, 400, SOFT, "middle")
    for i, (label, size, mean, low, high, color) in enumerate(values):
        y = start + 28 + 55*i
        assert low <= mean <= high
        text(30, y+5, label, 16, 600)
        text(305, y+5, size, 16, 400, SOFT, "end")
        line(x(low), y, x(high), y, color, 3)
        for bound in (low, high):
            line(x(bound), y-5, x(bound), y+5, color, 2)
        p.append(f'<circle cx="{x(mean)}" cy="{y}" r="6.8" fill="{color}" stroke="white" stroke-width="1.8"/>')
        text(1028, y+5, f"{num(mean)}  [{num(low)}, {num(high)}]", 16, 600, color, "end")
    line(30, bottom+43, 1028, bottom+43, LINE)
    for i, s in enumerate(note.split("\n")):
        text(30, bottom+70+23*i, s, 15, 400, SOFT)
    put(path, "\n".join([*p, "</g>", "</svg>", ""]))


def transfer(dest):
    raw = read("biology/evidence/support/records.tsv")
    ticks = [-2, 0, 2, 4, 6, 8, 10, 12, 14]
    points, rows = [], []
    for label, category in [("Below 0.30", "<0.30"), ("0.30 to <0.50", "0.30-0.50"),
                            ("0.50 to <0.70", "0.50-0.70"), ("0.70 and up", ">=0.70")]:
        for sign in ("active", "weak"):
            r = single(raw, clock="pooled", category="similarity", stratum=category, sign=sign,
                       metric="ten", comparator="direct")
            assert abs(int(r["improved"]) - int(r["decreased"]) - float(r["net"])) < 1e-8
            vals = [100 * float(r[k]) for k in ("delta", "study_low", "study_high")]
            n = int(r["records"])
            rows.append(r)
            points.append((f"{label} · {sign}", f"{n:,}", *vals, TEAL if sign == "active" else RUST))
    table(dest / "distance.tsv", rows)
    svg(dest / "distance.svg", "Protein evidence helps most on distant chemistry",
        "Aligned protein posterior versus its direct control. Distance is measured from a known active at the reported receptor.",
        points, ticks, "A positive value means more measured interactions of that sign in the first ten. Additional weak returns are a cost.\n"
        "Study-group intervals. Excludes targets without an active precedent and off-axis records. These strata use outcome identities.",
        legend=("Nearest Tanimoto", "Records", "Return rate change in percentage points"), decimals=2)


def relay(dest):
    base = json.loads((SOURCE / "joint/tanimoto_evidence.json").read_bytes())["primary"]
    samples, out = [], []
    for label, cohort in [("Hashed, about 96", "late_hash96"), ("Dispersed, about 96", "late_spread96"),
                          ("Close, about 96", "late_near96"), ("Hashed, about 512", "late_hash512"),
                          ("Full omitted role", "late_whole"), ("With earlier block", "pooled_whole")]:
        records = base[cohort]
        row = single(records["effects"], method="kernel_relay", reference="kernel")
        a, b = [records["scores"][m] for m in ("kernel", "kernel_relay")]
        diff = b["map10"] - a["map10"]
        assert abs(row["delta"] - diff) < 2e-10
        assert b["a10"] - a["a10"] == row["gained_active"] - row["displaced_active"]
        assert b["w10"] - a["w10"] == row["gained_weak"] - row["displaced_weak"]
        for key, study in records["scores"].items():
            out.append(dict(population=cohort, method=key, **study))
        samples.append((label, f'{a["positive"]:,}', diff, row["low"], row["high"],
                        TEAL if cohort == "late_whole" else INK if cohort.startswith("pooled") else BLUE))
    table(dest / "libraries.tsv", out)
    svg(dest / "libraries.svg", "Larger libraries yield a stronger Joint Prediction gain",
        "The same molecular kernel supplies each Independent ranking and each library. All comparisons use positive queries for MAP.",
        samples, [-.01, 0, .01, .02, .03, .04, .05, .06],
        "The first five rows reuse the same 18,323 later molecules. Library size is distinct from the positive query denominator.\n"
        "The last row adds 3,518 earlier queries whose rankings remain individual. Intervals use groups of related reports.",
        legend=("Supplied library", "Positive", "Joint minus Independent MAP@10"), decimals=4)


def crossed(dest):
    data, points = [], []
    for label, population, parent in [("BindingDB", "bindingdb", "condition"),
                                       ("BioSNAP", "biosnap", "aligned_increment")]:
        folder = f"crossed/evidence/dual_graph/{population}/"
        summaries = read(folder + "summary.tsv")
        rows = read(folder + "comparisons.tsv")
        for item in summaries:
            data.append(item)
        for title, method, ref in [("edges", "relation", "direct"),
                                   ("increment", "add_paired_avg", parent)]:
            r = single(rows, method=method, reference=ref)
            n = int(single(summaries, method=method)["n"])
            values = [float(r[k]) for k in ("auroc", "auroc_lo", "auroc_hi")]
            points.append((label + " · " + title, f"{n:,}", *values, RUST if values[0] < 0 else TEAL))
    table(dest / "double_exclusion.tsv", data)
    svg(dest / "double_exclusion.svg", "Observation graphs help on BioSNAP but lose on BindingDB",
        "Development pairs exclude both the compound and protein clusters from supervised learning.",
        points, [-.020, -.015, -.010, -.005, 0, .005, .010],
        "Edges compare graph connections with direct attention. Increment compares the combined model with its prior anchor.\n"
        "Intervals reflect six repeated partitions. BioSNAP uses sampled negatives. The source rosters carry different labels.",
        legend=("Design contrast", "Pairs", "Paired AUROC difference"), decimals=4)


def generate(dest):
    dest.mkdir(exist_ok=True, parents=True)
    transfer(dest)
    relay(dest)
    crossed(dest)
    paths = [dest / f"{stem}.{ext}" for stem in ("distance", "libraries", "double_exclusion")
             for ext in ("tsv", "svg")]
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    put(dest / "hashes.json", json.dumps(files, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    generate(cli.parse_args().destination)
