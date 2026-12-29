"""Check the historical research inventory without loading any private model.

The public check expands the encoder manifest and validates symbolic paths,
digests, file counts and byte totals. Use --verify in an authorised allocation
to hash private files. Never discovers files or writes model data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "src" / "aigis"
CARD = SOURCE / "release" / "historical_assets.json"
ENCODER = SOURCE / "phase15" / "configs" / "inference.json"
INVENTORY = HERE / "historical-inventory.json"
ROOTS = frozenset(("WORK", "LAST", "XVIII", "XIX", "XX"))
DIGEST = re.compile("[0-9a-f]{64}")
STAGES = ("encoder", "receiver", "joint", "extended")
INDEX_SHA256 = "58660666416cf6c1778937b05e511b470e783dedc1f6d7ed8c666d35320b49f8"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(test: bool, detail: str) -> None:
    if not test:
        raise ValueError(detail)


def check_symbol(name: str) -> None:
    path = PurePosixPath(name)
    require(
        bool(re.fullmatch(r"[A-Za-z0-9_./-]+", name))
        and str(path) == name
        and len(path.parts) >= 2
        and path.parts[0] in ROOTS
        and ".." not in path.parts,
        f"Unexpected symbolic asset path {name!r}",
    )


def load() -> dict:
    require(digest(INVENTORY) == INDEX_SHA256, "Historical inventory digest mismatch")
    record = json.loads(INVENTORY.read_bytes())
    require(digest(CARD) == record["card_sha256"], "Historical asset map digest mismatch")
    card = json.loads(CARD.read_bytes())
    prefix = card["locations"]["AIGIS_NATIVE_REFERENCE"]
    check_symbol(prefix)
    entries = {}

    def add(name: str, item: dict) -> None:
        if name.startswith("ACQUIRED/"):
            name = prefix + name[len("ACQUIRED"):]
        check_symbol(name)
        require(name not in entries, f"Duplicate asset {name}")
        require(type(item["bytes"]) is int and item["bytes"] > 0, f"Invalid size for {name}")
        require(bool(DIGEST.fullmatch(item["sha256"])), f"Invalid digest for {name}")
        require(item["stage"] in STAGES, f"Invalid stage for {name}")
        require(type(item["prior_pin"]) is bool, f"Missing hash provenance for {name}")
        entries[name] = item

    for name, expected in card["files"].items():
        if name.startswith("wheel/"):
            require(digest(SOURCE.parent / name[6:]) == expected, f"Source mismatch for {name}")

    encoder = json.loads(ENCODER.read_bytes())["files"]
    require(len(encoder) == 870, "Encoder manifest count changed")
    for item in encoder:
        add("WORK/resources/" + item["path"], {
            "stage": "encoder", "prior_pin": True,
            "bytes": item["bytes"], "sha256": item["sha256"],
        })
    for name, item in record["additional_files"].items():
        add(name, item)
    for name, expected in card["files"].items():
        if not name.startswith("wheel/"):
            require(entries[name]["sha256"] == expected, f"Asset map mismatch for {name}")
    for stage in STAGES:
        items = [v for v in entries.values() if v["stage"] == stage]
        require(totals(items) == record["stages"][stage], f"Bad totals for {stage}")
    require(totals(entries.values()) == record["total"], "Historical totals mismatch")
    return entries


def totals(items) -> dict:
    values = list(items)
    return {
        "files": len(values),
        "bytes": sum(item["bytes"] for item in values),
        "prior_pins": sum(item["prior_pin"] for item in values),
    }


def verify(entries: dict) -> None:
    roots = {}
    for name, entry in entries.items():
        key, suffix = name.split("/", 1)
        if key not in roots:
            root = Path(os.environ.get(key, ""))
            require(root.is_absolute() and root.is_dir(), f"Missing absolute directory for {key}")
            roots[key] = root.resolve(strict=True)
        path = (roots[key] / suffix).resolve(strict=True)
        require(path.is_relative_to(roots[key]) and path.is_file(), f"Invalid location for {name}")
        require(path.stat().st_size == entry["bytes"], f"Size mismatch for {name}")
        require(digest(path) == entry["sha256"], f"Hash mismatch for {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Read and hash private files")
    parser.add_argument("--stage", action="append", choices=STAGES,
                        help="Select one or more inventory groups. The default is all groups.")
    args = parser.parse_args()
    entries = {k: v for k, v in load().items() if not args.stage or v["stage"] in args.stage}
    if args.verify:
        verify(entries)
    print(json.dumps({"verified": "private files" if args.verify else "public metadata",
                      **totals(entries.values())}, sort_keys=True))


if __name__ == "__main__":
    main()
