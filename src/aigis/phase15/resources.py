"""Check private research files or restore a local archive to a new directory."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile


def config(name):
    if name not in {"inference", "training", "policies"}:
        raise ValueError(name)
    return json.loads(
        (Path(__file__).with_name("configs") / f"{name}.json").read_text(
            encoding="utf-8"
        )
    )


def inventory(name="inference"):
    """Return relative paths, byte counts and file digests. Reject unsafe paths."""
    manifest = config(name)
    if manifest.get("role") != name or manifest.get("format") != 1:
        raise ValueError("Incorrect resource manifest")
    seen = set()
    for item in manifest["files"]:
        rel = item["path"]
        path = PurePosixPath(rel)
        if (
            not path.parts
            or path.is_absolute()
            or str(path) != rel
            or ".." in path.parts
            or "\\" in rel
            or ":" in rel
            or rel.lower() in seen
        ):
            raise ValueError(f"Unsafe or duplicate resource name {rel!r}")
        seen.add(rel.lower())
        yield item


def _check(path, row, sizes_only):
    if not path.is_file() or path.stat().st_size != row["bytes"]:
        raise ValueError(f"Absent or wrong size: {row['path']}")
    if not sizes_only:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {row['path']}")


def verify(root, name="inference", *, sizes_only=False):
    """Check one resource layer. Training assets are additional to inference."""
    root = Path(root).expanduser().resolve(strict=True)
    total = count = 0
    for item in inventory(name):
        _check(root / item["path"], item, sizes_only)
        total += item["bytes"]
        count += 1
    return dict(
        role=name,
        files=count,
        bytes=total,
        verification="size" if sizes_only else "sha256",
    )


def restore(archive, directory, name="inference"):
    """Expand only the exact signed-off members, without replacing existing files."""
    root = Path(directory).expanduser().resolve()
    rows = list(inventory(name))
    if name == "inference":
        if root.exists():
            raise FileExistsError("Choose a new directory")
    else:
        verify(root, "inference")
    with zipfile.ZipFile(archive) as z:
        expected = {r["path"] for r in rows} | {"_AIGIS_INVENTORY.json"}
        if set(z.namelist()) != expected or len(z.namelist()) != len(expected):
            raise ValueError("Archive contents differ from the pinned inventory")
        if any(z.getinfo(row["path"]).file_size != row["bytes"] for row in rows):
            raise ValueError("Unexpected member size")
        root.mkdir(parents=True, exist_ok=name != "inference")
        if shutil.disk_usage(root).free < sum(row["bytes"] for row in rows):
            raise OSError("Insufficient space to restore this archive")
        for row in rows:
            out = root / row["path"]
            if not out.resolve().is_relative_to(root) or out.exists():
                raise FileExistsError(out)
        for row in rows:
            out = root / row["path"]
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(row["path"]) as src, out.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024**2)
            _check(out, row, False)
    return dict(
        role=name,
        files=len(rows),
        bytes=sum(x["bytes"] for x in rows),
        verification="sha256",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for method in ("verify", "restore"):
        sub = commands.add_parser(method)
        sub.add_argument("root", type=Path)
        sub.add_argument(
            "--profile", choices=("inference", "training"), default="inference"
        )
        if method == "restore":
            sub.add_argument("archive", type=Path)
        else:
            sub.add_argument("--sizes-only", action="store_true")
    args = parser.parse_args()
    if args.command == "verify":
        print(json.dumps(verify(args.root, args.profile, sizes_only=args.sizes_only)))
    else:
        print(json.dumps(restore(args.archive, args.root, args.profile)))


if __name__ == "__main__":
    main()
