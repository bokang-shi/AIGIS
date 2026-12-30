"""Build machine-local acceleration artifacts for an installed Windows release.

Run once in the chemistry environment using the original two-file operator
manifest. Never include the generated directory in a wheel or a public checkout.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from research.phase20.interface import checked_json, encode, write_new
from .fast_runtime import Cache, MEMBERS, SCHEMA
from .installation import Installation, check_sources, file_sha
from .local_specialist import DesktopSpecialist
from .prediction import configuration


def bind(settings, prior, components, directory):
    """Bind known-good install-time digests. Do not sign untrusted cache contents."""
    directory = Path(directory).resolve(strict=True)
    settings, prior = Path(settings).resolve(strict=True), Path(prior).resolve(strict=True)
    runtime, output = directory / "runtime.json", directory / "aigis.json"
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    data = dict(schema=SCHEMA, installation_sha256=file_sha(settings),
                admission_sha256=file_sha(prior), cache=components)
    write_new(runtime, encode(data))
    Cache.load(runtime, settings, prior).check()
    write_new(output, encode(dict(installation=str(settings), admission=str(prior),
                                  runtime=runtime.name)))
    return output


def _part(kind, setup, target, receipt):
    settings, prior, _ = configuration(setup)
    if kind == "encoder":
        from .fast_encoder import build_cache
        pin = build_cache(prior, target)
    elif kind == "receiver":
        from .fast_receiver_store import install
        pin = install(prior, target)
    elif kind == "history":
        from .fast_receiver_history import install_history
        base = checked_json(receipt.with_name("receiver.json").read_bytes())
        pin = install_history(prior, target, base["sha256"])
    elif kind == "panel":
        from .worker import _worker_scratch
        from .fast_panel_cache import build_cache
        _worker_scratch(Path.cwd())
        pin = build_cache(Installation.read(settings), target)
    elif kind == "reviewed":
        from .fast_reviewed_cache import build_cache
        pin = build_cache(Installation.read(settings), target)
    elif kind == "projection":
        from .fast_projection import compile_native
        target.mkdir(mode=0o700)
        target = compile_native(target)
        pin = file_sha(target)
    else:
        raise ValueError("Unrecognized installer component.")
    result = dict(path=str(target), sha256=pin)
    if kind == "history":
        result.update(history=True)
    write_new(receipt, encode(result))


def install(setup, directory):
    setup = Path(setup).resolve(strict=True)
    settings, prior, runtime = configuration(setup)
    if not prior or runtime:
        raise ValueError("Use the original local model installation as input.")
    check_sources()
    model = DesktopSpecialist(prior)
    deployment = Installation.read(settings)
    if not deployment.established or deployment.threads != model.threads or model.threads > 8:
        raise ValueError("Use matching 1–8 CPU thread allocations for the two installations.")
    folder = Path(directory).absolute()
    if folder.exists() or folder.is_symlink():
        raise FileExistsError("Choose a new private output directory.")
    if shutil.disk_usage(folder.parent).free < 26 * 2**30:
        raise OSError("Allow 26 GiB of free disk space for installation including working space.")
    deployment.audit()
    folder.mkdir(mode=0o700)
    folder = folder.resolve()
    parts = ["encoder", "receiver", "history", "panel", "projection"]
    if deployment.reviewed:
        parts.append("reviewed")
    records = {}
    for kind in parts:
        print("Building " + kind, file=sys.stderr, flush=True)
        name = "receiver" if kind == "history" else kind
        receipt = folder / (kind + ".json")
        with tempfile.TemporaryDirectory(prefix="aigis-install-") as tmp:
            scratch = Path(tmp).resolve()
            env = deployment.worker_env(scratch)
            # Run the two independent Python stacks exactly as installed.
            python = model.gpu if kind in ("receiver", "history") else model.chemistry
            entry = ("import sys;sys.path.append(sys.argv[1]);from pathlib import Path;"
                     "from aigis.release.fast_install import _part;"
                     "_part(sys.argv[2],*map(Path,sys.argv[3:]))")
            subprocess.run([str(python), "-B", "-P", "-c", entry,
                            str(model.chemistry.parents[1] / "Lib/site-packages"),
                            kind, str(setup), str(folder / name), str(receipt)],
                           env=env, cwd=scratch, stdin=subprocess.DEVNULL, check=True)
        record = checked_json(receipt.read_bytes())
        member = "history/manifest.json" if kind == "history" else MEMBERS[name]
        if file_sha(Path(record["path"]) / member) != record["sha256"]:
            raise ValueError("Changed installer output for " + name + ".")
        records[name] = record
        model.check()
    return bind(settings, prior, records, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("installation", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(install(args.installation, args.destination))


if __name__ == "__main__":
    main()
