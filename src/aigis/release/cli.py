"""Predict human protein targets from molecules and libraries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from research.phase20.interface import encode, write_new

from . import __version__
from .contracts import prepare, read_request, verify
from .installation import Installation, check_sources
from .prediction import configuration, default_installation, predict


def parser():
    cli = argparse.ArgumentParser(prog="aigis", description=__doc__)
    cli.add_argument("--version", action="version", version=__version__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("prepare", "validate and canonicalise inputs without a model"),
        ("predict", "predict a complete request on an installed model"),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("request", type=Path, help="UTF-8 JSON request")
        command.add_argument("output", type=Path, help="new private directory")
        if name == "predict":
            command.add_argument("--local-reviewed", action="store_true",
                                 help=argparse.SUPPRESS)
            engines = command.add_mutually_exclusive_group()
            engines.add_argument("--installation", type=Path, help="override the configured local installation")
            engines.add_argument("--provider", type=Path, help="opt into a trusted scheduled worker")
    batch = commands.add_parser("batch", help="run whole requests in sequence in a shared workspace")
    batch.add_argument("output", type=Path, help="new private directory")
    batch.add_argument("requests", type=Path, nargs="+", help="one or more UTF-8 JSON requests in order")
    batch.add_argument("--installation", type=Path, help="override the configured local installation")
    sample = commands.add_parser("example", help="copy one included request to a new JSON file")
    sample.add_argument("name", choices=["single", "library", "reviewed", "selective-response"])
    sample.add_argument("output", type=Path)
    verify_command = commands.add_parser("verify", help="check all outputs against their receipt")
    verify_command.add_argument("output", type=Path)
    verify_command.add_argument("--request", type=Path, help="also bind to the supplied request")
    config = commands.add_parser("configure", help="record trusted private paths, without copying assets")
    config.add_argument("installation", type=Path, help="new private JSON file")
    config.add_argument("--home", type=Path, required=True, help="parent directory of the private campaign roots")
    config.add_argument("--threads", type=int, default=2)
    config.add_argument("--established", choices=["kernel", "average", "agreement", "standard", "on", "off"], default="on",
                           metavar="{on,off}")
    config.add_argument("--reviewed", action="store_true")
    config.add_argument("--response", action="store_true")
    config.add_argument("--auxiliary-python", type=Path, help="Torch environment for proteome or response")
    check = commands.add_parser("check", help="verify source pins and optionally all installed model assets")
    check.add_argument("--installation", type=Path)
    check.add_argument("--inventory", type=Path, help="write a new private inventory of verified files")
    check.add_argument("--files-from", type=Path, help="write a new private NUL-separated rsync list")
    serve = commands.add_parser("serve", help="start authenticated private staging on IPv4 loopback")
    modes = serve.add_mutually_exclusive_group()
    modes.add_argument("--installation", type=Path, help="override the configured local installation")
    modes.add_argument("--prepare-only", action="store_true", help="enable chemistry previews only")
    serve.add_argument("--warm", action="store_true", help="keep loaded models between requests (automatic with a Windows cache)")
    for command in (check, batch, serve):
        command.add_argument("--accelerated", action="store_true",
                             help="check or use the exact Linux AVX2 warm backend (+2.24 GiB of arrays)")
    for command in (batch, serve):
        command.add_argument("--target-index", action="store_true",
                             help="use a warm target index with --accelerated (+31.65 MiB of arrays)")
        command.add_argument("--reuse-repeats", action="store_true",
                             help="reuse exact within-request molecular calculations with --accelerated")
    serve.add_argument("--local-reviewed", action="store_true",
                       help=argparse.SUPPRESS)
    serve.add_argument("--local-specialist", type=Path, help=argparse.SUPPRESS)
    serve.add_argument("--provider", type=Path, help="offer an additional scheduled prediction route")
    serve.add_argument("--open", action="store_true", help="open the loopback website after startup")
    serve.add_argument("--port", type=int, default=8765)
    return cli


def execute(args):
    if args.command == "example":
        path = Path(__file__).with_name("examples.json")
        sample = json.loads(path.read_bytes())[args.name]
        write_new(args.output, (json.dumps(sample, indent=2, sort_keys=True) + "\n").encode())
        return dict(example=args.name, rows=len(sample["queries"]))
    if args.command == "prepare":
        return prepare(read_request(args.request)[1], args.output)
    if args.command == "verify":
        return verify(args.output, read_request(args.request)[1] if args.request else None)
    if args.command == "configure":
        # Keep a venv executable's symlink intact.
        python = str(args.auxiliary_python.expanduser().absolute()) if args.auxiliary_python else None
        inst = Installation.at_home(
            args.home, established={"on": "agreement", "standard": "agreement", "off": None}.get(args.established, args.established),
            reviewed=args.reviewed, response=args.response, auxiliary_python=python, threads=args.threads)
        inst.save(args.installation)
        return dict(configured=inst.groups, threads=inst.threads, verified=False)
    if args.command == "check":
        info = check_sources()
        if args.accelerated:
            from .installation import accelerated_backend
            info["acceleration"] = accelerated_backend().preflight()
        if args.installation:
            settings, prior, runtime = configuration(args.installation)
            from .discovery import configured
            if configured(args.installation):
                info["additional_targets"] = True
            installation = Installation.read(settings)
            if prior:
                from .local_specialist import DesktopSpecialist
                info["admission_files"] = len(DesktopSpecialist(prior).files)
                if runtime:
                    from .fast_runtime import Cache
                    info["runtime_sha256"] = Cache.load(runtime, settings, prior).sha256
            if args.accelerated:
                from .session import supported
                supported(installation)
            detail = installation.audit()
            if args.files_from:
                write_new(args.files_from, installation.files_from(detail))
            if args.inventory:
                write_new(args.inventory, encode(detail))
            info.update(groups=detail["groups"], private_files=len(detail["files"]),
                        private_bytes=detail["bytes"])
        elif args.inventory or args.files_from:
            raise ValueError("An inventory or transfer list requires --installation.")
        return info
    if args.command == "predict":
        return predict(args.request, args.output, args.installation,
                       local_reviewed=args.local_reviewed,
                       provider=args.provider)
    if args.command == "batch":
        from .session import batch
        settings, prior, runtime = configuration(args.installation)
        if runtime:
            if args.accelerated or args.reuse_repeats or args.target_index:
                raise ValueError("The desktop installation already configures its checked workers.")
            from .fast_runtime import batch as local_batch
            return local_batch(args.requests, args.output, settings, prior, runtime)
        if prior:
            raise ValueError("Use predict for whole libraries with learned admission.")
        return batch(args.requests, args.output, settings, accelerated=args.accelerated,
                     reuse_repeats=args.reuse_repeats, target_index=args.target_index)
    if args.command == "serve":
        from .staging import serve
        if args.prepare_only and (args.provider or args.local_specialist):
            raise ValueError("Preparation cannot use a prediction provider.")
        path = args.installation
        if not args.prepare_only and path is None:
            path = default_installation()
            if path is None:
                raise ValueError("Supply --installation for a fitted workspace or --prepare-only for preview.")
        serve(path, args.port, provider_path=args.provider, open_browser=args.open,
              local_reviewed=args.local_reviewed, specialist_path=args.local_specialist,
              warm=args.warm, accelerated=args.accelerated,
              reuse_repeats=args.reuse_repeats, target_index=args.target_index)
        return None
    raise ValueError("Unknown command.")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        receipt = execute(args)
    except (ValueError, OSError, KeyError, ImportError, TypeError, RuntimeError, ArithmeticError) as error:
        print(f"aigis: {error}", file=sys.stderr)
        return 2
    if receipt is not None:
        print(json.dumps(receipt, sort_keys=True))
    return 0

def entry(argv=None):
    """Use the production CLI by default while preserving unambiguous legacy commands."""
    args = list(sys.argv[1:] if argv is None else argv)
    old = {"fusion", "expanded", "general", "compact", "transfer", "research",
           "index", "configurations"}
    if args and (args[0] in old or (args[0] == "predict" and
                                  any(s.split("=", 1)[0] == "--reference" for s in args))):
        from aigis.cli import main as legacy
        return legacy(args)
    return main(args)
