"""Operator-owned installation of digest-bound native inference assets.

An inference request never supplies a path, root, executable or trusted digest.
The full local audit follows member manifests without importing private code.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import os
from pathlib import Path, PurePosixPath
import re
import sys

from research.phase20.interface import checked_json, encode, write_new

HERE = Path(__file__).resolve().parent
ORDERING = "371085238ed1b011015eaefb185cd88d76cb0d1b9387e4551b44ab2cb1360c5b"
ENGINE = "6beaa1f89fdf3a3ea755d45694bda483c83fcdd4712f7b0d85b79ee67ac3cd24"
ASSETS = "f785d14397e20d67d96d5cf5aad9c8b55264fad2fb666c27d3b97a91d52eae33"
AGREEMENT_SOURCE = "ca943e0d1f726529b1026265810acf8375c85750fac9c10567eeb43e468dce24"
AGREEMENT_ASSETS = "186def8c1be32d72913d58ac23146363507bd000a3d5ec1e6eb7c21b0ae4bb03"
INDEX_SOURCE = "31d6dfa0f07bf311f5e3a7a471a9494d43825e1bb6ddce3d21bfda45c4f6aa83"
INDEX_KERNEL = "20096e98a00e2b298e26cc422ba460f6e7c5158f54e5a209ff791a8af41cdfcb"
REPETITION_SOURCE = "29611ec4b0dd8bf23ad6ba17c67ef545bcc3d89efe923c26abf20a82a4998538"
ACCELERATION_SOURCE = "12a0599d14a007523bc03fa901fcab0d364167ba07f657e62132fede525cad66"
BIOLOGY_ROOT = "bio-20261222"
BIOLOGY = "5bad6af12d4965073929c858e9571dfa5f0401496032dd3c948118ae2d5524cf"
AGREEMENT_ROOT = "phase22-20261229"
LAYOUT = {
    "WORK": "phase17-cx3-20261221",
    "XVIII": "phase18-20261225",
    "XIX": "phase19-20261226",
    "XX": "phase20-20261228",
}
AXIS = "XX/workstation/integration/established-ac43e52d0b7d3bb5.tsv"
SHA = re.compile("[a-f0-9]{64}")


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def index(name: str, pin: str) -> dict:
    path = HERE / name
    if file_sha(path) != pin:
        raise ValueError(f"Unexpected {name}. Reinstall the research wheel.")
    return checked_json(path.read_bytes())


def implementation() -> Path:
    source = importlib.util.find_spec("research.phase20")
    if not source or not source.origin:
        raise ImportError("Missing inference sources. Install the research wheel.")
    return Path(source.origin).resolve().parents[2]


def check_sources() -> dict:
    """Verify the exact native sources installed alongside the package."""
    base = implementation()
    files = index("engine.json", ENGINE)["files"]
    for name, expected in files.items():
        if name.startswith("aigis/"):
            path = HERE.parent / name.split("/", 1)[1]
        else:
            path = base / name
        if not path.is_file() or file_sha(path) != expected:
            raise ValueError(f"Missing or changed inference engine file {name}.")
    index("assets.json", ASSETS)
    check_ordering()
    if file_sha(HERE / "experimental.py") != AGREEMENT_SOURCE:
        raise ValueError("Unexpected Agreement implementation. Reinstall the research wheel.")
    index("experimental.json", AGREEMENT_ASSETS)
    return dict(files=len(files), ordering_sha256=ORDERING, engine_sha256=ENGINE, assets_sha256=ASSETS,
                agreement_source_sha256=AGREEMENT_SOURCE, agreement_assets_sha256=AGREEMENT_ASSETS)


def check_ordering():
    """Pin only the fresh-input subset of the active research branch."""
    card = index("ordering.json", ORDERING)
    root = implementation()
    for name, pin in card["files"].items():
        if file_sha(root / name) != pin:
            raise ValueError(f"Changed ordering implementation {name}.")
    return card


def index_backend():
    """Check both source files before loading an optional secondary index."""
    if (file_sha(HERE / "target_index.py") != INDEX_SOURCE
            or file_sha(HERE / "target_index.cpp") != INDEX_KERNEL):
        raise ValueError("Unexpected target index implementation. Reinstall the research wheel.")
    accelerated_backend()
    from . import target_index
    return target_index


def repetition_backend():
    """Require only for the explicitly selected established CPU worker."""
    if file_sha(HERE / "repetitions.py") != REPETITION_SOURCE:
        raise ValueError("Unexpected repeated-row implementation. Reinstall the research wheel.")
    from . import repetitions
    return repetitions


def accelerated_backend():
    """Require the tested module only for the operator-selected alternative."""
    if file_sha(HERE / "acceleration.py") != ACCELERATION_SOURCE:
        raise ValueError("Unexpected acceleration implementation. Reinstall the research wheel.")
    from . import acceleration
    return acceleration


def _absolute(value, field):
    if type(value) is not str or not value or not Path(value).is_absolute():
        raise ValueError(f"Use an absolute path for {field}.")
    return Path(value)


def _relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if not name or "\\" in name or ":" in name or path.is_absolute() or ".." in path.parts:
        raise ValueError("Invalid relative path in the model registry.")
    return path


@dataclass(frozen=True)
class Installation:
    roots: dict[str, str]
    established: str | None = "kernel"
    reviewed: bool = False
    response: bool = False
    auxiliary_python: str | None = None
    threads: int = 2

    def __post_init__(self):
        expected = set(LAYOUT) | ({"XXII"} if self.established == "agreement" else set())
        if self.established and isinstance(self.roots, dict) and "BIO" in self.roots:
            expected.add("BIO")
        if type(self.roots) is not dict or set(self.roots) != expected:
            raise ValueError("Unexpected asset roots for this installation.")
        for name, value in self.roots.items():
            _absolute(value, name)
        if self.established not in (None, "kernel", "average", "agreement"):
            raise ValueError("Unknown established model.")
        if type(self.reviewed) is not bool or type(self.response) is not bool:
            raise ValueError("Use Boolean reviewed and response switches.")
        if not (self.established or self.reviewed):
            raise ValueError("Install at least one target catalogue.")
        if type(self.threads) is not int or not 1 <= self.threads <= 8:
            raise ValueError("Configure 1 to 8 allocated CPU threads.")
        if self.reviewed or self.response:
            _absolute(self.auxiliary_python, "auxiliary_python")
        elif self.auxiliary_python is not None:
            raise ValueError("No auxiliary interpreter is needed for this installation.")

    @classmethod
    def at_home(cls, home: Path, **kwargs):
        home = home.expanduser().resolve()
        roots = {k: str(home / sub) for k, sub in LAYOUT.items()}
        if kwargs.get("established", "kernel"):
            roots["BIO"] = str(home / BIOLOGY_ROOT)
        if kwargs.get("established") == "agreement":
            roots["XXII"] = str(home / AGREEMENT_ROOT)
        return cls(roots, **kwargs)

    @classmethod
    def read(cls, path: Path):
        data = checked_json(path.read_bytes())
        if set(data) != set(cls.__dataclass_fields__):
            raise ValueError("Unexpected installation keys. Use aigis-research configure.")
        return cls(**data)

    def save(self, path: Path):
        write_new(path, encode(asdict(self)))

    @property
    def groups(self):
        groups = []
        if self.established:
            groups.extend(("established", "kernel"))
            if self.established in ("average", "agreement"):
                groups.append(self.established)
        if self.reviewed:
            groups.append("reviewed")
        if self.response:
            groups.append("response")
        return tuple(groups)

    def accepts(self, request):
        if request.coverage == "reviewed" and not self.reviewed:
            raise ValueError("The reviewed catalogue is not installed.")
        if request.coverage == "established" and not self.established:
            raise ValueError("The established catalogue is not installed.")
        if request.response and not self.response:
            raise ValueError("The optional response model is not installed.")

    def path(self, name: str) -> Path:
        key, relative = name.split("/", 1)
        if key == "BIO" and self.established and key not in self.roots:
            # Older configurations inherited this path from a cluster shell.
            return Path(self.roots["XX"]).parent / BIOLOGY_ROOT / _relative(relative)
        return Path(self.roots[key]) / _relative(relative)

    def locations(self, name: str) -> dict[str, str]:
        spec = index("assets.json", ASSETS)[name]
        return {role: str(self.path(path)) for role, path in spec["locations"].items()}

    def worker_env(self, scratch: Path) -> dict[str, str]:
        """Run inside a private working directory with CPU-only, installed Python engines."""
        budget = int(os.environ.get("THREADS", self.threads))
        if self.threads > budget:
            raise ValueError("Configured threads exceed the worker allocation.")
        if sys.flags.optimize:
            raise RuntimeError("Native inference requires Python assertions.")
        env = dict(os.environ)
        for key in ("PYTHONHOME", "PYTHONOPTIMIZE", "AIGIS_SOURCE", "AIGIS_RESOURCES",
                    "AIGIS_PRIVATE", "AIGIS_STAGING_TOKEN"):
            env.pop(key, None)
        dirs = list(dict.fromkeys([str(HERE.parents[1]), str(implementation())]))
        env.pop("BIO", None)
        if self.established:
            env["BIO"] = str(self.path("BIO/inputs/biology.npz").parents[1])
        if os.name == "nt":
            env.update(TEMP=str(scratch), TMP=str(scratch))
        env.update(self.roots, TMPDIR=str(scratch), SCR=str(scratch),
                   PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=os.pathsep.join(dirs), PYTHONSAFEPATH="1",
                   AIGIS_REVIEW_PYTHON=sys.executable, CUDA_VISIBLE_DEVICES="-1",
                   OPENBLAS_NUM_THREADS="1")
        for k in ("THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = str(self.threads)
        return env

    def audit(self) -> dict:
        """Verify selected manifests and all referenced files, including nested releases."""
        if self.auxiliary_python and not os.access(self.auxiliary_python, os.X_OK):
            raise ValueError("The configured auxiliary Python executable is unavailable.")
        assets = index("assets.json", ASSETS)
        if self.established == "agreement":
            entries = index("experimental.json", AGREEMENT_ASSETS)["files"]
            assets["agreement"] = {"files": {"XXII/" + k: v for k, v in entries.items()}}
        files = {}
        if self.established:
            self._walk("BIO/inputs/biology.npz", BIOLOGY, files)
        for group in self.groups:
            for label, pin in assets[group]["files"].items():
                path = self.path(label)
                if label.startswith("XX/models/joint/") and label.endswith("/index.json"):
                    entries = [path, *path.parent.glob("*/index.json")]
                    found = [item for item in entries if item.is_file() and
                             item.resolve().is_relative_to(path.parent.resolve()) and file_sha(item) == pin]
                    if len(found) != 1:
                        raise ValueError(f"Expected one matching bundle for {label}.")
                    label = (PurePosixPath(label).parent /
                             found[0].relative_to(path.parent).as_posix()).as_posix()
                self._walk(label, pin, files)
        additional = ({"agreement_assets_sha256": AGREEMENT_ASSETS}
                      if self.established == "agreement" else {})
        return {"schema": "aigis-local-inventory-v1", "groups": list(self.groups), **additional,
                "assets_sha256": ASSETS, "files": files,
                "bytes": sum(v["bytes"] for v in files.values())}

    def files_from(self, inventory: dict) -> bytes:
        """NUL-delimited paths for operator-managed, incremental restores with rsync."""
        home = Path(self.roots["XX"]).parent
        layout = dict(LAYOUT)
        if "BIO" in self.roots:
            layout["BIO"] = BIOLOGY_ROOT
        if self.established == "agreement":
            layout["XXII"] = AGREEMENT_ROOT
            if inventory.get("agreement_assets_sha256") != AGREEMENT_ASSETS:
                raise ValueError("Unexpected Agreement inventory.")
        if any(Path(self.roots[key]) != home / sub for key, sub in layout.items()):
            raise ValueError("A single restore list requires the default roots under one home.")
        if (inventory.get("assets_sha256") != ASSETS or inventory["groups"] != list(self.groups)
                or not inventory["files"]):
            raise ValueError("Restore list and installation disagree.")
        paths = []
        for label in inventory["files"]:
            path = self.path(label)
            if path.is_symlink() or path.resolve() != path:
                raise ValueError("Restore lists require regular assets inside the installation.")
            paths.append(path.relative_to(home).as_posix())
        return b"".join(path.encode("utf8") + bytes([0]) for path in sorted(paths))

    def _walk(self, label, pin, files):
        if label in files:
            if files[label]["sha256"] != pin:
                raise ValueError(f"Conflicting manifests for {label}.")
            return
        path = self.path(label)
        if not SHA.fullmatch(pin) or not path.is_file() or file_sha(path) != pin:
            raise ValueError(f"Missing or changed private asset {label}.")
        files[label] = dict(sha256=pin, bytes=path.stat().st_size)
        folder = PurePosixPath(label).parent

        def child(name, value, base=folder):
            relative = _relative(name)
            key = value["sha256"] if isinstance(value, dict) else value
            self._walk((base / relative).as_posix(), key, files)

        if path.name == "SHA256SUMS":
            for row in path.read_text(encoding="utf8").splitlines():
                key, name = row.split("  ", 1)
                child(name, key)
        elif label.startswith("XX/models/admission/") and path.name in ("serve.json", "manifest.json"):
            doc = checked_json(path.read_bytes())
            if path.name == "manifest.json":
                child("library.npz", doc["library"])
                root, role = folder.parent / "wave_fit_A", "role"
            else:
                root, role = folder, "fold"
            for k, section in doc["models"].items():
                for name, key in section.items():
                    child(f"{role}{k}/{name}.txt", key, root)
        elif label.startswith("XX/models/joint/") and path.name == "index.json":
            doc = checked_json(path.read_bytes())
            if "carrier_raw" in folder.parts:
                for name, key in doc["weights"].items():
                    child(f"{name}.txt", key)
            else:
                for name, record in doc["files"].items():
                    child(f"{name}.txt", record["sha"])
        elif label.startswith("XVIII/workstation/") and path.name in (
                "pack.json", "course.json", "consensus_stable.json"):
            doc = checked_json(path.read_bytes())
            for name, key in doc["sources" if path.name == "consensus_stable.json" else "files"].items():
                child(name, key)
            if path.name == "course.json":
                self._walk("XVIII/inputs/training/prints.npy", doc["historical"], files)
        elif folder.parent == PurePosixPath("XVIII/publication/bundles") and path.name == "manifest.json":
            doc = checked_json(path.read_bytes())
            for name, key in doc["files"].items():
                child(name, key)
            if folder.name == "library-2854b6ff99e84e7c":
                child(doc["broad"] + "/manifest.json",
                      "3285f623d301c40c477ef714b4b0f334158b3c54a00c9a65ebadc9f75174cfb3",
                      folder.parent)
            elif doc.get("conditioned_sha256"):
                for role in ("base", "biology", "integrated", "conditioned"):
                    child(doc[role] + "/manifest.json", doc[role + "_sha256"], folder.parent)
