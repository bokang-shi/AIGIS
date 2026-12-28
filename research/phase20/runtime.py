"""Create an isolated source layout for one private inference process."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .interface import checked_json, digest, write_new

SOURCE_MANIFEST = "10e2c323e9bccb7c88308369f68c7485908e1f2931e1d285d3bdd29c4aa21eab"
POPULATION_DISTRIBUTION = "6cf16730dec793f05401d06bcdec41be3fab4b3e6696a2e1e18d2df4ab13e44d"
POPULATION_MANIFEST = "c043b967ff2ccbc2a7a1efd7d7f9add4710ce4e315551118e0fb74e1b31de1d3"
ACQUISITION = "acquisition-projected"
ACQUISITION_MANIFEST = "f461fdbea35ffc6ac3a22b043a4bc277e893af716e2698033edbc8be9987878f"
ISOLATED = "acquisition-isolated"
ISOLATED_MANIFEST = "d424cf57ec592cf299496f7cd221524ae87097713e557a994e7dea90f4a9f360"
TILED = "acquisition-tiled"
TILED_MANIFEST = "13fa6454a807baafdce5a812ba3b35e176a53077d84529ef8f90a3cccbfbf165"
RESIDENT = "acquisition-resident"
RESIDENT_MANIFEST = "eab4b7bc479d7f4e73483931972a4fa19b31f26b3a75f343c933f7ede2dbcc2a"
ACQUISITION_ENGINES = (ACQUISITION, ISOLATED, TILED, RESIDENT)
POPULATION_ENGINES = ("population", "population-projected", *ACQUISITION_ENGINES)
ROOT = Path(__file__).resolve().parent.parent


def _manifest(name, expected):
    raw = (ROOT / "phase20/native" / name).read_bytes()
    if digest(raw) != expected:
        raise ValueError("Unrecognised worker code manifest.")
    return checked_json(raw)


def population():
    return _manifest("population.json", POPULATION_MANIFEST)


def acquisition(engine=ACQUISITION):
    release = _manifest("acquisition.json", ACQUISITION_MANIFEST)
    if release["base_sha256"] != POPULATION_MANIFEST:
        raise ValueError("Reconstruction requires the approved population encoder.")
    chain = []
    if engine in (ISOLATED, TILED, RESIDENT):
        chain.append(("isolated.json", ISOLATED_MANIFEST, ACQUISITION_MANIFEST))
    if engine in (TILED, RESIDENT):
        chain.append(("tiled.json", TILED_MANIFEST, ISOLATED_MANIFEST))
    if engine == RESIDENT:
        chain.append(("resident.json", RESIDENT_MANIFEST, TILED_MANIFEST))
    if engine not in ACQUISITION_ENGINES:
        raise ValueError("Unknown acquisition engine.")
    for filename, pin, parent in chain:
        revision = _manifest(filename, pin)
        if revision["parent"] != parent:
            raise ValueError("Mismatched acquisition code.")
        if release["native"].keys() & revision["native"].keys():
            raise ValueError("Replacement of a verified acquisition dependency.")
        release["native"].update(revision["native"])
        release["session"] = revision["service"] + ".Session"
    return release


def _release_bytes(path: Path, content: bytes, actual: dict, release: dict) -> bytes:
    """Recover the exact tested LF files from the shared sources in this checkout."""
    section = path.parent.name
    recipe = release[section][path.name]
    if path.name == "projected_service20.py":
        # This wrapper pins two shared modules. In E they end with one extra LF.
        for name in ("deterministic20.py", "panel_tiles20.py"):
            old = actual["phase20/native/" + name].encode("ascii")
            if content.count(old) != 1:
                raise ValueError("Unexpected projection source.")
            content = content.replace(old, release["native"][name]["sha256"].encode("ascii"))
    content = content.rstrip(b"\n") + b"\n" * recipe["terminal_lfs"]
    if len(content) != recipe["bytes"] or digest(content) != recipe["sha256"]:
        raise ValueError(f"Released bytes do not match {path.name}.")
    return content


@contextmanager
def installation(engine="batch"):
    """No model data is staged here. The installed model files remain read only."""
    if engine in POPULATION_ENGINES:
        files = _manifest("distribution.json", POPULATION_DISTRIBUTION)
        release = population()
    elif engine in ("batch", "singleton", "projected"):
        files = _manifest("assets.json", SOURCE_MANIFEST)
        release = None
    else:
        raise ValueError("Unknown established molecular engine.")
    with TemporaryDirectory(prefix="inference_") as stage:
        base = Path(stage)
        for rel, expected in files.items():
            original = ROOT / rel
            content = original.read_bytes()
            if digest(content) != expected:
                raise ValueError(f"Source mismatch for {original.name}. Check LF line endings.")
            target = base / original.parent.name / original.name
            if release is not None:
                content = _release_bytes(original, content, files, release)
            target.parent.mkdir(mode=0o700, exist_ok=True)
            write_new(target, content)
        if engine in ACQUISITION_ENGINES:
            extra = acquisition(engine)
            for name in extra["native"]:
                if Path(name).name != name or name in release["native"]:
                    raise ValueError("Unexpected additional module.")
                original = ROOT / "phase20/native" / name
                raw = original.read_bytes()
                if raw != raw.rstrip(b"\n") + b"\n":
                    raise ValueError("Unexpected repository line endings.")
                write_new(base / "native" / name, _release_bytes(original, raw, files, extra))
        yield base / "native"
