"""Private experimental release of the direct ranking worker.

These switches belong to the worker. The request cannot select files, supply
its own eligibility decision, or override any expected source or weight digest.
"""
import importlib
from pathlib import Path
import sys

from .interface import checked_json
from .joint.check import verify

ROOT = Path(__file__).resolve().parent
COMBINATION = "d34d152076a0116a2843334d46e6fa18af69499cef42606003b90c21ba0911dc"
CALIBRATOR = "d40ea30bf78bcd93a96547aa787abb0e4c002ffc01c8372f81658434b59c8a39"
RELAY = "da3fbba9423b37e1e25c3035a4441c4bc0f089319b049b7f6b8760c74dde1c7f"
CALIBRATED_RELAY = "74389599868a868636a5e310db0c2ee4af706e782d64ebbc6051be23a6d9eae1"
MOLECULAR = {
    "error_fields20.py": "39e8bc068bf6854bd32df8b4d9a607b03e60a237b47228f0e6e92e86d8ba3522",
    "tail_score20.py": "526b85ba38eda6402cdd3f699122de2d0bf48db81d260a668919319dc76467f4",
    "error_scalar20.py": "fa83491965be0e3f995e8228950dcdce749bc96e3919daabc5a93de9e336d67d",
    "error_panel20.py": "aa40ca35746da8aeb75259d33e98aba92a208a58f1e908cc73a9748c1faa6124",
    "posterior_one20.py": "4c861de85f2825ff761b5e15d5c080ae88a4853b098947d3a7a2e0c1ac0ef78b",
    "error_live20.py": "bd1534194e3c9601bc5bb1f5f956db47e24871247426c07c43f1cc1c460fe972",
}
PATHS = ("models", "coefficients", "frequency")


def bindings(config):
    data = checked_json(Path(config).read_bytes())
    if not isinstance(data, dict) or set(data) != set(PATHS):
        raise ValueError("Expected the three private calibration directories.")
    dirs = []
    for name in PATHS:
        value = data[name]
        if type(value) is not str or not Path(value).is_absolute() or not Path(value).is_dir():
            raise ValueError("Expected an absolute private model directory.")
        dirs.append(Path(value).resolve(strict=True))
    return tuple(dirs)


def local_sources(root, items, api):
    for name, pin in items.items():
        path = (root / name).resolve()
        if path.parent != root or path.suffix != ".py":
            raise ValueError("Unknown implementation.")
        verify(path, pin)
        existing = sys.modules.get(path.stem)
        if existing is not None and Path(existing.__file__).resolve() != path:
            raise ImportError("A conflicting implementation is already loaded.")
    sys.path.insert(0, str(root))
    try:
        for name in items:
            package = importlib.import_module(Path(name).stem)
            if Path(package.__file__).resolve() != root / name:
                raise ImportError("Unexpected implementation.")
        return sys.modules[api]
    finally:
        sys.path.pop(0)


def relay_sources():
    joint = ROOT / "joint"
    doc = checked_json(verify(joint / "relay_runtime_manifest.json", RELAY).read_bytes())
    paired = checked_json(verify(joint / "paired_manifest.json", doc["paired"]).read_bytes())
    sources = {paired["service"]: paired["sha256"], **doc["sources"]}
    new = checked_json(verify(joint / "residual_manifest.json", CALIBRATED_RELAY).read_bytes())
    if (new["relay"] != RELAY or new["calibrator"]["signature"] != CALIBRATOR
            or new["calibrator"]["sources"] != MOLECULAR):
        raise ValueError("Inconsistent model chain.")
    return joint, {**sources, **new["sources"]}


def apply(packet, library, paths, threads, original, *, kernel=False, scanner=None, projected=None):
    """Reuse one chemistry calculation in either mode. Library votes never change eligibility."""
    import numpy as np
    model = new_calibrator(paths, threads, kernel)
    fields = model.rank(packet.fp, packet.axis, packet.head, packet.names, packet.posterior)
    order, voters = fields.orders["assigned"], 0
    if projected is not None:
        if not kernel:
            raise ValueError("Combined scoring requires the full molecular model.")
        old = new_calibrator(projected, threads, False)
        earlier = old.rank(packet.fp, packet.axis, packet.head, packet.names, packet.posterior)
        folder, pins = relay_sources()
        api = local_sources(folder, {**pins, "combined_calibrations20.py": COMBINATION},
                            "combined_calibrations20")
        graph = api.molecular.relay.network(packet, library.chooser) if library is not None else None
        if library is not None and graph is None:
            raise ValueError("A library with released molecules needs a voting graph.")
        result = api.combine(packet, earlier, fields, graph)
        np.testing.assert_array_equal(result.positions, packet.positions)
        order = result.orders["average_joint" if library is not None else "average_independent"]
        voters = int(result.voters) if library is not None else 0
    elif library is not None:
        relay = local_sources(*relay_sources(), "residual_relay20")
        result = relay.apply(packet, library.chooser, fields)
        np.testing.assert_array_equal(result.positions, packet.positions)
        np.testing.assert_array_equal(result.orders["independent"], original)
        np.testing.assert_array_equal(result.orders["assigned"], order)
        order, voters = result.orders["assigned_relay"], int(result.voters)
    if scanner is not None:
        if not kernel:
            raise ValueError("This selector requires full kernel margins.")
        from .selective_kernel import adjust
        # The graph above is evaluated once on the entire collection. Only the
        # independent historical neighbour calculation needs bounded blocks.
        selected = []
        for lo in range(0, len(order), 160):
            part = slice(lo, lo + 160)
            selected.append(adjust(packet.axis, packet.fp[part], fields.offers["assigned"][part],
                                   fields.logits["assigned"][part], order[part], scanner))
        order = np.concatenate(selected)
    return order, voters


# Fail closed on the union of all later model roles, even for Joint voters.
TRAINING = "7147fe20ad520b2c7e5a02085c9c1b4255bb25921f05b16a5f0a5a6f5f5de446"
CHECK = "08de46ee4e782c61b47165a4926f31a707a1fcb068d8e65046684c982d514221"
SCREEN = "results/native/nDevGuard/0b31f4e9d662d829/346171.pbs-8/mean.npz"


def screening(root, raw, neutral, fp, approved):
    verify(ROOT / "native" / "chemistry_clear20.py", CHECK)
    from .native import chemistry_clear20
    if Path(chemistry_clear20.__file__).resolve() != ROOT / "native" / "chemistry_clear20.py":
        raise ImportError("Unexpected membership implementation.")
    return chemistry_clear20.Guard(Path(root) / SCREEN, TRAINING).check(raw, neutral, fp, approved)


# Signed support bank for exact molecular similarities.
KERNEL_INDEX = "b1ad5d466c598ff3221f264fc67cbd3e768004c4a2f93bde92f8c93c4de3c4f0"
KERNEL_MODEL = "be645ce502f6a9c655c14a40d7c724944f4228001954678f1bc2845e73362d90"


def kernel_index():
    home = ROOT / "native"
    path = home / "evidence" / "kernel_service.json"
    info = checked_json(verify(path, KERNEL_INDEX).read_bytes())
    if (info["signature"] != KERNEL_MODEL or info["weights"]["guards"]["mean.npz"] != TRAINING
            or info["mode"] != "mean" or info["axis"] != 2117
            or info["locations_relative_to"] + "/" + info["locations"]["guards"] + "/mean.npz" != SCREEN):
        raise ValueError("Wrong trained model or screening version.")
    for name, pin in info["source_lf"].items():
        verify(home / name, pin)
    return info


def kernel_paths(root):
    info = kernel_index()
    folder = Path(root) / info["locations_relative_to"]
    return tuple(folder / info["locations"][key] for key in PATHS)


def new_calibrator(paths, threads, kernel):
    sources, api, pin = MOLECULAR, "error_fields20", CALIBRATOR
    if kernel:
        # These modules read exactly the same historical posterior and identity controls.
        index = kernel_index()
        sources = {name: key for name, key in index["source_lf"].items()
                   if name.endswith(".py") and name != "chemistry_clear20.py"}
        api, pin = "chemical_live20", KERNEL_MODEL
    module = local_sources(ROOT / "native", sources, api)
    return module.Calibrator(*paths, pin, threads=threads, role="mean")
