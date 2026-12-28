"""Optional research ranking over the current request, using private fitted assets."""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import sys

from .interface import INDEPENDENT, JOINT, Request, digest

IMPLEMENTATION = "335d5bdce121eba074d66a6f51408efbdb5a769bd286e19a3e668da8b6e3f8ab"
GALLERY = "ee24bdd56652e2d8ea2f79a7f4859572fc878153acc282be56a490945304d311"
REPORTING = "285d118fa44606be65c07ee1d0af4d215e0f3e247267d64b4250bdbeec8f72ed"
REGISTERED = "registered_dominance"
INDIVIDUAL = ("agreement", "reporting")
OPTIONS = ("registered", *INDIVIDUAL, "adaptive")
JOINT_SOURCE = "02e30925da7dc10daebb5a01172f1c3e0379d2762eefd3db16357282404cc62f"
JOINT_WORKER = "805c84d73f2f9fe03b77f709c6fda9777d8a1e722e2fe7901efbc978db45fe52"


def allowed(req: Request, build: str):
    if build == "registered":
        return
    if build == "adaptive":
        if req.coverage != "established" or req.mode != JOINT or req.route != "joint":
            raise ValueError("Adaptive voting requires established Joint Prediction.")
        return
    if (build not in INDIVIDUAL or req.coverage != "established"
            or req.mode != INDEPENDENT or req.route != "recovery"):
        raise ValueError("The optional ranking requires established Independent recovery.")


def pinned(home: Path, source: str, folder: str, required: set[str]) -> Path:
    """Verify the pinned source release prior to import."""
    root = (home / "releases" / source[:16]).resolve(strict=True)
    manifest = (root / "SHA256SUMS").read_bytes()
    if digest(manifest) != source:
        raise ValueError("Ranking source version differs.")
    found = set()
    for line in manifest.decode().splitlines():
        expected, name = line.split(maxsplit=1)
        p = (root / name).resolve(strict=True)
        if not p.is_relative_to(root) or digest(p.read_bytes()) != expected:
            raise ValueError("Incorrect ranking implementation.")
        if name.startswith(folder + "/") and name.endswith(".py"):
            found.add(p.stem)
            if p.stem in sys.modules:
                prior = Path(sys.modules[p.stem].__file__)
                if digest(prior.read_bytes()) != expected:
                    raise RuntimeError("Incompatible ranking imports. Use a new worker.")
    if not required.issubset(found):
        raise ValueError("Missing ranking implementation.")
    return root / folder


def signed_code(home: Path) -> Path:
    return pinned(home, IMPLEMENTATION, "admission",
                  {"wave_live20", "combine_live20", "admit20", "expert_orders20"})


@dataclass(frozen=True)
class Decision:
    order: object
    eligible: object
    metadata: dict


def assert_order(current, eligible, blocked, leader, order, use):
    import numpy as np
    if current.ndim != 2 or current.shape[1] != 10:
        raise ValueError("A full input order is required.")
    n = len(current)
    if (blocked.shape != (n,) or blocked.dtype != np.bool_ or use.shape != (n,)
            or use.dtype != np.bool_ or np.any(use & blocked)):
        raise ValueError("The upstream identity guard must be preserved.")
    for z in [current, leader, order]:
        if (z.shape != current.shape or z.dtype.kind not in "iu" or
                np.any(np.diff(np.sort(z.astype("i8"), axis=1), axis=1) == 0) or
                not np.isin(z, eligible).all()):
            raise ValueError("Invalid protein membership.")
        if not np.array_equal(z[~use], current[~use]):
            raise ValueError("Ordering on a protected row changed.")
    if not np.array_equal(np.sort(leader, axis=1), np.sort(current, axis=1)):
        raise ValueError("The first operation may only reorder.")
    if not np.array_equal(order[:, :3], leader[:, :3]):
        raise ValueError("Protected leading targets changed.")


def reporting(model, packet, current, entry, utility):
    """Run the reporting score without changing the leading trio."""
    import numpy as np
    import torch
    rules = importlib.import_module("expert_orders20")
    rule = rules.plans()["probability_strict"]
    fp, native = packet.fp, packet.native
    clear = ~packet.blocked
    with torch.inference_mode():
        checked = model.checked(fp, clear, native, packet.x, packet.names, current, "mean")
        order = current.copy()
        use = np.zeros(len(order), dtype=bool)
        for start in range(0, len(checked.address), 24):
            sl = slice(start, start + 24)
            row = checked.address[sl]
            z = model.g.offer(fp[row], clear[row], native=native[row], rank=False, batch=24)
            if not z.use.all():
                raise ValueError("Unexpected refusal inside the eligible set.")
            np.testing.assert_array_equal(z.ids, checked.ids[sl])
            predictions = model.forecasts(z.ids, packet.x[row], z.context, checked.folds, "fused")
            evidence = rules.gate(predictions)
            base = rules.base(native[row], utility[row], entry[row], current[row])
            order[row] = rules.generate(base, {"fused": evidence}, {"probability": evidence.mark}, rule)
            use[row] = True
    return order, use


def alternative(session, packet, orders, threads: int, build: str) -> Decision:
    """Run the four-role mean on a fresh molecular input only."""
    import numpy as np
    if (not __debug__ or not os.getenv("PBS_JOBID") or not 1 <= threads <= int(os.environ["THREADS"])
            or packet.role is not None or session.mode != "frozen" or session.fold is not None):
        raise RuntimeError("This build is available only for new, scheduled requests.")
    if build not in INDIVIDUAL:
        raise ValueError("Unsupported ranking model.")
    home = Path(os.environ["XX"])
    modules = signed_code(home)
    sys.path.insert(0, str(modules))
    live = importlib.import_module("wave_live20")
    co = importlib.import_module("combine_live20")
    bank = live.Gallery(GALLERY, threads=min(threads, 6))
    np.testing.assert_array_equal(np.flatnonzero(session.ok), bank.eligible)
    model = co.Agreement(bank, home / "workstation/admission/expert_A/trained", REPORTING)
    entry, utility = packet.components["registered"]
    current = orders[REGISTERED]
    if build == "agreement":
        r = model.predict(fp=packet.fp, clear=~packet.blocked, native=packet.native, x=packet.x,
                          names=packet.names, entry=entry, utility=utility,
                          current=current, role="mean", batch=24)
        order, use, leader = r.order, r.use, r.leader
    else:
        order, use = reporting(model, packet, current, entry, utility)
        leader = current
    assert_order(current, bank.eligible, packet.blocked, leader, order, use)
    metadata = dict(source=IMPLEMENTATION, training="four-role mean", gallery=GALLERY,
                    reporting=REPORTING, eligible=int(use.sum()), build=build,
                    leaders_changed=int((leader[:, 0] != current[:, 0]).sum()),
                    tail_changed=int((order != leader).any(axis=1).sum()))
    return Decision(order, use, metadata)

def adaptive(session, packet, orders, threads: int, *, stability: bool = False):
    """Rank one complete library. The union guard also controls response disclosure."""
    import numpy as np
    from threadpoolctl import threadpool_limits
    if (not __debug__ or not os.getenv("PBS_JOBID") or session.threads != threads
            or not 1 <= threads <= min(24, int(os.environ["THREADS"]))
            or packet.role is not None or session.mode != "frozen" or session.fold is not None):
        raise RuntimeError("Use the fresh scheduled CPU session.")
    modules = pinned(Path(os.environ["XX"]), JOINT_SOURCE, "joint",
                     {"supply20", "adaptive_runtime20", "choice_bind20"})
    if digest((modules / "supply20.py").read_bytes()) != JOINT_WORKER:
        raise ValueError("Unexpected Joint worker version.")
    sys.path.insert(0, str(modules))
    supply = importlib.import_module("supply20")
    with threadpool_limits(1, user_api="blas"):
        worker = supply.Joint(session)
        result = worker.apply(packet, orders)
    if result.mode not in ("molecular", "protected", "vote") or len(result.display) != len(packet.fp):
        raise ValueError("Missing or unknown library decision.")
    if (np.any(result.eligible & packet.blocked) or np.any(result.active & ~result.eligible)
            or not 0 <= result.coverage <= 1 or not 0 <= result.representatives <= len(packet.fp)):
        raise ValueError("Inconsistent voter population.")
    np.testing.assert_array_equal(result.order[~result.eligible], packet.primary[~result.eligible])
    np.testing.assert_array_equal(result.order[result.eligible & ~result.active],
                                  orders[REGISTERED][result.eligible & ~result.active])
    metadata = dict(source=JOINT_SOURCE, worker=JOINT_WORKER, build="adaptive", mode=result.mode,
                    eligible=int(result.eligible.sum()), active=int(result.active.sum()),
                    unique_voters=int(result.representatives), close_fraction=float(result.coverage))
    messages = None
    if stability:
        from .joint import stability20, stability_live20
        unchanged = result.order.copy()
        with threadpool_limits(1, user_api="blas"):
            messages = stability_live20.check(supply, worker, packet, orders, result).messages
        np.testing.assert_array_equal(result.order, unchanged)
        metadata["stability"] = dict(
            checks=stability20.REPEATS, minimum_voters=stability20.PARTS * 2,
            engine=digest(Path(stability20.__file__).read_bytes()),
            adapter=digest(Path(stability_live20.__file__).read_bytes()),
            use="Sensitivity to removing peers. The original ranking is unchanged.")
    return result, metadata, messages


def describe_stability(rows, messages):
    """Put the same descriptive audit on the query and first exported target."""
    if not isinstance(messages, list) or len(messages) != len(rows):
        raise ValueError("One stability result per input is required.")
    for row, item in zip(rows, messages, strict=True):
        status = item["status"]
        if status not in ("blocked", "too_few", "changed", "unchanged"):
            raise ValueError("Unknown stability status.")
        if row["identity_alert"] != (status == "blocked"):
            raise ValueError("Stability status disagrees with the identity check.")
        n = item["retained"]
        values = [item[k] for k in ("leader_changes", "membership_changes", "order_changes")]
        if type(n) is not int or n != (0 if status in ("blocked", "too_few") else 8):
            raise ValueError("Invalid number of partial libraries.")
        if not n:
            if any(v is not None for v in values):
                raise ValueError("An unavailable stability check cannot have counts.")
        elif (any(type(v) is not int or not 0 <= v <= n for v in values)
              or max(values[:2]) > values[2] or bool(values[0]) != (status == "changed")):
            raise ValueError("Inconsistent stability counts.")
        if not isinstance(item["message"], str) or not item["message"]:
            raise ValueError("Missing stability description.")
        row["evidence"]["library_stability"] = dict(item)
        row["targets"][0]["evidence"]["library_stability"] = dict(item)


def describe_library(rows, result):
    """Retain the actual intervention and reason for fallback per submitted row."""
    for row, eligible, active in zip(rows, result.eligible, result.active, strict=True):
        if row["identity_alert"] != (not eligible):
            raise ValueError("Inconsistent identity guard in library output.")
        if not eligible:
            row["applied"] = "primary_guard"
        elif not active:
            row["applied"] = REGISTERED
        row["evidence"].update(vote_eligible=bool(eligible), library_used=bool(active))


def describe_individual(rows, decision):
    """Propagate the extra historical fingerprint veto to all optional evidence."""
    for row, allowed in zip(rows, decision.eligible, strict=True):
        if row["identity_alert"] and allowed:
            raise ValueError("An optional ranking tried to bypass the native identity guard.")
        row["evidence"]["extra_ranking_eligible"] = bool(allowed)
        if not allowed:
            row["identity_alert"] = True
            row["applied"] = REGISTERED
