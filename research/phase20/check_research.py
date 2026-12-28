"""Check the private worker interface and the published aggregates, without model data."""
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# The original split tests import their adjacent training helpers using short names.
SEPARATE = HERE / "crossed" / "test_research.py"
NATIVE = (
    "kernel_public20", "axis_public20", "verify_resident20", "verify_carrier20",
    "verify_earlier_gp20", "verify_posterior20", "verify_errors20", "verify_chemical20",
    "verify_kernel_clock20", "verify_axis20", "verify_common20", "verify_distance20", "verify_cross20",
)
GROUPS = {
    "": ("candidate", "direct", "interface", "kernel_selection", "peers", "priority",
         "selectivity", "stability", "transfer"),
    "transfer.": ("calendar",),
    "biology.": ("tables",),
    "competition.": ("evidence", "record"),
    "crossed.": ("graph_tables",),
    "joint.": ("extension_evidence", "library_evidence", "pair_training", "signal_evidence", "supplied_controls",
               "tanimoto_evidence"),
    "manuscript.": ("panels",),
    "ranking.": ("ranking",),
}


def run(*parts):
    subprocess.run([sys.executable, "-B", *parts], check=True, cwd=ROOT)


def main():
    if not __debug__:
        raise RuntimeError("Re-run without optimization. Verification relies on assertions.")
    modules = ["research.phase20." + group + "test_" + name
               for group, names in GROUPS.items() for name in names]
    run("-m", "unittest", *modules)
    run(str(SEPARATE))
    for name in NATIVE:
        run(str(HERE / "native" / (name + ".py")))
    print(f"Finished {len(modules) + 1} test modules and {len(NATIVE)} native record checks.")


if __name__ == "__main__":
    main()
