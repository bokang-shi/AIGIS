"""Build the Phase XV retrieval and fitting kernels for the compute node's CPU."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def build(directory, compiler="g++", native=False):
    directory = Path(directory).resolve()
    directory.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ)
    if Path(compiler).is_absolute():
        env["PATH"] = str(Path(compiler).parent) + os.pathsep + env.get("PATH", "")
    flags = ["-O3", "-std=c++17", "-shared", "-fopenmp", "-ffp-contract=off"]
    flags += ["-static"] if os.name == "nt" else ["-fPIC"]
    flags += ["-march=native"] if native else []
    for name in ("rapid", "contrast", "scan", "policy_eval"):
        source = Path(__file__).with_name("native") / (name + ".cpp")
        final = directory / (name + (".dll" if os.name == "nt" else ".so"))
        if final.exists():
            raise FileExistsError(f"Choose a fresh build directory. Found {final}")
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            target = Path(tmp) / final.name
            subprocess.run(
                [str(compiler), *flags, str(source), "-o", str(target)],
                check=True,
                env=env,
            )
            target.rename(final)
        print(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compiler", default=os.environ.get("CXX", "g++"))
    parser.add_argument(
        "--native",
        action="store_true",
        help="Build on the same CPU model used for prediction.",
    )
    args = parser.parse_args()
    build(args.directory, args.compiler, args.native)


if __name__ == "__main__":
    main()
