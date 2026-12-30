"""Keep the wheel's research namespace limited to the audited inference closure."""
import json
from pathlib import Path

from setuptools.command.build_py import build_py


class EngineBuild(build_py):
    def find_package_modules(self, package, package_dir):
        modules = super().find_package_modules(package, package_dir)
        if package == "aigis.release":
            # Ship the same worker source used for the scheduled reference runs.
            modules.append((package, "_reviewed_worker", "scripts/_reviewed_worker.py"))
        if not package.startswith("research."):
            return modules
        manifest = Path(__file__).parent / "src/aigis/release/engine.json"
        pins = json.loads(manifest.read_text(encoding="utf8"))["files"]
        pins.update(json.loads(manifest.with_name("ordering.json").read_text(encoding="utf8"))["files"])
        folder = package.replace(".", "/")
        return [row for row in modules if f"{folder}/{row[1]}.py" in pins]
