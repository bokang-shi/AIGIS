import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aigis.phase17.rotation import Allocation
from research.phase17 import aggregate as agg
from research.phase17 import campaign as tasks


class Jobs(unittest.TestCase):
    def test_coverage(self):
        for mode, n in (("pilot", 6), ("views", 18), ("factorial", 72)):
            idx = tasks.molecular(mode)
            self.assertEqual(len(idx), n)
            for label in tasks.families(mode):
                pack = tasks.source(Path("data"), mode, label)
                for e in pack["trained"]["adjust"]:
                    got = {
                        Allocation.task(i).key
                        for i in idx
                        if (Allocation.task(i).seed, Allocation.task(i).arm)
                        == (e["seed"], e["arm"])
                    }
                    self.assertEqual(got, set(range(6)))
        self.assertEqual(tasks.molecular("pilot"), [1, 2, 3, 4, 49, 50])

    def test_plan(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("subprocess.check_output") as probe,
        ):
            for mode in tasks.MODES:
                seen = set()
                for task in tasks.stages(mode):
                    self.assertTrue(set(task.depends) <= seen)
                    seen.add(task.name)
                    with self.assertRaises(IndexError):
                        task.which(0)
                    commands = []
                    for index in range(1, len(task.jobs) + 1):
                        cmd, args = tasks.command(d, mode, task.name, index)
                        commands.append((cmd, tuple(map(str, args))))
                    self.assertEqual(len(set(commands)), len(commands))
                out = io.StringIO()
                with redirect_stdout(out):
                    tasks.launch(d, mode, False, 2, "L40S", None)
                self.assertIn("ngpus=1:gpu_type=L40S", out.getvalue())
                if mode in tasks.MAIN:
                    self.assertIn("afterok:<refit>:<lookup>", out.getvalue())
            self.assertFalse(list(Path(d).iterdir()))
            probe.assert_not_called()

    def test_restart(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(tasks, "verify_resources"),
            patch("subprocess.check_output") as invoke,
        ):
            env = Path(d) / "gpu/bin"
            env.mkdir(parents=True)
            (env / "python").touch()
            invoke.side_effect = ["281[].pbs", "291[].pbs", "302.pbs"]
            with patch("os.umask"), redirect_stdout(io.StringIO()):
                tasks.launch(d, "pilot", True, 1, "any", "heads")
            self.assertEqual(invoke.call_count, 3)
            self.assertIn("depend=afterok:281[].pbs", invoke.call_args.args[0])
            self.assertNotIn("-J", invoke.call_args.args[0])
            log = Path(d) / "phase17/output/pilot/submissions.jsonl"
            self.assertEqual(len(log.read_text().splitlines()), 3)

    def test_aggregate(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            panel = folder / "development.npz"
            records = np.array(
                [[0, 0, 1, 1], [0, 1, 1, 1], [0, 1, 1, 0], [2, 0, 7, 1], [3, 1, 10, 1]]
            )
            np.savez(
                panel,
                fold=np.arange(4),
                group=np.arange(4),
                eligible=np.ones(12, bool),
                records=records,
            )
            for i in range(4):
                p = folder / f"fold{i}" / "all_4187"
                p.mkdir(parents=True)
                agg.write_once(
                    p / "settings.json",
                    {
                        "fold": i,
                        "params": {"ablation": "all", "seed": 4187},
                        "inputs": {str(i + 6): {"panel": agg.hash_file(panel)}},
                    },
                )
                ten = np.arange(10)[None]
                np.savez(
                    p / "independent_dose.npz", query=[i], top=ten, before=ten[:, ::-1]
                )
            score = agg.collect(panel, folder, "all")["top"]
            self.assertEqual(score["positive_queries"], 3)
            self.assertEqual(score["hits"], 2)
            self.assertEqual(score["weak"], 1)
            self.assertAlmostEqual(score["map10"], (1 / 2 + 1 / 8) / 3)
            with self.assertRaises(ValueError):
                agg.write_once(p / "settings.json", {"fold": 0})
            np.savez(p / "independent_dose.npz", query=[1], top=ten, before=ten)
            with self.assertRaises(ValueError):
                agg.collect(panel, folder, "all")
