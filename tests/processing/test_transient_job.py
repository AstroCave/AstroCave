"""The "transients" job kind on the processing computer (transient stacks run as an AstroCave job)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2] / "processing"), str(HERE.parents[1] / "phase4")]
from acave_processing import jobs  # noqa: E402


class FakeRunner(jobs.Runner):
    """Records each step; the first fetch leaves the given lights in the work folder; PixInsight 'saves'."""

    def __init__(self, work: Path, names: list[str]) -> None:
        super().__init__(None, {}, work)
        self.names, self.cmds = names, []

    def run(self, cmd, report, step, p0, p1, steps=()):
        cmd = [str(c) for c in cmd]
        self.cmds.append(cmd)
        if cmd[1].endswith("stack_night.py") and len(self.cmds) == 1:
            d = Path(cmd[cmd.index("--out") + 1]) / "data" / "Autorun" / "Light" / "M 81"
            d.mkdir(parents=True)
            for n in self.names:
                (d / n).write_bytes(b"")
        return [f"saved: Events/Transient stacks/{cmd[cmd.index('--name') + 1]}_v8.tif"] if "--name" in cmd else []


def lights(n, gain):
    return [f"Light_M 81_60s_Bin1_UV-IR_2600MC_{gain}_20261208-2{i:05d}_-20.0C_{i:04d}.fit" for i in range(n)]


JOB = {"id": "a1", "target": "M 81", "preset": "transients", "ra_hours": 9.93, "dec_deg": 69.07,
       "since_utc": "2026-12-07T17:00:00Z", "until_utc": "2026-12-11T17:00:00Z",
       "params": {"label": "7-10 Dec", "event": "Transient stacks", "exposure_s": 60, "min_frames": 10}}


class TransientJobTests(unittest.TestCase):
    def test_two_gains_fetch_both_calibrations_and_stack_as_groups(self):
        r = FakeRunner(Path(tempfile.mkdtemp()), lights(12, "gain100") + lights(8, "gain0"))
        out = r.transients(JOB, lambda *a, **k: None)
        fetch, again, stack = r.cmds
        self.assertEqual(fetch[fetch.index("--exposure") + 1], "60")
        self.assertIn("--since", fetch); self.assertIn("--until", fetch)
        self.assertEqual(again[-2:], ["--gain", "gain0"])
        self.assertTrue(stack[1].endswith("multi_stack.py"))
        self.assertIn("--no-local-normalization", stack)   # local normalization blotched NGC 1023's bright star
        self.assertEqual(stack[stack.index("--event") + 1], "Transient stacks")
        self.assertEqual(stack[stack.index("--name") + 1], "M_81_transients_7_10_Dec_20x")
        self.assertEqual(out, "Events/Transient stacks/M_81_transients_7_10_Dec_20x_v8.tif")

    def test_one_gain_is_a_plain_stack(self):
        r = FakeRunner(Path(tempfile.mkdtemp()), lights(10, "gain100"))
        r.transients(JOB, lambda *a, **k: None)
        self.assertEqual(len(r.cmds), 2)
        self.assertTrue(r.cmds[1][1].endswith("pi_stack.py"))
        self.assertNotIn("--no-local-normalization", r.cmds[1])

    def test_too_few_frames_says_how_many(self):
        r = FakeRunner(Path(tempfile.mkdtemp()), lights(6, "gain100"))
        with self.assertRaisesRegex(RuntimeError, "6 transient frames of M 81"):
            r.transients(JOB, lambda *a, **k: None)


if __name__ == "__main__":
    unittest.main()
