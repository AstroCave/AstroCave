import os
import subprocess
import sys
import unittest

from _path import EXAMPLE, PHASE2


def cli(*args):
    env = {**os.environ, "PYTHONPATH": str(PHASE2)}
    return subprocess.run([sys.executable, "-m", "acave_devices", "--config", str(EXAMPLE), *args],
                          capture_output=True, text=True, env=env, check=False)


class CliTests(unittest.TestCase):
    def test_drivers_power_box_first(self):
        r = cli("drivers")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split()[0], "indi_svbony_powerbox")

    def test_plan_bringup_readable(self):
        r = cli("plan", "bringup")
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = r.stdout.splitlines()
        self.assertIn("powerbox_connect", lines[0])
        self.assertIn("wait", "".join(lines))

    def test_plan_recover_bad_role_exit_2(self):
        self.assertEqual(cli("plan", "recover", "mount").returncode, 2)
        self.assertEqual(cli("plan", "recover", "nope").returncode, 2)

    def test_udev_rules(self):
        r = cli("udev-rules")
        self.assertIn("zwo-mount", r.stdout)

    def test_missing_config_exit_2(self):
        env = {**os.environ, "PYTHONPATH": str(PHASE2)}
        r = subprocess.run([sys.executable, "-m", "acave_devices", "--config", "/nonexistent.toml", "drivers"],
                           capture_output=True, text=True, env=env, check=False)
        self.assertEqual(r.returncode, 2)

    def test_unreachable_indiserver_exit_3(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as f:
            f.write(EXAMPLE.read_text().replace("port = 7624", "port = 1"))
        env = {**os.environ, "PYTHONPATH": str(PHASE2)}
        r = subprocess.run([sys.executable, "-m", "acave_devices", "--config", f.name, "status"],
                           capture_output=True, text=True, env=env, check=False)
        os.unlink(f.name)
        self.assertEqual(r.returncode, 3)
        self.assertIn("acave-indi.service", r.stderr)


if __name__ == "__main__":
    unittest.main()
