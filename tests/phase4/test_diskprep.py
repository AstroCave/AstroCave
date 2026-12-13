"""The data drive chosen on the page (acave_api/diskprep.py): which disks are offered, which requests pass."""
import unittest

import _path  # noqa: F401
from acave_api import diskprep

# A mini PC: the system on the eMMC (LVM), the microSD card as the data drive, an old USB stick
TREE = {"blockdevices": [
    {"name": "sda", "path": "/dev/sda", "type": "disk", "size": 393846128640, "model": "STORAGE DEVICE ", "tran": "usb",
     "rm": True, "mountpoints": [None], "children": [
        {"name": "sda1", "path": "/dev/sda1", "type": "part", "size": 393845080064, "fstype": "ext4",
         "label": "astrocave-sd", "uuid": "dee2", "mountpoints": ["/mnt/astrocave-usb"]}]},
    {"name": "sdb", "path": "/dev/sdb", "type": "disk", "size": 61530439680, "model": "SanDisk 3.2Gen1", "tran": "usb",
     "rm": True, "mountpoints": [None], "children": [
        {"name": "sdb1", "path": "/dev/sdb1", "type": "part", "size": 61529391104, "fstype": "ext4",
         "label": "astrocave-usb", "uuid": "e384", "mountpoints": [None]}]},
    {"name": "sdc", "path": "/dev/sdc", "type": "disk", "size": 128000000000, "model": "Blank SSD", "tran": "usb",
     "rm": False, "mountpoints": [None]},
    {"name": "mmcblk0", "path": "/dev/mmcblk0", "type": "disk", "size": 247607230464, "model": None, "tran": None,
     "rm": False, "mountpoints": [None], "children": [
        {"name": "mmcblk0p1", "path": "/dev/mmcblk0p1", "type": "part", "size": 1127219200, "fstype": "vfat",
         "mountpoints": ["/boot/efi"]},
        {"name": "mmcblk0p3", "path": "/dev/mmcblk0p3", "type": "part", "size": 244000000000, "fstype": "LVM2_member",
         "mountpoints": [None], "children": [
            {"name": "ubuntu--vg-ubuntu--lv", "path": "/dev/mapper/ubuntu--vg-ubuntu--lv", "type": "lvm",
             "fstype": "ext4", "mountpoints": ["/"]}]}]},
    {"name": "mmcblk0boot0", "path": "/dev/mmcblk0boot0", "type": "disk", "size": 4194304, "mountpoints": [None]},
    {"name": "loop0", "path": "/dev/loop0", "type": "loop", "size": 1, "mountpoints": ["/snap/x"]},
]}


class Disks(unittest.TestCase):
    def by(self, path):
        return next(d for d in diskprep.disks(TREE) if d["path"] == path)

    def test_the_system_disk_is_found_through_lvm(self):
        self.assertTrue(self.by("/dev/mmcblk0")["system"])

    def test_the_card_in_use_and_the_others(self):
        self.assertTrue(self.by("/dev/sda")["in_use"])
        self.assertFalse(self.by("/dev/sdb")["in_use"])
        self.assertEqual(self.by("/dev/sdb")["ext4"], "/dev/sdb1")
        self.assertIsNone(self.by("/dev/sdc")["ext4"])

    def test_boot_areas_and_loops_are_not_offered(self):
        paths = [d["path"] for d in diskprep.disks(TREE)]
        self.assertNotIn("/dev/mmcblk0boot0", paths)
        self.assertNotIn("/dev/loop0", paths)


class Requests(unittest.TestCase):
    def check(self, req, age=1.0):
        return diskprep.check_request(req, TREE, 1000.0 + age, 1000.0)

    def test_the_system_disk_is_refused(self):
        with self.assertRaisesRegex(ValueError, "holds the system"):
            self.check({"disk": "/dev/mmcblk0", "erase": True, "confirm": "/dev/mmcblk0"})

    def test_a_partition_or_unknown_name_is_refused(self):
        for name in ("/dev/sdb1", "/dev/sdz", ""):
            with self.assertRaisesRegex(ValueError, "not a whole disk"):
                self.check({"disk": name})

    def test_erase_needs_the_name_typed(self):
        with self.assertRaisesRegex(ValueError, "type the disk's name"):
            self.check({"disk": "/dev/sdc", "erase": True, "confirm": "yes"})
        self.assertEqual(self.check({"disk": "/dev/sdc", "erase": True, "confirm": "/dev/sdc"})["path"], "/dev/sdc")

    def test_use_as_it_is_needs_an_ext4_partition(self):
        with self.assertRaisesRegex(ValueError, "no ext4 partition"):
            self.check({"disk": "/dev/sdc", "erase": False})
        self.assertEqual(self.check({"disk": "/dev/sdb", "erase": False})["ext4"], "/dev/sdb1")

    def test_an_old_request_is_refused(self):
        with self.assertRaisesRegex(ValueError, "too old"):
            self.check({"disk": "/dev/sdb"}, age=diskprep.REQUEST_MAX_AGE_S + 1)


class Fstab(unittest.TestCase):
    def test_older_lines_for_the_folder_are_commented_out_once(self):
        old = ("/dev/mapper/root / ext4 defaults 0 1\n"
               "UUID=dee2 /mnt/astrocave-usb ext4 defaults,noatime,nofail 0 2  # microSD\n")
        new = diskprep.fstab_with(old, "e384")
        self.assertIn("/dev/mapper/root / ext4 defaults 0 1\n", new)
        self.assertIn("# UUID=dee2 /mnt/astrocave-usb", new)
        self.assertTrue(new.endswith("UUID=e384 /mnt/astrocave-usb ext4 defaults,noatime,nofail,"
                                     "x-systemd.device-timeout=60,x-systemd.mount-timeout=20min 0 2\n"))
        again = diskprep.fstab_with(new, "e384")                     # choosing it twice: still one live line
        live = [ln for ln in again.splitlines() if ln.startswith("UUID=")]
        self.assertEqual(live, ["UUID=e384 /mnt/astrocave-usb ext4 defaults,noatime,nofail,x-systemd.device-timeout=60,x-systemd.mount-timeout=20min 0 2"])
        self.assertEqual(again.count(diskprep.FSTAB_NOTE), 1)


if __name__ == "__main__":
    unittest.main()


class Apply(unittest.TestCase):
    """Choosing the drive already in use once unmounted it, then tried again and failed ("not mounted")."""

    def test_the_drive_in_use_is_unmounted_once(self):
        import json
        import tempfile
        import time
        from pathlib import Path
        from unittest import mock
        calls = []

        def run(*cmd):
            calls.append(cmd)
            return "dee2\n" if cmd[0] == "blkid" else ""
        with tempfile.TemporaryDirectory() as d:
            state = Path(d)
            (state / "storage.proposed").write_text(json.dumps({"disk": "/dev/sda", "erase": False}))
            fstab = state / "fstab"
            fstab.write_text("")
            real_path = diskprep.Path
            with mock.patch.object(diskprep, "lsblk", return_value=TREE), \
                    mock.patch.object(diskprep, "_run", side_effect=run), \
                    mock.patch.object(diskprep.subprocess, "run", return_value=mock.Mock(returncode=0)), \
                    mock.patch.object(diskprep, "Path", side_effect=lambda x: fstab if x == "/etc/fstab" else real_path(x)), \
                    mock.patch.object(diskprep, "MOUNT", state / "mnt"), \
                    mock.patch.object(diskprep.os, "chmod"), \
                    mock.patch.object(diskprep.os, "statvfs", return_value=mock.Mock(f_bavail=1, f_frsize=1)):
                TREE_MNT = str(state / "mnt")
                tree = json.loads(json.dumps(TREE).replace("/mnt/astrocave-usb", TREE_MNT))
                diskprep.lsblk.return_value = tree
                r = diskprep.apply(state)
        self.assertTrue(r["ok"], r)
        self.assertEqual(sum(1 for c in calls if c[0] == "umount"), 1, calls)
