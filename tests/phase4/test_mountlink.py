"""The mount's own network link: a fake ZWO mount on localhost (UDP discovery + TCP text)."""
from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
import unittest

import _path  # noqa: F401
from acave_api import mountlink as ml


class FakeMount:
    """Answers like a real AM3: discovery JSON, ':Gps#' 0/2, ':GU#', ':Spu#' one character."""

    def __init__(self, guid="a0dd6c3e2e30", parked=True, split=False, silent=False, coalesce=False):
        self.guid, self.parked, self.split, self.silent, self.coalesce = guid, parked, split, silent, coalesce
        self.got: list[str] = []
        self.tcp = socket.socket(); self.tcp.bind(("127.0.0.1", 0)); self.tcp.listen(5)
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); self.udp.bind(("127.0.0.1", 0))
        self.tcp_port, self.udp_port = self.tcp.getsockname()[1], self.udp.getsockname()[1]
        self.stop = False
        threading.Thread(target=self._tcp, daemon=True).start()
        threading.Thread(target=self._udp, daemon=True).start()

    def reply(self, cmd: str) -> bytes:
        return {":Gps#": b"2#" if self.parked else b"0#", ":GU#": b"nGCM000001995#" if self.parked else b"nNGCM000001970#",
                ":GVP#": b"AM3#", ":GV#": b"1.8.8#", ":GR#": b"19:01:12#", ":GD#": b"+42*03:16#", ":Gm#": b"W#",
                ":Spu#": b"1"}.get(cmd, b"")

    def _tcp(self):
        self.tcp.settimeout(0.2)
        while not self.stop:
            try:
                c, _ = self.tcp.accept()
            except OSError:
                continue
            with c:
                c.settimeout(1)
                try:
                    cmd = c.recv(64).decode()
                except OSError:
                    continue
                self.got.append(cmd)
                if cmd == ":Spu#":
                    self.parked = False
                if self.silent:
                    time.sleep(0.5)
                    continue
                r = self.reply(cmd)
                if self.coalesce:
                    r += b"junk#"
                if self.split and len(r) > 1:
                    c.sendall(r[:1]); time.sleep(0.05); c.sendall(r[1:])
                else:
                    c.sendall(r)

    def _udp(self):
        self.udp.settimeout(0.2)
        while not self.stop:
            try:
                data, addr = self.udp.recvfrom(4096)
            except OSError:
                continue
            if b"scan_am5" in data:
                self.udp.sendto(json.dumps({"jsonrpc": "1.7.15", "method": "scan_am5", "code": 0, "id": 1, "result": {
                    "guid": self.guid, "ip": "10.9.9.9", "ssid": "AMH3", "device": "AM3", "model": "AMH1"}}).encode(), addr)

    def close(self):
        self.stop = True
        self.tcp.close(); self.udp.close()


class Base(unittest.TestCase):
    def mount(self, **kw):
        m = FakeMount(**kw)
        self.addCleanup(m.close)
        ask = lambda ip, cmd, timeout=0.6: ml.ask(ip, cmd, timeout, port=m.tcp_port)  # noqa: E731
        disc = lambda: ml.discover(1.2, targets=("127.0.0.1",), port=m.udp_port)    # noqa: E731
        return m, ask, disc


class Protocol(Base):
    def test_discovery_trusts_the_sender_and_reads_the_guid(self):
        m, ask, disc = self.mount()
        out = disc()
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["guid"], "a0dd6c3e2e30")
        self.assertEqual(out[0]["ip"], "127.0.0.1")          # where it answered from, not what it says
        self.assertEqual(out[0]["said_ip"], "10.9.9.9")

    def test_when_a_broadcast_finds_nothing_each_address_is_asked(self):
        """A firewall can drop the answers to a broadcast; a message to the address gets through."""
        m, ask, disc = self.mount()
        calls = []
        real = ml.discover

        def fake(timeout=3.0, targets=("255.255.255.255",), port=3333):
            calls.append(targets)
            if targets == ("255.255.255.255",):
                return []                                   # the broadcast: nothing (dropped)
            return real(1.2, targets=tuple(t for t in targets if t == "127.0.0.1"), port=m.udp_port)
        ml.discover = fake
        try:
            out = ml.discover_any(1.0, nets=["127.0.0."])
        finally:
            ml.discover = real
        self.assertEqual([r["guid"] for r in out], ["a0dd6c3e2e30"])
        self.assertEqual(len(calls[1]), 254)                # each address of the /24, once

    def test_bad_discovery_replies_are_ignored(self):
        for bad in (b"", b"x" * 5000, b"not json", b'{"method":"scan_am5","result":{"guid":"../.."}}',
                    b'{"method":"other","result":{"guid":"abcdef"}}', b'[1,2]'):
            self.assertIsNone(ml.parse_reply(bad, "1.2.3.4"), bad[:20])

    def test_a_split_answer_is_read_whole(self):
        m, ask, _ = self.mount(split=True)
        self.assertEqual(ask("127.0.0.1", ":Gps#"), "2")

    def test_only_one_answer_is_taken_from_a_coalesced_read(self):
        m, ask, _ = self.mount(coalesce=True)
        self.assertEqual(ask("127.0.0.1", ":GVP#"), "AM3")

    def test_a_timeout_is_a_failure_never_an_old_answer(self):
        m, ask, _ = self.mount(silent=True)
        with self.assertRaises(TimeoutError):
            ask("127.0.0.1", ":Gps#")

    def test_nothing_that_moves_or_flashes_can_be_sent(self):
        for cmd in (":hP#", ":hC#", ":Me#", ":MS#", ":Q#", ":Te#", ":UP#:WF1#", ":HCUP1#", ":WEBUP1#", ":Sp01#"):
            with self.assertRaises(ValueError):
                ml.ask("127.0.0.1", cmd)

    def test_sexagesimal(self):
        self.assertAlmostEqual(ml.parse_sexa("19:03:22"), 19.0561, places=3)
        self.assertAlmostEqual(ml.parse_sexa("+42*12:25"), 42.2069, places=3)
        self.assertAlmostEqual(ml.parse_sexa("-01*54:55"), -1.9153, places=3)


class Link(Base):
    def test_park_state_watch_and_the_apps_unpark(self):
        m, ask, disc = self.mount(parked=True)
        changes = []
        link = ml.MountLink("a0dd6c3e2e30", on_change=lambda w, i: changes.append((w, i)), ask_fn=ask, discover_fn=disc)
        self.assertEqual(link.read()["park"], "parked")            # found by guid, then read
        self.assertTrue(link.parked())
        self.assertTrue(link.release())                            # ":Spu#", then ":Gps#" says 0
        self.assertIn(":Spu#", m.got)
        self.assertFalse(link.parked())
        self.assertIn(("park", {"from": "parked", "to": "not parked"}), changes)

    def test_a_stale_reading_is_not_trusted(self):
        m, ask, disc = self.mount(parked=True)
        now = [1000.0]
        link = ml.MountLink("a0dd6c3e2e30", ask_fn=ask, discover_fn=disc, clock=lambda: now[0])
        link.read()
        self.assertTrue(link.parked())
        now[0] += 120
        self.assertIsNone(link.parked())


class Service(Base):
    def test_adopted_only_when_exactly_one_mount_agrees_with_the_rig(self):
        m, ask, disc = self.mount()
        d = tempfile.mkdtemp()
        rec = []
        svc = ml.LinkService(d, lambda: {"ra_hours": 19.0200, "dec_deg": 42.0544, "pier_side": "PIER_WEST"},
                             record=lambda *a, **k: rec.append(a), ask_fn=ask, discover_fn=disc)
        st = svc.adopt()
        self.assertEqual(st["link"]["guid"], "a0dd6c3e2e30")
        self.assertEqual(st["chosen_by"], "matched by position")
        again = ml.LinkService(d, lambda: None, ask_fn=ask, discover_fn=disc)   # remembered
        self.assertEqual(again.link.guid, "a0dd6c3e2e30")
        svc.link.stop()

    def test_not_adopted_when_it_points_elsewhere(self):
        m, ask, disc = self.mount()
        svc = ml.LinkService(tempfile.mkdtemp(), lambda: {"ra_hours": 5.0, "dec_deg": -5.0, "pier_side": "PIER_EAST"},
                             ask_fn=ask, discover_fn=disc)
        st = svc.adopt()
        self.assertIsNone(st["link"])
        self.assertIn("choose", st["note"])
        st = svc.choose("a0dd6c3e2e30")                           # the person's choice
        self.assertEqual(st["chosen_by"], "you")
        svc.link.stop()


if __name__ == "__main__":
    unittest.main()
