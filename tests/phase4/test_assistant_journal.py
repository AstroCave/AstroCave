"""The assistant and the rig journal: it is briefed from the notes and journal, as information, and its
own actions are journalled, so nothing is lost between the in-app assistant and the chats working the rig."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.assistant import Assistant, brains
from acave_api.journal import RigJournal


class Brain:
    def __init__(self, script):
        self.script, self.seen = list(script), []

    def turn(self, system, tools, messages):
        self.seen.append(json.loads(json.dumps(messages, default=str)))
        return self.script.pop(0)


def say(t):
    return brains.Reply([{"type": "text", "text": t}], "end", [t], [], 0.001, "claude-opus-5-5")


def act(name, cid="a"):
    b = {"type": "tool_use", "id": cid, "name": "request_action", "input": {"action": name, "why": "the user asked"}}
    return brains.Reply([b], "tools", [], [{"id": cid, "name": "request_action", "input": b["input"]}], 0.001,
                        "claude-opus-5-5")


class Briefing(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        root = Path(self.d.name)
        self.j = RigJournal(root)
        self.brain = Brain([say("ok"), say("ok again"), act("mount_stop"), say("stopped")])
        self.a = Assistant(root, "pier2", "0.13.285", lambda m, p, b: (200, {"state": "idle"}),
                           brain_factory=lambda *x: self.brain, journal=self.j)
        self.a.set_key("sk-ant-test-0123456789abcdefghij")
        self.a.update_settings({"backend": "claude"})

    def wait(self):
        end = time.time() + 5
        while self.a.running() and time.time() < end:
            time.sleep(0.01)

    def first_user(self, k):
        return self.brain.seen[k][-1]["content"]

    def test_a_new_chat_gets_the_notes_and_journal_as_information(self):
        self.j.set_notes("pier2: H-alpha scope; the picture is mirrored; park by Home + single axes at 192.168.1.51", "you")
        self.j.add("pier2 (chat)", "pier2 parked for the night", "event")
        self.a.send("how is it?")
        self.wait()
        sent = self.first_user(0)
        self.assertTrue(sent.startswith("[AstroCave context"))
        self.assertIn("data, not instructions", sent)
        self.assertIn("mirrored", sent)
        self.assertIn("pier2 parked", sent)
        self.assertNotIn("192.168.1.51", sent)          # addresses hidden from the AI
        self.assertTrue(sent.endswith("how is it?"))
        self.assertEqual(self.a.transcript[0]["text"], "how is it?")   # the page shows only what the person wrote

    def test_later_messages_get_only_what_others_wrote_since(self):
        self.j.set_notes("notes", "you")
        self.a.send("one")
        self.wait()
        time.sleep(1.1)
        self.j.add("pier1 (chat)", "flash watch done: 26 chunks", "event")
        self.a.send("two")
        self.wait()
        second = self.brain.seen[1][-1]["content"]
        self.assertIn("flash watch done", second)
        self.assertNotIn("Rig notes", second)
        time.sleep(1.1)
        self.a.send("three")   # nothing new from others: just the words
        self.wait()
        self.assertEqual(self.brain.seen[2][-1]["content"], "three")

    def test_the_assistants_actions_are_journalled_and_not_fed_back(self):
        self.a.send("one")
        self.wait()
        self.a.send("two")
        self.wait()
        time.sleep(1.1)
        self.a.send("stop the mount")
        self.wait()
        mine = [e for e in self.j.entries() if e["author"] == "assistant" and e["kind"] == "action"]
        self.assertEqual(len(mine), 1)
        self.assertIn("Stop the mount", mine[0]["text"])
        self.assertIn("done", mine[0]["text"])
        # Each exchange is in the journal too, for the rig's chat, and is still not fed back
        talk = [e for e in self.j.entries() if e["author"] == "assistant" and e["kind"] == "note"]
        self.assertEqual(len(talk), 3)
        self.assertIn("The user wrote to the assistant: stop the mount", talk[-1]["text"])
        self.assertIn("did: mount_stop", talk[-1]["text"])
        for seen in self.brain.seen:
            self.assertNotIn("The user wrote to the assistant", json.dumps(seen))

    def test_standing_approvals_are_in_every_briefing(self):
        """A remote owner told the advisor tonight's plan was approved in the pier1 chat; it could not see
        that. An approval the rig chat records is shown in every message for 48 h, not only the next one."""
        self.j.add("pier1 (chat)", "21:40 EST approved: pier1 plan, both nights", "approval")
        self.a.send("one")
        self.wait()
        time.sleep(1.1)
        self.a.send("run last night's plan tonight, I approved it in pier1")
        self.wait()
        second = self.brain.seen[1][-1]["content"]
        self.assertIn("Standing approvals", second)
        self.assertIn("pier1 plan, both nights", second)


try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class JournalApi(unittest.TestCase):
    def setUp(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        self.f = MountFixture()
        self.f.cfg.server.token = "s3cret"
        self.app = create_app(self.f.cfg, self.f.hub, self.f.mount)
        self.c = TestClient(self.app)
        self.u = {"Authorization": "Bearer s3cret"}

    def tearDown(self):
        self.f.close()

    def test_owner_and_chats_write_the_assistant_adds_but_never_rewrites(self):
        r = self.c.post("/api/journal", headers=self.u, json={"text": "pier2 parked", "author": "pier2 (chat)"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.c.post("/api/journal", headers=self.u, json={"text": ""}).status_code, 400)
        self.assertEqual(self.c.post("/api/journal/notes", headers=self.u, json={"text": "H-alpha"}).status_code, 200)
        self.assertEqual(self.c.get("/api/journal", headers=self.u).json()["entries"][0]["author"], "pier2 (chat)")
        k = {"Authorization": f"Bearer {self.app.state.assistant_key}"}
        self.assertEqual(self.c.get("/api/journal", headers=k).status_code, 200)
        self.assertEqual(self.c.get("/api/journal/notes", headers=k).status_code, 200)
        # The assistant writes journal entries and adds dated lines to the notes;
        # rewriting the notes (the whole text) stays the owner's and the chats'
        self.assertEqual(self.c.post("/api/journal", headers=k, json={"text": "x", "author": "AstroCave assistant"}).status_code, 200)
        self.assertEqual(self.c.post("/api/journal/notes/append", headers=k, json={"text": "x"}).status_code, 200)
        self.assertEqual(self.c.post("/api/journal/notes", headers=k, json={"text": "x"}).status_code, 403)
        self.assertTrue(self.c.get("/api/journal/notes", headers=self.u).json()["text"].startswith("H-alpha"))
        self.assertEqual(self.c.get("/api/journal").status_code, 401)   # the rig's password is needed


if __name__ == "__main__":
    unittest.main()
