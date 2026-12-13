"""The rig's notes and journal: shared by the owner, the assistant and outside chats and tools."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.journal import ENTRY_MAX, NOTES_MAX, RigJournal

T0 = 1_794_860_000.0   # 2026-11-16


class Journal(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.t = T0
        self.j = RigJournal(Path(self.d.name), clock=lambda: self.t)

    def test_entries_keep_who_wrote_them_and_come_back_oldest_first(self):
        self.j.add("pier1 (chat)", "Sun watch: 12 recordings", "event")
        self.t += 60
        self.j.add("you", "M16 skipped for the flash watch", "plan")
        self.t += 60
        self.j.add("assistant", "parked (approved by you)", "action")
        es = self.j.entries()
        self.assertEqual([e["author"] for e in es], ["pier1 (chat)", "you", "assistant"])
        self.assertEqual(self.j.entries(limit=1)[0]["author"], "assistant")
        self.assertEqual([e["author"] for e in self.j.entries(q="m16")], ["you"])
        self.assertEqual([e["author"] for e in self.j.entries(since=es[0]["utc"])], ["you", "assistant"])

    def test_limits(self):
        for bad in (("", "x", "event"), ("you", "", "event"), ("you", "x" * (ENTRY_MAX + 1), "event"),
                    ("you", "x", "gossip"), ("a\nb", "x", "event"), ("x" * 41, "x", "event")):
            with self.assertRaises(ValueError, msg=bad):
                self.j.add(*bad)
        with self.assertRaises(ValueError):
            self.j.set_notes("x" * (NOTES_MAX + 1), "you")

    def test_notes_keep_earlier_versions_and_are_journalled(self):
        self.j.set_notes("pier2: solar scope, mirrored picture", "you")
        self.t += 5
        self.j.set_notes("pier2: solar scope, mirrored picture; park by Home + single axes", "pier2 (chat)")
        self.assertIn("single axes", self.j.notes()["text"])
        self.assertEqual(len(list((Path(self.d.name) / "journal" / "notes-versions").glob("*.txt"))), 1)
        self.assertEqual([e["kind"] for e in self.j.entries()], ["note", "note"])

    def test_a_new_year_starts_a_new_file_and_both_are_read(self):
        self.j.add("you", "last year", "note")
        self.t += 365 * 86400
        self.j.add("you", "this year", "note")
        self.assertEqual(len(list((Path(self.d.name) / "journal").glob("journal-*.jsonl"))), 2)
        self.assertEqual([e["text"] for e in self.j.entries()], ["last year", "this year"])

    def test_the_briefing_has_notes_for_a_new_chat_and_only_news_after(self):
        self.j.set_notes("pier1: 51 mm refractor, focus ~34380 at 30 F", "you")
        self.t += 10
        self.j.add("pier1 (chat)", "flash watch 17:10-17:29", "plan")
        first = self.j.briefing()
        self.assertIn("Rig notes", first)
        self.assertIn("flash watch", first)
        mark = self.j.entries()[-1]["utc"]
        self.t += 10
        self.j.add("pier2 (chat)", "pier2 parked for the night", "event")
        later = self.j.briefing(since=mark)
        self.assertNotIn("Rig notes", later)
        self.assertIn("pier2 parked", later)
        self.assertNotIn("flash watch", later)


if __name__ == "__main__":
    unittest.main()
