"""AstroCave watches its own long jobs: a running job that has not moved for 45 min is told, once."""

from __future__ import annotations

import unittest

import _path  # noqa: F401
from acave_api.jobwatch import JobWatch


class Watch(unittest.TestCase):
    def setUp(self):
        self.t = 0.0
        self.jobs = [{"id": "a1", "object": "M 31", "state": "running", "step": "finding frames", "progress": 0.01, "log": ["x"]},
                     {"id": "b2", "object": "M 33", "state": "queued", "step": "", "progress": 0.0, "log": []}]
        self.sent = []
        self.w = JobWatch({"Transient": lambda: self.jobs}, self.sent.append, clock=lambda: self.t)

    def test_a_stuck_job_is_told_once_and_again_when_it_moves(self):
        self.w.look()
        self.t = 44 * 60; self.w.look()
        self.assertEqual(self.sent, [])
        self.t = 46 * 60; self.w.look(); self.w.look()
        self.assertEqual(len(self.sent), 1)
        self.assertIn("M 31", self.sent[0]); self.assertIn("finding frames", self.sent[0])
        self.jobs[0]["progress"] = 0.4
        self.t = 50 * 60; self.w.look()
        self.assertEqual(len(self.sent), 2)
        self.assertIn("moving again", self.sent[1])

    def test_queued_and_moving_jobs_are_quiet(self):
        for k in range(20):
            self.t = k * 600.0
            self.jobs[0]["progress"] = k / 20
            self.w.look()
        self.assertEqual(self.sent, [])

    def test_a_queue_that_fails_to_answer_is_skipped(self):
        w = JobWatch({"Broken": lambda: 1 / 0, "Transient": lambda: self.jobs}, self.sent.append, clock=lambda: self.t)
        w.look()
        self.assertEqual(self.sent, [])


if __name__ == "__main__":
    unittest.main()
