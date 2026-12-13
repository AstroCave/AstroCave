"""The assistant's unattended jobs: diagnose problems, watch the sign-in, the night's summary."""

from __future__ import annotations

import unittest

import _path  # noqa: F401
from acave_api import ai_jobs as aj


class Jobs(unittest.TestCase):
    def setUp(self):
        self.t = 1_000_000.0
        self.sent, self.alerts = [], []
        self.brain, self.busy, self.signed = True, False, True
        self.j = aj.AiJobs(brain=lambda: self.brain, busy=lambda: self.busy, send=self.sent.append,
                           notify=lambda t, x, lvl: self.alerts.append((t, x, lvl)), signed_in=lambda: self.signed,
                           clock=lambda: self.t)

    def test_a_problem_is_handed_over_once_and_never_asks_for_actions(self):
        self.assertTrue(self.j.diagnose("The plan failed: PHD2 is stopped"))
        self.assertIn("PHD2 is stopped", self.sent[0])
        self.assertIn("Do not ask for any action", self.sent[0])
        self.assertFalse(self.j.diagnose("The plan failed: PHD2 is stopped"))     # the same problem: not again soon
        self.t += aj.DIAGNOSE_REPEAT_S + 1
        self.assertTrue(self.j.diagnose("The plan failed: PHD2 is stopped"))

    def test_at_most_a_few_a_day(self):
        n = sum(self.j.diagnose(f"problem {k}") for k in range(aj.DIAGNOSE_DAY + 4))
        self.assertEqual(n, aj.DIAGNOSE_DAY)

    def test_skipped_without_a_brain_or_while_the_user_chats(self):
        self.brain = False
        self.assertFalse(self.j.diagnose("x"))
        self.brain, self.busy = True, True
        self.assertFalse(self.j.night_summary("10 of 12 frames"))
        self.assertEqual(self.sent, [])
        self.assertIn("busy", self.j.status()["last"]["why"])

    def test_the_night_summary(self):
        self.assertTrue(self.j.night_summary("Plan finished: 67 of 67 frames"))
        self.assertIn("67 of 67", self.sent[0])

    def test_the_sign_in_watch_tells_the_phone_once_when_it_lapses(self):
        self.assertTrue(self.j.check_signin())
        self.signed = False
        self.assertTrue(self.j.check_signin())            # checked once a day: still the cached answer
        self.t += aj.SIGNIN_EVERY_S + 1
        self.assertFalse(self.j.check_signin())
        self.assertEqual(self.alerts[-1][0], "AI sign-in")
        self.t += aj.SIGNIN_EVERY_S + 1
        self.j.check_signin()
        self.assertEqual(len(self.alerts), 1)               # not every day

    def test_not_installed_is_not_an_alert(self):
        j = aj.AiJobs(brain=lambda: False, busy=lambda: False, send=self.sent.append,
                      notify=lambda t, x, lvl: self.alerts.append(t), signed_in=lambda: None, clock=lambda: self.t)
        self.assertIsNone(j.check_signin())
        self.assertEqual(self.alerts, [])


if __name__ == "__main__":
    unittest.main()
