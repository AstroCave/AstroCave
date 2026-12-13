import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import _path  # noqa: F401
from acave_api import klu
from acave_api.klu import KeepLookingUp, Narrator, geomagnetic_lat, kp_for_aurora, parse_apod, parse_rss

SITE = (46.0, 292.2)   # a northern site (east-positive longitude, as AstroCave keeps it)
NIGHT = datetime(2026, 10, 29, 20, 0, tzinfo=timezone.utc)


def service(clock=NIGHT, horizon=15.0, fetch=None):
    return KeepLookingUp(Path(tempfile.mkdtemp()), lambda: SITE, lambda az: horizon, fetch=fetch, clock=lambda: clock)


class NightSayTests(unittest.TestCase):
    def test_a_surprise_says_what_was_recorded_ahead(self):
        """Asked at 8 pm, the "when" piece differed from the one recorded ahead (at 9 pm)."""
        from datetime import date
        d = date(2026, 10, 31)
        ahead = {c["title"]: klu.spoken(c, day) for day, c in service().cards_ahead(1, first=d)}
        for hour, day in ((20, d), (23, d), (1, date(2026, 11, 1))):   # after midnight: still that night
            at = datetime(day.year, day.month, day.day, hour, 0).astimezone()
            s = service(clock=at)
            said = s.night_say("planet:Saturn")
            if said is None:
                self.skipTest("Saturn is not a surprise that night from the test site")
            self.assertEqual(said, ahead["Saturn"], hour)


class HighlightTests(unittest.TestCase):
    """The update brings the month's featured event, with its narration recorded ahead."""

    def test_the_highlight_is_the_surprise_while_it_lasts(self):
        s = service(clock=datetime(2026, 12, 14, 1, 0, tzinfo=timezone.utc))   # the evening of the 13th, local
        s.pack = Path(tempfile.mkdtemp())
        (s.pack / "highlights.json").write_text(json.dumps([
            {"id": "geminids-2026", "from": "2026-12-13", "to": "2026-12-14", "title": "The Geminids peak",
             "note": "up to 120 an hour", "blurb": "Grains of 3200 Phaethon.", "say": ["Good evening!", "Geminids!"]},
            {"title": "no date"}, "not even a dict"]))
        self.assertEqual(len(s.highlights()), 1)                                 # the broken ones are left out
        card = s.active_highlight()
        self.assertEqual((card["kind"], card["title"], card["say"]), ("highlight", "The Geminids peak",
                                                                      ["Good evening!", "Geminids!"]))
        s.clock = lambda: datetime(2026, 12, 20, 1, 0, tzinfo=timezone.utc)
        self.assertIsNone(s.active_highlight())

    def test_the_piece_list_takes_in_the_highlights(self):
        n = Narrator(Path(tempfile.mkdtemp()), pack_dir=Path(tempfile.mkdtemp()))
        got = n.pieces([], ["Geminids  tonight!", " "])
        self.assertEqual([x["text"] for x in got], ["Geminids tonight!"])


class AuroraTests(unittest.TestCase):
    def test_geomagnetic_latitude_and_the_kp_needed(self):
        m = geomagnetic_lat(*SITE)
        self.assertAlmostEqual(m, 55.2, delta=1.0)               # north-eastern North America sits high magnetically
        self.assertAlmostEqual(kp_for_aurora(m), 5.4, delta=0.5)
        self.assertGreater(kp_for_aurora(geomagnetic_lat(30.0, 262.0)), 7)   # the Gulf coast needs a big storm
        self.assertEqual(kp_for_aurora(80.0), 0.0)

    def test_an_aurora_alert_from_the_forecast(self):
        s = service()
        s.cache["kp"] = {"value": [{"utc": "2026-10-30T00:00:00Z", "kp": 6.3, "kind": "predicted"},
                                   {"utc": "2026-10-29T03:00:00Z", "kp": 8.0, "kind": "observed"}]}   # old: ignored
        a = [x for x in s.alerts() if x["kind"] == "aurora"]
        self.assertEqual(len(a), 1)
        self.assertIn("Kp 6.3", a[0]["title"])
        s.cache["kp"]["value"][0]["kp"] = 3.0
        self.assertFalse([x for x in s.alerts() if x["kind"] == "aurora"])


class FeedTests(unittest.TestCase):
    def test_rss_headlines(self):
        rss = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>x</title>
          <item><title>Webb sees &amp; more</title><link>https://www.nasa.gov/a</link><pubDate>Wed, 29 Oct 2026</pubDate>
            <description><![CDATA[<p>A <b>new</b> view.</p>]]></description></item>
          <item><title>no link</title><link>javascript:alert(1)</link></item></channel></rss>"""
        n = parse_rss(rss, "NASA")
        self.assertEqual([(x["title"], x["link"], x["summary"]) for x in n], [("Webb sees & more", "https://www.nasa.gov/a",
                                                                                "A new view.")])
        with self.assertRaises(ValueError):
            parse_rss(b'<?xml version="1.0"?><!DOCTYPE r [<!ENTITY a "aaaa">]><rss/>', "x")

    def test_picture_of_the_day_from_its_feed(self):
        feed = b"""<?xml version="1.0"?><rss version="2.0" xmlns:apod="https://science.nasa.gov/apod/"><channel>
          <item><title>The Horns of Venus</title><link>https://science.nasa.gov/image-article/apod-29-october-2026/</link>
          <apod:hdurl>https://assets.science.nasa.gov/venus.jpg</apod:hdurl>
          <apod:credit><![CDATA[<a href="x">Thierry Legault</a>]]></apod:credit>
          <apod:explanation><![CDATA[<strong>Explanation:</strong> That's no moon.]]></apod:explanation></item>
          <item><title>older</title></item></channel></rss>"""
        a = parse_apod(feed)
        self.assertEqual((a["title"], a["image"], a["credit"], a["summary"]),
                         ("The Horns of Venus", "https://assets.science.nasa.gov/venus.jpg", "Thierry Legault",
                          "That's no moon."))

    def test_feeds_kept_when_offline(self):
        calls = []

        def fetch(url):
            calls.append(url)
            raise OSError("no internet in the field")
        s = service(fetch=fetch)
        s.cache["apod"] = {"at": 1, "value": {"title": "kept"}}
        s.refresh(force=True)
        self.assertEqual(len(calls), len(klu.FEEDS))
        self.assertEqual(s.status()["apod"]["title"], "kept")       # the last good copy stays
        self.assertIn("apod", s.status()["errors"])


class EggTests(unittest.TestCase):
    """Saturn and Uranus near opposition, Andromeda in season; Jupiter and the Moon just ordinary."""

    def test_only_something_special_tonight(self):
        s = service()
        self.assertEqual(s.egg("planet:Saturn")["kind"], "planet")
        self.assertIsNone(s.egg("planet:Jupiter"))               # up, but not at its best: not tonight's story
        self.assertIsNone(s.egg("moon"))                         # the Moon on its own: every month
        self.assertEqual(s.egg("M31")["title"], "the Andromeda Galaxy")
        self.assertIsNone(s.egg("M13"))                          # already sinking at dusk: out of season
        self.assertIsNone(s.egg("M45"))                          # best only in the small hours: not yet its season
        self.assertIsNone(s.egg("NGC 7000"))                     # not a showpiece of the show
        self.assertTrue(s.egg("planet:Saturn")["blurb"])
        self.assertIn("Titan", s.egg("planet:Saturn")["more"])   # the longer talk for the narration
        self.assertIn("Pegasus", s.egg("M31")["more"])

    def test_every_showpiece_and_planet_has_a_longer_talk(self):
        names = {v["name"] for v in klu.SHOWPIECES.values()} | set(klu.PLANET_BLURBS) | {"moon", "conjunction", "meteors", "comet"}
        self.assertEqual(names - set(klu.MORE), set())

    def test_the_history_keeps_each_surprise_once_a_day_and_survives_a_restart(self):
        s = service()
        card = s.egg("planet:Saturn")
        s.remember(card, "Hello there, star friends!  Tonight let us look for Saturn.")
        s.remember(card, "the same pick again today")                 # kept once a day, the newest words
        s.remember(s.egg("M31"), "Andromeda")
        h = s.history()
        self.assertEqual([e["title"] for e in h], ["the Andromeda Galaxy", "Saturn"])   # newest first
        self.assertEqual(h[1]["text"], "the same pick again today")
        self.assertIn("Titan", h[1]["more"])
        again = KeepLookingUp(s.history_file.parent, lambda: SITE, lambda az: 15.0, clock=lambda: NIGHT)
        self.assertEqual(len(again.history()), 2)
        self.assertEqual(len(s.status()["history"]), 2)
        with self.assertRaises(ValueError):
            s.remember({"kind": "planet"})

    def test_behind_the_trees_is_no_story(self):
        self.assertIsNone(service(horizon=89.0).egg("planet:Saturn"))

    def test_a_meteor_shower_near_its_peak(self):
        s = service(clock=datetime(2026, 12, 13, 22, 0, tzinfo=timezone.utc), horizon=5.0)
        gem = [i for i in s.tonight()["items"] if i["kind"] == "meteors" and i["name"] == "Geminids"]
        self.assertEqual(len(gem), 1)
        self.assertEqual(s.egg("Castor")["kind"], "meteors")     # its radiant star, two days from the peak


class NarratorTests(unittest.TestCase):
    """No voice service on the Pi. Pieces come recorded ahead in a voice pack with the update (or are sent in)."""

    CARD = {"kind": "planet", "title": "Saturn", "from_utc": "2026-11-01T00:00:00Z", "best_utc": "2026-11-01T02:00:00Z",
            "best_alt": 41, "best_az": 180, "blurb": "Rings.", "more": "Titan."}

    def pack(self, texts, audio=b"ID3" + b"\0" * 2000, voice="Midwestern - Fred", model="eleven_v4"):
        import hashlib
        d = Path(tempfile.mkdtemp())
        (d / "manifest.json").write_text(json.dumps({"voice": voice, "model": model, "pieces": len(texts),
                                                     "through": "2027-10-31", "made": "2026-11-01"}))
        for t in texts:
            (d / (hashlib.sha256(f"{voice}|{model}|{t}".encode()).hexdigest()[:24] + ".mp3")).write_bytes(audio)
        return d

    def test_the_voice_pack_plays_and_no_key_is_kept(self):
        from datetime import date
        state = Path(tempfile.mkdtemp())
        (state / "klu-voice.key").write_text("sk_" + "a" * 30)            # left from before: removed
        said = klu.spoken(self.CARD, date(2026, 11, 1))
        n = Narrator(state, pack_dir=self.pack(said))
        self.assertFalse((state / "klu-voice.key").exists())
        n.configure(treatment="off")
        self.assertTrue(n.say_parts(said).startswith(b"ID3"))
        st = n.status()
        self.assertEqual((st["voice"], st["model"], st["pack"]["pieces"]), ("Midwestern - Fred", "eleven_v4", 4))
        self.assertNotIn("key_set", st)
        self.assertIsNone(n.say("Good evening"))                           # free text: the browser speaks it
        self.assertFalse(hasattr(n, "fetch"))                              # nothing on the Pi can call the voice service

    def test_a_missing_piece_lets_the_browser_speak(self):
        from datetime import date
        said = klu.spoken(self.CARD, date(2026, 11, 1))
        n = Narrator(Path(tempfile.mkdtemp()), pack_dir=self.pack(said[:3]))
        self.assertIsNone(n.say_parts(said))
        self.assertIn("1 of 4 pieces", n.status()["error"])

    def test_counting_on_the_pi_recording_on_the_mac(self):
        from datetime import date
        nights = [(date(2026, 11, 1), self.CARD), (date(2026, 11, 2), dict(self.CARD, best_alt=52))]
        everything = sorted({p for d, c in nights for p in klu.spoken(c, d)})
        n = Narrator(Path(tempfile.mkdtemp()), pack_dir=self.pack(everything[:-1]))
        listing = n.pieces(nights)
        self.assertEqual(sum(not x["have"] for x in listing), 1)
        count = n.prerecord(nights, dry_run=True)
        self.assertEqual((count["state"], count["pieces"], count["missing"]), ("counted", len(everything), 1))
        self.assertIn("on another computer", n.prerecord(nights, dry_run=False)["error"])

    @unittest.skipUnless(__import__("shutil").which("ffmpeg"), "needs ffmpeg")
    def test_a_studio_finish(self):
        """The narration finished like a broadcast read, at -16 LUFS, whatever voice made it."""
        import subprocess
        from datetime import date
        speech = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                                 "sine=f=220:d=4,volume=0.3,tremolo=f=4:d=0.7", "-c:a", "libmp3lame", "-b:a", "128k",
                                 "-f", "mp3", "pipe:1"], capture_output=True, check=True).stdout   # a quiet "voice"
        said = klu.spoken(self.CARD, date(2026, 11, 1))
        n = Narrator(Path(tempfile.mkdtemp()), pack_dir=self.pack(said, audio=speech))
        self.assertEqual(n.status()["treatment"], "broadcast")                  # on by default
        self.assertEqual({t["id"] for t in n.status()["treatments"]}, set(klu.TREATMENTS))
        out = n.say_parts(said)
        loud = subprocess.run(["ffmpeg", "-hide_banner", "-i", "pipe:0", "-af", "ebur128=framelog=quiet", "-f", "null",
                               "-"], input=out, capture_output=True).stderr.decode()
        self.assertAlmostEqual(float(loud.rsplit("I:", 1)[1].split("LUFS")[0]), -16.0, delta=1.5)
        n.configure(treatment="radio")
        self.assertNotEqual(n.say_parts(said), out)
        with self.assertRaises(ValueError):
            n.configure(treatment="chipmunk")
        self.assertEqual(klu.treat(b"not audio", "broadcast"), b"not audio")   # never lost over its polish

    def test_pieces_sent_in_play_without_a_pack(self):
        """Pieces recorded elsewhere and sent to the Pi (PUT /api/klu/parts), named for the voice set here."""
        from datetime import date
        n = Narrator(Path(tempfile.mkdtemp()), pack_dir=Path(tempfile.mkdtemp()))
        n.configure(voice="VoiceStudio Hal", model="local", treatment="off")
        listing = n.pieces([(date(2026, 11, 1), self.CARD)])
        wanted = {p["name"] for p in listing}
        mp3 = b"ID3" + b"\0" * 2000
        for bad in (("0" * 24 + ".mp3", mp3, wanted), (listing[0]["name"], b"RIFF" + b"\0" * 2000, wanted),
                    ("../x.mp3", mp3, wanted | {"../x.mp3"})):
            with self.assertRaises(ValueError):
                n.keep_part(*bad)
        for p in listing:
            n.keep_part(p["name"], mp3, wanted)
        self.assertTrue(n.say_parts(klu.spoken(self.CARD, date(2026, 11, 1))).startswith(b"ID3"))
        self.assertEqual(n.status()["sent_pieces"], 4)

    def test_the_spoken_script(self):
        from datetime import date, timezone
        say = klu.spoken({"kind": "planet", "title": "Saturn", "note": "rings wide open", "from_utc": "2026-11-01T00:10:00Z",
                          "best_utc": "2026-11-01T02:50:00Z", "best_alt": 38, "best_az": 200, "blurb": "Rings.",
                          "more": "Titan."}, date(2026, 11, 1), tz=timezone.utc)
        self.assertEqual(say[0], klu.HELLO[1])
        self.assertEqual(say[1], "Tonight let us look for Saturn. Rings wide open.")
        self.assertEqual(say[2], "From your backyard it clears the trees around midnight, and it is highest, about 40 "
                                 "degrees up, around three o'clock. Look toward the south.")
        self.assertTrue(say[3].endswith("Titan. " + klu.SIGN_OFF))
        self.assertEqual(klu.spoken_time("2026-11-01T19:20:00Z", timezone.utc), "around half past seven")

    @unittest.skipUnless(__import__("shutil").which("ffmpeg"), "needs ffmpeg")
    def test_pieces_join_into_one_narration(self):
        import subprocess
        tone = lambda f: subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=f={f}:d=1", "-c:a",   # noqa: E731
                                         "libmp3lame", "-f", "mp3", "pipe:1"], capture_output=True, check=True).stdout
        out = klu.join_mp3([tone(300), tone(500)])
        f = Path(tempfile.mkdtemp()) / "joined.mp3"
        f.write_bytes(out)
        dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)],
                             capture_output=True).stdout
        self.assertAlmostEqual(float(dur), 2.35, delta=0.15)              # both, and the pause between

if __name__ == "__main__":
    unittest.main()
