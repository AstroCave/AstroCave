"""Keep Looking Up: the night's sky from this observatory, alerts worth going out for, and astronomy news.

"Tonight from your sky" is worked out here, on the Pi, from the site, the local horizon (trees, buildings) and the
night plan: no internet needed. The rest comes from public feeds, fetched a few times a day and kept, so the panel
still has something in the field: NOAA's space-weather forecast (aurora, judged against the site's geomagnetic
latitude) and sunspot count, NASA's Astronomy Picture of the Day, and NASA's and ESA's news. Nothing about the site or
the user is sent: the feeds are global, and every judgement against the site is made here.

Named after the sign-off of Jack Horkheimer's "Star Hustler" (later "Star Gazer"): keep looking up.
"""

from __future__ import annotations

import html
import json
import os
import logging
import math
import re
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from . import astro

log = logging.getLogger(__name__)
PART_MAX = 3_000_000   # bytes: a narration piece of a minute or so is well under this
USER_AGENT = "ACave/1 (open astro controller)"
FEEDS = {
    "kp": "https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json",
    "ssn": "https://services.swpc.noaa.gov/json/solar-cycle/swpc_observed_ssn.json",
    "apod": "https://science.nasa.gov/feed/apod-basic/",
    "nasa": "https://www.nasa.gov/news-release/feed/",
    "esa": "https://www.esa.int/rssfeed/Our_Activities/Space_Science",
}
REFRESH_S = 3 * 3600  # feeds a few times a day
RETRY_S = 1800  # a feed that failed: tried again in half an hour
MAX_BYTES = 2_000_000  # no feed is bigger than this (the sunspot list is ~0.5 MB)
PLANETS = ("Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune")
PLANET_SCOPE = {"Uranus": "binoculars or a telescope", "Neptune": "a telescope"}
# the geomagnetic north pole (IGRF, 2025): for how far south an aurora reaches at a given Kp
GEOMAG_POLE = (80.8, -72.7)
# the year's main meteor showers: (name, peak month, peak day, ZHR, radiant RA h, radiant Dec), IMO calendar
SHOWERS = (("Quadrantids", 1, 3, 110, 15.3, 49.5), ("Lyrids", 4, 22, 18, 18.1, 33.0),
           ("Eta Aquariids", 5, 6, 50, 22.5, -1.0), ("Southern Delta Aquariids", 7, 30, 25, 22.7, -16.0),
           ("Perseids", 8, 12, 100, 3.2, 58.0), ("Draconids", 10, 8, 10, 17.5, 54.0),
           ("Orionids", 10, 21, 20, 6.3, 16.0), ("Leonids", 11, 17, 15, 10.3, 22.0),
           ("Geminids", 12, 14, 150, 7.5, 33.0), ("Ursids", 12, 22, 10, 14.5, 75.0))
SHOWER_DAYS = 6  # a shower is mentioned this many days either side of its peak
EGG_SHOWER_DAYS = 2  # ... and is an Easter egg this close to it
EGG_COMET_MAG = 8.0  # a comet brighter than this is
OPPOSITION_DEG = 150.0  # a planet this far from the Sun is near opposition: its best of the year
HISTORY_MAX = 500  # surprises kept in the history (more than a year of one a day)
SEASON_H = 4.5  # a showpiece is in season when it is highest within this many hours of dark
# bright stars a planet or the Moon can pass close to (on or near the ecliptic): name, RA h, Dec (J2000)
BRIGHT_STARS = (("Regulus", 10.139, 11.967), ("Spica", 13.420, -11.161), ("Antares", 16.490, -26.432),
                ("Aldebaran", 4.599, 16.509), ("the Pleiades", 3.791, 24.117), ("Pollux", 7.755, 28.026),
                ("the Beehive", 8.667, 19.983))
# naked-eye and binocular showpieces the show came back to: key (as the sky map names them) -> where and why
SHOWPIECES = {k: v for keys, v in (
    (("M45", "Pleiades", "the Pleiades"), {"name": "the Pleiades", "ra": 3.791, "dec": 24.117,
                                           "note": "the Seven Sisters: count how many you can see without optics"}),
    (("M42", "Orion Nebula"), {"name": "the Orion Nebula", "ra": 5.588, "dec": -5.391,
                               "note": "a star nursery you can see with the naked eye, in Orion's sword"}),
    (("M31", "Andromeda Galaxy"), {"name": "the Andromeda Galaxy", "ra": 0.712, "dec": 41.269,
                                   "note": "light that left it 2.5 million years ago: the farthest thing the eye sees"}),
    (("M44", "Beehive Cluster", "the Beehive"), {"name": "the Beehive", "ra": 8.667, "dec": 19.983,
                                                 "note": "a swarm of stars in Cancer, a glow to the eye, a jewel in binoculars"}),
    (("NGC869", "NGC884", "Double Cluster"), {"name": "the Double Cluster", "ra": 2.333, "dec": 57.134,
                                              "note": "two star clusters side by side in Perseus"}),
    (("M13", "Hercules Cluster"), {"name": "the Great Cluster in Hercules", "ra": 16.695, "dec": 36.461,
                                   "note": "hundreds of thousands of stars in one ball"}),
    (("Albireo",), {"name": "Albireo", "ra": 19.512, "dec": 27.960, "note": "a gold and a blue star, the finest colour pair"}),
    (("Mizar", "Alcor"), {"name": "Mizar and Alcor", "ra": 13.399, "dec": 54.925,
                          "note": "the horse and rider in the Big Dipper's handle: an old eye test"}),
    (("Polaris",), {"name": "Polaris", "ra": 2.530, "dec": 89.264, "note": "the star that stays put while the sky turns"}),
    (("Sirius",), {"name": "Sirius", "ra": 6.752, "dec": -16.716, "note": "the brightest star of the night sky"}),
    (("Betelgeuse",), {"name": "Betelgeuse", "ra": 5.919, "dec": 7.407, "note": "a red supergiant that will one day explode"}),
    (("Vega",), {"name": "Vega", "ra": 18.616, "dec": 38.784, "note": "the summer's blue-white beacon"}),
    (("Arcturus",), {"name": "Arcturus", "ra": 14.261, "dec": 19.182, "note": "follow the arc of the Big Dipper's handle"}),
    (("Capella",), {"name": "Capella", "ra": 5.278, "dec": 45.998, "note": "the goat star, golden and bright"}),
    (("Rigel",), {"name": "Rigel", "ra": 5.242, "dec": -8.202, "note": "Orion's blue-white foot"}),
    (("Antares",), {"name": "Antares", "ra": 16.490, "dec": -26.432, "note": "the rival of Mars, red heart of the Scorpion"}),
    (("Gamma Geminorum", "Castor"), {"name": "Castor", "ra": 7.577, "dec": 31.888, "note": "a twin, near the Geminids' radiant",
                                     "radiant_of": "Geminids"}),
    (("Algol",), {"name": "Algol", "ra": 3.136, "dec": 40.956, "note": "the Demon Star, which winks every 2.9 days",
                  "radiant_of": "Perseids"}),
) for k in keys}
BLURBS = {
    "moon": "Our nearest neighbour. With binoculars, look along the line between light and dark: that is where the "
            "craters stand out.",
    "conjunction": "Two of the brightest things in the sky side by side tonight. No telescope needed: just look up.",
    "meteors": "Find a dark spot, lie back and give your eyes twenty minutes: the meteors seem to come from the "
               "radiant, but show up all over the sky.",
    "comet": "A visitor from the far edge of the solar system. Comets change night by night, so catch it while you can.",
    "showpiece": "One of the sky's great sights, and it is up for you tonight.",
    "planet": "A world of our solar system, up above your trees tonight.",
}
PLANET_BLURBS = {
    "Mercury": "The elusive innermost planet: catch it low in the twilight, the few days a season it shows.",
    "Venus": "The brightest thing in the night sky after the Moon. In a telescope, watch its phase.",
    "Mars": "The red planet. In a telescope, look for a polar cap and the dark markings.",
    "Jupiter": "The king of the planets. Even binoculars show its four big moons, changing places night to night.",
    "Saturn": "The ringed planet: the most beautiful sight in any telescope.",
    "Uranus": "A world discovered with a telescope: a faint blue-green dot to find among the stars.",
    "Neptune": "The farthest planet: a test for a telescope and a finder chart.",
}
# the longer talk for the narration (original words): a story or a fact, what optics show, and a tip,
# about 45 to 60 seconds each when spoken
MORE = {
    "the Pleiades": "Most people count six stars; on a dark night sharp eyes find seven or more, and binoculars show "
                    "dozens. They are young, hot blue stars, about a hundred million years old and some four hundred "
                    "and forty light years away, born together and still travelling together. Long photographs show "
                    "them wrapped in a blue haze: not the cloud they were born from, but a stray cloud of dust they "
                    "happen to be passing through, lit up like fog around a streetlight. Nearly every culture has a "
                    "story about them. To the Greeks they were seven sisters, in Japan they are Subaru, and the Maori "
                    "of New Zealand mark their new year when the cluster, Matariki, returns to the dawn sky. Try "
                    "binoculars first: the whole cluster fits in the view, and it is breathtaking.",
    "the Orion Nebula": "Below the three stars of Orion's belt hangs his sword, and the middle star of the sword is "
                        "not a star at all. It is a glowing cloud of gas some thirteen hundred light years away, "
                        "twenty-four light years across, where new stars and planets are forming right now. The "
                        "Hubble Space Telescope found dozens of young stars there wrapped in dusty discs, the raw "
                        "makings of planets. Binoculars show a soft grey glow like a breath on a cold window; a small "
                        "telescope shows four young stars at its heart, called the Trapezium, whose light makes the "
                        "whole cloud shine. Look for the dark lane that cuts into it, and the wings of gas that spread "
                        "out like a bird. It is one of the few places where you can watch a stellar nursery from your "
                        "own backyard.",
    "the Andromeda Galaxy": "Find the great square of Pegasus, step two stars along Andromeda, then climb up to a "
                            "faint smudge. That smudge is a whole galaxy, a great spiral of something like a "
                            "trillion stars, and the most distant thing most of us can see with our own eyes. Its "
                            "light set out two and a half million years ago, long before there were people to see "
                            "it. Andromeda is moving towards us at more than a hundred kilometres a second, and in "
                            "some billions of years it may well merge with our own Milky Way. Use averted vision: "
                            "look a little to one side of it, and it brightens and grows. Binoculars show a long "
                            "oval glow, and on a really dark night it stretches wider than the full Moon.",
    "the Beehive": "On a dark night it is a faint cloud between the twins of Gemini and the sickle of Leo. The "
                   "ancients used it as a weather sign: when it vanished in clear-looking skies, rain was on the way, "
                   "because thin high cloud was already there. In 1610 Galileo turned his first telescope on it and "
                   "counted forty stars where the eye saw only a glow. Today we know it holds about a thousand, some "
                   "six hundred light years away. Binoculars break it into dozens of stars, like bees around a hive, "
                   "and it is one of the finest sights in a pair of binoculars on a spring evening.",
    "the Double Cluster": "Look between Cassiopeia's W and Perseus for a brighter patch in the Milky Way. "
                          "Binoculars turn it into two rich clusters side by side, each with a few hundred stars, some "
                          "of them red giants that stand out like embers among the blue. They are about seven and a "
                          "half thousand light years away, and young as stars go, only a dozen or so million years "
                          "old. Ancient astronomers knew the pair as a hazy spot on the hilt of Perseus's sword. Sweep "
                          "slowly with binoculars or a low-power telescope, and enjoy the field around it, crowded "
                          "with the stars of our own galaxy's spiral arm.",
    "the Great Cluster in Hercules": "Find the keystone of four stars in Hercules; the cluster sits on its western "
                                     "side. It is a globular cluster, a ball of several hundred thousand very old "
                                     "stars, more than eleven billion years old and some twenty-two thousand light "
                                     "years away. Edmond Halley, of comet fame, came across it in 1714. In 1974 the "
                                     "Arecibo radio telescope beamed a message towards it, a greeting that will "
                                     "take about twenty-five thousand years to arrive. Binoculars show a fuzzy star; "
                                     "a telescope begins to split its edges into sparkling points, like sugar "
                                     "spilled on black velvet.",
    "Albireo": "To the eye it is one star at the head of Cygnus the Swan, the foot of the Northern Cross. A small "
               "telescope at low power splits it into two: a golden star and a sapphire blue one, side by side. It "
               "is the easiest place in the whole sky to see that stars really do have colour, and the colour tells "
               "you the temperature: the blue star is hotter than the gold one, the opposite of the taps in your "
               "kitchen. Whether the two truly orbit each other or only line up by chance is still argued over. "
               "Either way, it is the first double star to show a friend.",
    "Mizar and Alcor": "In the bend of the Big Dipper's handle, sharp eyes see a faint star beside the bright one. "
                       "The pair were called the horse and rider, and seeing the rider was an old test of eyesight. "
                       "Mizar was the first double star ever found with a telescope, early in the 1600s. Later it "
                       "turned out that each of those two stars is itself a close pair, and Alcor has a partner too: "
                       "a whole family of stars in one spot, some eighty light years away. A small telescope splits "
                       "Mizar into two white stars at once, a lovely sight on any clear night.",
    "Polaris": "Follow the two pointer stars at the end of the Big Dipper's bowl, and they lead you to it. It is not "
               "the brightest star, but it barely moves all night, because Earth's axis points almost straight at it, "
               "and every other star wheels around it. Its height above your horizon is the same as your latitude, "
               "which is how sailors found their way for centuries. Polaris is a giant star about four hundred light "
               "years away, and it gently pulses in brightness. It will not be our pole star forever: Earth's axis "
               "slowly wobbles, and when the pyramids were built the pole star was Thuban, in Draco.",
    "Sirius": "The Dog Star, the brightest star of the night, just eight and a half light years away. Low in the sky it "
              "flashes red, green and blue: that is our own air bending its light, not the star itself. In ancient "
              "Egypt, its first appearance in the dawn sky warned that the Nile was about to flood. It has a tiny "
              "companion, a white dwarf about the size of the Earth, the leftover core of a star that has died; it "
              "was first glimpsed in 1862, as a telescope was being tested. A teaspoon of that companion would weigh "
              "tons.",
    "Betelgeuse": "Orion's red shoulder is so large that, put in place of our Sun, it would swallow the orbits of the "
                  "inner planets, perhaps out past Mars. It is a red supergiant, some five or six hundred light years "
                  "away, near the end of its life. In 2019 and 2020 it dimmed so much that people wondered whether it "
                  "was about to explode; it had thrown off a great cloud of dust that hid part of it. One day it will "
                  "explode as a supernova, bright enough to see in daylight and to cast shadows at night, though most "
                  "likely not for a hundred thousand years. Compare its colour with blue Rigel at Orion's knee.",
    "Vega": "The brightest corner of the Summer Triangle, twenty-five light years away. It was the first star ever "
            "photographed, in 1850, at Harvard. In 1983 a satellite found a disc of dust around it, a hint of planets "
            "in the making. Vega spins so fast that it bulges at its middle. And thousands of years from now, as "
            "Earth's axis slowly wobbles, Vega will be our pole star, as it was in the deep past. With Deneb and "
            "Altair it marks the corners of the Summer Triangle, the best signpost of a summer night.",
    "Arcturus": "Follow the arc of the Big Dipper's handle and you arc to Arcturus. It is an orange giant about "
                "thirty-seven light years away, the brightest star in the northern half of the sky. In 1933 its light, "
                "caught by a telescope and turned into electricity, switched on the lights of the Chicago World's Fair; "
                "people thought that light had left the star at the time of the earlier Chicago fair. Arcturus is also "
                "one of the fastest-moving bright stars across our sky, passing through our neighbourhood on its own "
                "path around the galaxy. Look at its warm orange colour against the white stars around it.",
    "Capella": "High in the winter sky, the sixth brightest star is really two yellow giant stars circling each other "
               "in about a hundred days, too close for any backyard telescope to split. Its name means the little "
               "she-goat, and nearby is a small triangle of stars called the Kids. Capella is about forty-three light "
               "years away, and from our latitude it never sets: on summer nights look for it low in the north. Low "
               "down, like Sirius, it twinkles in many colours.",
    "Rigel": "Orion's foot is a blue supergiant, tens of thousands of times brighter than our Sun, some eight hundred "
             "and sixty light years away. If it were as close as Sirius it would cast shadows. Compare its colour "
             "with red Betelgeuse at the opposite corner of Orion: blue is hot, red is cool. Rigel has faint companion "
             "stars of its own, a challenge for a small telescope on a steady night. And Orion as a whole is a guide "
             "to the winter sky: follow his belt down to Sirius, and up to the Pleiades.",
    "Antares": "Its name means rival of Mars, and when Mars passes nearby the two red lights really do look like "
               "rivals. It is the red heart of Scorpius, a supergiant so large it would reach past the orbit of Mars, "
               "some five hundred and fifty light years away. It has a small companion star that looks greenish beside "
               "it, a challenge for a telescope. From our latitude Scorpius stays low in the south, so catch it on a "
               "summer evening above the trees, its curling tail just clearing the horizon.",
    "Castor": "The northern twin of Gemini, beside its brother Pollux. Look closely: Pollux is the brighter of the two, "
              "and orange, while Castor is white. A small telescope splits Castor into two white stars, and each of "
              "those is double again, with a faint pair nearby bound to them as well: six stars in all, a family "
              "about fifty light years away. In the old stories the twins were sailors' protectors, and the "
              "Geminids, the richest meteor shower of the year, seem to come from near Castor every December.",
    "Algol": "The Demon Star, in Perseus. Every two days and twenty-one hours a dimmer companion passes in front of it, "
             "and for a few hours it fades to about a third of its brightness, then recovers. It was one of the first "
             "stars known to change, and in 1783 a young deaf astronomer, John Goodricke, worked out that it must be "
             "a pair eclipsing each other. Compare it with its neighbours on different nights and you can catch it "
             "winking: no telescope needed, just your eyes and a little patience.",
    "Mercury": "It whips around the Sun in just eighty-eight days, so it never strays far from the twilight. Its days "
               "are scorching, hot enough to melt lead, and its nights are bitterly cold, yet a spacecraft found ice "
               "hidden in craters near its poles that sunlight never reaches. Many people have never knowingly seen "
               "Mercury. Look low, just after sunset or before sunrise, in a clear spot with a flat horizon, and never "
               "sweep binoculars near the Sun itself.",
    "Venus": "It is covered in clouds that reflect most of the sunlight that reaches them, and that is why it shines "
             "so brightly. Under the clouds it is the hottest planet of all, hotter than Mercury, with air so thick "
             "that standing there would be like being deep under the sea. It spins backwards, and so slowly that its "
             "day is longer than its year. A small telescope shows it go through phases like the Moon, the same thing "
             "Galileo saw, which helped show that the planets go around the Sun.",
    "Mars": "Every two years or so Earth catches up with Mars, and it brightens. Mars has the tallest volcano in the "
            "solar system, Olympus Mons, more than twice the height of Everest, and a canyon that would stretch across "
            "a continent. Its two tiny moons, Phobos and Deimos, are named for fear and dread. A telescope on a steady "
            "night shows a white polar cap and darker markings, and night by night you can watch the planet turn. "
            "Rovers are driving across it right now, studying rocks laid down by ancient water.",
    "Jupiter": "Hold binoculars steady and you see up to four little stars in a line beside it: the moons Galileo found "
               "in 1610. They change places from night to night, and sometimes one hides behind the planet. A small "
               "telescope adds the cloud belts, and sometimes the Great Red Spot, a storm bigger than Earth that has "
               "raged for centuries. Jupiter is more than twice as massive as all the other planets put together. One "
               "of those moons, Europa, hides an ocean under its ice, and spacecraft are on their way to study it.",
    "Saturn": "Even a small telescope shows the rings, made of countless pieces of ice, from grains to boulders. They "
              "stretch nearly three hundred thousand kilometres across, yet are mostly only tens of metres thick. "
              "Look also for its biggest moon, Titan, a small star nearby; it has a thick atmosphere and lakes of "
              "liquid methane, and in 2005 a probe called Huygens landed on it. Saturn is so light for its size that "
              "it would float in a bathtub big enough to hold it. Every view of the rings is a first view: people "
              "gasp at the eyepiece.",
    "Uranus": "Found by William Herschel in 1781, the first planet discovered with a telescope; it doubled the size of "
              "the known solar system overnight. It rolls around the Sun on its side, so each pole gets forty-two years "
              "of daylight and then forty-two of night. Only one spacecraft has visited, Voyager 2 in 1986. It is just "
              "at the edge of what the eye can see on a very dark night; binoculars and a finder chart show a tiny, "
              "steady blue-green dot among the twinkling stars.",
    "Neptune": "It was found in 1846 by mathematics before it was seen: its pull was nudging Uranus off course, and "
               "astronomers worked out where to look. It was there, within a degree of the prediction. Its winds are "
               "the fastest in the solar system, over two thousand kilometres an hour, and its biggest moon, Triton, "
               "goes around it backwards and has geysers. A telescope shows a tiny blue disc, light that left it "
               "four hours ago.",
    "moon": "The best views are not at full Moon, when the light is flat, but along the terminator, the line between "
            "day and night, where mountains and crater walls cast long shadows. Watch the same spot over a few nights "
            "as the line moves, and the landscape seems to change. The Moon always keeps the same face towards us, and "
            "it drifts a few centimetres farther away every year. Look for the dark plains, the seas, where twelve "
            "people walked between 1969 and 1972, and for the bright rays of young craters like Tycho.",
    "conjunction": "They are not really close together: they just line up as seen from Earth, and one is often many "
                   "times farther away than the other. A conjunction is a chance to see how the planets move against the "
                   "stars, the way the ancients did: watch over a few nights, and you can see them slide apart. "
                   "Through binoculars both fit in one view, and with the Moon nearby, look for earthshine, the faint "
                   "glow on the Moon's dark part, which is sunlight bounced off our own Earth.",
    "meteors": "Each meteor is a grain of comet dust, often no bigger than a grain of sand, hitting our air at tens of "
               "kilometres a second and burning up about a hundred kilometres overhead. Trace a meteor's path backwards "
               "and it points to the radiant, the spot the shower is named for. The best hours are usually after "
               "midnight, when our side of the Earth faces forward into the stream. No telescope or binoculars: just "
               "your eyes, a reclining chair, a warm blanket, and patience. Count how many you see in an hour.",
    "comet": "A comet is a ball of ice and dust a few kilometres across, left over from when the planets formed. As it "
             "nears the Sun the ice turns to gas and blows back into a tail millions of kilometres long, always "
             "pointing away from the Sun. Some come back every few years; others visit once in thousands. Comets "
             "change night by night, and they can brighten or fade without warning, so catch it while you can. "
             "Binoculars are often the best way to see one.",
}


def geomagnetic_lat(lat: float, lon: float) -> float:
    """The site's latitude from the geomagnetic pole (a centred dipole: good to a degree or two)."""
    p, lp = math.radians(GEOMAG_POLE[0]), math.radians(GEOMAG_POLE[1])
    la, lo = math.radians(lat), math.radians(((lon + 180) % 360) - 180)
    return math.degrees(math.asin(math.sin(la) * math.sin(p) + math.cos(la) * math.cos(p) * math.cos(lo - lp)))


def kp_for_aurora(maglat: float) -> float:
    """The Kp at which an aurora is likely seen low in the north from this geomagnetic latitude (the NOAA rule of
    thumb: Kp 5 reaches about 56 deg, each Kp step about 2 deg more)."""
    return max(0.0, min(9.0, (66.0 - abs(maglat)) / 2.0))


def _utc(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _text(el: ET.Element | None) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", el.text or ""))).strip() if el is not None else ""


def news_time(n: dict) -> datetime:
    """A headline's time from its date as the feed wrote it (RSS: "Wed, 14 Oct 2026 11:00:00 +0200", or ISO);
    unknown: long ago. Sorting by the text itself would put "Wed, 14 Oct" before "Thu, 29 Oct"."""
    from email.utils import parsedate_to_datetime
    d = str(n.get("date") or "")
    for parse in (parsedate_to_datetime, lambda t: datetime.fromisoformat(t.replace("Z", "+00:00"))):
        try:
            t = parse(d)
            return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError, IndexError):
            continue
    return datetime(1970, 1, 1, tzinfo=timezone.utc)


def parse_rss(data: bytes, source: str, limit: int = 6) -> list[dict]:
    """Headlines from an RSS 2.0 feed: title, link, date, a short summary."""
    if b"<!ENTITY" in data[:4096]:   # no entity games in a feed
        raise ValueError("feed declares entities")
    root = ET.fromstring(data)
    out = []
    for it in root.iter("item"):
        title, link = _text(it.find("title")), (it.findtext("link") or "").strip()
        if not title or not link.startswith("https://"):
            continue
        summary = _text(it.find("description"))
        out.append({"source": source, "title": title, "link": link, "date": (it.findtext("pubDate") or "").strip(),
                    "summary": summary[:280] + ("…" if len(summary) > 280 else "")})
        if len(out) >= limit:
            break
    return out


def parse_apod(data: bytes) -> dict:
    """NASA's Astronomy Picture of the Day, from its feed (the newest item): title, picture, credit, explanation.
    The feed, not the page: a page can move, and its tags can carry an old picture."""
    if b"<!ENTITY" in data[:4096]:
        raise ValueError("feed declares entities")
    ns = "{https://science.nasa.gov/apod/}"
    it = ET.fromstring(data).find(".//item")
    if it is None or not _text(it.find("title")):
        raise ValueError("no picture in the feed")
    link = (it.findtext("link") or "").strip()
    image = (it.findtext(ns + "hdurl") or "").strip()
    explanation = re.sub(r"^Explanation:\s*", "", _text(it.find(ns + "explanation")))
    return {"title": _text(it.find("title")), "image": image if image.startswith("https://") else "",
            "link": link if link.startswith("https://") else "https://science.nasa.gov/apod/",
            "credit": _text(it.find(ns + "credit")), "date": (it.findtext("pubDate") or "").strip(),
            "summary": explanation[:400] + ("…" if len(explanation) > 400 else "")}


# ---------------------------------------------------------------- the spoken script
# Built here, not on the page, in pieces: the greeting, the pick, when and where, and the longer talk. A piece is
# recorded once and kept, so a voice paid for by the word pays for each piece once; times are said to
# the half hour and heights to 5 degrees (the card shows them exactly), so a few months of nights share pieces.
HELLO = ("Hello there, star friends!", "Good evening, sky watchers!", "Well now, look what is up tonight!",
         "Step outside with me for a moment!")
DIRS = ("north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest")
HOURS = ("twelve", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven")
SIGN_OFF = "So go on out tonight, and keep looking up!"


def spoken_time(utc: str, tz=None) -> str:
    """'around half past seven': a time to the nearest half hour, in words, in local time."""
    t = datetime.fromisoformat(utc.replace("Z", "+00:00")).astimezone(tz)
    m = round((t.hour * 60 + t.minute) / 30) * 30 % 1440
    h, mm = divmod(m, 60)
    if m == 0:
        return "around midnight"
    return f"around {HOURS[h % 12]} o'clock" if mm == 0 else f"around half past {HOURS[h % 12]}"


def _sentence(t: str) -> str:
    t = t.strip()
    return (t[0].upper() + t[1:] + ("" if t.endswith((".", "!", "?")) else ".")) if t else ""


def spoken(card: dict, day: date, tz=None) -> list[str]:
    """The narration for a card, in the pieces it is recorded in (see above)."""
    c, kind, title = card, card.get("kind", ""), str(card.get("title", ""))
    pair = re.sub(r"^The ", "the ", re.sub(r" together$", "", title))
    what = {"conjunction": f"Tonight, {pair} are together in the sky, about "
                           f"{max(1, round(c.get('sep_deg') or 0))} degrees apart.",
            "planet": f"Tonight let us look for {title}.",
            "meteors": f"{title} meteor shower {(c.get('note') or 'is on').split(',')[0]}.",
            "comet": f"There is a comet in our sky tonight: {title}.",
            "showpiece": f"Tonight's sight is {title}.",
            "moon": "Let us look at the Moon."}.get(kind, "")
    if kind in ("showpiece", "planet") and c.get("note"):
        what += " " + _sentence(str(c["note"]))
    when = ""
    if c.get("from_utc"):
        when = f"From your backyard it clears the trees {spoken_time(c['from_utc'], tz)}"
        if c.get("best_utc") and c.get("best_alt") is not None:
            when += (f", and it is highest, about {max(5, 5 * round(c['best_alt'] / 5))} degrees up, "
                     f"{spoken_time(c['best_utc'], tz)}")
        when += "."
    if c.get("best_az") is not None:
        when += f" Look toward the {DIRS[round((c['best_az'] % 360) / 45) % 8]}."
    tail = " ".join(x for x in (c.get("blurb"), c.get("more"), SIGN_OFF) if x)
    return [x.strip() for x in (HELLO[day.day % len(HELLO)], what, when, tail) if x and x.strip()]


class KeepLookingUp:
    def __init__(self, state_dir: Path, site: Callable[[], tuple[float, float]], horizon_alt: Callable[[float], float],
                 plan: Callable[[], dict] | None = None, comets=None, passes: Callable[[], list[dict]] | None = None,
                 fetch: Callable[[str], bytes] | None = None, clock: Callable[[], datetime] = astro.now) -> None:
        self.file = state_dir / "keeplookingup.json"
        self.site, self.horizon_alt, self.plan, self.comets, self.passes = site, horizon_alt, plan, comets, passes
        self.fetch, self.clock = fetch or self._fetch, clock
        self.cache: dict = {}
        self._next: dict[str, float] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._tonight: tuple[float, dict] | None = None
        try:
            self.cache = json.loads(self.file.read_text())
        except (OSError, ValueError):
            self.cache = {}
        self.history_file = state_dir / "keeplookingup-history.json"
        self.pack = Path(__file__).parent / "data" / "klu-voice"   # the update's voice pack (and its highlights)
        try:
            self._history = [h for h in json.loads(self.history_file.read_text()) if isinstance(h, dict)]
        except (OSError, ValueError, TypeError):
            self._history = []

    @staticmethod
    def _fetch(url: str, timeout: float = 25.0) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https URLs
            data = r.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("feed too large")
        return data

    # ------------------------------------------------------------- feeds
    def refresh(self, force: bool = False) -> None:
        """Fetch what is due; keep the last good copy of anything that fails."""
        now = time.time()
        for key, url in FEEDS.items():
            if not force and now < self._next.get(key, 0) and key in self.cache:
                continue
            try:
                data = self.fetch(url)
                if key == "kp":
                    rows = json.loads(data)
                    val = [{"utc": r["time_tag"] + "Z", "kp": float(r["kp"]), "kind": r.get("observed")}
                           for r in rows if isinstance(r, dict) and r.get("kp") is not None]
                elif key == "ssn":
                    rows = [r for r in json.loads(data) if isinstance(r, dict) and r.get("swpc_ssn") is not None]
                    val = {"date": rows[-1]["Obsdate"][:10], "ssn": int(rows[-1]["swpc_ssn"])} if rows else {}
                elif key == "apod":
                    val = parse_apod(data)
                else:
                    val = parse_rss(data, {"nasa": "NASA", "esa": "ESA"}[key])
                with self._lock:
                    self.cache[key] = {"at": now, "value": val}
                self._next[key] = now + REFRESH_S
            except Exception as exc:  # noqa: BLE001 - no internet in the field: the last copy stays
                log.info("Keep Looking Up: %s feed: %s", key, exc)
                self._next[key] = now + RETRY_S
                with self._lock:
                    self.cache.setdefault(key, {"at": 0, "value": None})["error"] = str(exc)[:200]
        try:
            self.file.write_text(json.dumps(self.cache))
        except OSError as exc:
            log.warning("Keep Looking Up: could not keep the feeds: %s", exc)

    def start(self) -> KeepLookingUp:
        def loop() -> None:
            self._stop.wait(30)   # let the rest of AstroCave come up first
            while not self._stop.is_set():
                self.refresh()
                self._stop.wait(300)
        threading.Thread(target=loop, name="keep-looking-up", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------- tonight, from here
    def _dark_window(self, now: datetime, lat: float, lon: float) -> tuple[datetime, datetime]:
        """Tonight's dark hours (Sun below -12 deg): from now if it is already dark, else from dusk; to dawn."""
        def sun_alt(t: datetime) -> float:
            sra, sdec = astro.sun_radec(t)
            return astro.altaz(astro.hour_angle(t, lon, sra), sdec, lat)[0]
        t, end = now, now + timedelta(hours=24)
        while t < end and sun_alt(t) > -12:
            t += timedelta(minutes=10)
        start = t
        while t < end and sun_alt(t) <= -12:
            t += timedelta(minutes=10)
        return start, t

    def _clear_of_trees(self, ra: float, dec: float, a: datetime, b: datetime, lat: float, lon: float,
                        j2000: bool = True) -> dict | None:
        """When an object is above the local horizon (trees, buildings) between a and b: first time, highest point."""
        best, first, t = None, None, a
        while t <= b:
            alt, az = (astro.altaz_j2000(ra, dec, t, lat, lon) if j2000
                       else astro.altaz(astro.hour_angle(t, lon, ra), dec, lat))
            line = max(self.horizon_alt(az), 0.0)
            if alt > line + 1.0:
                first = first or t
                if best is None or alt > best[0]:
                    best = (alt, az, t)
            t += timedelta(minutes=10)
        if best is None:
            return None
        return {"from_utc": _utc(first), "best_utc": _utc(best[2]), "best_alt": round(best[0]), "best_az": round(best[1])}

    def tonight(self) -> dict:
        """The night's sky from this site (worked out at most every 10 minutes). Each item: kind, name, title, note,
        and when it is above the local horizon (from_utc, best_utc, best_alt, best_az); times are UTC, the page shows
        them in local time."""
        if self._tonight and time.monotonic() - self._tonight[0] < 600:
            return self._tonight[1]
        now = self.clock()
        lat, lon = self.site()
        a, b = self._dark_window(now, lat, lon)
        mid = a + (b - a) / 2
        out: dict = {"dark_from_utc": _utc(a), "dark_to_utc": _utc(b), "items": []}
        items = out["items"]
        m = astro.moon(mid)
        lit = m["illumination"]
        phase = ("new" if lit < 0.03 else "full" if lit > 0.97 else ("waxing " if m["waxing"] else "waning ")
                 + ("crescent" if lit < 0.45 else "quarter" if lit < 0.55 else "gibbous"))
        moon_up = self._clear_of_trees(m["ra"], m["dec"], a, b, lat, lon, j2000=False)
        items.append({"kind": "moon", "name": "Moon", "title": f"The Moon: {phase}, {round(lit * 100)} % lit",
                      "note": "a dark sky for faint things" if lit < 0.25 else "", **(moon_up or {}), "up": bool(moon_up)})
        where = {"Moon": (m["ra"], m["dec"], False)}
        for name in PLANETS:
            ra, dec = astro.planet_radec(name, mid)
            where[name] = (ra, dec, True)
            seen = self._clear_of_trees(ra, dec, a, b, lat, lon)
            if seen and seen["best_alt"] >= 10:
                sra, sdec = astro.sun_radec(mid)
                elong = astro.separation_deg(ra, dec, sra, sdec)
                special = name == "Mercury" or elong >= OPPOSITION_DEG
                items.append({"kind": "planet", "name": name, "title": name,
                              "note": ("near opposition: its best of the year" if name != "Mercury" and special else "")
                                      + ("; " if name != "Mercury" and special and name in PLANET_SCOPE else "")
                                      + PLANET_SCOPE.get(name, ""), "special": special,
                              "elongation_deg": round(elong), **seen, "up": True})
        # close pairings, the best of a night's sky: the Moon with a planet or bright star, two planets together
        for s_name, ra, dec in BRIGHT_STARS:
            where[s_name] = (ra, dec, True)
        names = list(where)
        for i, n1 in enumerate(names):
            for n2 in names[i + 1:]:
                if n1 not in ("Moon", *PLANETS) or (n1 != "Moon" and n2 not in PLANETS):
                    continue
                r1, d1, j1 = where[n1]
                r2, d2, j2 = where[n2]
                if not j1:   # the Moon is of date, the rest J2000: near enough for "within a few degrees"
                    r2, d2 = astro.precess_from_j2000(r2, d2, mid)
                sep = astro.separation_deg(r1, d1, r2, d2)
                if sep > (6.0 if n1 == "Moon" else 3.0):
                    continue
                seen = self._clear_of_trees(r2, d2, a, b, lat, lon, j2000=j2)
                if seen and seen["best_alt"] >= 10:
                    items.append({"kind": "conjunction", "name": f"{n1}+{n2}", "members": [n1, n2],
                                  "title": f"{'The Moon' if n1 == 'Moon' else n1} and {n2} together",
                                  "note": f"{sep:.1f} deg apart", "sep_deg": round(sep, 1), **seen, "up": True})
        for name, mo, day, zhr, ra, dec in SHOWERS:
            for yr in (now.year - 1, now.year, now.year + 1):
                days = (datetime(yr, mo, day, tzinfo=timezone.utc) - now).total_seconds() / 86400
                if -SHOWER_DAYS <= days <= SHOWER_DAYS:
                    rad = self._clear_of_trees(ra, dec, a, b, lat, lon)
                    when = ("peaks tonight" if abs(days) < 1 else f"peaks in {round(days)} days" if days > 0
                            else f"peaked {round(-days)} days ago")
                    items.append({"kind": "meteors", "name": name, "title": f"The {name}", "peak_days": round(days, 1),
                                  "note": f"{when}, up to {zhr} meteors an hour at best"
                                          + ("" if rad else "; the radiant stays behind your trees"),
                                  "radiant": [ra, dec], **(rad or {}), "up": bool(rad)})
        if self.comets is not None:
            try:
                for c in self.comets.visible(a, mag_limit=10.0)[:5]:
                    seen = self._clear_of_trees(c["ra"], c["dec"], a, b, lat, lon)
                    if seen:
                        items.append({"kind": "comet", "name": c["name"], "id": c["id"], "title": c["name"],
                                      "note": f"magnitude {c['mag']}" + (", binoculars" if c["mag"] <= 7 else ""),
                                      "mag": c["mag"], **seen, "up": True, "alert": c["mag"] is not None and c["mag"] <= 6})
            except Exception as exc:  # noqa: BLE001 - no comet list yet
                log.info("Keep Looking Up: comets: %s", exc)
        if self.passes is not None:
            try:
                for p in [p for p in self.passes() if p.get("above_horizon") and p["max_alt"] >= 30][:3]:
                    items.append({"kind": "satellite", "name": p["name"], "title": p["name"],
                                  "note": f"{p['minutes']} min across the sky", "from_utc": p["start_utc"],
                                  "best_utc": p["max_utc"], "best_alt": round(p["max_alt"]), "best_az": round(p["max_az"]),
                                  "up": True})
            except Exception as exc:  # noqa: BLE001 - no mount or satellite data
                log.info("Keep Looking Up: satellites: %s", exc)
        if self.plan is not None:
            try:
                pl = self.plan()
                out["forecast"] = {k: pl.get(k) for k in ("verdict", "forecast", "mean_cloud_pct") if k in pl}
            except Exception as exc:  # noqa: BLE001 - no forecast
                log.info("Keep Looking Up: night plan: %s", exc)
        self._tonight = (time.monotonic(), out)
        return out

    # ------------------------------------------------------------- the Easter egg
    def egg(self, pick: str) -> dict | None:
        """Is what was just picked on the sky map something the show would have covered tonight? A planet, the Moon
        or a close pairing of them, a meteor shower's radiant near its peak, a bright comet, or one of the naked-eye
        showpieces, and above the local horizon in tonight's dark hours. The page shows it at most once a day."""
        pick = pick.strip()
        low = pick.lower()
        items = [i for i in self.tonight()["items"] if i.get("up")]
        name = None
        if low == "moon":
            name = "Moon"
        elif low.startswith("planet:"):
            name = pick.split(":", 1)[1]
        elif low.startswith("comet:"):
            hit = next((i for i in items if i["kind"] == "comet" and i.get("id") == pick
                        and i.get("mag") is not None and i["mag"] <= EGG_COMET_MAG), None)
            return self._card(hit) if hit else None
        elif low.startswith("star:"):
            name = pick.split(":", 3)[-1].split(" · ")[0].strip()
        else:
            name = pick
        if name in ("Moon", *PLANETS):   # a pairing, or Mercury, or a planet at its best: not just any night's Moon
            hit = next((i for i in items if i["kind"] == "conjunction" and name in i["members"]), None) \
                or next((i for i in items if i["kind"] == "planet" and i["name"] == name and i.get("special")), None)
            return self._card(hit) if hit else None
        hit = next((i for i in items if i["kind"] == "conjunction" and name in i["members"]), None)
        if hit:
            return self._card(hit)
        sp = SHOWPIECES.get(name.upper().replace(" ", "")) or SHOWPIECES.get(name)
        if sp is None:
            return None
        if sp.get("radiant_of"):   # a meteor shower's radiant star, near its peak
            hit = next((i for i in items if i["kind"] == "meteors" and i["name"] == sp["radiant_of"]
                        and i.get("peak_days") is not None and abs(i["peak_days"]) <= EGG_SHOWER_DAYS), None)
            if hit:
                return self._card(hit)
        now = self.clock()
        lat, lon = self.site()
        a, b = self._dark_window(now, lat, lon)
        seen = self._clear_of_trees(sp["ra"], sp["dec"], a, b, lat, lon)
        best = datetime.fromisoformat(seen["best_utc"].replace("Z", "+00:00")) if seen else None
        if not seen or seen["best_alt"] < 25 or not 1800 <= (best - a).total_seconds() <= SEASON_H * 3600:
            return None   # not up, or out of season: already sinking at dusk, or only best in the small hours
        return self._card({"kind": "showpiece", "name": sp["name"], "title": sp["name"], "note": sp["note"], **seen})

    def cards_ahead(self, days: int, first: date | None = None) -> list[tuple[date, dict]]:
        """Every surprise the sky map could show on each of the next nights (at 9 pm local), for recording ahead."""
        first = first or self.clock().astimezone().date()
        firsts = {id(v): k for k, v in reversed(list(SHOWPIECES.items()))}   # one name per showpiece
        out: list[tuple[date, dict]] = []
        for n in range(days):
            d = first + timedelta(days=n)
            at = datetime(d.year, d.month, d.day, 21, 0).astimezone()
            night = KeepLookingUp(self.file.parent, self.site, self.horizon_alt, comets=self.comets,
                                  fetch=lambda url: b"", clock=lambda at=at: at)
            picks = ["moon", *(f"planet:{p}" for p in PLANETS), *firsts.values()]
            picks += [f"comet:{i['id']}" for i in night.tonight()["items"] if i["kind"] == "comet" and i.get("id")]
            seen: set[str] = set()
            for pick in picks:
                card = night.egg(pick)
                if card and card["title"] not in seen:
                    seen.add(card["title"])
                    out.append((d, card))
        return out

    def night_say(self, pick: str) -> list[str] | None:
        """The words for ``pick`` as recorded ahead: worked out at 9 pm of this night (after midnight: the evening
        before), like cards_ahead. Worked out at another hour (say 8 pm, a planet already clear of the trees),
        the "when" piece would differ from the one recorded ahead at 9 pm, and that piece would be missing."""
        now = self.clock().astimezone()
        d = (now - timedelta(hours=12)).date()
        key = f"{d.isoformat()}|{pick}"
        cache = getattr(self, "_night_say", None)
        if cache is None or cache[0] != d:
            cache = self._night_say = (d, {})
        if key not in cache[1]:
            at = datetime(d.year, d.month, d.day, 21, 0).astimezone()
            night = KeepLookingUp(self.file.parent, self.site, self.horizon_alt, comets=self.comets,
                                  fetch=lambda url: b"", clock=lambda at=at: at)
            card = night.egg(pick)
            cache[1][key] = spoken(card, d) if card else None
        return cache[1][key]

    # ---- the month's highlight: a featured event that came with the update (data/klu-voice/highlights.json)
    def highlights(self) -> list[dict]:
        """The featured events the update brought (the update is how a month's big event, an eclipse or a
        bright comet, becomes the surprise, with its narration recorded ahead). Each: id, from, to (dates), title, note,
        blurb, more, say (the narration's pieces). Read again when the file changes."""
        f = getattr(self, "pack", Path(__file__).parent / "data" / "klu-voice") / "highlights.json"
        try:
            mtime = f.stat().st_mtime
        except OSError:
            return []
        cached = getattr(self, "_highlights", None)
        if cached and cached[0] == mtime:
            return cached[1]
        try:
            raw = json.loads(f.read_text())
        except ValueError:
            log.warning("Keep Looking Up: %s is not valid JSON", f)
            raw = []
        good = [h for h in raw if isinstance(h, dict) and h.get("title") and h.get("from")
                and isinstance(h.get("say", []), list)]
        self._highlights = (mtime, good)
        return good

    def active_highlight(self) -> dict | None:
        """The highlight whose dates take in tonight (local dates; after midnight still the evening before)."""
        today = (self.clock().astimezone() - timedelta(hours=12)).date().isoformat()
        for h in self.highlights():
            if str(h["from"])[:10] <= today <= str(h.get("to") or h["from"])[:10]:
                card = {"kind": "highlight", "name": h.get("id", h["title"]), "title": h["title"],
                        "note": h.get("note", ""), "blurb": h.get("blurb", ""), "more": h.get("more", ""),
                        "say": [str(x) for x in h.get("say", []) if str(x).strip()], "highlight": True}
                for k in ("from_utc", "best_utc", "best_alt", "best_az"):
                    if h.get(k) is not None:
                        card[k] = h[k]
                return card
        return None

    def history(self) -> list[dict]:
        """The surprises shown so far, newest first."""
        with self._lock:
            return list(reversed(self._history))

    def remember(self, card: dict, text: str = "") -> dict:
        """Keep a surprise that was just shown (any browser): what, when, and the words spoken, to look back on or
        hear again. The same pick is kept once a day."""
        if not isinstance(card, dict) or not str(card.get("title") or "").strip():
            raise ValueError("a card with a title is needed")
        now = self.clock()
        keep = ("kind", "name", "title", "note", "blurb", "more", "from_utc", "best_utc", "best_alt", "best_az",
                "sep_deg", "members", "say")
        entry = {"utc": _utc(now), "day": now.astimezone().strftime("%Y-%m-%d"),
                 **{k: card[k] for k in keep if card.get(k) not in (None, "", [])},
                 "text": re.sub(r"\s+", " ", str(text or "")).strip()[:1800]}
        entry["title"] = str(entry["title"])[:120]
        with self._lock:
            self._history = [h for h in self._history
                             if not (h.get("day") == entry["day"] and h.get("title") == entry["title"])]
            self._history = (self._history + [entry])[-HISTORY_MAX:]
            tmp = self.history_file.with_suffix(".tmp")
            try:
                tmp.write_text(json.dumps(self._history, indent=1))
                tmp.replace(self.history_file)
            except OSError as exc:
                log.warning("could not keep the Keep Looking Up history: %s", exc)
        return entry

    @staticmethod
    def _card(item: dict) -> dict:
        blurb = BLURBS.get(item["kind"], "")
        if item["kind"] == "planet":
            blurb = PLANET_BLURBS.get(item["name"], blurb)
        more = MORE.get(item.get("name") or "", "") or MORE.get(item["kind"], "")
        return {**item, "blurb": blurb, "more": more}

    # ------------------------------------------------------------- alerts
    def alerts(self) -> list[dict]:
        """What is worth going out for: an aurora likely from here, a bright comet in the sky tonight."""
        out = []
        lat, lon = self.site()
        need = kp_for_aurora(geomagnetic_lat(lat, lon))
        kp = (self.cache.get("kp") or {}).get("value") or []
        now = self.clock()
        soon = [r for r in kp if r.get("kind") in ("predicted", "estimated")
                and now - timedelta(hours=3) <= datetime.fromisoformat(r["utc"].replace("Z", "+00:00"))
                <= now + timedelta(hours=24)]
        if soon:
            top = max(soon, key=lambda r: r["kp"])
            if top["kp"] >= need:
                out.append({"id": f"aurora:{top['utc'][:13]}", "kind": "aurora",
                            "title": f"Aurora possible: Kp {top['kp']:.1f} forecast",
                            "detail": f"Kp {top['kp']:.1f} around {top['utc']}; from here an aurora is likely low in the "
                                      f"north from about Kp {need:.1f}. Look north once it is dark.", "when_utc": top["utc"]})
        for it in self.tonight()["items"]:
            if it.get("alert"):
                out.append({"id": f"comet:{it['title']}:{now:%Y-%m-%d}", "kind": "comet",
                            "title": f"Bright comet tonight: {it['title']}", "detail": it["note"],
                            "when_utc": it.get("from_utc")})
        return out

    def status(self) -> dict:
        lat, lon = self.site()
        maglat = geomagnetic_lat(lat, lon)
        with self._lock:
            c = {k: (v or {}).get("value") for k, v in self.cache.items()}
            fetched = {k: (v or {}).get("at") for k, v in self.cache.items()}
            errors = {k: v["error"] for k, v in self.cache.items() if isinstance(v, dict) and v.get("error")}
        news = sorted((c.get("nasa") or []) + (c.get("esa") or []), key=news_time, reverse=True)
        return {"tonight": self.tonight(), "alerts": self.alerts(), "apod": c.get("apod"), "news": news[:10],
                "sun": c.get("ssn"), "aurora_kp_needed": round(kp_for_aurora(maglat), 1),
                "geomagnetic_lat": round(maglat, 1), "fetched": fetched, "errors": errors,
                "history": self.history()}


# ---------------------------------------------------------------- the narrator's voice (optional)
VOICE_CACHE = 200  # narrations kept (the same words are never paid for twice)

# How the narration is finished before it is played: the same voice made to sound like a studio read. Any voice
# goes through it, whichever voice service or trained voice made it. All end at -16 LUFS, the level
# spoken-word podcasts and streams use, so every voice and line plays equally loud.
_TAIL = "deesser=i=0.4,acompressor=threshold=0.1:ratio={r}:attack=5:release=150:makeup=2,alimiter=limit=0.9"
LOUD = "loudnorm=I=-16:TP=-1.5:LRA=11"  # used to measure only: then one exact gain (two passes)
TREATMENTS: dict[str, tuple[str, str]] = {
    "off": ("As it comes", ""),
    # a news anchor: rumble and boxiness out, presence and air up, firmly compressed
    "broadcast": ("Broadcast (news anchor)", "highpass=f=75,equalizer=f=250:t=q:w=1:g=-2,equalizer=f=3500:t=q:w=1.2:g=3,"
                  "treble=g=1.5:f=10000," + _TAIL.format(r=4)),
    # late-night radio: warm and close, softer top
    "radio": ("Radio (warm, close)", "highpass=f=60,bass=g=3:f=120,equalizer=f=2500:t=q:w=1:g=1.5,treble=g=-1:f=9000,"
              + _TAIL.format(r=3)),
    # just even and clear: a light touch
    "clear": ("Clear (light touch)", "highpass=f=70,deesser=i=0.3,acompressor=threshold=0.15:ratio=2:attack=10:release=200"),
}


def join_mp3(clips: list[bytes], gap_s: float = 0.35, ffmpeg: str = "ffmpeg") -> bytes:
    """Clips joined into one MP3 with a short pause between them (ffmpeg); without ffmpeg, the frames end to end."""
    import subprocess
    import tempfile
    if len(clips) == 1:
        return clips[0]
    with tempfile.TemporaryDirectory() as tmp:
        ins: list[str] = []
        for i, c in enumerate(clips):
            (Path(tmp) / f"{i}.mp3").write_bytes(c)
            ins += ["-i", str(Path(tmp) / f"{i}.mp3")]
        chain = "".join(f"[{i}:a]aresample=44100,apad=pad_dur={gap_s if i < len(clips) - 1 else 0}[a{i}];"
                        for i in range(len(clips)))
        chain += "".join(f"[a{i}]" for i in range(len(clips))) + f"concat=n={len(clips)}:v=0:a=1[out]"
        try:
            r = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", *ins, "-filter_complex", chain,
                                "-map", "[out]", "-ac", "1", "-b:a", "128k", "-f", "mp3", "-"],
                               capture_output=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.info("joining the narration failed: %s", exc)
            return b"".join(clips)
        if r.returncode != 0 or not r.stdout:
            log.info("joining the narration failed: %s", r.stderr.decode(errors="replace")[:200])
            return b"".join(clips)
        return r.stdout


def treat(audio: bytes, preset: str, ffmpeg: str = "ffmpeg") -> bytes:
    """The narration finished with ``preset`` (MP3 in, MP3 out). As it came if the preset is "off" or unknown, or
    ffmpeg is missing or fails: a narration is never lost over its polish."""
    chain = TREATMENTS.get(preset, ("", ""))[1]
    if not chain or not audio:
        return audio
    import subprocess
    try:
        # pass 1: how loud the finished voice is (a one-pass loudnorm misses by 3 dB on a short line)
        m = subprocess.run([ffmpeg, "-hide_banner", "-i", "pipe:0", "-af", f"{chain},{LOUD}:print_format=json",
                            "-f", "null", "-"], input=audio, capture_output=True, timeout=60, check=False)  # noqa: S603
        js = m.stderr.decode(errors="replace")
        got = json.loads(js[js.rindex("{"):js.rindex("}") + 1])
        # pass 2: one gain to -16 LUFS, a limiter catching the peaks it raises (loudnorm's own "linear" mode gives
        # up and falls back to riding the level whenever the gain would lift a peak past -1.5 dB)
        gain = max(-20.0, min(20.0, -16.0 - float(got["input_i"])))
        loud = f"volume={gain:.2f}dB,alimiter=limit=0.84:level=false"
        r = subprocess.run([ffmpeg, "-v", "error", "-i", "pipe:0", "-af", f"{chain},{loud}", "-ar", "44100",
                            "-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3", "pipe:1"], input=audio,
                           capture_output=True, timeout=60, check=False)  # noqa: S603 - fixed arguments
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        log.info("narration treatment %s: %s", preset, exc)
        return audio
    if r.returncode or len(r.stdout) < 1000:
        log.info("narration treatment %s failed: %s", preset, r.stderr.decode(errors="replace")[:200])
        return audio
    return r.stdout


class Narrator:
    """Plays the Easter egg's narration from pieces recorded ahead. No voice service on the Pi (no key, no
    calls): the pieces are made on another computer and come
    with each AstroCave update as a voice pack (data/klu-voice: manifest.json and one MP3 per piece); pieces sent to
    the Pi (PUT /api/klu/parts) are kept beside them. A narration with a piece missing is spoken by the browser."""

    def __init__(self, state_dir: Path, pack_dir: Path | None = None) -> None:
        self.dir = state_dir / "klu-voice"
        self.parts = self.dir / "parts"   # pieces sent to this Pi (kept, never trimmed)
        self.pack = Path(pack_dir) if pack_dir is not None else Path(__file__).parent / "data" / "klu-voice"
        self.ahead: dict = {"state": "idle"}
        self.file = state_dir / "klu-voice.json"
        self.settings = {"voice": "", "model": "", "treatment": "broadcast"}
        self.error = ""
        try:
            saved = json.loads(self.file.read_text())
            self.settings["treatment"] = saved.get("treatment", "broadcast")
        except (OSError, ValueError):
            pass
        # a voice service key from an older version: the Pi no longer uses one, so it does not keep one either
        (state_dir / "klu-voice.key").unlink(missing_ok=True)
        self.manifest: dict = {}
        try:
            self.manifest = json.loads((self.pack / "manifest.json").read_text())
        except (OSError, ValueError):
            pass

    def identity(self) -> tuple[str, str]:
        """The voice and model the pieces are named for: the voice pack's, else what was set (pieces sent in)."""
        if self.manifest.get("voice"):
            return str(self.manifest["voice"]), str(self.manifest.get("model", ""))
        return self.settings["voice"], self.settings["model"]

    def configure(self, voice: str | None = None, model: str | None = None, treatment: str | None = None) -> dict:
        """The finish; and, without a voice pack, which voice pieces sent to this Pi are named for."""
        if voice is not None:
            self.settings["voice"] = voice.strip()[:80]
        if model is not None:
            self.settings["model"] = model.strip()[:60]
        if treatment is not None:
            if treatment not in TREATMENTS:
                raise ValueError(f"treatment: one of {', '.join(TREATMENTS)}")
            self.settings["treatment"] = treatment
        self.file.write_text(json.dumps(self.settings))
        return self.status()

    def say(self, text: str) -> bytes | None:
        """Free text has no pieces recorded ahead: the page speaks it with the browser's voice."""
        return None

    def _hash(self, text: str) -> str:
        import hashlib
        voice, model = self.identity()
        return hashlib.sha256(f"{voice}|{model}|{text}".encode()).hexdigest()[:24]

    def _part(self, text: str) -> bytes | None:
        """One piece, from the voice pack or the pieces sent to this Pi; None if it was never recorded."""
        name = f"{self._hash(text)}.mp3"
        for d in (self.pack, self.parts):
            f = d / name
            if f.is_file():
                return f.read_bytes()
        return None

    def _have(self, text: str) -> bool:
        name = f"{self._hash(text)}.mp3"
        return (self.pack / name).is_file() or (self.parts / name).is_file()

    def say_parts(self, parts: list[str]) -> bytes | None:
        """A narration from its pieces, joined with short pauses and finished; None with a piece missing (the page
        then uses its own voice)."""
        parts = [re.sub(r"\s+", " ", str(p)).strip()[:3000] for p in parts if str(p).strip()][:8]   # longer talks
        if not parts:
            return None
        raws = [self._part(p) for p in parts]
        if any(r is None for r in raws):
            missing = sum(r is None for r in raws)
            self.error = f"{missing} of {len(raws)} pieces not recorded yet: the browser speaks this one"
            return None
        self.error = ""
        h = self._hash("\x1f".join(parts))
        f = self.dir / f"{h}.mp3"
        if not f.exists():
            self.dir.mkdir(parents=True, exist_ok=True)
            f.write_bytes(join_mp3(raws))
            old = sorted(self.dir.glob("*.mp3"), key=lambda p: p.stat().st_mtime)[:-2 * VOICE_CACHE]
            for p in old:
                p.unlink(missing_ok=True)
        return self._finished(h, f.read_bytes())

    def pieces(self, cards: list[tuple[date, dict]], extra: list[str] = ()) -> list[dict]:
        """Every piece the given nights' surprises need (and ``extra``: the highlights' own lines), with the file it is
        kept in (for this voice and model) and whether it is here: what the recording computer makes and the next update brings."""
        texts = {p for d, c in cards for p in spoken(c, d)} | {re.sub(r"\s+", " ", t).strip() for t in extra if t.strip()}
        return [{"text": p, "name": f"{self._hash(p)}.mp3", "have": self._have(p)} for p in sorted(texts)]

    def keep_part(self, name: str, audio: bytes, wanted: set[str]) -> None:
        """A piece recorded elsewhere, kept as ``name`` (one of ``wanted``: the names the last listing gave)."""
        if name not in wanted or not re.fullmatch(r"[0-9a-f]{24}\.mp3", name):
            raise ValueError("not one of the pieces asked for: list them again (GET /api/klu/pieces)")
        if not 1000 <= len(audio) <= PART_MAX:
            raise ValueError(f"a piece is 1 kB to {PART_MAX // 1_000_000} MB of MP3")
        if not (audio[:3] == b"ID3" or (audio[0] == 0xFF and audio[1] & 0xE0 == 0xE0)):
            raise ValueError("not an MP3 file")
        self.parts.mkdir(parents=True, exist_ok=True)
        tmp = self.parts / (name + ".tmp")
        tmp.write_bytes(audio)
        os.replace(tmp, self.parts / name)

    def prerecord(self, cards: list[tuple[date, dict]], dry_run: bool = True) -> dict:
        """Count the pieces the given nights need and how many this Pi has (recording is done on another computer and
        comes with updates). Runs in the caller's thread; the result in self.ahead."""
        pieces = sorted({p for d, c in cards for p in spoken(c, d)})
        missing = [p for p in pieces if not self._have(p)]
        nights = sorted({d for d, _ in cards})
        self.ahead = {"state": "counted", "nights": len(nights),
                      "first": nights[0].isoformat() if nights else "", "last": nights[-1].isoformat() if nights else "",
                      "surprises": len(cards), "pieces": len(pieces), "missing": len(missing),
                      "characters": sum(len(p) for p in missing), "done": 0, "error": "", "voice": self.identity()[0]}
        if not dry_run:
            self.ahead["error"] = "recording is done on another computer; the pieces come with updates"
        return dict(self.ahead)

    def _finished(self, h: str, audio: bytes) -> bytes:
        """The narration with the chosen treatment, kept beside the raw one."""
        preset = self.settings.get("treatment", "broadcast")
        if preset == "off" or preset not in TREATMENTS:
            return audio
        f = self.dir / f"{h}.{preset}.mp3"
        if f.exists():
            return f.read_bytes()
        out = treat(audio, preset)
        if out is not audio:
            f.write_bytes(out)
        return out

    def status(self) -> dict:
        voice, model = self.identity()
        m = self.manifest
        sent = len(list(self.parts.glob("*.mp3"))) if self.parts.is_dir() else 0
        return {"voice": voice, "model": model, "error": self.error,
                "pack": {"pieces": m.get("pieces"), "through": m.get("through"), "made": m.get("made"),
                         "source": m.get("source")} if m else None,
                "sent_pieces": sent, "treatment": self.settings.get("treatment", "broadcast"),
                "treatments": [{"id": k, "name": v[0]} for k, v in TREATMENTS.items()]}

