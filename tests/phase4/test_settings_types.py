"""Every settings save checks value types (a word once saved into on/off and number settings of four
services and crashed two more)."""
import unittest
from dataclasses import dataclass, field

import _path  # noqa: F401
from acave_api.files import merged_settings
from acave_devices.errors import ConfigError


@dataclass
class S:
    enabled: bool = True
    minutes: float = 10.0
    count: int = 3
    name: str = "x"
    groups: list[str] = field(default_factory=lambda: ["a"])
    limit: float | None = None


class Types(unittest.TestCase):
    def test_good_values_and_numeric_text(self):
        s = merged_settings(S, S(), {"enabled": False, "minutes": "12.5", "count": 4.0, "groups": ["b"], "limit": 2})
        self.assertEqual((s.enabled, s.minutes, s.count, s.groups, s.limit), (False, 12.5, 4, ["b"], 2.0))
        self.assertIsNone(merged_settings(S, S(limit=1.0), {"limit": None}).limit)

    def test_wrong_values_are_refused_not_saved(self):
        for bad in ({"enabled": "not-a-valid-value"}, {"enabled": 1}, {"minutes": "soon"}, {"minutes": True},
                    {"count": 2.5}, {"name": 5}, {"groups": "a"}, {"no_such": 1}, {"minutes": float("nan")}):
            with self.assertRaises(ConfigError, msg=bad):
                merged_settings(S, S(), bad)

    def test_every_service_uses_it(self):
        from acave_api.flip import FlipSettings
        from acave_api.guidevideo import RecordSettings
        from acave_api.parkcare import ParkCareSettings
        from acave_api.livestack import StackSettings
        for cls in (FlipSettings, RecordSettings, ParkCareSettings, StackSettings):
            first = next(iter(cls.__dataclass_fields__))
            with self.assertRaises(ConfigError, msg=cls.__name__):
                merged_settings(cls, cls(), {first: "not-a-valid-value-☃"})


if __name__ == "__main__":
    unittest.main()
