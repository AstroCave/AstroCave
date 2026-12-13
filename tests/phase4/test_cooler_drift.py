"""A lost cooler set point (warm, cooler barely working) is noticed."""
import unittest
from types import SimpleNamespace as NS

import _path  # noqa: F401
from acave_api.camera import cooler_target_lost


def p(**v):
    return NS(values=v)


class CoolerDrift(unittest.TestCase):
    def test_warm_at_low_power_is_lost(self):        # -13 C at 15 %, target -20
        self.assertTrue(cooler_target_lost(p(CCD_TEMPERATURE_VALUE=-13.0), p(COOLER_ON=True),
                                           p(CCD_COOLER_VALUE=15.0), -20.0))

    def test_cooler_off_while_wanted_is_lost(self):
        self.assertTrue(cooler_target_lost(p(CCD_TEMPERATURE_VALUE=5.0), p(COOLER_ON=False), None, -20.0))

    def test_cooling_hard_toward_target_is_fine(self):
        self.assertFalse(cooler_target_lost(p(CCD_TEMPERATURE_VALUE=2.0), p(COOLER_ON=True),
                                            p(CCD_COOLER_VALUE=100.0), -20.0))

    def test_at_target_is_fine(self):
        self.assertFalse(cooler_target_lost(p(CCD_TEMPERATURE_VALUE=-19.8), p(COOLER_ON=True),
                                            p(CCD_COOLER_VALUE=12.0), -20.0))

    def test_unknown_is_never_lost(self):
        self.assertFalse(cooler_target_lost(None, None, None, -20.0))
        self.assertFalse(cooler_target_lost(p(CCD_TEMPERATURE_VALUE=0.0), p(COOLER_ON=True), None, -20.0))
        self.assertFalse(cooler_target_lost(p(CCD_TEMPERATURE_VALUE=0.0), p(COOLER_ON=True),
                                            p(CCD_COOLER_VALUE=5.0), None))
