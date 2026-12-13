"""Render a PHD2 settings file ("PHD Config 1") for `phd2 -l FILE`.

Format and keys verified against PHD2 v2.6.14 (phdconfig.cpp RestoreAll/LoadVal, cam_indi.cpp,
scope_indi.cpp, gear_dialog.cpp, phdupdate.cpp): one "key<TAB>type<TAB>value" line per entry,
type = wxConfigBase::EntryType (1 string, 2 bool, 3 int, 4 float). RestoreAll replaces the whole
config, so this is only applied on first install or an explicit profile reset.
"""

from __future__ import annotations

import math

from .config import GuideCfg

CONFIG_VERSION = 2001   # PhdConfig::CURRENT_CONFIG_VERSION; non-zero also suppresses the first-run wizard
GEAR_ID, SIM_ID, INDI_SIM_ID = 1, 2, 3
PROFILES = {"gear": GEAR_ID, "simulator": SIM_ID, "indi-simulator": INDI_SIM_ID}
INDI_SIM_PORT = 7625    # selftest runs its own indiserver with INDI's guide camera + telescope simulators
# PHD2's simulator renders every star from one fixed 5x5 kernel (gear_simulator.cpp render_star), whatever the
# optics or seeing; its HFD comes out right around PHD2's default minimum of 1.5 px, so about half the frames
# were dropped as "Star lost - low HFD" on a Pi. Lower the minimum for the simulator profile only.
SIM_MIN_HFD_PX = 1.0


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n")


def calibration_step_ms(focal_length_mm: float, pixel_size_um: float, guide_rate: float = 0.5, binning: int = 1,
                        steps: int = 12, distance_px: int = 25, dec_deg: float = 0.0) -> int:
    """PHD2's calibration step size (ms), as its own calculator works it out.

    From PHD2's CalstepDialog::GetCalibrationStepSize (calstep_dialog.cpp, Copyright (c) 2013 Bruce
    Waddington, BSD licence): move the star ``distance_px`` in about ``steps`` pulses per direction, longer
    pulses away from the equator (at most enough for 6 steps), rounded up to 50 ms. PHD2's default of 750 ms
    suits long focal lengths; a 120 mm guide scope then needs ~29 steps a direction and calibrates slowly.
    """
    scale = 206.264806 * pixel_size_um * binning / focal_length_mm          # arcsec per pixel
    total_s = distance_px * scale / (15.0 * guide_rate)                      # 15 arcsec/s = sidereal rate
    pulse = total_s / steps * 1000.0
    max_pulse = total_s / 6 * 1000.0                                         # PHD2's MIN_STEPS
    pulse = min(max_pulse, pulse / math.cos(math.radians(min(abs(dec_deg), 60.0))))
    return int(math.ceil(pulse / 50.0) * 50)


def _line(key: str, value: object) -> str:
    if isinstance(value, bool):
        return f"{key}\t2\t{int(value)}"
    if isinstance(value, int):
        return f"{key}\t3\t{value}"
    if isinstance(value, float):
        return f"{key}\t4\t{value:g}"
    return f"{key}\t1\t{_esc(str(value))}"


def render(g: GuideCfg, current: str = "gear") -> str:
    if current not in PROFILES:
        raise ValueError(f"profile must be one of {sorted(PROFILES)}")
    entries: list[tuple[str, object]] = [
        ("/ConfigVersion", CONFIG_VERSION),
        ("/currentProfile", PROFILES[current]),
        ("/ServerMode", True),          # event server on 4400 (+instance-1)
        ("/Update/enabled", False),     # no update checks / pop-ups on a headless field box
    ]
    gear = f"/profile/{GEAR_ID}"
    entries += [
        (f"{gear}/name", "ACave"),
        (f"{gear}/camera/LastMenuChoice", f"INDI Camera [{g.camera}]"),
        (f"{gear}/scope/LastMenuChoice", f"INDI Mount [{g.mount}]"),
        (f"{gear}/indi/INDIhost", g.indi_host),
        (f"{gear}/indi/INDIport", g.indi_port),
        (f"{gear}/indi/INDIcam", g.camera),
        (f"{gear}/indi/INDIcam_ccd", 0),
        (f"{gear}/indi/INDImount", g.mount),
        (f"{gear}/frame/focalLength", g.focal_length_mm),
        (f"{gear}/camera/pixelsize", float(g.pixel_size_um)),
        (f"{gear}/ExposureDurationMs", g.exposure_ms),
        (f"{gear}/guider/multistar/enabled", True),  # guide on several stars: steadier corrections
        # reuse the last calibration after PHD2 restarts (it is per mount and holds over the whole sky: PHD2
        # adjusts it for declination and pier side from the mount's position)
        (f"{gear}/AutoLoadCalibration", 1),
        # calibration pulses sized for this guide scope and guide rate (PHD2's own step calculator)
        (f"{gear}/scope/CalibrationDuration", calibration_step_ms(g.focal_length_mm, g.pixel_size_um, g.guide_rate)),
    ]
    sim = f"/profile/{SIM_ID}"
    entries += [
        (f"{sim}/name", "ACave Simulator"),
        (f"{sim}/camera/LastMenuChoice", "Simulator"),   # PHD2's built-in camera + mount simulator
        (f"{sim}/scope/LastMenuChoice", "On-camera"),
        (f"{sim}/frame/focalLength", g.focal_length_mm),
        (f"{sim}/camera/pixelsize", float(g.pixel_size_um)),
        (f"{sim}/guider/StarMinHFD", SIM_MIN_HFD_PX),
        (f"{sim}/ExposureDurationMs", 1000),
    ]
    isim = f"/profile/{INDI_SIM_ID}"
    entries += [
        (f"{isim}/name", "ACave INDI Simulator"),
        (f"{isim}/camera/LastMenuChoice", "INDI Camera [Guide Simulator]"),
        (f"{isim}/scope/LastMenuChoice", "INDI Mount [Telescope Simulator]"),
        (f"{isim}/indi/INDIhost", "localhost"),
        (f"{isim}/indi/INDIport", INDI_SIM_PORT),
        (f"{isim}/indi/INDIcam", "Guide Simulator"),
        (f"{isim}/indi/INDIcam_ccd", 0),
        (f"{isim}/indi/INDImount", "Telescope Simulator"),
        (f"{isim}/frame/focalLength", g.focal_length_mm),
        (f"{isim}/camera/pixelsize", float(g.pixel_size_um)),
        (f"{isim}/ExposureDurationMs", 1000),
    ]
    return "PHD Config 1\n" + "\n".join(_line(k, v) for k, v in entries) + "\n"
