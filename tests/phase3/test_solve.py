import os
import math
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from _path import PHASE3
from acave_guide.config import SolverCfg, parse
from acave_guide.errors import ConfigError, NotInstalled, SolveFailed
from acave_guide.solve import (build_command, choose_fov, header_fov, parse_ini, read_fits_header,
                               solution_from_ini, solve)


def fits_bytes(**cards) -> bytes:
    """A minimal primary header (no data) with the given keywords."""
    def card(k, v):
        val = f"'{v}'" if isinstance(v, str) else ("T" if v is True else repr(v))
        return f"{k:<8}= {val:>20} / test".ljust(80)
    lines = [card("SIMPLE", True), card("BITPIX", 16), card("NAXIS", 2)]
    lines += [card(k, v) for k, v in cards.items()] + ["END".ljust(80)]
    raw = "".join(lines).encode()
    return raw + b" " * (-len(raw) % 2880)

SOLVED_INI = textwrap.dedent("""\
    PLTSOLVD=T
    CRPIX1= 1.9205E+03
    CRPIX2= 1.0805E+03
    CRVAL1= 8.3822083333E+01
    CRVAL2=-5.3911111111E+00
    CDELT1=-1.5207E-04
    CDELT2= 1.5207E-04
    CROTA1= 2.2117E+02
    CROTA2= 2.2117E+02
    CMDLINE=astap_cli -f m42.fits
    """)

# Fake astap_cli: records its argv and writes <-o base>.ini (solved unless the image name contains "fail").
FAKE = textwrap.dedent(f"""\
    #!{sys.executable}
    import sys, pathlib
    a = sys.argv[1:]
    out = pathlib.Path(a[a.index("-o") + 1])
    pathlib.Path(out.parent / "argv.txt").write_text(" ".join(a))
    with open(pathlib.Path(img_dir := pathlib.Path(a[a.index("-d") + 1])) / "calls.txt", "a") as f:
        f.write(" ".join(a) + "\\n")
    img = a[a.index("-f") + 1]
    if "noini" in img:
        sys.exit(1)
    # "needsearch" images only solve when ASTAP is left to find the field itself (-fov 0)
    unsolved = "fail" in img or ("needsearch" in img and a[a.index("-fov") + 1] != "0.000")
    body = "PLTSOLVD=F\\nERROR=No solution found!\\n" if unsolved else {SOLVED_INI!r}
    out.with_suffix(".ini").write_text(body)
    """)


class IniTests(unittest.TestCase):
    def test_parse_solution_m42(self):
        s = solution_from_ini(SOLVED_INI).as_dict()
        self.assertEqual(s["ra_hms"], "05:35:17.30")
        self.assertEqual(s["dec_dms"], "-05:23:28.00")
        self.assertAlmostEqual(s["scale_arcsec_px"], 0.5475, places=3)
        self.assertAlmostEqual(s["rotation_deg"], 221.17, places=2)

    def test_unsolved_raises_astap_error(self):
        with self.assertRaises(SolveFailed) as cm:
            solution_from_ini("PLTSOLVD=F\nERROR=No solution found!\n")
        self.assertIn("No solution", str(cm.exception))

    def test_measured_field_height_from_reference_pixel(self):
        # CRPIX2 is the image centre: 2 x 1080.5 px x 0.547"/px = 0.329 deg (ASI585 at 1093 mm)
        self.assertAlmostEqual(solution_from_ini(SOLVED_INI).as_dict()["field_height_deg"], 0.329, places=3)

    def test_orientation_kept_from_cdelt_and_crota_or_cd(self):
        """Which way north lies in the picture, mirror included, for Sun pictures turned north up."""
        cd = solution_from_ini(SOLVED_INI).as_dict()["cd"]
        c, s = math.cos(math.radians(221.17)), math.sin(math.radians(221.17))
        for got, want in zip(cd, (-1.5207e-4 * c, -1.5207e-4 * s, -1.5207e-4 * s, 1.5207e-4 * c)):
            self.assertAlmostEqual(got, want, places=9)
        given = SOLVED_INI + "CD1_1=1.0E-04\nCD1_2=2.0E-05\nCD2_1=-2.0E-05\nCD2_2=1.0E-04\n"
        self.assertEqual(solution_from_ini(given).as_dict()["cd"], [1e-4, 2e-5, -2e-5, 1e-4])
        self.assertNotIn("cd", solution_from_ini("PLTSOLVD=T\nCRVAL1=1\nCRVAL2=2\nCDELT2=1E-4\n").as_dict())

    def test_fits_style_comment_stripped(self):
        self.assertEqual(parse_ini("CRVAL1  =   83.8 / RA of reference pixel (deg)")["CRVAL1"], "83.8")


class CommandTests(unittest.TestCase):
    def test_hinted_command_uses_hours_and_south_pole_distance(self):
        cmd = build_command(SolverCfg(), Path("x.fits"), Path("/tmp/o"), ra_deg=83.82, dec_deg=-5.39)
        self.assertEqual(cmd[cmd.index("-ra") + 1], "5.588000")
        self.assertEqual(cmd[cmd.index("-spd") + 1], "84.610000")
        self.assertEqual(cmd[cmd.index("-r") + 1], "30")
        self.assertEqual(cmd[cmd.index("-fov") + 1], "0.328")

    def test_blind_command(self):
        cmd = build_command(SolverCfg(), Path("x.fits"), Path("/tmp/o"))
        self.assertNotIn("-ra", cmd)
        self.assertEqual(cmd[cmd.index("-r") + 1], "180")


class DownsampleTests(unittest.TestCase):
    """ASTAP's own choice (-z 0) failed every bin-2 centring frame; -z 2 solved in 0.27 s."""
    def test_auto_downsample_from_the_pixel_scale(self):
        from acave_guide.solve import auto_downsample
        self.assertEqual(auto_downsample(2.594, 2088), 2)     # bin-2 centring frame, 4.47"/px
        self.assertEqual(auto_downsample(2.594, 4176), 4)     # full frame, 2.24"/px
        self.assertEqual(auto_downsample(0.33, 2048), 4)      # a long focal length: capped at 4
        self.assertEqual(auto_downsample(9.0, 1000), 1)       # wide field: no downsampling
        self.assertEqual(auto_downsample(2.594, None), 0)     # unknown: ASTAP chooses

    def test_the_command_uses_it_and_a_set_value_is_kept(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "c.fits"
            h = "".join(c.ljust(80) for c in ("SIMPLE  =                    T", "BITPIX  =                   16",
                                                "NAXIS   =                    2", "NAXIS1  =                 3120",
                                                "NAXIS2  =                 2088", "END"))
            f.write_bytes(h.encode().ljust(2880, b" "))
            cmd = build_command(SolverCfg(), f, Path("/tmp/o"), fov_deg=2.594)
            self.assertEqual(cmd[cmd.index("-z") + 1], "2")
            cfg = SolverCfg()
            cfg.downsample = 3
            cmd = build_command(cfg, f, Path("/tmp/o"), fov_deg=2.594)
            self.assertEqual(cmd[cmd.index("-z") + 1], "3")


class SetupConfigTests(unittest.TestCase):
    def test_one_scope_form_still_works_as_setup_default(self):
        s = parse({"solver": {"focal_length_mm": 400.0, "sensor_height_mm": 6.26}}).solver
        self.assertEqual(s.setup, "default")
        self.assertAlmostEqual(s.fov_deg(), 0.897, places=2)

    def test_named_setups_and_selection(self):
        s = parse({"solver": {"setup": "refractor", "setups": {
            "sct": {"focal_length_mm": 1092.8, "sensor_height_mm": 6.26},
            "refractor": {"fov_deg": 2.6}}}}).solver
        self.assertEqual(s.fov_deg(), 2.6)
        self.assertAlmostEqual(s.fov_deg("sct"), 0.328, places=2)
        with self.assertRaises(ConfigError) as cm:
            s.optics("newt")
        self.assertIn("refractor, sct", str(cm.exception))

    def test_first_setup_is_default_when_none_named(self):
        s = parse({"solver": {"setups": {"only": {"fov_deg": 1.0}}}}).solver
        self.assertEqual((s.setup, s.fov_deg()), ("only", 1.0))

    def test_setup_errors_are_specific(self):
        for bad, msg in (({"setups": {"x": {"focal_length_mm": 400.0}}}, "needs fov_deg"),
                         ({"setups": {"x": {"focal_length_mm": 0.4, "sensor_height_mm": 6.26}}}, "units"),
                         ({"setups": {"x": {"fov_deg": 1.0, "zoom": 2}}}, "solver.setups.x"),
                         ({"setup": "y", "setups": {"x": {"fov_deg": 1.0}}}, "no solver setup 'y'")):
            with self.assertRaises(ConfigError) as cm:
                parse({"solver": bad})
            self.assertIn(msg, str(cm.exception))


class HeaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, **cards) -> Path:
        p = self.d / name
        p.write_bytes(fits_bytes(**cards))
        return p

    def test_reads_cards_strings_and_comments(self):
        hdr = read_fits_header(self.write("a.fits", NAXIS2=4176, FOCALLEN=347.0, INSTRUME="ZWO ASI2600MC Pro"))
        self.assertEqual((hdr["NAXIS2"], hdr["FOCALLEN"], hdr["INSTRUME"]), ("4176", "347.0", "ZWO ASI2600MC Pro"))

    def test_not_fits(self):
        p = self.d / "a.jpg"
        p.write_bytes(b"\xff\xd8\xff\xe0 JFIF")
        self.assertIsNone(read_fits_header(p))

    def test_fov_from_focal_length_and_pixel_size(self):
        # a real solved image: 4176 px x 3.76 um at 347 mm = 2.59 deg
        fov, how = header_fov(read_fits_header(self.write("a.fits", NAXIS2=4176, FOCALLEN=347.0, XPIXSZ=3.76)))
        self.assertAlmostEqual(fov, 2.59, places=2)
        self.assertIn("FOCALLEN 347", how)

    def test_fov_from_recorded_scale(self):
        hdr = read_fits_header(self.write("a.fits", NAXIS2=4176, CDELT2=6.2132e-4))
        self.assertAlmostEqual(header_fov(hdr)[0], 2.595, places=2)

    def test_no_optics_in_header(self):
        self.assertIsNone(header_fov(read_fits_header(self.write("a.fits", NAXIS2=4176, FOCALLEN=0.0))))

    def test_precedence(self):
        s = parse({"solver": {"setup": "main", "setups": {"main": {"fov_deg": 0.33}, "wide": {"fov_deg": 2.6}}}}).solver
        img = self.write("a.fits", NAXIS2=4176, FOCALLEN=347.0, XPIXSZ=3.76)
        plain = self.write("b.fits", NAXIS2=2160)
        self.assertEqual(choose_fov(s, img, fov=1.5)[:3:2], (1.5, True))
        self.assertEqual(choose_fov(s, img, fov=0)[0], 0)
        self.assertEqual(choose_fov(s, img, setup="wide")[:3:2], (2.6, True))
        fov, src, explicit = choose_fov(s, img)
        self.assertAlmostEqual(fov, 2.59, places=2)
        self.assertEqual((src.split(" (")[0], explicit), ("image header", False))
        self.assertEqual(choose_fov(s, plain), (0.33, "setup main (default)", False))

    def test_a_handed_over_focal_length_uses_this_frames_sensor_and_is_only_a_hint(self):
        # 1092 mm (another scope) with the ASI585's 5.6 mm sensor height in the config; the frame
        # was an ASI2600 binned 2: 2088 rows x 7.52 um. The field must come from the frame, and a miss may search.
        s = parse({"solver": {"setup": "main", "setups": {"main": {"focal_length_mm": 1092.0,
                                                                     "sensor_height_mm": 5.6}}}}).solver
        img = self.write("a.fits", NAXIS2=2088, XPIXSZ=7.52)
        fov, src, explicit = choose_fov(s, img, focal_length_mm=348.0)
        self.assertAlmostEqual(fov, 2.58, places=2)                  # 15.7 mm at 348 mm, not 5.6 mm
        self.assertEqual((src, explicit), ("348 mm focal length", False))
        fov, _, _ = choose_fov(s, self.write("b.fits", NAXIS2=2088), focal_length_mm=1092.0)
        self.assertAlmostEqual(fov, 0.29, places=2)                  # no pixel size: the configured sensor


class SolveRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.fake = d / "astap_cli"
        self.fake.write_text(FAKE)
        self.fake.chmod(self.fake.stat().st_mode | stat.S_IEXEC)
        self.cfg = SolverCfg(astap=str(self.fake), database_dir=str(d))
        self.img = d / "m42.fits"
        self.img.write_bytes(b"SIMPLE  =                    T")

    def tearDown(self):
        self.tmp.cleanup()

    def test_solve_ok(self):
        self.assertAlmostEqual(solve(self.cfg, self.img, 83.8, -5.4).ra_deg, 83.822, places=3)

    def test_solve_fail_and_no_output(self):
        for name in ("fail.fits", "noini.fits"):
            img = Path(self.tmp.name) / name
            img.write_bytes(b"x")
            with self.assertRaises(SolveFailed):
                solve(self.cfg, img)

    def test_assumed_field_that_fails_is_retried_with_astap_search(self):
        img = Path(self.tmp.name) / "needsearch.fits"
        img.write_bytes(fits_bytes(NAXIS2=4176))
        sol = solve(self.cfg, img)
        self.assertEqual((sol.fov_used_deg, sol.fov_source.split(" (")[0]), (0.0, "astap search"))
        calls = (Path(self.tmp.name) / "calls.txt").read_text().splitlines()
        self.assertEqual([c.split("-fov ")[1].split()[0] for c in calls], ["0.328", "0.000"])

    def test_explicit_field_is_not_second_guessed(self):
        img = Path(self.tmp.name) / "needsearch.fits"
        img.write_bytes(fits_bytes(NAXIS2=4176))
        with self.assertRaises(SolveFailed):
            solve(self.cfg, img, fov=2.0)
        self.assertEqual(len((Path(self.tmp.name) / "calls.txt").read_text().splitlines()), 1)

    def test_header_field_is_used(self):
        img = Path(self.tmp.name) / "foreign.fits"
        img.write_bytes(fits_bytes(NAXIS2=4176, FOCALLEN=347.0, XPIXSZ=3.76))
        sol = solve(self.cfg, img)
        self.assertAlmostEqual(sol.fov_used_deg, 2.59, places=2)
        self.assertIn("image header", sol.as_dict()["fov_source"])

    def test_missing_solver(self):
        with self.assertRaises(NotInstalled):
            solve(SolverCfg(astap="/nonexistent/astap_cli"), self.img)

    def test_cli_json_output_and_exit_codes(self):
        cfgfile = Path(self.tmp.name) / "g.toml"
        cfgfile.write_text(f'[solver]\nastap = "{self.fake}"\ndatabase_dir = "{self.tmp.name}"\n')
        env = {**os.environ, "PYTHONPATH": str(PHASE3)}
        r = subprocess.run([sys.executable, "-m", "acave_guide", "solve", "--config", str(cfgfile), str(self.img),
                            "--ra", "83.8", "--dec", "-5.4"], capture_output=True, text=True, env=env, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('"solved": true', r.stdout)
        r = subprocess.run([sys.executable, "-m", "acave_guide", "solve", "--config", str(cfgfile), str(self.img),
                            "--ra", "83.8"], capture_output=True, text=True, env=env, check=False)
        self.assertEqual(r.returncode, 2)
        r = subprocess.run([sys.executable, "-m", "acave_guide", "solve", "--config", str(cfgfile), str(self.img),
                            "--fov", "2.59"], capture_output=True, text=True, env=env, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('"fov_source": "--fov"', r.stdout)
        self.assertIn("-fov 2.590", (Path(self.tmp.name) / "calls.txt").read_text().splitlines()[-1])
        r = subprocess.run([sys.executable, "-m", "acave_guide", "solve", "--config", str(cfgfile), "--list-setups"],
                           capture_output=True, text=True, env=env, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('"default": "default"', r.stdout)
        self.assertIn('"fov_deg": 0.328', r.stdout)
