"""AAVSO Extended Format, written only from reportable rows and checked line by line before it is saved.

AstroCave never submits: the user reviews the report and uploads the file in WebObs. Rules learned in use:
  - a comma inside NOTES breaks the file ("Length of names argument (15) does not match ...")
  - observations older than a year need AAVSO's permission to upload (and to edit or delete)
  - dates are the stack's exposure-weighted mid-time (frames.Night.mid_jd), JD UTC
Rules from AAVSO's file-format page (docs.aavso.org/file-formats/aavso-aid-file-format):
  - "Monochrome CMOS should use 'CCD' where as color CMOS should use 'DSLR'": the engine measures colour (Bayer)
    frames as 2x2 superpixel luminance, so its files say #OBSTYPE=DSLR
  - "For Julian Dates, specify six digits after the decimal."
"""

from __future__ import annotations

from datetime import datetime, timezone

from astropy.time import Time

OBSTYPE = "DSLR"   # colour CMOS (see the rules above)
FIELDS = "NAME,DATE,MAG,MERR,FILT,TRANS,MTYPE,CNAME,CMAG,KNAME,KMAG,AMASS,GROUP,CHART,NOTES".split(",")


class FileError(ValueError):
    pass


def header(obscode: str, software: str) -> str:
    return ("#TYPE=EXTENDED\n" f"#OBSCODE={obscode}\n" f"#SOFTWARE={software}\n" "#DELIM=,\n" "#DATE=JD\n"
            f"#OBSTYPE={OBSTYPE}\n" "#" + ",".join(FIELDS) + "\n")


def line(name: str, row: dict, check_name: str, chart: str, camera: str, n_comps: int, neighbours: list[dict],
         band: str = "L") -> str:
    """band "G": the green channel, filter TG (AAVSO's rule for colour cameras); "L": 2x2 luminance, CV."""
    if not row.get("reportable"):
        raise FileError(f"{row.get('night')}: not reportable ({'; '.join(row.get('flags', [])) or 'checks failed'})")
    if row.get("detected"):
        mag, err, pre = f"{row['mag']:.3f}", f"{row['err']:.3f}", ""
    else:
        mag, err = f"<{row['limit']:.2f}", "na"
        pre = "not detected at the catalogue position (conservative 3-sigma limit); "
    nb = "; ".join(f"{n['name'] or 'a star'} {n['sep_arcsec']} arcsec away subtracted at fixed {n['held_mag']}" for n in neighbours)
    how = ("green channel (the 2 green pixels of each 2x2 Bayer cell)" if band == "G"
           else "unfiltered (2x2 superpixel luminance)")
    note = (f"{pre}{camera} {how}; stack of {row['frames']}; JD = exposure-weighted "
            f"mid-time; PSF photometry{'; ' + nb if nb else ''}; ensemble of {n_comps} AAVSO comps")
    note = note.replace(",", ";")
    kmag = f"{row['check_mag']:.3f}" if row.get("check_mag") is not None else "na"
    return ",".join([name, f"{row['mid_jd']:.6f}", mag, err, "TG" if band == "G" else "CV", "NO", "STD", "ENSEMBLE", "na", check_name, kmag,
                     "na", "na", chart, note])


def validate(text: str, obscode: str) -> list[str]:
    """Problems with an Extended Format file (empty list = fine)."""
    probs = []
    lines = text.splitlines()
    heads = {l.split("=", 1)[0]: l.split("=", 1)[1] for l in lines if l.startswith("#") and "=" in l}
    for k, v in (("#TYPE", "EXTENDED"), ("#OBSCODE", obscode), ("#DELIM", ","), ("#DATE", "JD"), ("#OBSTYPE", OBSTYPE)):
        if heads.get(k) != v:
            probs.append(f"header {k} should be {v}")
    now_jd = Time(datetime.now(timezone.utc)).jd
    for i, l in enumerate(x for x in lines if x and not x.startswith("#")):
        f = l.split(",")
        if len(f) != 15:
            probs.append(f"line {i + 1}: {len(f)} fields, not 15 (a comma in the notes?)")
            continue
        try:
            jd = float(f[1])
            if len(f[1].split(".")[-1]) != 6:
                probs.append(f"line {i + 1}: date {f[1]} needs six digits after the decimal")
            if not 2400000 < jd < now_jd:
                probs.append(f"line {i + 1}: date {jd} is not a past JD")
        except ValueError:
            probs.append(f"line {i + 1}: date {f[1]} is not a number")
        m = f[2][1:] if f[2].startswith("<") else f[2]
        try:
            if not -2 < float(m) < 25:
                probs.append(f"line {i + 1}: magnitude {f[2]} out of range")
        except ValueError:
            probs.append(f"line {i + 1}: magnitude {f[2]} is not a number")
        if f[2].startswith("<") != (f[3] == "na"):
            probs.append(f"line {i + 1}: a limit has no error, a measurement must have one")
        if f[4] not in ("CV", "V", "B", "R", "I", "TG", "CR", "CBB"):
            probs.append(f"line {i + 1}: filter {f[4]}")
    return probs


def write(path, name: str, rows: list[dict], obscode: str, check_name: str, chart: str, camera: str,
          neighbours: list[dict], software: str, band: str = "L") -> str:
    """The file for every reportable row (the others are listed in the report, not here); validated, then saved."""
    body = [line(name, r, check_name, chart, camera, r.get("n_comps", 0), neighbours, band) for r in rows
            if r.get("reportable")]
    text = header(obscode, software) + "\n".join(body) + "\n"
    probs = validate(text, obscode)
    if probs:
        raise FileError("; ".join(probs))
    if path is not None:
        with open(path, "w") as fh:
            fh.write(text)
    return text
