# Compiled sgp4 for the satellite worker

Ubuntu's and Debian's `python3-sgp4` leave out the library's compiled part, so on the rigs it runs as pure Python:
a crossing check over ~16 000 satellites took over 5 minutes on a mini PC, against about 1 s compiled.

These are the official sgp4 2.27 wheels from PyPI (Brandon Rhodes, MIT licence; `LICENSE` inside each wheel),
for Python 3.11 and newer on x86_64 and aarch64. SHA-256 as published on PyPI: `SHA256SUMS`.

`phase4/setup.sh` checks the hash, unpacks the one for this machine into `/opt/acave/pylib` and makes sure it
loads compiled. Only the satellite worker (`acave_api/satworker.py`) puts that folder on its path; the rest of
AstroCave and the system keep Ubuntu's/Debian's package. Without it, the worker uses the system package (slow).
