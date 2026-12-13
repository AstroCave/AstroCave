"""spectrakit: Star Analyser (transmission grating) spectroscopy as a module any observatory program can use.

Host-free: frames and numbers in, decisions and spectra out; it never talks to a camera, mount or filter wheel.
AstroCave is its first host. See README.md for the host interface and the command line (for programs in other
languages, such as a plugin for another capture program).

    engine     find, extract, stack and calibrate spectra (from an earlier SA200 spectrum workbench)
    capture    test-frame decisions: where the star is, the exposure, where it should go, sky <-> pixel
    host       the whole procedure for one target, against a small host interface
    reference  a bright A-type reference star for the night
"""
__version__ = "0.1.0"
