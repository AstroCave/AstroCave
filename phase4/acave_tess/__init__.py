"""AstroCave TESS tools: transient search on TESS full-frame-image cutouts, catalogue cross-match, a vetting
ranker, and variable-star characterisation (shared with the AAVSO/VSX work).

Runs on the processing computer only (cutouts are 0.5-1 GB, the ranker needs scikit-learn), never on the rig:
the transients service (acave_transients.service) claims "tess" jobs from the rig and runs ``acave_tess.job``.
By hand: ``python3 -m acave_tess --help`` from phase4.
"""
__version__ = "0.2.0"
