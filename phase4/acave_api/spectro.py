"""Star Analyser spectra: the engine now lives in the stand-alone ``spectrakit`` package, a pluggable
module that other capture apps can use too. This name stays so AstroCave's own code and older
imports keep working."""
from spectrakit import engine as _engine
from spectrakit.engine import *  # noqa: F401,F403

globals().update({k: v for k, v in vars(_engine).items() if not k.startswith("__")})
