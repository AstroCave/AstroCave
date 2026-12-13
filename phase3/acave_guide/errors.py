"""Exit codes match acave-devices: 2 config/usage, 3 not installed, 4 timeout, 5 operation failed."""


class AcaveGuideError(Exception):
    exit_code = 5


class ConfigError(AcaveGuideError):
    exit_code = 2


class NotInstalled(AcaveGuideError):
    exit_code = 3


class Timeout(AcaveGuideError):
    exit_code = 4


class Phd2Error(AcaveGuideError):
    """PHD2 refused a request or reported failure (settling, calibration, star lost)."""


class SolveFailed(AcaveGuideError):
    pass
