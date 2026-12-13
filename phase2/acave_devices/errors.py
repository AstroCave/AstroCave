"""Exceptions with CLI exit codes."""


class AcaveError(Exception):
    exit_code = 1


class ConfigError(AcaveError):
    exit_code = 2


class IndiConnectionError(AcaveError):
    """indiserver unreachable or the connection dropped."""

    exit_code = 3


class DeviceTimeout(AcaveError):
    """A device or property didn't reach the expected state in time."""

    exit_code = 4


class DeviceError(AcaveError):
    """A device reported an Alert state or is missing."""

    exit_code = 5
