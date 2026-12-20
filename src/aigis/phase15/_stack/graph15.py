"""Map the shared biological evidence to the original candidate coordinates."""

from ._location import _biology, _DATA

global_to_shared = _biology.global_to_shared(_DATA)
T = int((global_to_shared >= 0).sum())


def historical(era):
    return _biology.historical(_DATA, era)


def structural():
    return _biology.structural(_DATA)


def empirical():
    return _biology.empirical(_DATA)
