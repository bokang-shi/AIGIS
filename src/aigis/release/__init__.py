"""AIGIS target prediction. Importing the package loads no fitted models."""
from aigis import __version__

__all__ = ["__version__", "predict"]


def __getattr__(name):
    if name == "predict":
        from .prediction import predict
        return predict
    raise AttributeError(name)
