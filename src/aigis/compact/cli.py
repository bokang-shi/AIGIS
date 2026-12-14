"""Command line for the pretrained compact predictor."""

from .._prediction_cli import run
from . import resources
from .predictor import CompactPredictor


def main(argv=None):
    return run(argv, "compact", resources, CompactPredictor)
