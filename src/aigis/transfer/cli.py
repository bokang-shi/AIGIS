"""Command line for the pretrained transfer predictor."""

from .._prediction_cli import run
from . import resources
from .predictor import TransferPredictor


def main(argv=None):
    return run(argv, "transfer", resources, TransferPredictor)
