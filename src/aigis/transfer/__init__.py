"""Local research model for affinity and inhibition rankings."""

from .predictor import TransferPredictor
from .resources import install_model, verify_model

__all__ = ["TransferPredictor", "install_model", "verify_model"]
