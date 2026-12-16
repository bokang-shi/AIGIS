"""Optional offline ranking with a broader experimental reference."""

from .predictor import ExpandedPredictor
from .resources import install_model, verify_model

__all__ = ["ExpandedPredictor", "install_model", "verify_model"]
