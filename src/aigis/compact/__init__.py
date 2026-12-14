"""Optional compact target prediction with version-pinned external resources."""

from .predictor import CompactPredictor
from .resources import install_model, verify_model

__all__ = ["CompactPredictor", "install_model", "verify_model"]
