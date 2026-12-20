"""Full-capacity AIGIS research extensions. Explicitly load a study to pool query predictions."""

from .diffusion import Transfer
from .predictor import HistorySeriesPredictor, SeriesPredictor

__all__ = ["HistorySeriesPredictor", "SeriesPredictor", "Transfer"]
