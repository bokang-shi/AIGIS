"""AIGIS chemical prediction API. Biological integration is not implemented."""
from .config import ChemicalConfig, load_configuration, RECOMMENDED_PRESET
from .chemistry.predictor import ChemicalPredictor, ChemicalEvidence, ProteinPrediction
from .data.reference import ReferenceData
from .data.index import ProteinIndex

__version__ = "0.2.0"
__all__ = ["ChemicalPredictor", "ChemicalEvidence", "ProteinPrediction", "ChemicalConfig", "ReferenceData", "ProteinIndex", "load_configuration", "RECOMMENDED_PRESET"]
