"""Stable chemical API with opt-in evidence integration infrastructure."""
from .config import ChemicalConfig, load_configuration, RECOMMENDED_PRESET
from .chemistry.predictor import ChemicalPredictor, ChemicalEvidence, ProteinPrediction
from .data.reference import ReferenceData
from .data.index import ProteinIndex

__version__ = "1.0.0rc1"
__all__ = ["ChemicalPredictor", "ChemicalEvidence", "ProteinPrediction", "ChemicalConfig", "ReferenceData", "ProteinIndex", "load_configuration", "RECOMMENDED_PRESET"]
