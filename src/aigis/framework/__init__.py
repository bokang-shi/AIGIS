"""Opt-in infrastructure; importing aigis does not import ML dependencies."""
from .artifacts import Artifact, write_artifact
from .evidence import FeatureBundle, EvidenceVector
from .graphs import ProteinGraph
from .candidates import expand_candidates
from .evaluation import evaluate

__all__ = ['Artifact', 'write_artifact', 'FeatureBundle', 'EvidenceVector', 'ProteinGraph', 'expand_candidates', 'evaluate']
