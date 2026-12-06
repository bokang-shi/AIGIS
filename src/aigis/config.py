"""Explicit chemical components and backwards-compatible named research presets."""
from dataclasses import asdict, dataclass
from importlib.resources import files
import hashlib
import json
from pathlib import Path

PRESETS = ("aigis_default", "maccs_anchor", "moltar_pred_2025",
           "moltarpred_2025", "moltarpred_refined", "moltarpred_max")
RECOMMENDED_PRESET = "moltarpred_refined"

@dataclass(frozen=True)
class ChemicalConfig:
    name: str = "aigis_default"
    fingerprint: str = "morgan"
    radius: int = 3
    fingerprint_bits: int = 2048
    bond_types: bool = True
    chirality: bool = False
    similarity: str = "dice"
    ligand_k: int = 500
    scoring: str = "maximum"
    retrieval_policy: str = "fixed_k"
    similarity_threshold: float | None = None
    association_weighting: str = "binary"
    score_normalization: str = "none"

    def __post_init__(self):
        if self.fingerprint not in ("morgan", "maccs"):
            raise ValueError("fingerprint must be morgan or maccs")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a nonempty configuration label")
        if self.similarity not in ("dice", "tanimoto"):
            raise ValueError("similarity must be dice or tanimoto")
        if self.scoring not in ("maximum", "count", "sum", "mean", "id_order"):
            raise ValueError("scoring must be maximum, count, sum, mean or id_order")
        if type(self.ligand_k) is not int or self.ligand_k < 1:
            raise ValueError("ligand_k must be a positive integer; final target K is separate")
        if type(self.radius) is not int or self.radius < 0:
            raise ValueError("radius must be a nonnegative integer")
        if type(self.fingerprint_bits) is not int or self.fingerprint_bits < 1:
            raise ValueError("fingerprint_bits must be positive")
        if self.fingerprint == "maccs" and self.fingerprint_bits != 167:
            raise ValueError("MACCS uses its original 167-bit definition")
        if type(self.chirality) is not bool or type(self.bond_types) is not bool:
            raise ValueError("chirality and bond_types must be booleans")
        if self.fingerprint == "maccs" and (self.radius != 0 or self.chirality or not self.bond_types):
            raise ValueError("MACCS requires radius=0, chirality=False and bond_types=True; Morgan switches do not apply")
        if self.retrieval_policy != "fixed_k":
            raise ValueError("Only fixed_k retrieval is implemented; adaptive/threshold policies remain research-only")
        if self.similarity_threshold is not None:
            raise ValueError("fixed_k does not use similarity_threshold; unsupported thresholds are not ignored")
        if self.association_weighting != "binary":
            raise ValueError("Only binary association_weighting is implemented")
        if self.score_normalization not in ("none", "divide_by_retrieved"):
            raise ValueError("score_normalization must be none or divide_by_retrieved")
        if self.score_normalization != "none" and self.scoring not in ("count", "sum"):
            raise ValueError("divide_by_retrieved is supported for count and sum only")
        if self.scoring == "id_order" and (self.fingerprint != "maccs" or self.similarity != "dice"):
            raise ValueError("id_order is the validated MACCS/Dice historical prediction-logic control")

    def to_dict(self):
        return asdict(self)

    @property
    def fingerprint_spec(self):
        if self.fingerprint == "maccs":
            return {"fingerprint": "maccs", "bits": 167}
        return {"fingerprint": "morgan", "radius": self.radius, "bits": self.fingerprint_bits,
                "bond_types": self.bond_types, "chirality": self.chirality}

    @property
    def fingerprint_key(self):
        return hashlib.sha256(json.dumps(self.fingerprint_spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def load_configuration(value="aigis_default"):
    if isinstance(value, ChemicalConfig):
        return value
    if isinstance(value, dict):
        try:
            return ChemicalConfig(**value)
        except TypeError as error:
            raise ValueError("Unknown or invalid chemical configuration fields") from error
    if isinstance(value, str) and value in PRESETS:
        return ChemicalConfig(**json.loads(files("aigis").joinpath("configs", value + ".json").read_text()))
    if not isinstance(value, (str, Path)):
        raise ValueError("configuration must be a preset, JSON path, dictionary or ChemicalConfig")
    path = Path(value)
    if not path.is_file():
        raise ValueError("Unknown preset or configuration file: " + str(value))
    return load_configuration(json.loads(path.read_text(encoding="utf-8")))
