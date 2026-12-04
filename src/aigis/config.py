"""Three named baselines with explicit, validated configuration fields."""
from dataclasses import asdict, dataclass
from importlib.resources import files
import hashlib
import json
from pathlib import Path

PRESETS = ("aigis_default", "maccs_anchor", "moltar_pred_2025")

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

    def __post_init__(self):
        if self.fingerprint not in ("morgan", "maccs"):
            raise ValueError("fingerprint must be morgan or maccs")
        if self.similarity != "dice":
            raise ValueError("This consolidation implements the validated Dice configurations only")
        if self.scoring not in ("maximum", "id_order"):
            raise ValueError("scoring must be maximum or id_order")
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
        return ChemicalConfig(**value)
    if value in PRESETS:
        return ChemicalConfig(**json.loads(files("aigis").joinpath("configs", value + ".json").read_text()))
    return ChemicalConfig(**json.loads(Path(value).read_text(encoding="utf-8")))
