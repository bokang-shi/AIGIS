"""Extracted from Phase II-C prepare.py: unchanged RDKit parsing and generators."""
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

def parse_smiles(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("SMILES must be a nonempty string")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Invalid query SMILES")
    return mol

def generate_fingerprint(mol, config):
    if config.fingerprint == "maccs":
        return MACCSkeys.GenMACCSKeys(mol)
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=config.radius, fpSize=config.fingerprint_bits,
        includeChirality=config.chirality, useBondTypes=config.bond_types)
    return generator.GetFingerprint(mol)

def binary_fingerprint(fp):
    return DataStructs.BitVectToBinaryText(fp)

def reload_fingerprint(raw):
    # BitVectToBinaryText pads MACCS's 167 bits to 168. Both operands are padded alike.
    return DataStructs.CreateFromBinaryText(raw)
