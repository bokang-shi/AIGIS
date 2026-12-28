"""One standardised parent per row. Preserve stereochemistry, isotopes and charge."""
from __future__ import annotations

import json
import sys


def canonical(smiles: list[str]) -> list[str]:
    from rdkit import Chem, rdBase

    result = []
    with rdBase.BlockLogs():
        for i, text in enumerate(smiles, start=1):
            if not isinstance(text, str) or not text or "." in text or not text.isascii():
                raise ValueError(f"Expected one standardised parent in row {i}.")
            if any(not 33 <= ord(x) <= 126 for x in text):
                raise ValueError(f"Invalid SMILES field in row {i}.")
            item = Chem.MolFromSmiles(text)
            if (item is None or not item.GetNumHeavyAtoms() or len(Chem.GetMolFrags(item)) != 1
                    or any(a.GetAtomicNum() == 0 or a.GetAtomMapNum() for a in item.GetAtoms())):
                raise ValueError(f"Invalid or unsupported parent in row {i}.")
            result.append(Chem.MolToSmiles(item, canonical=True, isomericSmiles=True))
    return result


if __name__ == "__main__":
    try:
        print(json.dumps(canonical(json.load(sys.stdin))))
    except ValueError as err:
        print(str(err), file=sys.stderr)
        raise SystemExit(2)
