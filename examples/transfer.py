"""Print two CPU rankings using an installed, separately supplied transfer archive."""

import argparse

from aigis.predictor import TargetPredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    args = parser.parse_args()
    client = TargetPredictor(transfer_dir=args.model_dir)
    molecules = ["Cn1c(=O)c2c(ncn2C)n(C)c1=O", "CC(=O)Oc1ccccc1C(=O)O"]
    for task in ("affinity", "inhibition"):
        for smiles, prediction in zip(
            molecules, client.predict_many(molecules, task=task, top_k=10), strict=True
        ):
            print(task, smiles)
            for hit in prediction["targets"]:
                active = hit["evidence"][task]["positive"]
                print(
                    hit["rank"],
                    hit["accession"],
                    hit["symbol"],
                    hit["score"],
                    active["ligands"],
                    active["closest_id"] or "-",
                )


if __name__ == "__main__":
    main()
