"""Run two structures against a locally installed compact bundle."""

import argparse

from aigis.compact import CompactPredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", help="Installed directory or set AIGIS_COMPACT_DIR"
    )
    args = parser.parse_args()
    predictor = CompactPredictor(args.model_dir)
    queries = {
        "caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
        "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    }
    print(predictor.info["bundle"])
    for name, result in zip(queries, predictor.predict_many(queries.values(), top_k=3)):
        print(name)
        if result["same_morgan2_as_reference"]:
            print("  An identical Morgan radius-2 fingerprint occurs in the reference.")
        for target in result["targets"]:
            print(
                f"  {target['rank']:2d}  {target['symbol']:10s} "
                f"{target['accession']:10s}  {target['score']:.4f}"
            )


if __name__ == "__main__":
    main()
