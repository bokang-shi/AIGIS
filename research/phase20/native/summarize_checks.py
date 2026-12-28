"""Extract public aggregate diagnostics from the two fixed private verification files."""
from pathlib import Path
import hashlib
import json
import sys

HELD = "165f8957067662aa6a32140ab74e792519d71c8d7be9cf61b5026884168611e7"
ISSUED = "b48c8a8f362eb0b561a14bc8ff2035289d045617d6c6c3df7b8003db8fc3900e"
SERVING = "0e328b16a2cb129016f629df3281fd10e62ba4f44086fd8a3e20e279ab49485d"
PROFILES = ("balanced", "recovery", "joint", "agreement", "reporting", "adaptive")


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected receipt")
    return json.loads(data)


def export(source, service):
    held = checked(source, HELD)
    live = checked(service, SERVING)
    if (held["eligible_for_validation"] or held["activity_labels"] != 0 or
            held["receipts"]["complete"]["issued"] != ISSUED):
        raise ValueError("Different historical scope")
    report = {
        "type": "Engineering diagnostics only",
        "eligible_for_validation": False,
        "historical_evidence": HELD,
        "historical_scores": ISSUED,
        "service_evidence": SERVING,
        "method": "registered_dominance",
        "historical": {},
        "service": {},
    }
    for method in ("E", "ordinal", "complete"):
        values = held["results"][method + "_versus_archive"]
        table = {}
        for name, entry in values.items():
            change = entry["differences"]["registered_dominance"]
            table[name] = {"n": entry["rows"], **change}
        report["historical"][method] = table
    for key in PROFILES:
        row = live["profiles"][key]
        if not row["alias_match"] or not row["first_match"] or row["rows"] != live["rows"]:
            raise ValueError("Inconsistent application result")
        report["service"][key] = {
            "n": live["rows"],
            "response": row["flags"],
            "applied": row["applied"],
            "relative_to_population_projection": {
                name: row["compared_to_E"][name] for name in ("heads", "sets", "rankings", "positions")
            },
        }
    report["service_seconds"] = live["seconds"]
    report["source_files"] = len(live["sources"])
    return report


if __name__ == "__main__":
    payload = export(Path(sys.argv[1]), Path(sys.argv[2]))
    with Path(sys.argv[3]).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
