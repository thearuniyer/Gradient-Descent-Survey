"""Prepare the data files for the static site in docs/.

    python build_site.py

Reads results/results.json (written by run_experiment.py), rounds every cost to 5 significant
digits (the charts cannot show more) and writes:

    docs/data/results.json   fetched by the page when it is served over http(s)
    docs/data/results.js     the same data as `window.RESULTS = ...`, so docs/index.html also
                             works when opened straight from disk
"""

import json
from pathlib import Path

SOURCE = Path("results/results.json")
TARGET_DIR = Path("docs/data")
SIGNIFICANT_DIGITS = 5


def compact(results):
    compacted = {"settings": results["settings"], "optimizers": {}}
    for name, run in results["optimizers"].items():
        compacted["optimizers"][name] = {
            "accuracy": run["accuracy"],
            "train_costs": [float(f"{cost:.{SIGNIFICANT_DIGITS}g}") for cost in run["train_costs"]],
            "validation_costs": [float(f"{cost:.{SIGNIFICANT_DIGITS}g}") for cost in run["validation_costs"]],
        }
    return compacted


def main():
    with open(SOURCE) as source_file:
        results = json.load(source_file)
    payload = json.dumps(compact(results), separators=(",", ":"))
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    (TARGET_DIR / "results.json").write_text(payload)
    (TARGET_DIR / "results.js").write_text("window.RESULTS = " + payload + ";\n")
    print(f"Wrote {TARGET_DIR}/results.json and results.js ({len(payload) / 1024:.0f} KB each)")


if __name__ == "__main__":
    main()
