"""Read-only leakage evaluation of the *saved* models (no training, no change to artifacts/).

Compares, on the same held-out test records used by scripts/train.py:
  - Stage 1 (primary result),
  - Stage 2 on all records and on shared-range records only (lab values seen with both labels),
  - a data-derived rule (diabetic-only lab value present), with value sets taken from the training split,
  - a rule + Stage 1 hybrid (single-label lab values decide, otherwise the Stage 1 probability),
  - Stage 1 updated by the shared lab values' likelihood ratios,
and records why the lab values cannot refine Stage 1 in the shared range, plus Stage 1 robustness checks.
Writes reports/leakage_evaluation.json and reports/leakage_evaluation.md. Run:
    python scripts/evaluate_leakage.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib

from diasense import config as C
from diasense import data as D
from diasense import leakage_report


def main():
    deploy = json.loads((C.ARTIFACTS / "deployment.json").read_text())
    sha = D.sha256(C.RAW_CSV)
    if sha != deploy["dataset_sha256"]:
        sys.exit(f"Dataset SHA-256 {sha} does not match the one the saved models were trained on "
                 f"({deploy['dataset_sha256']}); refusing to evaluate.")
    models = {s: joblib.load(C.ARTIFACTS / f"stage{s}_model.joblib") for s in (1, 2)}
    report = leakage_report.build_report(D.load_raw(), models, deploy, sha)
    leakage_report.write(report)
    print(leakage_report.markdown(report))


if __name__ == "__main__":
    main()
