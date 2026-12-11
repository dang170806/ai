"""Build reproducible assessment/evaluation reports from the bundled DSS data."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from aquawatch.core.db import MarineDB, default_data_dir
from train.evaluate import build_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--db", type=Path)
    args = parser.parse_args()
    db_path = args.db or args.data_dir / "vibe_pack" / "marine_dss.db"
    MarineDB(db_path)  # fail early with a clear path error
    print(f"[1/3] Read vetted criteria and station priors from {db_path.name}")
    report = build_report(args.data_dir, db_path)
    print("[2/3] Reconstructed expert scores on the independent augment test files")
    print("[3/3] Evaluated HK label agreement and next-observation persistence baselines")
    report_dir = ROOT / "reports"
    report_dir.mkdir(exist_ok=True)
    output = report_dir / "metrics.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report: {output.relative_to(ROOT)}")
    for species, result in report["rule_reconstruction"].items():
        print(f"  {species}: {result.get('rows',0):,} rows; score max error={result.get('score_max_abs_error')}; label accuracy={result.get('label_accuracy')}")
    print("No hourly/daily forecasting model was fit: the corresponding validated time series is absent.")


if __name__ == "__main__":
    main()
