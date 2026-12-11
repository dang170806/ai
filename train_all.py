"""Run the complete model training and independent test evaluation pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.train_stage1_imputer import fit_stage1
from src.train_stage2_forecast import train_stage2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--use-100k", action="store_true", help="Use 100k species training partitions")
    args = parser.parse_args()
    args.model_dir.mkdir(parents=True, exist_ok=True)
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
              "data_dir": str(args.data_dir.resolve()), "training_size": "100k" if args.use_100k else "50k"}
    print(f"[1/3] Scanning source schemas under {args.data_dir}")
    from src.data_inspector import inspect_tree
    schema = inspect_tree(args.data_dir)
    (args.model_dir / "schema_report.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"      Inspected {len(schema['files'])} CSV files; {len(schema['common_columns'])} common columns")
    print("[2/3] Training and benchmarking virtual sensing")
    fit_stage1(args.data_dir, args.model_dir, report)
    print("[3/3] Training forecast and species risk models")
    train_stage2(args.data_dir, args.model_dir, report, args.use_100k)
    out = args.model_dir / "metrics_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Finished. Models and metrics saved to {args.model_dir}")
    print(f"Metrics report: {out}")


if __name__ == "__main__":
    main()
