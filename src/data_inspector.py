"""Inspect real CSV schemas without assuming uniform column names."""
from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path
from typing import Any


def inspect_csv(path: Path, sample_size: int = 1000) -> dict[str, Any]:
    encodings = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
    last_error: Exception | None = None
    for encoding in encodings:
        try:
            with path.open("r", encoding=encoding, newline="") as stream:
                reader = csv.reader(stream)
                header = next(reader, [])
                widths: dict[int, int] = {}
                samples = []
                for i, row in enumerate(reader):
                    widths[len(row)] = widths.get(len(row), 0) + 1
                    if i < sample_size:
                        samples.append(row)
            inferred = {}
            for i, name in enumerate(header):
                values = [row[i].strip() for row in samples if i < len(row) and row[i].strip()]
                numeric = 0
                for value in values:
                    try:
                        float(value.replace(",", ""))
                        numeric += 1
                    except ValueError:
                        pass
                inferred[name] = ("empty" if not values else
                                  "numeric" if numeric == len(values) else
                                  "mixed" if numeric else "text")
            normalize = lambda value: re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii").lower()).strip()
            labels = [name for name in header if any(token in normalize(name) for token in ("label", "evaluation", "risk"))]
            return {"file": str(path), "encoding": encoding, "columns": header,
                    "column_count": len(header), "sampled_rows": len(samples),
                    "row_widths": widths, "inferred_types_sample": inferred,
                    "label_columns": labels, "sample": samples[:3]}
        except (UnicodeError, csv.Error, OSError) as exc:
            last_error = exc
    raise RuntimeError(f"Could not inspect {path}: {last_error}")


def inspect_tree(data_dir: Path, pattern: str = "*.csv") -> dict[str, Any]:
    excluded_dirs = {".venv", "venv", "node_modules", ".git", "__pycache__",
                     "aquaculture-ai-system", "site-packages"}
    files = sorted(p for p in data_dir.rglob(pattern)
                   if not any(part.lower() in excluded_dirs for part in p.relative_to(data_dir).parts[:-1]))
    reports = [inspect_csv(p) for p in files]
    sets = {r["file"]: set(r["columns"]) for r in reports}
    common = set.intersection(*sets.values()) if sets else set()
    union = set.union(*sets.values()) if sets else set()
    return {"root": str(data_dir), "files": reports,
            "common_columns": sorted(common),
            "columns_by_file": {name: sorted(cols - common) for name, cols in sets.items()},
            "all_columns": sorted(union)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = inspect_tree(args.data_dir)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
