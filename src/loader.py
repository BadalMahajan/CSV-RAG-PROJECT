"""Load the jobs file into a list of clean row dicts."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.schema import REQUIRED_COLUMNS


def load_jobs(path: str) -> list[dict[str, str]]:
    """Read a .csv / .xlsx file and return one dict per row.

    Every value is a stripped string; empty cells become "" (never NaN or None),
    so later code never prints "nan" into a chunk.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(file_path, dtype=str)
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(file_path, dtype=str)
    else:
        raise ValueError(f"Unsupported file format: {suffix}. Use .csv or .xlsx")

    if df.empty:
        raise ValueError("The provided file is empty.")

    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.fillna("").apply(lambda col: col.str.strip())
    return df.to_dict(orient="records")
