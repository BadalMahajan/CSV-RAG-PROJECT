from pathlib import Path
import pandas as pd


def load_data(path: str) -> list[dict]:
    """
    Load a CSV or Excel file and return rows as a list of dictionaries.

    Args:
        path (str): Path to the data file (.csv or .xlsx)

    Returns:
        list[dict]: List of rows as dictionaries

    Raises:
        FileNotFoundError: If the file does not exist
        ValueError: If file format is unsupported or file is empty
    """
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if file_path.suffix.lower() == ".csv":
        df = pd.read_csv(file_path)

    elif file_path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(file_path)

    else:
        raise ValueError(
            f"Unsupported file format: {file_path.suffix}. "
            "Only .csv and .xlsx are supported."
        )

    if df.empty:
        raise ValueError("The provided file is empty.")

    return df.to_dict(orient="records")
