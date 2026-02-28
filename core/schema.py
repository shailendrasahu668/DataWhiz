import pandas as pd
from typing import Dict, Any
from .utils import hash_dict


def profile_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate a lightweight but SEMANTICALLY RICH profile of a DataFrame:
    - Column names, dtypes, null percentages
    - Sample categorical values (max 5) for object / low-cardinality columns
    - Min/max for numeric and datetime columns
    - Row/column counts
    - Schema signature (hash for schema + row count)
    """

    cols = []

    for c in df.columns:
        s = df[c]
        entry = {
            "name": str(c),
            "dtype": str(s.dtype),
            "null_pct": float(s.isna().mean()) if len(s) else 0.0,
        }

        # -------------------------------
        # 🔢 NUMERIC COLUMNS
        # -------------------------------
        if pd.api.types.is_numeric_dtype(s):
            entry["min"] = float(s.min()) if s.notna().any() else None
            entry["max"] = float(s.max()) if s.notna().any() else None

        # -------------------------------
        # 🕒 DATETIME COLUMNS
        # -------------------------------
        elif pd.api.types.is_datetime64_any_dtype(s):
            entry["min"] = str(s.min()) if s.notna().any() else None
            entry["max"] = str(s.max()) if s.notna().any() else None

        # -------------------------------
        # 🏷️ CATEGORICAL / OBJECT COLUMNS
        # -------------------------------
        else:
            # Only sample small number of values (SAFE for LLM)
            uniques = (
                s.dropna()
                .astype(str)
                .unique()[:5]
            )

            if len(uniques) > 0:
                entry["examples"] = uniques.tolist()

        cols.append(entry)

    prof = {
        "columns": cols,
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
    }

    # 🔐 schema signature ensures quick cache / identity checks
    prof["schema_signature"] = hash_dict({
        "cols": [
            (c["name"], c["dtype"])
            for c in cols
        ],
        "n_rows": prof["n_rows"],
    })

    return prof
