from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def read_csv_resilient(path: Path, **kwargs: Any) -> pd.DataFrame:
    """Use the fast parser first, then visibly skip malformed metadata rows."""
    try:
        return pd.read_csv(path, **kwargs)
    except pd.errors.ParserError as exc:
        fallback = dict(kwargs)
        fallback["engine"] = "python"
        fallback["on_bad_lines"] = "warn"
        print(
            f"warning: malformed CSV detected in {path}; "
            f"retrying with Python parser: {exc}",
            flush=True,
        )
        return pd.read_csv(path, **fallback)
