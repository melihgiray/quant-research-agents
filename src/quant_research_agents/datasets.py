"""Explicit local daily-price imports. No downloads, filling, or implicit selection."""

import csv
import io
import re
from datetime import date
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import Field

from .data import data_digest
from .experiment import validate_prices
from .models import ExperimentConfig, StrictModel


class DatasetMetadata(StrictModel):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,79}$")
    source: str = Field(min_length=1, max_length=2000)
    license: str = Field(min_length=1, max_length=500)
    adjustment: Literal["raw", "split-adjusted", "total-return", "unknown"]
    synthetic: bool = Field(strict=True)
    notes: str = Field(default="", max_length=4000)


def load_price_csv(path: Path) -> pd.DataFrame:
    if path.stat().st_size > 10_000_000:
        raise ValueError("price CSV exceeds the 10 MB limit")
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8-sig"))))
    if not rows or not rows[0] or rows[0][0] != "date":
        raise ValueError("CSV must begin with date followed by asset columns")
    names = rows[0][1:]
    if not 5 <= len(names) <= 100 or len(set(names)) != len(names):
        raise ValueError("CSV requires 5 to 100 distinct asset columns")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name) for name in names):
        raise ValueError("asset names must use letters, numbers, underscores, dots, or hyphens")
    if not 274 <= len(rows) - 1 <= 20_000:
        raise ValueError("CSV requires 274 to 20000 daily observations")
    dates, values = [], []
    for row in rows[1:]:
        if len(row) != len(names) + 1:
            raise ValueError("CSV rows must match the header width")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", row[0]):
            raise ValueError("CSV dates must use YYYY-MM-DD")
        dates.append(date.fromisoformat(row[0]))
        try:
            values.append([float(value) for value in row[1:]])
        except ValueError as error:
            raise ValueError("CSV prices must be numeric without missing cells") from error
    frame = pd.DataFrame(values, index=pd.DatetimeIndex(dates), columns=names)
    validate_prices(frame, ExperimentConfig())
    return frame


def inspect_dataset(path: Path) -> dict:
    prices = load_price_csv(path)
    return {
        "status": "valid",
        "observations": len(prices),
        "assets": list(prices.columns),
        "start": prices.index[0].date().isoformat(),
        "end": prices.index[-1].date().isoformat(),
        "data_sha256": data_digest(prices),
        "limits": "Structure only; does not verify source accuracy, licensing, adjustments, or survivorship bias.",
    }
