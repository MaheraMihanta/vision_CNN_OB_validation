"""Load historical OHLC data for OB retest dataset generation."""

from __future__ import annotations

from datetime import timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from core.kraken_ws import Candle


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_COLUMNS = ("time", "open", "high", "low", "close")


def resolve_input_file(raw_path: str | Path) -> Path:
    """Resolve a user path, with a fallback for accented historical folders."""

    path = Path(raw_path)
    candidates = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.append(path)
        candidates.append(PROJECT_ROOT / path)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    filename = path.name or "data_2020_2024_M15.xlsx"
    matches = sorted(PROJECT_ROOT.glob(f"**/{filename}"))
    if matches:
        root_matches = [item for item in matches if "projet_final_a_soumettre" not in item.parts]
        return (root_matches[0] if root_matches else matches[0]).resolve()

    raise FileNotFoundError(f"Could not resolve historical data file: {raw_path}")


def load_ohlc_file(
    path: str | Path,
    source_timezone: str = "UTC",
    timeframe_minutes: int = 15,
) -> list[Candle]:
    """Load a CSV or Excel OHLC file into project Candle objects."""

    file_path = resolve_input_file(path)
    suffix = file_path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        frame = pd.read_excel(file_path, engine="openpyxl")
    elif suffix in {".csv", ".txt"}:
        frame = pd.read_csv(file_path)
    else:
        raise ValueError(f"Unsupported OHLC file extension: {file_path.suffix}")

    normalized = normalize_ohlc_frame(frame, source_timezone=source_timezone)
    interval = timedelta(minutes=timeframe_minutes)
    candles: list[Candle] = []

    for row in normalized.itertuples(index=False):
        open_time = row.time.to_pydatetime()
        close_time = getattr(row, "close_time", None)
        if close_time is None or pd.isna(close_time):
            close_time = open_time + interval
        else:
            close_time = close_time.to_pydatetime()

        candles.append(
            Candle(
                open_time=open_time,
                close_time=close_time,
                open=float(row.open),
                high=float(row.high),
                low=float(row.low),
                close=float(row.close),
                volume=float(getattr(row, "volume", 0.0)),
                confirmed=True,
            )
        )

    return candles


def normalize_ohlc_frame(frame: pd.DataFrame, source_timezone: str = "UTC") -> pd.DataFrame:
    """Normalize flexible OHLC column names and timestamps."""

    column_map = {str(column).strip().lower(): column for column in frame.columns}
    time_column = _first_existing(column_map, ["time", "timestamp", "datetime", "date", "open_time"])
    close_time_column = _first_existing(column_map, ["close_time", "end_time", "etime"], required=False)
    open_column = _first_existing(column_map, ["open", "o"])
    high_column = _first_existing(column_map, ["high", "h"])
    low_column = _first_existing(column_map, ["low", "l"])
    close_column = _first_existing(column_map, ["close", "c"])
    volume_column = _first_existing(column_map, ["volume", "tick_volume", "vol"], required=False)

    normalized = pd.DataFrame(
        {
            "time": pd.to_datetime(frame[time_column], errors="coerce"),
            "open": pd.to_numeric(frame[open_column], errors="coerce"),
            "high": pd.to_numeric(frame[high_column], errors="coerce"),
            "low": pd.to_numeric(frame[low_column], errors="coerce"),
            "close": pd.to_numeric(frame[close_column], errors="coerce"),
            "volume": (
                0.0
                if volume_column is None
                else pd.to_numeric(frame[volume_column], errors="coerce").fillna(0.0)
            ),
        }
    )
    if close_time_column is not None:
        normalized["close_time"] = pd.to_datetime(frame[close_time_column], errors="coerce")

    normalized = normalized.dropna(subset=list(REQUIRED_COLUMNS)).copy()
    normalized = normalized.sort_values("time").drop_duplicates(subset=["time"], keep="last")
    normalized["time"] = _localize_to_utc(normalized["time"], source_timezone)
    if "close_time" in normalized.columns:
        normalized["close_time"] = _localize_to_utc(normalized["close_time"], source_timezone)
    return normalized.reset_index(drop=True)


def _localize_to_utc(series: pd.Series, source_timezone: str) -> pd.DatetimeIndex:
    timestamps = pd.DatetimeIndex(series)
    tz = ZoneInfo(source_timezone)
    if timestamps.tz is None:
        timestamps = timestamps.tz_localize(tz)
    else:
        timestamps = timestamps.tz_convert(tz)
    return timestamps.tz_convert(timezone.utc)


def _first_existing(
    column_map: dict[str, str],
    candidates: list[str],
    required: bool = True,
) -> str | None:
    for candidate in candidates:
        if candidate in column_map:
            return column_map[candidate]
    if required:
        raise ValueError(f"Missing required OHLC column. Expected one of: {', '.join(candidates)}")
    return None

