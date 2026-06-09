"""Generate labelled OB retest image datasets."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from core.kraken_ws import Candle

from .data_loading import load_ohlc_file, resolve_input_file
from .renderer import build_render_window, render_ob_retest_image, save_image
from .rules import LABELS, LABEL_TO_ID, OBRetestEvent, RetestRuleConfig, find_ob_retest_events


@dataclass(frozen=True)
class GeneratedRetestSample:
    """CSV metadata for one rendered sample."""

    image: str
    split: str
    label: str
    label_id: int
    timestamp: str
    source_file: str
    symbol: str
    timeframe: str
    ob_direction: str
    signal: str
    ob_index: int
    confirmation_index: int
    retest_index: int | str
    invalidation_index: int | str
    observation_index: int
    window_start_index: int
    window_end_index: int
    future_candles_in_image: int
    ob_time: str
    observation_time: str
    zone_low: float
    zone_high: float
    zone_size: float
    gap_size: float
    gap_zone_ratio: float
    ob_open: float
    ob_high: float
    ob_low: float
    ob_close: float
    candle_open: float
    candle_high: float
    candle_low: float
    candle_close: float
    body_overlap_ratio: float
    body_above_zone_ratio: float
    body_below_zone_ratio: float
    wick_penetration_ratio: float
    touched_zone: bool
    invalidated: bool
    reason: str

    def to_row(self) -> dict:
        return self.__dict__.copy()


def generate_ob_retest_dataset(
    input_file: str | Path,
    output_dir: str | Path,
    symbol: str = "XAUUSD",
    timeframe: str = "M15",
    source_timezone: str = "UTC",
    timeframe_minutes: int = 15,
    window_candles: int = 96,
    image_size: int = 224,
    draw_annotations: bool = True,
    max_rows: int | None = None,
    max_samples: int | None = None,
    max_samples_per_label: int | None = None,
    rules_config: RetestRuleConfig | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict:
    """Generate images, labels.csv, and manifest.json."""

    cfg = rules_config or RetestRuleConfig()
    resolved_input = resolve_input_file(input_file)
    output_path = Path(output_dir)
    images_dir = output_path / "images"
    output_path.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    candles = load_ohlc_file(
        resolved_input,
        source_timezone=source_timezone,
        timeframe_minutes=timeframe_minutes,
    )
    if max_rows is not None:
        candles = candles[:max_rows]

    events = find_ob_retest_events(candles, cfg)
    events = _limit_events(events, max_samples=max_samples, max_samples_per_label=max_samples_per_label)
    splits = _chronological_splits(len(events), train_ratio=train_ratio, val_ratio=val_ratio)

    records: list[GeneratedRetestSample] = []
    counts: Counter[str] = Counter()
    split_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for event_index, event in enumerate(events):
        window, window_start, window_end = build_render_window(
            candles=candles,
            observation_index=event.observation_index,
            window_candles=window_candles,
        )
        if window_end != event.observation_index:
            raise AssertionError("Future candle leak detected in render window.")

        observation_index_in_window = event.observation_index - window_start
        ob_index_in_window = event.ob.candle_index - window_start
        image = render_ob_retest_image(
            candles=window,
            ob=event.ob,
            observation_index_in_window=observation_index_in_window,
            ob_index_in_window=ob_index_in_window,
            image_size=image_size,
            draw_annotations=draw_annotations,
        )

        image_name = _image_name(resolved_input, event)
        image_path = images_dir / event.label / image_name
        save_image(image, image_path)

        split = splits[event_index]
        record = _build_record(
            image_path=image_path,
            output_dir=output_path,
            split=split,
            event=event,
            candles=candles,
            source_file=resolved_input,
            symbol=symbol,
            timeframe=timeframe,
            window_start=window_start,
            window_end=window_end,
        )
        records.append(record)
        counts[event.label] += 1
        split_counts[split][event.label] += 1

    labels_path = output_path / "labels.csv"
    with labels_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(GeneratedRetestSample.__dataclass_fields__.keys()))
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_row())

    manifest = {
        "source_file": str(resolved_input),
        "output_dir": str(output_path.resolve()),
        "symbol": symbol,
        "timeframe": timeframe,
        "source_timezone": source_timezone,
        "timeframe_minutes": timeframe_minutes,
        "total_candles_loaded": len(candles),
        "samples": len(records),
        "labels": LABELS,
        "counts": {label: counts.get(label, 0) for label in LABELS},
        "split_counts": {
            split: {label: split_counts[split].get(label, 0) for label in LABELS}
            for split in ("train", "val", "test")
        },
        "window_candles": window_candles,
        "image_size": image_size,
        "draw_annotations": draw_annotations,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": max(0.0, 1.0 - train_ratio - val_ratio),
        "rules": cfg.__dict__.copy(),
        "anti_leak_policy": "Every rendered window ends at observation_index; no future candles are drawn.",
    }
    (output_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _limit_events(
    events: list[OBRetestEvent],
    max_samples: int | None,
    max_samples_per_label: int | None,
) -> list[OBRetestEvent]:
    if max_samples is None and max_samples_per_label is None:
        return events

    selected: list[OBRetestEvent] = []
    per_label: Counter[str] = Counter()
    for event in events:
        if max_samples is not None and len(selected) >= max_samples:
            break
        if max_samples_per_label is not None and per_label[event.label] >= max_samples_per_label:
            continue
        selected.append(event)
        per_label[event.label] += 1
    return selected


def _chronological_splits(count: int, train_ratio: float, val_ratio: float) -> list[str]:
    train_end = int(count * train_ratio)
    val_end = train_end + int(count * val_ratio)
    return [
        "train" if index < train_end else "val" if index < val_end else "test"
        for index in range(count)
    ]


def _image_name(source_file: Path, event: OBRetestEvent) -> str:
    stem = source_file.stem.replace(" ", "_")
    return (
        f"{stem}_{event.observation_index:08d}_"
        f"ob{event.ob.candle_index:08d}_{event.direction}_{event.label}.png"
    )


def _build_record(
    image_path: Path,
    output_dir: Path,
    split: str,
    event: OBRetestEvent,
    candles: list[Candle],
    source_file: Path,
    symbol: str,
    timeframe: str,
    window_start: int,
    window_end: int,
) -> GeneratedRetestSample:
    observation = candles[event.observation_index]
    ob = event.ob
    classification = event.classification
    zone_size = max(ob.ob_high - ob.ob_low, 1e-9)
    relative_image = str(image_path.relative_to(output_dir)).replace("\\", "/")

    return GeneratedRetestSample(
        image=relative_image,
        split=split,
        label=classification.label,
        label_id=LABEL_TO_ID[classification.label],
        timestamp=observation.close_time.isoformat(),
        source_file=str(source_file),
        symbol=symbol,
        timeframe=timeframe,
        ob_direction=ob.direction,
        signal=classification.signal,
        ob_index=ob.candle_index,
        confirmation_index=ob.impulse_candle_index,
        retest_index="" if event.retest_index is None else event.retest_index,
        invalidation_index="" if event.invalidation_index is None else event.invalidation_index,
        observation_index=event.observation_index,
        window_start_index=window_start,
        window_end_index=window_end,
        future_candles_in_image=max(0, window_end - event.observation_index),
        ob_time=ob.timestamp.isoformat(),
        observation_time=observation.close_time.isoformat(),
        zone_low=round(ob.ob_low, 8),
        zone_high=round(ob.ob_high, 8),
        zone_size=round(zone_size, 8),
        gap_size=round(ob.gap_size, 8),
        gap_zone_ratio=round(ob.gap_size / zone_size, 8),
        ob_open=round(ob.ob_open, 8),
        ob_high=round(ob.ob_high, 8),
        ob_low=round(ob.ob_low, 8),
        ob_close=round(ob.ob_close, 8),
        candle_open=round(observation.open, 8),
        candle_high=round(observation.high, 8),
        candle_low=round(observation.low, 8),
        candle_close=round(observation.close, 8),
        body_overlap_ratio=classification.body_overlap_ratio,
        body_above_zone_ratio=classification.body_above_zone_ratio,
        body_below_zone_ratio=classification.body_below_zone_ratio,
        wick_penetration_ratio=classification.wick_penetration_ratio,
        touched_zone=classification.touched_zone,
        invalidated=classification.invalidated,
        reason=classification.reason,
    )

