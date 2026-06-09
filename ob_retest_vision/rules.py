"""Deterministic Order Block retest labels for vision training."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from core.kraken_ws import Candle
from simulation_offline.simple_ob_detector import SimpleOrderBlock, SimpleOrderBlockDetector


LABELS = [
    "bullish_wick_retest",
    "bearish_wick_retest",
    "body_retest_or_deep_touch",
    "invalidated",
    "no_retest",
]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
SIGNAL_BY_DIRECTION = {"bullish": "BUY", "bearish": "SELL"}


@dataclass(frozen=True)
class RetestRuleConfig:
    """Thresholds used to classify the first OB touch."""

    min_body_outside_zone_share: float = 0.60
    max_body_zone_overlap_share: float = 0.40
    max_wick_penetration_zone_share: float = 1.00
    min_gap_zone_ratio: float = 0.0
    max_scan_candles: int = 384
    include_no_retest: bool = True
    no_retest_min_wait_candles: int = 24
    price_tolerance: float = 1e-9


@dataclass(frozen=True)
class RetestClassification:
    """Classification for one candle against one OB."""

    label: str
    signal: str
    reason: str
    touched_zone: bool
    invalidated: bool
    body_overlap_ratio: float
    body_above_zone_ratio: float
    body_below_zone_ratio: float
    wick_penetration_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OBRetestEvent:
    """One supervised sample candidate, ending at observation_index."""

    ob: SimpleOrderBlock
    observation_index: int
    retest_index: int | None
    invalidation_index: int | None
    classification: RetestClassification
    window_start_index: int = 0
    window_end_index: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return self.classification.label

    @property
    def direction(self) -> str:
        return self.ob.direction

    @property
    def signal(self) -> str:
        return self.classification.signal


def direction_to_signal(direction: str) -> str:
    """Map OB direction to trading side."""

    return SIGNAL_BY_DIRECTION.get(direction, "NONE")


def touches_zone(ob: SimpleOrderBlock, candle: Candle, tolerance: float = 1e-9) -> bool:
    """Return True when a closed candle intersects the OB zone."""

    return candle.high + tolerance >= ob.ob_low and candle.low - tolerance <= ob.ob_high


def is_invalidated(ob: SimpleOrderBlock, candle: Candle, tolerance: float = 1e-9) -> bool:
    """Use the existing project convention: invalidation by close beyond the OB."""

    if ob.direction == "bullish":
        return candle.close < ob.ob_low - tolerance
    if ob.direction == "bearish":
        return candle.close > ob.ob_high + tolerance
    return False


def classify_retest_candle(
    ob: SimpleOrderBlock,
    candle: Candle,
    config: RetestRuleConfig | None = None,
) -> RetestClassification:
    """Classify a closed candle as wick retest, deep touch, invalidation, or no retest."""

    cfg = config or RetestRuleConfig()
    touched = touches_zone(ob, candle, cfg.price_tolerance)
    invalidated = is_invalidated(ob, candle, cfg.price_tolerance)
    metrics = _body_zone_metrics(ob, candle)
    signal = direction_to_signal(ob.direction)

    if invalidated:
        return RetestClassification(
            label="invalidated",
            signal="NONE",
            reason="close_invalidated_order_block",
            touched_zone=touched,
            invalidated=True,
            **metrics,
        )

    if not touched:
        return RetestClassification(
            label="no_retest",
            signal="NONE",
            reason="candle_did_not_touch_zone",
            touched_zone=False,
            invalidated=False,
            **metrics,
        )

    if ob.direction == "bullish":
        valid = (
            metrics["body_above_zone_ratio"] >= cfg.min_body_outside_zone_share
            and metrics["body_overlap_ratio"] <= cfg.max_body_zone_overlap_share
            and metrics["wick_penetration_ratio"] <= cfg.max_wick_penetration_zone_share
            and min(candle.open, candle.close) >= ob.ob_low - cfg.price_tolerance
            and candle.low <= ob.ob_high + cfg.price_tolerance
        )
        return RetestClassification(
            label="bullish_wick_retest" if valid else "body_retest_or_deep_touch",
            signal=signal if valid else "NONE",
            reason="bullish_wick_retest" if valid else "bullish_body_or_deep_touch",
            touched_zone=True,
            invalidated=False,
            **metrics,
        )

    if ob.direction == "bearish":
        valid = (
            metrics["body_below_zone_ratio"] >= cfg.min_body_outside_zone_share
            and metrics["body_overlap_ratio"] <= cfg.max_body_zone_overlap_share
            and metrics["wick_penetration_ratio"] <= cfg.max_wick_penetration_zone_share
            and max(candle.open, candle.close) <= ob.ob_high + cfg.price_tolerance
            and candle.high >= ob.ob_low - cfg.price_tolerance
        )
        return RetestClassification(
            label="bearish_wick_retest" if valid else "body_retest_or_deep_touch",
            signal=signal if valid else "NONE",
            reason="bearish_wick_retest" if valid else "bearish_body_or_deep_touch",
            touched_zone=True,
            invalidated=False,
            **metrics,
        )

    return RetestClassification(
        label="body_retest_or_deep_touch",
        signal="NONE",
        reason="unknown_order_block_direction",
        touched_zone=touched,
        invalidated=False,
        **metrics,
    )


def find_ob_retest_events(
    candles: list[Candle],
    config: RetestRuleConfig | None = None,
) -> list[OBRetestEvent]:
    """Find the first outcome for each simple OB, in chronological order."""

    cfg = config or RetestRuleConfig()
    detector = SimpleOrderBlockDetector()
    order_blocks = detector.detect_order_blocks(candles)
    events: list[OBRetestEvent] = []

    for ob in order_blocks:
        zone_size = max(ob.ob_high - ob.ob_low, cfg.price_tolerance)
        if ob.gap_size / zone_size < cfg.min_gap_zone_ratio:
            continue

        start = ob.impulse_candle_index + 1
        if start >= len(candles):
            continue

        scan_end = min(len(candles) - 1, ob.impulse_candle_index + cfg.max_scan_candles)
        event: OBRetestEvent | None = None

        for index in range(start, scan_end + 1):
            candle = candles[index]
            touched = touches_zone(ob, candle, cfg.price_tolerance)
            invalidated = is_invalidated(ob, candle, cfg.price_tolerance)
            if not touched and not invalidated:
                continue

            classification = classify_retest_candle(ob, candle, cfg)
            event = OBRetestEvent(
                ob=ob,
                observation_index=index,
                retest_index=index if touched else None,
                invalidation_index=index if classification.invalidated else None,
                classification=classification,
            )
            break

        if event is None and cfg.include_no_retest:
            wait_end = min(scan_end, ob.impulse_candle_index + max(cfg.no_retest_min_wait_candles, 1))
            if wait_end > ob.impulse_candle_index and wait_end < len(candles):
                classification = RetestClassification(
                    label="no_retest",
                    signal="NONE",
                    reason="no_touch_before_scan_deadline",
                    touched_zone=False,
                    invalidated=False,
                    **_body_zone_metrics(ob, candles[wait_end]),
                )
                event = OBRetestEvent(
                    ob=ob,
                    observation_index=wait_end,
                    retest_index=None,
                    invalidation_index=None,
                    classification=classification,
                )

        if event is not None:
            events.append(event)

    return sorted(events, key=lambda item: (item.observation_index, item.ob.candle_index))


def _body_zone_metrics(ob: SimpleOrderBlock, candle: Candle) -> dict[str, float]:
    zone_low = min(ob.ob_low, ob.ob_high)
    zone_high = max(ob.ob_low, ob.ob_high)
    zone_size = max(zone_high - zone_low, 1e-9)

    body_low = min(candle.open, candle.close)
    body_high = max(candle.open, candle.close)
    body_size = max(body_high - body_low, 1e-9)

    overlap = _overlap_length(body_low, body_high, zone_low, zone_high)
    above = max(body_high - max(body_low, zone_high), 0.0)
    below = max(min(body_high, zone_low) - body_low, 0.0)

    if ob.direction == "bullish":
        penetration = max(zone_high - candle.low, 0.0) / zone_size
    elif ob.direction == "bearish":
        penetration = max(candle.high - zone_low, 0.0) / zone_size
    else:
        penetration = 0.0

    return {
        "body_overlap_ratio": round(overlap / body_size, 6),
        "body_above_zone_ratio": round(above / body_size, 6),
        "body_below_zone_ratio": round(below / body_size, 6),
        "wick_penetration_ratio": round(penetration, 6),
    }


def _overlap_length(a_low: float, a_high: float, b_low: float, b_high: float) -> float:
    return max(min(a_high, b_high) - max(a_low, b_low), 0.0)

