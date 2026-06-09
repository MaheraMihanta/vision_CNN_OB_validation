"""Preliminary tests for OB retest labelling and anti-leak windows."""

from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
VISION_ROOT = PROJECT_ROOT / "vision_ob_retest"
if str(VISION_ROOT) not in sys.path:
    sys.path.insert(0, str(VISION_ROOT))

from core.kraken_ws import Candle
from simulation_offline.simple_ob_detector import SimpleOrderBlock
from ob_retest_vision.renderer import build_render_window
from ob_retest_vision.rules import (
    RetestRuleConfig,
    classify_retest_candle,
    direction_to_signal,
    find_ob_retest_events,
)


UTC = timezone.utc


def candle(index: int, open_: float, high: float, low: float, close: float) -> Candle:
    start = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=15 * index)
    return Candle(
        open_time=start,
        close_time=start + timedelta(minutes=15),
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=0.0,
        confirmed=True,
    )


def simple_ob(direction: str = "bullish") -> SimpleOrderBlock:
    return SimpleOrderBlock(
        candle_index=2,
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        direction=direction,
        ob_high=110.0,
        ob_low=100.0,
        ob_open=108.0,
        ob_close=102.0,
        impulse_candle_index=4,
        impulse_high=130.0,
        impulse_low=112.0,
        gap_size=2.0,
    )


class OBRetestRuleTests(unittest.TestCase):
    def test_bullish_wick_retest(self) -> None:
        result = classify_retest_candle(simple_ob("bullish"), candle(5, 112.0, 116.0, 105.0, 114.0))
        self.assertEqual(result.label, "bullish_wick_retest")
        self.assertEqual(result.signal, "BUY")

    def test_bearish_wick_retest(self) -> None:
        result = classify_retest_candle(simple_ob("bearish"), candle(5, 98.0, 105.0, 95.0, 97.0))
        self.assertEqual(result.label, "bearish_wick_retest")
        self.assertEqual(result.signal, "SELL")

    def test_body_retest_or_deep_touch(self) -> None:
        result = classify_retest_candle(simple_ob("bullish"), candle(5, 103.0, 114.0, 99.0, 112.0))
        self.assertEqual(result.label, "body_retest_or_deep_touch")
        self.assertEqual(result.signal, "NONE")

    def test_invalidated(self) -> None:
        result = classify_retest_candle(simple_ob("bullish"), candle(5, 108.0, 109.0, 95.0, 98.0))
        self.assertEqual(result.label, "invalidated")
        self.assertTrue(result.invalidated)

    def test_direction_mapping(self) -> None:
        self.assertEqual(direction_to_signal("bullish"), "BUY")
        self.assertEqual(direction_to_signal("bearish"), "SELL")

    def test_render_window_ends_at_observation(self) -> None:
        candles = [candle(i, 100 + i, 102 + i, 99 + i, 101 + i) for i in range(20)]
        window, start, end = build_render_window(candles, observation_index=12, window_candles=8)
        self.assertEqual(end, 12)
        self.assertEqual(start, 5)
        self.assertEqual(len(window), 8)
        self.assertEqual(window[-1].close_time, candles[12].close_time)

    def test_event_detection_uses_first_touch_only(self) -> None:
        candles = [
            candle(0, 120.0, 121.0, 119.0, 120.5),
            candle(1, 111.0, 112.0, 106.0, 107.0),
            candle(2, 107.5, 109.0, 105.0, 108.0),
            candle(3, 113.0, 118.0, 113.0, 117.0),
            candle(4, 116.0, 117.0, 113.0, 115.0),
            candle(5, 114.0, 116.0, 108.0, 115.0),
            candle(6, 112.0, 113.0, 101.0, 99.0),
        ]
        events = find_ob_retest_events(candles, RetestRuleConfig(include_no_retest=False))
        self.assertTrue(events)
        self.assertEqual(events[0].observation_index, 5)
        self.assertEqual(events[0].label, "bullish_wick_retest")


if __name__ == "__main__":
    unittest.main()
