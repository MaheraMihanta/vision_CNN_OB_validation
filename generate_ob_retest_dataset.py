"""CLI to generate the OB retest vision dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
VISION_ROOT = Path(__file__).resolve().parent
if str(VISION_ROOT) not in sys.path:
    sys.path.insert(0, str(VISION_ROOT))

from ob_retest_vision.dataset import generate_ob_retest_dataset
from ob_retest_vision.rules import RetestRuleConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Order Block retest images and labels.")
    parser.add_argument(
        "--input-file",
        default="Données_historiques_XAUUSD_fusion_markets/data_2020_2024_M15.xlsx",
        help="M15 OHLC Excel/CSV file. A glob fallback resolves accented folders.",
    )
    parser.add_argument("--output-dir", default="vision_ob_retest/runtime/ob_retest_dataset")
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--timeframe", default="M15")
    parser.add_argument("--source-timezone", default="UTC")
    parser.add_argument("--timeframe-minutes", type=int, default=15)
    parser.add_argument("--window-candles", type=int, default=96)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-samples-per-label", type=int, default=None)
    parser.add_argument("--max-scan-candles", type=int, default=384)
    parser.add_argument("--min-gap-zone-ratio", type=float, default=0.0)
    parser.add_argument("--min-body-outside-zone-share", type=float, default=0.60)
    parser.add_argument("--max-body-zone-overlap-share", type=float, default=0.40)
    parser.add_argument("--max-wick-penetration-zone-share", type=float, default=1.00)
    parser.add_argument("--no-retest-min-wait-candles", type=int, default=24)
    parser.add_argument("--no-no-retest", action="store_true", help="Do not emit no_retest samples.")
    parser.add_argument("--no-annotations", action="store_true", help="Render candles without OB zone/marker.")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rules_config = RetestRuleConfig(
        min_body_outside_zone_share=args.min_body_outside_zone_share,
        max_body_zone_overlap_share=args.max_body_zone_overlap_share,
        max_wick_penetration_zone_share=args.max_wick_penetration_zone_share,
        min_gap_zone_ratio=args.min_gap_zone_ratio,
        max_scan_candles=args.max_scan_candles,
        include_no_retest=not args.no_no_retest,
        no_retest_min_wait_candles=args.no_retest_min_wait_candles,
    )

    manifest = generate_ob_retest_dataset(
        input_file=args.input_file,
        output_dir=args.output_dir,
        symbol=args.symbol,
        timeframe=args.timeframe,
        source_timezone=args.source_timezone,
        timeframe_minutes=args.timeframe_minutes,
        window_candles=args.window_candles,
        image_size=args.image_size,
        draw_annotations=not args.no_annotations,
        max_rows=args.max_rows,
        max_samples=args.max_samples,
        max_samples_per_label=args.max_samples_per_label,
        rules_config=rules_config,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

