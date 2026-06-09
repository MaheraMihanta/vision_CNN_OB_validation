"""Render anti-leak candlestick images for OB retest decisions."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw

from core.kraken_ws import Candle
from simulation_offline.simple_ob_detector import SimpleOrderBlock


def build_render_window(
    candles: list[Candle],
    observation_index: int,
    window_candles: int,
) -> tuple[list[Candle], int, int]:
    """Return a candle window that ends exactly at observation_index."""

    if observation_index < 0 or observation_index >= len(candles):
        raise IndexError(f"observation_index out of range: {observation_index}")
    if window_candles <= 0:
        raise ValueError("window_candles must be positive")

    window_start = max(0, observation_index - window_candles + 1)
    window_end = observation_index
    return candles[window_start : window_end + 1], window_start, window_end


def render_ob_retest_image(
    candles: Iterable[Candle],
    ob: SimpleOrderBlock,
    observation_index_in_window: int,
    ob_index_in_window: int | None = None,
    image_size: int = 224,
    draw_annotations: bool = True,
) -> Image.Image:
    """Render a square RGB chart ending on the retest or observation candle."""

    window = list(candles)
    if not window:
        raise ValueError("Cannot render an empty candle window.")
    if observation_index_in_window != len(window) - 1:
        raise ValueError("The rendered image must end on the observation candle.")

    width = image_size
    height = image_size
    margin_x = max(8, width // 28)
    margin_y = max(10, height // 24)
    plot_width = width - margin_x * 2
    plot_height = height - margin_y * 2

    lows = [candle.low for candle in window] + [ob.ob_low]
    highs = [candle.high for candle in window] + [ob.ob_high]
    min_price = min(lows)
    max_price = max(highs)
    price_range = max(max_price - min_price, 1e-9)
    pad = price_range * 0.08
    min_price -= pad
    max_price += pad
    price_range = max(max_price - min_price, 1e-9)

    image = Image.new("RGB", (width, height), (248, 248, 245))
    draw = ImageDraw.Draw(image, "RGBA")
    price_to_y = _price_to_y_factory(min_price, price_range, margin_y, plot_height)

    for ratio in (0.25, 0.5, 0.75):
        y = margin_y + int(plot_height * ratio)
        draw.line((margin_x, y, width - margin_x, y), fill=(218, 218, 212, 120), width=1)

    count = len(window)
    candle_slot = plot_width / max(count, 1)
    body_width = max(2, int(candle_slot * 0.56))

    if draw_annotations:
        _draw_ob_zone(
            draw=draw,
            ob=ob,
            price_to_y=price_to_y,
            margin_x=margin_x,
            width=width,
            candle_slot=candle_slot,
            ob_index_in_window=ob_index_in_window,
        )

    for index, candle in enumerate(window):
        x = int(margin_x + (index + 0.5) * candle_slot)
        _draw_candle(draw, candle, x, body_width, price_to_y)

    if draw_annotations:
        _draw_observation_marker(
            draw=draw,
            index=observation_index_in_window,
            candle_slot=candle_slot,
            margin_x=margin_x,
            margin_y=margin_y,
            plot_height=plot_height,
        )

    return image


def save_image(image: Image.Image, path: str | Path) -> None:
    """Save an image and create parents."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def _draw_candle(draw: ImageDraw.ImageDraw, candle: Candle, x: int, body_width: int, price_to_y) -> None:
    y_high = price_to_y(candle.high)
    y_low = price_to_y(candle.low)
    y_open = price_to_y(candle.open)
    y_close = price_to_y(candle.close)

    bullish = candle.close >= candle.open
    body_color = (33, 145, 96, 255) if bullish else (198, 60, 60, 255)
    wick_color = (45, 50, 54, 230)
    draw.line((x, y_high, x, y_low), fill=wick_color, width=1)

    top = min(y_open, y_close)
    bottom = max(y_open, y_close)
    if bottom - top < 2:
        bottom = top + 2
    left = x - body_width // 2
    right = x + body_width // 2
    draw.rectangle((left, top, right, bottom), fill=body_color, outline=(34, 34, 34, 170))


def _draw_ob_zone(
    draw: ImageDraw.ImageDraw,
    ob: SimpleOrderBlock,
    price_to_y,
    margin_x: int,
    width: int,
    candle_slot: float,
    ob_index_in_window: int | None,
) -> None:
    y_low = price_to_y(ob.ob_low)
    y_high = price_to_y(ob.ob_high)
    top, bottom = sorted((y_low, y_high))

    if ob_index_in_window is None or ob_index_in_window < 0:
        left = margin_x
    else:
        left = int(margin_x + max(ob_index_in_window, 0) * candle_slot)
    right = width - margin_x

    if ob.direction == "bullish":
        fill = (36, 106, 214, 46)
        outline = (36, 106, 214, 155)
    else:
        fill = (206, 87, 42, 46)
        outline = (206, 87, 42, 155)

    draw.rectangle((left, top, right, bottom), fill=fill, outline=outline, width=1)


def _draw_observation_marker(
    draw: ImageDraw.ImageDraw,
    index: int,
    candle_slot: float,
    margin_x: int,
    margin_y: int,
    plot_height: int,
) -> None:
    x = int(margin_x + (index + 0.5) * candle_slot)
    half_width = max(3, int(candle_slot * 0.42))
    top = margin_y
    bottom = margin_y + plot_height
    draw.rectangle((x - half_width, top, x + half_width, bottom), outline=(20, 20, 20, 185), width=2)
    draw.line((x, top, x, bottom), fill=(20, 20, 20, 70), width=1)


def _price_to_y_factory(min_price: float, price_range: float, margin_y: int, plot_height: int):
    def price_to_y(price: float) -> int:
        scaled = (price - min_price) / price_range
        return int(margin_y + (1.0 - scaled) * plot_height)

    return price_to_y

