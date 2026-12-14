# -*- coding: utf-8 -*-
"""使用 Windows 中文字体在 OpenCV 图像上绘制文字。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/simhei.ttf"),
    Path("C:/Windows/Fonts/NotoSansSC-VF.ttf"),
    Path("C:/Windows/Fonts/Deng.ttf"),
)


def configure_display_window(title: str) -> None:
    """创建可调整大小的显示窗口，放大预览而不改变相机采集流。"""
    import config

    cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(
        title,
        int(config.DISPLAY_WINDOW_WIDTH),
        int(config.DISPLAY_WINDOW_HEIGHT),
    )


@lru_cache(maxsize=16)
def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """加载可显示中文的字体；按顺序尝试常见的 Windows 字体。"""
    for path in FONT_CANDIDATES:
        if path.is_file():
            return ImageFont.truetype(str(path), int(size))
    return ImageFont.load_default()


def draw_texts(
    image: np.ndarray,
    items: Iterable[
        tuple[str, tuple[int, int], int, tuple[int, int, int], int]
    ],
) -> np.ndarray:
    """在 BGR 图像上批量绘制文字。

    每个元素依次为：文字、左上角坐标、字号、BGR 颜色、描边宽度。
    """
    text_items = list(items)
    if not text_items:
        return image
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    drawer = ImageDraw.Draw(pil_image)
    for text, origin, size, color_bgr, stroke_width in text_items:
        color_rgb = tuple(int(value) for value in color_bgr[::-1])
        drawer.text(
            origin,
            str(text),
            font=_load_font(size),
            fill=color_rgb,
            stroke_width=int(stroke_width),
            stroke_fill=(0, 0, 0),
        )
    image[...] = cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)
    return image
