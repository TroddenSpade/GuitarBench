"""Supersampled electric-guitar artwork for the dashboard and setup preview."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


DUAL_PICKUPS = {"humbucker", "mini_humbucker", "filtertron", "wide_range", "active_humbucker"}


def _bezier(segments, steps: int = 24):
    points = []
    for p0, p1, p2, p3 in segments:
        for index in range(steps):
            t = index / steps
            mt = 1 - t
            points.append((
                mt**3 * p0[0] + 3 * mt * mt * t * p1[0] + 3 * mt * t * t * p2[0] + t**3 * p3[0],
                mt**3 * p0[1] + 3 * mt * mt * t * p1[1] + 3 * mt * t * t * p2[1] + t**3 * p3[1],
            ))
    return points


def _body_gradient(width: int, height: int, cx: float, top: float, bw: float, bh: float) -> Image.Image:
    """A restrained tobacco-sunburst lacquer gradient."""
    yy, xx = np.mgrid[0:height, 0:width]
    distance = np.sqrt(
        ((xx - cx) / max(1, bw * 0.55)) ** 2
        + ((yy - (top + bh * 0.55)) / max(1, bh * 0.64)) ** 2
    )
    t = np.clip(distance, 0, 1)
    center = np.array([184, 126, 65], dtype=float)
    middle = np.array([116, 62, 31], dtype=float)
    edge = np.array([48, 26, 17], dtype=float)
    low = np.clip(t / 0.58, 0, 1)[..., None]
    high = np.clip((t - 0.58) / 0.42, 0, 1)[..., None]
    rgb = center * (1 - low) + middle * low
    rgb = rgb * (1 - high) + edge * high
    sheen = np.exp(-((xx - (cx - bw * 0.12)) / max(1, bw * 0.26)) ** 2) * (1 - t) * 10
    rgb = np.clip(rgb + sheen[..., None], 0, 255).astype(np.uint8)
    return Image.fromarray(rgb).convert("RGBA")


def render_guitar(width: int, height: int, kinds: list[str], background: str) -> Image.Image:
    """Render a single-cutaway instrument, downsampled for clean curved edges."""
    scale = 4
    width = max(280, width)
    height = max(140, height)
    size = (width * scale, height * scale)
    image = Image.new("RGBA", size, background)

    def points(values):
        return [(round(x * scale), round(y * scale)) for x, y in values]

    def line(draw, values, fill, line_width=1):
        draw.line(points(values), fill=fill, width=max(1, round(line_width * scale)), joint="curve")

    def rounded(draw, box, radius, **kwargs):
        draw.rounded_rectangle(tuple(round(v * scale) for v in box), radius=round(radius * scale), **kwargs)

    cx = width * 0.49
    top = height * 0.315
    bottom = height * 0.96
    bh = bottom - top
    bw = min(width * 0.48, bh * 0.77)
    neck_width = max(16, min(22, width * 0.054))
    nut_width = neck_width * 0.70
    head_top = 4
    head_bottom = max(27, height * 0.135)
    neck_bottom = top + bh * 0.25

    def body_point(dx, dy):
        return cx + dx * bw, top + dy * bh

    # Classic single-cutaway outline: rounded bass bout, a narrow waist,
    # broad lower bout and one tapered treble horn beside the neck.
    segments = (
        ((-0.085, 0.12), (-0.20, 0.025), (-0.40, 0.035), (-0.465, 0.15)),
        ((-0.465, 0.15), (-0.535, 0.28), (-0.405, 0.36), (-0.37, 0.46)),
        ((-0.37, 0.46), (-0.345, 0.535), (-0.515, 0.59), (-0.52, 0.75)),
        ((-0.52, 0.75), (-0.535, 0.935), (-0.30, 1.035), (-0.04, 1.00)),
        ((-0.04, 1.00), (0.18, 1.035), (0.48, 0.965), (0.51, 0.80)),
        ((0.51, 0.80), (0.55, 0.65), (0.42, 0.57), (0.36, 0.48)),
        ((0.36, 0.48), (0.30, 0.39), (0.42, 0.30), (0.36, 0.17)),
        ((0.36, 0.17), (0.33, 0.09), (0.26, 0.015), (0.19, -0.025)),
        ((0.19, -0.025), (0.15, -0.048), (0.105, -0.025), (0.12, 0.055)),
        ((0.12, 0.055), (0.14, 0.16), (0.16, 0.22), (0.09, 0.28)),
        ((0.09, 0.28), (0.06, 0.215), (0.08, 0.15), (0.085, 0.12)),
        ((0.085, 0.12), (0.04, 0.115), (-0.04, 0.115), (-0.085, 0.12)),
    )
    outline = [body_point(x, y) for x, y in _bezier(segments)]
    scaled_outline = points(outline)

    # Soft body shadow.
    shadow_mask = Image.new("L", size, 0)
    shadow_draw = ImageDraw.Draw(shadow_mask)
    shadow_draw.polygon([(x + 2 * scale, y + 3 * scale) for x, y in scaled_outline], fill=125)
    shadow_mask = shadow_mask.filter(ImageFilter.GaussianBlur(2.2 * scale))
    shadow = Image.new("RGBA", size, (0, 0, 0, 0))
    shadow.putalpha(shadow_mask)
    image = Image.alpha_composite(image, shadow)

    body_mask = Image.new("L", size, 0)
    ImageDraw.Draw(body_mask).polygon(scaled_outline, fill=255)
    gradient = _body_gradient(width, height, cx, top, bw, bh).resize(size, Image.Resampling.BICUBIC)
    image.paste(gradient, (0, 0), body_mask)
    draw = ImageDraw.Draw(image)
    line(draw, outline + [outline[0]], "#29170f", 3.0)
    line(draw, outline + [outline[0]], "#e2c28e", 1.15)
    # Inner dark binding gives the edge a carved, lacquered appearance.
    center = (cx, top + bh * 0.53)
    binding = [(center[0] + (x - center[0]) * 0.975, center[1] + (y - center[1]) * 0.975) for x, y in outline]
    line(draw, binding + [binding[0]], "#6e4429", 0.75)

    # Open-book three-a-side headstock.
    head_width = neck_width * 1.85
    hh = head_bottom - head_top
    head = [
        (cx - neck_width * 0.46, head_bottom),
        (cx - head_width * 0.52, head_top + hh * 0.36),
        (cx - head_width * 0.53, head_top + hh * 0.13),
        (cx - head_width * 0.20, head_top + 1),
        (cx, head_top + hh * 0.11),
        (cx + head_width * 0.20, head_top + 1),
        (cx + head_width * 0.53, head_top + hh * 0.13),
        (cx + head_width * 0.52, head_top + hh * 0.36),
        (cx + neck_width * 0.46, head_bottom),
    ]
    draw.polygon(points(head), fill="#2b1b12")
    line(draw, head + [head[0]], "#9a7041", 1.0)
    for index in range(3):
        py = head_top + hh * (0.27 + index * 0.25)
        for side in (-1, 1):
            tx = cx + side * head_width * 0.52
            line(draw, [(tx, py), (cx + side * head_width * 0.32, py)], "#9d7b49", 1)
            x0, y0, x1, y1 = (tx - 2.2) * scale, (py - 2.2) * scale, (tx + 2.2) * scale, (py + 2.2) * scale
            draw.ellipse((x0, y0, x1, y1), fill="#d7b779", outline="#594326", width=scale)
    line(draw, [(cx - nut_width / 2, head_bottom), (cx + nut_width / 2, head_bottom)], "#eee2c9", 2)

    # Mahogany neck and dark rosewood fretboard.
    neck = [
        (cx - neck_width * 0.48, head_bottom - 1),
        (cx + neck_width * 0.48, head_bottom - 1),
        (cx + neck_width * 0.62, neck_bottom),
        (cx - neck_width * 0.62, neck_bottom),
    ]
    draw.polygon(points(neck), fill="#59381f")
    fretboard = [
        (cx - nut_width / 2, head_bottom),
        (cx + nut_width / 2, head_bottom),
        (cx + neck_width * 0.48, neck_bottom),
        (cx - neck_width * 0.48, neck_bottom),
    ]
    draw.polygon(points(fretboard), fill="#211713")
    line(draw, fretboard + [fretboard[0]], "#6f4c30", 0.8)

    neck_length = neck_bottom - head_bottom
    denominator = 1 - 2 ** (-22 / 12)
    fret_y = {0: head_bottom}
    for fret in range(1, 21):
        y = head_bottom + neck_length * (1 - 2 ** (-fret / 12)) / denominator
        fret_y[fret] = y
        half = nut_width / 2 + (neck_width * 0.48 - nut_width / 2) * (y - head_bottom) / neck_length
        line(draw, [(cx - half, y), (cx + half, y)], "#b29b7c", 0.75)
    for fret in (3, 5, 7, 9, 12, 15, 17, 19):
        y = (fret_y[fret - 1] + fret_y[fret]) / 2
        half = nut_width * 0.23
        offsets = (-neck_width * 0.20, neck_width * 0.20) if fret == 12 else (0,)
        for offset in offsets:
            x = cx + offset
            draw.polygon(points([(x - half * 0.55, y - 2), (x + half * 0.55, y - 2),
                                 (x + half * 0.42, y + 2), (x - half * 0.42, y + 2)]), fill="#d9cfb5")

    # Six strings terminate at the stop bar, not at the pickup.
    bridge_y = top + bh * 0.70
    tail_y = top + bh * 0.785
    for index in range(6):
        offset = (index - 2.5) / 2.5
        line(draw, [(cx + offset * nut_width * 0.38, head_top + 4),
                    (cx + offset * bw * 0.145, tail_y)], "#d7c59e", 0.55 + index * 0.04)

    count = len(kinds)
    if count == 1:
        slots = (0.46,)
    elif count == 2:
        slots = (0.345, 0.545)
    elif count == 3:
        slots = (0.30, 0.435, 0.57)
    else:
        slots = (0.275, 0.375, 0.475, 0.575)
    slots = slots[-max(1, min(count, 4)):]

    for slot, kind in zip(slots, kinds):
        dual = kind in DUAL_PICKUPS
        pw = min(bw * 0.57, 64)
        ph = pw * (0.39 if dual else 0.245)
        if count == 3:
            ph = min(ph, bh * 0.105)
        elif count >= 4:
            ph = min(ph, bh * 0.075)
        py = top + bh * slot
        left, right = cx - pw / 2, cx + pw / 2
        upper, lower = py - ph / 2, py + ph / 2
        # One mounting ring and one pickup cover. Dual coils are horizontal
        # rows inside this single rectangle, never separate side-by-side units.
        rounded(draw, (left - 2, upper - 2, right + 2, lower + 2), 2.2,
                fill="#d8c8a8", outline="#4c3825", width=scale)
        rounded(draw, (left, upper, right, lower), 1.5,
                fill="#403c35", outline="#1e1914", width=scale)
        if dual:
            middle = py
            rounded(draw, (left + 2, upper + 2, right - 2, middle - 0.7), 1,
                    fill="#bcb6a8")
            rounded(draw, (left + 2, middle + 0.7, right - 2, lower - 2), 1,
                    fill="#d3c9b5")
            line(draw, [(left + 2, middle), (right - 2, middle)], "#625b4e", 0.7)
            rows = (upper + ph * 0.27, lower - ph * 0.27)
        else:
            rounded(draw, (left + 1.5, upper + 1.5, right - 1.5, lower - 1.5), 1,
                    fill="#e2d5bb")
            rows = (py,)
        for row_y in rows:
            for pole in range(6):
                x = cx + (pole - 2.5) * pw * 0.13
                radius = max(0.85, pw * 0.017)
                draw.ellipse(((x - radius) * scale, (row_y - radius) * scale,
                              (x + radius) * scale, (row_y + radius) * scale),
                             fill="#4c4a43", outline="#ebe0c8", width=max(1, scale // 2))
        for side in (-1, 1):
            sx = cx + side * (pw / 2 - 2.5)
            draw.ellipse(((sx - 0.7) * scale, (py - 0.7) * scale,
                          (sx + 0.7) * scale, (py + 0.7) * scale), fill="#6d604d")

    # Tune-o-matic bridge and separate stop tailpiece.
    rounded(draw, (cx - bw * 0.22, bridge_y - 3.5, cx + bw * 0.22, bridge_y + 3.5), 1.8,
            fill="#c9bda5", outline="#4b3c29", width=scale)
    for saddle in range(6):
        x = cx + (saddle - 2.5) * bw * 0.065
        rounded(draw, (x - 1.5, bridge_y - 2, x + 1.5, bridge_y + 2), 0.5, fill="#6d6252")
    rounded(draw, (cx - bw * 0.19, tail_y - 3, cx + bw * 0.19, tail_y + 3), 2.5,
            fill="#b9ad97", outline="#4b3c29", width=scale)
    line(draw, [(cx - bw * 0.15, tail_y - 1), (cx + bw * 0.15, tail_y - 1)], "#e4d7bd", 0.7)

    # Four amber control knobs on the lower treble bout.
    for index, (dx, dy) in enumerate(((0.29, 0.72), (0.36, 0.82), (0.19, 0.79), (0.25, 0.90))):
        x, y = body_point(dx, dy)
        radius = max(4.2, bw * 0.047)
        draw.ellipse(((x - radius) * scale, (y - radius) * scale,
                      (x + radius) * scale, (y + radius) * scale),
                     fill="#b98642" if index % 2 == 0 else "#d1ad6b",
                     outline="#3b2818", width=scale)
        draw.ellipse(((x - radius * 0.68) * scale, (y - radius * 0.68) * scale,
                      (x + radius * 0.68) * scale, (y + radius * 0.68) * scale),
                     outline="#e0bd7b", width=max(1, scale // 2))
        line(draw, [(x, y - radius * 0.65), (x, y - radius * 0.15)], "#3a2819", 0.9)

    # Rhythm/lead selector on the upper bass bout and a side output jack.
    sx, sy = body_point(-0.285, 0.225)
    draw.ellipse(((sx - 4) * scale, (sy - 4) * scale, (sx + 4) * scale, (sy + 4) * scale),
                 fill="#c5ae7c", outline="#49331e", width=scale)
    line(draw, [(sx, sy), (sx + 1, sy - 7)], "#e8ddc3", 2)
    jx, jy = body_point(0.37, 0.91)
    draw.ellipse(((jx - 3.5) * scale, (jy - 3.5) * scale, (jx + 3.5) * scale, (jy + 3.5) * scale),
                 fill="#241a12", outline="#c6a675", width=scale)

    return image.resize((width, height), Image.Resampling.LANCZOS).convert("RGB")
