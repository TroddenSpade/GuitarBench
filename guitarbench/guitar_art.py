"""Supersampled electric-guitar artwork for the dashboard and setup preview."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


DUAL_PICKUPS = {"humbucker", "mini_humbucker", "filtertron", "wide_range", "active_humbucker"}


# Traced from a front-on Les Paul body: rounded bass shoulder, narrow waist,
# wide lower bout, and a small treble-side hook with the correct inner scoop.
LES_PAUL_OUTLINE = (
    (-0.0802, -0.0060), (-0.1040, 0.0075), (-0.1396, 0.0075), (-0.1752, 0.0089),
    (-0.2010, 0.0030), (-0.2168, 0.0224), (-0.2426, 0.0343), (-0.2663, 0.0477),
    (-0.2921, 0.0611), (-0.3139, 0.0790), (-0.3317, 0.0984), (-0.3436, 0.1222),
    (-0.3495, 0.1475), (-0.3495, 0.1744), (-0.3416, 0.1997), (-0.3317, 0.2250),
    (-0.3158, 0.2489), (-0.3020, 0.2727), (-0.2861, 0.2951), (-0.2762, 0.3189),
    (-0.2743, 0.3458), (-0.2802, 0.3726), (-0.2960, 0.3949), (-0.3198, 0.4143),
    (-0.3416, 0.4322), (-0.3653, 0.4516), (-0.3871, 0.4709), (-0.4089, 0.4918),
    (-0.4287, 0.5142), (-0.4465, 0.5365), (-0.4624, 0.5589), (-0.4743, 0.5827),
    (-0.4842, 0.6066), (-0.4921, 0.6319), (-0.4980, 0.6572), (-0.5000, 0.6841),
    (-0.4980, 0.7109), (-0.4960, 0.7377), (-0.4881, 0.7630), (-0.4782, 0.7884),
    (-0.4683, 0.8122), (-0.4525, 0.8346), (-0.4366, 0.8569), (-0.4168, 0.8778),
    (-0.3950, 0.8987), (-0.3554, 0.9255), (-0.3277, 0.9419),
    (-0.3020, 0.9553), (-0.2762, 0.9687), (-0.2446, 0.9762), (-0.2129, 0.9836),
    (-0.1812, 0.9911), (-0.1475, 0.9970), (-0.1119, 1.0015), (-0.0762, 1.0045),
    (-0.0406, 1.0060), (-0.0050, 1.0060), (0.0307, 1.0060), (0.0663, 1.0045),
    (0.1020, 1.0015), (0.1356, 0.9970), (0.1693, 0.9925), (0.2010, 0.9866),
    (0.2307, 0.9776), (0.2624, 0.9702), (0.2921, 0.9568), (0.3218, 0.9419),
    (0.3515, 0.9314), (0.3733, 0.9121), (0.3990, 0.8927), (0.4208, 0.8733),
    (0.4406, 0.8539), (0.4545, 0.8316), (0.4683, 0.8077), (0.4802, 0.7839),
    (0.4881, 0.7586), (0.4960, 0.7332), (0.5000, 0.7064), (0.5000, 0.6796),
    (0.4980, 0.6528), (0.4921, 0.6274), (0.4861, 0.6021), (0.4743, 0.5782),
    (0.4624, 0.5544), (0.4465, 0.5320), (0.4267, 0.5112), (0.4089, 0.4903),
    (0.3871, 0.4709), (0.3653, 0.4516), (0.3436, 0.4307), (0.3198, 0.4128),
    (0.2960, 0.3934), (0.2802, 0.3711), (0.2703, 0.3472), (0.2723, 0.3204),
    (0.2822, 0.2966), (0.2960, 0.2727), (0.3119, 0.2504), (0.3257, 0.2265),
    (0.3376, 0.2027), (0.3475, 0.1773), (0.3495, 0.1505), (0.3455, 0.1237),
    (0.3257, 0.1043), (0.2960, 0.1058), (0.2762, 0.1267), (0.2525, 0.1461),
    (0.2228, 0.1565), (0.1891, 0.1610), (0.1554, 0.1565), (0.1257, 0.1446),
    (0.1040, 0.1267), (0.0901, 0.1058), (0.0881, 0.0909),
)

# Traced from a transparent front-on Telecaster: slab body, broad bass shoulder,
# scooped treble cutaway and a compact upper horn beside the neck.
TELECASTER_OUTLINE = (
    (-0.0811, 0.0329), (-0.0955, 0.0592), (-0.1241, 0.0638), (-0.1885, 0.0366),
    (-0.2530, 0.0216), (-0.2804, 0.0000), (-0.3365, 0.0235), (-0.3747, 0.0404),
    (-0.4105, 0.0732), (-0.4308, 0.1127), (-0.4344, 0.1624), (-0.4272, 0.2085),
    (-0.3675, 0.3380), (-0.3544, 0.3981), (-0.3711, 0.4554), (-0.4857, 0.6667),
    (-0.5000, 0.7258), (-0.5000, 0.7850), (-0.4857, 0.8432), (-0.4523, 0.8948),
    (-0.4010, 0.9380), (-0.3353, 0.9718), (-0.2446, 0.9906), (-0.1002, 1.0019),
    (0.1289, 1.0000), (0.2566, 0.9878), (0.3341, 0.9671), (0.3902, 0.9418),
    (0.4403, 0.8986), (0.4845, 0.8366), (0.5000, 0.7869), (0.4845, 0.6667),
    (0.4582, 0.6047), (0.3771, 0.4648), (0.3592, 0.4113), (0.3663, 0.3465),
    (0.4177, 0.2479), (0.4368, 0.1869), (0.4391, 0.1268), (0.4236, 0.0817),
    (0.3926, 0.0488), (0.3592, 0.0357), (0.3401, 0.0357), (0.2983, 0.0573),
    (0.2601, 0.1399), (0.2041, 0.1859), (0.1695, 0.1953), (0.1325, 0.1925),
    (0.1074, 0.1784), (0.0907, 0.1540),
)

SG_POINTS = (
    (-0.075, 0.14), (-0.14, 0.08), (-0.24, 0.015), (-0.31, 0.015),
    (-0.36, 0.06), (-0.36, 0.14), (-0.32, 0.22), (-0.31, 0.32),
    (-0.34, 0.43), (-0.45, 0.57), (-0.47, 0.73), (-0.40, 0.88),
    (-0.24, 0.98), (0.0, 1.0), (0.24, 0.98), (0.40, 0.88),
    (0.47, 0.73), (0.45, 0.57), (0.34, 0.43), (0.31, 0.32),
    (0.32, 0.22), (0.36, 0.14), (0.36, 0.06), (0.31, 0.015),
    (0.24, 0.015), (0.14, 0.08), (0.075, 0.14),
)

JAZZMASTER_POINTS = (
    (-0.075, 0.13), (-0.16, 0.06), (-0.32, 0.015), (-0.42, 0.06),
    (-0.45, 0.16), (-0.43, 0.25), (-0.36, 0.32), (-0.33, 0.43),
    (-0.38, 0.55), (-0.52, 0.67), (-0.55, 0.82), (-0.48, 0.95),
    (-0.30, 1.02), (0.0, 1.0), (0.30, 1.02), (0.48, 0.95),
    (0.55, 0.82), (0.52, 0.67), (0.38, 0.55), (0.34, 0.43),
    (0.38, 0.32), (0.44, 0.22), (0.41, 0.12), (0.34, 0.06),
    (0.28, 0.08), (0.22, 0.15), (0.15, 0.21), (0.075, 0.13),
)

STRATOCASTER_POINTS = (
    (-0.075, 0.14), (-0.14, 0.07), (-0.24, 0.02), (-0.31, 0.025),
    (-0.36, 0.07), (-0.36, 0.15), (-0.31, 0.24), (-0.32, 0.35),
    (-0.33, 0.46), (-0.46, 0.56), (-0.50, 0.70), (-0.44, 0.88),
    (-0.28, 0.98), (0.0, 1.0), (0.28, 0.98), (0.44, 0.88),
    (0.50, 0.70), (0.46, 0.56), (0.33, 0.46), (0.32, 0.35),
    (0.31, 0.24), (0.36, 0.15), (0.36, 0.07), (0.31, 0.025),
    (0.24, 0.02), (0.14, 0.07), (0.075, 0.14),
)


def _smooth_outline(points, steps: int = 9):
    """Closed Catmull-Rom sampling for the hand-built body variants."""
    sampled = []
    count = len(points)
    for index in range(count):
        p0 = points[(index - 1) % count]
        p1 = points[index]
        p2 = points[(index + 1) % count]
        p3 = points[(index + 2) % count]
        for step in range(steps):
            t = step / steps
            t2, t3 = t * t, t * t * t
            sampled.append((
                0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t
                       + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                       + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3),
                0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t
                       + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                       + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3),
            ))
    return tuple(sampled)


BODY_OUTLINES = {
    "les_paul": LES_PAUL_OUTLINE,
    "telecaster": TELECASTER_OUTLINE,
    "sg": _smooth_outline(SG_POINTS),
    "jazzmaster": _smooth_outline(JAZZMASTER_POINTS),
    "stratocaster": _smooth_outline(STRATOCASTER_POINTS),
}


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


def render_guitar(
    width: int,
    height: int,
    kinds: list[str],
    background: str,
    body_style: str = "les_paul",
) -> Image.Image:
    """Render the selected body style, downsampled for clean curved edges."""
    scale = 4
    width = max(280, width)
    height = max(140, height)
    size = (width * scale, height * scale)
    image = Image.new("RGBA", size, (0, 0, 0, 0))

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

    outline = [body_point(x, y) for x, y in BODY_OUTLINES.get(body_style, LES_PAUL_OUTLINE)]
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

    bridge_y = top + bh * 0.70
    tail_y = top + bh * 0.785

    count = len(kinds)
    if count == 1:
        slots = (0.47,)
    elif count == 2:
        slots = (0.37, 0.54)
    elif count == 3:
        slots = (0.33, 0.45, 0.57)
    else:
        slots = (0.30, 0.39, 0.48, 0.57)
    slots = slots[-max(1, min(count, 4)):]

    for slot, kind in zip(slots, kinds):
        dual = kind in DUAL_PICKUPS
        pw = min(bw * 0.40, 44)
        ph = pw * (0.34 if dual else 0.22)
        if count == 3:
            ph = min(ph, bh * 0.085)
        elif count >= 4:
            ph = min(ph, bh * 0.065)
        py = top + bh * slot
        left, right = cx - pw / 2, cx + pw / 2
        upper, lower = py - ph / 2, py + ph / 2
        # One mounting ring and one pickup cover. Dual coils are horizontal
        # rows inside this single rectangle, never separate side-by-side units.
        rounded(draw, (left - 1.4, upper - 1.4, right + 1.4, lower + 1.4), 1.8,
                fill="#d8c8a8", outline="#4c3825", width=max(1, int(scale * 0.8)))
        rounded(draw, (left, upper, right, lower), 1.2,
                fill="#403c35", outline="#1e1914", width=max(1, int(scale * 0.8)))
        if dual:
            middle = py
            rounded(draw, (left + 1.6, upper + 1.6, right - 1.6, middle - 0.5), 0.8,
                    fill="#c8c0af")
            rounded(draw, (left + 1.6, middle + 0.5, right - 1.6, lower - 1.6), 0.8,
                    fill="#ddd3bf")
            line(draw, [(left + 1.8, middle), (right - 1.8, middle)], "#6a6255", 0.6)
            rows = (upper + ph * 0.28, lower - ph * 0.28)
        else:
            rounded(draw, (left + 1.2, upper + 1.2, right - 1.2, lower - 1.2), 0.8,
                    fill="#e2d5bb")
            rows = (py,)
        for row_y in rows:
            for pole in range(6):
                x = cx + (pole - 2.5) * pw * 0.125
                radius = max(0.7, pw * 0.014)
                draw.ellipse(((x - radius) * scale, (row_y - radius) * scale,
                              (x + radius) * scale, (row_y + radius) * scale),
                             fill="#56534c", outline="#ece2ca", width=max(1, scale // 3))
        for side in (-1, 1):
            sx = cx + side * (pw / 2 - 2.0)
            draw.ellipse(((sx - 0.55) * scale, (py - 0.55) * scale,
                          (sx + 0.55) * scale, (py + 0.55) * scale), fill="#766a56")

    # Strings sit above the pickup covers and terminate over the tailpiece.
    for index in range(6):
        offset = (index - 2.5) / 2.5
        line(draw, [(cx + offset * nut_width * 0.38, head_top + 4),
                    (cx + offset * bw * 0.145, tail_y)], "#e3d1a9", 0.6 + index * 0.055)

    # Tune-o-matic bridge and separate stop tailpiece.
    rounded(draw, (cx - bw * 0.19, bridge_y - 3.0, cx + bw * 0.19, bridge_y + 3.0), 1.5,
            fill="#c9bda5", outline="#4b3c29", width=max(1, int(scale * 0.8)))
    for saddle in range(6):
        x = cx + (saddle - 2.5) * bw * 0.056
        rounded(draw, (x - 1.2, bridge_y - 1.7, x + 1.2, bridge_y + 1.7), 0.4, fill="#6d6252")
    rounded(draw, (cx - bw * 0.17, tail_y - 2.6, cx + bw * 0.17, tail_y + 2.6), 2.0,
            fill="#b9ad97", outline="#4b3c29", width=max(1, int(scale * 0.8)))
    line(draw, [(cx - bw * 0.13, tail_y - 0.8), (cx + bw * 0.13, tail_y - 0.8)], "#e4d7bd", 0.6)

    # Four amber control knobs on the lower treble bout.
    for index, (dx, dy) in enumerate(((0.28, 0.73), (0.35, 0.83), (0.19, 0.82), (0.25, 0.92))):
        x, y = body_point(dx, dy)
        radius = max(3.4, bw * 0.038)
        draw.ellipse(((x - radius) * scale, (y - radius) * scale,
                      (x + radius) * scale, (y + radius) * scale),
                     fill="#b98642" if index % 2 == 0 else "#d1ad6b",
                     outline="#3b2818", width=max(1, int(scale * 0.8)))
        draw.ellipse(((x - radius * 0.68) * scale, (y - radius * 0.68) * scale,
                      (x + radius * 0.68) * scale, (y + radius * 0.68) * scale),
                     outline="#e0bd7b", width=max(1, scale // 2))
        line(draw, [(x, y - radius * 0.6), (x, y - radius * 0.1)], "#3a2819", 0.8)

    # Rhythm/lead selector on the upper bass bout and a side output jack.
    sx, sy = body_point(-0.285, 0.225)
    draw.ellipse(((sx - 4) * scale, (sy - 4) * scale, (sx + 4) * scale, (sy + 4) * scale),
                 fill="#c5ae7c", outline="#49331e", width=scale)
    line(draw, [(sx, sy), (sx + 1, sy - 7)], "#e8ddc3", 2)
    jx, jy = body_point(0.37, 0.91)
    draw.ellipse(((jx - 3.5) * scale, (jy - 3.5) * scale, (jx + 3.5) * scale, (jy + 3.5) * scale),
                 fill="#241a12", outline="#c6a675", width=scale)

    preview = image.resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), background)
    canvas.paste(preview, (0, 0), preview.getchannel("A"))
    return canvas
