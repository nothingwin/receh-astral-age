"""Generator for the make.fun 'Astral Age Sprint' entry video.

Builds video.mp4 from nothing but code: a 60-second vertical pilot for
an 80s New Age space-magic fantasy series, in eight scenes, one per
sigil of the Astral Age. A hooded traveller crosses a nebula plain,
lights the sigils one by one, and opens the great chrome gate; the
title card closes the pilot. Every visual is drawn with PIL (nebula
fields, chrome geometry, glowing sigils, the traveller silhouette) and
every sound is synthesised with numpy (synth pads, a pentatonic
arpeggio, a sub drone) — original characters, original visuals,
original sound, nothing borrowed.

Run:  python3 make_video.py   (needs Pillow, numpy, ffmpeg, ffprobe)
It writes video.mp4 beside this file; keyframes.jpg is then made from
it with the exact commands printed in the kit's RULES.txt.
"""

import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 720, 1280
FPS = 24
SCENE = 7.5                      # seconds per scene
N_SCENES = 8
DUR = SCENE * N_SCENES           # 60 seconds
FRAMES = int(FPS * DUR)
SEED = 1986                      # the year the series would have aired

rng = np.random.default_rng(SEED)

FONT_SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def lerp(a, b, t):
    return a + (b - a) * t


def vgrad(size, top, bottom):
    """Vertical two-stop gradient as an RGB image."""
    w, h = size
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    top = np.array(top, dtype=np.float32)[None, None, :]
    bottom = np.array(bottom, dtype=np.float32)[None, None, :]
    arr = (top * (1 - t) + bottom * t).astype(np.uint8)
    arr = np.repeat(arr, w, axis=1)
    return Image.fromarray(arr, "RGB")


def chrome(size):
    """The 80s chrome gradient: ice white, sky steel, deep blue base."""
    w, h = size
    stops = [
        (0.00, (28, 34, 84)),
        (0.38, (96, 128, 196)),
        (0.47, (235, 246, 255)),
        (0.52, (255, 255, 255)),
        (0.58, (150, 178, 226)),
        (0.75, (58, 74, 138)),
        (1.00, (16, 20, 52)),
    ]
    ys = np.linspace(0.0, 1.0, h)
    arr = np.zeros((h, 3), dtype=np.float32)
    for (y0, c0), (y1, c1) in zip(stops, stops[1:]):
        m = (ys >= y0) & (ys <= y1)
        t = (ys[m] - y0) / max(y1 - y0, 1e-6)
        for ch in range(3):
            arr[m, ch] = c0[ch] * (1 - t) + c1[ch] * t
    arr = np.repeat(arr[:, None, :], w, axis=1)
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def chrome_shape(size, draw_fn):
    """Render a mask via draw_fn(ImageDraw) and fill it with chrome."""
    mask = Image.new("L", size, 0)
    d = ImageDraw.Draw(mask)
    draw_fn(d)
    out = Image.new("RGBA", size, (0, 0, 0, 0))
    out.paste(chrome(size), (0, 0), mask)
    # bright horizon streak, the airbrush signature of 80s chrome
    streak = Image.new("RGBA", size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(streak)
    y = int(size[1] * 0.52)
    sd.rectangle([0, y - 2, size[0], y + 2], fill=(255, 255, 255, 190))
    out.alpha_composite(streak.filter(ImageFilter.GaussianBlur(1.2)))
    out.putalpha(Image.composite(out.split()[3], Image.new("L", size, 0),
                                 mask))
    return out


def glow_disc(radius, color, peak=255):
    """A radial glow sprite (RGBA), white-hot centre fading out."""
    r = radius
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    dist = np.sqrt(xx ** 2 + yy ** 2) / r
    alpha = np.clip(1 - dist, 0, 1) ** 2.2 * peak
    arr = np.zeros((2 * r + 1, 2 * r + 1, 4), dtype=np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2] = color
    arr[..., 3] = alpha.astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def paste_glow(base, sprite, cx, cy, scale=1.0, alpha=1.0):
    s = sprite
    if scale != 1.0:
        s = s.resize((max(2, int(s.width * scale)),
                      max(2, int(s.height * scale))), Image.BILINEAR)
    if alpha < 1.0:
        a = s.split()[3].point(lambda v: int(v * alpha))
        s = s.copy()
        s.putalpha(a)
    base.alpha_composite(s, (int(cx - s.width / 2), int(cy - s.height / 2)))


def starfield(w, h, n, seed, bright=255):
    r = np.random.default_rng(seed)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for _ in range(n):
        x, y = r.integers(0, w), r.integers(0, h)
        b = int(r.integers(60, bright))
        rad = 1 if r.random() < 0.8 else 2
        d.ellipse([x - rad, y - rad, x + rad, y + rad],
                  fill=(230, 238, 255, b))
        if r.random() < 0.05:  # cross sparkle
            L = int(r.integers(5, 11))
            d.line([x - L, y, x + L, y], fill=(200, 220, 255, b // 2))
            d.line([x, y - L, x, y + L], fill=(200, 220, 255, b // 2))
    return img


def nebula(w, h, base_top, base_bottom, blobs, seed):
    """Layered soft colour clouds over a graded sky."""
    img = vgrad((w, h), base_top, base_bottom).convert("RGBA")
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    r = np.random.default_rng(seed)
    for color, count, rmin, rmax, alpha in blobs:
        for _ in range(count):
            cx, cy = r.integers(0, w), r.integers(0, int(h * 0.85))
            rad = int(r.integers(rmin, rmax))
            d.ellipse([cx - rad, cy - int(rad * 0.62), cx + rad,
                       cy + int(rad * 0.62)], fill=color + (alpha,))
    layer = layer.filter(ImageFilter.GaussianBlur(46))
    img.alpha_composite(layer)
    return img


def traveller(height, staff=True, raise_staff=False):
    """The hooded traveller, a back-view silhouette sprite (RGBA).

    Cloak, hood and staff only: an icon, not a portrait — the same
    figure in every scene, so the stills read as one character.
    Drawn at 4x and downscaled for clean edges.
    """
    S = 4
    w, h = height * 0.62, height
    W4, H4 = int(w * S), int(h * S)
    img = Image.new("RGBA", (W4, H4), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = W4 // 2
    ink = (10, 8, 24, 255)
    # cloak: a tall bell from the shoulders to a soft hem
    top_y, hem_y = int(H4 * 0.16), int(H4 * 0.985)
    half_top, half_hem = int(W4 * 0.16), int(W4 * 0.46)
    d.polygon([(cx - half_top, top_y), (cx + half_top, top_y),
               (cx + half_hem, hem_y), (cx - half_hem, hem_y)], fill=ink)
    d.ellipse([cx - half_hem, hem_y - int(H4 * 0.03),
               cx + half_hem, hem_y + int(H4 * 0.03)], fill=ink)
    # hood: a round cowl with a dark face hollow
    hr = int(W4 * 0.185)
    hy = int(H4 * 0.115)
    d.ellipse([cx - hr, hy - hr, cx + hr, hy + hr], fill=ink)
    d.ellipse([cx - int(hr * 0.58), hy - int(hr * 0.42),
               cx + int(hr * 0.58), hy + int(hr * 0.75)],
              fill=(2, 2, 8, 255))
    # rim light: a thin cyan edge down the left side
    rim = (140, 230, 255, 200)
    d.line([(cx - half_top, top_y), (cx - half_hem, hem_y)],
           fill=rim, width=int(2.2 * S))
    d.arc([cx - hr, hy - hr, cx + hr, hy + hr], start=95, end=215,
          fill=rim, width=int(2.2 * S))
    # clasp: one gold point at the throat
    cr = int(0.016 * H4)
    d.ellipse([cx - cr, int(H4 * 0.185) - cr, cx + cr,
               int(H4 * 0.185) + cr], fill=(255, 205, 92, 255))
    if staff:
        sx = cx + int(W4 * 0.335)
        if raise_staff:
            x0, y0 = cx + int(W4 * 0.10), int(H4 * 0.30)
            x1, y1 = cx + int(W4 * 0.44), int(H4 * 0.015)
            d.line([x0, y0, x1, y1], fill=ink, width=int(3.4 * S))
            orb = (x1, y1)
        else:
            d.line([sx, int(H4 * 0.03), sx, int(H4 * 0.97)],
                   fill=ink, width=int(3.4 * S))
            orb = (sx, int(H4 * 0.03))
        paste_glow(img, glow_disc(int(H4 * 0.055), (150, 235, 255), 230),
                   orb[0], orb[1])
        orr = int(H4 * 0.02)
        d.ellipse([orb[0] - orr, orb[1] - orr, orb[0] + orr,
                   orb[1] + orr], fill=(225, 250, 255, 255))
    return img.resize((int(w), int(h)), Image.LANCZOS)


def sigil(kind, size, color=(255, 205, 92), width=None):
    """One sigil of the Astral Age, line art on transparency (RGBA)."""
    S = 4
    img = Image.new("RGBA", (size * S, size * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    w = width or max(3, size // 42)
    wS = w * S
    c = size * S / 2
    R = size * S * 0.40
    col = color + (255,)

    def star(cx, cy, r, points=5, rot=-90):
        pts = []
        for i in range(points * 2):
            rr = r if i % 2 == 0 else r * 0.44
            a = math.radians(rot + i * 180 / points)
            pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
        d.polygon(pts, outline=col, width=wS)

    if kind == "triangle":
        pts = [(c, c - R), (c - R * 0.87, c + R * 0.62),
               (c + R * 0.87, c + R * 0.62)]
        d.polygon(pts, outline=col, width=wS)
        d.ellipse([c - R * 0.2, c + R * 0.12, c + R * 0.2, c + R * 0.52],
                  outline=col, width=wS)
    elif kind == "pyramid_eye":
        pts = [(c, c - R), (c - R, c + R * 0.8), (c + R, c + R * 0.8)]
        d.polygon(pts, outline=col, width=wS)
        d.ellipse([c - R * 0.3, c - R * 0.05, c + R * 0.3, c + R * 0.45],
                  outline=col, width=wS)
        d.ellipse([c - R * 0.09, c + R * 0.11, c + R * 0.09,
                   c + R * 0.29], fill=col)
    elif kind == "wheel":
        d.ellipse([c - R, c - R, c + R, c + R], outline=col, width=wS)
        d.ellipse([c - R * 0.66, c - R * 0.66, c + R * 0.66,
                   c + R * 0.66], outline=col, width=wS)
        for i in range(8):
            a = math.radians(i * 45)
            d.line([c + R * 0.66 * math.cos(a), c + R * 0.66 * math.sin(a),
                    c + R * math.cos(a), c + R * math.sin(a)],
                   fill=col, width=wS)
        star(c, c, R * 0.4)
    elif kind == "diamond":
        d.polygon([(c, c - R), (c + R * 0.62, c), (c, c + R),
                   (c - R * 0.62, c)], outline=col, width=wS)
        d.line([c - R * 0.62, c - R * 0.28, c + R * 0.62, c - R * 0.28],
               fill=col, width=wS)
        d.line([c, c - R, c, c + R], fill=col, width=wS)
    elif kind == "torus_star":
        d.ellipse([c - R, c - R, c + R, c + R], outline=col, width=wS * 2)
        star(c, c, R * 0.55)
    elif kind == "crescent":
        d.arc([c - R, c - R, c + R, c + R], start=62, end=298,
              fill=col, width=wS * 2)
        star(c + R * 0.42, c - R * 0.1, R * 0.34, points=4)
    elif kind == "sun":
        d.ellipse([c - R * 0.34, c - R * 0.34, c + R * 0.34,
                   c + R * 0.34], outline=col, width=wS)
        for i in range(12):
            a = math.radians(i * 30)
            d.line([c + R * 0.52 * math.cos(a), c + R * 0.52 * math.sin(a),
                    c + R * 0.92 * math.cos(a), c + R * 0.92 * math.sin(a)],
                   fill=col, width=wS)
    elif kind == "key":
        d.ellipse([c - R * 0.52, c - R * 0.95, c + R * 0.52,
                   c + R * 0.09], outline=col, width=wS)
        d.line([c, c + R * 0.09, c, c + R * 0.95], fill=col, width=wS)
        d.line([c, c + R * 0.55, c + R * 0.4, c + R * 0.55],
               fill=col, width=wS)
        d.line([c, c + R * 0.9, c + R * 0.4, c + R * 0.9],
               fill=col, width=wS)
    img = img.resize((size, size), Image.LANCZOS)
    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    glow.alpha_composite(img)
    glow = glow.filter(ImageFilter.GaussianBlur(size / 26))
    glow.alpha_composite(img)
    return glow


SIGILS = ["triangle", "pyramid_eye", "wheel", "diamond",
          "torus_star", "crescent", "sun", "key"]


def cloud_sea(w, h, y0, tint, seed):
    """A sea of soft clouds from y0 down, on transparency."""
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    r = np.random.default_rng(seed)
    for _ in range(90):
        cx = r.integers(-40, w + 40)
        cy = int(y0 + (r.random() ** 1.6) * (h - y0))
        rad = int(r.integers(50, 170))
        d.ellipse([cx - rad, cy - int(rad * 0.34), cx + rad,
                   cy + int(rad * 0.34)], fill=tint)
    layer = layer.filter(ImageFilter.GaussianBlur(18))
    base = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bd = ImageDraw.Draw(base)
    bd.rectangle([0, y0 + 26, w, h], fill=tint[:3] + (120,))
    base = base.filter(ImageFilter.GaussianBlur(24))
    base.alpha_composite(layer)
    return base


def chrome_ring(size, thickness):
    def draw(d):
        t = thickness
        d.ellipse([t, t, size - t, size - t], outline=255, width=t * 2)
    return chrome_shape((size, size), draw)


def title_layer():
    """'ASTRAL AGE' in letterspaced chrome, with a gold subtitle."""
    img = Image.new("RGBA", (W, 300), (0, 0, 0, 0))
    text = "ASTRAL AGE"
    font = ImageFont.truetype(FONT_SERIF, 74)
    tracking = 9
    widths = []
    tmp = ImageDraw.Draw(img)
    for ch in text:
        widths.append(tmp.textlength(ch, font=font) if ch != " " else 34)
    total = sum(widths) + tracking * (len(text) - 1)
    mask = Image.new("L", (W, 300), 0)
    md = ImageDraw.Draw(mask)
    x = (W - total) / 2
    for ch, wd in zip(text, widths):
        if ch != " ":
            md.text((x, 58), ch, font=font, fill=255)
        x += wd + tracking
    img.paste(chrome((W, 300)), (0, 0), mask)
    d = ImageDraw.Draw(img)
    sub = "A  PILOT  IN  EIGHT  SIGILS"
    sfont = ImageFont.truetype(FONT_SANS, 27)
    sw = d.textlength(sub, font=sfont)
    d.text(((W - sw) / 2, 196), sub, font=sfont, fill=(255, 205, 92, 255))
    d.line([W / 2 - 210, 182, W / 2 + 210, 182],
           fill=(255, 205, 92, 160), width=2)
    return img


def scene_bg(idx):
    """The still background of scene idx (720x1280 RGBA)."""
    skies = [
        ((24, 10, 54), (8, 6, 26), [((196, 44, 158), 26, 90, 260, 66),
                                    ((38, 198, 218), 18, 70, 200, 52),
                                    ((255, 170, 60), 8, 60, 150, 40)]),
        ((8, 30, 52), (6, 8, 30), [((30, 190, 200), 24, 90, 250, 58),
                                   ((150, 60, 220), 16, 80, 220, 48),
                                   ((255, 205, 92), 6, 50, 130, 36)]),
        ((30, 12, 60), (10, 6, 28), [((220, 80, 180), 22, 90, 260, 60),
                                     ((255, 170, 60), 14, 70, 200, 55),
                                     ((60, 120, 240), 12, 70, 190, 44)]),
        ((10, 16, 58), (6, 6, 26), [((70, 120, 255), 22, 90, 250, 55),
                                     ((38, 198, 218), 18, 80, 220, 55),
                                     ((190, 80, 230), 12, 70, 180, 44)]),
        ((26, 8, 44), (8, 5, 22), [((210, 50, 160), 26, 90, 260, 62),
                                   ((120, 60, 230), 16, 80, 210, 50),
                                   ((255, 120, 90), 8, 60, 150, 40)]),
        ((8, 26, 54), (5, 8, 28), [((38, 198, 218), 24, 90, 250, 60),
                                   ((90, 90, 240), 16, 80, 210, 50),
                                   ((255, 205, 92), 6, 50, 130, 38)]),
        ((14, 10, 48), (6, 5, 22), [((255, 170, 60), 18, 80, 230, 55),
                                     ((150, 60, 220), 18, 80, 220, 50),
                                     ((220, 60, 130), 10, 70, 180, 44)]),
        ((26, 12, 58), (8, 6, 26), [((255, 190, 80), 22, 90, 250, 62),
                                     ((210, 60, 170), 18, 80, 220, 55),
                                     ((38, 198, 218), 12, 70, 190, 46)]),
    ]
    top, bottom, blobs = skies[idx]
    img = nebula(W, H, top, bottom,
                 [(c, n, a, b, al) for c, n, a, b, al in blobs],
                 seed=SEED + idx * 7)
    img.alpha_composite(starfield(W, H, 520, SEED + 100 + idx))
    d = ImageDraw.Draw(img)
    if idx == 0:      # the Arrival: colossal ring over a cloud sea
        img.alpha_composite(cloud_sea(W, H, 800, (196, 170, 235, 88),
                                      SEED + 1))
        ring = chrome_ring(620, 26)
        img.alpha_composite(ring, (50, 180))
        paste_glow(img, glow_disc(215, (120, 220, 255), 120), 360, 490)
        paste_glow(img, glow_disc(120, (230, 250, 255), 150), 360, 490)
    elif idx == 1:    # the Triangle, over a chrome plain
        plain = vgrad((W, 460), (120, 130, 190), (24, 26, 64))
        img.paste(plain, (0, 820))
        d.line([0, 820, W, 820], fill=(235, 246, 255, 220), width=3)
        d.line([0, 826, W, 826], fill=(120, 160, 230, 120), width=2)
    elif idx == 2:    # the Pyramid
        pyr = chrome_shape((680, 620), lambda dd: dd.polygon(
            [(340, 10), (660, 610), (20, 610)], fill=255))
        img.alpha_composite(pyr, (20, 300))
        paste_glow(img, glow_disc(90, (255, 190, 80), 200), 360, 300)
        img.alpha_composite(cloud_sea(W, H, 880, (210, 180, 240, 92),
                                      SEED + 2))
    elif idx == 3:    # the Wheel in the sky
        img.alpha_composite(cloud_sea(W, H, 900, (170, 190, 245, 88),
                                      SEED + 3))
        rock = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        rd = ImageDraw.Draw(rock)
        rd.polygon([(250, 1280), (300, 1030), (430, 1030), (480, 1280)],
                   fill=(12, 10, 30, 255))
        img.alpha_composite(rock)
    elif idx == 4:    # the Obelisks
        img.alpha_composite(cloud_sea(W, H, 860, (205, 165, 235, 86),
                                      SEED + 4))
        for x, top_y in ((140, 430), (360, 360), (580, 430)):
            ob = chrome_shape((64, 640), lambda dd: dd.polygon(
                [(10, 26), (54, 26), (64, 640), (0, 640)], fill=255))
            img.alpha_composite(ob, (x - 32, top_y))
            cap = Image.new("RGBA", (64, 30), (0, 0, 0, 0))
            cd = ImageDraw.Draw(cap)
            cd.polygon([(10, 28), (54, 28), (32, 2)],
                       fill=(255, 205, 92, 255))
            img.alpha_composite(cap, (x - 32, top_y - 2))
            paste_glow(img, glow_disc(46, (255, 205, 92), 190), x, top_y)
        d.line([140, 430, 360, 360], fill=(255, 215, 120, 170), width=4)
        d.line([360, 360, 580, 430], fill=(255, 215, 120, 170), width=4)
        d.line([580, 430, 140, 430], fill=(255, 215, 120, 120), width=3)
    elif idx == 5:    # the Torus Gate
        img.alpha_composite(cloud_sea(W, H, 840, (175, 200, 250, 88),
                                      SEED + 5))
        ring = chrome_ring(520, 34)
        img.alpha_composite(ring, (100, 250))
        paste_glow(img, glow_disc(170, (140, 230, 255), 170), 360, 510)
    elif idx == 6:    # the Eclipse
        paste_glow(img, glow_disc(300, (255, 180, 70), 190), 360, 470)
        d.ellipse([150, 260, 570, 680], fill=(6, 5, 16, 255))
        d.ellipse([150, 260, 570, 680], outline=(240, 248, 255, 255),
                  width=5)
        d.ellipse([168, 278, 552, 662], outline=(255, 205, 92, 160),
                  width=3)
        hill = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        hd = ImageDraw.Draw(hill)
        hd.polygon([(0, 1280), (0, 1060), (240, 980), (480, 1010),
                    (720, 1090), (720, 1280)], fill=(10, 8, 24, 255))
        img.alpha_composite(hill)
    elif idx == 7:    # the Opening
        img.alpha_composite(cloud_sea(W, H, 810, (215, 185, 240, 92),
                                      SEED + 6))
        ring = chrome_ring(600, 26)
        img.alpha_composite(ring, (60, 200))
        paste_glow(img, glow_disc(265, (255, 214, 110), 235), 360, 500)
        paste_glow(img, glow_disc(170, (255, 246, 220), 255), 360, 500)
    return img


def scene_sprites(idx):
    """Animated overlays of scene idx: (kind, image, cx, cy) tuples."""
    out = []
    gold = (255, 205, 92)
    cyan = (150, 235, 255)
    if idx == 0:
        out.append(("trav", traveller(430), 360, 1005))
    elif idx == 1:
        out.append(("sigil", sigil("triangle", 340, gold), 360, 430))
        out.append(("trav", traveller(390), 285, 1015))
        out.append(("reflect", None, 0, 0))
    elif idx == 2:
        out.append(("sigil", sigil("sun", 130, gold), 360, 300))
        out.append(("trav", traveller(215), 205, 1105))
    elif idx == 3:
        out.append(("sigil", sigil("wheel", 560, cyan), 360, 460))
        out.append(("trav", traveller(300, raise_staff=True), 360, 905))
    elif idx == 4:
        out.append(("sigil", sigil("diamond", 170, gold), 360, 620))
        out.append(("trav", traveller(360), 360, 1025))
    elif idx == 5:
        out.append(("sigil", sigil("torus_star", 300, cyan), 360, 510))
        out.append(("trav", traveller(400), 360, 1045))
    elif idx == 6:
        out.append(("trav", traveller(330, raise_staff=True), 360, 880))
        out.append(("beam", None, 0, 0))
    elif idx == 7:
        ring = []
        for i, kind in enumerate(SIGILS):
            a = math.radians(-90 + i * 45)
            ring.append((int(360 + 302 * math.cos(a)),
                         int(500 + 302 * math.sin(a))))
        for (x, y), kind in zip(ring, SIGILS):
            out.append(("sigil", sigil(kind, 92, gold), x, y))
        out.append(("trav", traveller(470, raise_staff=True), 360, 1015))
        out.append(("title", title_layer(), 360, 1090))
    return out


TWINKLES = [starfield(W, H, 90, SEED + 900 + i, bright=190)
            for i in range(3)]
VIGNETTE = Image.new("RGBA", (W, H), (0, 0, 0, 0))
_vd = ImageDraw.Draw(VIGNETTE)
for i in range(90):
    _vd.rectangle([i, i, W - i, H - i], outline=(0, 0, 0, 2))
VIGNETTE = VIGNETTE.filter(ImageFilter.GaussianBlur(60))


def render_frame(idx, t):
    """Frame of scene idx at scene-local time t (seconds)."""
    img = scene_bg(idx).copy()
    img.alpha_composite(TWINKLES[int(t * FPS) % 3])
    pulse = 0.86 + 0.14 * math.sin(2 * math.pi * t / 3.0)
    bob = int(3 * math.sin(2 * math.pi * t / 2.4))
    for kind, spr, cx, cy in scene_sprites(idx):
        if kind == "beam":
            d = ImageDraw.Draw(img)
            a = int(130 + 110 * pulse)
            d.line([450, 720, 388, 512], fill=(255, 220, 130, a), width=7)
            d.line([450, 720, 388, 512], fill=(255, 246, 220, a),
                   width=2)
            paste_glow(img, glow_disc(70, (255, 205, 92), 170), 388, 512)
            continue
        if kind == "reflect":
            # the chrome plain mirrors the sigil and the traveller
            for kind2, spr2, cx2, cy2 in scene_sprites(idx):
                if kind2 == "trav":
                    # only the traveller mirrors, at his hem; the
                    # floating sigil's reflection crossed his body
                    # and read as a stray wireframe, so it was cut
                    mirror = 1210
                    flip = spr2.transpose(Image.FLIP_TOP_BOTTOM)
                    flip.putalpha(flip.split()[3].point(
                        lambda v: int(v * 0.30)))
                    img.alpha_composite(
                        flip, (cx2 - flip.width // 2,
                               2 * mirror - (cy2 + flip.height // 2)))
            continue
        if kind == "sigil":
            s = spr
            a = s.split()[3].point(lambda v: int(v * pulse))
            s = s.copy()
            s.putalpha(a)
            img.alpha_composite(s, (cx - s.width // 2, cy - s.height // 2))
        elif kind == "trav":
            img.alpha_composite(spr, (cx - spr.width // 2,
                                      cy - spr.height // 2 + bob))
        elif kind == "title":
            fade = min(1.0, max(0.0, (t - 2.2) / 1.6))
            s = spr.copy()
            s.putalpha(s.split()[3].point(lambda v: int(v * fade)))
            img.alpha_composite(s, (cx - s.width // 2, cy - s.height // 2))
    # scene-boundary fades: a retro serial dip to black
    edge = min(t, SCENE - t)
    if edge < 0.35:
        black = Image.new("RGBA", (W, H), (0, 0, 0, 255))
        img = Image.blend(img, black, 1 - edge / 0.35)
    img.alpha_composite(VIGNETTE)
    return img.convert("RGB")


import functools

scene_bg = functools.lru_cache(maxsize=None)(scene_bg)
scene_sprites = functools.lru_cache(maxsize=None)(scene_sprites)


def synth_audio(path):
    """Original synth score: pads, a sub drone and a pentatonic arp."""
    sr = 44100
    n = int(DUR * sr)
    t = np.arange(n) / sr
    mix = np.zeros(n, dtype=np.float64)
    # chord per scene: Am(add9) Fmaj7 Cmaj7 G6, twice through
    chords = [
        [110.00, 164.81, 220.00, 246.94, 329.63],
        [87.31, 130.81, 174.61, 220.00, 329.63],
        [130.81, 196.00, 261.63, 329.63, 493.88],
        [98.00, 146.83, 196.00, 293.66, 392.00],
    ]
    for s in range(N_SCENES):
        freqs = chords[s % 4]
        start = int(s * SCENE * sr)
        seg = int(SCENE * sr)
        tt = np.arange(seg) / sr
        env = np.minimum(1.0, tt / 1.6) * np.minimum(1.0,
                                                     (SCENE - tt) / 1.6)
        env = np.clip(env, 0, 1)
        for f in freqs:
            for det in (1.0, 1.0016):
                mix[start:start + seg] += (
                    np.sin(2 * np.pi * f * det * tt) * env * 0.028)
    # sub drone on A1, breathing slowly
    mix += np.sin(2 * np.pi * 55.0 * t) * 0.10 * (
        0.75 + 0.25 * np.sin(2 * np.pi * t / 16.0))
    # pentatonic arpeggio, one soft ping every 0.75 s
    scale = [440.00, 523.25, 587.33, 659.25, 783.99, 880.00]
    r = np.random.default_rng(SEED + 5)
    for step in range(int(DUR / 0.75)):
        f = scale[int(r.integers(0, len(scale)))]
        start = int(step * 0.75 * sr)
        seg = int(0.7 * sr)
        tt = np.arange(seg) / sr
        note = np.sin(2 * np.pi * f * tt) * np.exp(-tt * 5.5) * 0.055
        mix[start:start + seg] += note
    # a bell at each scene change: the next sigil lights
    for s in range(1, N_SCENES):
        f = chords[s % 4][0] * 4
        start = int(s * SCENE * sr)
        seg = int(1.4 * sr)
        tt = np.arange(seg) / sr
        bell = (np.sin(2 * np.pi * f * tt)
                + 0.4 * np.sin(2 * np.pi * f * 2.76 * tt)) \
            * np.exp(-tt * 3.2) * 0.06
        mix[start:start + seg] += bell
    mix *= 0.9 / max(1e-9, np.max(np.abs(mix)))
    fade = int(2.0 * sr)
    mix[-fade:] *= np.linspace(1.0, 0.0, fade)
    pcm = (mix * 32767).astype("<i2")
    import wave
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main():
    audio = os.path.join(HERE, "_score.wav")
    synth_audio(audio)
    out = os.path.join(HERE, "video.mp4")
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
           f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", audio,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-preset", "fast", "-c:a", "aac", "-b:a", "128k",
           "-shortest", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for idx in range(N_SCENES):
        for f in range(int(FPS * SCENE)):
            frame = render_frame(idx, f / FPS)
            proc.stdin.write(frame.tobytes())
        print(f"scene {idx + 1}/{N_SCENES} rendered", flush=True)
    proc.stdin.close()
    proc.wait()
    os.remove(audio)
    print("wrote", out)


if __name__ == "__main__":
    sys.exit(main())
