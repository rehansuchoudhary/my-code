"""Grow a bouquet out of a sentence, letter by letter, from the ground up."""
import math
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

SEED = 7
# the mood of a film: every flower file may change these
AIR = dict(seed=SEED, dim=(0.72, 0.22, 0.40), pale=(1.0, 0.70, 0.86), wide=1.0, tall=1.0)
TONES = dict(comment=(105, 98, 112), string=(255, 160, 196), number=(255, 196, 160),
             keyword=(255, 74, 142), name=(255, 214, 228), operator=(190, 130, 160),
             line=(58, 20, 38))

W, H, STAGE_H = 1080, 1920, 1280
FPS, SECONDS = 30, 15.0
SS = 1                      # extra sharpness; the lens samples already smooth edges
FOCAL = 1900.0
GOLDEN = math.pi * (3 - math.sqrt(5))
CELL_H, CELL_W = 0.036, 0.021


def font_file(*names):
    """The first of these fonts that this computer has: Windows, Mac, Linux."""
    for name in names:
        try:
            return ImageFont.truetype(name, 20).path
        except OSError:
            pass


FONT = font_file("consolab.ttf", "Menlo.ttc", "DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf")
FONT_CODE = font_file("consola.ttf", "Menlo.ttc", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf")
if not FONT or not FONT_CODE:
    raise SystemExit("no monospace font found: set FONT and FONT_CODE in bloom.py to a .ttf file")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def T(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=DEV)


def smooth(a, b, x):
    x = min(max((x - a) / (b - a), 0.0), 1.0)
    return x * x * (3 - 2 * x)


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


# ---- letters ----
LOVE = ["i love you", "te amo", "愛してる", "je t'aime", "я тебя люблю", "ti amo", "사랑해",
        "ich liebe dich", "我爱你", "seni seviyorum", "σ'αγαπώ", "ฉันรักเธอ", "eu te amo",
        "ik hou van jou", "jag älskar dig", "kocham cię", "te iubesc", "miluji tě"]
ANY = ("Arial Unicode.ttf", "NotoSansCJK-Bold.ttc", "NotoSansCJK-Regular.ttc")
FACES = [((0x0E00, 0x0E7F), font_file("LeelaUIb.ttf", "Arial Unicode.ttf", "NotoSansThai-Bold.ttf"), 0.76),
         ((0x3040, 0x30FF), font_file("YuGothB.ttc", *ANY), 0.84),
         ((0x4E00, 0x9FFF), font_file("msyhbd.ttc", *ANY), 0.84),
         ((0xAC00, 0xD7AF), font_file("malgunbd.ttf", *ANY), 0.84)]
SIDES = 1000                # a cell stores two letters: front + SIDES * back


def face(c):
    """Which font can write this letter, and how large."""
    for (lo, hi), name, size in FACES:
        if lo <= ord(c[0]) <= hi:
            return name or FONT, size
    return FONT, 0.98


def wide(c):
    return unicodedata.east_asian_width(c[0]) == "W"


def clusters(text):
    """Split into letters, keeping vowel marks on their letter."""
    out = []
    for c in text:
        if out and unicodedata.category(c) == "Mn":
            out[-1] += c
        else:
            out.append(c)
    return out


def spell(text):
    """A phrase as a row of cell numbers."""
    return np.array(sum((CODE[c] for c in clusters(text)), []))


def write(*phrases):
    """Choose the sentences that everything is made of."""
    global WORDS, ATLAS, HALF, CODE
    w, h, sheets, code = 75, 128, [np.zeros((128, 75))], {" ": [0]}
    for c in clusters("".join(phrases) + "♥"):
        if c in code:
            continue
        n = 1 + wide(c)                        # wide letters fill two cells
        name, size = face(c)
        im = Image.new("L", (n * w, h))
        ImageDraw.Draw(im).text((n * w / 2, h * 0.76), c, 255, font=ImageFont.truetype(name, int(h * size)), anchor="ms")
        code[c] = list(range(len(sheets), len(sheets) + n))
        sheets += np.split(np.asarray(im) / 255.0, n, 1)
    CODE = code
    WORDS = [spell(p) for p in phrases]
    level = T(np.stack(sheets))[:, None]
    ATLAS = [level[:, 0]]
    for _ in range(4):
        level = F.avg_pool2d(level, 2, ceil_mode=True)
        ATLAS.append(level[:, 0])
    HALF = np.zeros(len(sheets))               # -1 and 1: left and right half of a wide letter
    for cells in code.values():
        if len(cells) == 2:
            HALF[cells] = -1, 1
    write_rows.cache_clear()


def line(n, key=0):
    """n cells of text: phrase number `key` in the middle, others on both sides."""
    word = WORDS[key % len(WORDS)]
    parts, left, right, k = [word], n // 2 - len(word) // 2, n // 2 + len(word) - len(word) // 2, 1
    while left > 0 or right < n:
        a, b = WORDS[(key - 5 * k) % len(WORDS)], WORDS[(key + 5 * k) % len(WORDS)]
        parts = [a, [0]] + parts + [[0], b]
        left, right, k = left - len(a) - 1, right + len(b) + 1, k + 1
    return np.concatenate(parts).astype(int)[-left:][:n]


@lru_cache(maxsize=4096)
def write_rows(x_half, y_len, cw=CELL_W, ch=CELL_H, shift=0):
    """Fill a flat sheet with rows of text, every row in another language."""
    nx, ny = int(2 * x_half / cw), int(y_len / ch)
    i, j = np.meshgrid(np.arange(nx), np.arange(ny))
    x = (i - nx / 2 + 0.5) * cw
    y = (j + 0.5) * ch
    front = np.stack([line(nx, 7 * k + shift) for k in range(ny)]) if nx * ny else np.zeros((ny, nx), int)
    return x.ravel(), y.ravel(), (front + SIDES * front[:, ::-1]).ravel()


write(*LOVE)


# ---- flowers ----
def place(cells, axis, origin, spin=0.0):
    """Turn a flower so that it faces `axis`."""
    P, U, V, col, c, born = cells
    z = unit(T(axis))
    x = unit(torch.linalg.cross(T([0.0, 1.0, 0.0]), z))
    y = torch.linalg.cross(z, x)
    M = torch.stack([x, y, z])
    cs, sn = math.cos(spin), math.sin(spin)
    M = T([[cs, sn, 0], [-sn, cs, 0], [0, 0, 1]]) @ M
    return P @ M + T(origin), U @ M, V @ M, col, c, born


# ---- everything that is not a petal ----
def sheet(fn, x_half, y_len, color, keep=None, scale=1.0, born=None):
    cw, ch = CELL_W * scale, CELL_H * scale
    x, y, c = write_rows(x_half, y_len, cw, ch)
    if keep is not None:
        k = keep(x, y)
        x, y, c = x[k], y[k], c[k]
    x, y = T(x), T(y)
    P = fn(x, y)
    U, V = fn(x + cw / 2, y) - P, fn(x, y + ch / 2) - P
    b = born(x, y) if born else torch.full_like(x, -9.0)
    return P, U, V, color(x, y), torch.as_tensor(c, device=DEV).long(), b


def leaf(origin, direction, length, curl, width=0.30, start=0.0):
    d = unit(T(direction))
    s = unit(torch.linalg.cross(d, T([0.0, 0.25, 1.0])))
    n = torch.linalg.cross(s, d)

    def fn(x, y):
        t = y / length
        up = curl * t * t - 0.55 * x.abs() * (1 - 0.5 * t) + 0.02 * torch.sin(16 * t)
        return T(origin) + d * y[:, None] + s * x[:, None] + n * -up[:, None]

    def color(x, y):
        vein = torch.exp(-(x / 0.018) ** 2) + 0.35 * torch.sin((y - x.abs()) * 42).clamp_min(0)
        return T([0.02, 0.27, 0.15]) + T([0.10, 0.34, 0.20]) * vein[:, None]

    return sheet(fn, width, length, color,
                 lambda x, y: np.abs(x) < width * np.sin(np.pi * (y / length) ** 0.8) ** 0.8,
                 born=lambda x, y: start + 1.5 * y / length)


def curve(points, n=500):
    """A smooth path through points, evenly spaced along its length."""
    from scipy.interpolate import CubicSpline
    p = np.array(points, float)
    k = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q = CubicSpline(k, p)(np.linspace(0, k[-1], 4 * n))
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, run[-1], n), run, q[:, i]) for i in range(3)], 1), run[-1]


def tube(path, length, radius, start, seconds, color, scale=0.8):
    way, half, round_, n = T(path), length / 2, 2 * math.pi * radius, len(path)
    side = torch.gradient(way, dim=0)[0]
    side = unit(torch.linalg.cross(side, T([0.0, 0.0, 1.0]).expand_as(side)))

    def fn(x, y):
        k = ((x + half) / length * (n - 1)).clamp(0, n - 1.01)
        i = k.long()
        mid, s = torch.lerp(way[i], way[i + 1], (k - i)[:, None]), side[i]
        th = y / radius
        return mid + radius * (-s * th.sin()[:, None] + T([0.0, 0.0, 1.0]) * th.cos()[:, None])

    return sheet(fn, half, round_, lambda x, y: T(color) * (0.8 + 0.4 * ((x + half) / length)[:, None]),
                 scale=scale, born=lambda x, y: start + seconds * (x + half) / length)


WAIST = -2.05


def paper(start, seconds):
    height = 2.15

    def fn(x, y):
        t = y / height
        th = x / 1.0 * math.pi
        fold = torch.sin(th * 9) * 0.045 + torch.sin(th * 5 + 1) * 0.05
        r = 0.17 + 1.42 * t ** 1.15 + fold * (0.25 + t) * 1.2
        back = (-th.cos() + 1) / 2
        yy = WAIST + y * (0.72 + 0.46 * back) + 0.05 * t * torch.sin(th * 7)
        return torch.stack([r * th.sin(), yy, r * th.cos() * 0.72], -1)

    def color(x, y):
        t = (y / height)[:, None]
        stripe = torch.sin(x[:, None] * math.pi * 9)
        return torch.lerp(T([0.85, 0.30, 0.48]), T([1.35, 0.85, 1.00]), t * 0.8) * (0.72 + 0.28 * stripe)

    # stretch the flat sheet: many narrow columns around the cone
    cw, ch = 0.0072, 0.040
    x, y, c = write_rows(1.0, height, cw, ch)
    x, y = T(x), T(y)
    P = fn(x, y)
    return P, fn(x + cw / 2, y) - P, fn(x, y + ch / 2) - P, color(x, y), \
        torch.as_tensor(c, device=DEV).long(), start + seconds * y / height


def ribbon(curve, half, length, tone=1.0, start=0.0, seconds=1.4):
    """A band of text following curve(t), with half-width half(t)."""

    def fn(x, y):
        t = (y / length).clamp(0, 1)
        p, w = curve(t)
        return p + w * (x / 0.14 * half(t))[:, None]

    def color(x, y):
        shine = 0.55 + 0.45 * torch.sin(y * 5 + 0.8) ** 2
        edge = (x.abs() > 0.115).float() * 0.5
        return T([1.0, 0.62, 0.76]) * ((shine + edge) * tone)[:, None]

    return sheet(fn, 0.14, length, color, born=lambda x, y: start + seconds * y / length)


def bow(start):
    parts = []
    zf = 0.27
    for s in (-1, 1):
        def loop(t, s=s):
            a = torch.sin(math.pi * t).clamp_min(0) ** 0.8
            p = torch.stack([s * 0.74 * a, WAIST + 0.20 * a - 0.02,
                             zf + 0.20 * torch.sin(2 * math.pi * t)], -1)
            return p, T([-0.22 * s, 1.0, 0.15]).expand(len(t), 3)

        def tail(t, s=s):
            p = torch.stack([s * (0.05 + 0.40 * t + 0.06 * torch.sin(t * 7)), WAIST - 1.10 * t,
                             zf + 0.05 + 0.07 * torch.sin(t * 9)], -1)
            return p, T([1.0, 0.25 * s, 0.35]).expand(len(t), 3)

        parts.append(ribbon(loop, lambda t: 0.05 + 0.17 * torch.sin(math.pi * t), 1.8, start=start + 0.3, seconds=2.0))
        parts.append(ribbon(tail, lambda t: 0.05 + 0.055 * t, 1.15, 0.85, start + 0.5, 1.6))

    def knot(t):
        a = (t - 0.5) * 3.0
        return torch.stack([0 * t, WAIST + 0.11 * torch.sin(a), zf + 0.10 + 0.09 * torch.cos(a)], -1), \
            T([1.0, 0.0, 0.0]).expand(len(t), 3)

    parts.append(ribbon(knot, lambda t: 0 * t + 0.085, 0.4, 1.15, start, 0.5))
    return parts


STEM = 0.036                # stem radius
WRITE_T = np.linspace(-2, 9, 1200)
WRITTEN = 0.24 + 0.20 * WRITE_T + 0.055 * WRITE_T ** 3 * (WRITE_T > 0)


class Stem:
    """A sentence that climbs from the ground up to its flower."""

    def __init__(self, flower):
        o, axis = np.array(flower.at), np.array(flower.axis) / np.linalg.norm(flower.axis)
        pts = [(-0.28 * o[0], WAIST - 1.0, 0.04 + 0.1 * o[2]), (0.05 * o[0], WAIST + 0.25, -0.06),
               (0.62 * o[0], o[1] - 0.95, o[2] - flower.neck), o - axis * flower.tuck]
        s = np.linspace(0, 1, 600)[:, None]
        path = sum(k * np.array(q) for k, q in zip(
            ((1 - s) ** 3, 3 * s * (1 - s) ** 2, 3 * s * s * (1 - s), s ** 3), pts))
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        self.length, self.start = run[-1], flower.start
        even = np.linspace(0, self.length, 600)
        self.path = np.stack([np.interp(even, run, path[:, k]) for k in range(3)], 1)
        self.done = flower.start + np.interp(self.length, WRITTEN, WRITE_T)

    def at(self, dist):
        return np.array([np.interp(dist, np.linspace(0, self.length, 600), self.path[:, k]) for k in range(3)])

    def cells(self):
        half, round_ = self.length / 2, 2 * math.pi * STEM
        path = T(self.path)

        def fn(x, y):
            k = ((x + half) / self.length * 599).clamp(0, 598.99)
            i = k.long()
            mid = torch.lerp(path[i], path[i + 1], (k - i)[:, None])
            th = (y - round_ / 2) / STEM
            return mid + STEM * torch.stack([-th.sin(), 0 * th, th.cos()], -1)

        def born(x, y):
            d = (x + half).cpu().numpy()
            return T(self.start + np.interp(d, WRITTEN, WRITE_T))

        return sheet(fn, half, round_, lambda x, y: T([0.05, 0.62, 0.30]).expand(len(x), 3),
                     scale=0.89, born=born)


def loose_petals(rng, t, count=34):
    out = []
    for i in range(count):
        x0, z0 = rng.choice((-1, 1)) * rng.uniform(1.2, 2.7), rng.uniform(-1.5, 2.0)
        start, speed, ph = rng.uniform(6.0, 14.0), rng.uniform(0.6, 0.95), rng.uniform(0, 6.28)
        size = rng.uniform(0.05, 0.10)
        y = 3.3 - speed * (t - start)
        if not -4.2 < y < 3.3:
            continue
        c = T([x0 + 0.25 * math.sin(t * 0.9 + ph), y, z0])
        a, b = ph + t * 1.1, ph * 2 + t * 0.8
        u = T([math.cos(a), math.sin(a) * math.cos(b), math.sin(a) * math.sin(b)])
        v = unit(torch.linalg.cross(u, T([math.sin(b), 0.3, math.cos(b)])))
        n = torch.linalg.cross(u, v)

        def fn(x, y, c=c, u=u, v=v, n=n, size=size):
            return c + u * x[:, None] + v * (y - size)[:, None] + n * ((x / size) ** 2 * size * 0.6)[:, None]

        out.append(sheet(fn, size, 2 * size, lambda x, y: T([0.95, 0.10, 0.38]).expand(len(x), 3),
                         lambda x, y, s=size: (x / s) ** 2 + ((y - s) / s) ** 2 < 1, scale=0.4))
    return out


# ---- camera and rendering ----
SAMPLES = 10, 36            # moments blended into a calm frame, and into a fast one
SHUTTER = 0.6               # how long the shutter stays open, in frames
APERTURE = 0.0035           # lens radius: larger means softer foreground and background
LENS = None
CRISP = 0.0                 # 1: sharper letters under a thinner halo


def expose(shot, t, focus, view):
    """Film like a real camera: many instants, seen from all over the lens."""
    global LENS
    (e0, R0), (e1, R1) = (view(t + s * SHUTTER / FPS) for s in (-0.5, 0.5))
    travel = FOCAL * float((R1 - R0).norm(dim=-1).max() + (e1 - e0).norm() / focus)      # in pixels
    n, total = int(min(max(travel / 2.0, SAMPLES[0]), SAMPLES[1])), None
    for k in range(n):
        a, r = k * GOLDEN, APERTURE * math.sqrt((k + 0.5) / n)
        shake = ((k * 0.7549) % 1 - 0.5, (k * 0.5698) % 1 - 0.5)        # smooths edges
        LENS = r * math.cos(a), r * math.sin(a), focus, *shake
        part = shot(t + ((k + 0.5) / n - 0.5) * SHUTTER / FPS)
        total = part if total is None else [x + y for x, y in zip(total, part)]
    LENS = None
    return [x / n for x in total]


def grade(img):
    """Final look: a little contrast and darker corners."""
    y, x = torch.meshgrid(torch.linspace(-1, 1, STAGE_H, device=DEV), torch.linspace(-1, 1, W, device=DEV), indexing="ij")
    img = img.clamp(0, 1)
    img = torch.lerp(img, img * img * (3 - 2 * img), 0.30)
    return img * (1 - 0.30 * ((x * x + y * y) / 2) ** 1.5)


def develop(stage, t):
    """Put film and code together as one 8-bit picture."""
    img = torch.cat([grade(stage), code_panel(t)], 2).clamp(0, 1)
    img = img + (torch.rand_like(img[:, :1]) - 0.5) / 255      # hides banding in the dark
    return (img[0].clamp(0, 1).permute(1, 2, 0) * 255 + 0.5).byte().cpu().numpy()
def look(eye, at, up=(0, 1, 0)):
    eye, at = T(eye), T(at)
    f = unit(at - eye)
    r = unit(torch.linalg.cross(f, T(up)))
    return eye, torch.stack([r, torch.linalg.cross(f, r), f])   # x right, y down, z forward


def draw(cells, cam, haze=(6.0, 14.0), deep=False):
    P, U, V, col, ch = (torch.cat(t) for t in zip(*cells))
    eye, R = cam
    w, h, f = W * SS, STAGE_H * SS, FOCAL * SS
    nrm = unit(torch.linalg.cross(U, V))
    p, u, v = (P - eye) @ R.T, U @ R.T, V @ R.T
    lx, ly, focus, jx, jy = LENS or (0, 0, 1, 0, 0)
    p = p - T([lx, ly, 0])
    cx, cy = w / 2 + f * lx / focus + jx * SS, h / 2 + f * ly / focus + jy * SS
    ok = p[:, 2] > 0.12
    z = p[:, 2].clamp_min(0.12)
    c2 = torch.stack([p[:, 0] / z * f + cx, p[:, 1] / z * f + cy], -1)

    def flat(d):
        return torch.stack([f * (d[:, 0] - p[:, 0] / z * d[:, 2]) / z,
                            f * (d[:, 1] - p[:, 1] / z * d[:, 2]) / z], -1)

    u2, v2 = flat(u), flat(v)
    det = u2[:, 0] * v2[:, 1] - u2[:, 1] * v2[:, 0]
    ext = (u2.abs() + v2.abs()).amax(-1) * 1.05 + 1
    ok &= (det.abs() > 0.02) & (ext < 700)
    ok &= (c2[:, 0] > -ext) & (c2[:, 0] < w + ext) & (c2[:, 1] > -ext) & (c2[:, 1] < h + ext)
    inv = torch.stack([v2[:, 1], -v2[:, 0], -u2[:, 1], u2[:, 0]], -1) / det[:, None]

    # nearest letter wins: depth and id packed into one integer
    far = torch.iinfo(torch.int64).max
    zbuf = torch.full((w * h,), far, dtype=torch.int64, device=DEV)
    ids = ok.nonzero()[:, 0]
    lo = 0
    for K in (2, 3, 5, 8, 12, 18, 28, 44, 70, 110, 180, 300, 700):
        sel = ids[(ext[ids] > lo) & (ext[ids] <= K)]
        lo = K
        o = torch.arange(-K, K + 1, device=DEV)
        oy, ox = (g.ravel() for g in torch.meshgrid(o, o, indexing="ij"))
        for part in sel.split(max(1, 12_000_000 // len(ox))):
            x = c2[part, 0].floor().long()[:, None] + ox
            y = c2[part, 1].floor().long()[:, None] + oy
            dx, dy = x + 0.5 - c2[part, 0:1], y + 0.5 - c2[part, 1:2]
            i = inv[part]
            s, t = i[:, 0:1] * dx + i[:, 1:2] * dy, i[:, 2:3] * dx + i[:, 3:4] * dy
            hit = (s.abs() < 1.06) & (t.abs() < 1.06) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
            d = z[part, None] + s * u[part, 2:3] + t * v[part, 2:3]
            key = ((d.clamp_min(0.01) * 1e6).long() << 24) | part[:, None]
            zbuf.scatter_reduce_(0, (y * w + x)[hit], key[hit], "amin")

    seen = (zbuf != far).nonzero()[:, 0]
    key = zbuf[seen]
    n = key & 0xFFFFFF
    depth = (key >> 24).float() / 1e6
    dx = (seen % w) + 0.5 - c2[n, 0]
    dy = torch.div(seen, w, rounding_mode="floor") + 0.5 - c2[n, 1]
    s = inv[n, 0] * dx + inv[n, 1] * dy
    t = inv[n, 2] * dx + inv[n, 3] * dy
    view = unit(eye - P[n])
    facing = (nrm[n] * view).sum(-1)
    s = torch.where(facing < 0, -s, s)          # keep words readable from behind
    letter = torch.where(facing < 0, ch[n] // SIDES, ch[n] % SIDES)

    # sample the letter at the right resolution
    tall = 2 * v2.norm(dim=-1)[n]
    ink = torch.zeros_like(s)
    want = torch.log2(128 / tall.clamp_min(1)).clamp(0, len(ATLAS) - 1)
    for lv, sheet_ in enumerate(ATLAS):
        weight = (1 - (want - lv).abs()).clamp_min(0)
        m = weight > 0
        _, gh, gw = sheet_.shape
        gx = ((s[m].clamp(-1, 1) + 1) / 2 * gw - 0.5).clamp(0, gw - 1.001)
        gy = ((1 - t[m].clamp(-1, 1)) / 2 * gh - 0.5).clamp(0, gh - 1.001)
        x0, y0 = gx.long(), gy.long()
        fx, fy, g = gx - x0, gy - y0, letter[m]
        ink[m] += weight[m] * ((sheet_[g, y0, x0] * (1 - fx) + sheet_[g, y0, x0 + 1] * fx) * (1 - fy)
                  + (sheet_[g, y0 + 1, x0] * (1 - fx) + sheet_[g, y0 + 1, x0 + 1] * fx) * fy)

    N = nrm[n] * facing.sign()[:, None]
    key_l = unit(T([-0.45, 0.80, 0.55]))
    lam = (N @ key_l)
    light = 0.24 + 0.95 * lam.clamp_min(0) + 0.22 * (-lam).clamp_min(0)      # last: light through petals
    light = light + 0.30 * facing.abs()                                       # soft light from the camera
    rim = (1 - facing.abs()) ** 3
    shade = light + 0.55 * rim
    fill = 0.025 + 0.405 * (1 - (tall / SS - 7) / 26).clamp(0, 1)   # far letters melt into colour
    fog = 1 - 0.40 * ((depth - haze[0]) / (haze[1] - haze[0])).clamp(0, 1)
    rgb = col[n] * (shade * fog)[:, None] * (fill + 1.55 * ink)[:, None]

    img = torch.zeros(w * h, 3, device=DEV)
    img[seen] = rgb
    emit = torch.zeros(w * h, 3, device=DEV)
    emit[seen] = col[n] * (ink * (0.45 + 0.55 * shade) * fog)[:, None]
    zi = torch.full((w * h,), float("nan"), device=DEV)
    zi[seen] = 7 * depth.log() if deep else depth     # deep: scenes that reach the horizon
    img = F.avg_pool2d(img.view(h, w, 3).permute(2, 0, 1)[None], SS)
    zi = zi.view(1, 1, h, w)[..., ::SS, ::SS]
    emit = F.avg_pool2d(emit.view(h, w, 3).permute(2, 0, 1)[None], SS)
    dark = crevices(zi)
    cover = F.avg_pool2d((zbuf != far).float().view(1, 1, h, w), SS)
    return img * dark, emit * dark, cover


def blur(img, sigma):
    k = max(1, int(sigma / 3))
    small = F.avg_pool2d(img, k, ceil_mode=True) if k > 1 else img
    s = sigma / k
    r = int(3 * s) + 1
    g = torch.exp(-torch.arange(-r, r + 1, device=DEV) ** 2 / (2 * s * s))
    g = g / g.sum()
    n = img.shape[1]
    small = F.conv2d(F.pad(small, (r, r, 0, 0)), g.view(1, 1, 1, -1).expand(n, 1, 1, -1), groups=n)
    small = F.conv2d(F.pad(small, (0, 0, r, r)), g.view(1, 1, -1, 1).expand(n, 1, -1, 1), groups=n)
    return F.interpolate(small, size=img.shape[2:], mode="bilinear") if k > 1 else small


def crevices(z):
    """Darken whatever sits deeper than its surroundings."""
    hit = (~z.isnan()).float()
    z0 = z.nan_to_num(0)
    dark = torch.ones_like(z0)
    for sigma, gain in ((7, 4.2), (26, 2.0)):
        near = blur(z0, sigma) / blur(hit, sigma).clamp_min(1e-4)
        dark = dark * torch.exp(-gain * (z0 - near - 0.008).clamp(0, 0.6) * 2.2)
    return torch.where(hit > 0, dark, torch.ones_like(dark))


SMOKE_W, SMOKE_H = 6, 10    # one letter of smoke, in pixels


@lru_cache
def noise():
    """Three smooth, endlessly tiling noise maps."""
    rng = np.random.default_rng(AIR["seed"])
    f = np.fft.fftfreq(256) * 256
    r = np.hypot(*np.meshgrid(f, f))
    keep = np.exp(-(r / 5.0) ** 2) * (r > 0)
    maps = [np.fft.ifft2(np.fft.fft2(rng.normal(size=(256, 256))) * keep).real for _ in range(3)]
    return T(np.stack([m / m.std() for m in maps]))[None]


def drift(k, x, y):
    """Read noise map k at (x, y); 1.0 is one full tile."""
    at = torch.stack([(x % 1) * 2 - 1, (y % 1) * 2 - 1], -1)[None]
    return F.grid_sample(noise()[:, k:k + 1], at, align_corners=False, padding_mode="reflection")[0, 0]


@lru_cache
def smoke_letters():
    """The message, tiled over the whole background."""
    rows, cols = STAGE_H // SMOKE_H, W // SMOKE_W
    tiny = F.interpolate(ATLAS[0][:, None], size=(SMOKE_H, SMOKE_W), mode="area")[:, 0]
    text = torch.as_tensor(np.stack([line(cols, 7 * j) for j in range(rows)]), device=DEV)
    return (tiny[text].permute(0, 2, 1, 3).reshape(STAGE_H, W) * 1.5).clamp(0, 1)


def smoke(t, pan=0.0):
    """Wisps of smoke written in letters: dim inside, bright along the rim."""
    rows, cols = STAGE_H // SMOKE_H, W // SMOKE_W
    y, x = torch.meshgrid(torch.linspace(0, 1.18, rows, device=DEV),
                          torch.linspace(0, 1, cols, device=DEV), indexing="ij")
    x, high = x * AIR["wide"], y
    y = (y - pan) * AIR["tall"]
    up = y + 0.030 * t                                   # everything rises slowly
    dim, pale = T(AIR["dim"])[:, None, None], T(AIR["pale"])[:, None, None]
    light = 0
    for k, scale, gain in ((0, 0.50, 0.85), (1, 0.66, 0.38)):          # a near and a far layer
        wx = drift((k + 1) % 3, 0.55 * x + 0.010 * t, 0.50 * up + 0.3 * k)
        wy = drift((k + 2) % 3, 0.55 * x + 0.2, 0.50 * up - 0.012 * t)
        f = drift(k, scale * x + 0.085 * wx, 0.62 * scale * up + 0.075 * wy)
        body = ((f - 0.75) / 0.5).clamp(0, 1) * (1 - 0.7 * ((f - 1.2) / 0.7).clamp(0, 1))
        rim = torch.exp(-((f - 0.82) / 0.12) ** 2)
        fold = torch.exp(-((f - 1.55) / 0.10) ** 2)
        light = light + gain * (dim * 0.50 * body + pale * (0.70 * rim + 0.45 * fold))
    front = 0.95 - 1.30 * smooth(-1.5, 8.5, t)           # the smoke climbs with the flowers
    seen = ((high - front) / 0.35).clamp(0, 1)
    light = F.interpolate((light * seen)[None], scale_factor=(SMOKE_H, SMOKE_W), mode="nearest")
    ink = light * (0.12 + 1.15 * smoke_letters())
    return ink + 0.60 * blur(ink, 4) + 0.60 * blur(ink, 18)


def sparkles(t, count=34, pan=0.0):
    """Small four-pointed stars that twinkle in the smoke."""
    rng = np.random.default_rng(AIR["seed"] + 2)
    sky = torch.zeros(1, 1, STAGE_H + 82, W, device=DEV)
    o = torch.arange(-40, 41, device=DEV, dtype=torch.float32)
    dy, dx = torch.meshgrid(o, o, indexing="ij")
    for _ in range(count):
        x, y = int(rng.uniform(42, W - 42)), int(rng.uniform(42, STAGE_H - 42))
        ph, pace, size = rng.uniform(0, 6.28), rng.uniform(1.3, 2.6), rng.uniform(5.5, 11.0)
        born = 0.5 + 8.5 * (1 - y / STAGE_H)
        power = smooth(born, born + 1.0, t) * (0.5 + 0.5 * math.sin(pace * t + ph)) ** 2
        ray = torch.exp(-dx.abs() / size - (dy / 1.7) ** 2) + torch.exp(-dy.abs() / size - (dx / 1.7) ** 2)
        core = torch.exp(-(dx ** 2 + dy ** 2) / 9)
        y += int(pan * STAGE_H) + 41
        if not 41 <= y < STAGE_H + 41:
            continue
        sky[0, 0, y - 40:y + 41, x - 40:x + 41] += power * (1.0 * ray + 0.7 * core)
    sky = sky[:, :, 41:-41]
    sky = sky + 0.8 * blur(sky, 6)
    return sky * T([1.0, 0.88, 0.96])[None, :, None, None]


def backdrop(t):
    return (smoke(t) + sparkles(t)).clamp(0, 1)


def finish(img, emit, zoom=1.0):
    """Light the letters up: a tight halo, a soft one, and a wide haze."""
    if CRISP:
        img, emit = ((x + 0.6 * CRISP * (x - blur(x, 1.2))).clamp_min(0) for x in (img, emit))
        zoom = zoom * (1 - 0.3 * CRISP)
    img = img + 0.9 * emit
    line = img.amax(1, keepdim=True)
    for sigma, gain in ((2.2 * zoom, 1.00), (7 * zoom, 0.95), (22, 0.75), (70, 0.60)):
        img = img + gain * blur(emit, sigma)
    peak = img.amax(1, keepdim=True).clamp_min(1e-6)
    tone = 1 - torch.exp(-1.6 * peak)          # compress brightness, keep the hue
    out = img / peak * tone
    out = out + (1 - out) * 0.45 * ((peak - 1.6) / 3).clamp(0, 1)
    if CRISP:                                  # video keeps light sharper than colour: give edges some white
        out = out + (1 - out) * 0.30 * CRISP * (line - blur(line, 1.6)).clamp(0, 1)
    return out


# ---- the code panel ----
ROW = 32                    # height of one line of code


FILES = [__file__]          # what the panel shows, in order
LOOP = False                # the last line of code leads back to the first


@lru_cache
def code_strip():
    """Every line of code, highlighted, as one very tall glowing picture."""
    from pygments import lex
    from pygments.lexers import PythonLexer
    from pygments.token import Token
    tones = [(Token.Comment, TONES["comment"]), (Token.Literal.String, TONES["string"]),
             (Token.Literal.Number, TONES["number"]), (Token.Keyword, TONES["keyword"]),
             (Token.Name.Function, TONES["name"]), (Token.Name.Class, TONES["name"]),
             (Token.Operator, TONES["operator"])]
    font = ImageFont.truetype(FONT_CODE, 23)
    cw = font.getlength("0")
    rows, fit, starts = [], min(73, int(970 / cw)), []     # fold long lines to fit
    for path in FILES:
        starts.append((len(rows) * ROW, Path(path).name))
        lines = [[]]
        for kind, text in lex(Path(path).read_text(encoding="utf-8"), PythonLexer()):
            tone = next((c for k, c in tones if kind in k), (202, 192, 204))
            for i, bit in enumerate(text.split("\n")):
                if i:
                    lines.append([])
                for ch in clusters(bit):
                    lines[-1] += [(ch, tone)] + [(" ", tone)] * wide(ch)
        while not lines[-1]:
            lines.pop()
        for n, line in enumerate(lines, 1):
            rows.append((str(n), 0, line[:fit]))
            for k in range(fit, len(line), fit - 8):
                rows.append(("", 8, line[k:k + fit - 8]))
        rows += [("", 0, [])] * 2
    strip = Image.new("RGB", (W, ROW * len(rows)))
    d = ImageDraw.Draw(strip)
    for i, (n, indent, line) in enumerate(rows):
        d.text((78, i * ROW + 3), n, (84, 66, 78), font=font, anchor="ra")
        for k, (ch, tone) in enumerate(line):
            if ch != " ":
                d.text((96 + cw * (indent + k), i * ROW + 3), ch, tone, font=font if face(ch)[0] == FONT else ImageFont.truetype(face(ch)[0], 20))
    text = T(np.asarray(strip) / 255.0).permute(2, 0, 1)[None]
    return text + 0.65 * blur(text, 3) + 0.55 * blur(text, 11), starts


def code_place(t):
    """Scroll position in pixels: first line at the start, last line at the end."""
    if LOOP:
        x = t / SECONDS
        return (x - 0.85 * math.sin(2 * math.pi * x) / (2 * math.pi)) * code_strip()[0].shape[2]
    soft, end = 1.2, SECONDS - 0.5
    x = min(max(t, 0.0), end)
    run = end - soft
    if x < soft:
        go = x * x / (2 * soft)
    elif x < run:
        go = x - soft / 2
    else:
        go = run - (end - x) ** 2 / (2 * soft)
    return go / run * (code_strip()[0].shape[2] - 15 * ROW)


def code_panel(t):
    (strip, starts), high, top = code_strip(), H - STAGE_H, 74
    now = (code_place(t) + 2 * ROW) % strip.shape[2] if LOOP else code_place(t) + 2 * ROW
    name = [n for y0, n in starts if y0 <= now][-1]
    y = torch.arange(high, device=DEV, dtype=torch.float32)
    text = 0
    for k in range(5):                              # a touch of motion blur
        at = y - top + code_place(t + k / 5 * 0.12 / FPS)
        if LOOP:
            at = at % strip.shape[2]
        ok = (at >= 0) & (at < strip.shape[2] - 1)
        at = at.clamp(0, strip.shape[2] - 1.01)
        i = at.long()
        text = text + torch.lerp(strip[:, :, i], strip[:, :, i + 1], (at - i)[:, None]) * ok[:, None] / 5
    fade = ((y - 62) / 40).clamp(0, 1) * ((high - y) / 110).clamp(0, 1)
    head = Image.new("RGB", (W, high), (5, 3, 5))
    d = ImageDraw.Draw(head)
    d.line((0, 0, W, 0), fill=TONES["line"], width=2)
    d.text((36, 20), name, TONES["name"], font=ImageFont.truetype(FONT, 25))
    return T(np.asarray(head) / 255.0).permute(2, 0, 1)[None] + text * fade[:, None]


# ---- the scene ----
def grown(cells, t, hot, floor=0.2, fade=False):
    """Letters that are already written; the newest still glow in the hot colour."""
    P, U, V, col, c, born = cells
    n = torch.arange(len(P), device=DEV, dtype=torch.float64)
    age = t - born - 0.2 * torch.frac(n * 0.6180339887).float()
    m = age > 0
    age, col = age[m][:, None], col[m]
    size = (age / 0.35).clamp(0, 1)
    size = size * (2 - size)
    glow = torch.lerp(col, T(hot) * col.amax(1, keepdim=True).clamp(floor, 1), 0.85 * torch.exp(-age / 0.5))
    glow = glow * (1 + 2.2 * torch.exp(-age / 0.4))
    if fade:                                   # large letters light up instead of growing
        return P[m], U[m], V[m], glow * size, c[m].long()
    return P[m], U[m] * size, V[m] * size, glow, c[m].long()


@dataclass
class Flower:
    model: object           # has .cells(bloom, size)
    at: tuple               # where the flower sits
    axis: tuple             # where it looks
    size: float
    start: float            # when its stem starts to grow
    pale: float = 0.0       # 0 = full colour, 1 = almost white
    spin: float = 0.0
    neck: float = 0.95      # how far the stem comes from behind
    tuck: float = 0.22      # how far below the flower the stem ends


def reveal(cells, t):
    """Keep what is already written; the newest letters are still hot."""
    P, U, V, col, c, born = cells
    n = torch.arange(len(P), device=DEV, dtype=torch.float64)
    age = t - born - 0.22 * torch.frac((n * 0.6180339887)).float() * (born > 1.5)
    m = age > 0
    age = age[m][:, None]
    size = (age / 0.35).clamp(0, 1)
    size = size * (2 - size)
    heat = 1 + 2.4 * torch.exp(-age / 0.40)
    hot = torch.lerp(col[m], T([1.0, 0.22, 0.58]), 0.9 * torch.exp(-age / 0.55))
    P = P[m]
    crest = -3.4 + 6.2 * (t - 11.9) / 2.3                # a last wave of light, ground to top
    wave = 1 + 2.0 * torch.exp(-((P[:, 1:2] - crest) / 0.34) ** 2)
    return P, U[m] * size, V[m] * size, hot * heat * wave, c[m]


class Scene:
    def __init__(self, flowers, leaves, opening=4.5):
        self.flowers, self.opening = sorted(flowers, key=lambda f: f.start), opening
        self.stems = [Stem(f) for f in self.flowers]
        fixed = [s.cells() for s in self.stems] + bow(3.2) + [paper(4.8, 4.2)] + leaves
        self.fixed = tuple(torch.cat(c) for c in zip(*fixed))
        self.path = self.camera_path()

    def cells(self, t):
        out = [reveal(self.fixed, t)]
        for i, (f, stem) in enumerate(zip(self.flowers, self.stems)):
            start = stem.done - 0.15
            if t <= start:
                continue
            bloom = 0.10 + 0.90 * smooth(start + 0.7, start + self.opening, t)
            sway = 0.035 * math.sin(2 * math.pi * t / 5 + i)
            P, U, V, col, c, born = place(f.model.cells(bloom, f.size),
                                          (f.axis[0] + sway, f.axis[1], f.axis[2]), f.at, f.spin)
            col = torch.lerp(col, T([1.0, 0.52, 0.74]) * col.amax(1, keepdim=True), f.pale)
            out.append(reveal((P, U, V, col, c, start + 2.6 * born), t))
        return out + [reveal(c, t) for c in loose_petals(np.random.default_rng(SEED + 1), t)]

    def camera_path(self):
        from scipy.interpolate import PchipInterpolator
        stem = self.stems[0]
        near = lambda t: stem.at(np.interp(t, WRITE_T, WRITTEN) - 0.12)
        keys = [  # time, target, sideways, height, distance, roll (degrees)
            (0.0, near(0.0), 0.00, 0.00, 0.44, 90),
            (0.8, near(0.8), 0.00, 0.00, 0.50, 90),
            (1.7, near(1.7), 0.03, 0.02, 1.00, 74),
            (3.2, (0.0, -1.75, 0.2), 0.12, 0.08, 3.60, 14),
            (4.8, (0.0, -1.30, 0.2), 0.10, 0.11, 5.60, 0),
            (7.5, (0.0, -0.80, 0.1), -0.04, 0.11, 7.80, 0),
            (11.5, (0.0, -0.55, 0.0), -0.10, 0.11, 8.95, 0),
            (15.0, (0.0, -0.50, 0.0), 0.07, 0.12, 8.35, 0)]
        rows = np.array([[k[0], *k[1], k[2], k[3], math.log(k[4]), k[5]] for k in keys])
        return PchipInterpolator(rows[:, 0], rows[:, 1:])

    def camera(self, t):
        x, y, z, side, high, d, roll = self.path(t)
        d, roll = math.exp(d), math.radians(roll)
        out = np.array([side, high, 1.0])
        eye = np.array([x, y, z]) + out / np.linalg.norm(out) * d
        return look(eye, (x, y, z), (-math.sin(roll), math.cos(roll), 0.0)), d

    def shot(self, t):
        cam, d = self.camera(t)
        return draw(self.cells(t), cam, (d + 0.4, d + 7.0))

    def frame(self, t):
        d = self.camera(t)[1]
        img, emit, cover = expose(self.shot, t, d, lambda t: self.camera(t)[0])
        stage = finish(img, emit * (1 + 1.5 * smooth(1.0, 7.0, d)), 1 + 1.6 * math.exp(-d / 1.2))
        return develop(stage + (1 - stage) * backdrop(t) * (1 - cover), t)


def film(scene, path, first=0, last=int(FPS * SECONDS)):
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-crf", "15",
           "-preset", "medium", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
           "-color_trc", "bt709", "-movflags", "+faststart", str(path)]
    pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for n in range(first, last):
        pipe.stdin.write(scene.frame(n / FPS).tobytes())
        if n % 30 == 0:
            print(f"frame {n}/{last}", flush=True)
    pipe.stdin.close()
    if pipe.wait():
        raise SystemExit("ffmpeg failed")


def main(build, name):
    """python <flower>.py film.mp4 [first last]"""
    FILES[:] = [sys.argv[0], __file__]
    with torch.no_grad():
        film(build(), sys.argv[1] if len(sys.argv) > 1 else name, *map(int, sys.argv[2:4]))
