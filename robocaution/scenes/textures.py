"""Procedural, tileable surface textures for scene sets (NumPy / OpenCV only, no assets).

Every generator takes ``(size, rng, **params)`` and returns an RGB uint8 image of ``size x size``
pixels that tiles seamlessly (noise is made periodic with FFT filtering, patterns repeat a whole
number of times). The image covers one texture repeat; a material says how many metres that is
(``tile_m``), so the same texture keeps its physical scale on every surface.

``make(kind, params)`` is the entry point used by the USD writer; images are cached on disk by the
engine (``engines/isaaclab/usd.py``), keyed by kind and params. Pure function of its arguments.
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except ModuleNotFoundError:                       # unit tests without OpenCV: blur via FFT only
    cv2 = None


# ---------------------------------------------------------------- building blocks
def noise(size: int, rng: np.random.Generator, scale: float, aniso=(1.0, 1.0)) -> np.ndarray:
    """Periodic smooth noise in [-1, 1]: white noise low-passed with a Gaussian of ``scale`` px
    (``aniso`` stretches it along (rows, cols): (1, 20) makes horizontal streaks)."""
    w = rng.standard_normal((size, size))
    fy, fx = np.fft.fftfreq(size)[:, None], np.fft.fftfreq(size)[None, :]
    sy, sx = scale * aniso[0], scale * aniso[1]
    g = np.exp(-2 * (np.pi ** 2) * ((fy * sy) ** 2 + (fx * sx) ** 2))
    n = np.real(np.fft.ifft2(np.fft.fft2(w) * g))
    n -= n.mean()
    return n / (np.abs(n).max() + 1e-9)


def fbm(size: int, rng, scales=(64, 16, 4), weights=(0.6, 0.3, 0.1)) -> np.ndarray:
    return sum(w * noise(size, rng, s) for s, w in zip(scales, weights))


def _rgb(base, field: np.ndarray, amount: float) -> np.ndarray:
    """base colour (0..1) modulated by a [-1, 1] field: base * (1 + amount * field)."""
    c = np.asarray(base, float)[None, None, :] * (1.0 + amount * field[..., None])
    return c


def _u8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _blur(img: np.ndarray, px: float) -> np.ndarray:
    if px <= 0:
        return img
    if cv2 is None:
        return img
    k = int(2 * round(3 * px) + 1)
    p = k // 2 + 1
    pad = np.pad(img, ((p, p), (p, p), (0, 0)), mode="wrap")       # keep the texture tileable
    return cv2.GaussianBlur(pad, (k, k), px)[p:-p, p:-p]


# ---------------------------------------------------------------- generators
def tiles(size, rng, *, nx=4, ny=4, color=(0.92, 0.92, 0.90), grout=(0.62, 0.62, 0.60), grout_frac=0.035,
          vary=0.04, stagger=False, bevel=0.0):
    """Ceramic / vinyl tiles: ``nx`` x ``ny`` tiles per repeat, grout lines, small per-tile shade
    variation, optional running-bond ``stagger`` (subway tiles) and a light ``bevel`` at the edges."""
    y, x = np.mgrid[0:size, 0:size] / size
    row = np.floor(y * ny)
    xs = (x * nx + (0.5 * (row % 2) if stagger else 0.0)) % nx
    col = np.floor(xs)
    fx, fy = xs - col, y * ny - row
    gx, gy = grout_frac * nx, grout_frac * ny          # grout width in tile units (constant in px)
    shade = rng.uniform(-vary, vary, size=(ny, nx + 1))[row.astype(int), col.astype(int)]
    field = 0.25 * fbm(size, rng, (size / 8, size / 32), (0.7, 0.3))
    img = _rgb(color, field * 0.15 + shade, 1.0)
    edge = np.minimum(np.minimum(fx, 1 - fx) / max(gx, 1e-6), np.minimum(fy, 1 - fy) / max(gy, 1e-6))
    if bevel:
        img *= (1 - bevel * np.clip(1.5 - edge, 0, 1))[..., None]
    g = (edge < 0.5)[..., None]
    img = np.where(g, np.asarray(grout)[None, None, :] * (1 + 0.05 * field[..., None]), img)
    return _u8(_blur(img, 0.6))


def wood(size, rng, *, color=(0.62, 0.45, 0.28), dark=0.35, planks=4, ring_freq=18.0, vary=0.08):
    """Wood grain along u (image x): ``planks`` boards per repeat across v, each with its own
    tone and ring pattern; thin dark joints between boards."""
    y, x = np.mgrid[0:size, 0:size] / size
    board = np.floor(y * planks).astype(int)
    tone = rng.uniform(-vary, vary, size=planks)[board]
    warp = noise(size, rng, size / 6, (1, 6)) * 0.8 + noise(size, rng, size / 40, (1, 8)) * 0.15
    phase = rng.uniform(0, 10, size=planks)[board]
    rings = np.sin(2 * np.pi * (ring_freq * (y * planks - board) + 3 * warp + phase))
    fib = noise(size, rng, 1.2, (1, 40))
    field = 0.55 * rings ** 3 + 0.35 * fib
    img = _rgb(color, -dark * (0.5 + 0.5 * field) + tone, 1.0)
    fy = y * planks - board
    img *= (1 - 0.45 * ((fy < 0.012) | (fy > 0.988)))[..., None]
    return _u8(img)


def speckle(size, rng, *, color=(0.80, 0.79, 0.76), fleck=(0.25, 0.24, 0.23), density=0.06, vary=0.05,
            fleck_px=1.4):
    """Laminate / quartz worktop: a calm base with fine flecks."""
    base = _rgb(color, fbm(size, rng, (size / 4, size / 16, 6)), vary)
    f = noise(size, rng, fleck_px)
    mask = f > np.quantile(f, 1 - density)
    a = np.clip((f - np.quantile(f, 1 - density)) / (f.max() - np.quantile(f, 1 - density) + 1e-9) * 3, 0, 1)
    img = np.where(mask[..., None], base * (1 - a[..., None]) + np.asarray(fleck) * a[..., None], base)
    return _u8(img)


def brushed(size, rng, *, color=(0.70, 0.71, 0.72), amount=0.10):
    """Brushed stainless: fine streaks along u."""
    f = 0.7 * noise(size, rng, 0.8, (1, 120)) + 0.3 * noise(size, rng, 6, (1, 30))
    return _u8(_rgb(color, f, amount))


def painted(size, rng, *, color=(0.20, 0.21, 0.23), amount=0.05):
    """Powder-coated / painted sheet metal: faint orange peel."""
    return _u8(_rgb(color, fbm(size, rng, (12, 4, 1.5), (0.3, 0.4, 0.3)), amount))


def concrete(size, rng, *, color=(0.58, 0.57, 0.55), amount=0.18, pores=0.015):
    f = fbm(size, rng, (size / 3, size / 12, 10, 2), (0.35, 0.3, 0.2, 0.15))
    img = _rgb(color, f, amount)
    p = noise(size, rng, 1.0)
    img *= (1 - 0.35 * (p > np.quantile(p, 1 - pores)))[..., None]
    return _u8(img)


def perforated(size, rng, *, color=(0.66, 0.67, 0.68), hole=(0.10, 0.10, 0.11), border=(0.45, 0.46, 0.48),
               n=24, hole_frac=0.32, border_frac=0.05, square=False):
    """Perforated sheet (raised-floor tile, server bezel): an ``n`` x ``n`` grid of holes inside a
    plain border, one tile per repeat."""
    y, x = np.mgrid[0:size, 0:size] / size
    b = border_frac
    inner = (x > b) & (x < 1 - b) & (y > b) & (y < 1 - b)
    u, v = (x - b) / (1 - 2 * b) * n, (y - b) / (1 - 2 * b) * n
    du, dv = u - np.floor(u) - 0.5, v - np.floor(v) - 0.5
    d = np.maximum(np.abs(du), np.abs(dv)) if square else np.hypot(du, dv)
    holes = inner & (d < hole_frac)
    img = _rgb(color, fbm(size, rng, (size / 6, 8)), 0.04)
    img = np.where(holes[..., None], np.asarray(hole), img)
    edge = ~((x > b * 0.25) & (x < 1 - b * 0.25) & (y > b * 0.25) & (y < 1 - b * 0.25))
    img = np.where(edge[..., None], np.asarray(border), img)
    return _u8(_blur(img, 0.5))


def cardboard(size, rng, *, color=(0.66, 0.50, 0.32), amount=0.10, flutes=40):
    y, x = np.mgrid[0:size, 0:size] / size
    f = 0.6 * noise(size, rng, 1.0, (1, 10)) + 0.4 * fbm(size, rng, (size / 6, 12))
    img = _rgb(color, f, amount)
    img *= (1 + 0.025 * np.sin(2 * np.pi * flutes * y))[..., None]
    return _u8(img)


def plaster(size, rng, *, color=(0.86, 0.85, 0.81), amount=0.035):
    """Painted wall: calm, very slight roller texture."""
    return _u8(_rgb(color, fbm(size, rng, (size / 3, 10, 2), (0.4, 0.35, 0.25)), amount))


def vents(size, rng, *, color=(0.11, 0.115, 0.12), slot=(0.02, 0.02, 0.025), n=12, frac=0.45, border_frac=0.06):
    """Server bezel / grille: horizontal slots across the face."""
    y, x = np.mgrid[0:size, 0:size] / size
    b = border_frac
    inner = (x > b) & (x < 1 - b) & (y > b) & (y < 1 - b)
    v = (y - b) / (1 - 2 * b) * n
    slots = inner & ((v - np.floor(v)) < frac)
    img = _rgb(color, fbm(size, rng, (size / 6, 6)), 0.05)
    img = np.where(slots[..., None], np.asarray(slot), img)
    return _u8(_blur(img, 0.5))


GENERATORS = {
    "tiles": tiles, "wood": wood, "speckle": speckle, "brushed": brushed, "painted": painted,
    "concrete": concrete, "perforated": perforated, "cardboard": cardboard, "plaster": plaster,
    "vents": vents,
}


def make(kind: str, params: dict | None = None, size: int = 512, seed: int = 0) -> np.ndarray:
    """RGB uint8 image (size, size, 3) of texture ``kind`` with ``params``."""
    if kind not in GENERATORS:
        raise KeyError(f"unknown texture {kind!r}; known: {sorted(GENERATORS)}")
    p = dict(params or {})
    rng = np.random.default_rng(seed)
    return GENERATORS[kind](size, rng, **p)
