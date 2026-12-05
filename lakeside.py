"""
Lakeside Willow — Portrait 10:16 High-Density 4-Season Dot-Matrix Animation
Features:
  - Portrait 10:16 layout: 180x288 high-density grid upscaled 4x to 720x1152
  - Full 4-season continuous loop (28.0s): Spring -> Summer -> Autumn -> Winter -> Spring
  - Botanical weeping willow with deep shadow contrast, lit-through canopy holes,
    draping willow tendrils, and smooth seasonal transitions
  - Lake reflection with ripple wobble, organic sun-path sparkles, fish leaps, and ripples
  - Bayer 4x4 ordered dithering, 32^3 palette LUT, crisp 4x4 dot-matrix mask,
    soft dreamy haze, and multi-radius additive bloom
  - HUD indicators (t, swing, season, counters) hidden by default; press 'C' to toggle
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

# ---------------------------------------------------------------------------
# Constants & Timing (Portrait 10:16 High-Density Grid)
# ---------------------------------------------------------------------------
PW, PH = 180, 288
SCALE = 4
ART_W, ART_H = PW * SCALE, PH * SCALE  # 720 x 1152 (exact 10:16)
FPS = 30

TAU = 2.0 * math.pi
F32 = np.float32

T_SEASON = 4.6
T_CHANGE = 2.4
T_STEP = T_SEASON + T_CHANGE  # 7.0s per season
LOOP = 4.0 * T_STEP           # 28.0s full 4-season cycle
SEASONS = ("spring", "summer", "autumn", "winter")

FAR = 144
ROPES = (92, 122)
SEAT_Y = 200
SWING_PERIOD = 4.0            # 28.0 / 7 = 4.0s -> seamless loop
SWING_MAX_RAD = 0.065

T_LEAP = 0.72
T_REST = 1.6
BEAT = 1.0

SOFT_R = 2.0
SOFT_ALPHA = 0.32

# Fish jumps: (t0, x0, y0, direction)
JUMPS = [
    (4.80, 56.0, 172.0, 1),
    (9.10, 76.0, 170.0, -1),
    (12.60, 114.0, 176.0, -1),
]

# Butterflies: (t_start, t_end, y_base, tint_rgb)
BUTTERFLIES = [
    (0.8, 6.2, 246.0, (0.99, 0.72, 0.82)),
    (2.6, 8.4, 254.0, (0.99, 0.80, 0.34)),
    (9.4, 13.8, 242.0, (0.98, 0.74, 0.30)),
]

# Coordinate grids
YY, XX = np.mgrid[0:PH, 0:PW].astype(F32)

# 4x4 Bayer matrix normalized to [0, 1)
_B4 = np.array(
    [
        [0, 8, 2, 10],
        [12, 4, 14, 6],
        [3, 11, 1, 9],
        [15, 7, 13, 5],
    ],
    dtype=F32,
) / 16.0
BAYER = np.tile(_B4, (PH // 4 + 1, PW // 4 + 1))[:PH, :PW]


def C(r: float, g: float, b: float) -> np.ndarray:
    return np.array([r, g, b], dtype=F32)


def smooth(x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def turns(k: float) -> float:
    return TAU * k / LOOP


def bez(pts: list[tuple[float, float]], s: np.ndarray) -> np.ndarray:
    """Evaluate cubic Bezier curve at parameter array s in [0, 1]."""
    p0, p1, p2, p3 = [np.asarray(p, dtype=F32) for p in pts]
    u = (1.0 - s)[:, None]
    t = s[:, None]
    return (
        (u ** 3) * p0
        + 3.0 * (u ** 2) * t * p1
        + 3.0 * u * (t ** 2) * p2
        + (t ** 3) * p3
    )


# ---------------------------------------------------------------------------
# Curated 4-Season Palette & 32x32x32 Nearest-Color LUT
# ---------------------------------------------------------------------------
PALETTE = np.array(
    [
        # Deep shadows & bark
        [0.015, 0.03, 0.015],
        [0.04, 0.025, 0.02],
        [0.08, 0.055, 0.035],
        [0.13, 0.09, 0.06],
        [0.20, 0.14, 0.09],
        [0.28, 0.21, 0.14],
        [0.41, 0.32, 0.23],
        [0.62, 0.52, 0.39],
        # Spring & Summer greens (deep forest -> glowing chartreuse)
        [0.02, 0.10, 0.03],
        [0.05, 0.18, 0.06],
        [0.10, 0.29, 0.09],
        [0.17, 0.42, 0.12],
        [0.26, 0.54, 0.14],
        [0.39, 0.66, 0.17],
        [0.54, 0.78, 0.22],
        [0.72, 0.88, 0.32],
        [0.86, 0.96, 0.54],
        [0.32, 0.64, 0.34],
        [0.50, 0.80, 0.42],
        # Spring blossoms & sky blues
        [0.99, 0.88, 0.92],
        [0.98, 0.72, 0.81],
        [0.94, 0.52, 0.67],
        [0.80, 0.36, 0.52],
        [0.38, 0.64, 0.80],
        [0.54, 0.77, 0.90],
        [0.72, 0.88, 0.96],
        [0.86, 0.95, 0.99],
        # Autumn reds, burnt oranges, golds
        [0.14, 0.035, 0.015],
        [0.28, 0.06, 0.018],
        [0.46, 0.11, 0.025],
        [0.66, 0.20, 0.035],
        [0.84, 0.32, 0.055],
        [0.95, 0.49, 0.10],
        [0.98, 0.65, 0.19],
        [0.99, 0.80, 0.34],
        [0.60, 0.56, 0.18],
        [0.40, 0.39, 0.13],
        [0.22, 0.24, 0.10],
        # Lake teals, sky blues & horizon mist
        [0.05, 0.16, 0.16],
        [0.08, 0.26, 0.27],
        [0.11, 0.36, 0.39],
        [0.17, 0.47, 0.47],
        [0.25, 0.57, 0.53],
        [0.37, 0.66, 0.60],
        [0.51, 0.75, 0.68],
        [0.68, 0.84, 0.77],
        [0.32, 0.48, 0.43],
        [0.45, 0.60, 0.53],
        # Autumn sky olive/ochre
        [0.28, 0.31, 0.20],
        [0.44, 0.44, 0.27],
        [0.61, 0.53, 0.35],
        [0.77, 0.63, 0.43],
        # Winter slate blues, frost & snow
        [0.13, 0.18, 0.27],
        [0.20, 0.26, 0.36],
        [0.30, 0.37, 0.48],
        [0.42, 0.49, 0.59],
        [0.55, 0.62, 0.71],
        [0.67, 0.73, 0.82],
        [0.78, 0.83, 0.90],
        [0.88, 0.92, 0.96],
        [0.97, 0.99, 1.00],
        # Warm accents (highlights, swing, lights)
        [0.98, 0.97, 0.86],
        [0.95, 0.88, 0.65],
        [0.88, 0.72, 0.46],
        [0.96, 0.72, 0.42],
        [0.94, 0.46, 0.28],
    ],
    dtype=F32,
)


def _build_nearest_lut() -> np.ndarray:
    grid = (np.arange(32, dtype=F32) + 0.5) / 32.0
    rr, gg, bb = np.meshgrid(grid, grid, grid, indexing="ij")
    pts = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3)
    w = np.array([2.0, 4.0, 1.5], dtype=F32)
    diff = pts[:, None, :] - PALETTE[None, :, :]
    d2 = np.sum((diff * diff) * w[None, None, :], axis=-1)
    return np.argmin(d2, axis=1).astype(np.uint8).reshape(32, 32, 32)


NEAREST = _build_nearest_lut()

# ---------------------------------------------------------------------------
# Procedural Value Noise Textures
# ---------------------------------------------------------------------------
def make_noise(seed: int, h: int = 64, w: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((h, w), dtype=F32)


def tex(noise: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Periodic bilinear texture lookup."""
    h, w = noise.shape
    fx = np.mod(x, w)
    fy = np.mod(y, h)
    x0 = np.floor(fx).astype(np.int32) % w
    y0 = np.floor(fy).astype(np.int32) % h
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    tx = fx - np.floor(fx)
    ty = fy - np.floor(fy)
    tx = tx * tx * (3.0 - 2.0 * tx)
    ty = ty * ty * (3.0 - 2.0 * ty)
    v00 = noise[y0, x0]
    v10 = noise[y0, x1]
    v01 = noise[y1, x0]
    v11 = noise[y1, x1]
    a = v00 * (1.0 - tx) + v10 * tx
    b = v01 * (1.0 - tx) + v11 * tx
    return a * (1.0 - ty) + b * ty


def fbm(noise: np.ndarray, x: np.ndarray, y: np.ndarray, octaves: int = 3) -> np.ndarray:
    val = np.zeros_like(x, dtype=F32)
    amp = 0.5
    norm = 0.0
    freq = 1.0
    for _ in range(octaves):
        val += amp * tex(noise, x * freq, y * freq)
        norm += amp
        amp *= 0.5
        freq *= 2.03
    return val / norm


def cell_hash(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
    n = np.sin(np.asarray(x, dtype=F32) * 127.1 + np.asarray(y, dtype=F32) * 311.7) * 43758.5453
    return n - np.floor(n)


BARK = make_noise(11, 64, 64)
FOLIAGE = make_noise(23, 64, 64)
RIPPLES = make_noise(37, 64, 64)
GRASS_NOISE = make_noise(53, 64, 64)
SHIMMER = make_noise(71, 64, 64)
CLOUD = make_noise(89, 64, 64)

# ---------------------------------------------------------------------------
# 4-Season Palettes: (Spring, Summer, Autumn, Winter)
# Tuned for deep contrast and glowing canopy/lake like the reference video
# ---------------------------------------------------------------------------
SKY_TOP = [
    C(0.39, 0.64, 0.78),  # Spring pastel cerulean
    C(0.26, 0.44, 0.38),  # Summer sage-teal
    C(0.40, 0.37, 0.24),  # Autumn warm dusk
    C(0.52, 0.59, 0.68),  # Winter slate blue
]
SKY_MID = [
    C(0.65, 0.83, 0.91),
    C(0.45, 0.62, 0.55),
    C(0.60, 0.50, 0.35),
    C(0.70, 0.77, 0.85),
]
SKY_MIST = [
    C(0.92, 0.90, 0.94),
    C(0.74, 0.85, 0.78),
    C(0.84, 0.72, 0.50),
    C(0.81, 0.86, 0.92),
]
SUN_COL = [
    C(1.00, 0.96, 0.94),
    C(0.98, 0.99, 0.86),
    C(1.00, 0.86, 0.56),
    C(0.92, 0.95, 1.00),
]
FAR_SHORE_COL = [
    C(0.10, 0.25, 0.20),
    C(0.06, 0.19, 0.14),
    C(0.09, 0.18, 0.06),
    C(0.16, 0.21, 0.28),
]

WATER_FAR = [
    C(0.44, 0.67, 0.72),
    C(0.34, 0.57, 0.50),
    C(0.27, 0.42, 0.34),
    C(0.39, 0.46, 0.54),
]
WATER_NEAR = [
    C(0.13, 0.44, 0.52),
    C(0.07, 0.34, 0.39),
    C(0.11, 0.39, 0.42),
    C(0.16, 0.21, 0.30),
]
SPARK_COL = [
    C(0.99, 0.98, 0.99),
    C(0.98, 1.00, 0.94),
    C(1.00, 0.95, 0.82),
    C(0.86, 0.92, 0.98),
]

FOL_SHAD = [
    C(0.08, 0.24, 0.10),  # Deep spring shadow
    C(0.02, 0.11, 0.03),  # Deep summer shadow (matches original video contrast)
    C(0.15, 0.04, 0.02),  # Deep autumn umber
    C(0.24, 0.26, 0.30),
]
FOL_MID = [
    C(0.38, 0.68, 0.30),
    C(0.22, 0.48, 0.12),
    C(0.72, 0.22, 0.04),
    C(0.40, 0.43, 0.48),
]
FOL_LIT = [
    C(0.74, 0.90, 0.46),
    C(0.74, 0.90, 0.32),
    C(0.99, 0.62, 0.18),
    C(0.66, 0.71, 0.78),
]

GRASS_SHAD = [
    C(0.15, 0.34, 0.14),
    C(0.13, 0.27, 0.10),
    C(0.21, 0.20, 0.11),
    C(0.24, 0.24, 0.18),
]
GRASS_TIPS = [
    C(0.50, 0.80, 0.32),
    C(0.62, 0.80, 0.20),
    C(0.80, 0.76, 0.24),
    C(0.42, 0.41, 0.27),
]
GRASS_LIT = [
    C(0.66, 0.90, 0.40),
    C(0.74, 0.90, 0.26),
    C(0.92, 0.83, 0.30),
    C(0.50, 0.49, 0.34),
]

BEAM_COL = [
    C(0.94, 0.96, 0.98),
    C(0.82, 0.94, 0.72),
    C(0.96, 0.78, 0.46),
    C(0.72, 0.80, 0.92),
]
BEAM_A = np.array([0.11, 0.14, 0.14, 0.05], dtype=F32)
SUN_BOOST = np.array([0.85, 1.00, 0.80, 0.16], dtype=F32)

SNOW_COL = C(0.94, 0.97, 1.00)
SNOW_SHAD = C(0.75, 0.82, 0.90)
BLOSSOM_LIT = C(0.99, 0.73, 0.85)
BLOSSOM_DEEP = C(0.90, 0.42, 0.60)


def wind(t: float) -> float:
    return 0.85 * math.sin(BEAT * turns(0.20) * t) + 0.50 * math.sin(BEAT * turns(0.35) * t + 1.1)


def seasons(t: float) -> np.ndarray:
    """Smooth 4-season blending weights [spring, summer, autumn, winter]."""
    k = int(t // T_STEP) % 4
    m = float(smooth((t - k * T_STEP - T_SEASON) / T_CHANGE))
    w = np.zeros(4, dtype=F32)
    w[k] += 1.0 - m
    w[(k + 1) % 4] += m
    return w


def blend(w: np.ndarray, table: list[np.ndarray]) -> np.ndarray:
    return (np.asarray(w, dtype=F32)[:, None] * np.asarray(table, dtype=F32)).sum(axis=0)


def leafage(t: float) -> float:
    P = T_STEP
    if t < 0.45 * P:
        return float(0.28 + 0.72 * smooth(t / (0.45 * P)))
    if t < 2.0 * P:
        return 1.0
    if t < 3.15 * P:
        return float(1.0 - smooth((t - 2.0 * P) / (1.15 * P)))
    if t < 3.72 * P:
        return 0.0
    return float(0.28 * smooth((t - 3.72 * P) / (0.28 * P)))


def blossom_factor(t: float) -> float:
    P = T_STEP
    if t < 1.15 * P:
        return float(0.65 + 0.35 * smooth(t / (0.35 * P))) * float(1.0 - smooth((t - 0.75 * P) / (0.40 * P)))
    if t > 3.72 * P:
        return float(0.65 * smooth((t - 3.72 * P) / (0.28 * P)))
    return 0.0


def leaf_litter(t: float) -> float:
    P = T_STEP
    return float(smooth((t - 2.15 * P) / (0.55 * P)) * (1.0 - smooth((t - 2.95 * P) / (0.35 * P))))


def snowfall(t: float) -> float:
    P = T_STEP
    return float(smooth((t - 2.82 * P) / (0.48 * P)) * (1.0 - smooth((t - 3.70 * P) / (0.30 * P))))


def soft_branch(
    pts: np.ndarray,
    r0: float,
    r1: float,
    a0: float = 1.0,
    a1: float = 1.0,
) -> np.ndarray:
    """Rasterize a smooth tapered curve onto PWxPH returning per-pixel alpha in [0, 1]."""
    alpha = np.zeros((PH, PW), dtype=F32)
    n = len(pts)
    if n < 2:
        return alpha
    x_min = max(0, int(math.floor(float(pts[:, 0].min()) - r0 - 2)))
    x_max = min(PW, int(math.ceil(float(pts[:, 0].max()) + r0 + 3)))
    y_min = max(0, int(math.floor(float(pts[:, 1].min()) - r0 - 2)))
    y_max = min(PH, int(math.ceil(float(pts[:, 1].max()) + r0 + 3)))
    if x_min >= x_max or y_min >= y_max:
        return alpha

    gx = XX[y_min:y_max, x_min:x_max]
    gy = YY[y_min:y_max, x_min:x_max]
    best_a = np.zeros_like(gx, dtype=F32)

    for i in range(n - 1):
        u = i / float(max(1, n - 1))
        r = r0 + (r1 - r0) * u
        a = a0 + (a1 - a0) * u
        p0 = pts[i]
        p1 = pts[i + 1]
        d = p1 - p0
        l2 = float(d[0] * d[0] + d[1] * d[1])
        if l2 < 1e-6:
            dist = np.hypot(gx - p0[0], gy - p0[1])
        else:
            proj = np.clip(((gx - p0[0]) * d[0] + (gy - p0[1]) * d[1]) / l2, 0.0, 1.0)
            cx = p0[0] + proj * d[0]
            cy = p0[1] + proj * d[1]
            dist = np.hypot(gx - cx, gy - cy)
        seg_a = np.clip((r + 0.55 - dist) / 1.05, 0.0, 1.0) * a
        best_a = np.maximum(best_a, seg_a)

    alpha[y_min:y_max, x_min:x_max] = best_a
    return alpha


def thick(pts: np.ndarray, r0: float, r1: float) -> np.ndarray:
    """Rasterize a polyline with linearly tapering thickness onto the PWxPH grid."""
    mask = np.zeros((PH, PW), dtype=bool)
    n = len(pts)
    for i in range(n - 1):
        p0 = pts[i]
        p1 = pts[i + 1]
        r = r0 + (r1 - r0) * (i / max(1, n - 1))
        d = p1 - p0
        l2 = float(d[0] * d[0] + d[1] * d[1])
        if l2 < 1e-6:
            dist = np.hypot(XX - p0[0], YY - p0[1])
        else:
            proj = np.clip(((XX - p0[0]) * d[0] + (YY - p0[1]) * d[1]) / l2, 0.0, 1.0)
            cx = p0[0] + proj * d[0]
            cy = p0[1] + proj * d[1]
            dist = np.hypot(XX - cx, YY - cy)
        mask |= dist <= r
    return mask


# ---------------------------------------------------------------------------
# Scene Class (Portrait 180x288 Composition)
# ---------------------------------------------------------------------------
@dataclass
class Drop:
    t0: float
    x0: float
    y0: float
    y1: float
    water: bool
    fall: float
    amp: float
    turns: float
    ph: float
    drift: float
    col: np.ndarray
    is_petal: bool = False


class Scene:
    def __init__(self, seed: int = 2026):
        self.rng = np.random.default_rng(seed)

        # Far shore treeline silhouette across portrait horizon (y=126..144)
        ridge = (
            129.0
            - 2.6 * np.sin(XX * 0.065 + 0.4)
            - 1.8 * np.sin(XX * 0.18 + 1.8)
            - 3.8 * fbm(FOLIAGE, XX * 0.22, np.zeros_like(XX) + 4.0, 2)
        )
        self.far_trees = (YY >= ridge) & (YY < FAR)

        # Winter far-shore lights
        lx = np.array([14, 28, 44, 60, 76, 92, 108, 124, 138, 150], dtype=int)
        ly = np.array([135, 136, 134, 137, 134, 135, 136, 134, 135, 136], dtype=int)
        self.shore_lights = list(zip(lx, ly))

        # Foreground meadow shore curve
        self.shore = (
            209.0
            - 3.6 * smooth((XX - 50.0) / 72.0)
            + 1.8 * np.sin(XX * 0.06 + 0.6)
            + 0.9 * np.sin(XX * 0.20)
        )
        self.grass = YY >= self.shore

        # Sunlit / shaded areas on the meadow (organic curved willow shadow)
        dapple = fbm(FOLIAGE, XX * 0.065 + 2.0, YY * 0.09 + 5.0, 2)
        shad_edge = 56.0 + 0.28 * (YY - 210.0) - 18.0 * (dapple - 0.5) + 8.0 * np.sin(YY * 0.08)
        tree_shadow = (
            smooth((XX - shad_edge) / 26.0)
            * smooth((268.0 - YY) / 26.0)
            * smooth((YY - (self.shore + 4.0)) / 9.0)
        )
        fg_sun = smooth((dapple - 0.44) / 0.22) * smooth((YY - 238.0) / 20.0)
        edge_sun = smooth((self.shore + 7.0 - YY) / 6.5) * (1.0 - 0.75 * smooth((XX - 128.0) / 22.0))
        left_sun = (1.0 - smooth((XX - 52.0) / 22.0)) * (1.0 - 0.45 * smooth((YY - 246.0) / 32.0))
        self.meadow_sun = np.clip(
            np.maximum(edge_sun, np.maximum(left_sun, fg_sun)) * (1.0 - 0.85 * tree_shadow),
            0.0,
            1.0,
        )

        # Static willow wood & botanical canopy structure
        self.wood_alpha, self.fg_wood_mask, self.wood_img, limb_a_m = self._build_wood()
        self.canopy_dens, self.canopy_sun, self.sky_hole, self.blossom_mask = self._build_canopy()

        # Precompute swing knot y directly on limb_a
        self._knot_cache = {}
        for rx in ROPES:
            ys = np.where(limb_a_m[:, rx] & (YY[:, rx] < 95))[0]
            self._knot_cache[rx] = float(ys.max()) if len(ys) else 44.0

        # Precompute spring wildflowers, autumn leaf litter, and static snow drift texture
        flw_hash = cell_hash(XX * 1.3, YY * 1.7)
        self.flower_mask = self.grass & (flw_hash > 0.972) & (YY > self.shore + 3.0)
        f_pick = cell_hash(XX + 31, YY + 19)
        self.flower_cols = np.where(
            f_pick[..., None] > 0.66,
            C(0.99, 0.78, 0.86),
            np.where(f_pick[..., None] > 0.33, C(0.99, 0.88, 0.38), C(0.98, 0.98, 0.99)),
        )

        litter_noise = fbm(GRASS_NOISE, XX * 0.35 + 3.0, YY * 0.40 + 9.0, 2)
        self.litter_mask = self.grass & (litter_noise > 0.55) & (cell_hash(XX, YY) > 0.44)
        self.litter_cols = np.where(
            cell_hash(XX + 11, YY + 7)[..., None] > 0.45,
            C(0.88, 0.36, 0.08),
            C(0.95, 0.62, 0.14),
        )
        self.snow_tex = fbm(CLOUD, XX * 0.18, YY * 0.24, 2)

        # Snowflakes (140 flakes across high-density portrait grid)
        n_flakes = 140
        self.flakes = {
            "x": self.rng.uniform(0, PW, n_flakes).astype(F32),
            "y": self.rng.uniform(0, PH, n_flakes).astype(F32),
            "ph": self.rng.uniform(0, TAU, n_flakes).astype(F32),
            "amp": self.rng.uniform(1.5, 4.8, n_flakes).astype(F32),
            "near": (self.rng.random(n_flakes) > 0.65),
            "speed": self.rng.uniform(0.75, 1.35, n_flakes).astype(F32),
        }

        self.drops: list[Drop] = []
        self._init_drops()

        self.last_sparkles = 0
        self.last_leaves = 0
        self.last_flakes = 0

    def knot_y(self, rx: int) -> float:
        return self._knot_cache[rx]

    def _build_wood(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        left = (
            155.0
            + 2.0 * np.sin(YY * 0.045)
            - 12.0 * smooth((YY - 186.0) / 38.0)
            + 3.0 * smooth((54.0 - YY) / 30.0)
        )
        trunk = (XX >= left) & (YY <= 226.0 + 1.5 * np.sin(XX * 0.6))

        self.limb_a = [(158, 102), (130, 44), (66, 38), (4, 62)]
        self.limb_b = [(164, 48), (134, 4), (74, -4), (-8, 12)]
        sa = np.linspace(0.0, 1.0, 160)
        pa = bez(self.limb_a, sa)
        pb = bez(self.limb_b, sa)
        limb_a_m = soft_branch(pa, 3.8, 0.65, a0=1.0, a1=0.92) > 0.45
        main_limbs = limb_a_m | (soft_branch(pb, 3.3, 0.60, a0=1.0, a1=0.90) > 0.45)

        # Secondary forked sub-branches anchored directly onto limb_a and limb_b
        sub_curves: list[tuple[np.ndarray, float, float]] = []

        def add_sub(
            parent_pts: list[tuple[float, float]],
            s0: float,
            offsets: list[tuple[float, float]],
            r0: float,
            r1: float,
        ) -> list[tuple[float, float]]:
            base = bez(parent_pts, np.array([s0], dtype=F32))[0]
            ctrl = [(float(base[0]), float(base[1]))] + [
                (float(base[0] + dx), float(base[1] + dy)) for dx, dy in offsets
            ]
            pts = bez(ctrl, np.linspace(0.0, 1.0, 48))
            sub_curves.append((pts, r0, r1))
            return ctrl

        # Sub-branches off lower main limb (limb_a)
        add_sub(self.limb_a, 0.12, [(-6, 4), (-11, 10), (-14, 18)], 1.05, 0.35)
        c_a24 = add_sub(self.limb_a, 0.24, [(-12, -16), (-28, -22), (-44, -14)], 1.45, 0.42)
        add_sub(c_a24, 0.46, [(-10, -10), (-20, -10), (-28, -2)], 0.75, 0.28)
        c_a44 = add_sub(self.limb_a, 0.44, [(-14, -14), (-34, -18), (-52, -8)], 1.40, 0.40)
        add_sub(c_a44, 0.52, [(-10, -8), (-22, -4), (-30, 6)], 0.70, 0.26)
        c_a60 = add_sub(self.limb_a, 0.66, [(-12, 5), (-25, 18), (-32, 36)], 1.25, 0.36)
        add_sub(c_a60, 0.45, [(-10, 8), (-18, 22), (-22, 38)], 0.68, 0.25)
        add_sub(self.limb_a, 0.74, [(-12, -10), (-28, -10), (-42, 2)], 1.10, 0.34)
        add_sub(self.limb_a, 0.88, [(-10, 8), (-18, 22), (-24, 42)], 0.88, 0.28)

        # Sub-branches off upper main limb (limb_b)
        c_b28 = add_sub(self.limb_b, 0.28, [(-14, 12), (-30, 20), (-42, 32)], 1.35, 0.40)
        add_sub(c_b28, 0.50, [(-10, 8), (-18, 22), (-22, 36)], 0.65, 0.25)
        c_b50 = add_sub(self.limb_b, 0.50, [(-16, 8), (-34, 20), (-44, 40)], 1.25, 0.36)
        add_sub(c_b50, 0.45, [(-12, 2), (-22, 10), (-28, 24)], 0.65, 0.24)
        add_sub(self.limb_b, 0.70, [(-14, 6), (-30, 18), (-36, 36)], 1.05, 0.32)

        sub_alpha = np.zeros((PH, PW), dtype=F32)
        for pts, r0, r1 in sub_curves:
            sub_alpha = np.maximum(sub_alpha, soft_branch(pts, r0, r1, a0=0.96, a1=0.72))

        # Graceful gravity-draped weeping willow tendrils anchored along branches
        rng = np.random.default_rng(204)
        twigs_alpha = np.zeros((PH, PW), dtype=F32)
        anchors: list[tuple[float, float, float]] = []

        for s_val in np.linspace(0.20, 0.98, 28):
            pt = bez(self.limb_a, np.array([float(s_val)], dtype=F32))[0]
            anchors.append((float(pt[0]), float(pt[1]), 1.0))
        for s_val in np.linspace(0.22, 0.96, 20):
            pt = bez(self.limb_b, np.array([float(s_val)], dtype=F32))[0]
            anchors.append((float(pt[0]), float(pt[1]), 0.92))
        for pts, _, _ in sub_curves:
            for idx in (16, 26, 36, 45):
                if idx < len(pts):
                    anchors.append((float(pts[idx, 0]), float(pts[idx, 1]), 0.85))

        # Keep natural spacing (lush cascading curtains on left, airy wisps over swing)
        anchors.sort(key=lambda item: item[0])
        placed_x: list[float] = []
        for x0, y0, scale_len in anchors:
            if not (2.0 <= x0 <= 148.0 and 0.0 <= y0 <= 115.0):
                continue
            min_gap = 6.2 if 84.0 <= x0 <= 136.0 else 2.5
            if any(abs(x0 - px) < min_gap for px in placed_x):
                continue
            placed_x.append(x0)

            if x0 < 72.0:
                length = float(rng.uniform(46.0, 92.0)) * scale_len
            elif x0 < 88.0:
                length = float(rng.uniform(26.0, 52.0)) * scale_len
            else:
                length = float(rng.uniform(14.0, 32.0)) * scale_len

            out_x = float(rng.uniform(-7.0, -1.5))
            sway_mid = out_x * 1.15 + float(rng.uniform(-3.0, 3.0))
            sway_end = sway_mid + float(rng.uniform(-4.0, 4.0))
            tendril_ctrl = [
                (x0, y0),
                (x0 + out_x, y0 + 0.16 * length),
                (x0 + sway_mid, y0 + 0.56 * length),
                (x0 + sway_end, y0 + length),
            ]
            t_pts = bez(tendril_ctrl, np.linspace(0.0, 1.0, 34))
            twigs_alpha = np.maximum(twigs_alpha, soft_branch(t_pts, 0.46, 0.18, a0=0.88, a1=0.38))

            # Delicate secondary fork on longer willow whips
            if length > 40.0 and rng.random() < 0.50:
                fork_pt = t_pts[11]
                fx, fy = float(fork_pt[0]), float(fork_pt[1])
                fl = length * float(rng.uniform(0.40, 0.58))
                fside = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(2.5, 5.5))
                f_ctrl = [
                    (fx, fy),
                    (fx + fside * 0.7, fy + 0.22 * fl),
                    (fx + fside, fy + 0.62 * fl),
                    (fx + fside * 0.8, fy + fl),
                ]
                f_pts = bez(f_ctrl, np.linspace(0.0, 1.0, 22))
                twigs_alpha = np.maximum(twigs_alpha, soft_branch(f_pts, 0.34, 0.14, a0=0.74, a1=0.30))

        base_wood = (trunk | main_limbs).astype(F32)
        wood_alpha = np.maximum(base_wood, np.maximum(sub_alpha, twigs_alpha))

        # Foreground wood stays crisp in front of canopy (trunk + right-center arch of limb_a)
        fg_m = trunk | (limb_a_m & (XX > 86.0))

        grain = tex(BARK, XX * 2.8, YY * 0.28)
        img = C(0.13, 0.09, 0.06)[None, None, :] * (0.45 + 1.0 * grain)[..., None]
        img = np.broadcast_to(img, (PH, PW, 3)).copy()
        img[trunk & (grain > 0.82)] = C(0.27, 0.21, 0.14)
        img[trunk & (grain < 0.12)] = C(0.05, 0.035, 0.03)
        # Lighter warm bark for secondary branches & weeping tendrils
        fine_only = (wood_alpha > 0.01) & (~(trunk | main_limbs))
        twig_only = (twigs_alpha > sub_alpha) & (~(trunk | main_limbs))
        img[fine_only] = C(0.17, 0.12, 0.085)
        img[twig_only] = C(0.25, 0.20, 0.145)
        rim = trunk & (XX < left + 3.0) & (YY > 60) & (YY < 220)
        img[rim] *= 1.35
        return wood_alpha.astype(F32), fg_m, img, limb_a_m

    def _build_canopy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n1 = fbm(FOLIAGE, XX * 0.095, YY * 0.085, 3)
        n2 = fbm(GRASS_NOISE, XX * 0.20 + 11.0, YY * 0.19 + 7.0, 2)

        # High willow crown + deeply draping botanical willow leaf curtains
        top_mass = smooth((66.0 - YY + 10.0 * np.sin(XX * 0.055) + 20.0 * (n1 - 0.5)) / 30.0)
        drape_edge = 72.0 - 0.24 * YY + 18.0 * (n1 - 0.5) + 8.0 * np.sin(YY * 0.09)
        left_drape = smooth((drape_edge - XX) / 18.0) * smooth((148.0 - YY + 16.0 * n2) / 26.0)
        right_crown = smooth((XX - 122.0 + 14.0 * (n1 - 0.5)) / 22.0) * smooth((110.0 - YY) / 26.0)

        # Arch opening framing sky, lake & swing
        arch = np.exp(-(((XX - 102.0) / 34.0) ** 2 + ((YY - 84.0) / 36.0) ** 2))

        raw = np.maximum(top_mass, np.maximum(left_drape * 0.96, right_crown * 0.86))
        raw = raw * (0.68 + 0.54 * n1) - 0.88 * arch

        # Fine vertical weeping-willow foliage streaks
        streaks = smooth((np.sin(XX * 0.72 + n1 * 3.8) + 0.22) / 1.1) * smooth((drape_edge + 10.0 - XX) / 14.0)
        raw = np.maximum(raw, streaks * smooth((152.0 - YY) / 26.0) * 0.72)

        dens = np.clip((raw - 0.24) / 0.50, 0.0, 1.0)
        # Lit-through sky holes in upper-left canopy (like original video)
        hole1 = np.exp(-(((XX - 36.0) / 12.0) ** 2 + ((YY - 34.0) / 12.5) ** 2))
        hole2 = np.exp(-(((XX - 15.0) / 8.5) ** 2 + ((YY - 24.0) / 8.5) ** 2))
        hole3 = np.exp(-(((XX - 104.0) / 5.5) ** 2 + ((YY - 32.0) / 5.5) ** 2))
        sky_hole = np.clip((hole1 + 0.75 * hole2 + 0.5 * hole3) * (0.6 + 0.6 * n2) - 0.30, 0.0, 1.0)
        dens *= (1.0 - 0.78 * sky_hole)

        canopy_sun = np.clip(
            0.22
            + 0.68 * smooth((96.0 - XX) / 82.0)
            + 0.42 * (n1 - 0.46)
            + 0.44 * smooth((YY - 44.0) / 58.0) * smooth((76.0 - XX) / 36.0),
            0.0,
            1.0,
        )
        blossom_mask = np.clip(
            (dens > 0.14).astype(F32) * smooth((n2 - 0.36) / 0.26) * (0.5 + 0.5 * canopy_sun),
            0.0,
            1.0,
        )
        return dens.astype(F32), canopy_sun.astype(F32), sky_hole.astype(F32), blossom_mask.astype(F32)

    def _init_drops(self) -> None:
        rng = np.random.default_rng(4242)
        petal_cols = [
            C(0.99, 0.80, 0.88),
            C(0.96, 0.62, 0.74),
            C(0.99, 0.90, 0.94),
        ]
        autumn_cols = [
            C(0.95, 0.44, 0.10),
            C(0.98, 0.64, 0.16),
            C(0.84, 0.24, 0.06),
            C(0.92, 0.76, 0.22),
        ]
        # Spring petals
        for _ in range(36):
            t0 = float(rng.uniform(0.3, 6.4))
            x0 = float(rng.uniform(6.0, 158.0))
            y0 = float(rng.uniform(14.0, 74.0))
            water = (36.0 < x0 < 150.0) and (rng.random() < 0.45)
            y1 = float(rng.uniform(152.0, 198.0)) if water else float(rng.uniform(214.0, 270.0))
            self.drops.append(
                Drop(
                    t0=t0,
                    x0=x0,
                    y0=y0,
                    y1=y1,
                    water=water,
                    fall=float(rng.uniform(3.2, 5.4)),
                    amp=float(rng.uniform(2.5, 6.0)),
                    turns=float(rng.uniform(1.2, 2.5)),
                    ph=float(rng.uniform(0.0, TAU)),
                    drift=float(rng.uniform(2.0, 11.0)),
                    col=petal_cols[int(rng.integers(len(petal_cols)))],
                    is_petal=True,
                )
            )
        # Autumn falling leaves
        for _ in range(56):
            t0 = float(rng.uniform(13.2, 20.8))
            x0 = float(rng.uniform(6.0, 158.0))
            y0 = float(rng.uniform(14.0, 74.0))
            water = (36.0 < x0 < 150.0) and (rng.random() < 0.45)
            y1 = float(rng.uniform(152.0, 198.0)) if water else float(rng.uniform(214.0, 270.0))
            self.drops.append(
                Drop(
                    t0=t0,
                    x0=x0,
                    y0=y0,
                    y1=y1,
                    water=water,
                    fall=float(rng.uniform(2.8, 5.0)),
                    amp=float(rng.uniform(2.2, 5.5)),
                    turns=float(rng.uniform(1.2, 2.6)),
                    ph=float(rng.uniform(0.0, TAU)),
                    drift=float(rng.uniform(-5.0, 8.0)),
                    col=autumn_cols[int(rng.integers(len(autumn_cols)))],
                    is_petal=False,
                )
            )

    # -----------------------------------------------------------------------
    # Layer Renderers
    # -----------------------------------------------------------------------
    def sky(self, img: np.ndarray, t: float, w: np.ndarray) -> None:
        grad = np.clip(YY[:FAR, :] / float(FAR), 0.0, 1.0)[..., None]
        top = blend(w, SKY_TOP)
        mid = blend(w, SKY_MID)
        mist = blend(w, SKY_MIST)

        sky_c = top * (1.0 - smooth(grad * 1.4)) + mid * smooth(grad * 1.4)
        mist_k = smooth((grad - 0.55) / 0.45) * 0.45
        sky_c = sky_c * (1.0 - mist_k) + mist * mist_k

        cloud_n = fbm(CLOUD, XX[:FAR, :] * 0.038 + t * 0.16, YY[:FAR, :] * 0.06, 2)
        cloud_k = smooth((cloud_n - 0.48) / 0.35) * 0.25 * (1.0 - grad[..., 0])
        sky_c = sky_c * (1.0 - cloud_k[..., None]) + mist * cloud_k[..., None]

        # Warm sun halo behind upper-left arch
        sun_d = np.hypot((XX[:FAR, :] - 58.0) / 42.0, (YY[:FAR, :] - 60.0) / 42.0)
        sun_glow = np.exp(-sun_d * sun_d * 2.1) * float(np.dot(w, SUN_BOOST))
        sky_c = sky_c + sun_glow[..., None] * blend(w, SUN_COL) * 0.48

        img[:FAR, :] = sky_c

        shore_c = blend(w, FAR_SHORE_COL)
        m = self.far_trees[:FAR, :]
        img[:FAR, :][m] = shore_c

        if w[3] > 0.05:
            for idx, (lx, ly) in enumerate(self.shore_lights):
                twinkle = 0.55 + 0.45 * math.sin(t * 2.5 + idx * 1.7)
                c = C(0.95, 0.94, 0.86) * (w[3] * twinkle)
                img[ly, lx] = np.clip(img[ly, lx] + c, 0.0, 1.0)

    def lake(self, img: np.ndarray, t: float, w: np.ndarray) -> None:
        y, x = YY[FAR:, :], XX[FAR:, :]
        d = (y - FAR) / float(PH - FAR)
        near = smooth(d * 2.4)[..., None]
        water = blend(w, WATER_FAR) * (1.0 - near) + blend(w, WATER_NEAR) * near

        wob = 1.6 * np.sin(y * 0.6 + BEAT * turns(1.2) * t) + 1.0 * np.sin(y * 0.28 - BEAT * turns(0.8) * t)
        src = np.clip(FAR - 1 - np.round((y - FAR) * 1.3), 0, FAR - 1).astype(int)
        refl = img[src, np.clip(x + np.round(wob), 0, PW - 1).astype(int)]

        k = (0.58 * (1.0 - smooth((y - FAR) / 20.0)))[..., None]
        water = water * (1.0 - k) + refl * 0.8 * k

        r = tex(RIPPLES, x * 0.24 + 2.0 * t / LOOP, y * 2.8)
        water = water * (0.85 + 0.30 * r[..., None])

        # Organic sparkling sun-path on the lake (like original video)
        sun_x = 62.0 + 4.0 * math.sin(t * 0.22)
        sun_y = 180.0
        path = np.exp(-(((x - sun_x) / 18.0) ** 2 + ((y - sun_y) / 12.5) ** 2))
        waves = 0.55 + 0.45 * np.sin(y * 1.1 + t * 2.4 + 0.8 * np.sin(x * 0.22))
        shimmer = tex(SHIMMER, x * 0.36 + t * 1.1, y * 1.5 - t * 0.6)
        glint = (path * waves * (0.42 + 0.88 * shimmer)) * float(np.dot(w, SUN_BOOST))
        spark_noise = tex(SHIMMER, x * 1.1 - t * 1.9, y * 1.8 + t * 1.0)
        spark_mask = (
            ((glint > 0.36) | ((spark_noise > 0.86) & (path > 0.15)) | ((spark_noise > 0.968) & (y < 204)))
            & (~self.grass[FAR:, :])
        )
        water += (glint[..., None] * 0.52) * blend(w, SPARK_COL)
        water[spark_mask] = np.clip(water[spark_mask] + blend(w, SPARK_COL) * 0.68, 0.0, 1.0)
        self.last_sparkles = int(spark_mask.sum())

        img[FAR:, :] = np.where(self.grass[FAR:, :, None], img[FAR:, :], water)

    def meadow(self, img: np.ndarray, t: float, w: np.ndarray, blos_k: float, snow_k: float, litter_k: float) -> None:
        y0 = 200
        m = self.grass[y0:, :]
        blades = fbm(GRASS_NOISE, XX[y0:, :] * 0.45 + wind(t) * 0.15, YY[y0:, :] * 0.55, 2)
        g_shad = blend(w, GRASS_SHAD)
        g_tips = blend(w, GRASS_TIPS)
        g_lit = blend(w, GRASS_LIT)
        msun = self.meadow_sun[y0:, :, None]

        base = g_shad * (0.72 + 0.45 * blades[..., None])
        lit = g_tips * (1.0 - 0.35 * blades[..., None]) + g_lit * (0.35 + 0.55 * blades[..., None])
        grass_col = base * (1.0 - msun) + lit * msun

        if blos_k > 0.01:
            fk = blos_k * (1.0 - snow_k)
            grass_col = np.where(
                self.flower_mask[y0:, :, None],
                grass_col * (1.0 - fk) + self.flower_cols[y0:, :] * fk,
                grass_col,
            )

        if litter_k > 0.01:
            lk = litter_k * 0.80 * (1.0 - snow_k)
            grass_col = np.where(
                self.litter_mask[y0:, :, None],
                grass_col * (1.0 - lk) + self.litter_cols[y0:, :] * lk,
                grass_col,
            )

        if snow_k > 0.01:
            drift = smooth((snow_k * 1.25 - (1.0 - self.snow_tex[y0:, :]) * 0.58))
            sn_col = SNOW_SHAD * (1.0 - msun) + SNOW_COL * msun
            grass_col = grass_col * (1.0 - drift[..., None]) + sn_col * drift[..., None]

        sub = img[y0:, :]
        sub[m] = np.clip(grass_col[m], 0.0, 1.0)

    def light_beam(self, img: np.ndarray, t: float, w: np.ndarray) -> None:
        a = (XX - 32.0) * 0.56 - (YY - 20.0) * 0.25
        b = (0.5 + 0.5 * np.sin(a * 0.45 + 1.3 + 0.2 * math.sin(t * 0.7))) ** 2
        beam = (
            smooth((XX - 16.0) / 22.0)
            * smooth((128.0 - XX) / 36.0)
            * smooth((YY - 28.0) / 22.0)
            * smooth((220.0 - YY) / 48.0)
            * (0.45 + 0.55 * b)
        )
        strength = float(np.dot(w, BEAM_A))
        img[:] = np.clip(img + beam[..., None] * blend(w, BEAM_COL) * strength, 0.0, 1.0)

    def canopy(self, img: np.ndarray, t: float, w: np.ndarray, leaf_k: float, blos_k: float) -> None:
        if leaf_k <= 0.01 and blos_k <= 0.01:
            return
        cy = 160
        wd = wind(t)
        shimmer = fbm(FOLIAGE, XX[:cy, :] * 0.24 + wd * 0.35, YY[:cy, :] * 0.22 + t * 0.15, 2)
        eff_k = max(leaf_k, 0.45 * blos_k)
        dens = np.clip(self.canopy_dens[:cy, :] * (0.45 + 0.55 * eff_k) - (1.0 - eff_k) * 0.35, 0.0, 1.0)
        csun = self.canopy_sun[:cy, :]

        hole_glow = self.sky_hole[:cy, :] * eff_k * 0.72
        col = (
            blend(w, FOL_SHAD) * (1.0 - csun[..., None])
            + blend(w, FOL_MID) * (0.65 * csun[..., None])
            + blend(w, FOL_LIT) * (np.clip(csun - 0.35, 0.0, 1.0)[..., None] * (0.6 + 0.7 * shimmer[..., None]))
        )

        if blos_k > 0.01:
            bmask = self.blossom_mask[:cy, :, None] * blos_k * 0.90
            bcol = BLOSSOM_DEEP * (1.0 - csun[..., None]) + BLOSSOM_LIT * csun[..., None]
            col = col * (1.0 - bmask) + bcol * bmask

        col = np.clip(col + hole_glow[..., None] * blend(w, SUN_COL) * 0.65, 0.0, 1.0)
        alpha = smooth((dens - 0.12) / 0.55)[..., None]
        img[:cy, :] = img[:cy, :] * (1.0 - alpha) + col * alpha

    def wood_layer(self, img: np.ndarray) -> None:
        wy = 232
        a = self.wood_alpha[:wy, :, None]
        img[:wy, :] = img[:wy, :] * (1.0 - a) + self.wood_img[:wy, :] * a

    def swing(self, img: np.ndarray, t: float, snow_k: float) -> float:
        th = SWING_MAX_RAD * math.sin(TAU * t / SWING_PERIOD)
        ends = []
        rope_col = C(0.68, 0.61, 0.47)
        for rx in ROPES:
            ky = self.knot_y(rx)
            L = SEAT_Y - ky
            ex = rx + L * math.sin(th)
            ey = ky + L * math.cos(th)
            ends.append((ex, ey))
            steps = int(L * 2)
            for s in np.linspace(0.0, 1.0, steps):
                px = int(round(rx + (ex - rx) * s))
                py = int(round(ky + (ey - ky) * s))
                if 0 <= px < PW and 0 <= py < PH:
                    img[py, px] = rope_col

        (x0, y0), (x1, y1) = ends
        mx = 0.5 * (x0 + x1)
        my = 0.5 * (y0 + y1)
        half_w = 0.5 * math.hypot(x1 - x0, y1 - y0) + 4.0
        ux, uy = math.cos(th), -math.sin(th)
        seat_col = C(0.76, 0.58, 0.38)
        if snow_k > 0.35:
            seat_col = seat_col * (1.0 - 0.45 * snow_k) + SNOW_COL * (0.45 * snow_k)
        for s in np.linspace(-half_w, half_w, 56):
            px = int(round(mx + s * ux))
            py = int(round(my + s * uy))
            if 0 <= px < PW and 0 <= py < PH:
                img[py, px] = seat_col
                if py + 1 < PH:
                    img[py + 1, px] = seat_col * 0.68
        return math.degrees(th)

    def ripple(self, img: np.ndarray, cx: float, cy: float, u: float, strength: float = 0.85) -> None:
        r = 2.0 + 11.0 * u
        ring = np.abs(np.hypot((XX - cx) / r, (YY - cy) / (r * 0.35)) - 1.0) < 0.55 / r + 0.12
        ring &= (YY >= FAR) & (~self.grass)
        k = strength * (1.0 - u) * 0.65
        img[ring] = img[ring] * (1.0 - k) + C(0.82, 0.95, 0.90) * k

    def falling(self, img: np.ndarray, t: float) -> None:
        seen = 0
        for d in self.drops:
            age = (t - d.t0) % LOOP
            if age > d.fall + T_REST:
                continue
            seen += 1
            if age > d.fall:
                if d.water:
                    u = (age - d.fall) / T_REST
                    if u < 0.75:
                        self.ripple(img, d.x0 + d.drift, d.y1, u / 0.75, 0.65)
                else:
                    xi = int(round(d.x0 + d.drift))
                    yi = int(round(d.y1))
                    if 0 <= xi < PW and 0 <= yi < PH:
                        img[yi, xi] = d.col * 0.88
            else:
                u = age / d.fall
                x = d.x0 + d.drift * u + d.amp * math.sin(TAU * d.turns * u + d.ph)
                y = d.y0 + (d.y1 - d.y0) * u + 0.6 * math.sin(TAU * d.turns * 2.0 * u)
                xi, yi = int(round(x)), int(round(y))
                if 0 <= xi < PW and 0 <= yi < PH:
                    img[yi, xi] = d.col
        self.last_leaves = seen

    def fish(self, img: np.ndarray, t: float) -> None:
        def put(px: float, py: float, col: np.ndarray) -> None:
            xi, yi = int(round(px)), int(round(py))
            if 0 <= xi < PW and 0 <= yi < PH:
                img[yi, xi] = col

        for t0, x0, y0, way in JUMPS:
            age = t - t0
            if not (-0.05 < age < T_LEAP + 1.4):
                continue
            x1 = x0 + way * 22.0
            for at, sx in ((0.0, x0), (T_LEAP, x1)):
                a = age - at
                if 0.0 <= a < 1.3:
                    self.ripple(img, sx, y0, a / 1.3, 0.95)
                if 0.0 <= a < 0.55:
                    for j in range(9):
                        dx = (j - 4) * 1.1 + way * 1.0
                        hy = (4.0 + (j % 3) * 2.5) * 4.0 * (a / 0.55) * (1.0 - a / 0.55)
                        put(sx + dx * (a / 0.55 + 0.25), y0 - hy, C(0.86, 0.96, 0.94))

            if 0.0 <= age <= T_LEAP:
                u = age / T_LEAP
                x = x0 + (x1 - x0) * u
                y = y0 - 15.0 * 4.0 * u * (1.0 - u)
                vx = x1 - x0
                vy = -60.0 * (1.0 - 2.0 * u)
                norm = math.hypot(vx, vy) + 1e-6
                dx, dy = vx / norm, vy / norm
                for k in range(-3, 4):
                    col = C(0.82, 0.90, 0.92) if k >= 0 else C(0.32, 0.44, 0.52)
                    put(x + dx * k, y + dy * k, col)
                for side in (-1, 1):
                    put(x - dx * 3.2 + dy * side * 1.1, y - dy * 3.2 - dx * side * 1.1, C(0.45, 0.58, 0.65))

    def butterflies(self, img: np.ndarray, t: float) -> None:
        for idx, (t0, t1, y_base, tint) in enumerate(BUTTERFLIES):
            if not (t0 < t < t1):
                continue
            q = (t - t0) / (t1 - t0)
            x = -4.0 + (PW + 8.0) * q + 8.0 * math.sin(q * TAU * 2.0 + idx)
            y = y_base + 7.0 * math.sin(q * TAU * 1.5 + idx * 1.1) + 2.5 * math.sin(t * 5.0 + idx)
            xi, yi = int(round(x)), int(round(y))
            wings = ((-1, -1), (1, -1), (-1, 0), (1, 0)) if math.sin(t * TAU * 4.0 + idx) > 0 else ((0, -1), (0, 1))
            col = C(*tint)
            for dx, dy in wings:
                if 0 <= xi + dx < PW and 0 <= yi + dy < PH:
                    img[yi + dy, xi + dx] = col
            if 0 <= xi < PW and 0 <= yi < PH:
                img[yi, xi] = C(0.18, 0.12, 0.08)

    def snow_layer(self, img: np.ndarray, t: float, w: np.ndarray) -> None:
        a = float(w[3])
        if a < 0.08:
            self.last_flakes = 0
            return
        fl = self.flakes
        xs = (fl["x"] + 3.0 * t * fl["speed"] + fl["amp"] * np.sin(t * 1.7 + fl["ph"])) % PW
        ys = (fl["y"] + 22.0 * t * fl["speed"]) % PH
        near = fl["near"]
        count = 0
        for i in range(len(xs)):
            xi, yi = int(round(xs[i])), int(round(ys[i]))
            if 0 <= xi < PW and 0 <= yi < PH:
                bright = 0.85 if near[i] else 0.52
                k = a * bright
                img[yi, xi] = img[yi, xi] * (1.0 - k) + SNOW_COL * k
                count += 1
        self.last_flakes = count

    def render_raw(self, t: float) -> tuple[np.ndarray, str, float]:
        t = t % LOOP
        w = seasons(t)
        leaf_k = leafage(t)
        blos_k = blossom_factor(t)
        snow_k = snowfall(t)
        litter_k = leaf_litter(t)

        img = np.zeros((PH, PW, 3), dtype=F32)
        self.sky(img, t, w)
        self.lake(img, t, w)
        self.meadow(img, t, w, blos_k, snow_k, litter_k)
        self.light_beam(img, t, w)
        self.wood_layer(img)
        self.canopy(img, t, w, leaf_k, blos_k)
        img[self.fg_wood_mask] = self.wood_img[self.fg_wood_mask]
        deg = self.swing(img, t, snow_k)
        self.falling(img, t)
        self.fish(img, t)
        self.butterflies(img, t)
        self.snow_layer(img, t, w)

        season_name = SEASONS[int(np.argmax(w))]
        return np.clip(img, 0.0, 1.0), season_name, deg


# ---------------------------------------------------------------------------
# Post-Processing Pipeline (4x Dot-Matrix + Haze + Multi-Scale Bloom + HUD)
# ---------------------------------------------------------------------------
def _make_dot_mask(w: int, h: int, gw: int, gh: int) -> np.ndarray:
    """Create crisp 4x4 radial LED/ASCII-dot cell falloff mask matching 180x288 -> 720x1152."""
    px = (np.arange(w, dtype=F32) + 0.5) * gw / w
    py = (np.arange(h, dtype=F32) + 0.5) * gh / h
    fx = (px % 1.0) - 0.5
    fy = (py % 1.0) - 0.5
    r = np.hypot(fy[:, None], fx[None, :])
    dot = 1.0 - smooth((r - 0.22) / 0.34) * 0.86
    return dot[..., None].astype(F32)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/lucon.ttf",
        "C:/Windows/Fonts/cour.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


class Renderer:
    def __init__(self, scene: Scene):
        self.scene = scene
        dot_arr = (_make_dot_mask(ART_W, ART_H, PW, PH)[:, :, 0] * 255.0).astype(np.uint8)
        self.dot_img = Image.fromarray(dot_arr, mode="L").convert("RGB")
        self.font_hud = _load_font(15)

    def render_art(self, t: float, show_hud: bool = False) -> Image.Image:
        img, season_name, deg = self.scene.render_raw(t)

        # 1. Bayer 4x4 ordered dithering + 32^3 palette quantization
        q = np.clip(((img + (BAYER - 0.5)[..., None] * 0.10) * 32.0).astype(np.int32), 0, 31)
        pix = PALETTE[NEAREST[q[..., 0], q[..., 1], q[..., 2]]]

        # 2. Crisp 4x nearest-neighbor upscale + dot-matrix mask multiply
        pix_img = Image.fromarray((pix * 255.0).astype(np.uint8), mode="RGB")
        crisp = pix_img.resize((ART_W, ART_H), Image.Resampling.NEAREST)
        dotted = ImageChops.multiply(crisp, self.dot_img)

        # 3. Soft dreamy haze filling dark dot gaps
        haze = pix_img.filter(ImageFilter.GaussianBlur(radius=SOFT_R)).resize(
            (ART_W, ART_H), Image.Resampling.BILINEAR
        )
        canvas = Image.blend(dotted, haze, SOFT_ALPHA)

        # 4. Multi-scale additive bloom on bright highlights
        shine = np.clip(pix - 0.74, 0.0, None) * 1.8
        shine_img = Image.fromarray((np.clip(shine, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
        b1 = np.asarray(shine_img.filter(ImageFilter.GaussianBlur(radius=1.0)), dtype=F32) * 0.45
        b2 = np.asarray(shine_img.filter(ImageFilter.GaussianBlur(radius=4.0)), dtype=F32) * 0.40
        b3 = np.asarray(shine_img.filter(ImageFilter.GaussianBlur(radius=9.0)), dtype=F32) * 0.25
        bloom_lo = Image.fromarray((np.clip((b1 + b2 + b3) / 255.0, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
        bloom_hi = bloom_lo.resize((ART_W, ART_H), Image.Resampling.BILINEAR)
        canvas = ImageChops.add(canvas, bloom_hi)

        if show_hud:
            self._draw_hud(canvas, t % LOOP, season_name, deg)
        return canvas

    def _draw_hud(self, canvas: Image.Image, t: float, season_name: str, deg: float) -> None:
        draw = ImageDraw.Draw(canvas)

        def text_shadow(xy: tuple[int, int], txt: str, col: tuple[int, int, int]) -> None:
            x, y = xy
            for ox, oy in ((1, 1), (-1, 0), (1, 0), (0, -1), (0, 1)):
                draw.text((x + ox, y + oy), txt, font=self.font_hud, fill=(8, 12, 10))
            draw.text((x, y), txt, font=self.font_hud, fill=col)

        # Top-right timestamp + pulsing dot
        pulse = 0.6 + 0.4 * math.sin(t * 4.0)
        dot_c = (int(220 * pulse), int(245 * pulse), int(225 * pulse))
        draw.ellipse((ART_W - 103, 16, ART_W - 96, 23), fill=dot_c)
        text_shadow((ART_W - 91, 12), f"t {t:05.2f}s", (235, 242, 236))

        # Bottom-left status line
        if season_name == "winter":
            mid_label = f"flakes {self.scene.last_flakes}"
        elif season_name == "spring":
            mid_label = f"petals {self.scene.last_leaves}"
        else:
            mid_label = f"leaves {self.scene.last_leaves}"
        status = f"{season_name:<8s} sparkles {self.scene.last_sparkles:<4d} {mid_label:<11s} swing {deg:+.1f}°"
        text_shadow((24, ART_H - 34), status, (226, 236, 228))


# ---------------------------------------------------------------------------
# Export to MP4 via ffmpeg
# ---------------------------------------------------------------------------
def _probe_audio_duration(audio_path: str) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            audio_path,
        ],
        text=True,
    ).strip()
    return float(out)


def export_mp4(
    out_path: str,
    renderer: Renderer,
    duration: float = LOOP,
    show_hud: bool = False,
    audio_path: str | None = None,
) -> None:
    n_frames = int(round(duration * FPS))
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{ART_W}x{ART_H}",
        "-r",
        str(FPS),
        "-i",
        "-",
    ]
    if audio_path:
        aud_dur = _probe_audio_duration(audio_path)
        fade_out_st = max(0.0, duration - 1.2)
        if aud_dur < duration - 0.05:
            # Crossfade-loop audio seamlessly to cover the full duration
            cf = min(2.0, aud_dur * 0.25)
            reps = max(2, int(math.ceil((duration + cf) / max(0.5, aud_dur - cf))) + 1)
            for _ in range(reps):
                cmd += ["-i", audio_path]
            chains = [f"[1:a]asetpts=PTS-STARTPTS[a0]"]
            prev = "a0"
            for idx in range(1, reps):
                nxt = f"a{idx}"
                out_lbl = f"m{idx}"
                chains.append(f"[{idx + 1}:a]asetpts=PTS-STARTPTS[{nxt}]")
                chains.append(f"[{prev}][{nxt}]acrossfade=d={cf:.2f}:c1=tri:c2=tri[{out_lbl}]")
                prev = out_lbl
            chains.append(
                f"[{prev}]atrim=0:{duration:.3f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d=0.30,afade=t=out:st={fade_out_st:.3f}:d=1.20[aout]"
            )
            cmd += [
                "-filter_complex",
                ";".join(chains),
                "-map",
                "0:v",
                "-map",
                "[aout]",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "44100",
                "-ac",
                "2",
            ]
        else:
            cmd += [
                "-i",
                audio_path,
                "-filter_complex",
                f"[1:a]atrim=0:{duration:.3f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d=0.30,afade=t=out:st={fade_out_st:.3f}:d=1.20[aout]",
                "-map",
                "0:v",
                "-map",
                "[aout]",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "44100",
                "-ac",
                "2",
            ]
    else:
        cmd += ["-an"]

    cmd += [
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(n_frames):
            t = i / float(FPS)
            frame = renderer.render_art(t, show_hud=show_hud)
            proc.stdin.write(frame.tobytes())
            if (i + 1) % 60 == 0 or i + 1 == n_frames:
                print(f"Exported {i + 1}/{n_frames} frames...", flush=True)
    finally:
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")
    print(f"Saved video to {out_path}")


# ---------------------------------------------------------------------------
# Live PySide6 Interactive Viewer
# ---------------------------------------------------------------------------
def run_live(renderer: Renderer, initial_hud: bool = False) -> None:
    from PySide6 import QtCore, QtGui, QtWidgets

    app = QtWidgets.QApplication(sys.argv)

    class LakesideWindow(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("Lakeside Willow")
            self.show_hud = initial_hud
            self.paused = False
            self.t = 0.0
            self.last_tick = time.perf_counter()

            screen = app.primaryScreen().availableGeometry()
            scale = min(1.0, (screen.height() - 60) / float(ART_H), (screen.width() - 40) / float(ART_W))
            self.resize(int(ART_W * scale), int(ART_H * scale))
            self.setStyleSheet("background-color: #070e09;")

            self.label = QtWidgets.QLabel(self)
            self.label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            layout = QtWidgets.QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(self.label)

            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.timer.start(int(1000 / FPS))
            self.render_frame()

        def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
            k = event.key()
            if k in (QtCore.Qt.Key.Key_Escape, QtCore.Qt.Key.Key_Q):
                self.close()
            elif k == QtCore.Qt.Key.Key_Space:
                self.paused = not self.paused
                self.last_tick = time.perf_counter()
            elif k == QtCore.Qt.Key.Key_C:
                self.show_hud = not self.show_hud
                self.render_frame()
            elif k == QtCore.Qt.Key.Key_1:
                self.t = 1.5
                self.render_frame()
            elif k == QtCore.Qt.Key.Key_2:
                self.t = T_STEP + 1.5
                self.render_frame()
            elif k == QtCore.Qt.Key.Key_3:
                self.t = 2.0 * T_STEP + 1.5
                self.render_frame()
            elif k == QtCore.Qt.Key.Key_4:
                self.t = 3.0 * T_STEP + 1.5
                self.render_frame()

        def tick(self) -> None:
            now = time.perf_counter()
            dt = min(0.25, now - self.last_tick)
            self.last_tick = now
            if not self.paused:
                self.t = (self.t + dt) % LOOP
                self.render_frame()

        def render_frame(self) -> None:
            frame = renderer.render_art(self.t, show_hud=self.show_hud)
            data = frame.tobytes("raw", "RGB")
            qimg = QtGui.QImage(data, frame.width, frame.height, frame.width * 3, QtGui.QImage.Format.Format_RGB888)
            pix = QtGui.QPixmap.fromImage(qimg).scaled(
                self.label.size(),
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation,
            )
            self.label.setPixmap(pix)

    win = LakesideWindow()
    win.show()
    sys.exit(app.exec())


def main() -> None:
    parser = argparse.ArgumentParser(description="Lakeside Willow portrait 10:16 4-season animation")
    parser.add_argument("--export", metavar="FILE", help="Export full 4-season loop to MP4 via ffmpeg")
    parser.add_argument("--duration", type=float, default=LOOP, help="Export duration in seconds (default: 28.0)")
    parser.add_argument("--audio", metavar="FILE", help="Optional audio/video file to mux & loop as soundtrack")
    parser.add_argument("--hud", action="store_true", help="Show HUD indicators on start/export (hidden by default)")
    args = parser.parse_args()

    scene = Scene()
    renderer = Renderer(scene)

    if args.export:
        export_mp4(args.export, renderer, duration=args.duration, show_hud=args.hud, audio_path=args.audio)
    else:
        run_live(renderer, initial_hud=args.hud)


if __name__ == "__main__":
    main()
