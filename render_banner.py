#!/usr/bin/env python3
"""Procedural 5-season lakeside LED-matrix banner renderer (200x125 -> 800x500 WebP)."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

W, H = 200, 125
SCALE = 4
OUT_W, OUT_H = W * SCALE, H * SCALE
T_CYCLE = 20.0
FPS = 8
N_FRAMES = int(T_CYCLE * FPS)  # 160 frames
TAU = 2.0 * np.pi

N_SEASONS = 5
T_STEP = T_CYCLE / N_SEASONS       # 4.0s per season
T_SEASON = 2.6                     # hold duration
T_CHANGE = T_STEP - T_SEASON       # 1.4s crossfade

# Seasonal color tables: [Spring (Cherry Blossom), Summer, Rain, Autumn, Winter]
SKY_TOP = np.array([
    [0.24, 0.34, 0.42],  # Spring: crisp morning blue
    [0.16, 0.28, 0.27],  # Summer: deep warm teal-green
    [0.14, 0.19, 0.25],  # Rain: moody storm slate
    [0.22, 0.24, 0.26],  # Autumn: warm dusk slate
    [0.12, 0.16, 0.24],  # Winter: cold twilight blue
], dtype=np.float32)

SKY_HOR = np.array([
    [0.74, 0.80, 0.84],  # Spring: soft pastel mist
    [0.58, 0.74, 0.62],  # Summer: warm sunlit mist
    [0.36, 0.44, 0.50],  # Rain: misty grey-teal
    [0.78, 0.68, 0.48],  # Autumn: golden horizon
    [0.46, 0.54, 0.64],  # Winter: frosty blue-grey
], dtype=np.float32)

SUN_COL = np.array([
    [1.00, 0.94, 0.86],  # Spring: soft warm white
    [1.00, 0.94, 0.72],  # Summer: bright golden
    [0.55, 0.64, 0.72],  # Rain: diffused overcast
    [1.00, 0.80, 0.44],  # Autumn: deep amber
    [0.72, 0.80, 0.92],  # Winter: pale ice blue
], dtype=np.float32)

PINE_COL = np.array([
    [0.13, 0.24, 0.20],  # Spring
    [0.09, 0.20, 0.14],  # Summer
    [0.09, 0.14, 0.16],  # Rain
    [0.15, 0.18, 0.12],  # Autumn
    [0.10, 0.14, 0.20],  # Winter
], dtype=np.float32)

WATER_FAR = np.array([
    [0.28, 0.56, 0.62],  # Spring
    [0.22, 0.54, 0.54],  # Summer
    [0.16, 0.28, 0.34],  # Rain
    [0.20, 0.46, 0.50],  # Autumn
    [0.20, 0.28, 0.38],  # Winter
], dtype=np.float32)

WATER_NEAR = np.array([
    [0.08, 0.28, 0.36],  # Spring
    [0.04, 0.25, 0.32],  # Summer
    [0.05, 0.13, 0.19],  # Rain
    [0.05, 0.20, 0.28],  # Autumn
    [0.08, 0.13, 0.21],  # Winter
], dtype=np.float32)

GRASS_LIT = np.array([
    [0.56, 0.84, 0.30],  # Spring: fresh bright green
    [0.68, 0.92, 0.22],  # Summer: vibrant sunlit lime
    [0.22, 0.40, 0.18],  # Rain: wet deep green
    [0.88, 0.76, 0.20],  # Autumn: golden ochre
    [0.92, 0.95, 0.99],  # Winter: bright snow
], dtype=np.float32)

GRASS_SHADE = np.array([
    [0.13, 0.25, 0.10],  # Spring
    [0.11, 0.22, 0.06],  # Summer
    [0.07, 0.15, 0.07],  # Rain
    [0.20, 0.16, 0.05],  # Autumn
    [0.44, 0.53, 0.66],  # Winter
], dtype=np.float32)

BEAM_COL = np.array([
    [0.36, 0.34, 0.28],  # Spring
    [0.42, 0.40, 0.22],  # Summer
    [0.08, 0.10, 0.12],  # Rain
    [0.34, 0.23, 0.10],  # Autumn
    [0.08, 0.10, 0.14],  # Winter
], dtype=np.float32)

# Canopy foliage: Spring is cherry blossom pink/white!
LEAF_DARK = np.array([
    [0.46, 0.18, 0.28],  # Spring: deep sakura shadow
    [0.06, 0.18, 0.04],  # Summer: deep forest green
    [0.05, 0.14, 0.06],  # Rain: wet dark green
    [0.36, 0.08, 0.02],  # Autumn: deep crimson
    [0.08, 0.06, 0.06],  # Winter: bare bark
], dtype=np.float32)

LEAF_MID = np.array([
    [0.94, 0.54, 0.70],  # Spring: sakura pink
    [0.24, 0.52, 0.10],  # Summer: lush mid green
    [0.14, 0.36, 0.12],  # Rain: wet mid green
    [0.80, 0.24, 0.04],  # Autumn: vibrant orange
    [0.15, 0.12, 0.11],  # Winter: dark twig
], dtype=np.float32)

LEAF_BRIGHT = np.array([
    [1.00, 0.86, 0.92],  # Spring: sunlit white-pink blossom
    [0.76, 0.95, 0.28],  # Summer: glowing lime highlight
    [0.36, 0.58, 0.26],  # Rain: muted wet highlight
    [1.00, 0.64, 0.14],  # Autumn: golden amber
    [0.88, 0.93, 0.98],  # Winter: frost/snow
], dtype=np.float32)


def smoothstep(x: np.ndarray | float) -> np.ndarray | float:
    c = np.clip(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def seasons(t: float) -> np.ndarray:
    t = t % T_CYCLE
    k = int(t // T_STEP) % N_SEASONS
    rem = t - k * T_STEP
    m = float(smoothstep((rem - T_SEASON) / T_CHANGE))
    w = np.zeros(N_SEASONS, dtype=np.float32)
    w[k] += 1.0 - m
    w[(k + 1) % N_SEASONS] += m
    return w


def blend(w: np.ndarray, table: np.ndarray) -> np.ndarray:
    return (w[:, None] * table).sum(axis=0)


def wind(t: float) -> float:
    return 0.7 * np.sin(TAU * t / 5.0) + 0.35 * np.sin(TAU * t / 2.5 + 0.8)


def value_noise_2d(seed: int, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(seed)
    table = rng.random((256, 256), dtype=np.float32)
    ix = np.floor(grid_x).astype(int)
    iy = np.floor(grid_y).astype(int)
    fx = grid_x - ix
    fy = grid_y - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    ix0, iy0 = ix & 255, iy & 255
    ix1, iy1 = (ix0 + 1) & 255, (iy0 + 1) & 255
    a = table[iy0, ix0]
    b = table[iy0, ix1]
    c = table[iy1, ix0]
    d = table[iy1, ix1]
    return (a * (1 - ux) + b * ux) * (1 - uy) + (c * (1 - ux) + d * ux) * uy


def fbm(seed: int, x: np.ndarray, y: np.ndarray, octaves: int = 3) -> np.ndarray:
    val = np.zeros_like(x, dtype=np.float32)
    amp = 0.5
    freq = 1.0
    for i in range(octaves):
        val += amp * value_noise_2d(seed + i * 31, x * freq, y * freq)
        freq *= 2.05
        amp *= 0.5
    return val


def build_led_cell_mask(scale: int, width: int, height: int) -> np.ndarray:
    """Build a crisp 4x4 LED dot-matrix cell mask (3x3 lit diode + 1px dark gridline)."""
    cy, cx = np.mgrid[0:scale, 0:scale].astype(np.float32)
    center = (scale - 2) * 0.5
    radial = np.hypot(cx - center, cy - center)
    cell = np.clip(1.06 - 0.16 * radial, 0.58, 1.0)
    cell[scale - 1, :] = 0.24
    cell[:, scale - 1] = 0.24
    return np.tile(cell, (height, width))[..., None].astype(np.float32)


def draw_tapered_limb(
    xx: np.ndarray,
    yy: np.ndarray,
    pts: list[tuple[float, float, float]],
    steps: int = 64,
) -> np.ndarray:
    """Rasterize a smooth curved, tapered tree branch from control points (x, y, radius)."""
    mask = np.zeros(xx.shape, dtype=bool)
    p = np.array(pts, dtype=np.float32)
    ts = np.linspace(0.0, 1.0, steps)
    # Catmull-Rom / quadratic-like smooth interpolation via piecewise Bezier or poly
    n = len(p)
    for i in range(n - 1):
        p0 = p[i]
        p1 = p[i + 1]
        for u in np.linspace(0.0, 1.0, max(12, steps // (n - 1))):
            cx = p0[0] + (p1[0] - p0[0]) * u
            cy = p0[1] + (p1[1] - p0[1]) * u
            cr = p0[2] + (p1[2] - p0[2]) * u
            mask |= ((xx - cx) ** 2 + (yy - cy) ** 2) <= (cr * cr)
    return mask


class Scene:
    def __init__(self) -> None:
        self.yy, self.xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.horizon = 55.0
        self.shore = (
            90.0
            + 2.2 * np.sin(self.xx[0] * 0.045 + 0.6)
            + 1.2 * np.cos(self.xx[0] * 0.11)
        )
        self.shore_2d = np.broadcast_to(self.shore[None, :], (H, W))
        self.is_sky = self.yy < self.horizon
        self.is_water = (self.yy >= self.horizon) & (self.yy < self.shore_2d)
        self.is_grass = self.yy >= self.shore_2d

        # Distant pine treeline silhouette
        pine_h = 5.0 + 4.8 * fbm(101, self.xx[0] * 0.24, np.zeros(W, dtype=np.float32), 2)
        self.pine_top = self.horizon - pine_h
        self.is_pine = (self.yy >= self.pine_top[None, :]) & (self.yy < self.horizon)

        # Static fbm textures
        self.mist_tex = fbm(202, self.xx * 0.05, self.yy * 0.10, 3)
        self.bark_tex = fbm(303, self.xx * 0.22, self.yy * 0.10, 3)
        self.blades_tex = value_noise_2d(404, self.xx * 0.75, self.yy * 0.32)
        self.dapple_tex = fbm(505, self.xx * 0.08, self.yy * 0.12, 3)

        # Organic gnarled tree trunk + arched boughs + twigs
        self.trunk_mask, self.branch_mask, self.limb_y, self.branch_top_mask, self.tree_rim = self._build_tree()

        # Rich multi-cluster foliage canopy + hanging willow tendrils
        self.canopy_density, self.canopy_shade, self.tendrils = self._build_foliage()

        # Swing anchor points along the underside of the overarching limb
        self.ropes_x = (88.0, 100.0)
        self.seat_y = 84.0

        # Precompute 800x500 LED dot-matrix cell mask
        self.cell_mask = build_led_cell_mask(SCALE, W, H)

        # Spring wildflowers on the grassy shore
        rng = np.random.default_rng(4242)
        self.flowers: list[tuple[int, int, np.ndarray]] = []
        flower_pal = [
            np.array([1.00, 0.72, 0.84], dtype=np.float32),  # sakura pink
            np.array([1.00, 0.92, 0.42], dtype=np.float32),  # buttercup yellow
            np.array([0.98, 0.98, 1.00], dtype=np.float32),  # white daisy
            np.array([0.78, 0.68, 1.00], dtype=np.float32),  # lavender
        ]
        for _ in range(95):
            fx = int(rng.integers(4, W - 4))
            fy = int(rng.integers(int(self.shore[fx]) + 2, H - 2))
            if not self.trunk_mask[fy, fx]:
                self.flowers.append((fx, fy, flower_pal[int(rng.integers(0, len(flower_pal)))]))

        # Particle seeds
        rng = np.random.default_rng(777)
        self.n_leaves = 55
        self.leaf_x0 = rng.uniform(10.0, 185.0, self.n_leaves)
        self.leaf_y0 = rng.uniform(12.0, 38.0, self.n_leaves)
        self.leaf_phase = rng.uniform(0.0, 1.0, self.n_leaves)
        self.leaf_col_idx = rng.integers(0, 3, self.n_leaves)

        self.n_petals = 65
        self.petal_x0 = rng.uniform(10.0, 185.0, self.n_petals)
        self.petal_y0 = rng.uniform(8.0, 36.0, self.n_petals)
        self.petal_phase = rng.uniform(0.0, 1.0, self.n_petals)

        self.n_snow = 130
        self.snow_x0 = rng.uniform(0.0, W, self.n_snow)
        self.snow_phase = rng.uniform(0.0, 1.0, self.n_snow)
        self.snow_speed = rng.choice([1, 2], self.n_snow)

        self.n_rain = 140
        self.rain_x0 = rng.uniform(0.0, W, self.n_rain)
        self.rain_phase = rng.uniform(0.0, 1.0, self.n_rain)
        self.rain_speed = rng.choice([3, 4], self.n_rain)

        self.n_drops = 24
        self.drop_x = rng.uniform(8.0, W - 24.0, self.n_drops)
        self.drop_y = rng.uniform(self.horizon + 3.0, 87.0, self.n_drops)
        self.drop_phase = rng.uniform(0.0, 1.0, self.n_drops)

        self.n_butterflies = 12
        self.bf_x0 = rng.uniform(18.0, 155.0, self.n_butterflies)
        self.bf_y0 = rng.uniform(58.0, 108.0, self.n_butterflies)
        self.bf_phase = rng.uniform(0.0, 1.0, self.n_butterflies)

        # Twinkling water star-sparkles
        self.n_sparkles = 85
        self.sp_x = rng.integers(4, W - 4, self.n_sparkles)
        self.sp_y = rng.integers(int(self.horizon) + 2, 88, self.n_sparkles)
        self.sp_phase = rng.uniform(0.0, TAU, self.n_sparkles)
        self.sp_freq = rng.choice([2, 3, 4], self.n_sparkles)

        # Fish jumps inside 20s cycle
        self.jumps = [(4.8, 56.0, 72.0, 1.0), (13.2, 128.0, 76.0, -1.0)]

    def _build_tree(self):
        yy, xx = self.yy, self.xx
        # Gnarled main trunk on the right with organic flare & root buttresses
        trunk_cx = 176.0 - 5.0 * smoothstep((88.0 - yy) / 56.0) + 1.8 * np.sin(yy * 0.09)
        trunk_half = 8.5 + 7.5 * smoothstep((yy - 78.0) / 45.0) + 1.4 * np.sin(yy * 0.16)
        trunk_mask = (np.abs(xx - trunk_cx) < trunk_half) & (yy >= 28.0)
        # Left & right root flares
        root_l = (yy > 98.0) & (xx > 144.0) & (xx < trunk_cx) & ((yy - 98.0) > (trunk_cx - xx) * 0.72)
        trunk_mask |= root_l

        # Primary overarching bough curving gracefully from trunk (173, 30) up-left to (14, 24)
        bough_pts = [
            (173.0, 32.0, 5.2),
            (152.0, 24.0, 4.0),
            (126.0, 20.0, 3.0),
            (96.0, 19.5, 2.3),
            (66.0, 21.5, 1.7),
            (38.0, 25.0, 1.2),
            (14.0, 29.5, 0.7),
        ]
        branch_mask = draw_tapered_limb(xx, yy, bough_pts)

        # Record underside y of main bough for swing & tendril anchors
        xs = np.arange(W, dtype=np.float32)
        b_arr = np.array(bough_pts)
        limb_y = np.interp(xs, b_arr[:, 0][::-1], b_arr[:, 1][::-1])

        # Forked upper-right crown branches
        branch_mask |= draw_tapered_limb(xx, yy, [(172.0, 30.0, 3.5), (184.0, 18.0, 2.2), (196.0, 9.0, 1.1)])
        branch_mask |= draw_tapered_limb(xx, yy, [(154.0, 24.0, 2.4), (144.0, 13.0, 1.4), (132.0, 6.0, 0.8)])
        # Forked mid-canopy sub-branches & delicate twigs
        branch_mask |= draw_tapered_limb(xx, yy, [(126.0, 20.0, 1.9), (110.0, 12.0, 1.2), (94.0, 7.0, 0.7)])
        branch_mask |= draw_tapered_limb(xx, yy, [(112.0, 20.0, 1.6), (86.0, 27.0, 1.1), (62.0, 31.0, 0.7)])
        branch_mask |= draw_tapered_limb(xx, yy, [(74.0, 21.0, 1.3), (58.0, 14.0, 0.9), (42.0, 10.0, 0.6)])
        branch_mask |= draw_tapered_limb(xx, yy, [(48.0, 24.0, 1.0), (32.0, 18.0, 0.7), (20.0, 14.0, 0.5)])

        combined = trunk_mask | branch_mask
        shifted_down = np.roll(combined, 1, axis=0)
        shifted_down[0, :] = False
        branch_top = combined & (~shifted_down) & (yy < 54.0) & (xx < 176.0)

        # Sunlit left-edge rim on trunk for 3D cylindrical depth
        shifted_left = np.roll(trunk_mask, 1, axis=1)
        shifted_left[:, 0] = False
        tree_rim = trunk_mask & (~shifted_left)

        return trunk_mask, branch_mask, limb_y, branch_top, tree_rim

    def knot_y(self, rx: float) -> float:
        ix = int(np.clip(round(rx), 0, W - 1))
        return float(self.limb_y[ix]) + 2.0

    def _build_foliage(self):
        yy, xx = self.yy, self.xx
        # Billowing organic canopy clusters with a natural sun-opening around x=78, y=24
        clusters = [
            (176.0, 18.0, 28.0, 18.0),
            (156.0, 34.0, 24.0, 18.0),
            (142.0, 14.0, 28.0, 15.0),
            (116.0, 13.0, 26.0, 14.0),
            (88.0, 10.0, 22.0, 11.0),
            (58.0, 12.0, 24.0, 13.0),
            (32.0, 16.0, 26.0, 15.0),
            (14.0, 24.0, 18.0, 13.0),
            (188.0, 42.0, 18.0, 18.0),
        ]
        dist = np.zeros((H, W), dtype=np.float32)
        for cx, cy, rx, ry in clusters:
            d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
            dist = np.maximum(dist, np.clip(1.0 - d, 0.0, 1.0))

        tex_coarse = fbm(606, xx * 0.14, yy * 0.18, 3)
        tex_fine = value_noise_2d(607, xx * 0.55, yy * 0.55)
        density = smoothstep((dist * 0.84 + tex_coarse * 0.40 + tex_fine * 0.14 - 0.38) / 0.26)

        # Backlit sunlit rim around the canopy opening + top-left highlights
        sun_rim = np.exp(-((xx - 78.0) / 42.0) ** 2 - ((yy - 22.0) / 18.0) ** 2)
        shade = np.clip(0.46 * sun_rim + 0.22 * (1.0 - xx / W) + 0.36 * tex_coarse + 0.12 * tex_fine - 0.10, 0.0, 1.0)

        # Draping willow tendrils
        rng = np.random.default_rng(909)
        tendrils = []
        for _ in range(42):
            tx = float(rng.uniform(12.0, 168.0))
            top_y = float(self.limb_y[int(tx)]) + rng.uniform(-2.0, 3.5)
            length = float(rng.uniform(12.0, 32.0))
            tendrils.append((tx, top_y, length))

        return density, shade, tendrils

    def render_frame(self, t: float) -> np.ndarray:
        w = seasons(t)
        wd = wind(t)
        spring_w, summer_w, rain_w, autumn_w, winter_w = [float(x) for x in w]
        leaf_cover = spring_w * 0.95 + summer_w + rain_w + autumn_w * 0.94 + winter_w * 0.03

        img = np.zeros((H, W, 3), dtype=np.float32)
        yy, xx = self.yy, self.xx

        # ------------------------------------------------------------------
        # 1. Sky, Sun Halo & Distant Pine Horizon
        # ------------------------------------------------------------------
        sky_t = np.clip(yy / self.horizon, 0.0, 1.0)[..., None]
        sky_col = blend(w, SKY_TOP) * (1.0 - sky_t) + blend(w, SKY_HOR) * sky_t
        sun_d = np.sqrt(((xx - 78.0) / 44.0) ** 2 + ((yy - 30.0) / 22.0) ** 2)
        sun_strength = 0.78 * (1.0 - rain_w * 0.72)
        sun_glow = np.exp(-sun_d * 1.75)[..., None] * blend(w, SUN_COL) * sun_strength
        mist = self.mist_tex[..., None] * (0.09 + 0.10 * rain_w) * (1.0 - sky_t)
        sky_col = sky_col + sun_glow + mist

        img[self.is_sky] = sky_col[self.is_sky]
        img[self.is_pine] = blend(w, PINE_COL) * 0.86 + sky_col[self.is_pine] * 0.14

        # ------------------------------------------------------------------
        # 2. Rippling Lake + Mirrored Reflection + Sun-Path & Sparkles
        # ------------------------------------------------------------------
        depth = np.clip((yy - self.horizon) / np.maximum(self.shore_2d - self.horizon, 1.0), 0.0, 1.0)
        water_base = blend(w, WATER_FAR) * (1.0 - depth[..., None]) + blend(w, WATER_NEAR) * depth[..., None]

        ref_y = np.clip((2.0 * self.horizon - yy).astype(int), 0, int(self.horizon) - 1)
        wave_dx = np.round(1.8 * np.sin(yy * 0.65 - TAU * t / 2.5 + xx * 0.07)).astype(int)
        ref_x = np.clip(xx.astype(int) + wave_dx, 0, W - 1)
        reflected = sky_col[ref_y, ref_x]

        water_col = water_base * 0.62 + reflected * 0.38

        # Concentrated bright sun-path reflection (suppressed during rain/winter)
        sun_path = np.exp(-((xx - 64.0) / 20.0) ** 2 - ((yy - 74.0) / 11.0) ** 2)
        w1 = np.sin(yy * 1.25 - TAU * t / 2.5 + np.sin(xx * 0.14 + TAU * t / 5.0) * 1.6)
        w2 = np.cos(xx * 0.24 + yy * 1.8 + TAU * t / 3.3333)
        glint = smoothstep((w1 * 0.55 + w2 * 0.45 - 0.58) / 0.22) * np.exp(-((xx - 66.0) / 44.0) ** 2)
        glint_vis = max(0.0, 1.0 - rain_w * 0.85 - winter_w * 0.60)
        water_col += (glint * 0.65 + sun_path * (0.45 + 0.35 * glint))[..., None] * blend(w, SUN_COL) * glint_vis

        img[self.is_water] = water_col[self.is_water]

        # Crisp twinkling star-sparkles on water
        sp_vis = max(0.0, 1.0 - rain_w * 0.80 - winter_w * 0.40)
        if sp_vis > 0.05:
            for i in range(self.n_sparkles):
                sx, sy = int(self.sp_x[i]), int(self.sp_y[i])
                if self.is_water[sy, sx]:
                    twinkle = max(0.0, np.sin(TAU * t * self.sp_freq[i] / T_CYCLE + self.sp_phase[i])) ** 6
                    if twinkle > 0.15:
                        sp_col = blend(w, SUN_COL) * (twinkle * sp_vis * 0.95)
                        img[sy, sx] = np.clip(img[sy, sx] + sp_col, 0.0, 1.3)

        # ------------------------------------------------------------------
        # 3. Grassy Foreground Bank + Wildflowers (Spring) + Tree Shadow
        # ------------------------------------------------------------------
        grass_lit = blend(w, GRASS_LIT)
        grass_sh = blend(w, GRASS_SHADE)
        blades = 0.78 + 0.34 * self.blades_tex

        shadow_x = smoothstep((xx - (74.0 - (yy - 90.0) * 0.65)) / 42.0)
        dapple = smoothstep((self.dapple_tex + 0.20 - shadow_x * 0.60) / 0.24)
        lit_mask = np.clip(dapple * (1.0 - 0.75 * shadow_x), 0.0, 1.0)[..., None]

        grass_col = (grass_lit * lit_mask + grass_sh * (1.0 - lit_mask)) * blades[..., None]
        clearing = np.exp(-((xx - 44.0) / 26.0) ** 2 - ((yy - 104.0) / 16.0) ** 2) * (1.0 - rain_w * 0.75 - winter_w * 0.5)
        grass_col += clearing[..., None] * blend(w, SUN_COL) * 0.26

        edge = (yy - self.shore_2d) < 1.8
        grass_col[edge] *= 0.60
        img[self.is_grass] = grass_col[self.is_grass]

        # Spring wildflowers dotted on the grass
        if spring_w > 0.05:
            for fx, fy, fcol in self.flowers:
                img[fy, fx] = img[fy, fx] * (1.0 - spring_w * 0.9) + fcol * (spring_w * 0.9)

        # ------------------------------------------------------------------
        # 4. Leaping Fish & Raindrop Ripples
        # ------------------------------------------------------------------
        t_leap = 0.9
        for t0, x0, y0, way in self.jumps:
            age = (t - t0) % T_CYCLE
            if age <= t_leap + 1.4:
                x1 = x0 + way * 16.0
                for at, sx in ((0.0, x0), (t_leap, x1)):
                    a = age - at
                    if 0.0 <= a < 1.35:
                        u = a / 1.35
                        r = 1.8 + u * 12.0
                        ring = np.abs(np.hypot((xx - sx) / r, (yy - y0) / (r * 0.35)) - 1.0) < (0.7 / r)
                        ring &= self.is_water
                        fade = (1.0 - u) * 0.75
                        img[ring] = img[ring] * (1.0 - fade) + np.array([0.85, 0.96, 0.94], dtype=np.float32) * fade
                if 0.0 <= age < t_leap:
                    p = age / t_leap
                    fx = int(round(x0 + way * 16.0 * p))
                    fy = int(round(y0 - 4.0 * 8.5 * p * (1.0 - p)))
                    if 1 <= fx < W - 1 and 1 <= fy < H - 1:
                        img[fy, fx] = [0.15, 0.22, 0.25]
                        img[fy, fx - int(way)] = [0.22, 0.32, 0.35]

        # Raindrop splash rings on the lake during Rain season
        if rain_w > 0.05:
            for i in range(self.n_drops):
                u = (t * 1.4 / T_CYCLE + self.drop_phase[i]) % 1.0
                r = 0.8 + u * 5.0
                dx, dy = self.drop_x[i], self.drop_y[i]
                ring = np.abs(np.hypot((xx - dx) / r, (yy - dy) / (r * 0.36)) - 1.0) < (0.65 / max(r, 0.8))
                ring &= self.is_water
                fade = (1.0 - u) * 0.55 * rain_w
                img[ring] = img[ring] * (1.0 - fade) + np.array([0.62, 0.76, 0.84], dtype=np.float32) * fade

        # ------------------------------------------------------------------
        # 5. Volumetric Cinematic Sunbeams (God Rays)
        # ------------------------------------------------------------------
        beam_strength = spring_w * 0.78 + summer_w * 0.90 + rain_w * 0.12 + autumn_w * 0.58 + winter_w * 0.22
        ang = (xx - 74.0) / np.maximum(yy + 24.0, 1.0)
        b1 = 0.5 + 0.5 * np.sin(ang * 13.0 + 0.8)
        b2 = 0.5 + 0.5 * np.sin(ang * 21.0 + wd * 0.14)
        beam = (
            smoothstep((b1 * b2 - 0.26) / 0.38)
            * smoothstep((yy - 20.0) / 18.0)
            * (1.0 - smoothstep((yy - 90.0) / 28.0))
        )
        img += beam[..., None] * blend(w, BEAM_COL) * beam_strength

        # ------------------------------------------------------------------
        # 6. Gnarled Tree Trunk, Branches, Rim Light & Winter Snow Caps
        # ------------------------------------------------------------------
        bark = np.array([0.07, 0.04, 0.03], dtype=np.float32)
        bark_hi = np.array([0.19, 0.12, 0.08], dtype=np.float32)
        bark_t = np.clip(self.bark_tex * 0.85, 0.0, 1.0)[..., None]
        tree_col = bark * (1.0 - bark_t) + bark_hi * bark_t
        # Subtle warm rim-light along left edge of trunk
        tree_col[self.tree_rim] += blend(w, SUN_COL) * (0.14 * (1.0 - rain_w * 0.7))

        tree_all = self.trunk_mask | self.branch_mask
        img[tree_all] = np.clip(tree_col[tree_all], 0.0, 1.0)

        if winter_w > 0.05:
            snow_cap = np.array([0.88, 0.93, 0.98], dtype=np.float32)
            img[self.branch_top_mask] = (
                img[self.branch_top_mask] * (1.0 - winter_w) + snow_cap * winter_w
            )

        # ------------------------------------------------------------------
        # 7. Hero Two-Rope Wooden Swing
        # ------------------------------------------------------------------
        th = 0.068 * np.sin(TAU * t / 5.0)
        rope_col = np.array([0.86, 0.78, 0.58], dtype=np.float32)
        ends = []
        for rx in self.ropes_x:
            ky = self.knot_y(rx)
            length = self.seat_y - ky
            ex = rx + length * np.sin(th)
            ey = ky + length * np.cos(th)
            ends.append((ex, ey))
            steps = int(np.ceil(length)) * 2
            for s in range(steps + 1):
                u = s / max(steps, 1)
                px = int(round(rx + (ex - rx) * u))
                py = int(round(ky + (ey - ky) * u))
                if 0 <= px < W and 0 <= py < H:
                    img[py, px] = img[py, px] * 0.20 + rope_col * 0.80

        (x0_s, y0_s), (x1_s, y1_s) = ends
        sx0 = max(0, int(round(min(x0_s, x1_s))) - 2)
        sx1 = min(W - 1, int(round(max(x0_s, x1_s))) + 2)
        sy = int(np.clip(round(0.5 * (y0_s + y1_s)), 0, H - 2))
        img[sy, sx0 : sx1 + 1] = [0.68, 0.50, 0.30] if winter_w < 0.5 else [0.88, 0.92, 0.98]
        img[sy + 1, sx0 : sx1 + 1] = [0.24, 0.14, 0.08]

        # ------------------------------------------------------------------
        # 8. Canopy Foliage (Cherry Blossoms in Spring) & Willow Tendrils
        # ------------------------------------------------------------------
        if leaf_cover > 0.02:
            c_dark = blend(w, LEAF_DARK)
            c_mid = blend(w, LEAF_MID)
            c_bri = blend(w, LEAF_BRIGHT)
            sh = self.canopy_shade[..., None]
            fol_col = np.where(
                sh < 0.5,
                c_dark * (1.0 - sh * 2.0) + c_mid * (sh * 2.0),
                c_mid * (1.0 - (sh - 0.5) * 2.0) + c_bri * ((sh - 0.5) * 2.0),
            )
            alpha = (self.canopy_density * leaf_cover)[..., None] * 0.93
            img = img * (1.0 - alpha) + fol_col * alpha

        tendril_col = blend(w, LEAF_BRIGHT) * 0.72 + blend(w, LEAF_MID) * 0.28
        tendril_alpha = 0.82 * (spring_w * 0.9 + summer_w + rain_w + autumn_w * 0.88 + winter_w * 0.26)
        for idx, (tx, top_y, t_len) in enumerate(self.tendrils):
            steps = int(t_len)
            for s in range(steps):
                frac = s / max(steps, 1)
                sway = wd * 1.3 * frac * np.sin(idx * 1.7 + frac * 2.0)
                px = int(round(tx + sway))
                py = int(round(top_y + s))
                if 0 <= px < W and 0 <= py < H:
                    img[py, px] = img[py, px] * (1.0 - tendril_alpha) + tendril_col * tendril_alpha

        # ------------------------------------------------------------------
        # 9. Seasonal Particles (Petals, Butterflies, Rain, Leaves, Snow)
        # ------------------------------------------------------------------
        if spring_w > 0.05:
            for i in range(self.n_petals):
                u = (t / T_CYCLE + self.petal_phase[i]) % 1.0
                px = int(round(self.petal_x0[i] + np.sin(u * TAU * 2.0 + i) * 7.0 - u * 14.0)) % W
                py = int(round(self.petal_y0[i] + u * (H - 12.0))) % H
                pcol = np.array([1.0, 0.76, 0.88], dtype=np.float32) if i % 2 == 0 else np.array([1.0, 0.92, 0.96], dtype=np.float32)
                img[py, px] = img[py, px] * (1.0 - spring_w * 0.9) + pcol * (spring_w * 0.9)

        if summer_w > 0.05:
            for i in range(self.n_butterflies):
                ph = (t / T_CYCLE + self.bf_phase[i]) * TAU
                bx = int(round(self.bf_x0[i] + np.sin(ph * 2.0 + i) * 8.0))
                by = int(round(self.bf_y0[i] + np.cos(ph * 3.0 + i) * 5.0))
                if 0 <= bx < W and 0 <= by < H:
                    flap = 0.65 + 0.35 * np.sin(ph * 8.0)
                    bcol = np.array([1.0, 0.94, 0.52], dtype=np.float32) * flap
                    img[by, bx] = img[by, bx] * (1.0 - summer_w) + bcol * summer_w

        if rain_w > 0.05:
            rcol = np.array([0.65, 0.78, 0.88], dtype=np.float32)
            for i in range(self.n_rain):
                u = (t * self.rain_speed[i] / T_CYCLE + self.rain_phase[i]) % 1.0
                rx0 = self.rain_x0[i] - u * 22.0
                ry0 = u * H
                for s in range(3):
                    px = int(round(rx0 - s * 0.45)) % W
                    py = int(round(ry0 + s)) % H
                    img[py, px] = img[py, px] * (1.0 - rain_w * 0.65) + rcol * (rain_w * 0.65)

        if autumn_w > 0.05:
            fall_pal = np.array([[0.98, 0.44, 0.08], [1.0, 0.72, 0.16], [0.88, 0.22, 0.06]], dtype=np.float32)
            for i in range(self.n_leaves):
                u = (t / T_CYCLE + self.leaf_phase[i]) % 1.0
                lx = int(round(self.leaf_x0[i] + np.sin(u * TAU * 2.0 + i) * 7.0 - u * 12.0))
                ly = int(round(self.leaf_y0[i] + u * (H - 14.0)))
                if 0 <= lx < W and 0 <= ly < H:
                    lcol = fall_pal[self.leaf_col_idx[i]]
                    img[ly, lx] = img[ly, lx] * (1.0 - autumn_w) + lcol * autumn_w

        if winter_w > 0.05:
            for i in range(self.n_snow):
                u = (t * self.snow_speed[i] / T_CYCLE + self.snow_phase[i]) % 1.0
                sx = int(round(self.snow_x0[i] + np.sin(u * TAU + i) * 5.0 + u * 14.0)) % W
                sy = int(round(u * H)) % H
                img[sy, sx] = img[sy, sx] * (1.0 - winter_w * 0.92) + np.array([0.96, 0.98, 1.0], dtype=np.float32) * (winter_w * 0.92)

        # ------------------------------------------------------------------
        # 10. Post-Processing: 4x Nearest -> LED Dot-Matrix Mask -> Cinematic Bloom
        # ------------------------------------------------------------------
        hdr_shine = np.clip(img - 0.60, 0.0, 1.0)
        base_im = Image.fromarray((np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")

        led_hi = np.asarray(base_im.resize((OUT_W, OUT_H), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
        led_hi *= self.cell_mask

        shine_im = Image.fromarray((hdr_shine * 255.0).astype(np.uint8), mode="RGB").resize(
            (OUT_W, OUT_H), Image.Resampling.BILINEAR
        )
        bloom_tight = np.asarray(shine_im.filter(ImageFilter.GaussianBlur(radius=4.0)), dtype=np.float32) / 255.0
        bloom_wide = np.asarray(shine_im.filter(ImageFilter.GaussianBlur(radius=12.0)), dtype=np.float32) / 255.0
        haze_wide = np.asarray(
            base_im.resize((OUT_W, OUT_H), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=7.0)),
            dtype=np.float32,
        ) / 255.0

        final_rgb = np.clip(
            led_hi * 0.94 + haze_wide * 0.10 + bloom_tight * 0.42 + bloom_wide * 0.28,
            0.0,
            1.0,
        )
        return (final_rgb * 255.0).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 20s 5-season lakeside LED-matrix WebP banner.")
    parser.add_argument("--out", default="assets/lakeside-banner.webp", help="Output WebP path")
    parser.add_argument("--keyframes", default="", help="Optional directory to save 5 season keyframes")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    scene = Scene()
    frames_pil: list[Image.Image] = []
    # Save one keyframe in the middle of each of the 5 seasons
    key_indices = {int(round((k + 0.3) * N_FRAMES / N_SEASONS)) for k in range(N_SEASONS)}
    kf_dir = Path(args.keyframes) if args.keyframes else None
    if kf_dir:
        kf_dir.mkdir(parents=True, exist_ok=True)

    for i in range(N_FRAMES):
        t = (i / N_FRAMES) * T_CYCLE
        rgb = scene.render_frame(t)
        im = Image.fromarray(rgb, mode="RGB")
        if kf_dir and i in key_indices:
            im.save(kf_dir / f"season_{i:03d}.png")
        frames_pil.append(im)

    frames_pil[0].save(
        out_path,
        format="WEBP",
        save_all=True,
        append_images=frames_pil[1:],
        duration=int(round(1000 / FPS)),
        loop=0,
        quality=40,
        method=4,
        minimize_size=True,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Rendered {N_FRAMES} frames -> {out_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
