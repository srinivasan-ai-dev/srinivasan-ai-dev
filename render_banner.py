#!/usr/bin/env python3
"""Procedural 5-season lakeside LED-matrix banner renderer (200x108 -> 800x432 WebP)."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

W, H = 200, 108
SCALE = 4
OUT_W, OUT_H = W * SCALE, H * SCALE
T_CYCLE = 25.0
FPS = 6
N_FRAMES = int(T_CYCLE * FPS)  # 150 frames (5.0s per season)
TAU = 2.0 * np.pi

N_SEASONS = 5
T_STEP = T_CYCLE / N_SEASONS       # 5.0s per season
T_SEASON = 1.6                     # hold peak
T_CHANGE = T_STEP - T_SEASON       # 3.4s super-slow dissolve transition

# Season order: [Summer, Spring (after Summer), Rain, Autumn, Winter]
SKY_TOP = np.array([
    [0.14, 0.28, 0.27],  # 0: Summer
    [0.24, 0.38, 0.50],  # 1: Spring
    [0.10, 0.14, 0.20],  # 2: Rain
    [0.20, 0.22, 0.26],  # 3: Autumn
    [0.14, 0.19, 0.28],  # 4: Winter
], dtype=np.float32)

SKY_HOR = np.array([
    [0.58, 0.75, 0.63],  # 0: Summer
    [0.72, 0.78, 0.84],  # 1: Spring
    [0.34, 0.42, 0.48],  # 2: Rain
    [0.78, 0.66, 0.46],  # 3: Autumn
    [0.48, 0.56, 0.68],  # 4: Winter
], dtype=np.float32)

SUN_COL = np.array([
    [1.00, 0.95, 0.74],  # 0: Summer
    [1.00, 0.92, 0.82],  # 1: Spring
    [0.48, 0.56, 0.64],  # 2: Rain
    [1.00, 0.80, 0.44],  # 3: Autumn
    [0.76, 0.84, 0.96],  # 4: Winter
], dtype=np.float32)

PINE_COL = np.array([
    [0.07, 0.18, 0.12],
    [0.12, 0.24, 0.20],
    [0.08, 0.12, 0.15],
    [0.13, 0.16, 0.10],
    [0.11, 0.15, 0.22],
], dtype=np.float32)

WATER_FAR = np.array([
    [0.18, 0.56, 0.56],
    [0.24, 0.56, 0.62],
    [0.15, 0.24, 0.30],
    [0.18, 0.47, 0.52],
    [0.22, 0.31, 0.42],
], dtype=np.float32)

WATER_NEAR = np.array([
    [0.04, 0.22, 0.30],
    [0.06, 0.26, 0.34],
    [0.04, 0.10, 0.16],
    [0.04, 0.19, 0.27],
    [0.08, 0.14, 0.22],
], dtype=np.float32)

GRASS_LIT = np.array([
    [0.68, 0.90, 0.22],  # Summer
    [0.54, 0.84, 0.28],  # Spring
    [0.16, 0.32, 0.14],  # Rain
    [0.88, 0.76, 0.20],  # Autumn
    [0.92, 0.96, 1.00],  # Winter
], dtype=np.float32)

GRASS_SHADE = np.array([
    [0.08, 0.17, 0.05],
    [0.10, 0.20, 0.08],
    [0.05, 0.12, 0.06],
    [0.16, 0.13, 0.04],
    [0.44, 0.53, 0.66],
], dtype=np.float32)

BEAM_COL = np.array([
    [0.38, 0.36, 0.20],  # Summer
    [0.32, 0.30, 0.25],  # Spring
    [0.04, 0.05, 0.07],  # Rain
    [0.32, 0.22, 0.09],  # Autumn
    [0.08, 0.10, 0.14],  # Winter
], dtype=np.float32)

LEAF_DARK = np.array([
    [0.02, 0.10, 0.02],  # Summer: deep video-authentic emerald shadow
    [0.34, 0.10, 0.18],  # Spring: deep sakura plum shadow
    [0.03, 0.09, 0.04],  # Rain
    [0.26, 0.05, 0.01],  # Autumn: deep burnt crimson
    [0.07, 0.05, 0.05],  # Winter
], dtype=np.float32)

LEAF_MID = np.array([
    [0.22, 0.56, 0.09],  # Summer
    [0.92, 0.48, 0.66],  # Spring: sakura pink
    [0.11, 0.29, 0.10],  # Rain
    [0.82, 0.24, 0.03],  # Autumn: fiery orange
    [0.14, 0.11, 0.10],  # Winter
], dtype=np.float32)

LEAF_BRIGHT = np.array([
    [0.86, 1.00, 0.36],  # Summer: glowing backlit leaf clusters
    [1.00, 0.90, 0.95],  # Spring: luminous sakura highlights
    [0.24, 0.44, 0.18],  # Rain
    [1.00, 0.72, 0.18],  # Autumn: glowing gold-amber
    [0.90, 0.94, 0.99],  # Winter
], dtype=np.float32)


def smoothstep(x: np.ndarray | float) -> np.ndarray | float:
    c = np.clip(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def season_info(t: float) -> tuple[int, int, float]:
    """Return (current_season_idx, next_season_idx, slow_dissolve_progress [0..1])."""
    t = t % T_CYCLE
    k = int(t // T_STEP) % N_SEASONS
    rem = t - k * T_STEP
    m = float(smoothstep((rem - T_SEASON) / T_CHANGE))
    return k, (k + 1) % N_SEASONS, m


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
    """Build a crisp circular-diode LED dot-matrix mask matching the reference video."""
    cy, cx = np.mgrid[0:scale, 0:scale].astype(np.float32)
    center = (scale - 1.5) * 0.5
    radial = np.hypot(cx - center, cy - center)
    cell = np.clip(1.12 - 0.16 * radial, 0.55, 1.04)
    cell[scale - 1, :] *= 0.58
    cell[:, scale - 1] *= 0.58
    return np.tile(cell, (height, width))[..., None].astype(np.float32)


def draw_curved_branch(
    xx: np.ndarray,
    yy: np.ndarray,
    pts: list[tuple[float, float, float]],
    samples: int = 96,
) -> np.ndarray:
    """Rasterize a smooth curved, tapered branch from control points (x, y, radius)."""
    p = np.array(pts, dtype=np.float32)
    t_ctrl = np.linspace(0.0, 1.0, len(p))
    t_eval = np.linspace(0.0, 1.0, samples)
    cx_arr = np.interp(t_eval, t_ctrl, p[:, 0])
    cy_arr = np.interp(t_eval, t_ctrl, p[:, 1])
    cr_arr = np.interp(t_eval, t_ctrl, p[:, 2])
    if len(p) >= 3:
        k = np.array([0.2, 0.6, 0.2], dtype=np.float32)
        for _ in range(4):
            cx_arr[1:-1] = np.convolve(cx_arr, k, mode="valid")
            cy_arr[1:-1] = np.convolve(cy_arr, k, mode="valid")
    mask = np.zeros(xx.shape, dtype=bool)
    for cx, cy, cr in zip(cx_arr, cy_arr, cr_arr):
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
        pine_h = 4.5 + 4.5 * fbm(101, self.xx[0] * 0.24, np.zeros(W, dtype=np.float32), 2)
        self.pine_top = self.horizon - pine_h
        self.is_pine = (self.yy >= self.pine_top[None, :]) & (self.yy < self.horizon)

        # Static fbm textures for organic bark, foliage, water, grass & patchy dissolve
        self.mist_tex = fbm(202, self.xx * 0.05, self.yy * 0.10, 3)
        self.cloud_tex = fbm(205, self.xx * 0.04, self.yy * 0.09, 3)
        self.dissolve_tex = fbm(211, self.xx * 0.09, self.yy * 0.13, 3)
        self.bark_ridge = fbm(303, self.xx * 0.85, self.yy * 0.06, 3)
        self.bark_fissure = value_noise_2d(304, self.xx * 1.6, self.yy * 0.16)
        self.blades_tex = value_noise_2d(404, self.xx * 0.95, self.yy * 0.42)
        self.dapple_tex = fbm(505, self.xx * 0.08, self.yy * 0.12, 3)

        # Realistic tree trunk, branches, and rim lights
        (
            self.trunk_mask,
            self.branch_mask,
            self.limb_y,
            self.branch_top_mask,
            self.tree_rim,
            self.limb_rim,
            self.trunk_cx,
            self.trunk_half,
        ) = self._build_tree()

        # Full, dense canopy with backlit dapple pockets & swaying willow curtains
        self.canopy_density, self.canopy_shade, self.tendrils = self._build_foliage()

        # Swing anchor points
        self.ropes_x = (94.0, 106.0)
        self.seat_y = 84.0

        # Precompute 800x432 LED dot-matrix cell mask
        self.cell_mask = build_led_cell_mask(SCALE, W, H)

        # Spring wildflowers & fallen sakura petals carpeting the grassy shore
        rng = np.random.default_rng(4242)
        self.flowers: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        flower_pal = [
            (np.array([1.00, 0.72, 0.88], dtype=np.float32), np.array([1.00, 0.94, 0.70], dtype=np.float32)),
            (np.array([1.00, 0.56, 0.78], dtype=np.float32), np.array([1.00, 0.90, 0.94], dtype=np.float32)),
            (np.array([1.00, 0.90, 0.36], dtype=np.float32), np.array([0.92, 0.56, 0.12], dtype=np.float32)),
            (np.array([0.98, 0.98, 1.00], dtype=np.float32), np.array([1.00, 0.88, 0.42], dtype=np.float32)),
            (np.array([0.82, 0.70, 1.00], dtype=np.float32), np.array([1.00, 0.96, 0.76], dtype=np.float32)),
        ]
        for _ in range(92):
            fx = int(rng.integers(3, W - 3))
            fy = int(rng.integers(int(self.shore[fx]) + 2, H - 2))
            if not self.trunk_mask[fy, fx]:
                petal_c, center_c = flower_pal[int(rng.integers(0, len(flower_pal)))]
                self.flowers.append((fx, fy, petal_c, center_c))

        # Fallen sakura petals resting on the grass & floating on the lake in Spring
        self.ground_petals: list[tuple[int, int, np.ndarray]] = []
        for _ in range(130):
            gx = int(rng.integers(2, W - 2))
            gy = int(rng.integers(int(self.shore[gx]) + 1, H - 1))
            if not self.trunk_mask[gy, gx]:
                gcol = np.array([1.00, 0.74, 0.88], dtype=np.float32) if rng.random() > 0.4 else np.array([1.00, 0.90, 0.95], dtype=np.float32)
                self.ground_petals.append((gx, gy, gcol))
        self.water_petals: list[tuple[float, float, float]] = [
            (float(rng.uniform(4.0, W - 22.0)), float(rng.uniform(self.horizon + 2.0, 88.0)), float(rng.uniform(0.0, TAU)))
            for _ in range(42)
        ]

        # Particle seeds
        rng = np.random.default_rng(777)
        self.n_leaves = 60
        self.leaf_x0 = rng.uniform(24.0, 192.0, self.n_leaves)
        self.leaf_y0 = rng.uniform(10.0, 36.0, self.n_leaves)
        self.leaf_phase = rng.uniform(0.0, 1.0, self.n_leaves)
        self.leaf_col_idx = rng.integers(0, 3, self.n_leaves)

        self.n_petals = 165
        self.petal_x0 = rng.uniform(0.0, W, self.n_petals)
        self.petal_y0 = rng.uniform(4.0, 42.0, self.n_petals)
        self.petal_phase = rng.uniform(0.0, 1.0, self.n_petals)
        self.petal_speed = rng.choice([1, 2], self.n_petals)

        self.n_snow = 140
        self.snow_x0 = rng.uniform(0.0, W, self.n_snow)
        self.snow_phase = rng.uniform(0.0, 1.0, self.n_snow)
        self.snow_speed = rng.choice([1, 2], self.n_snow)

        self.n_rain = 180
        self.rain_x0 = rng.uniform(-10.0, W + 30.0, self.n_rain)
        self.rain_phase = rng.uniform(0.0, 1.0, self.n_rain)
        self.rain_speed = rng.choice([5, 6, 7], self.n_rain)
        self.rain_len = rng.integers(10, 19, self.n_rain)
        self.rain_alpha = rng.uniform(0.16, 0.42, self.n_rain).astype(np.float32)

        self.n_drops = 32
        self.drop_x = rng.uniform(6.0, W - 28.0, self.n_drops)
        self.drop_y = rng.uniform(self.horizon + 2.0, 88.0, self.n_drops)
        self.drop_phase = rng.uniform(0.0, 1.0, self.n_drops)

        self.n_butterflies = 26
        self.bf_x0 = rng.uniform(14.0, 165.0, self.n_butterflies)
        self.bf_y0 = rng.uniform(46.0, H - 5.0, self.n_butterflies)
        self.bf_phase = rng.uniform(0.0, 1.0, self.n_butterflies)

        self.swim_fish = [
            (38.0, 66.0, 1.0, 0.0),
            (118.0, 72.0, -1.0, 0.35),
            (72.0, 80.0, 1.0, 0.68),
            (142.0, 63.0, -1.0, 0.18),
        ]

        self.n_motes = 46
        self.mote_x0 = rng.uniform(24.0, 136.0, self.n_motes)
        self.mote_y0 = rng.uniform(18.0, H - 8.0, self.n_motes)
        self.mote_phase = rng.uniform(0.0, TAU, self.n_motes)

        self.n_sparkles = 125
        self.sp_x = rng.integers(4, W - 4, self.n_sparkles)
        self.sp_y = rng.integers(int(self.horizon) + 2, 88, self.n_sparkles)
        self.sp_phase = rng.uniform(0.0, TAU, self.n_sparkles)
        self.sp_freq = rng.choice([2, 3, 4], self.n_sparkles)

        self.jumps = [(2.0, 54.0, 72.0, 1.0), (6.8, 128.0, 76.0, -1.0), (9.0, 84.0, 68.0, 1.0)]

    def _build_tree(self):
        yy, xx = self.yy, self.xx
        trunk_cx = 172.0 - 4.5 * smoothstep((88.0 - yy) / 56.0) + 1.6 * np.sin(yy * 0.08)
        base_flare = 6.5 * smoothstep((yy - 86.0) / 22.0) ** 1.5
        trunk_half = 7.2 + base_flare + 0.9 * np.sin(yy * 0.14)
        trunk_mask = (np.abs(xx - trunk_cx) < trunk_half) & (yy >= 28.0)

        branch_mask = draw_curved_branch(xx, yy, [(168.0, 38.0, 6.2), (166.0, 29.0, 4.8), (156.0, 22.0, 3.6)])

        bough_pts = [
            (166.0, 29.0, 4.4),
            (148.0, 21.5, 3.4),
            (126.0, 18.0, 2.5),
            (102.0, 18.5, 2.0),
            (78.0, 20.5, 1.4),
            (56.0, 23.5, 0.9),
            (40.0, 26.5, 0.55),
        ]
        branch_mask |= draw_curved_branch(xx, yy, bough_pts)

        xs = np.arange(W, dtype=np.float32)
        b_arr = np.array(bough_pts)
        limb_y = np.interp(xs, b_arr[:, 0][::-1], b_arr[:, 1][::-1])

        extra_branches = [
            [(168.0, 31.0, 4.0), (178.0, 22.0, 2.8), (190.0, 14.0, 1.5), (197.0, 9.0, 0.8)],
            [(176.0, 25.0, 2.2), (187.0, 27.0, 1.4), (196.0, 30.0, 0.7)],
            [(167.0, 29.0, 3.2), (162.0, 16.0, 2.0), (156.0, 7.0, 0.9)],
            [(148.0, 21.5, 2.3), (140.0, 13.0, 1.4), (130.0, 6.0, 0.7)],
            [(140.0, 14.0, 1.2), (148.0, 7.0, 0.65)],
            [(126.0, 18.0, 1.9), (116.0, 11.0, 1.1), (104.0, 6.0, 0.6)],
            [(104.0, 18.5, 1.4), (92.0, 12.0, 0.85), (80.0, 7.5, 0.5)],
            [(132.0, 19.0, 1.4), (120.0, 25.5, 0.9), (112.0, 29.0, 0.5)],
            [(80.0, 20.5, 1.1), (68.0, 15.0, 0.75), (56.0, 11.0, 0.45)],
            [(64.0, 22.0, 0.9), (52.0, 27.0, 0.6), (42.0, 30.0, 0.4)],
        ]
        for pts in extra_branches:
            branch_mask |= draw_curved_branch(xx, yy, pts)

        combined = trunk_mask | branch_mask
        shifted_down = np.roll(combined, 1, axis=0)
        shifted_down[0, :] = False
        branch_top = combined & (~shifted_down) & (yy < 54.0) & (xx < 194.0)

        shifted_left = np.roll(trunk_mask, 1, axis=1)
        shifted_left[:, 0] = False
        tree_rim = trunk_mask & (~shifted_left)

        shifted_up = np.roll(branch_mask, -1, axis=0)
        shifted_up[-1, :] = False
        limb_rim = branch_mask & (~shifted_up) & (xx < 166.0)

        return trunk_mask, branch_mask, limb_y, branch_top, tree_rim, limb_rim, trunk_cx, trunk_half

    def knot_y(self, rx: float) -> float:
        ix = int(np.clip(round(rx), 0, W - 1))
        return float(self.limb_y[ix]) + 2.0

    def _build_foliage(self):
        yy, xx = self.yy, self.xx
        rng = np.random.default_rng(1337)

        clumps: list[tuple[float, float, float, float]] = []
        arch_anchors = [
            (190.0, 14.0, 22.0, 18.0),
            (190.0, 34.0, 18.0, 18.0),
            (172.0, 14.0, 24.0, 16.0),
            (164.0, 28.0, 20.0, 15.0),
            (146.0, 10.0, 24.0, 14.0),
            (122.0, 9.0, 24.0, 13.0),
            (98.0, 8.5, 22.0, 12.0),
            (74.0, 9.5, 22.0, 12.0),
            (50.0, 11.0, 22.0, 13.0),
            (26.0, 13.0, 22.0, 14.0),
            (6.0, 17.0, 18.0, 15.0),
        ]
        for ax, ay, sx, sy in arch_anchors:
            for _ in range(20):
                cx = ax + float(rng.uniform(-sx * 0.78, sx * 0.78))
                cy = ay + float(rng.uniform(-sy * 0.70, sy * 0.70))
                rx = float(rng.uniform(4.8, 11.0))
                ry = float(rng.uniform(3.8, 9.0))
                clumps.append((cx, cy, rx, ry))

        dist = np.zeros((H, W), dtype=np.float32)
        for cx, cy, rx, ry in clumps:
            d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
            dist = np.maximum(dist, np.clip(1.0 - d, 0.0, 1.0))

        # Thick 4.5px foliage cushion covering EVERY branch completely (zero exposed sticks)
        branch_halo = np.zeros((H, W), dtype=np.float32)
        b_pad = self.branch_mask.astype(np.float32)
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                if dx * dx + dy * dy <= 20:
                    branch_halo = np.maximum(branch_halo, np.roll(np.roll(b_pad, dy, axis=0), dx, axis=1))
        branch_halo *= (yy < 40.0)

        leaf_clump = fbm(606, xx * 0.28, yy * 0.34, 3)
        leaf_micro = value_noise_2d(607, xx * 1.0, yy * 1.0)
        canopy_base = smoothstep((dist * 0.98 + leaf_clump * 0.42 + leaf_micro * 0.20 - 0.31) / 0.20)
        # Ensure branches are solidly blanketed in leaves (1.0 opacity over branches + inner foliage)
        branch_blanket = smoothstep((branch_halo * 0.92 + leaf_clump * 0.28 - 0.25) / 0.22)
        density = np.maximum(canopy_base, branch_blanket)

        # Keep swing knot points just barely clear underneath so ropes hang cleanly
        knot_clear = (
            np.exp(-((xx - 94.0) / 3.0) ** 2 - ((yy - 24.0) / 3.5) ** 2)
            + np.exp(-((xx - 106.0) / 3.0) ** 2 - ((yy - 24.0) / 3.5) ** 2)
        )
        density = np.clip(density * (1.0 - 0.45 * np.clip(knot_clear, 0.0, 1.0)), 0.0, 1.0)

        # Video-authentic backlit dapple light bursts inside canopy + deep underside shadows
        light_pockets = (
            np.exp(-((xx - 30.0) / 13.0) ** 2 - ((yy - 14.0) / 8.0) ** 2) * 0.85
            + np.exp(-((xx - 66.0) / 12.0) ** 2 - ((yy - 10.0) / 7.0) ** 2) * 0.75
            + np.exp(-((xx - 118.0) / 13.0) ** 2 - ((yy - 12.0) / 8.0) ** 2) * 0.65
            + np.exp(-((xx - 154.0) / 11.0) ** 2 - ((yy - 16.0) / 8.0) ** 2) * 0.55
        )
        underside_shadow = smoothstep((yy - 18.0) / 14.0) * 0.32
        shade = np.clip(
            0.48 * light_pockets + 0.46 * leaf_clump + 0.26 * leaf_micro - underside_shadow - 0.12,
            0.0,
            1.0,
        )

        # Framing willow curtains on left & right of the swing window (authentic to video!)
        rng_v = np.random.default_rng(909)
        tendrils = []
        for _ in range(62):
            tx = float(rng_v.uniform(16.0, 166.0))
            top_y = float(self.limb_y[int(tx)]) + rng_v.uniform(-1.0, 3.5)
            length = float(rng_v.uniform(12.0, 34.0))
            if 86.0 < tx < 114.0:
                length = min(length, 8.0)
            tendrils.append((tx, top_y, length))

        return density, shade, tendrils

    def render_frame(self, t: float) -> np.ndarray:
        k_cur, k_nxt, m_raw = season_info(t)

        # Base global season weights for sky/water/particles
        w = np.zeros(N_SEASONS, dtype=np.float32)
        w[k_cur] += 1.0 - m_raw
        w[k_nxt] += m_raw
        summer_w, spring_w, rain_w, autumn_w, winter_w = [float(x) for x in w]

        # Super-slow organic dissolve (smoothstep across 3.4s with gentle spatial progression)
        m_patch = smoothstep((m_raw * 1.25 - 0.12 + (self.dissolve_tex - 0.5) * 0.25))
        wd = wind(t)
        # Clean leaf cover transition so Winter sheds cleanly without muddy floating spots
        leaf_cover_map = np.where(
            k_nxt == 4,
            1.0 - m_patch,
            np.where(k_cur == 4, m_patch, 1.0),
        )
        if k_cur == 4 and k_nxt != 4:
            leaf_cover_map = m_patch
        elif k_cur != 4 and k_nxt == 4:
            leaf_cover_map = 1.0 - m_patch
        else:
            leaf_cover_map = np.ones((H, W), dtype=np.float32) * (summer_w + spring_w * 0.98 + rain_w + autumn_w * 0.96)
        leaf_cover = summer_w + spring_w * 0.98 + rain_w + autumn_w * 0.96 + winter_w * 0.0

        img = np.zeros((H, W, 3), dtype=np.float32)
        yy, xx = self.yy, self.xx

        # ------------------------------------------------------------------
        # 1. Sky, Painterly Clouds, Sun Halo & Distant Pine Horizon
        # ------------------------------------------------------------------
        sky_t = np.clip(yy / self.horizon, 0.0, 1.0)[..., None]
        sky_col = blend(w, SKY_TOP) * (1.0 - sky_t) + blend(w, SKY_HOR) * sky_t

        cloud_mask = smoothstep((self.cloud_tex - 0.44) / 0.28) * (1.0 - sky_t[..., 0] * 0.55)
        if rain_w > 0.05:
            cloud_dark = np.array([0.07, 0.10, 0.14], dtype=np.float32)
            sky_col = sky_col * (1.0 - cloud_mask[..., None] * 0.55 * rain_w) + cloud_dark * (cloud_mask[..., None] * 0.55 * rain_w)
        else:
            cloud_lit = blend(w, SUN_COL) * 0.35 + blend(w, SKY_HOR) * 0.65
            sky_col = sky_col * (1.0 - cloud_mask[..., None] * 0.22) + cloud_lit * (cloud_mask[..., None] * 0.22)

        # Arched soft sun halo peeking behind the swing window
        sun_r = np.sqrt(((xx - 86.0) / 46.0) ** 2 + ((yy - 32.0) / 22.0) ** 2)
        sun_core_r = np.hypot((xx - 86.0) / 17.0, (yy - 31.0) / 12.0)
        sun_strength = 0.68 * (1.0 - rain_w * 0.85)
        warm_gold = np.array([1.00, 0.90, 0.60], dtype=np.float32)
        sun_glow = (
            np.exp(-sun_r * 1.48)[..., None] * blend(w, SUN_COL) * sun_strength
            + np.exp(-sun_core_r * 1.50)[..., None] * warm_gold * (0.34 * (1.0 - rain_w * 0.9))
        )

        mist = self.mist_tex[..., None] * (0.08 + 0.12 * rain_w) * (1.0 - sky_t)
        sky_col = sky_col + sun_glow + mist

        img[self.is_sky] = sky_col[self.is_sky]
        img[self.is_pine] = blend(w, PINE_COL) * (0.86 - 0.16 * rain_w) + sky_col[self.is_pine] * (0.14 + 0.16 * rain_w)

        # ------------------------------------------------------------------
        # 2. Rippling Lake + Pine Reflection + Concentrated Video Sun Sparkle
        # ------------------------------------------------------------------
        depth = np.clip((yy - self.horizon) / np.maximum(self.shore_2d - self.horizon, 1.0), 0.0, 1.0)
        water_base = blend(w, WATER_FAR) * (1.0 - depth[..., None]) + blend(w, WATER_NEAR) * depth[..., None]

        ref_y = np.clip((2.0 * self.horizon - yy).astype(int), 0, int(self.horizon) - 1)
        wave_dx = np.round(1.8 * np.sin(yy * 0.65 - TAU * t / 2.5 + xx * 0.07)).astype(int)
        ref_x = np.clip(xx.astype(int) + wave_dx, 0, W - 1)
        reflected = sky_col[ref_y, ref_x]

        # Subtle dark pine shadow band mirrored just under the horizon (like video)
        pine_ref = np.exp(-((yy - (self.horizon + 3.0)) / 5.5) ** 2) * 0.30
        water_col = water_base * 0.60 + reflected * 0.40
        water_col = water_col * (1.0 - pine_ref[..., None]) + blend(w, PINE_COL) * pine_ref[..., None]

        # Concentrated shimmering sun-reflection patch (left-center, like video)
        sun_patch = np.exp(-((xx - 64.0) / 18.0) ** 2 - ((yy - 73.0) / 8.5) ** 2)
        w1 = np.sin(yy * 1.35 - TAU * t / 2.5 + np.sin(xx * 0.22 + TAU * t / 5.0) * 1.8)
        w2 = np.cos(xx * 0.38 + yy * 2.1 + TAU * t / 3.3333)
        w3 = np.sin(xx * 0.62 - yy * 0.9 + TAU * t / 2.0)
        glint = smoothstep((w1 * 0.45 + w2 * 0.35 + w3 * 0.20 - 0.54) / 0.22) * np.exp(-((xx - 68.0) / 54.0) ** 2)
        glint_vis = max(0.0, 1.0 - rain_w * 0.88 - winter_w * 0.55)
        divine_gold = blend(w, SUN_COL) * 0.72 + np.array([1.00, 0.90, 0.58], dtype=np.float32) * 0.28
        water_col += (glint * 0.72 + sun_patch * (0.52 + 0.45 * glint))[..., None] * divine_gold * glint_vis

        img[self.is_water] = water_col[self.is_water]

        # Crisp twinkling 1px/star-glints across the lake
        sp_vis = max(0.0, 1.0 - rain_w * 0.90 - winter_w * 0.35)
        if sp_vis > 0.05:
            for i in range(self.n_sparkles):
                sx, sy = int(self.sp_x[i]), int(self.sp_y[i])
                if self.is_water[sy, sx]:
                    twinkle = max(0.0, np.sin(TAU * t * self.sp_freq[i] / T_CYCLE + self.sp_phase[i])) ** 6
                    if twinkle > 0.18:
                        sp_col = divine_gold * (twinkle * sp_vis * 1.25)
                        img[sy, sx] = np.clip(img[sy, sx] + sp_col, 0.0, 1.38)
                        if twinkle > 0.82 and 1 <= sx < W - 1 and 1 <= sy < H - 1:
                            flare = sp_col * 0.45
                            img[sy, sx - 1] = np.clip(img[sy, sx - 1] + flare, 0.0, 1.2)
                            img[sy, sx + 1] = np.clip(img[sy, sx + 1] + flare, 0.0, 1.2)

        # ------------------------------------------------------------------
        # 3. Grassy Foreground Bank (Patchy Slow Dissolve + Swing Shadow)
        # ------------------------------------------------------------------
        grass_lit = GRASS_LIT[k_cur] * (1.0 - m_patch[..., None]) + GRASS_LIT[k_nxt] * m_patch[..., None]
        grass_sh = GRASS_SHADE[k_cur] * (1.0 - m_patch[..., None]) + GRASS_SHADE[k_nxt] * m_patch[..., None]
        blades = 0.74 + 0.38 * self.blades_tex

        shadow_x = smoothstep((xx - (78.0 - (yy - 90.0) * 0.65)) / 40.0)
        dapple = smoothstep((self.dapple_tex + 0.22 - shadow_x * 0.60) / 0.25)
        lit_mask = np.clip(dapple * (1.0 - 0.78 * shadow_x), 0.0, 1.0)[..., None]

        grass_col = (grass_lit * lit_mask + grass_sh * (1.0 - lit_mask)) * blades[..., None]
        clearing = np.exp(-((xx - 48.0) / 28.0) ** 2 - ((yy - 102.0) / 14.0) ** 2) * (1.0 - rain_w * 0.85 - winter_w * 0.5)
        grass_col += clearing[..., None] * blend(w, SUN_COL) * 0.24

        edge = (yy - self.shore_2d) < 1.8
        grass_col[edge] *= 0.60
        img[self.is_grass] = grass_col[self.is_grass]

        # Swing seat's cast shadow swaying gently on the grass below (like video!)
        th = 0.068 * np.sin(TAU * t / 5.0)
        sw_cx = 100.0 + 52.0 * np.sin(th)
        sw_shadow = np.exp(-((xx - sw_cx) / 7.5) ** 2 - ((yy - 97.5) / 2.6) ** 2) * (1.0 - rain_w * 0.7)
        img[self.is_grass] *= (1.0 - 0.42 * sw_shadow[self.is_grass, None])

        if spring_w > 0.05:
            # Floating sakura petals drifting on the lake water
            for wx, wy, wph in self.water_petals:
                px = int(round((wx + np.sin(t * 0.5 + wph) * 2.5) % (W - 22))) + 4
                py = int(round(wy))
                if 0 <= px < W and 0 <= py < H and self.is_water[py, px]:
                    pcol = np.array([1.0, 0.80, 0.90], dtype=np.float32)
                    img[py, px] = img[py, px] * (1.0 - spring_w * 0.78) + pcol * (spring_w * 0.78)

            # Fallen sakura petals carpeting the grass
            for gx, gy, gcol in self.ground_petals:
                img[gy, gx] = img[gy, gx] * (1.0 - spring_w * 0.85) + gcol * (spring_w * 0.85)

            # Wildflowers & blossom clusters on grass
            a = spring_w * 0.94
            for fx, fy, pcol, ccol in self.flowers:
                img[fy, fx] = img[fy, fx] * (1.0 - a) + ccol * a
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    px, py = fx + dx, fy + dy
                    if 0 <= px < W and 0 <= py < H and self.is_grass[py, px]:
                        img[py, px] = img[py, px] * (1.0 - a * 0.88) + pcol * (a * 0.88)

        # ------------------------------------------------------------------
        # 4. Swimming Fish (Spring/Summer/Autumn), Leaping Fish & Rain Ripples
        # ------------------------------------------------------------------
        swim_vis = max(0.0, spring_w + summer_w + autumn_w * 0.85)
        if swim_vis > 0.05:
            fish_body = np.array([0.08, 0.20, 0.24], dtype=np.float32)
            fish_koi = np.array([0.92, 0.48, 0.22], dtype=np.float32)
            for idx, (fx0, fy0, way, ph) in enumerate(self.swim_fish):
                u = (t / T_CYCLE + ph) % 1.0
                fx = int(round((fx0 + way * u * 36.0) % (W - 32))) + 8
                fy = int(round(fy0 + np.sin(u * TAU * 2.0 + idx) * 1.8))
                if 3 <= fx < W - 3 and int(self.horizon) + 2 <= fy < int(self.shore[fx]) - 2:
                    fcol = fish_koi if idx % 2 == 1 else fish_body
                    img[fy, fx] = img[fy, fx] * (1.0 - swim_vis * 0.75) + fcol * (swim_vis * 0.75)
                    img[fy, fx - int(way)] = img[fy, fx - int(way)] * (1.0 - swim_vis * 0.65) + fcol * (swim_vis * 0.65)
                    img[fy, fx - 2 * int(way)] = img[fy, fx - 2 * int(way)] * (1.0 - swim_vis * 0.45) + fcol * (swim_vis * 0.45)

        fish_jump_vis = max(summer_w, spring_w)
        if fish_jump_vis > 0.05:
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
                            fade = (1.0 - u) * 0.75 * fish_jump_vis
                            img[ring] = img[ring] * (1.0 - fade) + np.array([0.85, 0.96, 0.94], dtype=np.float32) * fade
                    if 0.0 <= age < t_leap:
                        p = age / t_leap
                        fx = int(round(x0 + way * 16.0 * p))
                        fy = int(round(y0 - 4.0 * 8.5 * p * (1.0 - p)))
                        if 1 <= fx < W - 1 and 1 <= fy < H - 1:
                            img[fy, fx] = [0.15, 0.22, 0.25]
                            img[fy, fx - int(way)] = [0.22, 0.32, 0.35]

        if rain_w > 0.05:
            splash_col = np.array([0.78, 0.90, 0.98], dtype=np.float32)
            for i in range(self.n_drops):
                u = (t * 1.8 / T_CYCLE + self.drop_phase[i]) % 1.0
                dx, dy = int(round(self.drop_x[i])), int(round(self.drop_y[i]))
                if u < 0.18 and 1 <= dx < W - 1 and 1 <= dy < H - 1 and self.is_water[dy, dx]:
                    sc = rain_w * 0.88
                    img[dy, dx] = img[dy, dx] * (1.0 - sc) + splash_col * sc
                    img[dy - 1, dx] = img[dy - 1, dx] * (1.0 - sc * 0.65) + splash_col * (sc * 0.65)
                r = 0.8 + u * 5.0
                ring = np.abs(np.hypot((xx - self.drop_x[i]) / r, (yy - self.drop_y[i]) / (r * 0.34)) - 1.0) < (0.50 / max(r, 0.9))
                ring &= self.is_water
                fade = (1.0 - u) * 0.55 * rain_w
                img[ring] = img[ring] * (1.0 - fade) + splash_col * fade

        # ------------------------------------------------------------------
        # 5. Authentic Diagonal Cathedral Sun Rays (Video-Matched) + Motes
        # ------------------------------------------------------------------
        beam_strength = summer_w * 0.72 + spring_w * 0.56 + rain_w * 0.0 + autumn_w * 0.50 + winter_w * 0.18
        if beam_strength > 0.03:
            # Diagonal sunbeams slanting top-left/center -> bottom-right like the reference video
            ray_u = (xx - 74.0) - (yy - 16.0) * 0.42
            b1 = 0.5 + 0.5 * np.sin(ray_u * 0.28 + 0.4)
            b2 = 0.5 + 0.5 * np.sin(ray_u * 0.47 + wd * 0.10)
            beam_env = np.exp(-((ray_u - 8.0) / 38.0) ** 2)
            beam = (
                smoothstep((b1 * 0.60 + b2 * 0.40 - 0.36) / 0.40)
                * beam_env
                * smoothstep((yy - 14.0) / 14.0)
                * (1.0 - smoothstep((yy - 78.0) / 22.0))
            )
            dreamy_ray_col = blend(w, BEAM_COL) * 0.76 + np.array([0.46, 0.40, 0.22], dtype=np.float32) * 0.24
            img += beam[..., None] * dreamy_ray_col * beam_strength

            mote_vis = max(0.0, 1.0 - rain_w - winter_w * 0.7) * beam_strength
            if mote_vis > 0.10:
                m_col = blend(w, SUN_COL)
                for i in range(self.n_motes):
                    ph = (t / T_CYCLE) * TAU + self.mote_phase[i]
                    mx = int(round(self.mote_x0[i] + np.sin(ph) * 3.5))
                    my = int(round(self.mote_y0[i] + np.cos(ph * 0.7) * 2.5))
                    if 0 <= mx < W and 0 <= my < H:
                        glow = (0.4 + 0.6 * max(0.0, np.sin(ph * 2.0))) * mote_vis * 0.72
                        img[my, mx] = np.clip(img[my, mx] + m_col * glow, 0.0, 1.25)

        # ------------------------------------------------------------------
        # 6. Detailed 3D Woody Bark Trunk, Branches & Rim Light
        # ------------------------------------------------------------------
        bark = np.array([0.07, 0.04, 0.025], dtype=np.float32)
        bark_hi = np.array([0.28, 0.17, 0.10], dtype=np.float32)
        # Cylindrical shading: brighter on left side facing sun, darker on right side
        cyl = np.clip(1.0 - (xx - (self.trunk_cx - self.trunk_half)) / np.maximum(self.trunk_half * 2.0, 1.0), 0.0, 1.0)
        bark_t = np.clip(self.bark_ridge * 0.65 + self.bark_fissure * 0.25 + cyl * 0.35 - 0.10, 0.0, 1.0)[..., None]
        tree_col = bark * (1.0 - bark_t) + bark_hi * bark_t

        sun_rim_col = blend(w, SUN_COL) * (0.22 * (1.0 - rain_w * 0.80))
        tree_col[self.tree_rim] += sun_rim_col
        tree_col[self.limb_rim] += sun_rim_col * 0.65

        tree_all = self.trunk_mask | self.branch_mask
        img[tree_all] = np.clip(tree_col[tree_all], 0.0, 1.0)

        if winter_w > 0.05:
            snow_cap = np.array([0.88, 0.93, 0.98], dtype=np.float32)
            img[self.branch_top_mask] = (
                img[self.branch_top_mask] * (1.0 - winter_w) + snow_cap * winter_w
            )

        # ------------------------------------------------------------------
        # 7. Clean Smooth Two-Rope Wooden Swing
        # ------------------------------------------------------------------
        rope_col = np.array([0.84, 0.74, 0.52], dtype=np.float32)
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
                    img[py, px] = img[py, px] * 0.18 + rope_col * 0.82

        (x0_s, y0_s), (x1_s, y1_s) = ends
        sx0 = max(0, int(round(min(x0_s, x1_s))) - 2)
        sx1 = min(W - 1, int(round(max(x0_s, x1_s))) + 2)
        sy = int(np.clip(round(0.5 * (y0_s + y1_s)), 0, H - 2))
        img[sy, sx0 : sx1 + 1] = [0.68, 0.48, 0.28] if winter_w < 0.5 else [0.88, 0.92, 0.98]
        img[sy + 1, sx0 : sx1 + 1] = [0.22, 0.12, 0.06]

        # ------------------------------------------------------------------
        # 8. Dense Canopy (Covering Branches Completely) & Willow Curtains
        # ------------------------------------------------------------------
        c_dark = LEAF_DARK[k_cur] * (1.0 - m_patch[..., None]) + LEAF_DARK[k_nxt] * m_patch[..., None]
        c_mid = LEAF_MID[k_cur] * (1.0 - m_patch[..., None]) + LEAF_MID[k_nxt] * m_patch[..., None]
        c_bri = LEAF_BRIGHT[k_cur] * (1.0 - m_patch[..., None]) + LEAF_BRIGHT[k_nxt] * m_patch[..., None]
        sh = self.canopy_shade[..., None]
        fol_col = np.where(
            sh < 0.5,
            c_dark * (1.0 - sh * 2.0) + c_mid * (sh * 2.0),
            c_mid * (1.0 - (sh - 0.5) * 2.0) + c_bri * ((sh - 0.5) * 2.0),
        )
        # Sharp threshold on Winter dissolve so foliage cleanly sheds without muddy grey stuck blobs
        alpha_cov = smoothstep((leaf_cover_map - 0.12) / 0.72)
        alpha = (self.canopy_density * alpha_cov)[..., None] * 0.98
        img = img * (1.0 - alpha) + fol_col * alpha

        tendril_mid = blend(w, LEAF_MID)
        tendril_bri = blend(w, LEAF_BRIGHT)
        tendril_alpha = 0.86 * (summer_w + spring_w * 0.90 + rain_w + autumn_w * 0.88 + winter_w * 0.22)
        for idx, (tx, top_y, t_len) in enumerate(self.tendrils):
            steps = int(t_len)
            for s in range(steps):
                if (s + idx) % 5 == 4:
                    continue
                frac = s / max(steps, 1)
                sway = wd * 1.4 * frac * np.sin(idx * 1.7 + frac * 2.2)
                px = int(round(tx + sway))
                py = int(round(top_y + s))
                if 0 <= px < W and 0 <= py < H:
                    tcol = tendril_bri if (s % 3 != 0) else tendril_mid
                    img[py, px] = img[py, px] * (1.0 - tendril_alpha) + tcol * tendril_alpha

        # ------------------------------------------------------------------
        # 9. Seasonal Particles (Butterflies, Petals, Rain, Leaves, Snow)
        # ------------------------------------------------------------------
        bf_vis = max(spring_w * 0.75, summer_w)
        if bf_vis > 0.05:
            active_bf = self.n_butterflies if summer_w >= spring_w else 12
            for i in range(active_bf):
                ph = (t / T_CYCLE + self.bf_phase[i]) * TAU
                bx = int(round(self.bf_x0[i] + np.sin(ph * 2.0 + i) * 8.0))
                by = int(round(self.bf_y0[i] + np.cos(ph * 3.0 + i) * 5.0))
                if 0 <= bx < W and 0 <= by < H:
                    flap = 0.65 + 0.35 * np.sin(ph * 8.0)
                    if spring_w > summer_w and i % 2 == 0:
                        bcol = np.array([1.0, 0.78, 0.92], dtype=np.float32) * flap
                    elif i % 3 == 0:
                        bcol = np.array([1.0, 0.82, 0.38], dtype=np.float32) * flap
                    else:
                        bcol = np.array([1.0, 0.96, 0.58], dtype=np.float32) * flap
                    img[by, bx] = img[by, bx] * (1.0 - bf_vis) + bcol * bf_vis

        if spring_w > 0.05:
            for i in range(self.n_petals):
                u = (t * self.petal_speed[i] / T_CYCLE + self.petal_phase[i]) % 1.0
                px = int(round(self.petal_x0[i] + np.sin(u * TAU * 2.0 + i) * 8.0 - u * 18.0)) % W
                py = int(round(self.petal_y0[i] + u * (H - 4.0))) % H
                pcol = (
                    np.array([1.0, 0.72, 0.86], dtype=np.float32)
                    if i % 3 == 0
                    else (np.array([1.0, 0.90, 0.96], dtype=np.float32) if i % 3 == 1 else np.array([1.0, 0.60, 0.80], dtype=np.float32))
                )
                img[py, px] = img[py, px] * (1.0 - spring_w * 0.92) + pcol * (spring_w * 0.92)
                if i % 4 == 0 and px + 1 < W and py + 1 < H:
                    img[py, px + 1] = img[py, px + 1] * (1.0 - spring_w * 0.55) + pcol * (spring_w * 0.55)

        if rain_w > 0.05:
            mist_veil = np.array([0.28, 0.36, 0.44], dtype=np.float32)
            img = img * (1.0 - 0.16 * rain_w) + mist_veil * (0.16 * rain_w)
            rcol = np.array([0.78, 0.88, 0.96], dtype=np.float32)
            for i in range(self.n_rain):
                u = (t * self.rain_speed[i] / T_CYCLE + self.rain_phase[i]) % 1.0
                rx0 = self.rain_x0[i] - u * 22.0
                ry0 = u * (H + 22.0) - 18.0
                L = int(self.rain_len[i])
                ra = rain_w * float(self.rain_alpha[i])
                for s in range(L):
                    px = int(round(rx0 - s * 0.18))
                    py = int(round(ry0 + s))
                    if 0 <= px < W and 0 <= py < H:
                        fade = ra * (s / max(L - 1, 1)) ** 1.4
                        img[py, px] = img[py, px] * (1.0 - fade) + rcol * fade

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
        # 10. Post-Processing: 4x Nearest -> LED Dot-Matrix -> Luminous Bloom
        # ------------------------------------------------------------------
        hdr_shine = np.clip(img - 0.58, 0.0, 1.0)
        base_im = Image.fromarray((np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")

        led_hi = np.asarray(base_im.resize((OUT_W, OUT_H), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
        led_hi *= self.cell_mask

        shine_im = Image.fromarray((hdr_shine * 255.0).astype(np.uint8), mode="RGB").resize(
            (OUT_W, OUT_H), Image.Resampling.BILINEAR
        )
        bloom_tight = np.asarray(shine_im.filter(ImageFilter.GaussianBlur(radius=3.2)), dtype=np.float32) / 255.0
        bloom_wide = np.asarray(shine_im.filter(ImageFilter.GaussianBlur(radius=11.0)), dtype=np.float32) / 255.0
        haze_wide = np.asarray(
            base_im.resize((OUT_W, OUT_H), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=6.0)),
            dtype=np.float32,
        ) / 255.0

        final_rgb = np.clip(
            led_hi * 0.94 + haze_wide * 0.13 + bloom_tight * 0.44 + bloom_wide * 0.32,
            0.0,
            1.0,
        )
        return (final_rgb * 255.0).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 25s 5-season lakeside LED-matrix WebP banner.")
    parser.add_argument("--out", default="assets/lakeside-banner.webp", help="Output WebP path")
    parser.add_argument("--keyframes", default="", help="Optional directory to save keyframes")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    scene = Scene()
    frames_pil: list[Image.Image] = []
    key_indices = {int(round((k + 0.3) * N_FRAMES / N_SEASONS)) for k in range(N_SEASONS)}
    kf_dir = Path(args.keyframes) if args.keyframes else None
    if kf_dir:
        kf_dir.mkdir(parents=True, exist_ok=True)

    for i in range(N_FRAMES):
        t = (i / N_FRAMES) * T_CYCLE
        rgb = scene.render_frame(t)
        im = Image.fromarray(rgb, mode="RGB")
        if kf_dir and i in key_indices:
            im.save(kf_dir / f"v7_season_{i:03d}.png")
        frames_pil.append(im)

    frames_pil[0].save(
        out_path,
        format="WEBP",
        save_all=True,
        append_images=frames_pil[1:],
        duration=int(round(1000 / FPS)),
        loop=0,
        quality=78,
        method=4,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Rendered {N_FRAMES} frames -> {out_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
