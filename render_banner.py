#!/usr/bin/env python3
"""Procedural lakeside LED-matrix banner renderer (160x100 -> 800x500, 16:10 animated WebP)."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

W, H = 160, 100
SCALE = 5
OUT_W, OUT_H = W * SCALE, H * SCALE
T_CYCLE = 18.0
FPS = 10
N_FRAMES = int(T_CYCLE * FPS)  # 180 frames
TAU = 2.0 * np.pi

T_STEP = T_CYCLE / 3.0
T_SEASON = 3.8
T_CHANGE = T_STEP - T_SEASON

# Seasonal color tables: [Spring/Summer, Autumn, Winter]
SKY_TOP = np.array([[0.16, 0.28, 0.27], [0.22, 0.24, 0.26], [0.12, 0.16, 0.24]], dtype=np.float32)
SKY_HOR = np.array([[0.58, 0.74, 0.62], [0.78, 0.68, 0.48], [0.46, 0.54, 0.64]], dtype=np.float32)
SUN_COL = np.array([[1.00, 0.94, 0.72], [1.00, 0.80, 0.44], [0.72, 0.80, 0.92]], dtype=np.float32)
PINE_COL = np.array([[0.09, 0.20, 0.14], [0.15, 0.18, 0.12], [0.10, 0.14, 0.20]], dtype=np.float32)
WATER_FAR = np.array([[0.22, 0.54, 0.54], [0.20, 0.46, 0.50], [0.20, 0.28, 0.38]], dtype=np.float32)
WATER_NEAR = np.array([[0.04, 0.25, 0.32], [0.05, 0.20, 0.28], [0.08, 0.13, 0.21]], dtype=np.float32)
GRASS_LIT = np.array([[0.68, 0.92, 0.22], [0.88, 0.76, 0.20], [0.92, 0.95, 0.99]], dtype=np.float32)
GRASS_SHADE = np.array([[0.11, 0.22, 0.06], [0.20, 0.16, 0.05], [0.44, 0.53, 0.66]], dtype=np.float32)
BEAM_COL = np.array([[0.42, 0.40, 0.22], [0.34, 0.23, 0.10], [0.08, 0.10, 0.14]], dtype=np.float32)

LEAF_DARK = np.array([[0.07, 0.20, 0.05], [0.36, 0.08, 0.02], [0.08, 0.06, 0.06]], dtype=np.float32)
LEAF_MID = np.array([[0.26, 0.52, 0.11], [0.80, 0.24, 0.04], [0.15, 0.12, 0.11]], dtype=np.float32)
LEAF_BRIGHT = np.array([[0.76, 0.94, 0.28], [1.00, 0.62, 0.12], [0.88, 0.93, 0.98]], dtype=np.float32)


def smoothstep(x: np.ndarray | float) -> np.ndarray | float:
    c = np.clip(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def seasons(t: float) -> np.ndarray:
    t = t % T_CYCLE
    k = int(t // T_STEP) % 3
    rem = t - k * T_STEP
    m = float(smoothstep((rem - T_SEASON) / T_CHANGE))
    w = np.zeros(3, dtype=np.float32)
    w[k] += 1.0 - m
    w[(k + 1) % 3] += m
    return w


def blend(w: np.ndarray, table: np.ndarray) -> np.ndarray:
    return (w[:, None] * table).sum(axis=0)


def wind(t: float) -> float:
    return 0.7 * np.sin(TAU * t / 4.5) + 0.35 * np.sin(TAU * t / 2.25 + 0.8)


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
    """Build a crisp glowing LED dot-matrix cell mask for `scale x scale` blocks."""
    cy, cx = np.mgrid[0:scale, 0:scale].astype(np.float32)
    # Center of the lit diode inside each scale x scale cell (leaving 1px dark border)
    center = (scale - 2) * 0.5
    dist = np.maximum(np.abs(cx - center), np.abs(cy - center))
    radial = np.hypot(cx - center, cy - center)
    cell = np.clip(1.05 - 0.14 * radial - 0.10 * dist, 0.45, 1.0)
    # Dark gridline on the outer 1px edge of each cell
    cell[scale - 1, :] = 0.20
    cell[:, scale - 1] = 0.20
    # Slight corner rounding inside the lit diode
    cell[0, 0] *= 0.72
    cell[0, scale - 2] *= 0.72
    cell[scale - 2, 0] *= 0.72
    cell[scale - 2, scale - 2] *= 0.72
    return np.tile(cell, (height, width))[..., None].astype(np.float32)


class Scene:
    def __init__(self) -> None:
        self.yy, self.xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.horizon = 44.0
        self.shore = (
            72.0
            + 1.8 * np.sin(self.xx[0] * 0.055 + 0.6)
            + 1.0 * np.cos(self.xx[0] * 0.13)
        )
        self.shore_2d = np.broadcast_to(self.shore[None, :], (H, W))
        self.is_sky = self.yy < self.horizon
        self.is_water = (self.yy >= self.horizon) & (self.yy < self.shore_2d)
        self.is_grass = self.yy >= self.shore_2d

        # Distant pine treeline silhouette
        pine_h = 4.2 + 3.8 * fbm(101, self.xx[0] * 0.28, np.zeros(W, dtype=np.float32), 2)
        self.pine_top = self.horizon - pine_h
        self.is_pine = (self.yy >= self.pine_top[None, :]) & (self.yy < self.horizon)

        # Static fbm textures
        self.mist_tex = fbm(202, self.xx * 0.06, self.yy * 0.12, 3)
        self.grass_tex = fbm(303, self.xx * 0.13, self.yy * 0.24, 3)
        self.blades_tex = value_noise_2d(404, self.xx * 0.85, self.yy * 0.38)
        self.dapple_tex = fbm(505, self.xx * 0.10, self.yy * 0.15, 3)

        # Gnarled tree trunk on right + overarching limb extending left
        self.trunk_mask, self.branch_mask, self.limb_y, self.branch_top_mask = self._build_tree()

        # Foliage canopy + hanging willow tendrils
        self.canopy_density, self.canopy_shade, self.tendrils = self._build_foliage()

        # Swing anchor points along the underside of the overarching limb
        self.ropes_x = (71.0, 81.0)
        self.seat_y = 67.0

        # Precompute 960x600 LED dot-matrix cell mask
        self.cell_mask = build_led_cell_mask(SCALE, W, H)

        # Particle seeds
        rng = np.random.default_rng(777)
        self.n_leaves = 48
        self.leaf_x0 = rng.uniform(8.0, 148.0, self.n_leaves)
        self.leaf_y0 = rng.uniform(10.0, 32.0, self.n_leaves)
        self.leaf_phase = rng.uniform(0.0, 1.0, self.n_leaves)
        self.leaf_col_idx = rng.integers(0, 3, self.n_leaves)

        self.n_snow = 110
        self.snow_x0 = rng.uniform(0.0, W, self.n_snow)
        self.snow_phase = rng.uniform(0.0, 1.0, self.n_snow)
        self.snow_speed = rng.choice([1, 2], self.n_snow)

        self.n_butterflies = 10
        self.bf_x0 = rng.uniform(14.0, 125.0, self.n_butterflies)
        self.bf_y0 = rng.uniform(48.0, 86.0, self.n_butterflies)
        self.bf_phase = rng.uniform(0.0, 1.0, self.n_butterflies)

        # Twinkling water star-sparkles
        self.n_sparkles = 65
        self.sp_x = rng.integers(4, W - 4, self.n_sparkles)
        self.sp_y = rng.integers(int(self.horizon) + 2, 70, self.n_sparkles)
        self.sp_phase = rng.uniform(0.0, TAU, self.n_sparkles)
        self.sp_freq = rng.choice([2, 3, 4], self.n_sparkles)

        # Fish jumps inside 18s cycle
        self.jumps = [(2.0, 44.0, 58.0, 1.0), (10.5, 102.0, 61.0, -1.0)]

    def _build_tree(self):
        yy, xx = self.yy, self.xx
        # Main trunk curve on right
        trunk_cx = 142.0 - 4.0 * smoothstep((72.0 - yy) / 48.0) + 1.4 * np.sin(yy * 0.12)
        trunk_half = 8.0 + 5.5 * smoothstep((yy - 64.0) / 36.0) + 1.1 * np.sin(yy * 0.20)
        trunk_mask = (np.abs(xx - trunk_cx) < trunk_half) & (yy >= 20.0)
        # Flared roots at bottom right
        root_l = (yy > 80.0) & (xx > 118.0) & (xx < trunk_cx) & ((yy - 80.0) > (trunk_cx - xx) * 0.68)
        trunk_mask |= root_l

        # Overarching primary limb from x=140 down-left to x=10
        limb_y = 18.0 + 0.0024 * (xx - 76.0) ** 2 + 1.1 * np.sin(xx * 0.09)
        limb_half = 1.0 + 3.0 * smoothstep((xx - 10.0) / 130.0)
        branch_mask = (xx >= 8.0) & (xx <= 146.0) & (np.abs(yy - limb_y) < limb_half)

        # Secondary upper branch sweeping right/up
        limb2_y = 22.0 - 0.18 * (xx - 122.0)
        branch_mask |= (xx >= 106.0) & (xx <= 159.0) & (np.abs(yy - limb2_y) < 1.8)

        # Lower sub-branch
        limb3_y = 25.0 + 0.0015 * (xx - 92.0) ** 2
        branch_mask |= (xx >= 42.0) & (xx <= 138.0) & (np.abs(yy - limb3_y) < 1.1)

        # Top surface of branches for winter snow accumulation
        combined = trunk_mask | branch_mask
        shifted_down = np.roll(combined, 1, axis=0)
        shifted_down[0, :] = False
        branch_top = combined & (~shifted_down) & (yy < 46.0) & (xx < 142.0)

        return trunk_mask, branch_mask, limb_y[0], branch_top

    def knot_y(self, rx: float) -> float:
        ix = int(np.clip(round(rx), 0, W - 1))
        return float(self.limb_y[ix]) + 1.5

    def _build_foliage(self):
        yy, xx = self.yy, self.xx
        # Lush canopy clusters across upper third, leaving a glowing sun-opening near x=66
        clusters = [
            (136.0, 16.0, 28.0, 18.0),
            (102.0, 13.0, 30.0, 15.0),
            (62.0, 10.0, 26.0, 12.0),
            (26.0, 15.0, 28.0, 15.0),
            (148.0, 32.0, 20.0, 20.0),
        ]
        dist = np.zeros((H, W), dtype=np.float32)
        for cx, cy, rx, ry in clusters:
            d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
            dist = np.maximum(dist, np.clip(1.0 - d, 0.0, 1.0))

        tex = fbm(606, xx * 0.20, yy * 0.24, 3)
        density = smoothstep((dist * 0.86 + tex * 0.44 - 0.29) / 0.27)
        # Stronger sunlit rim around the canopy opening (x ~ 62)
        sun_rim = np.exp(-((xx - 64.0) / 38.0) ** 2 - ((yy - 18.0) / 16.0) ** 2)
        shade = np.clip(0.50 * sun_rim + 0.22 * (1.0 - xx / W) + 0.38 * tex, 0.0, 1.0)

        # Draping willow tendrils
        rng = np.random.default_rng(909)
        tendrils = []
        for _ in range(36):
            tx = float(rng.uniform(10.0, 134.0))
            top_y = float(self.limb_y[int(tx)]) + rng.uniform(-2.0, 3.0)
            length = float(rng.uniform(10.0, 26.0))
            tendrils.append((tx, top_y, length))

        return density, shade, tendrils

    def render_frame(self, t: float) -> np.ndarray:
        w = seasons(t)
        wd = wind(t)
        spring_w, autumn_w, winter_w = float(w[0]), float(w[1]), float(w[2])
        leaf_cover = spring_w + autumn_w * 0.94 + winter_w * 0.04

        img = np.zeros((H, W, 3), dtype=np.float32)
        yy, xx = self.yy, self.xx

        # ------------------------------------------------------------------
        # 1. Sky, Sun Halo & Distant Pine Horizon
        # ------------------------------------------------------------------
        sky_t = np.clip(yy / self.horizon, 0.0, 1.0)[..., None]
        sky_col = blend(w, SKY_TOP) * (1.0 - sky_t) + blend(w, SKY_HOR) * sky_t
        sun_d = np.sqrt(((xx - 64.0) / 36.0) ** 2 + ((yy - 25.0) / 18.0) ** 2)
        sun_glow = np.exp(-sun_d * 1.75)[..., None] * blend(w, SUN_COL) * 0.78
        mist = self.mist_tex[..., None] * 0.09 * (1.0 - sky_t)
        sky_col = sky_col + sun_glow + mist

        img[self.is_sky] = sky_col[self.is_sky]
        img[self.is_pine] = blend(w, PINE_COL) * 0.86 + sky_col[self.is_pine] * 0.14

        # ------------------------------------------------------------------
        # 2. Rippling Lake + Mirrored Reflection + Bright Sun-Path & Sparkles
        # ------------------------------------------------------------------
        depth = np.clip((yy - self.horizon) / np.maximum(self.shore_2d - self.horizon, 1.0), 0.0, 1.0)
        water_base = blend(w, WATER_FAR) * (1.0 - depth[..., None]) + blend(w, WATER_NEAR) * depth[..., None]

        ref_y = np.clip((2.0 * self.horizon - yy).astype(int), 0, int(self.horizon) - 1)
        wave_dx = np.round(1.6 * np.sin(yy * 0.72 - TAU * t / 2.25 + xx * 0.08)).astype(int)
        ref_x = np.clip(xx.astype(int) + wave_dx, 0, W - 1)
        reflected = sky_col[ref_y, ref_x]

        water_col = water_base * 0.62 + reflected * 0.38

        # Concentrated bright sun-path reflection on left-center water (like video)
        sun_path = np.exp(-((xx - 52.0) / 16.0) ** 2 - ((yy - 60.0) / 9.0) ** 2)
        w1 = np.sin(yy * 1.35 - TAU * t / 2.25 + np.sin(xx * 0.16 + TAU * t / 4.5) * 1.6)
        w2 = np.cos(xx * 0.28 + yy * 2.0 + TAU * t / 3.0)
        glint = smoothstep((w1 * 0.55 + w2 * 0.45 - 0.58) / 0.22) * np.exp(-((xx - 54.0) / 36.0) ** 2)
        water_col += (glint * 0.65 + sun_path * (0.45 + 0.35 * glint))[..., None] * blend(w, SUN_COL) * (1.0 - winter_w * 0.62)

        img[self.is_water] = water_col[self.is_water]

        # Crisp twinkling star-sparkles on water
        for i in range(self.n_sparkles):
            sx, sy = int(self.sp_x[i]), int(self.sp_y[i])
            if self.is_water[sy, sx]:
                twinkle = max(0.0, np.sin(TAU * t * self.sp_freq[i] / T_CYCLE + self.sp_phase[i])) ** 6
                if twinkle > 0.15:
                    sp_col = blend(w, SUN_COL) * (twinkle * (0.95 - 0.35 * winter_w))
                    img[sy, sx] = np.clip(img[sy, sx] + sp_col, 0.0, 1.3)

        # ------------------------------------------------------------------
        # 3. Grassy Foreground Bank + Sunlit Clearing + Deep Tree Shadow
        # ------------------------------------------------------------------
        grass_lit = blend(w, GRASS_LIT)
        grass_sh = blend(w, GRASS_SHADE)
        blades = 0.78 + 0.34 * self.blades_tex

        # Bright sunlit patch on left-center grass, deep canopy shadow on right
        shadow_x = smoothstep((xx - (58.0 - (yy - 72.0) * 0.65)) / 36.0)
        dapple = smoothstep((self.dapple_tex + 0.20 - shadow_x * 0.60) / 0.24)
        lit_mask = np.clip(dapple * (1.0 - 0.75 * shadow_x), 0.0, 1.0)[..., None]

        grass_col = (grass_lit * lit_mask + grass_sh * (1.0 - lit_mask)) * blades[..., None]
        # Hot sunlit highlight in the clearing directly under the god rays
        clearing = np.exp(-((xx - 34.0) / 22.0) ** 2 - ((yy - 82.0) / 14.0) ** 2) * (1.0 - winter_w * 0.5)
        grass_col += clearing[..., None] * blend(w, SUN_COL) * 0.28

        edge = (yy - self.shore_2d) < 1.6
        grass_col[edge] *= 0.60
        img[self.is_grass] = grass_col[self.is_grass]

        # ------------------------------------------------------------------
        # 4. Leaping Fish & Expanding Water Ripples
        # ------------------------------------------------------------------
        t_leap = 0.9
        for t0, x0, y0, way in self.jumps:
            age = (t - t0) % T_CYCLE
            if age <= t_leap + 1.4:
                x1 = x0 + way * 14.0
                for at, sx in ((0.0, x0), (t_leap, x1)):
                    a = age - at
                    if 0.0 <= a < 1.35:
                        u = a / 1.35
                        r = 1.5 + u * 10.0
                        ring = np.abs(np.hypot((xx - sx) / r, (yy - y0) / (r * 0.35)) - 1.0) < (0.65 / r)
                        ring &= self.is_water
                        fade = (1.0 - u) * 0.75
                        img[ring] = img[ring] * (1.0 - fade) + np.array([0.85, 0.96, 0.94], dtype=np.float32) * fade
                if 0.0 <= age < t_leap:
                    p = age / t_leap
                    fx = int(round(x0 + way * 14.0 * p))
                    fy = int(round(y0 - 4.0 * 7.0 * p * (1.0 - p)))
                    if 1 <= fx < W - 1 and 1 <= fy < H - 1:
                        img[fy, fx] = [0.15, 0.22, 0.25]
                        img[fy, fx - int(way)] = [0.22, 0.32, 0.35]

        # ------------------------------------------------------------------
        # 5. Volumetric Cinematic Sunbeams (God Rays)
        # ------------------------------------------------------------------
        beam_strength = spring_w * 0.82 + autumn_w * 0.52 + winter_w * 0.20
        ang = (xx - 60.0) / np.maximum(yy + 20.0, 1.0)
        b1 = 0.5 + 0.5 * np.sin(ang * 13.0 + 0.8)
        b2 = 0.5 + 0.5 * np.sin(ang * 21.0 + wd * 0.14)
        beam = (
            smoothstep((b1 * b2 - 0.26) / 0.38)
            * smoothstep((yy - 16.0) / 16.0)
            * (1.0 - smoothstep((yy - 72.0) / 24.0))
        )
        img += beam[..., None] * blend(w, BEAM_COL) * beam_strength

        # ------------------------------------------------------------------
        # 6. Tree Trunk, Branches & Winter Snow Caps
        # ------------------------------------------------------------------
        bark = np.array([0.07, 0.04, 0.03], dtype=np.float32)
        bark_hi = np.array([0.16, 0.10, 0.07], dtype=np.float32)
        bark_tex = self.grass_tex[..., None] * 0.55
        tree_col = bark * (1.0 - bark_tex) + bark_hi * bark_tex
        tree_all = self.trunk_mask | self.branch_mask
        img[tree_all] = tree_col[tree_all]

        if winter_w > 0.05:
            snow_cap = np.array([0.88, 0.93, 0.98], dtype=np.float32)
            img[self.branch_top_mask] = (
                img[self.branch_top_mask] * (1.0 - winter_w) + snow_cap * winter_w
            )

        # ------------------------------------------------------------------
        # 7. Hero Two-Rope Wooden Swing + Cast Shadow
        # ------------------------------------------------------------------
        th = 0.068 * np.sin(TAU * t / 4.5)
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
        # 8. Canopy Foliage & Draping Willow Tendrils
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

        tendril_col = blend(w, LEAF_BRIGHT) * 0.75 + blend(w, LEAF_MID) * 0.25
        tendril_alpha = 0.82 * (spring_w + autumn_w * 0.88 + winter_w * 0.30)
        for idx, (tx, top_y, t_len) in enumerate(self.tendrils):
            steps = int(t_len)
            for s in range(steps):
                frac = s / max(steps, 1)
                sway = wd * 1.2 * frac * np.sin(idx * 1.7 + frac * 2.0)
                px = int(round(tx + sway))
                py = int(round(top_y + s))
                if 0 <= px < W and 0 <= py < H:
                    img[py, px] = img[py, px] * (1.0 - tendril_alpha) + tendril_col * tendril_alpha

        # ------------------------------------------------------------------
        # 9. Seasonal Particles (Butterflies, Falling Leaves, Snowflakes)
        # ------------------------------------------------------------------
        if spring_w > 0.05:
            for i in range(self.n_butterflies):
                ph = (t / T_CYCLE + self.bf_phase[i]) * TAU
                bx = int(round(self.bf_x0[i] + np.sin(ph * 2.0 + i) * 7.0))
                by = int(round(self.bf_y0[i] + np.cos(ph * 3.0 + i) * 4.0))
                if 0 <= bx < W and 0 <= by < H:
                    flap = 0.65 + 0.35 * np.sin(ph * 8.0)
                    bcol = np.array([1.0, 0.94, 0.52], dtype=np.float32) * flap
                    img[by, bx] = img[by, bx] * (1.0 - spring_w) + bcol * spring_w

        if autumn_w > 0.05:
            fall_pal = np.array([[0.98, 0.44, 0.08], [1.0, 0.72, 0.16], [0.88, 0.22, 0.06]], dtype=np.float32)
            for i in range(self.n_leaves):
                u = (t / T_CYCLE + self.leaf_phase[i]) % 1.0
                lx = int(round(self.leaf_x0[i] + np.sin(u * TAU * 2.0 + i) * 6.0 - u * 10.0))
                ly = int(round(self.leaf_y0[i] + u * (H - 12.0)))
                if 0 <= lx < W and 0 <= ly < H:
                    lcol = fall_pal[self.leaf_col_idx[i]]
                    img[ly, lx] = img[ly, lx] * (1.0 - autumn_w) + lcol * autumn_w

        if winter_w > 0.05:
            for i in range(self.n_snow):
                u = (t * self.snow_speed[i] / T_CYCLE + self.snow_phase[i]) % 1.0
                sx = int(round(self.snow_x0[i] + np.sin(u * TAU + i) * 4.0 + u * 12.0)) % W
                sy = int(round(u * H)) % H
                img[sy, sx] = img[sy, sx] * (1.0 - winter_w * 0.92) + np.array([0.96, 0.98, 1.0], dtype=np.float32) * (winter_w * 0.92)

        # ------------------------------------------------------------------
        # 10. Post-Processing: 6x Nearest -> LED Dot-Matrix Mask -> Cinematic Bloom
        # ------------------------------------------------------------------
        # Keep HDR highlights > 1.0 for bloom before clamping
        hdr_shine = np.clip(img - 0.62, 0.0, 1.0)
        base_im = Image.fromarray((np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")

        # Upscale 160x100 -> 960x600 with nearest-neighbor, then apply LED cell gridlines
        led_hi = np.asarray(base_im.resize((OUT_W, OUT_H), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
        led_hi *= self.cell_mask

        # Multi-radius bloom computed from HDR highlights and blended over the LED grid
        shine_im = Image.fromarray((hdr_shine * 255.0).astype(np.uint8), mode="RGB").resize(
            (OUT_W, OUT_H), Image.Resampling.BILINEAR
        )
        bloom_tight = np.asarray(shine_im.filter(ImageFilter.GaussianBlur(radius=4.5)), dtype=np.float32) / 255.0
        bloom_wide = np.asarray(shine_im.filter(ImageFilter.GaussianBlur(radius=14.0)), dtype=np.float32) / 255.0
        haze_wide = np.asarray(
            base_im.resize((OUT_W, OUT_H), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=8.0)),
            dtype=np.float32,
        ) / 255.0

        final_rgb = np.clip(
            led_hi * 0.94 + haze_wide * 0.10 + bloom_tight * 0.42 + bloom_wide * 0.30,
            0.0,
            1.0,
        )
        return (final_rgb * 255.0).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 18s seamless lakeside LED-matrix WebP banner.")
    parser.add_argument("--out", default="assets/lakeside-banner.webp", help="Output WebP path")
    parser.add_argument("--keyframes", default="", help="Optional directory to save 6 keyframes")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    scene = Scene()
    frames_pil: list[Image.Image] = []
    key_indices = {int(round(i * N_FRAMES / 6)) for i in range(6)}
    kf_dir = Path(args.keyframes) if args.keyframes else None
    if kf_dir:
        kf_dir.mkdir(parents=True, exist_ok=True)

    for i in range(N_FRAMES):
        t = (i / N_FRAMES) * T_CYCLE
        rgb = scene.render_frame(t)
        im = Image.fromarray(rgb, mode="RGB")
        if kf_dir and i in key_indices:
            im.save(kf_dir / f"keyframe_{i:03d}.png")
        frames_pil.append(im)

    frames_pil[0].save(
        out_path,
        format="WEBP",
        save_all=True,
        append_images=frames_pil[1:],
        duration=int(round(1000 / FPS)),
        loop=0,
        quality=72,
        method=4,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Rendered {N_FRAMES} frames -> {out_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
