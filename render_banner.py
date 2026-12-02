#!/usr/bin/env python3
"""Procedural lakeside pixel-art banner renderer (200x80 -> 800x320, 20s seamless loop)."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 200, 80
SCALE = 4
OUT_W, OUT_H = W * SCALE, H * SCALE
T_CYCLE = 20.0
FPS = 12
N_FRAMES = int(T_CYCLE * FPS)  # 240 frames
TAU = 2.0 * np.pi

T_STEP = T_CYCLE / 3.0
T_SEASON = 4.2
T_CHANGE = T_STEP - T_SEASON

BAYER_4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
)

# Seasonal color tables: [Spring/Summer, Autumn, Winter]
SKY_TOP = np.array([[0.23, 0.35, 0.34], [0.31, 0.35, 0.35], [0.14, 0.17, 0.23]], dtype=np.float32)
SKY_HOR = np.array([[0.66, 0.77, 0.63], [0.85, 0.75, 0.55], [0.42, 0.49, 0.58]], dtype=np.float32)
SUN_COL = np.array([[1.00, 0.90, 0.65], [1.00, 0.78, 0.42], [0.65, 0.72, 0.85]], dtype=np.float32)
PINE_COL = np.array([[0.12, 0.23, 0.17], [0.18, 0.23, 0.16], [0.11, 0.15, 0.20]], dtype=np.float32)
WATER_FAR = np.array([[0.30, 0.56, 0.55], [0.29, 0.50, 0.52], [0.23, 0.31, 0.40]], dtype=np.float32)
WATER_NEAR = np.array([[0.07, 0.28, 0.34], [0.07, 0.24, 0.30], [0.09, 0.14, 0.21]], dtype=np.float32)
GRASS_LIT = np.array([[0.62, 0.84, 0.18], [0.83, 0.72, 0.19], [0.91, 0.94, 0.98]], dtype=np.float32)
GRASS_SHADE = np.array([[0.16, 0.27, 0.09], [0.24, 0.21, 0.07], [0.49, 0.57, 0.69]], dtype=np.float32)
BEAM_COL = np.array([[0.34, 0.32, 0.18], [0.26, 0.18, 0.08], [0.04, 0.05, 0.08]], dtype=np.float32)

LEAF_DARK = np.array([[0.11, 0.29, 0.09], [0.42, 0.11, 0.03], [0.10, 0.08, 0.07]], dtype=np.float32)
LEAF_MID = np.array([[0.30, 0.55, 0.13], [0.79, 0.26, 0.05], [0.16, 0.13, 0.12]], dtype=np.float32)
LEAF_BRIGHT = np.array([[0.72, 0.88, 0.26], [0.98, 0.58, 0.12], [0.86, 0.91, 0.96]], dtype=np.float32)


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


class Scene:
    def __init__(self) -> None:
        self.yy, self.xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.horizon = 32.0
        self.shore = (
            54.0
            + 1.6 * np.sin(self.xx[0] * 0.045 + 0.6)
            + 0.8 * np.cos(self.xx[0] * 0.11)
        )
        self.shore_2d = np.broadcast_to(self.shore[None, :], (H, W))
        self.is_sky = self.yy < self.horizon
        self.is_water = (self.yy >= self.horizon) & (self.yy < self.shore_2d)
        self.is_grass = self.yy >= self.shore_2d

        # Distant pine silhouette
        pine_h = 3.5 + 3.2 * fbm(101, self.xx[0] * 0.25, np.zeros(W, dtype=np.float32), 2)
        self.pine_top = self.horizon - pine_h
        self.is_pine = (self.yy >= self.pine_top[None, :]) & (self.yy < self.horizon)

        # Static fbm textures
        self.mist_tex = fbm(202, self.xx * 0.05, self.yy * 0.12, 3)
        self.grass_tex = fbm(303, self.xx * 0.12, self.yy * 0.25, 3)
        self.blades_tex = value_noise_2d(404, self.xx * 0.85, self.yy * 0.35)
        self.dapple_tex = fbm(505, self.xx * 0.09, self.yy * 0.14, 3)

        # Gnarled tree trunk on right + overarching limb extending left
        self.trunk_mask, self.branch_mask, self.limb_y, self.branch_top_mask = self._build_tree()

        # Foliage canopy + hanging willow tendrils
        self.canopy_density, self.canopy_shade, self.tendrils = self._build_foliage()

        # Swing anchor points along the underside of the overarching limb
        self.ropes_x = (84.0, 96.0)
        self.seat_y = 51.0

        # Bayer tiled for 200x80
        self.bayer = np.tile(BAYER_4, (H // 4, W // 4))

        # Dot-matrix cell mask for 800x320
        cell = np.ones((SCALE, SCALE), dtype=np.float32)
        cell[SCALE - 1, :] *= 0.84
        cell[:, SCALE - 1] *= 0.84
        self.cell_mask = np.tile(cell, (H, W))[..., None]

        # Particle seeds
        rng = np.random.default_rng(777)
        self.n_leaves = 45
        self.leaf_x0 = rng.uniform(12.0, 185.0, self.n_leaves)
        self.leaf_y0 = rng.uniform(8.0, 26.0, self.n_leaves)
        self.leaf_phase = rng.uniform(0.0, 1.0, self.n_leaves)
        self.leaf_col_idx = rng.integers(0, 3, self.n_leaves)

        self.n_snow = 95
        self.snow_x0 = rng.uniform(0.0, W, self.n_snow)
        self.snow_phase = rng.uniform(0.0, 1.0, self.n_snow)
        self.snow_speed = rng.choice([1, 2], self.n_snow)

        self.n_butterflies = 12
        self.bf_x0 = rng.uniform(20.0, 155.0, self.n_butterflies)
        self.bf_y0 = rng.uniform(36.0, 68.0, self.n_butterflies)
        self.bf_phase = rng.uniform(0.0, 1.0, self.n_butterflies)

        # Fish jumps inside 20s cycle
        self.jumps = [(2.2, 58.0, 44.0, 1.0), (11.8, 128.0, 46.0, -1.0)]

    def _build_tree(self):
        yy, xx = self.yy, self.xx
        # Main trunk curve on right
        trunk_cx = 178.0 - 4.0 * smoothstep((58.0 - yy) / 40.0) + 1.5 * np.sin(yy * 0.14)
        trunk_half = 8.5 + 5.5 * smoothstep((yy - 50.0) / 30.0) + 1.2 * np.sin(yy * 0.22)
        trunk_mask = (np.abs(xx - trunk_cx) < trunk_half) & (yy >= 16.0)
        # Flared roots at bottom right
        root_l = (yy > 64.0) & (xx > 152.0) & (xx < trunk_cx) & ((yy - 64.0) > (trunk_cx - xx) * 0.65)
        trunk_mask |= root_l

        # Overarching primary limb from x=174 down-left to x=16
        limb_y = 14.0 + 0.0018 * (xx - 92.0) ** 2 + 1.1 * np.sin(xx * 0.08)
        limb_half = 1.1 + 3.2 * smoothstep((xx - 16.0) / 158.0)
        branch_mask = (xx >= 14.0) & (xx <= 180.0) & (np.abs(yy - limb_y) < limb_half)

        # Secondary upper branch sweeping right/up
        limb2_y = 18.0 - 0.16 * (xx - 155.0)
        branch_mask |= (xx >= 135.0) & (xx <= 198.0) & (np.abs(yy - limb2_y) < 1.8)

        # Lower sub-branch
        limb3_y = 20.0 + 0.0012 * (xx - 110.0) ** 2
        branch_mask |= (xx >= 50.0) & (xx <= 172.0) & (np.abs(yy - limb3_y) < 1.1)

        # Top surface of branches for winter snow accumulation
        combined = trunk_mask | branch_mask
        shifted_down = np.roll(combined, 1, axis=0)
        shifted_down[0, :] = False
        branch_top = combined & (~shifted_down) & (yy < 36.0) & (xx < 176.0)

        return trunk_mask, branch_mask, limb_y[0], branch_top

    def knot_y(self, rx: float) -> float:
        ix = int(np.clip(round(rx), 0, W - 1))
        return float(self.limb_y[ix]) + 1.5

    def _build_foliage(self):
        yy, xx = self.yy, self.xx
        # Lush canopy clusters across upper third
        clusters = [
            (168.0, 14.0, 32.0, 15.0),
            (126.0, 12.0, 36.0, 14.0),
            (82.0, 11.0, 34.0, 13.0),
            (40.0, 13.0, 30.0, 12.0),
            (184.0, 26.0, 22.0, 16.0),
        ]
        dist = np.zeros((H, W), dtype=np.float32)
        for cx, cy, rx, ry in clusters:
            d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
            dist = np.maximum(dist, np.clip(1.0 - d, 0.0, 1.0))

        tex = fbm(606, xx * 0.18, yy * 0.24, 3)
        density = smoothstep((dist * 0.78 + tex * 0.42 - 0.34) / 0.30)
        shade = np.clip(0.55 * (1.0 - xx / W) + 0.45 * tex, 0.0, 1.0)

        # Draping willow tendrils
        rng = np.random.default_rng(909)
        tendrils = []
        for _ in range(34):
            tx = float(rng.uniform(16.0, 165.0))
            top_y = float(self.limb_y[int(tx)]) + rng.uniform(-2.0, 3.0)
            length = float(rng.uniform(8.0, 21.0))
            tendrils.append((tx, top_y, length))

        return density, shade, tendrils

    def render_frame(self, t: float) -> np.ndarray:
        w = seasons(t)
        wd = wind(t)
        spring_w, autumn_w, winter_w = float(w[0]), float(w[1]), float(w[2])
        leaf_cover = spring_w + autumn_w * 0.92 + winter_w * 0.05

        img = np.zeros((H, W, 3), dtype=np.float32)
        yy, xx = self.yy, self.xx

        # ------------------------------------------------------------------
        # 1. Sky, Sun Glow & Distant Pine Horizon
        # ------------------------------------------------------------------
        sky_t = np.clip(yy / self.horizon, 0.0, 1.0)[..., None]
        sky_col = blend(w, SKY_TOP) * (1.0 - sky_t) + blend(w, SKY_HOR) * sky_t
        # Sun glow peeking under canopy near x=76, y=22
        sun_d = np.sqrt(((xx - 76.0) / 48.0) ** 2 + ((yy - 22.0) / 18.0) ** 2)
        sun_glow = np.exp(-sun_d * 1.9)[..., None] * blend(w, SUN_COL) * 0.55
        mist = self.mist_tex[..., None] * 0.08 * (1.0 - sky_t)
        sky_col = sky_col + sun_glow + mist

        img[self.is_sky] = sky_col[self.is_sky]
        img[self.is_pine] = blend(w, PINE_COL) * 0.85 + sky_col[self.is_pine] * 0.15

        # ------------------------------------------------------------------
        # 2. Rippling Lake + Mirrored Reflection + Sun Glints
        # ------------------------------------------------------------------
        depth = np.clip((yy - self.horizon) / np.maximum(self.shore_2d - self.horizon, 1.0), 0.0, 1.0)
        water_base = blend(w, WATER_FAR) * (1.0 - depth[..., None]) + blend(w, WATER_NEAR) * depth[..., None]

        # Reflected Y coordinate above horizon with horizontal wave distortion
        ref_y = np.clip((2.0 * self.horizon - yy).astype(int), 0, int(self.horizon) - 1)
        wave_dx = np.round(1.5 * np.sin(yy * 0.78 - TAU * t / 2.5 + xx * 0.08)).astype(int)
        ref_x = np.clip(xx.astype(int) + wave_dx, 0, W - 1)
        reflected = sky_col[ref_y, ref_x]

        water_col = water_base * 0.65 + reflected * 0.35

        # Shimmering sun glints in lake
        glint_col_mask = np.exp(-((xx - 76.0) / 42.0) ** 2)
        w1 = np.sin(yy * 1.4 - TAU * t / 2.5 + np.sin(xx * 0.14 + TAU * t / 5.0) * 1.6)
        w2 = np.cos(xx * 0.25 + yy * 2.1 + TAU * t / 3.3333)
        glint = smoothstep((w1 * 0.55 + w2 * 0.45 - 0.66) / 0.18) * glint_col_mask
        water_col += glint[..., None] * blend(w, SUN_COL) * (0.55 * (1.0 - winter_w * 0.65))

        img[self.is_water] = water_col[self.is_water]

        # ------------------------------------------------------------------
        # 3. Grassy Foreground Bank + Tree Shadow + Fallen Leaves / Snow
        # ------------------------------------------------------------------
        grass_lit = blend(w, GRASS_LIT)
        grass_sh = blend(w, GRASS_SHADE)
        blades = 0.78 + 0.32 * self.blades_tex

        # Cast shadow of tree & canopy on right/center grass
        shadow_x = smoothstep((xx - (72.0 - (yy - 54.0) * 0.6)) / 42.0)
        dapple = smoothstep((self.dapple_tex + 0.18 - shadow_x * 0.55) / 0.25)
        lit_mask = np.clip(dapple * (1.0 - 0.65 * shadow_x), 0.0, 1.0)[..., None]

        grass_col = (grass_lit * lit_mask + grass_sh * (1.0 - lit_mask)) * blades[..., None]
        # Darken shoreline edge slightly for depth
        edge = (yy - self.shore_2d) < 1.6
        grass_col[edge] *= 0.65
        img[self.is_grass] = grass_col[self.is_grass]

        # ------------------------------------------------------------------
        # 4. Leaping Fish & Expanding Water Ripples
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
                        r = 1.5 + u * 11.0
                        ring = np.abs(np.hypot((xx - sx) / r, (yy - y0) / (r * 0.35)) - 1.0) < (0.65 / r)
                        ring &= self.is_water
                        fade = (1.0 - u) * 0.75
                        img[ring] = img[ring] * (1.0 - fade) + np.array([0.85, 0.95, 0.92], dtype=np.float32) * fade
                if 0.0 <= age < t_leap:
                    p = age / t_leap
                    fx = int(round(x0 + way * 16.0 * p))
                    fy = int(round(y0 - 4.0 * 7.5 * p * (1.0 - p)))
                    if 1 <= fx < W - 1 and 1 <= fy < H - 1:
                        img[fy, fx] = [0.15, 0.22, 0.25]
                        img[fy, fx - int(way)] = [0.22, 0.32, 0.35]

        # ------------------------------------------------------------------
        # 5. Volumetric Sunbeams (Spring/Summer & Autumn)
        # ------------------------------------------------------------------
        beam_strength = spring_w * 0.85 + autumn_w * 0.40
        if beam_strength > 0.02:
            ang = (xx - 68.0) / np.maximum(yy + 24.0, 1.0)
            b = (0.5 + 0.5 * np.sin(ang * 13.0 + 0.9)) * (0.5 + 0.5 * np.sin(ang * 21.0 + wd * 0.15))
            beam = smoothstep((b - 0.36) / 0.34) * smoothstep((yy - 14.0) / 18.0) * (1.0 - smoothstep((yy - 54.0) / 20.0))
            img += beam[..., None] * blend(w, BEAM_COL) * beam_strength

        # ------------------------------------------------------------------
        # 6. Tree Trunk, Branches & Winter Snow Caps
        # ------------------------------------------------------------------
        bark = np.array([0.10, 0.06, 0.05], dtype=np.float32)
        bark_hi = np.array([0.19, 0.12, 0.09], dtype=np.float32)
        bark_tex = self.grass_tex[..., None] * 0.6
        tree_col = bark * (1.0 - bark_tex) + bark_hi * bark_tex
        tree_all = self.trunk_mask | self.branch_mask
        img[tree_all] = tree_col[tree_all]

        if winter_w > 0.05:
            snow_cap = np.array([0.88, 0.93, 0.98], dtype=np.float32)
            img[self.branch_top_mask] = (
                img[self.branch_top_mask] * (1.0 - winter_w) + snow_cap * winter_w
            )

        # ------------------------------------------------------------------
        # 7. Hero Two-Rope Wooden Swing
        # ------------------------------------------------------------------
        th = 0.065 * np.sin(TAU * t / 5.0)
        rope_col = np.array([0.78, 0.70, 0.52], dtype=np.float32)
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
                    img[py, px] = img[py, px] * 0.25 + rope_col * 0.75

        (x0_s, y0_s), (x1_s, y1_s) = ends
        sx0 = max(0, int(round(min(x0_s, x1_s))) - 2)
        sx1 = min(W - 1, int(round(max(x0_s, x1_s))) + 2)
        sy = int(np.clip(round(0.5 * (y0_s + y1_s)), 0, H - 2))
        img[sy, sx0 : sx1 + 1] = [0.58, 0.42, 0.26] if winter_w < 0.5 else [0.85, 0.90, 0.96]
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
            alpha = (self.canopy_density * leaf_cover)[..., None] * 0.92
            img = img * (1.0 - alpha) + fol_col * alpha

        # Draping willow tendrils (swaying gently in wind)
        tendril_col = blend(w, LEAF_BRIGHT) * 0.7 + blend(w, LEAF_MID) * 0.3
        tendril_alpha = 0.78 * (spring_w + autumn_w * 0.85 + winter_w * 0.32)
        for idx, (tx, top_y, t_len) in enumerate(self.tendrils):
            steps = int(t_len)
            for s in range(steps):
                frac = s / max(steps, 1)
                sway = wd * 1.15 * frac * np.sin(idx * 1.7 + frac * 2.0)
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
                    flap = 0.6 + 0.4 * np.sin(ph * 8.0)
                    bcol = np.array([1.0, 0.92, 0.45], dtype=np.float32) * flap
                    img[by, bx] = img[by, bx] * (1.0 - spring_w) + bcol * spring_w

        if autumn_w > 0.05:
            fall_pal = np.array([[0.95, 0.42, 0.08], [0.98, 0.68, 0.14], [0.85, 0.22, 0.06]], dtype=np.float32)
            for i in range(self.n_leaves):
                u = (t / T_CYCLE + self.leaf_phase[i]) % 1.0
                lx = int(round(self.leaf_x0[i] + np.sin(u * TAU * 2.0 + i) * 6.0 - u * 10.0))
                ly = int(round(self.leaf_y0[i] + u * (H - 10.0)))
                if 0 <= lx < W and 0 <= ly < H:
                    lcol = fall_pal[self.leaf_col_idx[i]]
                    img[ly, lx] = img[ly, lx] * (1.0 - autumn_w) + lcol * autumn_w

        if winter_w > 0.05:
            for i in range(self.n_snow):
                u = (t * self.snow_speed[i] / T_CYCLE + self.snow_phase[i]) % 1.0
                sx = int(round(self.snow_x0[i] + np.sin(u * TAU + i) * 4.0 + u * 12.0)) % W
                sy = int(round(u * H)) % H
                img[sy, sx] = img[sy, sx] * (1.0 - winter_w * 0.9) + np.array([0.95, 0.97, 1.0], dtype=np.float32) * (winter_w * 0.9)

        # ------------------------------------------------------------------
        # 10. Post-Processing: Bloom/Haze -> 4x4 Bayer Dither -> 4x Nearest
        # ------------------------------------------------------------------
        base_u8 = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
        base_im = Image.fromarray(base_u8, mode="RGB")

        haze_200 = np.asarray(base_im.filter(ImageFilter.GaussianBlur(radius=1.1)), dtype=np.float32) / 255.0
        shine_u8 = (np.clip(img - 0.72, 0.0, 1.0) * 1.75 * 255.0).astype(np.uint8)
        shine_im = Image.fromarray(shine_u8, mode="RGB")
        bloom_low = np.asarray(shine_im.filter(ImageFilter.GaussianBlur(radius=1.3)), dtype=np.float32) / 255.0
        bloom_wide = np.asarray(shine_im.filter(ImageFilter.GaussianBlur(radius=3.5)), dtype=np.float32) / 255.0

        lit = np.clip(img * 0.88 + haze_200 * 0.12 + bloom_low * 0.35 + bloom_wide * 0.25, 0.0, 1.0)
        dithered = np.clip(lit + (self.bayer[..., None] - 0.5) * 0.085, 0.0, 1.0)
        q_200 = Image.fromarray((dithered * 255.0).astype(np.uint8), mode="RGB").quantize(
            colors=96, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE
        )

        # 4x nearest-neighbor upscale (uniform 4x4 blocks compress cleanly in GIF)
        out_im = q_200.resize((OUT_W, OUT_H), Image.Resampling.NEAREST).convert("RGB")

        # Minimal top-corner season telemetry
        season_name = ["spring / summer", "autumn", "winter"][int(np.argmax(w))]
        draw = ImageDraw.Draw(out_im)
        draw.text((11, 9), season_name, fill=(10, 14, 18))
        draw.text((10, 8), season_name, fill=(235, 242, 245))

        return np.asarray(out_im, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 20s seamless lakeside banner GIF.")
    parser.add_argument("--out", default="assets/lakeside-banner.gif", help="Output GIF path")
    parser.add_argument("--keyframes", default="", help="Optional directory to save 6 keyframes")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    scene = Scene()
    raw_frames: list[Image.Image] = []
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
        raw_frames.append(im)

    # Build a single shared <= 128-color global palette across all seasons for delta-frame compression
    sample_idx = [int(round(k * (N_FRAMES - 1) / 5)) for k in range(6)]
    montage = Image.new("RGB", (OUT_W, OUT_H * len(sample_idx)))
    for row, idx in enumerate(sample_idx):
        montage.paste(raw_frames[idx], (0, row * OUT_H))
    global_pal = montage.quantize(colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)

    frames_pil = [
        im.quantize(palette=global_pal, dither=Image.Dither.NONE) for im in raw_frames
    ]

    frames_pil[0].save(
        out_path,
        save_all=True,
        append_images=frames_pil[1:],
        duration=int(round(1000 / FPS)),
        loop=0,
        optimize=True,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Rendered {N_FRAMES} frames -> {out_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
