# Style Specification: Procedural Lakeside Pixel-Art Banner

Reverse-engineered from the reference video (`Screen Recording 2026-12-02 124448.mp4`) and adapted into a borderless widescreen GitHub profile banner (`200×80` internal grid upscaled `4×` via nearest-neighbor to `800×320`).

---

## 1. Resolution & Layout Override
- **Internal Grid:** `200 × 80` floating-point RGB canvas (`float32`, `[0.0, 1.0]`).
- **Output Canvas:** `800 × 320` (`4×` nearest-neighbor upscale), omitting the bottom code-editor pane entirely.
- **Horizon & Shore Geometry:**
  - Distant pine/mist treeline horizon: `y = 32` (`40%` from top).
  - Mid-ground lake plane: `y ∈ [32, 54]`, with a gentle organic shoreline `shore(x) = 54 + 1.5*sin(x*0.045 + 0.6) + 0.8*cos(x*0.11)`.
  - Foreground grassy bank: `y ∈ [shore(x), 80]`.
  - Gnarled tree trunk anchored on the right (`x ≈ 168..198`), with a primary overhanging limb arching left across `y ∈ [8, 22]` down to `x ≈ 15`.

---

## 2. Seasonal Color Palettes

| Layer | Spring / Summer | Autumn | Winter |
| :--- | :--- | :--- | :--- |
| **Sky Top / Mist** | `#3B5956` → `#A8C4A0` | `#4E5A58` → `#D9C08C` | `#232B3A` → `#6B7C93` |
| **Distant Pines** | `#1F3B2C` | `#2E3B28` | `#1C2533` |
| **Water (Far → Near)** | `#4C8E8C` → `#124856` | `#4A8085` → `#133E4C` | `#3A4E66` → `#182436` |
| **Canopy Foliage** | `#1D4A18`, `#4C8C22`, `#9CD436`, `#D8F268` | `#6A1D08`, `#C9420E`, `#F27B18`, `#FFD14D` | Bare dark bark (`#18110E`) + snow cap (`#DCE8F5`) |
| **Grass (Lit / Shade)** | `#9FD62E` / `#284516` | `#D4B830` / `#3D3612` | `#E8F0FA` / `#7C92B0` (snow-covered bank) |
| **Particles** | Warm sunbeams + butterflies | Falling amber/crimson leaves | Drifting snowflakes (`#F4F8FF`) |

---

## 3. Physics & Motion Equations (20-Second Seamless Loop)

Let `T_CYCLE = 20.0` seconds (`300` frames at `15 fps`), `TAU = 2π`, and normalized phase `u = t / T_CYCLE ∈ [0, 1)`.

1. **Seasonal Blending (`seasons(t)`):**
   - Divided into 3 equal segments of `T_STEP = 20.0 / 3 ≈ 6.667s` (`Spring/Summer → Autumn → Winter → Spring/Summer`).
   - Each segment holds for `T_SEASON = 4.2s` and crossfades over `T_CHANGE = 2.467s` using cubic smoothstep:
     $$s(m) = m^2 (3 - 2m), \quad m = \text{clamp}\left(\frac{\tau - T_{\text{SEASON}}}{T_{\text{CHANGE}}}, 0, 1\right)$$
2. **Wind Sway:**
   - Periodic multi-harmonic breeze:
     $$w(t) = 0.7 \sin\left(\frac{\text{TAU} \cdot t}{5.0}\right) + 0.35 \sin\left(\frac{\text{TAU} \cdot t}{2.5} + 0.8\right)$$
3. **Hero Rope Swing:**
   - Pivot anchored directly on the underside of the overarching limb (`knot_y(x)` at `x ∈ {96, 108}`).
   - Angle: $\theta(t) = 0.065 \sin\left(\frac{\text{TAU} \cdot t}{5.0}\right)$ (4 full oscillations per 20s cycle).
   - Rope endpoints: $(x_{\text{end}}, y_{\text{end}}) = (x_0 + L \sin\theta,\; y_0 + L \cos\theta)$, with wooden plank seat and specular top-edge highlight.
4. **Rippling Lake & Leaping Fish:**
   - Inverted reflection of sky, canopy, trunk, and swing displaced horizontally by $\Delta x = 1.4 \sin(y \cdot 0.85 - \text{TAU} \cdot t / 2.5)$.
   - Shimmering sun glints modulated by `smoothstep` over multi-frequency sine waves.
   - Periodic leaping fish arcs (`t₀ ∈ {2.0s, 11.5s}`): parabolic jump $y_{\text{fish}}(a) = y_0 - 4 H \frac{a}{T_{\text{leap}}}\left(1 - \frac{a}{T_{\text{leap}}}\right)$, triggering expanding elliptical water ripples:
     $$\left|\sqrt{\left(\frac{x - x_s}{r}\right)^2 + \left(\frac{y - y_s}{0.35 r}\right)^2} - 1\right| < \frac{0.55}{r}$$

---

## 4. Post-Processing Pipeline
1. **4×4 Ordered Bayer Dithering:**
   $$B_4 = \frac{1}{16} \begin{bmatrix} 0 & 8 & 2 & 10 \\ 12 & 4 & 14 & 6 \\ 3 & 11 & 1 & 9 \\ 15 & 7 & 13 & 5 \end{bmatrix}$$
   Applied to the `200×80` float buffer as `img + (B4 - 0.5) * 0.085`, quantized to `<= 128` perceptual palette colors.
2. **4× Nearest-Neighbor Upscaling + Subtle Pixel-Cell Grid:**
   - Upscaled `200×80 → 800×320` via `Image.NEAREST`, with a subtle cell-edge darkening mask (`0.88` on cell borders) to preserve the crisp stippled LED/pixel-art feel of the original.
3. **Soft Haze & Additive Gaussian Bloom:**
   - `shine = clip(img - 0.74, 0, None) * 1.65`
   - Multi-radius Gaussian blur (`r = 1.5, 4.5` on `200×80` upscaled smoothly to `800×320`) blended additively, plus a subtle `12%` soft haze overlay.
4. **Minimal Telemetry:**
   - Top-left micro pixel label showing only the active season (`spring / summer`, `autumn`, `winter`).
