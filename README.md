# Lakeside Willow — 4-Season Procedural Dot-Matrix Animation

A procedural pixel/dot-matrix art simulation in pure Python (`NumPy`, `Pillow`, `PySide6`) depicting a weeping willow tree by a lakeside cycling smoothly through **Spring, Summer, Autumn, and Winter**.

<p align="center">
  <img src="assets/preview_4seasons.png" alt="Lakeside Willow — Spring, Summer, Autumn, Winter" width="100%" />
</p>

## Features

- **Portrait 10:16 High-Density Grid**: Synthesized at `180 × 288` logical pixels and upscaled `4×` to `720 × 1152` with a radial dot-matrix mask for crisp, luminous pixel dots.
- **Seamless 4-Season Cycle (`28.0s` loop / `7.0s` per season)**:
  - **Spring**: Pastel cerulean sky, cherry/willow blossoms, wildflowers across the meadow, drifting petals, and dual butterflies.
  - **Summer**: Lush emerald willow curtains, warm diagonal sunbeams, leaping fish with splash droplets, and shimmering water sparkles.
  - **Autumn**: Burnt-orange and golden foliage thinning gradually, swirling falling leaves creating lake ripples, and scattered leaf litter on the grass.
  - **Winter**: Bare hierarchical willow limbs and delicate gravity-draped tendrils, twinkling far-shore lights, falling snow, and an accumulating snow blanket with cool slate shadows.
- **Retro-Dreamy Post-Processing Pipeline**:
  - Ordered **Bayer 4×4 dithering** mapped through a precomputed **`32³` perceptual nearest-color LUT** to a curated 4-season palette.
  - Nearest-neighbor `4×` upscale multiplied by a radial dot-matrix cell mask.
  - **Soft haze** pass gently filling dark inter-dot gaps + **multi-scale Gaussian bloom** (`r = 1, 4, 9`) over bright highlights.
- **Interactive Viewer & Video Export**:
  - Real-time `PySide6` window with toggleable HUD overlay (hidden by default) and season jump hotkeys.
  - Direct MP4 export via `ffmpeg` with optional soundtrack muxing and automatic seamless crossfade looping (`--audio`).

---

## Requirements

- Python `3.10+`
- Dependencies listed in [`requirements.txt`](requirements.txt):
  - `numpy`
  - `pillow`
  - `PySide6`
- [`ffmpeg` / `ffprobe`](https://ffmpeg.org/) on `PATH` *(only required for `--export` MP4 rendering)*

---

## Installation

```bash
git clone https://github.com/dudulingling/lakeside-willow.git
cd lakeside-willow
pip install -r requirements.txt
```

---

## Usage

### Run Live Interactive Window

```bash
python lakeside.py
```

#### Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| **`C`** | Toggle HUD indicators (`t`, season, `sparkles`, `petals`/`leaves`/`flakes`, `swing`) — hidden by default |
| **`Space`** | Pause / Resume animation |
| **`1` / `2` / `3` / `4`** | Jump directly to Spring / Summer / Autumn / Winter |
| **`Q` / `Esc`** | Quit |

### Export to MP4

Export the full `28.0s` 4-season loop (`720 × 1152`, `30 fps`, H.264):

```bash
python lakeside.py --export lakeside_4seasons.mp4
```

Export with an audio track (or extract & crossfade-loop audio directly from another video):

```bash
python lakeside.py --export lakeside_4seasons.mp4 --audio soundtrack.mp3
```

Optional flags:

- `--duration <seconds>` — Custom export duration (default: `28.0`)
- `--hud` — Enable HUD overlay on startup or in exported video

---

## Rendering Pipeline Overview

1. **Procedural Textures**: Periodic bilinear value noise and multi-octave fBm (`BARK`, `FOLIAGE`, `RIPPLES`, `GRASS_NOISE`, `SHIMMER`, `CLOUD`).
2. **Botanical Tree Geometry**: Tapered trunk with bark grain, sweeping Bezier primary limbs, forked secondary/tertiary branches, and gravity-draped weeping willow tendrils rendered with smooth sub-pixel alpha tapering (`soft_branch`).
3. **Scene Layer Stack**: `sky` → `lake` (mirrored reflection + wave wobble + glitter path) → `meadow` (wildflowers / leaf litter / snow drift) → `light_beam` → `wood_layer` → `canopy` → foreground trunk/arch → `swing` → `falling` drops → `fish` → `butterflies` → `snow_layer`.
4. **Post-Processing**: Bayer 4×4 dither + 32³ palette LUT → `4×` dot-matrix multiply → soft Gaussian haze blend → multi-radius additive bloom.

---

## License

Licensed under the [MIT License](LICENSE).
