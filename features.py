"""
features.py
------------
Extracts a small set of hand-crafted signals that separate REAL photos
from PHOTO-OF-A-SCREEN ("recapture") images. No training required to use
these features - they're just numbers computed from pixels.

The signals, and why they work:

1. Moire / periodicity in luminance (fft_peakiness_gray)
   Camera sensors and screen sub-pixel grids interfere, producing sharp,
   narrow-band spikes in the frequency spectrum that a real scene almost
   never produces. We measure how "spiky" the spectrum is outside the
   low-frequency core.

2. Moire in color-difference channels (fft_peakiness_rg / fft_peakiness_gb)
   LCD/OLED sub-pixels are colored (R,G,B stripes/dots), so the moire is
   often stronger and more regular in the color-difference images than in
   luminance alone.

3. High-frequency energy ratio (hf_energy_ratio)
   Recaptures carry an extra fine periodic grid on top of the scene, which
   inflates energy at high spatial frequencies relative to a normal photo
   of comparable sharpness.

4. Rectangular border / bezel signal (border_rectangularity)
   A screen or a printed photo held up to the camera very often shows a
   strong, straight, high-contrast edge forming a rectangle inset from the
   frame (bezel, screen edge, paper edge). Real scenes rarely have a clean
   rectangle of strong gradient sitting just inside the image border.

5. Sharpness (laplacian_var)
   Recaptures go through two optical systems (screen -> camera lens), which
   changes the sharpness profile versus a direct photo. Weak signal alone,
   useful in combination.

6. Highlight glare (glare_fraction)
   Screens are small light sources; photographing one very often produces
   a blown-out specular highlight/glare patch. Rare in average real photos.

7. Saturation stats (sat_mean, sat_std)
   Backlit displays / flash reflections shift the overall saturation and
   its spread compared to typical ambient-lit real photos.

All features are cheap: a couple of 2D FFTs on a downsampled grayscale/
color-difference image, one 3x3 convolution pass, and some histogram
stats. Runs in well under 100ms on a phone-class CPU at ~512px.
"""

import numpy as np
from PIL import Image

FEATURE_NAMES = [
    "fft_peak_gray",
    "fft_peak_rg",
    "fft_peak_gb",
    "hf_energy_ratio",
    "border_rectangularity",
    "laplacian_var",
    "glare_fraction",
    "sat_mean",
    "sat_std",
    "skin_periodicity",
    "skin_micro_texture",
]


def load_image(path, max_size=768):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = min(1.0, max_size / max(w, h))
    if scale < 1.0:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    return img


def _to_gray(arr):
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]


def _conv3x3(gray, kernel):
    h, w = gray.shape
    padded = np.pad(gray, 1, mode="reflect")
    out = np.zeros_like(gray, dtype=np.float64)
    for i in range(3):
        for j in range(3):
            k = kernel[i, j]
            if k != 0:
                out += k * padded[i:i + h, j:j + w]
    return out


def _fft_peakiness(chan):
    """How spiky the frequency spectrum is outside the low-frequency core.
    Real, natural-texture images have a smooth, roughly 1/f falloff.
    Periodic grid patterns (moire) create narrow, very high spikes."""
    chan = chan - chan.mean()
    if chan.std() < 1e-6:
        return 0.0
    f = np.fft.fft2(chan)
    fshift = np.fft.fftshift(f)
    mag = np.abs(fshift)
    mag_log = np.log1p(mag)

    h, w = mag_log.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
    radius_cut = min(h, w) * 0.04  # exclude DC + very low freq core
    mask = r > radius_cut
    vals = mag_log[mask]
    if vals.size < 10:
        return 0.0
    mean = vals.mean()
    std = vals.std() + 1e-6
    top = np.percentile(vals, 99.7)
    return float((top - mean) / std)


def _tiled_fft_peakiness(chan, n_tiles=4, overlap=0.5):
    """Run _fft_peakiness on a grid of overlapping tiles and take the max.

    Why: moire from a recaptured screen is very often localized (e.g. it
    shows up strongly on a smooth patch of skin or background, and much
    less on busy/textured regions). Averaging over the whole image, or
    taking one big FFT, dilutes that localized signal - a face-sized
    subject that's mostly smooth skin can hide screen-grid moire behind
    the rest of a normal-looking frame. Scanning tiles and taking the
    max catches it wherever it is."""
    h, w = chan.shape
    tile_h, tile_w = h // n_tiles, w // n_tiles
    if tile_h < 24 or tile_w < 24:
        return _fft_peakiness(chan)

    step_h = max(1, int(tile_h * (1 - overlap)))
    step_w = max(1, int(tile_w * (1 - overlap)))

    best = 0.0
    y = 0
    while y + tile_h <= h:
        x = 0
        while x + tile_w <= w:
            tile = chan[y:y + tile_h, x:x + tile_w]
            score = _fft_peakiness(tile)
            best = max(best, score)
            x += step_w
        y += step_h
    return float(best)


def _hf_energy_ratio(gray):
    f = np.fft.fft2(gray - gray.mean())
    fshift = np.fft.fftshift(f)
    mag2 = np.abs(fshift) ** 2
    h, w = mag2.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
    rmax = min(h, w) / 2.0
    low_mask = r <= rmax * 0.15
    high_mask = r > rmax * 0.5
    low_e = mag2[low_mask].sum()
    high_e = mag2[high_mask].sum()
    return float(high_e / (low_e + 1e-6))


def _skin_mask(arr):
    """Rough, tone-inclusive skin detector in YCbCr space. Doesn't need to
    be precise - it just needs to find *some* smooth skin-like pixels to
    inspect for moire/texture, across a wide range of skin tones."""
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
    mask = (cb >= 75) & (cb <= 135) & (cr >= 130) & (cr <= 180) & (y > 30) & (y < 250)
    return mask


def _skin_moire_score(arr, gray):
    """Look specifically at skin-toned pixels for periodicity/unnatural
    smoothness. Real skin has fine, non-periodic micro-texture (pores,
    peach fuzz, natural noise); a recaptured photo of a person often
    shows either a subpixel grid pattern superimposed on the skin, or
    unnaturally flat/smoothed skin (the screen + camera pipeline blurs
    out the micro-texture a direct photo would keep)."""
    mask = _skin_mask(arr)
    frac = float(mask.mean())
    if frac < 0.03:
        return 0.0, 0.0  # not enough skin-like pixels to say anything useful

    ys, xs = np.where(mask)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    if (y1 - y0) < 24 or (x1 - x0) < 24:
        return 0.0, 0.0

    patch = gray[y0:y1, x0:x1]
    patch_mask = mask[y0:y1, x0:x1]

    # Periodicity within the skin bounding box (moire hiding on skin)
    periodicity = _tiled_fft_peakiness(patch, n_tiles=2, overlap=0.5) if patch.shape[0] >= 48 and patch.shape[1] >= 48 else _fft_peakiness(patch)

    # Micro-texture level: high-pass residual restricted to actual skin pixels.
    # Real skin keeps some fine-grained natural variation even when smooth;
    # heavily suppressed micro-texture (near-zero residual) is a screen/print tell.
    blurred = _conv3x3(patch, np.ones((3, 3)) / 9.0)
    residual = patch - blurred
    skin_residual_vals = residual[patch_mask]
    micro_texture = float(skin_residual_vals.std()) if skin_residual_vals.size > 10 else 0.0

    return periodicity, micro_texture


def _border_rectangularity(gray):
    """Look for a strong, roughly rectangular ring of gradient magnitude
    inset from the image border (bezel / screen edge / paper edge).

    We don't know the exact bezel thickness/position, so for each
    candidate inset we take the *max* gradient within a small band
    around that inset (not a single exact row/column) - this makes the
    signal robust to bezels that are a few pixels off from the sampled
    inset fraction."""
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    sobel_y = sobel_x.T
    gx = _conv3x3(gray, sobel_x)
    gy = _conv3x3(gray, sobel_y)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    h, w = grad.shape
    overall_mean = grad.mean() + 1e-6
    band = max(2, int(min(h, w) * 0.01))

    best = 0.0
    for inset_frac in (0.02, 0.04, 0.07, 0.10, 0.15):
        iy, ix = int(h * inset_frac), int(w * inset_frac)
        if iy < 1 or ix < 1 or h - 2 * iy < 4 or w - 2 * ix < 4:
            continue
        top = grad[max(0, iy - band):iy + band, ix:w - ix].max(axis=0)
        bottom = grad[h - iy - band:min(h, h - iy + band), ix:w - ix].max(axis=0)
        left = grad[iy:h - iy, max(0, ix - band):ix + band].max(axis=1)
        right = grad[iy:h - iy, w - ix - band:min(w, w - ix + band)].max(axis=1)
        ring_vals = np.concatenate([top, bottom, left, right])
        ring_mean = ring_vals.mean()
        score = ring_mean / overall_mean
        best = max(best, score)
    return float(best)


def _laplacian_var(gray):
    lap = _conv3x3(gray, np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64))
    return float(lap.var())


def _glare_fraction(arr):
    gray = _to_gray(arr)
    bright = gray > 250
    return float(bright.mean())


def _saturation_stats(arr):
    arr01 = arr.astype(np.float64) / 255.0
    mx = arr01.max(axis=-1)
    mn = arr01.min(axis=-1)
    sat = np.where(mx > 1e-6, (mx - mn) / (mx + 1e-6), 0.0)
    return float(sat.mean()), float(sat.std())


def extract_features(path):
    img = load_image(path, max_size=1024)
    arr = np.asarray(img).astype(np.float64)
    gray = _to_gray(arr)

    rg = arr[..., 0] - arr[..., 1]
    gb = arr[..., 1] - arr[..., 2]

    fft_gray = _tiled_fft_peakiness(gray)
    fft_rg = _tiled_fft_peakiness(rg)
    fft_gb = _tiled_fft_peakiness(gb)
    hf_ratio = _hf_energy_ratio(gray)
    border = _border_rectangularity(gray)
    lap_var = _laplacian_var(gray)
    glare = _glare_fraction(arr)
    sat_mean, sat_std = _saturation_stats(arr)
    skin_periodicity, skin_micro_texture = _skin_moire_score(arr, gray)

    feats = [fft_gray, fft_rg, fft_gb, hf_ratio, border, lap_var, glare,
              sat_mean, sat_std, skin_periodicity, skin_micro_texture]
    return np.array(feats, dtype=np.float64)


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        f = extract_features(p)
        print(p)
        for name, val in zip(FEATURE_NAMES, f):
            print(f"  {name:24s} {val:.4f}")
