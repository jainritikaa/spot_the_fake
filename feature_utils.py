import numpy as np
from PIL import Image

FEATURE_NAMES = [
    "fft_high_freq_ratio",
    "moire_peak_score",
    "focus_uniformity",
    "overall_sharpness",
    "glare_fraction",
    "border_center_contrast",
    "colorfulness",
    "color_cast",
    "noise_std",
    "edge_density",
    "frame_edge_score",
    "chroma_moire_std",
]

LF_DIM = 400
HF_CROP = 900


def load_image(path):
    img = Image.open(path).convert("RGB")
    w, h = img.size

    scale = LF_DIM / max(w, h)
    if scale < 1.0:
        img_lf = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    else:
        img_lf = img
    rgb_lf = np.asarray(img_lf).astype(np.float32) / 255.0
    gray_lf = rgb_lf @ np.array([0.299, 0.587, 0.114], dtype=np.float32)

    crop = min(w, h, HF_CROP)
    left = (w - crop) // 2
    top = (h - crop) // 2
    img_hf = img.crop((left, top, left + crop, top + crop))
    rgb_hf = np.asarray(img_hf).astype(np.float32) / 255.0
    gray_hf = rgb_hf @ np.array([0.299, 0.587, 0.114], dtype=np.float32)

    return rgb_lf, gray_lf, gray_hf, rgb_hf


def _laplacian(gray):
    p = np.pad(gray, 1, mode="edge")
    lap = (
        p[0:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, 0:-2] + p[1:-1, 2:] - 4 * p[1:-1, 1:-1]
    )
    return lap


def _box_blur(gray, k=5):
    p = np.pad(gray, k // 2, mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)), mode="constant")
    H, W = gray.shape
    total = (
        c[k:k + H, k:k + W] - c[0:H, k:k + W] - c[k:k + H, 0:W] + c[0:H, 0:W]
    )
    return total / (k * k)


def fft_features(gray):
    f = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.abs(f)
    H, W = mag.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_max = r.max()

    total_energy = mag.sum() + 1e-8
    high_mask = r > (0.5 * r_max)
    high_freq_ratio = mag[high_mask].sum() / total_energy

    mid_high_mask = (r > 0.15 * r_max) & (r < 0.9 * r_max)
    axis_mask = (np.abs(yy - cy) < 2) | (np.abs(xx - cx) < 2)
    band = mag.copy()
    band[~mid_high_mask] = 0
    band[axis_mask] = 0
    mean_band = band[mid_high_mask & ~axis_mask].mean() + 1e-8
    peak = band.max()
    moire_peak_score = float(peak / (mean_band * 50))  # normalize to a reasonable range

    return float(high_freq_ratio), float(min(moire_peak_score, 10.0))


def sharpness_features(gray):
    lap = _laplacian(gray)
    overall_sharpness = float(lap.var())

    H, W = gray.shape
    gy, gx = H // 4, W // 4
    patch_vars = []
    for i in range(4):
        for j in range(4):
            patch = lap[i * gy:(i + 1) * gy, j * gx:(j + 1) * gx]
            if patch.size > 0:
                patch_vars.append(patch.var())
    patch_vars = np.array(patch_vars) + 1e-8
    focus_uniformity = float(patch_vars.std() / patch_vars.mean())

    return focus_uniformity, overall_sharpness


def glare_fraction(gray):
    return float(np.mean(gray > 0.97))


def border_center_contrast(gray):
    H, W = gray.shape
    bw, bh = max(1, W // 10), max(1, H // 10)
    border_pixels = np.concatenate([
        gray[:bh, :].ravel(),
        gray[-bh:, :].ravel(),
        gray[:, :bw].ravel(),
        gray[:, -bw:].ravel(),
    ])
    cy0, cy1 = H // 3, 2 * H // 3
    cx0, cx1 = W // 3, 2 * W // 3
    center_pixels = gray[cy0:cy1, cx0:cx1].ravel()
    return float(abs(border_pixels.mean() - center_pixels.mean()))


def colorfulness(rgb):
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg = R - G
    yb = 0.5 * (R + G) - B
    std_rg, mean_rg = rg.std(), rg.mean()
    std_yb, mean_yb = yb.std(), yb.mean()
    return float(np.sqrt(std_rg ** 2 + std_yb ** 2) + 0.3 * np.sqrt(mean_rg ** 2 + mean_yb ** 2))


def color_cast(rgb):
    means = rgb.reshape(-1, 3).mean(axis=0)
    gray_val = means.mean()
    return float(np.abs(means - gray_val).sum())


def noise_std(gray):
    blurred = _box_blur(gray, k=5)
    residual = gray - blurred
    return float(residual.std())


def edge_density(gray):
    lap = _laplacian(gray)
    thresh = 0.08  # on 0-1 scale
    return float(np.mean(np.abs(lap) > thresh))


def chroma_moire_std(rgb_hf):

    scores = []
    for c in range(3):
        _, m = fft_features(rgb_hf[..., c])
        scores.append(m)
    scores = np.array(scores)
    return float(scores.std() / (scores.mean() + 1e-6))


def frame_edge_score(gray):
   
    gy = np.abs(np.diff(gray, axis=0))  # vertical gradient -> horizontal edges
    gx = np.abs(np.diff(gray, axis=1))  # horizontal gradient -> vertical edges
    thresh = 0.08
    row_edge_frac = (gy > thresh).mean(axis=1)
    col_edge_frac = (gx > thresh).mean(axis=0)

    
    rb = max(1, int(0.05 * len(row_edge_frac)))
    cb = max(1, int(0.05 * len(col_edge_frac)))
    row_score = row_edge_frac[rb:-rb].max() if len(row_edge_frac) > 2 * rb else row_edge_frac.max()
    col_score = col_edge_frac[cb:-cb].max() if len(col_edge_frac) > 2 * cb else col_edge_frac.max()
    return float(max(row_score, col_score))


def extract_features(path):
    rgb_lf, gray_lf, gray_hf, rgb_hf = load_image(path)

    hf_ratio, moire = fft_features(gray_hf)
    n_std = noise_std(gray_hf)
    e_density = edge_density(gray_hf)
    chroma = chroma_moire_std(rgb_hf)

    focus_uniform, sharpness = sharpness_features(gray_lf)
    feats = [
        hf_ratio,
        moire,
        focus_uniform,
        sharpness,
        glare_fraction(gray_lf),
        border_center_contrast(gray_lf),
        colorfulness(rgb_lf),
        color_cast(rgb_lf),
        n_std,
        e_density,
        frame_edge_score(gray_lf),
        chroma,
    ]
    return feats

