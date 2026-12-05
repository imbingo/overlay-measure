"""Sensofar-style optical texture + height heatmap fusion renderer (pure OpenCV/NumPy).

Preserves full XY optical resolution (ZEN MIP / Gaussian EDF luminance) while
encoding Z height or plane-subtracted residual height in perceptually vivid color.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from .models import HeightMapResult


COLORMAP_OPTIONS: Tuple[Tuple[str, str, int], ...] = (
    ("turbo", "Turbo (Sensofar 经典)", cv2.COLORMAP_TURBO),
    ("jet", "Jet (彩虹)", cv2.COLORMAP_JET),
    ("viridis", "Viridis (感知均匀)", cv2.COLORMAP_VIRIDIS),
)
_COLORMAP_BY_KEY = {key: code for key, _, code in COLORMAP_OPTIONS}


@dataclass(frozen=True)
class RenderedTopography:
    rgb: np.ndarray  # (H, W, 3) uint8
    z_min_um: float
    z_max_um: float
    colormap_key: str
    unit_label: str  # e.g. "高度 Z (μm)" or "平面残差 ΔZ (μm)"
    has_colorbar: bool


def _normalize_optical_float(optical: np.ndarray) -> np.ndarray:
    arr = np.asarray(optical, dtype=np.float32)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.zeros(arr.shape, dtype=np.float32)
    lo, hi = np.percentile(arr[finite], [1.0, 99.5])
    if hi <= lo:
        lo, hi = float(np.min(arr[finite])), float(np.max(arr[finite]))
    if hi <= lo:
        return np.full(arr.shape, 0.5, dtype=np.float32)
    out = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    out[~finite] = 0.0
    return out


def _colorize_scalar_map(
    scalar_map: np.ndarray,
    target_shape: Tuple[int, int],
    colormap_key: str,
    *,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> Tuple[np.ndarray, float, float]:
    h, w = int(target_shape[0]), int(target_shape[1])
    arr = np.asarray(scalar_map, dtype=np.float32)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.zeros((h, w, 3), dtype=np.uint8), 0.0, 1.0

    if vmin is None or vmax is None:
        p_lo, p_hi = np.percentile(arr[finite], [1.0, 99.0])
        lo = float(p_lo) if vmin is None else float(vmin)
        hi = float(p_hi) if vmax is None else float(vmax)
    else:
        lo, hi = float(vmin), float(vmax)
    if hi <= lo + 1e-9:
        lo = float(np.min(arr[finite]))
        hi = max(lo + 1e-3, float(np.max(arr[finite])))

    fill_val = 0.5 * (lo + hi)
    clean = np.where(finite, arr, fill_val).astype(np.float32)
    if clean.shape != (h, w):
        clean = cv2.resize(clean, (w, h), interpolation=cv2.INTER_CUBIC)
    norm_u8 = np.clip((clean - lo) * (255.0 / max(hi - lo, 1e-9)), 0.0, 255.0).astype(np.uint8)
    cmap_code = _COLORMAP_BY_KEY.get(colormap_key, cv2.COLORMAP_TURBO)
    bgr = cv2.applyColorMap(norm_u8, cmap_code)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, lo, hi


def render_topography_view(
    result: HeightMapResult,
    *,
    view_mode: str = "sensofar_fusion",  # "sensofar_fusion" | "residual_fusion" | "optical" | "height" | "residual"
    opacity: float = 0.55,
    colormap_key: str = "turbo",
    luminance_preserving: bool = True,
) -> RenderedTopography:
    """Render full-resolution optical image, Sensofar-style height fusion, or pure height/residual map."""
    optical = np.asarray(result.optical_image, dtype=np.float32)
    h, w = optical.shape[:2]
    opt_norm = _normalize_optical_float(optical)
    opt_u8 = np.clip(opt_norm * 255.0, 0.0, 255.0).astype(np.uint8)
    opt_rgb = np.repeat(opt_u8[:, :, None], 3, axis=2)

    if view_mode == "optical":
        return RenderedTopography(opt_rgb, 0.0, 1.0, colormap_key, "", False)

    use_residual = view_mode in {"residual", "residual_fusion"}
    scalar = result.residual_map if use_residual else result.height_filled_map
    unit_label = "平面残差 ΔZ (μm)" if use_residual else "高度 Z (μm)"
    color_rgb, z_lo, z_hi = _colorize_scalar_map(scalar, (h, w), colormap_key)

    if view_mode in {"height", "residual"}:
        return RenderedTopography(np.ascontiguousarray(color_rgb), z_lo, z_hi, colormap_key, unit_label, True)

    alpha = float(np.clip(opacity, 0.0, 1.0))
    if luminance_preserving:
        # Sensofar-style luminance-preserving fusion:
        # Optical intensity drives fine XY shading/edges while height drives color hue/saturation.
        # Lift shadows slightly (0.35 + 0.65 * opt_norm) so dark regions still reveal Z height cleanly.
        luma = (0.32 + 0.68 * opt_norm)[:, :, None]
        colored_lit = color_rgb.astype(np.float32) * luma
        blended = (1.0 - alpha) * opt_rgb.astype(np.float32) + alpha * colored_lit
    else:
        blended = (1.0 - alpha) * opt_rgb.astype(np.float32) + alpha * color_rgb.astype(np.float32)

    fused_u8 = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    return RenderedTopography(np.ascontiguousarray(fused_u8), z_lo, z_hi, colormap_key, unit_label, True)


def sample_topography_at_pixel(
    result: HeightMapResult,
    x_px: float,
    y_px: float,
) -> Tuple[float, float, float]:
    """Return (optical_dn, height_z_um, residual_dz_um) at an optical-image pixel coordinate."""
    optical = result.optical_image
    h, w = optical.shape[:2]
    ix = int(np.clip(round(float(x_px)), 0, w - 1))
    iy = int(np.clip(round(float(y_px)), 0, h - 1))
    dn = float(optical[iy, ix])

    gy_h, gx_w = result.height_filled_map.shape[:2]
    gx = int(np.clip(round(float(x_px) * (gx_w - 1) / max(1, w - 1)), 0, gx_w - 1))
    gy = int(np.clip(round(float(y_px) * (gy_h - 1) / max(1, h - 1)), 0, gy_h - 1))
    z_um = float(result.height_filled_map[gy, gx])
    dz_um = float(result.residual_map[gy, gx])
    return dn, z_um, dz_um


def colormap_lut_rgb(colormap_key: str) -> np.ndarray:
    """Return a (256, 3) uint8 RGB ramp from low (0) to high (255) for drawing a Qt colorbar."""
    ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
    cmap_code = _COLORMAP_BY_KEY.get(colormap_key, cv2.COLORMAP_TURBO)
    bgr = cv2.applyColorMap(ramp, cmap_code)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).reshape(256, 3)
