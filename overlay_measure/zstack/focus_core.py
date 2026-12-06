"""Pure NumPy + OpenCV Z-stack numerical core (zero scipy/matplotlib dependency).

Preserves the Z-stack Focus Analyzer V3.2.2 measurement contracts:
  - ZEN MIP: strict full-resolution I_MIP(x,y) = max_z I(x,y,z)
  - Gaussian EDF: vectorized Z-Gaussian weighted fusion
  - Focus Z: confocal intensity or Laplacian clarity with discrete/parabolic/Gaussian fit
  - FOV topography: vectorized height map, R²/spike/MAD-nσ plane filtering, Rx/Ry/PV/RMS
  - Center drift: layer-by-layer subpixel robust center tracking
"""
from __future__ import annotations

import math
import os
import threading
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .image_io import read_gray
from .models import (
    FocusAnalysisResult,
    HeightMapResult,
    ProjectionResult,
    Validity,
    ZStackParameters,
)
from .robust_center import detect_robust_center

TOPO_SIGNAL_REL = 0.05


class AnalysisCancelled(RuntimeError):
    """Raised when the user cancels a running Z-stack task."""


def _raise_if_cancelled(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise AnalysisCancelled("用户取消")


def normalize_to_255(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.zeros(arr.shape, dtype=np.uint8)
    mn = float(np.min(arr[finite]))
    mx = float(np.max(arr[finite]))
    if mx <= mn:
        return np.zeros(arr.shape, dtype=np.uint8)
    out = np.zeros(arr.shape, dtype=np.uint8)
    out[finite] = np.clip((arr[finite] - mn) * 255.0 / (mx - mn), 0.0, 255.0).astype(np.uint8)
    return out


def crop_roi(img: np.ndarray, roi: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
    if roi is None:
        return img
    h, w = img.shape[:2]
    x, y, rw, rh = roi
    x0 = max(0, min(int(x), w - 1))
    y0 = max(0, min(int(y), h - 1))
    x1 = max(x0 + 1, min(int(x + rw), w))
    y1 = max(y0 + 1, min(int(y + rh), h))
    return img[y0:y1, x0:x1]


def gaussian_model(z: np.ndarray, baseline: float, amplitude: float, mu: float, sigma: float) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    s = max(abs(float(sigma)), 1e-9)
    return float(baseline) + float(amplitude) * np.exp(-0.5 * ((z - float(mu)) / s) ** 2)


def parabolic_extremum_z(z: np.ndarray, y: np.ndarray, polarity: str = "peak") -> float:
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if z.size == 0:
        return 0.0
    idx = int(np.nanargmin(y) if polarity == "valley" else np.nanargmax(y))
    if idx <= 0 or idx >= len(z) - 1:
        return float(z[idx])
    z1, z2, z3 = z[idx - 1], z[idx], z[idx + 1]
    y1, y2, y3 = y[idx - 1], y[idx], y[idx + 1]
    if not np.all(np.isfinite([z1, z2, z3, y1, y2, y3])):
        return float(z[idx])
    coeffs = np.polyfit([z1, z2, z3], [y1, y2, y3], 2)
    a, b = float(coeffs[0]), float(coeffs[1])
    if abs(a) < 1e-12:
        return float(z2)
    if polarity == "peak" and a >= 0:
        return float(z2)
    if polarity == "valley" and a <= 0:
        return float(z2)
    zv = -b / (2.0 * a)
    if min(z1, z3) <= zv <= max(z1, z3):
        return float(zv)
    return float(z2)


def _fit_gaussian_1d(z: np.ndarray, y: np.ndarray, *, polarity: str = "peak") -> Dict[str, object]:
    """Damped Gauss-Newton 1D Gaussian fit initialized from log-Gaussian quadratic."""
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(z) & np.isfinite(y)
    z, y = z[valid], y[valid]
    if z.size < 3:
        mu = float(z[0]) if z.size else 0.0
        return {"mu": mu, "baseline": 0.0, "amplitude": 0.0, "sigma": 1.0, "r2": float("nan"), "method": "离散极值", "warning": "样本不足"}

    sign = -1.0 if polarity == "valley" else 1.0
    s = sign * y
    pk = int(np.argmax(s))
    dz = float(np.median(np.abs(np.diff(z)))) if z.size > 1 else 1.0
    dz = max(dz, 1e-6)
    z_min, z_max = float(np.min(z)), float(np.max(z))

    base0 = float(np.percentile(s, 10))
    amp0 = max(float(s[pk] - base0), 1e-6)
    mu0 = parabolic_extremum_z(z, s, "peak")
    half_mask = (s - base0) >= 0.5 * amp0
    if int(np.count_nonzero(half_mask)) >= 2:
        fwhm = max(dz, float(np.max(z[half_mask]) - np.min(z[half_mask])))
        sig0 = max(dz * 0.5, fwhm / 2.3548)
    else:
        sig0 = max(dz * 1.5, (z_max - z_min) * 0.15)

    p = np.array([base0, amp0, mu0, sig0], dtype=np.float64)
    lam = 1e-2

    def eval_res(params: np.ndarray) -> np.ndarray:
        b, a, m, sg = params
        return (b + a * np.exp(-0.5 * ((z - m) / max(sg, 1e-6)) ** 2)) - s

    res = eval_res(p)
    cost = float(np.dot(res, res))

    for _ in range(30):
        b, a, m, sg = p
        sg = max(sg, 1e-6)
        u = (z - m) / sg
        e = np.exp(-0.5 * u * u)
        J = np.column_stack([
            np.ones_like(z),
            e,
            a * e * (u / sg),
            a * e * (u * u / sg),
        ])
        jtj = J.T @ J
        jtr = J.T @ res
        diag = np.maximum(np.diag(jtj), 1e-6)
        try:
            step = -np.linalg.solve(jtj + lam * np.diag(diag), jtr)
        except np.linalg.LinAlgError:
            break
        cand = p + step
        cand[1] = max(cand[1], 1e-6)
        cand[2] = float(np.clip(cand[2], z_min, z_max))
        cand[3] = float(np.clip(cand[3], dz * 0.25, max(dz * 2.0, (z_max - z_min) * 2.0)))
        cand_res = eval_res(cand)
        cand_cost = float(np.dot(cand_res, cand_res))
        if cand_cost < cost:
            p, res, cost = cand, cand_res, cand_cost
            lam = max(lam * 0.5, 1e-6)
            if float(np.linalg.norm(step)) < 1e-6:
                break
        else:
            lam = min(lam * 4.0, 1e6)

    b_f, a_f, mu_f, sig_f = [float(v) for v in p]
    fitted = b_f + a_f * np.exp(-0.5 * ((z - mu_f) / max(sig_f, 1e-6)) ** 2)
    ss_res = float(np.sum((s - fitted) ** 2))
    ss_tot = float(np.sum((s - float(np.mean(s))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")
    return {
        "mu": mu_f,
        "baseline": sign * b_f,
        "amplitude": sign * a_f,
        "sigma": sig_f,
        "r2": float(r2),
        "method": "高斯亚层拟合",
        "warning": "" if (np.isfinite(r2) and r2 >= 0.5) else "高斯拟合度偏低，请检查 Z 轴范围是否覆盖完整焦峰。",
    }


def _score_image_for_topography(raw_crop: np.ndarray, focus_source: str) -> np.ndarray:
    if focus_source == "清晰度":
        u8 = normalize_to_255(raw_crop).astype(np.float32)
        den = cv2.GaussianBlur(u8, (3, 3), 0)
        lap = cv2.Laplacian(den, cv2.CV_32F, ksize=3)
        return np.abs(lap)
    return np.asarray(raw_crop, dtype=np.float32)


def _fit_height_maps_vectorized(
    curves: np.ndarray,
    z_values: np.ndarray,
    signal_mask: np.ndarray,
    use_log: bool,
    polarity: str,
    want_fused: bool,
) -> Dict[str, np.ndarray]:
    """Vectorized per-grid sub-layer peak/valley Z localization (pure NumPy)."""
    zn, ny, nx = curves.shape
    order = np.argsort(np.asarray(z_values, dtype=np.float64))
    z = np.asarray(z_values, dtype=np.float64)[order]
    c_arr = np.asarray(curves, dtype=np.float64)[order]
    dz = float(np.median(np.diff(z))) if zn > 1 else 1.0
    if not np.isfinite(dz) or dz <= 0:
        dz = 1.0

    def nanmap():
        return np.full((ny, nx), np.nan, dtype=np.float64)

    def take(a3, idx2):
        return np.take_along_axis(a3, idx2[None, :, :], axis=0)[0]

    s_arr = c_arr if polarity == "peak" else -c_arr
    base = np.nanpercentile(s_arr, 10, axis=0)
    pos = np.maximum(s_arr - base[None, :, :], 1e-12)
    yv = np.log(pos) if use_log else pos

    pk = np.argmax(s_arr, axis=0)
    pkm = np.clip(pk - 1, 0, zn - 1)
    pkp = np.clip(pk + 1, 0, zn - 1)
    ym, y0, yp = take(yv, pkm), take(yv, pk), take(yv, pkp)
    z0 = z[pk]

    denom = ym - 2.0 * y0 + yp
    interior = (pk > 0) & (pk < zn - 1)
    concave = denom < -1e-12
    good = interior & concave & signal_mask

    delta = np.zeros((ny, nx), dtype=np.float64)
    np.divide(0.5 * (ym - yp), denom, out=delta, where=good)
    delta = np.clip(delta, -1.0, 1.0)
    mu = np.where(good, z0 + delta * dz, z0)
    vertex = y0 + 0.5 * (yp - ym) * delta + 0.5 * denom * delta * delta

    sigma_m = nanmap()
    if use_log:
        with np.errstate(invalid="ignore", divide="ignore"):
            sig = dz / np.sqrt(-denom)
        sigma_m = np.where(good & np.isfinite(sig) & (sig > 0), sig, np.nan)

    height = np.where(signal_mask, mu, np.nan)
    peak_gray = take(c_arr, pk)

    fused_peak = nanmap()
    fused_weighted = nanmap()
    if want_fused:
        amp = np.exp(vertex) if use_log else vertex
        peak_val = base + amp
        fused_peak = np.where(signal_mask, np.where(good, peak_val, peak_gray), np.nan)
        if use_log:
            sig_w = np.where(np.isfinite(sigma_m) & (sigma_m > 1e-9), sigma_m, dz)
            zc = z[:, None, None]
            w = np.exp(-((zc - mu[None, :, :]) ** 2) / (2.0 * sig_w[None, :, :] ** 2))
            sw = np.sum(w, axis=0)
            fw = np.sum(w * c_arr, axis=0) / np.where(sw > 1e-12, sw, np.nan)
            fw = np.where(np.isfinite(fw), fw, peak_gray)
            fused_weighted = np.where(signal_mask, fw, np.nan)
        else:
            fused_weighted = np.where(signal_mask, peak_gray, np.nan)

    r2_m = nanmap()
    conf = nanmap()
    if use_log:
        amp_eff = np.where(good, np.exp(vertex), np.nan)
        sig_eff = np.where(np.isfinite(sigma_m) & (sigma_m > 1e-9), sigma_m, np.nan)
        zc = z[:, None, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            fitted = base[None, :, :] + amp_eff[None, :, :] * np.exp(
                -((zc - mu[None, :, :]) ** 2) / (2.0 * sig_eff[None, :, :] ** 2)
            )
            ss_res = np.sum((s_arr - fitted) ** 2, axis=0)
            mean_s = np.mean(s_arr, axis=0)
            ss_tot = np.sum((s_arr - mean_s[None, :, :]) ** 2, axis=0)
            r2 = 1.0 - ss_res / np.where(ss_tot > 1e-12, ss_tot, np.nan)
        r2_m = np.where(good, r2, np.nan)
        conf = np.clip(np.where(np.isfinite(r2_m), r2_m, 0.0), 0.0, 1.0)
        conf = np.where(signal_mask, conf, np.nan)
    else:
        conf = np.where(signal_mask & np.isfinite(height), 0.6, np.nan)

    return {
        "height": height,
        "sigma": sigma_m,
        "r2": r2_m,
        "fused_peak": fused_peak,
        "fused_weighted": fused_weighted,
        "confidence": conf,
    }


def _spatial_spike_mask(height: np.ndarray, valid_mask: np.ndarray, k_sigma: float, max_cluster: int) -> np.ndarray:
    """Reject isolated small-cluster height spikes using OpenCV medianBlur + connected components."""
    finite = valid_mask & np.isfinite(height)
    if k_sigma <= 0 or max_cluster <= 0 or int(np.count_nonzero(finite)) < 9:
        return np.zeros_like(finite, dtype=bool)
    fillv = float(np.nanmedian(height[finite]))
    hf = np.where(finite, height, fillv).astype(np.float32)
    med = cv2.medianBlur(hf, 3).astype(np.float64)
    dev = np.abs(height - med)
    dv = dev[finite]
    mdev = float(np.nanmedian(dv))
    robust = 1.4826 * mdev if mdev > 1e-12 else float(np.nanstd(dv))
    if not np.isfinite(robust) or robust <= 1e-12:
        return np.zeros_like(finite, dtype=bool)
    outlier = finite & (dev > k_sigma * robust)
    if not np.any(outlier):
        return np.zeros_like(finite, dtype=bool)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(outlier.astype(np.uint8), connectivity=4)
    spike = np.zeros_like(outlier, dtype=bool)
    for comp in range(1, num):
        if int(stats[comp, cv2.CC_STAT_AREA]) <= max_cluster:
            spike |= (labels == comp)
    return spike


def _nearest_fill_2d(values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Exact Voronoi nearest-neighbor hole fill using OpenCV distanceTransformWithLabels."""
    out = values.copy()
    need = ~np.isfinite(out)
    src = valid_mask & np.isfinite(values)
    if not np.any(need) or not np.any(src):
        return out
    # distanceTransformWithLabels computes nearest zero pixel; so valid pixels = 0, missing = 1
    inv_mask = (~src).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(inv_mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    # Build lookup from 1-based pixel label to valid source value
    ys, xs = np.nonzero(src)
    src_labels = labels[ys, xs]
    lut = np.full(int(np.max(labels)) + 1, np.nan, dtype=np.float64)
    lut[src_labels] = values[ys, xs]
    out[need] = lut[labels[need]]
    return out


def build_height_map(
    paths: Sequence[str],
    parameters: ZStackParameters,
    *,
    cancel_event: Optional[threading.Event] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> HeightMapResult:
    """Build FOV height map, plane fit (Rx/Ry/PV/RMS), projection, and full-res optical texture."""
    if not paths:
        raise ValueError("未选择 Z-stack 图片。")
    _raise_if_cancelled(cancel_event)

    grid_px = max(1, int(parameters.grid_px))
    px_x = float(parameters.pixel_size_x_um)
    px_y = float(parameters.pixel_size_y_um)
    if px_x <= 0 or px_y <= 0:
        raise ValueError("像素尺寸必须大于 0。")

    first = read_gray(paths[0])
    h0, w0 = first.shape[:2]
    if parameters.roi is None:
        x0, y0, rw, rh = 0, 0, w0, h0
    else:
        clipped = parameters.roi.clipped((h0, w0))
        x0, y0, rw, rh = clipped.x, clipped.y, max(2, clipped.width), max(2, clipped.height)

    nx = max(2, int(math.ceil(rw / float(grid_px))))
    ny = max(2, int(math.ceil(rh / float(grid_px))))
    z_values = parameters.z_start_um + np.arange(len(paths), dtype=np.float64) * parameters.z_step_um
    curves = np.full((len(paths), ny, nx), np.nan, dtype=np.float32)

    # Always compute full-resolution ZEN MIP as high-res optical texture for Sensofar-style overlay
    mip_full_map: Optional[np.ndarray] = None
    for zi, path in enumerate(paths):
        _raise_if_cancelled(cancel_event)
        raw = read_gray(path)
        if raw.shape[:2] != (h0, w0):
            raise ValueError(f"图像尺寸不一致：{os.path.basename(path)} 为 {raw.shape[1]}×{raw.shape[0]}")
        crop = raw[y0 : y0 + rh, x0 : x0 + rw]
        if mip_full_map is None:
            mip_full_map = crop.astype(np.float32, copy=True)
        else:
            np.maximum(mip_full_map, crop, out=mip_full_map)
        score_img = _score_image_for_topography(crop, parameters.focus_source)
        small = cv2.resize(score_img, (nx, ny), interpolation=cv2.INTER_AREA)
        curves[zi, :, :] = small.astype(np.float32)
        if progress_callback and (zi % 2 == 0 or zi == len(paths) - 1):
            progress_callback(int(65 * (zi + 1) / max(len(paths), 1)), f"读取 Z-stack {zi + 1}/{len(paths)}")

    assert mip_full_map is not None
    polarity = "valley" if "谷" in parameters.z_refinement else "peak"
    use_gaussian = (parameters.projection_method == "Gaussian EDF") or ("高斯" in parameters.z_refinement)
    is_zen_mip = parameters.projection_method == "ZEN MIP"
    want_fused = (parameters.focus_source == "共聚焦强度") and (polarity == "peak")

    global_range = float(np.nanpercentile(curves, 99) - np.nanpercentile(curves, 1))
    signal_gate = max(global_range * TOPO_SIGNAL_REL, 1e-9)
    finite_curve = np.all(np.isfinite(curves), axis=0)
    curve_range = np.nanmax(curves, axis=0) - np.nanmin(curves, axis=0)
    compute_mask = finite_curve
    fusion_mask = finite_curve & (curve_range >= signal_gate)

    fit_r2_map = np.full((ny, nx), np.nan, dtype=np.float64)
    fused_weighted_map = np.full((ny, nx), np.nan, dtype=np.float64)

    _raise_if_cancelled(cancel_event)
    if parameters.z_refinement == "离散峰值" and parameters.projection_method != "Gaussian EDF":
        idx_map = np.argmin(curves, axis=0) if polarity == "valley" else np.argmax(curves, axis=0)
        peak_vals = np.take_along_axis(curves, idx_map[None, :, :], axis=0)[0].astype(np.float64)
        height = np.where(compute_mask, z_values[idx_map], np.nan)
        if want_fused:
            fused_weighted_map = np.where(fusion_mask, peak_vals, np.nan)
    else:
        out = _fit_height_maps_vectorized(
            curves, z_values, compute_mask,
            use_log=use_gaussian, polarity=polarity, want_fused=want_fused,
        )
        height = out["height"]
        fit_r2_map = out["r2"]
        if want_fused:
            fused_weighted_map = np.where(fusion_mask, out["fused_weighted"], np.nan)

    if progress_callback:
        progress_callback(82, "拟合基准平面与倾角...")

    x_edges = np.linspace(x0, x0 + rw, nx + 1)
    y_edges = np.linspace(y0, y0 + rh, ny + 1)
    x_centers_px = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers_px = 0.5 * (y_edges[:-1] + y_edges[1:])
    x_um = x_centers_px * px_x
    # V2.6.6 physical Y-up convention: origin at image bottom-left, Y increases upward.
    y_um = (float(h0) - y_centers_px) * px_y
    xx_um, yy_um = np.meshgrid(x_um, y_um)
    x_px_grid, y_px_grid = np.meshgrid(x_centers_px, y_centers_px)

    excluded_mask = np.zeros_like(height, dtype=bool)
    for ex in parameters.exclude_rois:
        clipped_ex = ex.clipped((h0, w0))
        excluded_mask |= (
            (x_px_grid >= clipped_ex.x)
            & (x_px_grid <= clipped_ex.x + clipped_ex.width)
            & (y_px_grid >= clipped_ex.y)
            & (y_px_grid <= clipped_ex.y + clipped_ex.height)
        )
    height[excluded_mask] = np.nan

    raw_valid = np.isfinite(height) & (~excluded_mask)
    r2_reject = np.zeros_like(raw_valid, dtype=bool)
    if parameters.r2_min > 0:
        r2_reject = raw_valid & np.isfinite(fit_r2_map) & (fit_r2_map < float(parameters.r2_min))
    spike_mask = _spatial_spike_mask(height, raw_valid & (~r2_reject), float(parameters.spike_sigma), int(parameters.spike_max_cluster))
    height[r2_reject | spike_mask] = np.nan

    def _validate_plane_mask(mask: np.ndarray) -> None:
        n_pts = int(np.count_nonzero(mask))
        if n_pts < 3:
            raise ValueError("有效高度点少于 3 个，无法拟合平面。")
        xs = xx_um[mask]
        ys = yy_um[mask]
        centered = np.column_stack([xs - float(np.mean(xs)), ys - float(np.mean(ys)), np.ones(n_pts)])
        if int(np.linalg.matrix_rank(centered)) < 3:
            raise ValueError("有效高度点共线，无法确定平面倾角。")

    base_mask = np.isfinite(height) & (~excluded_mask)
    _validate_plane_mask(base_mask)

    def _fit_plane(mask: np.ndarray) -> Tuple[float, float, float]:
        _validate_plane_mask(mask)
        n_pts = int(np.count_nonzero(mask))
        mat = np.column_stack([xx_um[mask], yy_um[mask], np.ones(n_pts)])
        coeff, *_ = np.linalg.lstsq(mat, height[mask], rcond=None)
        return float(coeff[0]), float(coeff[1]), float(coeff[2])

    inlier_mask = base_mask.copy()
    sigma_filter = max(0.0, float(parameters.residual_sigma))
    if sigma_filter > 0:
        for _ in range(8):
            _raise_if_cancelled(cancel_event)
            a_t, b_t, c_t = _fit_plane(inlier_mask)
            resid_t = height - (a_t * xx_um + b_t * yy_um + c_t)
            rv = resid_t[inlier_mask]
            med = float(np.nanmedian(rv))
            mad = float(np.nanmedian(np.abs(rv - med)))
            sig = 1.4826 * mad if mad > 1e-12 else float(np.nanstd(rv))
            if not np.isfinite(sig) or sig <= 1e-12:
                break
            nxt = base_mask & (np.abs(resid_t - med) <= sigma_filter * sig)
            _validate_plane_mask(nxt)
            if np.array_equal(nxt, inlier_mask):
                break
            inlier_mask = nxt

    a, b_slope, c0 = _fit_plane(inlier_mask)
    plane = a * xx_um + b_slope * yy_um + c0
    residual = height - plane
    residual_valid = residual[inlier_mask]
    height_valid = height[inlier_mask]

    # Projection image contract
    if is_zen_mip:
        projection = ProjectionResult(
            image=mip_full_map,
            kind="mip",
            label="最大强度投影 / ZEN MIP",
            formula="I_MIP(x,y) = max_z I(x,y,z)",
            full_resolution=True,
        )
        optical_image = mip_full_map
    elif parameters.projection_method == "Gaussian EDF" and np.any(np.isfinite(fused_weighted_map)):
        edf = fused_weighted_map.astype(np.float32, copy=True)
        mip_grid = np.nanmax(curves, axis=0)
        edf[~np.isfinite(edf)] = mip_grid[~np.isfinite(edf)]
        projection = ProjectionResult(
            image=edf,
            kind="gaussian_edf",
            label="高斯加权景深融合 / Gaussian EDF",
            formula="sum_z(w(z;mu,sigma)*I_z) / sum_z(w(z;mu,sigma))",
            full_resolution=(grid_px == 1),
        )
        optical_image = cv2.resize(edf, (rw, rh), interpolation=cv2.INTER_CUBIC) if edf.shape != (rh, rw) else edf
    else:
        projection = ProjectionResult(
            image=mip_full_map,
            kind="mip",
            label="峰层最大强度投影",
            formula="I_MIP(x,y) = max_z I(x,y,z)",
            full_resolution=True,
        )
        optical_image = mip_full_map

    height_filled = _nearest_fill_2d(height, base_mask)
    residual_filled = height_filled - plane

    rx_rad = math.atan(b_slope)
    ry_rad = -math.atan(a)
    valid_count = int(np.count_nonzero(inlier_mask))
    stats = {
        "valid_count": valid_count,
        "total_count": int(nx * ny),
        "valid_ratio": float(valid_count / max(1, nx * ny)),
        "z_min_um": float(np.nanmin(height_valid)),
        "z_max_um": float(np.nanmax(height_valid)),
        "z_mean_um": float(np.nanmean(height_valid)),
        "pv_raw_um": float(np.nanmax(height_valid) - np.nanmin(height_valid)),
        "pv_residual_um": float(np.nanmax(residual_valid) - np.nanmin(residual_valid)),
        "rms_residual_um": float(np.sqrt(np.nanmean(residual_valid ** 2))),
        "rx_deg": float(math.degrees(rx_rad)),
        "ry_deg": float(math.degrees(ry_rad)),
        "slope_x_dzdx": a,
        "slope_y_dzdy": b_slope,
        "plane_c_um": c0,
        "grid_px": grid_px,
        "roi": (int(x0), int(y0), int(rw), int(rh)),
        "projection_label": projection.label,
    }

    if progress_callback:
        progress_callback(100, "FOV 面型与高度叠加完成")

    return HeightMapResult(
        height_map=height,
        height_filled_map=height_filled,
        plane_map=plane,
        residual_map=residual_filled,
        x_um=x_um,
        y_um=y_um,
        statistics=stats,
        optical_image=optical_image,
        projection=projection,
        validity=Validity.VALID,
        raw={"residual_raw": residual, "inlier_mask": inlier_mask},
    )


def analyze_focus_layers(
    paths: Sequence[str],
    parameters: ZStackParameters,
    *,
    cancel_event: Optional[threading.Event] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> FocusAnalysisResult:
    """Compute per-layer confocal intensity or Laplacian clarity curve and locate focus Z."""
    if not paths:
        raise ValueError("Z-stack 为空。")
    rows = []
    signal_key = "mean_intensity" if parameters.focus_source == "共聚焦强度" else "laplacian_var"
    signal_label = "共聚焦亮度" if parameters.focus_source == "共聚焦强度" else "清晰度（Laplacian）"
    roi_tuple = parameters.roi.as_tuple() if parameters.roi is not None else None

    for index, path in enumerate(paths):
        _raise_if_cancelled(cancel_event)
        image = read_gray(path)
        if roi_tuple is not None:
            image = crop_roi(image, roi_tuple)
        if signal_key == "mean_intensity":
            val = float(np.mean(np.asarray(image, dtype=np.float64)))
        else:
            norm = normalize_to_255(image).astype(np.float32)
            den = cv2.GaussianBlur(norm, (3, 3), 0)
            val = float(cv2.Laplacian(den, cv2.CV_32F, ksize=3).var())
        rows.append({
            "index": index,
            "z_um": parameters.z_start_um + index * parameters.z_step_um,
            "filename": os.path.basename(str(path)),
            signal_key: val,
        })
        if progress_callback:
            progress_callback(int((index + 1) * 100 / len(paths)), f"逐层焦面 {index + 1}/{len(paths)}")

    z = np.asarray([row["z_um"] for row in rows], dtype=np.float64)
    values = np.asarray([row[signal_key] for row in rows], dtype=np.float64)
    polarity = "valley" if "谷" in parameters.z_refinement else "peak"
    peak_index = int(np.nanargmin(values) if polarity == "valley" else np.nanargmax(values))
    focus_z = float(z[peak_index])
    fitted_z = np.empty((0,), dtype=np.float64)
    fitted_values = np.empty((0,), dtype=np.float64)
    fit_method = "离散峰值层" if polarity == "peak" else "离散谷值层"
    r2 = float("nan")
    warning = ""

    if parameters.z_refinement == "抛物线":
        focus_z = parabolic_extremum_z(z, values, polarity)
        if 0 < peak_index < len(z) - 1:
            local_z = z[peak_index - 1 : peak_index + 2]
            local_y = values[peak_index - 1 : peak_index + 2]
            coeffs = np.polyfit(local_z, local_y, 2)
            fitted_z = np.linspace(float(local_z[0]), float(local_z[-1]), 120)
            fitted_values = np.polyval(coeffs, fitted_z)
            fit_method = "三点抛物线亚层定位"
        else:
            fit_method = "边界极值（退化为离散层）"
            warning = "极值位于 Z-stack 边界，无法三点插值。"
    elif "高斯" in parameters.z_refinement:
        fit = _fit_gaussian_1d(z, values, polarity=polarity)
        focus_z = float(fit["mu"])
        fit_method = str(fit["method"])
        r2 = float(fit["r2"])
        warning = str(fit["warning"])
        fitted_z = np.linspace(float(np.min(z)), float(np.max(z)), 200)
        fitted_values = gaussian_model(
            fitted_z, float(fit["baseline"]), float(fit["amplitude"]), focus_z, float(fit["sigma"])
        )

    best_layer = int(np.argmin(np.abs(z - focus_z)))
    return FocusAnalysisResult(
        rows=rows,
        z_values_um=z,
        signal_values=values,
        fitted_z_um=fitted_z,
        fitted_values=fitted_values,
        focus_z_um=focus_z,
        best_layer_index=best_layer,
        signal_key=signal_key,
        signal_label=signal_label,
        refinement=parameters.z_refinement,
        fit_method=fit_method,
        r2=r2,
        warning=warning,
    )


def detect_soma_center(
    image: np.ndarray,
    roi: ZStackRoi,
    *,
    soma_params=None,
    soma_config=None,
    soma_roi=None,
    pixel_size_x_um: float = 1.0,
    pixel_size_y_um: float = 1.0,
    roi_type: str = "Rectangle",
    inner_ratio: float = 0.60,
    cancel_event: Optional[threading.Event] = None,
) -> RobustCenterResult:
    """Detect mark center using SOMA's full native manual-ROI measurement engine."""
    from copy import deepcopy
    from ..measurement_service import describe_algorithm_path, detect_manual_roi
    from ..models import DetectionParams, ImageData, MeasurementConfig, Roi
    from .models import RobustCenterResult

    clipped = roi.clipped(image.shape[:2])
    gray = np.asarray(image, dtype=np.float32)
    finite = gray[np.isfinite(gray)]
    smin = float(np.min(finite)) if finite.size else 0.0
    smax = float(np.max(finite)) if finite.size else 0.0
    image_data = ImageData(
        path="zstack_slice",
        gray=gray,
        display_name="zstack_slice",
        source_dtype=str(image.dtype),
        source_min=smin,
        source_max=smax,
    )
    params = deepcopy(soma_params) if soma_params is not None else DetectionParams()
    if soma_config is not None:
        config = deepcopy(soma_config)
        config.pixel_size_x_um = float(pixel_size_x_um)
        config.pixel_size_y_um = float(pixel_size_y_um)
    else:
        config = MeasurementConfig(
            pixel_size_x_um=float(pixel_size_x_um),
            pixel_size_y_um=float(pixel_size_y_um),
        )
    effective_roi_type = str(roi_type or "")
    if effective_roi_type in {"", "Auto"}:
        effective_roi_type = {
            "EdgeCenter": "Robust Center",
            "RegionCenter": "Region Center",
            "Circle": "Circle",
            "CaliperCircle": "Caliper Circle",
            "Ellipse": "Ellipse",
            "Rectangle": "Rectangle",
        }.get(str(getattr(params, "fitting_mode", "EdgeCenter")), "Robust Center")
    if soma_roi is not None:
        active_roi = deepcopy(soma_roi).normalized()
        active_roi.x = float(clipped.x)
        active_roi.y = float(clipped.y)
        active_roi.w = float(clipped.width)
        active_roi.h = float(clipped.height)
        if effective_roi_type:
            active_roi.roi_type = effective_roi_type
    else:
        active_roi = Roi(
            x=float(clipped.x),
            y=float(clipped.y),
            w=float(clipped.width),
            h=float(clipped.height),
            roi_type=effective_roi_type,
            inner_ratio=float(inner_ratio),
        )
    cancelled = (lambda: cancel_event.is_set()) if cancel_event is not None else None
    try:
        det = detect_manual_roi("zstack", "upper", image_data, active_roi, params, config, cancelled=cancelled)
    except Exception as exc:
        return RobustCenterResult(
            center_x_px=float("nan"),
            center_y_px=float("nan"),
            boundary_points_xy=np.empty((0, 2), dtype=np.float64),
            inlier_mask=np.empty((0,), dtype=bool),
            edge_count=0,
            inlier_ratio=0.0,
            center_shift_px=0.0,
            contrast=0.0,
            stability_score=0.0,
            polarity=str(getattr(params, "polarity", "Auto")),
            algorithm_path="SOMA 主控检测失败",
            validity=Validity.INVALID,
            warning=str(exc),
        )

    inliers = np.asarray(det.edge_points, dtype=np.float64).reshape(-1, 2) if det.edge_points else np.empty((0, 2), dtype=np.float64)
    outliers = np.asarray(det.rejected_points, dtype=np.float64).reshape(-1, 2) if det.rejected_points else np.empty((0, 2), dtype=np.float64)
    if len(inliers) and len(outliers):
        pts = np.vstack([inliers, outliers])
        mask = np.concatenate([np.ones(len(inliers), dtype=bool), np.zeros(len(outliers), dtype=bool)])
    elif len(inliers):
        pts = inliers
        mask = np.ones(len(inliers), dtype=bool)
    else:
        pts = outliers
        mask = np.zeros(len(outliers), dtype=bool)

    total_pts = len(pts)
    inlier_ratio = float(len(inliers) / total_pts) if total_pts > 0 else 1.0
    valid = math.isfinite(det.center_x_px) and math.isfinite(det.center_y_px)
    return RobustCenterResult(
        center_x_px=float(det.center_x_px),
        center_y_px=float(det.center_y_px),
        boundary_points_xy=pts,
        inlier_mask=mask,
        edge_count=int(det.edge_point_count),
        inlier_ratio=inlier_ratio,
        center_shift_px=float(det.residual_px) if math.isfinite(det.residual_px) else 0.0,
        contrast=0.0,
        stability_score=float(det.confidence),
        polarity=str(getattr(params, "polarity", "Auto")),
        algorithm_path=describe_algorithm_path(det, "Manual"),
        validity=Validity.VALID if valid else Validity.INVALID,
        warning=str(det.warning or ""),
        diagnostics={
            "fitting_mode": det.fitting_mode,
            "residual_px": float(det.residual_px),
            "residual_um": float(det.residual_um),
            "diameter_um": float(det.diameter_um),
            "confidence": float(det.confidence),
        },
    )


def analyze_center_drift(
    paths: Sequence[str],
    parameters: ZStackParameters,
    *,
    soma_params=None,
    soma_config=None,
    soma_roi=None,
    roi_type: str = "Rectangle",
    inner_ratio: float = 0.60,
    cancel_event: Optional[threading.Event] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> List[dict]:
    """Track subpixel center drift (dx, dy, dr) across Z layers using SOMA's native detection engine."""
    if parameters.roi is None:
        raise ValueError("逐层中心漂移需要有效 ROI（请在图像上框选主目标或复用主页面 ROI）。")
    rows: List[dict] = []
    for index, path in enumerate(paths):
        _raise_if_cancelled(cancel_event)
        z_um = parameters.z_start_um + index * parameters.z_step_um
        try:
            res = detect_soma_center(
                read_gray(path),
                parameters.roi,
                soma_params=soma_params,
                soma_config=soma_config,
                soma_roi=soma_roi,
                pixel_size_x_um=parameters.pixel_size_x_um,
                pixel_size_y_um=parameters.pixel_size_y_um,
                roi_type=roi_type,
                inner_ratio=inner_ratio,
                cancel_event=cancel_event,
            )
            rows.append({
                "index": index,
                "z_um": z_um,
                "x_px": res.center_x_px,
                "y_px": res.center_y_px,
                "valid": res.validity is Validity.VALID,
                "stability": res.stability_score,
                "edge_count": res.edge_count,
                "fitting_mode": res.diagnostics.get("fitting_mode", ""),
                "diameter_um": res.diagnostics.get("diameter_um", float("nan")),
                "residual_um": res.diagnostics.get("residual_um", float("nan")),
                "warning": res.warning,
            })
        except AnalysisCancelled:
            raise
        except Exception as exc:
            rows.append({
                "index": index,
                "z_um": z_um,
                "x_px": float("nan"),
                "y_px": float("nan"),
                "valid": False,
                "stability": 0.0,
                "edge_count": 0,
                "fitting_mode": "",
                "diameter_um": float("nan"),
                "residual_um": float("nan"),
                "warning": str(exc),
            })
        if progress_callback:
            progress_callback(int((index + 1) * 100 / len(paths)), f"SOMA 逐层中心检测 {index + 1}/{len(paths)}")

    valid_rows = [r for r in rows if r["valid"]]
    if len(valid_rows) < 2:
        raise ValueError("有效中心层数不足 2 层，无法计算逐层漂移（可尝试切换 SOMA 拟合算法或调整 ROI）。")
    x0, y0 = float(valid_rows[0]["x_px"]), float(valid_rows[0]["y_px"])
    px_x = float(parameters.pixel_size_x_um)
    px_y = float(parameters.pixel_size_y_um)
    for r in rows:
        if r["valid"]:
            dx_px = float(r["x_px"]) - x0
            dy_px = float(r["y_px"]) - y0
            r["dx_px"] = dx_px
            r["dy_px"] = dy_px
            r["dr_px"] = float(math.hypot(dx_px, dy_px))
            r["dx_um"] = dx_px * px_x
            r["dy_um"] = -dy_px * px_y
            r["dr_um"] = float(math.hypot(r["dx_um"], r["dy_um"]))
        else:
            r["dx_px"] = r["dy_px"] = r["dr_px"] = float("nan")
            r["dx_um"] = r["dy_um"] = r["dr_um"] = float("nan")
    return rows
