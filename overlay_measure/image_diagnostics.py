"""Non-destructive ImageJ-inspired grayscale diagnostics for raw imported images.

All histogram statistics, line profiles, gradients and pixel readouts operate on
the raw 2D grayscale array (never on display-enhanced or LUT-mapped pixels).
Display stretching (Brightness & Contrast), pseudo-color LUTs and saturation
overlays affect preview rendering only.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .models import ImageData, Roi
from .parameter_comparison import ROI_LABELS, roi_label


LUT_OPTIONS: Tuple[Tuple[str, str], ...] = (
    ("gray", "原始灰度 (Gray)"),
    ("turbo", "Turbo 伪彩"),
    ("hot", "Hot 热力"),
)

HISTOGRAM_BIN_OPTIONS: Tuple[int, ...] = (32, 64, 128, 256)

_INTEGER_DTYPE_LIMITS = {
    "uint8": (0.0, 255.0),
    "uint16": (0.0, 65535.0),
    "int16": (-32768.0, 32767.0),
    "uint32": (0.0, 4294967295.0),
    "int32": (-2147483648.0, 2147483647.0),
}


@dataclass(frozen=True)
class HistogramRoiChoice:
    key: str
    label: str
    mask_tag: str
    roi: Optional[Roi]
    mark_id: str = ""
    layer: str = ""
    roi_id: str = ""


@dataclass(frozen=True)
class DiagnosticSource:
    mark_id: str
    layer: str
    layer_label: str
    image: ImageData
    rois: Tuple[HistogramRoiChoice, ...]
    pixel_size_x_um: float
    pixel_size_y_um: float
    selected_roi_key: str = "full"


@dataclass(frozen=True)
class HistogramResult:
    roi_label: str
    mask_tag: str
    count: int
    mean: float
    std: float
    median: float
    mode_center: float
    mode_count: int
    minimum: float
    maximum: float
    pv: float
    p1: float
    p5: float
    p95: float
    p99: float
    under_count: int
    over_count: int
    under_pct: float
    over_pct: float
    low_limit: float
    high_limit: float
    has_saturation_limits: bool
    range_min: float
    range_max: float
    bins: int
    bin_edges: np.ndarray
    counts: np.ndarray
    cdf: np.ndarray


@dataclass(frozen=True)
class LineProfileResult:
    start_px: Tuple[float, float]
    end_px: Tuple[float, float]
    line_width_px: int
    length_px: float
    length_um: float
    distances_um: np.ndarray
    values: np.ndarray
    abs_gradient_dn_per_um: np.ndarray
    minimum: float
    maximum: float
    mean: float
    pv: float
    max_gradient: float
    peak_distance_um: float
    peak_index: int
    valid: bool = True


@dataclass(frozen=True)
class PixelInspection:
    x_px: int
    y_px: int
    x_um: float
    y_um: float
    raw_dn: float
    mean_3x3: float


def bit_depth_limits(image: ImageData) -> Tuple[float, float, bool]:
    """Return (low_limit, high_limit, has_bounded_bit_depth) for raw gray data."""
    dtype_name = str(getattr(image, "source_dtype", "") or "").strip().lower()
    if dtype_name in _INTEGER_DTYPE_LIMITS:
        lo, hi = _INTEGER_DTYPE_LIMITS[dtype_name]
        return lo, hi, True

    gray = np.asarray(image.gray, dtype=np.float64)
    finite = gray[np.isfinite(gray)]
    if finite.size == 0:
        return 0.0, 255.0, False
    lo = float(np.min(finite))
    hi = float(np.max(finite))
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi, False


def describe_roi_mask(roi: Optional[Roi], image_shape: Tuple[int, int]) -> str:
    height, width = int(image_shape[0]), int(image_shape[1])
    if roi is None:
        return f"全图 {width}×{height} 像素"
    r = roi.normalized()
    if r.roi_type in {"Annulus", "Caliper Circle"}:
        return f"真实圆环掩膜 (R {r.inner_radius():.1f}–{r.outer_radius():.1f} px)"
    if r.roi_type == "Circle":
        return f"真实圆形掩膜 (R ≤ {r.outer_radius():.1f} px)"
    if r.roi_type == "Ellipse":
        return f"真实椭圆掩膜 ({r.w:.0f}×{r.h:.0f} px)"
    if r.roi_type == "Rectangular Ring":
        return f"真实矩形环掩膜 ({r.w:.0f}×{r.h:.0f} px)"
    if r.roi_type == "Approximate Line":
        return f"近似直线区域 ({r.w:.0f}×{r.h:.0f} px)"
    return f"矩形掩膜 ({r.w:.0f}×{r.h:.0f} px)"


def roi_pixel_mask(shape: Tuple[int, int], roi: Optional[Roi]) -> Tuple[Tuple[int, int, int, int], np.ndarray]:
    """Return ((x0, y0, x1, y1), mask_2d) using the exact geometry of Roi."""
    height, width = int(shape[0]), int(shape[1])
    if height <= 0 or width <= 0:
        return (0, 0, 0, 0), np.zeros((0, 0), dtype=bool)
    if roi is None:
        return (0, 0, width, height), np.ones((height, width), dtype=bool)

    r = roi.normalized()
    x0, y0, x1, y1 = r.to_int_bounds((height, width))
    h = max(0, y1 - y0)
    w = max(0, x1 - x0)
    if h == 0 or w == 0:
        return (x0, y0, x1, y1), np.zeros((0, 0), dtype=bool)

    xs = np.arange(x0, x1, dtype=np.float64)
    ys = np.arange(y0, y1, dtype=np.float64)

    if r.roi_type in {"Rectangle", "Robust Center", "Region Center"} or r.roi_type not in {
        "Circle", "Annulus", "Caliper Circle", "Ellipse", "Rectangular Ring", "Approximate Line",
    }:
        mask_x = (xs >= r.x) & (xs <= r.x + r.w)
        mask_y = (ys >= r.y) & (ys <= r.y + r.h)
        return (x0, y0, x1, y1), np.outer(mask_y, mask_x)

    if r.roi_type in {"Circle", "Annulus", "Caliper Circle"}:
        cx, cy = r.center()
        dx = xs[None, :] - cx
        dy = ys[:, None] - cy
        radius = np.hypot(dx, dy)
        outer = r.outer_radius()
        if r.roi_type == "Circle":
            return (x0, y0, x1, y1), radius <= outer
        return (x0, y0, x1, y1), (radius >= r.inner_radius()) & (radius <= outer)

    xx, yy = np.meshgrid(xs, ys)
    pts = np.column_stack((xx.ravel(), yy.ravel()))
    mask = r.contains_points(pts).reshape(h, w)
    return (x0, y0, x1, y1), mask


def extract_roi_pixels(image: ImageData, roi: Optional[Roi] = None) -> np.ndarray:
    """Extract 1D float64 array of finite raw gray values inside the ROI mask."""
    gray = np.asarray(image.gray, dtype=np.float64)
    if gray.ndim != 2 or gray.size == 0:
        return np.empty((0,), dtype=np.float64)
    (x0, y0, x1, y1), mask = roi_pixel_mask(gray.shape, roi)
    if mask.size == 0:
        return np.empty((0,), dtype=np.float64)
    patch = gray[y0:y1, x0:x1]
    values = patch[mask]
    return values[np.isfinite(values)]


def compute_roi_histogram(
    image: ImageData,
    roi: Optional[Roi] = None,
    *,
    bins: int = 128,
    full_range: bool = False,
    roi_label: str = "整图（Full Image）",
    mask_tag: Optional[str] = None,
) -> HistogramResult:
    """Compute ImageJ-style raw grayscale histogram and statistics for an ROI."""
    gray = np.asarray(image.gray)
    resolved_tag = mask_tag if mask_tag is not None else describe_roi_mask(roi, gray.shape[:2])
    bins = int(np.clip(int(bins), 2, 4096))
    low_limit, high_limit, has_sat = bit_depth_limits(image)
    pixels = extract_roi_pixels(image, roi)
    count = int(pixels.size)

    if count == 0:
        rmin, rmax = (low_limit, high_limit) if high_limit > low_limit else (0.0, 255.0)
        edges = np.linspace(rmin, rmax, bins + 1, dtype=np.float64)
        return HistogramResult(
            roi_label=roi_label,
            mask_tag=resolved_tag,
            count=0,
            mean=0.0,
            std=0.0,
            median=0.0,
            mode_center=0.0,
            mode_count=0,
            minimum=0.0,
            maximum=0.0,
            pv=0.0,
            p1=0.0,
            p5=0.0,
            p95=0.0,
            p99=0.0,
            under_count=0,
            over_count=0,
            under_pct=0.0,
            over_pct=0.0,
            low_limit=low_limit,
            high_limit=high_limit,
            has_saturation_limits=has_sat,
            range_min=rmin,
            range_max=rmax,
            bins=bins,
            bin_edges=edges,
            counts=np.zeros((bins,), dtype=np.int64),
            cdf=np.zeros((bins,), dtype=np.float64),
        )

    minimum = float(np.min(pixels))
    maximum = float(np.max(pixels))
    mean = float(np.mean(pixels))
    std = float(np.std(pixels, ddof=1)) if count > 1 else 0.0
    p1, p5, median, p95, p99 = [float(v) for v in np.percentile(pixels, [1, 5, 50, 95, 99])]

    if has_sat:
        under_count = int(np.count_nonzero(pixels <= low_limit))
        over_count = int(np.count_nonzero(pixels >= high_limit))
    else:
        under_count = 0
        over_count = 0

    if full_range:
        range_min, range_max = float(low_limit), float(high_limit)
        if range_max <= range_min:
            range_max = range_min + 1.0
    else:
        range_min, range_max = minimum, maximum
        if range_max <= range_min:
            range_min -= 0.5
            range_max += 0.5

    counts, bin_edges = np.histogram(pixels, bins=bins, range=(range_min, range_max))
    counts = counts.astype(np.int64, copy=False)
    cdf = np.cumsum(counts, dtype=np.float64) / float(count)

    mode_idx = int(np.argmax(counts))
    mode_count = int(counts[mode_idx])
    mode_center = 0.5 * float(bin_edges[mode_idx] + bin_edges[mode_idx + 1])

    return HistogramResult(
        roi_label=roi_label,
        mask_tag=resolved_tag,
        count=count,
        mean=mean,
        std=std,
        median=median,
        mode_center=mode_center,
        mode_count=mode_count,
        minimum=minimum,
        maximum=maximum,
        pv=float(maximum - minimum),
        p1=p1,
        p5=p5,
        p95=p95,
        p99=p99,
        under_count=under_count,
        over_count=over_count,
        under_pct=100.0 * float(under_count) / float(count),
        over_pct=100.0 * float(over_count) / float(count),
        low_limit=low_limit,
        high_limit=high_limit,
        has_saturation_limits=has_sat,
        range_min=range_min,
        range_max=range_max,
        bins=bins,
        bin_edges=bin_edges,
        counts=counts,
        cdf=cdf,
    )


def _bilinear_sample_2d(gray: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    cx = np.clip(xs, 0.0, float(w - 1))
    cy = np.clip(ys, 0.0, float(h - 1))
    x0 = np.floor(cx).astype(np.int64)
    y0 = np.floor(cy).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = cx - x0
    fy = cy - y0
    w00 = (1.0 - fx) * (1.0 - fy)
    w01 = fx * (1.0 - fy)
    w10 = (1.0 - fx) * fy
    w11 = fx * fy
    return (
        np.where(w00 > 0.0, w00 * gray[y0, x0], 0.0)
        + np.where(w01 > 0.0, w01 * gray[y0, x1], 0.0)
        + np.where(w10 > 0.0, w10 * gray[y1, x0], 0.0)
        + np.where(w11 > 0.0, w11 * gray[y1, x1], 0.0)
    )


def compute_line_profile(
    image: ImageData,
    start_px: Tuple[float, float],
    end_px: Tuple[float, float],
    *,
    pixel_size_x_um: float = 1.0,
    pixel_size_y_um: float = 1.0,
    line_width_px: int = 1,
) -> Optional[LineProfileResult]:
    """Sample a raw grayscale line profile with optional perpendicular width averaging."""
    gray = np.asarray(image.gray, dtype=np.float64)
    if gray.ndim != 2 or gray.size == 0:
        return None
    x1, y1 = float(start_px[0]), float(start_px[1])
    x2, y2 = float(end_px[0]), float(end_px[1])
    dx = x2 - x1
    dy = y2 - y1
    length_px = float(np.hypot(dx, dy))
    if length_px < 1.0:
        return None

    width = max(1, int(line_width_px))
    samples = max(2, int(np.ceil(length_px)) + 1)
    xs = np.linspace(x1, x2, samples, dtype=np.float64)
    ys = np.linspace(y1, y2, samples, dtype=np.float64)

    if width == 1:
        values = _bilinear_sample_2d(gray, xs, ys)
    else:
        nx = -dy / length_px
        ny = dx / length_px
        offsets = np.arange(width, dtype=np.float64) - 0.5 * float(width - 1)
        grid_x = xs[:, None] + nx * offsets[None, :]
        grid_y = ys[:, None] + ny * offsets[None, :]
        sampled = _bilinear_sample_2d(gray, grid_x, grid_y)
        finite_counts = np.sum(np.isfinite(sampled), axis=1)
        values = np.full(samples, np.nan, dtype=np.float64)
        valid_rows = finite_counts > 0
        if np.any(valid_rows):
            values[valid_rows] = np.nanmean(sampled[valid_rows], axis=1)

    length_um = float(np.hypot(dx * float(pixel_size_x_um), dy * float(pixel_size_y_um)))
    distances_um = np.linspace(0.0, length_um, samples, dtype=np.float64)

    if samples >= 2 and length_um > 1e-12:
        grads = np.abs(np.gradient(values, distances_um))
    else:
        grads = np.zeros_like(values)

    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return LineProfileResult(
            start_px=(x1, y1),
            end_px=(x2, y2),
            line_width_px=width,
            length_px=length_px,
            length_um=length_um,
            distances_um=distances_um,
            values=values,
            abs_gradient_dn_per_um=grads,
            minimum=float("nan"),
            maximum=float("nan"),
            mean=float("nan"),
            pv=float("nan"),
            max_gradient=float("nan"),
            peak_distance_um=float("nan"),
            peak_index=-1,
            valid=False,
        )

    finite_grad_mask = np.isfinite(grads)
    if np.any(finite_grad_mask):
        peak_index = int(np.nanargmax(grads))
        max_gradient = float(np.nanmax(grads))
        peak_distance_um = float(distances_um[peak_index])
    else:
        peak_index = -1
        max_gradient = 0.0
        peak_distance_um = 0.0

    return LineProfileResult(
        start_px=(x1, y1),
        end_px=(x2, y2),
        line_width_px=width,
        length_px=length_px,
        length_um=length_um,
        distances_um=distances_um,
        values=values,
        abs_gradient_dn_per_um=grads,
        minimum=float(np.min(finite_values)),
        maximum=float(np.max(finite_values)),
        mean=float(np.mean(finite_values)),
        pv=float(np.ptp(finite_values)),
        max_gradient=max_gradient,
        peak_distance_um=peak_distance_um,
        peak_index=peak_index,
        valid=True,
    )


def inspect_pixel(
    image: ImageData,
    x_px: float,
    y_px: float,
    *,
    pixel_size_x_um: float = 1.0,
    pixel_size_y_um: float = 1.0,
) -> Optional[PixelInspection]:
    """Inspect a raw pixel and its 3x3 neighborhood using V2.6.6 Y-up physical coordinates."""
    gray = np.asarray(image.gray, dtype=np.float64)
    if gray.ndim != 2 or gray.size == 0:
        return None
    h, w = gray.shape
    ix = int(np.clip(round(float(x_px)), 0, w - 1))
    iy = int(np.clip(round(float(y_px)), 0, h - 1))
    x0, x1 = max(0, ix - 1), min(w, ix + 2)
    y0, y1 = max(0, iy - 1), min(h, iy + 2)
    patch = gray[y0:y1, x0:x1]
    finite = patch[np.isfinite(patch)]
    raw_dn = float(gray[iy, ix]) if np.isfinite(gray[iy, ix]) else 0.0
    mean_3x3 = float(np.mean(finite)) if finite.size else raw_dn
    return PixelInspection(
        x_px=ix,
        y_px=iy,
        x_um=float(ix) * float(pixel_size_x_um),
        y_um=(float(h) - float(iy)) * float(pixel_size_y_um),
        raw_dn=raw_dn,
        mean_3x3=mean_3x3,
    )


def render_preview_rgb(
    image: ImageData,
    *,
    bc_min: float,
    bc_max: float,
    lut: str = "gray",
    highlight_saturation: bool = True,
    mask_bounds: Optional[Tuple[int, int, int, int]] = None,
    mask_2d: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render a non-destructive uint8 RGB preview with B&C stretch, LUT and ROI mask tint."""
    gray = np.asarray(image.gray, dtype=np.float32)
    if gray.ndim != 2 or gray.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)

    span = max(1e-6, float(bc_max) - float(bc_min))
    norm = np.clip((gray - float(bc_min)) * (255.0 / span), 0.0, 255.0).astype(np.uint8)

    if lut == "turbo":
        bgr = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif lut == "hot":
        bgr = cv2.applyColorMap(norm, cv2.COLORMAP_HOT)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        rgb = np.repeat(norm[:, :, None], 3, axis=2)

    low_limit, high_limit, has_sat = bit_depth_limits(image)
    if highlight_saturation and has_sat:
        over = gray >= high_limit
        under = gray <= low_limit
        if np.any(over):
            rgb[over] = (244, 63, 94)
        if np.any(under):
            rgb[under] = (59, 130, 246)

    if mask_bounds is not None and mask_2d is not None and mask_2d.size > 0:
        x0, y0, x1, y1 = mask_bounds
        patch = rgb[y0:y1, x0:x1]
        if patch.shape[:2] == mask_2d.shape:
            selected = patch[mask_2d].astype(np.float32)
            tinted = np.clip(selected * 0.78 + np.array([34.0, 211.0, 238.0], dtype=np.float32) * 0.22, 0.0, 255.0)
            patch[mask_2d] = tinted.astype(np.uint8)

    return np.ascontiguousarray(rgb)


def default_profile_segment(
    image_shape: Tuple[int, int],
    roi: Optional[Roi] = None,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Build a sensible initial cross-section line through the ROI or image center."""
    h, w = int(image_shape[0]), int(image_shape[1])
    if roi is not None:
        r = roi.normalized()
        cx, cy = r.center()
        half = max(6.0, 0.65 * max(r.w, r.h))
        x0 = float(np.clip(cx - half, 0.0, max(0.0, w - 1.0)))
        x1 = float(np.clip(cx + half, 0.0, max(0.0, w - 1.0)))
        y = float(np.clip(cy, 0.0, max(0.0, h - 1.0)))
        if abs(x1 - x0) >= 2.0:
            return (x0, y), (x1, y)
    y = float(h) * 0.5
    return (float(w) * 0.18, y), (float(w) * 0.82, y)


def histogram_summary_text(result: HistogramResult) -> str:
    return "\n".join([
        f"ROI={result.roi_label}",
        f"Mask={result.mask_tag}",
        f"Count={result.count}",
        f"Mean={result.mean:.4f}",
        f"StdDev={result.std:.4f}",
        f"Median={result.median:.4f}",
        f"Mode={result.mode_center:.4f} (count={result.mode_count})",
        f"Min={result.minimum:.4f}",
        f"Max={result.maximum:.4f}",
        f"PV={result.pv:.4f}",
        f"P1={result.p1:.4f}",
        f"P5={result.p5:.4f}",
        f"P95={result.p95:.4f}",
        f"P99={result.p99:.4f}",
        f"UnderPct={result.under_pct:.3f}%",
        f"OverPct={result.over_pct:.3f}%",
    ])


def histogram_to_csv(result: HistogramResult) -> str:
    lines = ["bin_index,gray_low,gray_high,count,ratio,cdf"]
    denom = float(max(1, result.count))
    for i in range(result.bins):
        lo = float(result.bin_edges[i])
        hi = float(result.bin_edges[i + 1])
        cnt = int(result.counts[i])
        lines.append(f"{i},{lo:.6f},{hi:.6f},{cnt},{cnt / denom:.6f},{float(result.cdf[i]):.6f}")
    return "\n".join(lines) + "\n"


def profile_summary_text(result: LineProfileResult) -> str:
    return "\n".join([
        f"StartPx=({result.start_px[0]:.2f}, {result.start_px[1]:.2f})",
        f"EndPx=({result.end_px[0]:.2f}, {result.end_px[1]:.2f})",
        f"LineWidthPx={result.line_width_px}",
        f"LengthUm={result.length_um:.4f}",
        f"Min={result.minimum:.4f}",
        f"Max={result.maximum:.4f}",
        f"Mean={result.mean:.4f}",
        f"PV={result.pv:.4f}",
        f"MaxGrad_DN_per_um={result.max_gradient:.4f}",
        f"PeakPos_um={result.peak_distance_um:.4f}",
    ])


def profile_to_csv(result: LineProfileResult) -> str:
    lines = ["distance_um,gray_dn,abs_gradient_dn_per_um"]
    for dist, val, grad in zip(result.distances_um, result.values, result.abs_gradient_dn_per_um):
        lines.append(f"{float(dist):.6f},{float(val):.6f},{float(grad):.6f}")
    return "\n".join(lines) + "\n"


def collect_diagnostic_sources(main) -> List[DiagnosticSource]:
    """Snapshot available raw images and manual ROIs from the active mark without mutating state."""
    mark_id = main._current_mark_id() if hasattr(main, "_current_mark_id") else "Mark1"
    mark = getattr(main, "marks", {}).get(mark_id)
    mode = main._current_mode() if hasattr(main, "_current_mode") else getattr(getattr(main, "config", None), "mode", "Single Image")
    config = getattr(main, "config", None)
    px_x = float(getattr(config, "pixel_size_x_um", 1.0) or 1.0)
    px_y = float(getattr(config, "pixel_size_y_um", 1.0) or 1.0)
    active_roi_id = str(getattr(main, "active_roi_id", "") or "")
    active_layer = main._current_layer() if hasattr(main, "_current_layer") else "upper"

    def _freeze_image(img: ImageData) -> ImageData:
        arr = np.asarray(img.gray).copy()
        arr.setflags(write=False)
        return replace(img, gray=arr)

    def _layer_rois(layers: Tuple[str, ...], img_shape: Tuple[int, int]) -> Tuple[List[HistogramRoiChoice], str]:
        choices: List[HistogramRoiChoice] = []
        selected = ""
        include_layer_prefix = len(layers) > 1
        layer_names = {"upper": "上层", "lower": "下层"}
        if mark is not None:
            for lyr in layers:
                for idx, entry in enumerate(mark.roi_entries(lyr), 1):
                    if entry.roi.roi_type not in ROI_LABELS:
                        continue
                    prefix = f"{layer_names.get(lyr, lyr)} · " if include_layer_prefix else ""
                    key = f"{lyr}:{entry.roi_id}"
                    label = f"{mark_id} · {prefix}ROI {idx} · {roi_label(entry.roi.roi_type)}"
                    choices.append(
                        HistogramRoiChoice(
                            key=key,
                            label=label,
                            mask_tag=describe_roi_mask(entry.roi, img_shape),
                            roi=replace(entry.roi),
                            mark_id=mark_id,
                            layer=lyr,
                            roi_id=entry.roi_id,
                        )
                    )
                    if entry.roi_id == active_roi_id and (lyr == active_layer or include_layer_prefix):
                        selected = key
        choices.append(
            HistogramRoiChoice(
                key="full",
                label="整图（Full Image）",
                mask_tag=describe_roi_mask(None, img_shape),
                roi=None,
                mark_id=mark_id,
                layer=layers[0],
            )
        )
        if not selected:
            selected = choices[0].key if choices else "full"
        return choices, selected

    sources: List[DiagnosticSource] = []
    if mode == "Single Image":
        img = main.upper_canvas.image if hasattr(main, "upper_canvas") else None
        if img is None and hasattr(main, "_image_for_layer"):
            img = main._image_for_layer("upper", mark_id)
        if img is not None:
            frozen = _freeze_image(img)
            choices, selected = _layer_rois(("upper", "lower"), frozen.gray.shape[:2])
            sources.append(
                DiagnosticSource(
                    mark_id=mark_id,
                    layer="upper",
                    layer_label="当前图像（单图模式）",
                    image=frozen,
                    rois=tuple(choices),
                    pixel_size_x_um=px_x,
                    pixel_size_y_um=px_y,
                    selected_roi_key=selected,
                )
            )
    else:
        for lyr, title, canvas_attr in (
            ("upper", "上层图像", "upper_canvas"),
            ("lower", "下层图像", "lower_canvas"),
        ):
            canvas = getattr(main, canvas_attr, None)
            img = canvas.image if canvas is not None else None
            if img is None and hasattr(main, "_image_for_layer"):
                img = main._image_for_layer(lyr, mark_id)
            if img is not None:
                frozen = _freeze_image(img)
                choices, selected = _layer_rois((lyr,), frozen.gray.shape[:2])
                sources.append(
                    DiagnosticSource(
                        mark_id=mark_id,
                        layer=lyr,
                        layer_label=title,
                        image=frozen,
                        rois=tuple(choices),
                        pixel_size_x_um=px_x,
                        pixel_size_y_um=px_y,
                        selected_roi_key=selected,
                    )
                )
    return sources
