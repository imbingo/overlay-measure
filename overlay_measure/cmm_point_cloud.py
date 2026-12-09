from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from .circle_ellipse_fitter import (
    fit_circle_least_squares,
    fit_circle_ransac,
    fit_edge_center,
    fit_ellipse,
    fit_rectangle,
)
from .models import DetectionParams, DetectionResult, ImageData, MeasurementConfig, Roi


@dataclass
class CmmPointCloud:
    """2D/3D CMM coordinate point cloud attached to an ImageData canvas."""

    raw_points_xy: np.ndarray  # (N, 2) float64 in source file units
    raw_points_z: Optional[np.ndarray]  # (N,) float64 in source file units, if 3D
    detected_unit: str  # auto-detected unit from header ("mm" or "um")
    source_unit: str  # active unit ("mm" or "um")
    points_xy_um: np.ndarray  # (N, 2) float64 in physical um (X right, Y up)
    points_z_um: Optional[np.ndarray]  # (N,) float64 in um, if 3D
    origin_x_um: float  # canvas left edge (x_px = 0) in um
    origin_y_um: float  # canvas bottom edge (y_px = canvas_height) in um
    scale_um_per_px: float
    canvas_width: int
    canvas_height: int
    ransac_threshold_um: float = 4.0

    def apply_unit_mode(self, unit_mode: str) -> str:
        """Switch active unit ('Auto' / 'mm' / 'um') while keeping canvas pixel layout identical."""
        target = self.detected_unit if unit_mode == "Auto" else ("um" if unit_mode == "um" else "mm")
        if target == self.source_unit:
            return self.source_unit
        old_factor = 1000.0 if self.source_unit == "mm" else 1.0
        new_factor = 1000.0 if target == "mm" else 1.0
        ratio = new_factor / old_factor
        self.source_unit = target
        self.points_xy_um = self.raw_points_xy * new_factor
        self.points_z_um = (self.raw_points_z * new_factor) if self.raw_points_z is not None else None
        self.origin_x_um *= ratio
        self.origin_y_um *= ratio
        self.scale_um_per_px *= ratio
        return self.source_unit

    def xy_um_to_px(self, xy_um: np.ndarray) -> np.ndarray:
        arr = np.asarray(xy_um, dtype=np.float64)
        if arr.ndim == 1:
            x_px = (arr[0] - self.origin_x_um) / self.scale_um_per_px
            y_px = float(self.canvas_height) - (arr[1] - self.origin_y_um) / self.scale_um_per_px
            return np.array([x_px, y_px], dtype=np.float64)
        x_px = (arr[:, 0] - self.origin_x_um) / self.scale_um_per_px
        y_px = float(self.canvas_height) - (arr[:, 1] - self.origin_y_um) / self.scale_um_per_px
        return np.column_stack([x_px, y_px])

    def xy_px_to_um(self, xy_px: np.ndarray) -> np.ndarray:
        arr = np.asarray(xy_px, dtype=np.float64)
        if arr.ndim == 1:
            x_um = self.origin_x_um + arr[0] * self.scale_um_per_px
            y_um = self.origin_y_um + (float(self.canvas_height) - arr[1]) * self.scale_um_per_px
            return np.array([x_um, y_um], dtype=np.float64)
        x_um = self.origin_x_um + arr[:, 0] * self.scale_um_per_px
        y_um = self.origin_y_um + (float(self.canvas_height) - arr[:, 1]) * self.scale_um_per_px
        return np.column_stack([x_um, y_um])


def rescale_cmm_image_unit(image: Optional[ImageData], unit_mode: str) -> bool:
    """Apply CMM unit mode to an ImageData in place and refresh its display name."""
    cloud = getattr(image, "point_cloud", None) if image is not None else None
    if cloud is None:
        return False
    prev_unit = cloud.source_unit
    active_unit = cloud.apply_unit_mode(unit_mode)
    base_name = Path(image.path).name if getattr(image, "path", "") else image.display_name
    image.display_name = f"{base_name} [CMM {len(cloud.points_xy_um)}pts, {active_unit}]"
    return active_unit != prev_unit


import re


def _detect_unit_from_header(header_lines: list[str], default_unit: str = "mm") -> str:
    joined = " ".join(header_lines).lower()
    if re.search(r"(\(|\[|_|\b)mm(\)|\]|\b)", joined):
        return "mm"
    if re.search(r"(\(|\[|_|\b)(um|μm|µm|micron|microns)(\)|\]|\b)", joined):
        return "um"
    return default_unit


def _parse_cmm_rows(path: Path, *, max_rows: Optional[int] = None) -> Tuple[Optional[np.ndarray], list[str]]:
    """Parse N x {2,3,6} numeric coordinate rows from a CMM .txt/.csv file."""
    ext = path.suffix.lower()
    if ext not in {".txt", ".csv"} or not path.is_file():
        return None, []
    delimiter = "," if ext == ".csv" else None

    for encoding in ("utf-8-sig", "gbk"):
        try:
            with path.open("r", encoding=encoding) as fh:
                header_lines: list[str] = []
                rows: list[list[float]] = []
                col_count: Optional[int] = None
                for raw_line in fh:
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    if stripped.startswith("#"):
                        header_lines.append(stripped)
                        continue
                    tokens = [tok.strip() for tok in stripped.split(delimiter)] if delimiter else stripped.split()
                    try:
                        vals = [float(tok) for tok in tokens]
                    except ValueError:
                        # Allow a single leading point-ID column like "P1  10.0  20.0  -1.5"
                        if len(tokens) >= 3:
                            try:
                                vals = [float(tok) for tok in tokens[1:]]
                            except ValueError:
                                if not rows and len(header_lines) < 5:
                                    header_lines.append(stripped)
                                    continue
                                return None, header_lines
                        else:
                            if not rows and len(header_lines) < 5:
                                header_lines.append(stripped)
                                continue
                            return None, header_lines

                    if len(vals) not in (2, 3, 6):
                        return None, header_lines
                    if col_count is None:
                        col_count = len(vals)
                    elif len(vals) != col_count:
                        return None, header_lines
                    rows.append(vals)
                    if max_rows is not None and len(rows) >= max_rows:
                        break
        except UnicodeDecodeError:
            continue
        except OSError:
            return None, []

        if len(rows) >= 3 and col_count in (2, 3, 6):
            return np.asarray(rows, dtype=np.float64), header_lines
        return None, header_lines
    return None, []


def is_cmm_point_cloud_text_file(path: str | Path) -> bool:
    """Fast check whether a .txt/.csv file is a valid CMM coordinate list (e.g. X Y Z)."""
    p = Path(path)
    arr, header_lines = _parse_cmm_rows(p, max_rows=8)
    if arr is None or arr.ndim != 2:
        return False
    # Avoid misclassifying generic result CSVs like "name,dx,dy" (only 1-2 data rows)
    return arr.shape[0] >= 3 and arr.shape[1] in (2, 3, 6)


def _render_point_cloud_canvas(
    points_xy_um: np.ndarray,
    canvas_size: int = 800,
    margin_ratio: float = 0.16,
) -> Tuple[np.ndarray, float, float, float]:
    """Render CMM scatter points onto a clean 2D float32 canvas for MainWindow display."""
    min_x, min_y = float(np.min(points_xy_um[:, 0])), float(np.min(points_xy_um[:, 1]))
    max_x, max_y = float(np.max(points_xy_um[:, 0])), float(np.max(points_xy_um[:, 1]))
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    span = max(span_x, span_y)

    usable_px = float(canvas_size) * (1.0 - 2.0 * margin_ratio)
    scale_um_per_px = span / max(usable_px, 1.0)
    cx_um = 0.5 * (min_x + max_x)
    cy_um = 0.5 * (min_y + max_y)
    half_um = 0.5 * float(canvas_size) * scale_um_per_px
    origin_x_um = cx_um - half_um
    origin_y_um = cy_um - half_um

    canvas = np.full((canvas_size, canvas_size), 22, dtype=np.uint8)

    # Draw subtle background coordinate grid (8 x 8 cells)
    step = canvas_size // 8
    for pos in range(step, canvas_size, step):
        cv2.line(canvas, (pos, 0), (pos, canvas_size - 1), 38, 1, cv2.LINE_AA)
        cv2.line(canvas, (0, pos), (canvas_size - 1, pos), 38, 1, cv2.LINE_AA)

    # Plot each CMM probe point as a bright, crisp marker
    xs_px = (points_xy_um[:, 0] - origin_x_um) / scale_um_per_px
    ys_px = float(canvas_size) - (points_xy_um[:, 1] - origin_y_um) / scale_um_per_px
    for x_px, y_px in zip(xs_px, ys_px):
        ix = int(round(x_px))
        iy = int(round(y_px))
        if 0 <= ix < canvas_size and 0 <= iy < canvas_size:
            cv2.circle(canvas, (ix, iy), 5, 110, 1, cv2.LINE_AA)
            cv2.circle(canvas, (ix, iy), 2, 240, -1, cv2.LINE_AA)

    return canvas.astype(np.float32), origin_x_um, origin_y_um, scale_um_per_px


def load_cmm_point_cloud_image(
    path: str | Path,
    *,
    default_unit: str = "mm",
    unit_mode: str = "Auto",
) -> Optional[ImageData]:
    """Load a CMM (X, Y[, Z]) coordinate file as an ImageData with attached CmmPointCloud."""
    p = Path(path)
    arr, header_lines = _parse_cmm_rows(p)
    if arr is None:
        return None

    detected_unit = _detect_unit_from_header(header_lines, default_unit=default_unit)
    active_unit = detected_unit if unit_mode == "Auto" else ("um" if unit_mode == "um" else "mm")
    factor = 1000.0 if active_unit == "mm" else 1.0
    raw_xy = arr[:, :2].astype(np.float64, copy=True)
    raw_z = arr[:, 2].astype(np.float64, copy=True) if arr.shape[1] >= 3 else None
    xy_um = raw_xy * factor
    z_um = (raw_z * factor) if raw_z is not None else None

    canvas_size = 800
    gray, origin_x_um, origin_y_um, scale_um_per_px = _render_point_cloud_canvas(xy_um, canvas_size=canvas_size)
    cloud = CmmPointCloud(
        raw_points_xy=raw_xy,
        raw_points_z=raw_z,
        detected_unit=detected_unit,
        source_unit=active_unit,
        points_xy_um=xy_um,
        points_z_um=z_um,
        origin_x_um=origin_x_um,
        origin_y_um=origin_y_um,
        scale_um_per_px=scale_um_per_px,
        canvas_width=canvas_size,
        canvas_height=canvas_size,
    )
    return ImageData(
        path=str(p),
        gray=gray,
        display_name=f"{p.name} [CMM {len(xy_um)}pts, {active_unit}]",
        source_dtype="uint8",
        source_min=0.0,
        source_max=255.0,
        point_cloud=cloud,
    )


def _filter_points_in_roi(pts_px: np.ndarray, roi: Roi) -> np.ndarray:
    """Return boolean mask of canvas pixel points lying inside the given ROI."""
    r = roi.normalized()
    xs = pts_px[:, 0]
    ys = pts_px[:, 1]
    cx, cy = r.center()
    roi_type = getattr(r, "roi_type", "Rectangle")

    if roi_type in {"Circle", "Caliper Circle", "Annulus", "Circular Ring"}:
        dist = np.hypot(xs - cx, ys - cy)
        outer_r = r.outer_radius()
        inner_r = r.inner_radius() if roi_type in {"Caliper Circle", "Annulus", "Circular Ring"} else 0.0
        return (dist <= outer_r) & (dist >= inner_r)

    if roi_type == "Ellipse":
        theta = -np.deg2rad(r.angle_deg)
        dx = xs - cx
        dy = ys - cy
        lx = dx * np.cos(theta) - dy * np.sin(theta)
        ly = dx * np.sin(theta) + dy * np.cos(theta)
        rx = max(0.5, r.w / 2.0)
        ry = max(0.5, r.h / 2.0)
        return (lx / rx) ** 2 + (ly / ry) ** 2 <= 1.0

    if roi_type in {"Rectangular Ring", "Approximate Line"} and abs(r.angle_deg % 180.0) > 1e-6:
        theta = -np.deg2rad(r.angle_deg)
        dx = xs - cx
        dy = ys - cy
        lx = dx * np.cos(theta) - dy * np.sin(theta)
        ly = dx * np.sin(theta) + dy * np.cos(theta)
        in_outer = (np.abs(lx) <= r.w / 2.0) & (np.abs(ly) <= r.h / 2.0)
        if roi_type == "Rectangular Ring":
            iw, ih = r.inner_size()
            in_inner = (np.abs(lx) < iw / 2.0) & (np.abs(ly) < ih / 2.0)
            return in_outer & (~in_inner)
        return in_outer

    in_outer = (xs >= r.x) & (xs <= r.x + r.w) & (ys >= r.y) & (ys <= r.y + r.h)
    if roi_type == "Rectangular Ring":
        iw, ih = r.inner_size()
        in_inner = (np.abs(xs - cx) < iw / 2.0) & (np.abs(ys - cy) < ih / 2.0)
        return in_outer & (~in_inner)
    return in_outer


def _fit_line_tls(pts_um: np.ndarray, ransac_thresh_um: float, use_ransac: bool) -> Tuple[float, float, float, float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Total-least-squares line fit in um with optional iterative outlier rejection."""
    mask = np.ones(len(pts_um), dtype=bool)
    for _ in range(3 if use_ransac else 1):
        sub = pts_um[mask] if np.sum(mask) >= 2 else pts_um
        mean = np.mean(sub, axis=0)
        centered = sub - mean
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        direction = vt[0]
        normal = np.array([-direction[1], direction[0]], dtype=np.float64)
        if not use_ransac:
            break
        dists = np.abs((pts_um - mean) @ normal)
        new_mask = dists <= ransac_thresh_um
        if np.sum(new_mask) < 2 or np.array_equal(new_mask, mask):
            break
        mask = new_mask

    sub = pts_um[mask] if np.sum(mask) >= 2 else pts_um
    mean = np.mean(sub, axis=0)
    _, _, vt = np.linalg.svd(sub - mean, full_matrices=False)
    direction = vt[0]
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    proj = (sub - mean) @ direction
    p1 = mean + float(np.min(proj)) * direction
    p2 = mean + float(np.max(proj)) * direction
    length_um = float(np.max(proj) - np.min(proj))
    rms_um = float(np.sqrt(np.mean(((sub - mean) @ normal) ** 2))) if len(sub) else 0.0
    angle_deg = float(np.degrees(np.arctan2(direction[1], direction[0])))
    return float(mean[0]), float(mean[1]), length_um, rms_um, angle_deg, float(-(normal @ mean)), p1, p2, mask


def detect_cmm_manual_roi(
    mark_id: str,
    layer: str,
    image: ImageData,
    roi: Roi,
    params: DetectionParams,
    config: MeasurementConfig,
) -> DetectionResult:
    """Fit exact CMM float64 coordinates inside the user-drawn ROI without image quantization."""
    cloud: CmmPointCloud = image.point_cloud
    unit_mode = getattr(params, "cmm_unit_mode", None)
    if unit_mode:
        rescale_cmm_image_unit(image, str(unit_mode))

    pts_px_all = cloud.xy_um_to_px(cloud.points_xy_um)
    mask_in_roi = _filter_points_in_roi(pts_px_all, roi)
    pts_um = cloud.points_xy_um[mask_in_roi]
    pts_px = pts_px_all[mask_in_roi]

    roi_type = getattr(roi, "roi_type", "Circle")
    min_req = 2 if roi_type == "Approximate Line" else 3
    if len(pts_um) < min_req:
        raise ValueError(
            f"ROI 内仅有 {len(pts_um)} 个三坐标测点（至少需要 {min_req} 个点才能拟合）。请放大或调整 ROI 框选范围。"
        )

    scale = cloud.scale_um_per_px
    raw_thresh = getattr(params, "cmm_ransac_threshold_um", None)
    ransac_thresh_um = max(0.01, float(raw_thresh if raw_thresh is not None else cloud.ransac_threshold_um))
    use_ransac = bool(getattr(params, "use_ransac", True))

    if roi_type == "Approximate Line":
        cx_um, cy_um, diam_um, res_um, angle_deg, _, p1_um, p2_um, inlier_mask = _fit_line_tls(
            pts_um, ransac_thresh_um, use_ransac and len(pts_um) >= 4
        )
        p1_px = cloud.xy_um_to_px(p1_um)
        p2_px = cloud.xy_um_to_px(p2_um)
        dx_px = float(p2_px[0] - p1_px[0])
        dy_px = float(p2_px[1] - p1_px[1])
        norm_px = max(1e-9, float(np.hypot(dx_px, dy_px)))
        nx_px, ny_px = -dy_px / norm_px, dx_px / norm_px
        c_px = -(nx_px * float(p1_px[0]) + ny_px * float(p1_px[1]))
        fit_mode = "Line"
        extra_shape = {
            "line_p1_px": (float(p1_px[0]), float(p1_px[1])),
            "line_p2_px": (float(p2_px[0]), float(p2_px[1])),
            "line_angle_deg": angle_deg,
            "line_nx": nx_px,
            "line_ny": ny_px,
            "line_c": c_px,
            "use_ransac": use_ransac,
            "cmm_ransac_threshold_um": ransac_thresh_um,
        }
    elif roi_type == "Ellipse":
        origin = np.mean(pts_um, axis=0)
        fit = fit_ellipse(pts_um - origin)
        cx_um, cy_um = fit.center_x_px + float(origin[0]), fit.center_y_px + float(origin[1])
        maj_um = float(fit.shape_params.get("major_px", fit.diameter_px))
        min_um = float(fit.shape_params.get("minor_px", fit.diameter_px))
        diam_um = 0.5 * (maj_um + min_um)
        res_um = fit.residual_px
        inlier_mask = np.ones(len(pts_um), dtype=bool)
        fit_mode = "Ellipse"
        extra_shape = {
            "major_axis": maj_um / scale,
            "minor_axis": min_um / scale,
            "angle_deg": -float(fit.shape_params.get("angle_deg", 0.0)),
            "ellipse_major_axis_um": maj_um,
            "ellipse_minor_axis_um": min_um,
            "ellipse_roundness_um": 0.5 * abs(maj_um - min_um),
        }
    elif roi_type in {"Rectangle", "Rectangular Ring"} and getattr(params, "fitting_mode", "Circle") == "Rectangle":
        origin = np.mean(pts_um, axis=0)
        fit = fit_rectangle(pts_um - origin)
        cx_um, cy_um = fit.center_x_px + float(origin[0]), fit.center_y_px + float(origin[1])
        diam_um = fit.diameter_px
        res_um = fit.residual_px
        inlier_mask = np.ones(len(pts_um), dtype=bool)
        fit_mode = "Rectangle"
        extra_shape = {
            "width": float(fit.shape_params.get("width_px", fit.shape_params.get("width", 0.0))) / scale,
            "height": float(fit.shape_params.get("height_px", fit.shape_params.get("height", 0.0))) / scale,
            "angle_deg": -float(fit.shape_params.get("angle_deg", 0.0)),
        }
    elif roi_type in {"Robust Center", "Edge Center", "Region Center"}:
        origin = np.mean(pts_um, axis=0)
        fit = fit_edge_center(pts_um - origin)
        cx_um, cy_um = fit.center_x_px + float(origin[0]), fit.center_y_px + float(origin[1])
        diam_um = fit.diameter_px
        res_um = fit.residual_px
        inlier_mask = np.ones(len(pts_um), dtype=bool)
        fit_mode = "EdgeCenter"
        extra_shape = {}
    else:
        # Default for hole measurement: Circle / Caliper Circle / Annulus / Rectangle (Circle mode)
        # Center coordinates before fitting to preserve full float64 precision at large CMM coordinates.
        origin = np.mean(pts_um, axis=0)
        pts_local = pts_um - origin
        run_ransac = use_ransac and len(pts_local) >= 6
        if run_ransac:
            lcx, lcy, r_um, res_um, inlier_mask = fit_circle_ransac(pts_local, ransac_thresh_um)
        else:
            lcx, lcy, r_um, res_um = fit_circle_least_squares(pts_local)
            # Refine with unweighted orthogonal least squares (standard CMM Gaussian circle).
            for _ in range(30):
                dx = pts_local[:, 0] - lcx
                dy = pts_local[:, 1] - lcy
                d = np.hypot(dx, dy)
                if int(np.sum(d > 1e-12)) < 3:
                    break
                jac = np.column_stack([-dx / np.maximum(d, 1e-12), -dy / np.maximum(d, 1e-12), -np.ones(len(pts_local))])
                delta, *_ = np.linalg.lstsq(jac, -(d - r_um), rcond=None)
                lcx += float(delta[0])
                lcy += float(delta[1])
                r_um = max(1e-9, r_um + float(delta[2]))
                if float(np.linalg.norm(delta)) < 1e-9:
                    break
            d = np.hypot(pts_local[:, 0] - lcx, pts_local[:, 1] - lcy)
            res_um = float(np.sqrt(np.mean(np.square(d - r_um))))
            inlier_mask = np.ones(len(pts_um), dtype=bool)
        cx_um = lcx + float(origin[0])
        cy_um = lcy + float(origin[1])
        diam_um = 2.0 * r_um
        fit_mode = "Circle"
        inlier_um = pts_um[inlier_mask] if np.any(inlier_mask) else pts_um
        dists_um = np.hypot(inlier_um[:, 0] - cx_um, inlier_um[:, 1] - cy_um)
        roundness_um = float(np.max(dists_um) - np.min(dists_um)) if len(dists_um) else 0.0
        max_dev_um = float(np.max(np.abs(dists_um - r_um))) if len(dists_um) else 0.0
        max_diam_um = float(2.0 * np.max(dists_um)) if len(dists_um) else diam_um
        angles_deg = np.sort(np.degrees(np.arctan2(inlier_um[:, 1] - cy_um, inlier_um[:, 0] - cx_um)) % 360.0)
        if len(angles_deg) >= 2:
            gaps = np.diff(np.append(angles_deg, angles_deg[0] + 360.0))
            max_gap_deg = float(np.max(gaps))
            coverage = float(np.clip((360.0 - max_gap_deg) / 360.0, 0.0, 1.0))
        else:
            max_gap_deg = 360.0
            coverage = 0.0
        extra_shape = {
            "radius_px": r_um / scale,
            "average_diameter_um": diam_um,
            "maximum_diameter_um": max_diam_um,
            "roundness_um": roundness_um,
            "ellipse_roundness_um": roundness_um,
            "max_deviation_um": max_dev_um,
            "angular_coverage": coverage,
            "coverage": coverage,
            "maximum_gap_deg": max_gap_deg,
            "rejected_ratio": float(np.sum(~inlier_mask)) / max(1, len(pts_um)),
            "use_ransac": run_ransac,
            "cmm_ransac_threshold_um": ransac_thresh_um,
        }

    center_px = cloud.xy_um_to_px(np.array([cx_um, cy_um], dtype=np.float64))
    inlier_px = pts_px[inlier_mask]
    rejected_px = pts_px[~inlier_mask]

    return DetectionResult(
        mark_id=mark_id,
        layer=layer,
        center_x_px=float(center_px[0]),
        center_y_px=float(center_px[1]),
        center_x_um=float(cx_um),
        center_y_um=float(cy_um),
        diameter_px=float(diam_um / scale),
        diameter_um=float(diam_um),
        residual_px=float(res_um / scale),
        residual_um=float(res_um),
        edge_point_count=int(len(inlier_px)),
        confidence=float(np.clip(1.0 - res_um / max(diam_um * 0.01, 10.0), 0.1, 0.999)),
        ellipse_roundness_um=float(extra_shape.get("ellipse_roundness_um", 0.0)),
        fitting_mode=fit_mode,
        warning="",
        edge_points=[(float(x), float(y)) for x, y in inlier_px],
        rejected_points=[(float(x), float(y)) for x, y in rejected_px],
        shape_params={
            **extra_shape,
            "roi_type": roi_type,
            "cmm_source_unit": cloud.source_unit,
            "cmm_total_points": int(len(cloud.points_xy_um)),
            "cmm_roi_points": int(len(pts_um)),
            "inlier_count": int(len(inlier_px)),
            "rejected_count": int(len(rejected_px)),
            "algorithm_path": (
                f"三坐标点云(CMM, {cloud.source_unit}) → ROI点云筛选({len(pts_um)}点) → "
                f"{'RANSAC' if extra_shape.get('use_ransac') else ''}{fit_mode}拟合（原始float64物理坐标，零像素量化误差）"
            ),
        },
    )
