"""Multi-exposure sweep evaluation using the production manual-ROI detector.

Evaluates a sequence of images captured across different exposure times using
the exact production manual-ROI detector (:func:`measurement_service.detect_manual_roi`)
together with raw ROI grayscale histograms (:func:`image_diagnostics.compute_roi_histogram`),
identifies the stable position plateau, and recommends the optimal exposure / target
ROI P99 gray level.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .batch_image_store import image_path, resolve_image
from .image_diagnostics import bit_depth_limits, compute_roi_histogram
from .image_loader import load_image
from .measurement_service import detect_manual_roi
from .models import DetectionParams, ImageData, MeasurementConfig, Roi


_EXPOSURE_PATTERN = re.compile(
    r"(?:^|[_\-\s])(\d+(?:\.\d+)?)\s*(ms|us|μs|s)(?:$|[_\-\s\.])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExposureFrame:
    label: str
    image: ImageData
    exposure_ms: Optional[float] = None
    source_path: str = ""


@dataclass(frozen=True)
class ExposureSweepPoint:
    index: int
    label: str
    exposure_ms: Optional[float]
    source_path: str
    roi_p1: float
    roi_p5: float
    roi_mean: float
    roi_p95: float
    roi_p99: float
    roi_std: float
    under_pct: float
    over_pct: float
    full_scale_pct: float
    valid: bool
    center_x_um: float
    center_y_um: float
    diameter_um: float
    residual_um: float
    edge_point_count: int
    confidence: float
    warning: str
    dx_from_ref_um: float = 0.0
    dy_from_ref_um: float = 0.0
    pos_shift_um: float = 0.0
    local_drift_um: float = 0.0
    status: str = ""
    score: float = float("inf")
    center_x_px: float = float("nan")
    center_y_px: float = float("nan")
    edge_points: Tuple[Tuple[float, float], ...] = ()
    rejected_points: Tuple[Tuple[float, float], ...] = ()
    source_index: int = 0


@dataclass(frozen=True)
class ExposureSweepSummary:
    points: Tuple[ExposureSweepPoint, ...]
    recommended_index: Optional[int]
    plateau_indices: Tuple[int, ...]
    target_p99_range: Tuple[float, float]
    recommendation_text: str


def parse_exposure_ms(name: str) -> Optional[float]:
    """Parse exposure time in milliseconds from a filename like 'exp_16.0ms.png'."""
    match = _EXPOSURE_PATTERN.search(str(name))
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2).lower()
    if unit in {"us", "μs"}:
        return value / 1000.0
    if unit == "s":
        return value * 1000.0
    return value


def _batch_items_for(main, mark_id: Optional[str] = None, layer: Optional[str] = None) -> list:
    if main is None or not hasattr(main, "batch_images"):
        return []
    mid = mark_id or (main._current_mark_id() if hasattr(main, "_current_mark_id") else "Mark1")
    lyr = layer or (main._current_layer() if hasattr(main, "_current_layer") else "upper")
    mode = main._current_mode() if hasattr(main, "_current_mode") else getattr(getattr(main, "config", None), "mode", "Single Image")
    if mode == "Single Image":
        lyr = "upper"
    items = list(main.batch_images.get(mid, {}).get(lyr, []) or [])
    if not items and lyr != "upper":
        items = list(main.batch_images.get(mid, {}).get("upper", []) or [])
    return items


def count_batch_images(main, mark_id: Optional[str] = None, layer: Optional[str] = None) -> int:
    """Count available batch-imported images on MainWindow without loading pixels."""
    return len(_batch_items_for(main, mark_id, layer))


def collect_batch_exposure_frames(
    main,
    mark_id: Optional[str] = None,
    layer: Optional[str] = None,
) -> List[ExposureFrame]:
    """Load batch-imported images from MainWindow as ExposureFrame objects."""
    frames: List[ExposureFrame] = []
    for item in _batch_items_for(main, mark_id, layer):
        img = resolve_image(item)
        if img is None:
            continue
        src_path = image_path(item) or getattr(img, "path", "")
        label = getattr(img, "display_name", "") or (Path(src_path).name if src_path else f"Frame_{len(frames) + 1}")
        frames.append(
            ExposureFrame(
                label=label,
                image=img,
                exposure_ms=parse_exposure_ms(label),
                source_path=src_path,
            )
        )
    return frames


def load_exposure_frames_from_paths(paths: Sequence[str | Path]) -> List[ExposureFrame]:
    """Load raster/numeric images from disk into ExposureFrame objects."""
    frames: List[ExposureFrame] = []
    for raw_path in paths:
        p = Path(raw_path)
        image = load_image(str(p))
        frames.append(
            ExposureFrame(
                label=p.name,
                image=image,
                exposure_ms=parse_exposure_ms(p.name),
                source_path=str(p),
            )
        )
    return frames


def evaluate_exposure_sweep(
    frames: Sequence[ExposureFrame],
    roi: Roi,
    params: DetectionParams,
    config: MeasurementConfig,
    *,
    mark_id: str = "Mark1",
    layer: str = "upper",
) -> ExposureSweepSummary:
    """Evaluate a multi-exposure sequence on the target ROI and recommend the optimal exposure."""
    if not frames:
        return ExposureSweepSummary(
            points=(),
            recommended_index=None,
            plateau_indices=(),
            target_p99_range=(0.0, 0.0),
            recommendation_text="尚未加载曝光序列。请点击“导入曝光序列”选择多张不同曝光图像。",
        )

    raw_records = []
    for orig_index, frame in enumerate(frames):
        hist = compute_roi_histogram(frame.image, roi, bins=128, full_range=False)
        lo_lim, hi_lim, has_sat = bit_depth_limits(frame.image)
        span = max(1e-9, hi_lim - lo_lim)
        full_scale_pct = 100.0 * (hist.p99 - lo_lim) / span if has_sat else 0.0

        try:
            det = detect_manual_roi(mark_id, layer, frame.image, roi, params, config)
            valid = bool(
                np.isfinite(det.center_x_um)
                and np.isfinite(det.center_y_um)
                and np.isfinite(det.residual_um)
                and det.edge_point_count >= 3
            )
            cx_um = float(det.center_x_um) if valid else float("nan")
            cy_um = float(det.center_y_um) if valid else float("nan")
            cx_px = float(det.center_x_px) if valid else float("nan")
            cy_px = float(det.center_y_px) if valid else float("nan")
            edge_pts = tuple((float(p[0]), float(p[1])) for p in (det.edge_points or ())) if valid else ()
            rej_pts = tuple((float(p[0]), float(p[1])) for p in (det.rejected_points or ())) if valid else ()
            diam_um = float(det.diameter_um) if valid else float("nan")
            res_um = float(det.residual_um) if valid else float("nan")
            edge_cnt = int(det.edge_point_count)
            conf = float(det.confidence)
            warn = str(det.warning or "")
        except Exception as exc:
            valid = False
            cx_um = cy_um = cx_px = cy_px = diam_um = res_um = float("nan")
            edge_pts = ()
            rej_pts = ()
            edge_cnt = 0
            conf = 0.0
            warn = str(exc)

        raw_records.append({
            "source_index": orig_index,
            "frame": frame,
            "hist": hist,
            "lo_lim": lo_lim,
            "hi_lim": hi_lim,
            "has_sat": has_sat,
            "full_scale_pct": full_scale_pct,
            "valid": valid,
            "cx_um": cx_um,
            "cy_um": cy_um,
            "cx_px": cx_px,
            "cy_px": cy_px,
            "edge_pts": edge_pts,
            "rej_pts": rej_pts,
            "diam_um": diam_um,
            "res_um": res_um,
            "edge_cnt": edge_cnt,
            "conf": conf,
            "warn": warn,
        })

    # Sort ascending by ROI brightness (P99, then mean) so on-site files need no exposure-time naming
    raw_records.sort(key=lambda r: (float(r["hist"].p99), float(r["hist"].mean)))

    n = len(raw_records)

    # Local neighbor center drift |ΔP| for each valid point
    local_drifts = [float("inf")] * n
    for i, rec in enumerate(raw_records):
        if not rec["valid"]:
            continue
        diffs = []
        for j in (i - 1, i + 1):
            if 0 <= j < n and raw_records[j]["valid"]:
                d = float(np.hypot(rec["cx_um"] - raw_records[j]["cx_um"], rec["cy_um"] - raw_records[j]["cy_um"]))
                diffs.append(d)
        local_drifts[i] = float(np.mean(diffs)) if diffs else 0.0

    # Layer 1: Hard red-line qualification (zero saturation + adequate dynamic range)
    strict_candidates: List[int] = []
    relaxed_candidates: List[int] = []
    for i, rec in enumerate(raw_records):
        if not rec["valid"]:
            continue
        hist = rec["hist"]
        if rec["has_sat"]:
            pct = rec["full_scale_pct"]
            if hist.over_pct <= 0.01 and hist.under_pct <= 0.5 and 45.0 <= pct <= 90.0:
                strict_candidates.append(i)
            elif hist.over_pct <= 0.5 and 30.0 <= pct <= 96.0:
                relaxed_candidates.append(i)
        else:
            if hist.pv > 1e-6:
                strict_candidates.append(i)

    candidates = strict_candidates or relaxed_candidates or [i for i, r in enumerate(raw_records) if r["valid"]]

    # Layer 2 & 3: Score candidates by (local position drift + fitting residual + proximity to ideal 78% full scale)
    scores = [float("inf")] * n
    recommended_index: Optional[int] = None
    if candidates:
        cand_res = np.array([raw_records[i]["res_um"] for i in candidates], dtype=np.float64)
        cand_drift = np.array([local_drifts[i] for i in candidates], dtype=np.float64)
        res_scale = max(float(np.median(cand_res)), 1e-4)
        drift_scale = max(float(np.median(cand_drift)), 1e-4)

        best_score = float("inf")
        for i in candidates:
            rec = raw_records[i]
            res_term = rec["res_um"] / res_scale
            drift_term = local_drifts[i] / drift_scale
            if rec["has_sat"]:
                fs_term = abs(rec["full_scale_pct"] - 78.0) / 25.0
                sat_pen = rec["hist"].over_pct * 20.0
            else:
                fs_term = 0.0
                sat_pen = 0.0
            score = 0.45 * drift_term + 0.35 * res_term + 0.20 * fs_term + sat_pen
            scores[i] = float(score)
            if score < best_score:
                best_score = score
                recommended_index = i

    # Determine reference position (recommended point, or median of valid points)
    if recommended_index is not None:
        ref_x = raw_records[recommended_index]["cx_um"]
        ref_y = raw_records[recommended_index]["cy_um"]
        ref_res = raw_records[recommended_index]["res_um"]
    else:
        valid_xs = [r["cx_um"] for r in raw_records if r["valid"]]
        valid_ys = [r["cy_um"] for r in raw_records if r["valid"]]
        ref_x = float(np.median(valid_xs)) if valid_xs else 0.0
        ref_y = float(np.median(valid_ys)) if valid_ys else 0.0
        ref_res = 0.0

    # Identify plateau frames around recommended brightness
    plateau_tol_um = max(0.03, 0.25 * float(config.pixel_size_x_um), 1.5 * ref_res)
    plateau_indices: List[int] = []
    for i in candidates:
        rec = raw_records[i]
        shift = float(np.hypot(rec["cx_um"] - ref_x, rec["cy_um"] - ref_y))
        if shift <= plateau_tol_um and rec["hist"].over_pct <= 0.05:
            plateau_indices.append(i)
    if recommended_index is not None and recommended_index not in plateau_indices:
        plateau_indices.append(recommended_index)
        plateau_indices.sort()

    # Build final points with plain-language status tags
    points: List[ExposureSweepPoint] = []
    for i, rec in enumerate(raw_records):
        hist = rec["hist"]
        frame = rec["frame"]
        if rec["valid"]:
            dx_um = rec["cx_um"] - ref_x
            dy_um = rec["cy_um"] - ref_y
            shift_um = float(np.hypot(dx_um, dy_um))
        else:
            dx_um = dy_um = shift_um = float("nan")

        if not rec["valid"]:
            status = "识别失败"
        elif i == recommended_index:
            status = "★ 推荐"
        elif rec["has_sat"] and hist.over_pct > 0.05:
            status = "过曝"
        elif rec["has_sat"] and rec["full_scale_pct"] < 45.0:
            status = "偏暗"
        elif i in plateau_indices:
            status = "稳定可用"
        else:
            status = "偏移偏大"

        points.append(
            ExposureSweepPoint(
                index=i,
                label=frame.label,
                exposure_ms=frame.exposure_ms,
                source_path=frame.source_path,
                roi_p1=hist.p1,
                roi_p5=hist.p5,
                roi_mean=hist.mean,
                roi_p95=hist.p95,
                roi_p99=hist.p99,
                roi_std=hist.std,
                under_pct=hist.under_pct,
                over_pct=hist.over_pct,
                full_scale_pct=rec["full_scale_pct"],
                valid=rec["valid"],
                center_x_um=rec["cx_um"],
                center_y_um=rec["cy_um"],
                diameter_um=rec["diam_um"],
                residual_um=rec["res_um"],
                edge_point_count=rec["edge_cnt"],
                confidence=rec["conf"],
                warning=rec["warn"],
                dx_from_ref_um=dx_um,
                dy_from_ref_um=dy_um,
                pos_shift_um=shift_um,
                local_drift_um=local_drifts[i] if np.isfinite(local_drifts[i]) else float("nan"),
                status=status,
                score=scores[i],
                center_x_px=rec["cx_px"],
                center_y_px=rec["cy_px"],
                edge_points=rec["edge_pts"],
                rejected_points=rec["rej_pts"],
                source_index=int(rec["source_index"]),
            )
        )

    if recommended_index is not None:
        best = points[recommended_index]
        p_low = min(points[idx].roi_p99 for idx in plateau_indices)
        p_high = max(points[idx].roi_p99 for idx in plateau_indices)
        over_frames = sum(1 for pt in points if pt.over_pct > 0.05)
        rec_text = (
            f"★ 推荐：{best.label}（最高亮度 {best.roi_p99:.0f} DN，过曝 {best.over_pct:.1f}%）\n"
            f"现场调光建议：把 ROI 最高亮度调到 {p_low:.0f}–{p_high:.0f} DN 区间（共 {len(plateau_indices)} 张处于稳定区，另有 {over_frames} 张过曝）。"
        )
        target_range = (float(p_low), float(p_high))
    else:
        rec_text = "所有图片均未能成功识别目标轮廓，请检查 ROI 位置或检测参数。"
        target_range = (0.0, 0.0)

    return ExposureSweepSummary(
        points=tuple(points),
        recommended_index=recommended_index,
        plateau_indices=tuple(plateau_indices),
        target_p99_range=target_range,
        recommendation_text=rec_text,
    )


def sweep_summary_text(summary: ExposureSweepSummary) -> str:
    lines = [summary.recommendation_text, ""]
    lines.append("Index\tLabel\tExposure_ms\tROI_P99\tOverPct\tCenterX_um\tCenterY_um\tResidual_um\tStatus")
    for pt in summary.points:
        exp_s = f"{pt.exposure_ms:.2f}" if pt.exposure_ms is not None else ""
        cx_s = f"{pt.center_x_um:.4f}" if pt.valid else ""
        cy_s = f"{pt.center_y_um:.4f}" if pt.valid else ""
        res_s = f"{pt.residual_um:.4f}" if pt.valid else ""
        lines.append(
            f"{pt.index + 1}\t{pt.label}\t{exp_s}\t{pt.roi_p99:.2f}\t{pt.over_pct:.3f}%\t"
            f"{cx_s}\t{cy_s}\t{res_s}\t{pt.status}"
        )
    return "\n".join(lines)


def sweep_to_csv(summary: ExposureSweepSummary) -> str:
    lines = [
        "index,label,exposure_ms,roi_p1,roi_p5,roi_mean,roi_p95,roi_p99,under_pct,over_pct,"
        "valid,center_x_um,center_y_um,dx_from_ref_um,dy_from_ref_um,pos_shift_um,"
        "diameter_um,residual_um,edge_point_count,status"
    ]
    for pt in summary.points:
        exp_s = f"{pt.exposure_ms:.4f}" if pt.exposure_ms is not None else ""
        if pt.valid:
            meas = (
                f"1,{pt.center_x_um:.6f},{pt.center_y_um:.6f},"
                f"{pt.dx_from_ref_um:.6f},{pt.dy_from_ref_um:.6f},{pt.pos_shift_um:.6f},"
                f"{pt.diameter_um:.6f},{pt.residual_um:.6f},{pt.edge_point_count}"
            )
        else:
            meas = "0,,,,,,,,0"
        lines.append(
            f"{pt.index + 1},{pt.label},{exp_s},{pt.roi_p1:.4f},{pt.roi_p5:.4f},{pt.roi_mean:.4f},"
            f"{pt.roi_p95:.4f},{pt.roi_p99:.4f},{pt.under_pct:.4f},{pt.over_pct:.4f},{meas},{pt.status}"
        )
    return "\n".join(lines) + "\n"
