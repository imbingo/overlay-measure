"""Multi-image repeatability sweep and guardrail-protected auto-tuning for manual ROIs.

All evaluations reuse :func:`measurement_service.detect_manual_roi` so repeatability
metrics (3σ of center X/Y and diameter, fitting residual, valid rate) are 100%
consistent with formal production measurement.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .measurement_service import detect_manual_roi
from .models import DetectionParams, ImageData, MeasurementConfig, Roi
from .parameter_comparison import APPLICABILITY


SWEEPABLE_PARAM_SPECS: Dict[str, Tuple[str, float, float, float, float]] = {
    # field_name: (label, safe_min, safe_max, default_start, default_end)
    "gaussian_sigma_px": ("高斯 Sigma (px)", 0.5, 2.5, 0.5, 2.5),
    "min_gradient": ("最小梯度", 1.0, 60.0, 2.0, 20.0),
    "residual_limit_px": ("RANSAC 阈值 (px)", 0.4, 5.0, 0.5, 3.5),
    "canny_low": ("Canny 低阈值", 10.0, 120.0, 20.0, 80.0),
    "canny_high": ("Canny 高阈值", 40.0, 220.0, 60.0, 180.0),
    "profile_half_width_px": ("法向剖面半宽 (px)", 1.0, 5.0, 1.0, 4.0),
}

AUTO_TUNE_ORDER: Tuple[str, ...] = (
    "gaussian_sigma_px",
    "min_gradient",
    "canny_low",
    "canny_high",
    "residual_limit_px",
)


@dataclass(frozen=True)
class RepeatabilityPoint:
    param_value: float
    valid_count: int
    total_count: int
    sigma3_x_um: float
    sigma3_y_um: float
    sigma3_d_um: float
    combined_sigma3_um: float
    mean_residual_um: float
    mean_edge_points: float
    ok_all: bool
    score: float
    status: str = ""


@dataclass(frozen=True)
class ParameterSweepResult:
    field_name: str
    field_label: str
    points: Tuple[RepeatabilityPoint, ...]
    best_index: Optional[int]
    recommendation_text: str


@dataclass(frozen=True)
class AutoTuneResult:
    baseline_params: DetectionParams
    tuned_params: DetectionParams
    baseline_metrics: RepeatabilityPoint
    tuned_metrics: RepeatabilityPoint
    changed_fields: Tuple[Tuple[str, str, float, float], ...]  # (field, label, old_val, new_val)
    evaluated_count: int
    summary_text: str


def applicable_sweep_fields(roi_type: str) -> List[Tuple[str, str]]:
    """Return [(field_name, chinese_label)] for numeric parameters that apply to roi_type."""
    enabled, _ = APPLICABILITY.get(roi_type, (set(SWEEPABLE_PARAM_SPECS), ""))
    return [
        (field, SWEEPABLE_PARAM_SPECS[field][0])
        for field in SWEEPABLE_PARAM_SPECS
        if field in enabled
    ]


def default_sweep_range(field_name: str, base_params: DetectionParams) -> Tuple[float, float, int]:
    """Return sensible (start, end, steps) centered around current parameter value."""
    _, safe_min, safe_max, def_lo, def_hi = SWEEPABLE_PARAM_SPECS[field_name]
    cur = float(getattr(base_params, field_name, def_lo))
    if field_name == "min_gradient":
        lo = max(safe_min, round(max(1.0, cur * 0.4), 2))
        hi = min(safe_max, round(max(cur * 2.2, cur + 8.0), 2))
        if hi <= lo:
            lo, hi = def_lo, def_hi
        return lo, hi, 7
    return def_lo, def_hi, 7


def _params_with_field(base_params: DetectionParams, field_name: str, value: float) -> DetectionParams:
    updated = replace(base_params, **{field_name: float(value)})
    if field_name == "canny_low" and updated.canny_high <= updated.canny_low + 5.0:
        updated = replace(updated, canny_high=min(255.0, updated.canny_low + 20.0))
    elif field_name == "canny_high" and updated.canny_high <= updated.canny_low + 5.0:
        updated = replace(updated, canny_low=max(1.0, updated.canny_high - 20.0))
    return updated


def evaluate_params_on_images(
    images: Sequence[ImageData],
    roi: Roi,
    params: DetectionParams,
    config: MeasurementConfig,
    *,
    param_value: float = 0.0,
    mark_id: str = "Mark1",
    layer: str = "upper",
    cancelled: Optional[Callable[[], bool]] = None,
) -> RepeatabilityPoint:
    """Run formal detect_manual_roi across all images and compute 3σ repeatability."""
    total = len(images)
    xs: List[float] = []
    ys: List[float] = []
    ds: List[float] = []
    residuals: List[float] = []
    edge_counts: List[int] = []

    for img in images:
        if cancelled is not None and cancelled():
            raise InterruptedError("cancelled")
        try:
            det = detect_manual_roi(mark_id, layer, img, roi, params, config, cancelled=cancelled)
            if (
                np.isfinite(det.center_x_um)
                and np.isfinite(det.center_y_um)
                and np.isfinite(det.residual_um)
                and det.edge_point_count >= 3
            ):
                xs.append(float(det.center_x_um))
                ys.append(float(det.center_y_um))
                if np.isfinite(det.diameter_um):
                    ds.append(float(det.diameter_um))
                residuals.append(float(det.residual_um))
                edge_counts.append(int(det.edge_point_count))
        except InterruptedError:
            raise
        except Exception:
            continue

    valid = len(xs)
    ok_all = (total > 0) and (valid == total)
    if valid >= 2:
        s3x = float(3.0 * np.std(xs, ddof=1))
        s3y = float(3.0 * np.std(ys, ddof=1))
        s3d = float(3.0 * np.std(ds, ddof=1)) if len(ds) >= 2 else 0.0
        combined = float(np.hypot(s3x, s3y))
        mean_res = float(np.mean(residuals))
        mean_pts = float(np.mean(edge_counts))
        score = combined + 0.35 * mean_res
    elif valid == 1:
        s3x = s3y = s3d = combined = 0.0
        mean_res = float(residuals[0])
        mean_pts = float(edge_counts[0])
        score = mean_res
    else:
        s3x = s3y = s3d = combined = mean_res = float("nan")
        mean_pts = 0.0
        score = float("inf")

    return RepeatabilityPoint(
        param_value=float(param_value),
        valid_count=valid,
        total_count=total,
        sigma3_x_um=s3x,
        sigma3_y_um=s3y,
        sigma3_d_um=s3d,
        combined_sigma3_um=combined,
        mean_residual_um=mean_res,
        mean_edge_points=mean_pts,
        ok_all=ok_all,
        score=score,
    )


def run_parameter_repeatability_sweep(
    images: Sequence[ImageData],
    roi: Roi,
    base_params: DetectionParams,
    config: MeasurementConfig,
    field_name: str,
    values: Sequence[float],
    *,
    mark_id: str = "Mark1",
    layer: str = "upper",
    cancelled: Optional[Callable[[], bool]] = None,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> ParameterSweepResult:
    """Sweep one parameter across multiple images and recommend the lowest-3σ value."""
    label = SWEEPABLE_PARAM_SPECS.get(field_name, (field_name, 0, 0, 0, 0))[0]
    vals = [float(v) for v in values]
    total_steps = max(1, len(vals))
    raw_points: List[RepeatabilityPoint] = []

    for idx, val in enumerate(vals):
        if cancelled is not None and cancelled():
            raise InterruptedError("cancelled")
        if progress is not None:
            progress(idx, total_steps, f"正在评估 {label} = {val:.3g} ({idx + 1}/{total_steps})...")
        cand_params = _params_with_field(base_params, field_name, val)
        pt = evaluate_params_on_images(
            images,
            roi,
            cand_params,
            config,
            param_value=val,
            mark_id=mark_id,
            layer=layer,
            cancelled=cancelled,
        )
        raw_points.append(pt)

    if progress is not None:
        progress(total_steps, total_steps, "扫描完成")

    # Select best among 100%-valid points (fallback to highest valid_count)
    full_ok = [i for i, p in enumerate(raw_points) if p.ok_all and np.isfinite(p.score)]
    candidates = full_ok or [i for i, p in enumerate(raw_points) if p.valid_count >= 2 and np.isfinite(p.score)]
    best_index: Optional[int] = None
    if candidates:
        best_index = min(candidates, key=lambda i: raw_points[i].score)

    final_points: List[RepeatabilityPoint] = []
    for i, pt in enumerate(raw_points):
        if pt.valid_count < 2:
            status = "识别失败"
        elif not pt.ok_all:
            status = f"部分失败 ({pt.valid_count}/{pt.total_count})"
        elif i == best_index:
            status = "★ 最佳"
        else:
            status = "正常"
        final_points.append(replace(pt, status=status))

    if best_index is not None:
        best = final_points[best_index]
        rec_text = (
            f"★ 推荐 {label} = {best.param_value:.3g}："
            f"3σX = {best.sigma3_x_um:.4f} μm，3σY = {best.sigma3_y_um:.4f} μm，"
            f"平均残差 = {best.mean_residual_um:.4f} μm（{best.valid_count}/{best.total_count} 全部成功）。"
            f"点击曲线上任意点可立即预览边缘效果。"
        )
    else:
        rec_text = "所有候选参数均未能稳定识别足够图像，请检查 ROI 位置或图片质量。"

    return ParameterSweepResult(
        field_name=field_name,
        field_label=label,
        points=tuple(final_points),
        best_index=best_index,
        recommendation_text=rec_text,
    )


def run_batch_auto_tune(
    images: Sequence[ImageData],
    roi: Roi,
    base_params: DetectionParams,
    config: MeasurementConfig,
    *,
    mark_id: str = "Mark1",
    layer: str = "upper",
    cancelled: Optional[Callable[[], bool]] = None,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> AutoTuneResult:
    """Coordinate-search auto-tuning with strict metrology guardrails.

    Guardrails:
      1. 100% valid detection across all batch images.
      2. Mean valid edge points must stay >= 70% of baseline (prevents dropping
         points to fake lower residuals).
      3. Each parameter is clamped to its safe optical/metrology bounds.
      4. Changes are accepted only if they strictly improve repeatability score.
    """
    if len(images) < 2:
        raise ValueError("自动调参至少需要 2 张重复拍摄的图像")

    enabled, _ = APPLICABILITY.get(roi.roi_type, (set(SWEEPABLE_PARAM_SPECS), ""))
    fields = [f for f in AUTO_TUNE_ORDER if f in enabled]
    if not fields:
        raise ValueError(f"当前 ROI 类型（{roi.roi_type}）没有可自动寻优的数值参数")

    # Build compact 5-point coordinate grids per applicable field
    grid_by_field: Dict[str, List[float]] = {}
    for f in fields:
        _, safe_min, safe_max, def_lo, def_hi = SWEEPABLE_PARAM_SPECS[f]
        cur = float(getattr(base_params, f))
        if f == "gaussian_sigma_px":
            cands = [0.6, 0.9, 1.2, 1.6, 2.2]
        elif f == "min_gradient":
            cands = [max(safe_min, round(cur * m, 2)) for m in (0.5, 0.8, 1.0, 1.4, 2.0)]
        elif f == "residual_limit_px":
            cands = [0.6, 1.0, 1.5, 2.0, 3.0]
        elif f == "canny_low":
            cands = [20.0, 35.0, 50.0, 70.0]
        elif f == "canny_high":
            cands = [80.0, 110.0, 140.0, 180.0]
        else:
            cands = list(np.linspace(def_lo, def_hi, 5))
        clamped = sorted({round(float(np.clip(v, safe_min, safe_max)), 3) for v in (*cands, cur)})
        grid_by_field[f] = clamped

    total_evals = 1 + sum(len(v) for v in grid_by_field.values())
    step = 0
    if progress is not None:
        progress(step, total_evals, "评估基准参数...")

    baseline_metrics = evaluate_params_on_images(
        images, roi, base_params, config,
        param_value=0.0, mark_id=mark_id, layer=layer, cancelled=cancelled,
    )
    step += 1

    min_edge_floor = max(10.0, 0.70 * baseline_metrics.mean_edge_points) if baseline_metrics.valid_count > 0 else 10.0
    best_params = replace(base_params)
    best_metrics = baseline_metrics

    for f in fields:
        label = SWEEPABLE_PARAM_SPECS[f][0]
        cur_val = float(getattr(best_params, f))
        for val in grid_by_field[f]:
            if cancelled is not None and cancelled():
                raise InterruptedError("cancelled")
            step += 1
            if progress is not None:
                progress(step, total_evals, f"自动寻优：{label} = {val:.3g} ({step}/{total_evals})...")
            if abs(val - cur_val) < 1e-9:
                continue
            cand_params = _params_with_field(best_params, f, val)
            metrics = evaluate_params_on_images(
                images, roi, cand_params, config,
                param_value=val, mark_id=mark_id, layer=layer, cancelled=cancelled,
            )
            # Guardrails: 100% pass rate & edge-point retention floor
            if not metrics.ok_all or not np.isfinite(metrics.score):
                continue
            if metrics.mean_edge_points < min_edge_floor:
                continue
            if (not best_metrics.ok_all) or (metrics.score < best_metrics.score - 1e-6):
                best_params = cand_params
                best_metrics = metrics
                cur_val = val

    changed: List[Tuple[str, str, float, float]] = []
    for f in fields:
        old_v = float(getattr(base_params, f))
        new_v = float(getattr(best_params, f))
        if abs(new_v - old_v) > 1e-6:
            changed.append((f, SWEEPABLE_PARAM_SPECS[f][0], old_v, new_v))

    if progress is not None:
        progress(total_evals, total_evals, "自动寻优完成")

    if changed and best_metrics.ok_all:
        diff_str = "；".join(f"{lbl}: {ov:.3g} → {nv:.3g}" for _, lbl, ov, nv in changed)
        summary = (
            f"★ 自动调参完成（已通过 100% 识别率与点数护栏）：\n"
            f"重复性 3σX {baseline_metrics.sigma3_x_um:.4f} → {best_metrics.sigma3_x_um:.4f} μm，"
            f"3σY {baseline_metrics.sigma3_y_um:.4f} → {best_metrics.sigma3_y_um:.4f} μm，"
            f"平均残差 {baseline_metrics.mean_residual_um:.4f} → {best_metrics.mean_residual_um:.4f} μm。\n"
            f"调整项：{diff_str}（已填入左侧预览，确认后点击「应用到主界面」生效）。"
        )
    else:
        summary = (
            f"当前基准参数已处于安全区间内最优（3σX = {baseline_metrics.sigma3_x_um:.4f} μm，"
            f"3σY = {baseline_metrics.sigma3_y_um:.4f} μm，{baseline_metrics.valid_count}/{baseline_metrics.total_count} 成功），无需改动。"
        )

    return AutoTuneResult(
        baseline_params=replace(base_params),
        tuned_params=best_params,
        baseline_metrics=baseline_metrics,
        tuned_metrics=best_metrics,
        changed_fields=tuple(changed),
        evaluated_count=step,
        summary_text=summary,
    )
