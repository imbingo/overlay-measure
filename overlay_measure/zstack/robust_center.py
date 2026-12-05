"""Subpixel robust center detector (ported directly from Z-stack Focus Analyzer V3.2.2)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .models import RobustCenterResult, Validity, ZStackRoi


@dataclass(frozen=True)
class CenterDetectionParameters:
    gaussian_sigma_px: float = 1.0
    profile_half_width_px: float = 2.5
    profile_step_px: float = 0.25
    min_gradient: float = 2.0
    min_edge_points: int = 24
    huber_k: float = 1.5
    max_iterations: int = 30
    convergence_px: float = 1e-4


def _normalize_u8(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image)
    finite = np.isfinite(values)
    if not np.any(finite):
        return np.zeros(values.shape, dtype=np.uint8)
    lo, hi = np.percentile(values[finite], [0.5, 99.5])
    if hi <= lo:
        lo, hi = float(np.min(values[finite])), float(np.max(values[finite]))
    if hi <= lo:
        return np.zeros(values.shape, dtype=np.uint8)
    result = np.zeros(values.shape, dtype=np.uint8)
    result[finite] = np.clip((values[finite] - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return result


def _bilinear(image: np.ndarray, x: float, y: float) -> float:
    h, w = image.shape[:2]
    if x < 0 or y < 0 or x >= w - 1 or y >= h - 1:
        return float("nan")
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    dx, dy = x - x0, y - y0
    return float(
        (1 - dx) * (1 - dy) * image[y0, x0]
        + dx * (1 - dy) * image[y0, x0 + 1]
        + (1 - dx) * dy * image[y0 + 1, x0]
        + dx * dy * image[y0 + 1, x0 + 1]
    )


def _quadratic_peak_offset(y_minus: float, y0: float, y_plus: float) -> float:
    denominator = y_minus - 2.0 * y0 + y_plus
    if abs(denominator) < 1e-12:
        return 0.0
    return float(np.clip(0.5 * (y_minus - y_plus) / denominator, -1.0, 1.0))


def _clean_binary(binary: np.ndarray, min_area: float, max_area: float) -> np.ndarray:
    kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel3)
    number, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    filtered = np.zeros_like(cleaned)
    for index in range(1, number):
        area = float(stats[index, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area:
            filtered[labels == index] = 255
    return cv2.morphologyEx(filtered, cv2.MORPH_CLOSE, kernel5)


def _primary_contour(image_u8: np.ndarray) -> tuple[np.ndarray, str, dict[str, float]]:
    blurred = cv2.GaussianBlur(image_u8, (5, 5), 0)
    _, bright = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = cv2.bitwise_not(bright)
    h, w = image_u8.shape[:2]
    roi_area = float(h * w)
    min_area = max(30.0, roi_area * 0.003)
    max_area = roi_area * 0.86
    center = np.array([w / 2.0, h / 2.0])
    diagonal = max(1.0, float(np.hypot(w, h)))
    candidates: list[tuple[float, np.ndarray, str, dict[str, float]]] = []
    for polarity, binary in (("bright", bright), ("dark", dark)):
        cleaned = _clean_binary(binary, min_area, max_area)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if not min_area <= area <= max_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(contour)
            touches = bx <= 1 or by <= 1 or bx + bw >= w - 2 or by + bh >= h - 2
            if touches and area / roi_area > 0.30:
                continue
            moments = cv2.moments(contour)
            if abs(moments["m00"]) > 1e-9:
                centroid = np.array([moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]])
            else:
                centroid = np.mean(contour.reshape(-1, 2), axis=0)
            distance = float(np.linalg.norm(centroid - center) / diagonal)
            if distance > 0.45:
                continue
            hull_area = max(float(cv2.contourArea(cv2.convexHull(contour))), 1e-9)
            solidity = float(np.clip(area / hull_area, 0, 1))
            (_, _), (rw, rh), _ = cv2.minAreaRect(contour.astype(np.float32))
            rectangularity = float(np.clip(area / max(float(rw * rh), 1e-9), 0, 1))
            perimeter = max(float(cv2.arcLength(contour, True)), 1e-9)
            circularity = float(np.clip(4 * np.pi * area / perimeter**2, 0, 1))
            shape_score = 0.35 * circularity + 0.35 * rectangularity + 0.30 * solidity
            center_score = 1.0 / (1.0 + 7.0 * distance)
            border_score = 0.55 if touches else 1.0
            score = area * min(1.0, area / max(300.0, roi_area * 0.03)) * shape_score * center_score * border_score
            candidates.append((score, contour, polarity, {
                "area": area,
                "area_ratio": area / roi_area,
                "circularity": circularity,
                "rectangularity": rectangularity,
                "solidity": solidity,
            }))
    if not candidates:
        raise ValueError("ROI 内没有找到完整、可靠的主目标轮廓。")
    _, contour, polarity, diagnostics = max(candidates, key=lambda item: item[0])
    return contour.reshape(-1, 2).astype(np.float64), polarity, diagnostics


def _refine_edges(image: np.ndarray, contour: np.ndarray, params: CenterDetectionParameters) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    stride = max(1, len(points) // 1200)
    points = points[::stride]
    source = np.asarray(image, dtype=np.float32)
    blurred = cv2.GaussianBlur(source, (0, 0), params.gaussian_sigma_px) if params.gaussian_sigma_px > 0 else source
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    offsets = np.arange(-params.profile_half_width_px, params.profile_half_width_px + params.profile_step_px * 0.5, params.profile_step_px)
    refined, strengths = [], []
    h, w = source.shape[:2]
    for x, y in points:
        ix, iy = int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))
        magnitude = float(np.hypot(gx[iy, ix], gy[iy, ix]))
        if magnitude < params.min_gradient:
            continue
        nx, ny = float(gx[iy, ix] / magnitude), float(gy[iy, ix] / magnitude)
        samples = np.asarray([_bilinear(blurred, x + value * nx, y + value * ny) for value in offsets])
        if not np.all(np.isfinite(samples)):
            continue
        score = np.abs(np.gradient(samples, params.profile_step_px))
        index = int(np.argmax(score))
        if score[index] < params.min_gradient:
            continue
        sub = _quadratic_peak_offset(score[index - 1], score[index], score[index + 1]) if 0 < index < len(score) - 1 else 0.0
        distance = float(offsets[index] + sub * params.profile_step_px)
        refined.append((x + distance * nx, y + distance * ny))
        strengths.append(float(score[index]))
    return np.asarray(refined, dtype=np.float64), np.asarray(strengths, dtype=np.float64)


def huber_center(points: np.ndarray, params: CenterDetectionParameters) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Two-axis MAD standardized Huber location estimator."""
    points = np.asarray(points, dtype=np.float64)
    center = np.median(points, axis=0)
    mean_center = np.mean(points, axis=0)
    weights = np.ones(len(points), dtype=np.float64)
    iterations = 0
    for iterations in range(1, params.max_iterations + 1):
        residual = points - center
        median_residual = np.median(residual, axis=0)
        mad = np.median(np.abs(residual - median_residual), axis=0)
        scale = np.maximum(0.05, 1.4826 * mad)
        normalized = np.sqrt(np.sum(np.square(residual / scale), axis=1))
        weights = np.ones_like(normalized)
        weights[normalized > 4.5] = 0.0
        outside = normalized > params.huber_k
        soft = outside & (weights > 0)
        weights[soft] = params.huber_k / np.maximum(normalized[soft], 1e-12)
        if np.count_nonzero(weights) < 3:
            weights[:] = 1.0
        next_center = np.average(points, axis=0, weights=weights)
        if float(np.linalg.norm(next_center - center)) < params.convergence_px:
            center = next_center
            break
        center = next_center
    return center, weights, float(np.linalg.norm(center - mean_center)), iterations


def detect_robust_center(
    gray_full: np.ndarray,
    roi: ZStackRoi | tuple[int, int, int, int],
    parameters: CenterDetectionParameters | None = None,
) -> RobustCenterResult:
    params = parameters or CenterDetectionParameters()
    roi = roi if isinstance(roi, ZStackRoi) else ZStackRoi(*roi)
    roi = roi.clipped(gray_full.shape)
    crop = np.asarray(gray_full[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width])
    if min(crop.shape[:2]) < 12:
        raise ValueError("ROI 太小，无法识别中心。")
    image_u8 = _normalize_u8(crop)
    contrast = float(np.percentile(image_u8, 95) - np.percentile(image_u8, 5))
    contour, polarity, diagnostics = _primary_contour(image_u8)
    points, gradients = _refine_edges(crop, contour, params)
    if len(points) < params.min_edge_points:
        return RobustCenterResult(
            0.0, 0.0, points, np.zeros(len(points), bool), len(points), 0.0, 0.0, contrast, 0.0, polarity,
            "明暗双极性 Otsu → 主目标筛选 → Sobel 法向亚像素边缘 → MAD/Huber 稳健中心",
            Validity.INVALID, f"有效亚像素边缘点不足：{len(points)} < {params.min_edge_points}", diagnostics,
        )
    center, weights, shift, iterations = huber_center(points, params)
    inlier_mask = weights >= 0.5
    inlier_ratio = float(np.mean(inlier_mask))
    gradient_quality = float(np.clip(np.median(gradients) / max(np.percentile(gradients, 90), 1e-9), 0, 1))
    stability = float(np.clip(0.45 * inlier_ratio + 0.30 * min(1, len(points) / 180) + 0.25 * gradient_quality, 0, 1))
    validity = Validity.VALID if contrast >= 12 and inlier_ratio >= 0.55 and stability >= 0.55 else Validity.INVALID
    warning = "" if validity is Validity.VALID else "识别证据不足：请缩小 ROI、提高对比度或选择边界更完整的层。"
    full_points = points + np.array([roi.x, roi.y], dtype=float)
    diagnostics.update({"iterations": iterations, "median_gradient": float(np.median(gradients)), "roi": roi.as_tuple()})
    return RobustCenterResult(
        center_x_px=float(center[0] + roi.x),
        center_y_px=float(center[1] + roi.y),
        boundary_points_xy=full_points,
        inlier_mask=inlier_mask,
        edge_count=len(points),
        inlier_ratio=inlier_ratio,
        center_shift_px=shift,
        contrast=contrast,
        stability_score=stability,
        polarity=polarity,
        algorithm_path="明暗双极性 Otsu → 形态学清理 → 主目标评分 → Sobel 法向剖面 → 二次插值亚像素边缘 → 两轴 MAD 标准化 → Huber IRLS 稳健中心",
        validity=validity,
        warning=warning,
        diagnostics=diagnostics,
    )
