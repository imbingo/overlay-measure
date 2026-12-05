"""Data contracts for SOMA Z-stack analysis (ported from Z-stack Focus Analyzer V3.2.2)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np


class Validity(str, Enum):
    VALID = "Valid"
    INVALID = "Invalid"
    ERROR = "Error"


@dataclass(frozen=True)
class ZStackRoi:
    x: int
    y: int
    width: int
    height: int

    def clipped(self, shape: tuple[int, int]) -> "ZStackRoi":
        h, w = shape[:2]
        x0 = min(max(0, int(self.x)), max(0, w - 1))
        y0 = min(max(0, int(self.y)), max(0, h - 1))
        x1 = min(w, max(x0 + 1, int(self.x + self.width)))
        y1 = min(h, max(y0 + 1, int(self.y + self.height)))
        return ZStackRoi(x0, y0, x1 - x0, y1 - y0)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.width, self.height


@dataclass(frozen=True)
class DatasetIdentity:
    source_directory: Path
    ordered_files: tuple[Path, ...]
    image_shape: tuple[int, int]
    dtype: str
    source_hash: str


@dataclass(frozen=True)
class ZStackParameters:
    z_start_um: float = 0.0
    z_step_um: float = 1.0
    pixel_size_x_um: float = 1.0
    pixel_size_y_um: float = 1.0
    grid_px: int = 4
    projection_method: str = "ZEN MIP"  # "ZEN MIP" | "Gaussian EDF" | "峰值高度"
    focus_source: str = "共聚焦强度"  # "共聚焦强度" | "清晰度"
    z_refinement: str = "高斯"  # "离散峰值" | "抛物线" | "高斯" | "高斯（谷）"
    r2_min: float = 0.0
    residual_sigma: float = 3.0
    spike_sigma: float = 4.0
    spike_max_cluster: int = 6
    roi: ZStackRoi | None = None
    exclude_rois: tuple[ZStackRoi, ...] = ()


@dataclass
class ProjectionResult:
    image: np.ndarray
    kind: str
    label: str
    formula: str
    full_resolution: bool
    validity: Validity = Validity.VALID
    warning: str = ""


@dataclass
class FocusAnalysisResult:
    rows: list[dict[str, Any]]
    z_values_um: np.ndarray
    signal_values: np.ndarray
    fitted_z_um: np.ndarray
    fitted_values: np.ndarray
    focus_z_um: float
    best_layer_index: int
    signal_key: str
    signal_label: str
    refinement: str
    fit_method: str
    r2: float = np.nan
    warning: str = ""


@dataclass
class HeightMapResult:
    height_map: np.ndarray
    height_filled_map: np.ndarray
    plane_map: np.ndarray
    residual_map: np.ndarray
    x_um: np.ndarray
    y_um: np.ndarray
    statistics: dict[str, Any]
    optical_image: np.ndarray  # Full-resolution optical texture (ZEN MIP or upsampled EDF)
    projection: ProjectionResult | None = None
    validity: Validity = Validity.VALID
    warning: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class RobustCenterResult:
    center_x_px: float
    center_y_px: float
    boundary_points_xy: np.ndarray
    inlier_mask: np.ndarray
    edge_count: int
    inlier_ratio: float
    center_shift_px: float
    contrast: float
    stability_score: float
    polarity: str
    algorithm_path: str
    validity: Validity
    warning: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)
