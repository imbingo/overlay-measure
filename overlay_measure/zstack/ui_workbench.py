"""Native PySide6 Z-stack workbench dialog for SOMA (zero matplotlib/scipy dependency).

Provides:
  1. FOV topography & Sensofar-style optical texture + height heatmap fusion
  2. Focus Z localization (confocal intensity / Laplacian clarity + parabolic/Gaussian fit)
  3. ROI subpixel robust center & layer-by-layer Z drift tracking
  4. Direct handoff of ZEN MIP / Gaussian EDF / Z-slice into SOMA main canvases
"""
from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, Qt, QThread, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from copy import deepcopy

from ..models import DetectionParams, ImageData
from ..theme import manager as theme_manager, ui_color
from .export import export_zstack_bundle
from .focus_core import (
    AnalysisCancelled,
    analyze_center_drift,
    analyze_focus_layers,
    build_height_map,
    detect_soma_center,
    normalize_to_255,
)
from .image_io import compute_zen_mip, discover_zstack, discover_zstack_from_paths, read_gray
from .models import (
    DatasetIdentity,
    FocusAnalysisResult,
    HeightMapResult,
    RobustCenterResult,
    Validity,
    ZStackParameters,
    ZStackRoi,
)
from .rendering import (
    COLORMAP_OPTIONS,
    RenderedTopography,
    colormap_lut_rgb,
    render_topography_view,
    sample_topography_at_pixel,
)


class ZStackWorker(QThread):
    """Background worker thread for Z-stack I/O and numerical analysis."""

    progress = Signal(int, str)
    finished_task = Signal(str, object)
    failed_task = Signal(str, str)

    def __init__(self, task_name: str, fn, *args, **kwargs):
        super().__init__()
        self.task_name = task_name
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            kwargs = dict(self._kwargs)
            if kwargs.pop("_pass_cancel", False):
                kwargs["cancel_event"] = self.cancel_event
            if kwargs.pop("_pass_progress", False):
                kwargs["progress_callback"] = lambda pct, msg: self.progress.emit(int(pct), str(msg))
            result = self._fn(*self._args, **kwargs)
            if self.cancel_event.is_set():
                self.failed_task.emit(self.task_name, "已取消")
                return
            self.finished_task.emit(self.task_name, result)
        except AnalysisCancelled:
            self.failed_task.emit(self.task_name, "已取消")
        except Exception as exc:
            self.failed_task.emit(self.task_name, str(exc))


class ZStackImageCanvas(QWidget):
    """Interactive zoom/pan/ROI canvas with optional Sensofar calibrated μm colorbar."""

    pixelHovered = Signal(float, float)
    roiChanged = Signal(object)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumSize(300, 200)
        self.setMouseTracking(True)
        self._qimage: Optional[QImage] = None
        self._rgb_ref: Optional[np.ndarray] = None
        self._img_w = 0
        self._img_h = 0

        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._fit_pending = True
        self._user_zoomed = False

        self._roi_draw_mode = False
        self._roi: Optional[ZStackRoi] = None
        self._roi_shape = "Rectangle"
        self._roi_inner_ratio = 0.60
        self._drag_origin_img: Optional[QPointF] = None
        self._drag_current_img: Optional[QPointF] = None
        self._roi_edit_mode: Optional[str] = None  # "move" | "tl" | "tr" | "bl" | "br"
        self._roi_edit_start_img = QPointF(0.0, 0.0)
        self._roi_edit_initial: Optional[ZStackRoi] = None
        self._panning = False
        self._pan_moved = False
        self._pan_start_pos = QPointF(0.0, 0.0)
        self._pan_start_offset = QPointF(0.0, 0.0)

        self._center_result: Optional[RobustCenterResult] = None
        self._colorbar: Optional[Tuple[float, float, str, str]] = None  # (z_min, z_max, cmap_key, unit_label)
        self._placeholder = "点击左上角「导入文件夹」或「使用主页面批量图」开始分析"

    def set_roi_shape(self, roi_shape: str, inner_ratio: Optional[float] = None) -> None:
        self._roi_shape = str(roi_shape or "Rectangle")
        if inner_ratio is not None:
            self._roi_inner_ratio = float(np.clip(inner_ratio, 0.0, 0.95))
        self.update()

    def set_rgb_image(self, rgb: np.ndarray, *, reset_view: bool = False) -> None:
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        if arr.ndim == 2:
            arr = np.ascontiguousarray(np.repeat(arr[:, :, None], 3, axis=2))
        h, w = arr.shape[:2]
        self._rgb_ref = arr
        self._qimage = QImage(arr.data, w, h, w * 3, QImage.Format_RGB888)
        size_changed = (w != self._img_w) or (h != self._img_h)
        self._img_w, self._img_h = w, h
        if reset_view or size_changed:
            self._fit_pending = True
            self._user_zoomed = False
        self.update()

    def set_gray_image(self, gray: np.ndarray, *, reset_view: bool = False) -> None:
        u8 = normalize_to_255(gray)
        self.set_rgb_image(u8, reset_view=reset_view)

    def set_colorbar(self, z_min: float, z_max: float, colormap_key: str, unit_label: str) -> None:
        was_none = self._colorbar is None
        self._colorbar = (float(z_min), float(z_max), str(colormap_key), str(unit_label))
        if was_none and not self._user_zoomed:
            self._fit_pending = True
        self.update()

    def clear_colorbar(self) -> None:
        if self._colorbar is not None:
            self._colorbar = None
            if not self._user_zoomed:
                self._fit_pending = True
            self.update()

    def set_roi_draw_mode(self, enabled: bool) -> None:
        self._roi_draw_mode = bool(enabled)
        self.setCursor(Qt.CrossCursor if enabled else Qt.ArrowCursor)

    def set_roi(self, roi: Optional[ZStackRoi]) -> None:
        self._roi = roi
        self.update()

    def set_center_overlay(self, center: Optional[RobustCenterResult]) -> None:
        self._center_result = center
        self.update()

    def fit_to_view(self) -> None:
        if self._img_w <= 0 or self._img_h <= 0:
            return
        vp = self._viewport_rect()
        if vp.width() <= 10 or vp.height() <= 10:
            return
        scale = min(vp.width() / self._img_w, vp.height() / self._img_h)
        self._zoom = max(0.05, scale)
        draw_w = self._img_w * self._zoom
        draw_h = self._img_h * self._zoom
        self._pan = QPointF(
            vp.left() + (vp.width() - draw_w) * 0.5,
            vp.top() + (vp.height() - draw_h) * 0.5,
        )
        self._fit_pending = False
        self._user_zoomed = False
        self.update()

    def _viewport_rect(self) -> QRectF:
        right_pad = 92.0 if self._colorbar is not None else 12.0
        return QRectF(12.0, 12.0, max(20.0, self.width() - 12.0 - right_pad), max(20.0, self.height() - 24.0))

    def _widget_to_image(self, pos: QPointF) -> QPointF:
        return QPointF((pos.x() - self._pan.x()) / max(self._zoom, 1e-6), (pos.y() - self._pan.y()) / max(self._zoom, 1e-6))

    def _image_to_widget(self, pt: QPointF) -> QPointF:
        return QPointF(self._pan.x() + pt.x() * self._zoom, self._pan.y() + pt.y() * self._zoom)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if (self._fit_pending or not self._user_zoomed) and self._img_w > 0:
            self.fit_to_view()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._qimage is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.18 if delta > 0 else 1.0 / 1.18
        pos = event.position()
        before = self._widget_to_image(pos)
        self._zoom = float(np.clip(self._zoom * factor, 0.05, 40.0))
        self._pan = QPointF(pos.x() - before.x() * self._zoom, pos.y() - before.y() * self._zoom)
        self._fit_pending = False
        self._user_zoomed = True
        self.update()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton and self._qimage is not None:
            self.fit_to_view()

    def _roi_widget_rect(self) -> Optional[QRectF]:
        if self._roi is None:
            return None
        tl = self._image_to_widget(QPointF(self._roi.x, self._roi.y))
        br = self._image_to_widget(QPointF(self._roi.x + self._roi.width, self._roi.y + self._roi.height))
        return QRectF(tl, br)

    def _hit_test_roi_handle(self, pos: QPointF) -> Optional[str]:
        rect = self._roi_widget_rect()
        if rect is None:
            return None
        tol = 9.0
        corners = (
            ("tl", rect.topLeft()),
            ("tr", rect.topRight()),
            ("bl", rect.bottomLeft()),
            ("br", rect.bottomRight()),
        )
        for name, pt in corners:
            if abs(pos.x() - pt.x()) <= tol and abs(pos.y() - pt.y()) <= tol:
                return name
        if rect.contains(pos):
            return "move"
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._qimage is None:
            return
        pos = event.position()
        if event.button() == Qt.LeftButton and self._roi_draw_mode:
            pt = self._widget_to_image(pos)
            self._drag_origin_img = pt
            self._drag_current_img = pt
            self.update()
            return
        if event.button() == Qt.LeftButton and self._roi is not None:
            hit = self._hit_test_roi_handle(pos)
            if hit is not None:
                self._roi_edit_mode = hit
                self._roi_edit_start_img = self._widget_to_image(pos)
                self._roi_edit_initial = self._roi
                self.update()
                return
        if event.button() in (Qt.LeftButton, Qt.MiddleButton):
            self._panning = True
            self._pan_moved = False
            self._pan_start_pos = pos
            self._pan_start_offset = QPointF(self._pan)
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._qimage is None:
            return
        pos = event.position()
        img_pt = self._widget_to_image(pos)
        if self._drag_origin_img is not None:
            self._drag_current_img = img_pt
            self.update()
        elif self._roi_edit_mode is not None and self._roi_edit_initial is not None:
            r0 = self._roi_edit_initial
            dx = img_pt.x() - self._roi_edit_start_img.x()
            dy = img_pt.y() - self._roi_edit_start_img.y()
            x0, y0, x1, y1 = float(r0.x), float(r0.y), float(r0.x + r0.width), float(r0.y + r0.height)
            if self._roi_edit_mode == "move":
                w, h = x1 - x0, y1 - y0
                nx0 = float(np.clip(x0 + dx, 0.0, max(0.0, self._img_w - w)))
                ny0 = float(np.clip(y0 + dy, 0.0, max(0.0, self._img_h - h)))
                self._roi = ZStackRoi(int(round(nx0)), int(round(ny0)), int(round(w)), int(round(h))).clipped((self._img_h, self._img_w))
            else:
                if "l" in self._roi_edit_mode:
                    x0 = min(x1 - 8.0, max(0.0, x0 + dx))
                if "r" in self._roi_edit_mode:
                    x1 = max(x0 + 8.0, min(float(self._img_w), x1 + dx))
                if "t" in self._roi_edit_mode:
                    y0 = min(y1 - 8.0, max(0.0, y0 + dy))
                if "b" in self._roi_edit_mode:
                    y1 = max(y0 + 8.0, min(float(self._img_h), y1 + dy))
                self._roi = ZStackRoi(int(round(x0)), int(round(y0)), int(round(x1 - x0)), int(round(y1 - y0))).clipped((self._img_h, self._img_w))
            self.update()
        elif self._panning:
            delta = pos - self._pan_start_pos
            if self._pan_moved or (abs(delta.x()) + abs(delta.y())) >= 3.0:
                self._pan_moved = True
                self._pan = self._pan_start_offset + delta
                self._fit_pending = False
                self._user_zoomed = True
                self.update()
        elif not self._roi_draw_mode:
            hit = self._hit_test_roi_handle(pos)
            if hit in ("tl", "br"):
                self.setCursor(Qt.SizeFDiagCursor)
            elif hit in ("tr", "bl"):
                self.setCursor(Qt.SizeBDiagCursor)
            elif hit == "move":
                self.setCursor(Qt.SizeAllCursor)
            else:
                self.setCursor(Qt.ArrowCursor)

        if 0.0 <= img_pt.x() < self._img_w and 0.0 <= img_pt.y() < self._img_h:
            self.pixelHovered.emit(float(img_pt.x()), float(img_pt.y()))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_origin_img is not None and self._drag_current_img is not None:
            p0 = self._drag_origin_img
            p1 = self._drag_current_img
            self._drag_origin_img = None
            self._drag_current_img = None
            x0 = int(round(min(p0.x(), p1.x())))
            y0 = int(round(min(p0.y(), p1.y())))
            x1 = int(round(max(p0.x(), p1.x())))
            y1 = int(round(max(p0.y(), p1.y())))
            if (x1 - x0) >= 8 and (y1 - y0) >= 8:
                roi = ZStackRoi(x0, y0, x1 - x0, y1 - y0).clipped((self._img_h, self._img_w))
                self._roi = roi
                self.roiChanged.emit(roi)
            self.update()
        if self._roi_edit_mode is not None:
            self._roi_edit_mode = None
            self._roi_edit_initial = None
            if self._roi is not None:
                self.roiChanged.emit(self._roi)
            self.update()
        if self._panning:
            self._panning = False
            self.setCursor(Qt.CrossCursor if self._roi_draw_mode else Qt.ArrowCursor)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, self._zoom < 3.0)

        bg = QColor(ui_color("#F5F7FA", "background", self))
        border = QColor(ui_color("#DDE3EA", "border-color", self))
        painter.fillRect(self.rect(), bg)
        painter.setPen(QPen(border, 1.0))
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 6, 6)

        if self._qimage is None:
            painter.setPen(QColor(ui_color("#68717D", "color", self)))
            painter.drawText(self.rect(), Qt.AlignCenter, self._placeholder)
            return

        if self._fit_pending:
            self.fit_to_view()

        vp = self._viewport_rect()
        painter.save()
        painter.setClipRect(vp)
        target = QRectF(self._pan.x(), self._pan.y(), self._img_w * self._zoom, self._img_h * self._zoom)
        painter.drawImage(target, self._qimage)

        # Active ROI or drag preview
        roi_to_draw = None
        if self._drag_origin_img is not None and self._drag_current_img is not None:
            p0 = self._image_to_widget(self._drag_origin_img)
            p1 = self._image_to_widget(self._drag_current_img)
            roi_to_draw = QRectF(p0, p1).normalized()
        elif self._roi is not None:
            roi_to_draw = self._roi_widget_rect()

        if roi_to_draw is not None:
            pen = QPen(QColor("#00D4FF"), 1.8, Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(0, 212, 255, 22))
            if self._roi_shape in {"Circle", "Annulus", "Caliper Circle"}:
                cx = roi_to_draw.center().x()
                cy = roi_to_draw.center().y()
                r_out = 0.5 * min(roi_to_draw.width(), roi_to_draw.height())
                painter.drawEllipse(QPointF(cx, cy), r_out, r_out)
                if self._roi_shape in {"Annulus", "Caliper Circle"}:
                    painter.setBrush(Qt.NoBrush)
                    painter.drawEllipse(QPointF(cx, cy), r_out * self._roi_inner_ratio, r_out * self._roi_inner_ratio)
            elif self._roi_shape == "Ellipse":
                painter.drawEllipse(roi_to_draw)
            else:
                painter.drawRect(roi_to_draw)
            # 4 corner drag handles for direct resize (matching SOMA main canvas UX)
            if self._drag_origin_img is None:
                painter.setPen(QPen(QColor("#0F172A"), 1.0))
                painter.setBrush(QColor("#22D3EE"))
                for pt in (roi_to_draw.topLeft(), roi_to_draw.topRight(), roi_to_draw.bottomLeft(), roi_to_draw.bottomRight()):
                    painter.drawRect(QRectF(pt.x() - 3.5, pt.y() - 3.5, 7.0, 7.0))

        # Robust center overlay
        if self._center_result is not None and self._center_result.validity is Validity.VALID:
            pts = self._center_result.boundary_points_xy
            mask = self._center_result.inlier_mask
            if pts.size:
                step = max(1, len(pts) // 360)
                for idx in range(0, len(pts), step):
                    wp = self._image_to_widget(QPointF(float(pts[idx, 0]), float(pts[idx, 1])))
                    color = QColor("#22C55E") if bool(mask[idx]) else QColor("#EF4444")
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(color)
                    painter.drawEllipse(wp, 2.2, 2.2)
            cp = self._image_to_widget(QPointF(self._center_result.center_x_px, self._center_result.center_y_px))
            painter.setPen(QPen(QColor("#00E5FF"), 2.0))
            painter.drawLine(QPointF(cp.x() - 10, cp.y()), QPointF(cp.x() + 10, cp.y()))
            painter.drawLine(QPointF(cp.x(), cp.y() - 10), QPointF(cp.x(), cp.y() + 10))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(cp, 5.0, 5.0)
        painter.restore()

        # Right-hand Sensofar μm Colorbar
        if self._colorbar is not None:
            self._paint_colorbar(painter, vp)

    def _paint_colorbar(self, painter: QPainter, vp: QRectF) -> None:
        z_min, z_max, cmap_key, unit_label = self._colorbar
        bar_x = int(vp.right() + 16)
        bar_w = 14
        bar_top = int(vp.top() + 26)
        bar_h = max(60, int(vp.height() - 40))

        lut = colormap_lut_rgb(cmap_key)
        grad = QLinearGradient(0, bar_top + bar_h, 0, bar_top)
        for stop_idx in range(0, 256, 16):
            r, g, b = int(lut[stop_idx, 0]), int(lut[stop_idx, 1]), int(lut[stop_idx, 2])
            grad.setColorAt(stop_idx / 255.0, QColor(r, g, b))
        r, g, b = int(lut[255, 0]), int(lut[255, 1]), int(lut[255, 2])
        grad.setColorAt(1.0, QColor(r, g, b))

        painter.setPen(QPen(QColor(ui_color("#C5CDD8", "border-color", self)), 1.0))
        painter.setBrush(grad)
        painter.drawRoundedRect(QRect(bar_x, bar_top, bar_w, bar_h), 3, 3)

        text_color = QColor(ui_color("#374151", "color", self))
        painter.setPen(text_color)
        font = QFont(self.font())
        font.setPointSize(8)
        painter.setFont(font)

        # Unit header
        painter.drawText(QRect(bar_x - 8, int(vp.top()), 78, 20), Qt.AlignLeft | Qt.AlignVCenter, unit_label)

        # 5 ticks from high to low
        for idx in range(5):
            frac = idx / 4.0
            val = z_max - frac * (z_max - z_min)
            y_pos = int(bar_top + frac * bar_h)
            painter.drawLine(bar_x + bar_w, y_pos, bar_x + bar_w + 4, y_pos)
            painter.drawText(
                QRect(bar_x + bar_w + 6, y_pos - 8, 52, 16),
                Qt.AlignLeft | Qt.AlignVCenter,
                f"{val:.2f}",
            )


class ZStackCurveWidget(QWidget):
    """Lightweight native QPainter 2D plot for Focus Z curves and Center Drift curves."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(185)
        self._mode = "empty"
        self._focus_result: Optional[FocusAnalysisResult] = None
        self._drift_rows: List[dict] = []

    def set_focus_result(self, result: Optional[FocusAnalysisResult]) -> None:
        self._focus_result = result
        self._mode = "focus" if result is not None else "empty"
        self.update()

    def set_drift_rows(self, rows: List[dict]) -> None:
        self._drift_rows = list(rows)
        self._mode = "drift" if rows else "empty"
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        bg = QColor(ui_color("#FFFFFF", "background", self))
        border = QColor(ui_color("#DDE3EA", "border-color", self))
        grid_c = QColor(ui_color("#EDF1F5", "border-color", self))
        text_c = QColor(ui_color("#374151", "color", self))
        muted_c = QColor(ui_color("#68717D", "color", self))

        painter.fillRect(self.rect(), bg)
        painter.setPen(QPen(border, 1.0))
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 6, 6)

        if self._mode == "empty":
            painter.setPen(muted_c)
            painter.drawText(self.rect(), Qt.AlignCenter, "运行分析后将在此显示焦面 / 中心漂移曲线")
            return

        plot_rect = QRectF(58, 24, max(40, self.width() - 80), max(40, self.height() - 52))

        if self._mode == "focus" and self._focus_result is not None:
            res = self._focus_result
            z = res.z_values_um
            y = res.signal_values
            if z.size == 0:
                return
            all_y = [y]
            if res.fitted_values.size:
                all_y.append(res.fitted_values)
            y_cat = np.concatenate(all_y)
            y_fin = y_cat[np.isfinite(y_cat)]
            if y_fin.size == 0:
                return
            x_min, x_max = float(np.min(z)), float(np.max(z))
            if x_max <= x_min:
                x_max = x_min + 1.0
            y_min, y_max = float(np.min(y_fin)), float(np.max(y_fin))
            pad = max((y_max - y_min) * 0.12, 1e-3)
            y_min -= pad
            y_max += pad

            self._draw_axes(painter, plot_rect, x_min, x_max, y_min, y_max, "Z (μm)", res.signal_label, grid_c, text_c, muted_c)

            def to_px(xv: float, yv: float) -> QPointF:
                px = plot_rect.left() + (xv - x_min) / (x_max - x_min) * plot_rect.width()
                py = plot_rect.bottom() - (yv - y_min) / (y_max - y_min) * plot_rect.height()
                return QPointF(px, py)

            # Measured polyline
            path = QPainterPath()
            for i, (xv, yv) in enumerate(zip(z, y)):
                if not np.isfinite(yv):
                    continue
                pt = to_px(float(xv), float(yv))
                if i == 0:
                    path.moveTo(pt)
                else:
                    path.lineTo(pt)
            painter.setPen(QPen(QColor("#2563EB"), 1.8))
            painter.drawPath(path)

            # Measured points
            painter.setBrush(QColor("#2563EB"))
            painter.setPen(Qt.NoPen)
            for xv, yv in zip(z, y):
                if np.isfinite(yv):
                    painter.drawEllipse(to_px(float(xv), float(yv)), 3.0, 3.0)

            # Fitted curve
            if res.fitted_z_um.size and res.fitted_values.size:
                fpath = QPainterPath()
                started = False
                for xv, yv in zip(res.fitted_z_um, res.fitted_values):
                    if not np.isfinite(yv):
                        continue
                    pt = to_px(float(xv), float(yv))
                    if not started:
                        fpath.moveTo(pt)
                        started = True
                    else:
                        fpath.lineTo(pt)
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor("#F97316"), 1.8, Qt.DashLine))
                painter.drawPath(fpath)

            # Focus Z vertical marker
            fx = to_px(res.focus_z_um, y_min).x()
            painter.setPen(QPen(QColor("#10B981"), 1.6, Qt.DashDotLine))
            painter.drawLine(QPointF(fx, plot_rect.top()), QPointF(fx, plot_rect.bottom()))
            painter.setPen(QColor("#10B981"))
            painter.drawText(
                QRectF(min(fx + 5, plot_rect.right() - 120), plot_rect.top() + 2, 120, 18),
                Qt.AlignLeft | Qt.AlignVCenter,
                f"焦面 Z = {res.focus_z_um:.3f} μm",
            )
            return

        if self._mode == "drift" and self._drift_rows:
            valid = [r for r in self._drift_rows if r.get("valid")]
            if not valid:
                return
            z = np.asarray([float(r["z_um"]) for r in valid], dtype=np.float64)
            dx = np.asarray([float(r["dx_um"]) for r in valid], dtype=np.float64)
            dy = np.asarray([float(r["dy_um"]) for r in valid], dtype=np.float64)
            dr = np.asarray([float(r["dr_um"]) for r in valid], dtype=np.float64)

            x_min, x_max = float(np.min(z)), float(np.max(z))
            if x_max <= x_min:
                x_max = x_min + 1.0
            y_all = np.concatenate([dx, dy, dr])
            y_min, y_max = float(np.min(y_all)), float(np.max(y_all))
            pad = max((y_max - y_min) * 0.15, 0.05)
            y_min -= pad
            y_max += pad

            self._draw_axes(painter, plot_rect, x_min, x_max, y_min, y_max, "Z (μm)", "中心漂移 (μm，Y向上为正)", grid_c, text_c, muted_c)

            def to_px(xv: float, yv: float) -> QPointF:
                px = plot_rect.left() + (xv - x_min) / (x_max - x_min) * plot_rect.width()
                py = plot_rect.bottom() - (yv - y_min) / (y_max - y_min) * plot_rect.height()
                return QPointF(px, py)

            series = [
                ("Δx", dx, QColor("#2563EB")),
                ("Δy", dy, QColor("#10B981")),
                ("Δr", dr, QColor("#F97316")),
            ]
            legend_x = plot_rect.right() - 150
            for label, vals, color in series:
                path = QPainterPath()
                for i, (xv, yv) in enumerate(zip(z, vals)):
                    pt = to_px(float(xv), float(yv))
                    if i == 0:
                        path.moveTo(pt)
                    else:
                        path.lineTo(pt)
                painter.setPen(QPen(color, 1.8))
                painter.setBrush(Qt.NoBrush)
                painter.drawPath(path)

                painter.setPen(color)
                painter.drawText(QRectF(legend_x, 4, 46, 18), Qt.AlignLeft | Qt.AlignVCenter, f"— {label}")
                legend_x += 48

    def _draw_axes(
        self,
        painter: QPainter,
        rect: QRectF,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        x_label: str,
        y_label: str,
        grid_c: QColor,
        text_c: QColor,
        muted_c: QColor,
    ) -> None:
        font = QFont(self.font())
        font.setPointSize(8)
        painter.setFont(font)

        for i in range(5):
            frac = i / 4.0
            y = rect.top() + frac * rect.height()
            painter.setPen(QPen(grid_c, 1.0))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            val = y_max - frac * (y_max - y_min)
            painter.setPen(muted_c)
            painter.drawText(QRectF(4, y - 8, 50, 16), Qt.AlignRight | Qt.AlignVCenter, f"{val:.2f}")

        for i in range(5):
            frac = i / 4.0
            x = rect.left() + frac * rect.width()
            painter.setPen(QPen(grid_c, 1.0))
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            val = x_min + frac * (x_max - x_min)
            painter.setPen(muted_c)
            painter.drawText(QRectF(x - 26, rect.bottom() + 3, 52, 16), Qt.AlignCenter, f"{val:.1f}")

        painter.setPen(text_c)
        painter.drawText(QRectF(rect.left(), 4, 220, 18), Qt.AlignLeft | Qt.AlignVCenter, y_label)
        painter.drawText(QRectF(rect.right() - 60, rect.bottom() + 14, 60, 16), Qt.AlignRight | Qt.AlignVCenter, x_label)


def _make_kpi_card(title: str, parent: Optional[QWidget] = None) -> Tuple[QFrame, QLabel]:
    card = QFrame(parent)
    card.setObjectName("zstackKpiCard")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(10, 6, 10, 6)
    layout.setSpacing(2)
    cap = QLabel(title)
    cap.setObjectName("statusCaption")
    val = QLabel("—")
    val.setStyleSheet("font-size: 14px; font-weight: 600;")
    layout.addWidget(cap)
    layout.addWidget(val)
    return card, val


class ZStackWorkbenchDialog(QDialog):
    """Non-modal SOMA Z-stack analysis & Sensofar height-fusion workbench."""

    imageSentToMain = Signal(str, object)  # (layer: "upper"|"lower", ImageData)

    def __init__(self, main_window=None, parent: Optional[QWidget] = None):
        super().__init__(parent or main_window)
        self.main_window = main_window
        self.setWindowTitle("SOMA · Z-stack 焦面与高度融合分析")
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint | Qt.WindowCloseButtonHint)
        self.setMinimumSize(860, 560)
        from PySide6.QtWidgets import QApplication, QSizePolicy

        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            w = min(1160, max(860, avail.width() - 80))
            h = min(740, max(560, avail.height() - 80))
            self.resize(w, h)
        else:
            self.resize(1120, 700)
        self.setModal(False)
        self._size_policy_cls = QSizePolicy

        self._dataset: Optional[DatasetIdentity] = None
        self._mip_image: Optional[np.ndarray] = None
        self._current_layer_image: Optional[np.ndarray] = None
        self._showing_mip = True
        self._height_result: Optional[HeightMapResult] = None
        self._rendered_topography: Optional[RenderedTopography] = None
        self._focus_result: Optional[FocusAnalysisResult] = None
        self._drift_rows: List[dict] = []
        self._center_result: Optional[RobustCenterResult] = None
        self._roi: Optional[ZStackRoi] = None
        self._soma_roi = None
        self._worker: Optional[ZStackWorker] = None

        self._build_ui()
        self._sync_pixel_sizes_from_main(notify=False)
        self.refresh_batch_import_button()
        theme_manager().register(self)
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

    def _build_ui(self) -> None:
        self.setStyleSheet(
            """
            QDialog { background: #F5F7FA; }
            QFrame#zstackTopBar { background: #FFFFFF; border: 1px solid #E0E4E9; border-radius: 8px; }
            QFrame#zstackSidebar { background: #FFFFFF; border: 1px solid #E0E4E9; border-radius: 8px; }
            QFrame#zstackKpiCard { background: #FFFFFF; border: 1px solid #E0E4E9; border-radius: 7px; }
            QLabel#statusCaption { color: #68717D; font-size: 11px; }
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 6)
        root.setSpacing(6)

        # --- Top Bar ---
        top_bar = QFrame()
        top_bar.setObjectName("zstackTopBar")
        top_row = QHBoxLayout(top_bar)
        top_row.setContentsMargins(8, 6, 8, 6)
        top_row.setSpacing(6)

        self.import_dir_btn = QPushButton("导入文件夹")
        self.import_dir_btn.setObjectName("primaryButton")
        self.import_dir_btn.setToolTip("从本地选择一个包含 Z-stack 切片图像的文件夹")
        self.import_dir_btn.clicked.connect(self.prompt_import_folder)

        self.use_batch_btn = QPushButton("使用主页面批量图")
        self.use_batch_btn.setEnabled(False)
        self.use_batch_btn.clicked.connect(self.load_from_main_batch)

        self.dataset_badge = QLabel("未加载数据集")
        self.dataset_badge.setObjectName("statusCaption")
        self.dataset_badge.setMinimumWidth(40)
        self.dataset_badge.setSizePolicy(self._size_policy_cls.Ignored, self._size_policy_cls.Preferred)

        self.prev_layer_btn = QToolButton()
        self.prev_layer_btn.setText("‹")
        self.prev_layer_btn.setFocusPolicy(Qt.NoFocus)
        self.prev_layer_btn.setToolTip("切换到上一层切片（支持 ← / ↑ 键）")
        self.prev_layer_btn.clicked.connect(lambda: self._step_layer(-1))
        self.layer_spin = QSpinBox()
        self.layer_spin.setPrefix("层 ")
        self.layer_spin.setRange(1, 1)
        self.layer_spin.setEnabled(False)
        self.layer_spin.valueChanged.connect(self._on_layer_changed)
        self.next_layer_btn = QToolButton()
        self.next_layer_btn.setText("›")
        self.next_layer_btn.setFocusPolicy(Qt.NoFocus)
        self.next_layer_btn.setToolTip("切换到下一层切片（支持 → / ↓ 键）")
        self.next_layer_btn.clicked.connect(lambda: self._step_layer(1))
        self.mip_toggle_btn = QPushButton("MIP")
        self.mip_toggle_btn.setCheckable(True)
        self.mip_toggle_btn.setChecked(True)
        self.mip_toggle_btn.setEnabled(False)
        self.mip_toggle_btn.setToolTip("在 ZEN 最大强度投影（MIP）与当前单层切片之间切换")
        self.mip_toggle_btn.clicked.connect(self._on_mip_toggled)

        self.send_main_btn = QToolButton()
        self.send_main_btn.setText("发送到主页面")
        self.send_main_btn.setPopupMode(QToolButton.InstantPopup)
        self.send_main_btn.setStyleSheet("padding-right: 18px;")
        self.send_main_btn.setEnabled(False)
        send_menu = QMenu(self.send_main_btn)
        send_menu.addAction("设为上层 / 单图", lambda: self.send_current_image_to_main("upper"))
        send_menu.addAction("设为下层图像", lambda: self.send_current_image_to_main("lower"))
        self.send_main_btn.setMenu(send_menu)

        self.export_btn = QPushButton("导出结果")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export_results)

        top_row.addWidget(self.import_dir_btn)
        top_row.addWidget(self.use_batch_btn)
        top_row.addWidget(self.dataset_badge, stretch=1)
        top_row.addWidget(self.prev_layer_btn)
        top_row.addWidget(self.layer_spin)
        top_row.addWidget(self.next_layer_btn)
        top_row.addWidget(self.mip_toggle_btn)
        top_row.addWidget(self.send_main_btn)
        top_row.addWidget(self.export_btn)
        root.addWidget(top_bar)

        # --- Main Splitter ---
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left/Center workspace
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(6)

        self.mode_tabs = QTabBar()
        self.mode_tabs.addTab("FOV 面型与高度叠加")
        self.mode_tabs.addTab("焦面 Z 定位")
        self.mode_tabs.addTab("ROI 中心与漂移")
        self.mode_tabs.currentChanged.connect(self._on_mode_tab_changed)
        center_layout.addWidget(self.mode_tabs)

        # FOV Sensofar overlay controls (visible in tab 0)
        self.fov_toolbar = QWidget()
        fov_row = QHBoxLayout(self.fov_toolbar)
        fov_row.setContentsMargins(2, 0, 2, 0)
        fov_row.setSpacing(6)
        fov_row.addWidget(QLabel("显示"))
        self.view_mode_combo = QComboBox()
        self.view_mode_combo.addItem("高度纹理融合 (Sensofar)", "sensofar_fusion")
        self.view_mode_combo.addItem("残差纹理融合 (去倾斜)", "residual_fusion")
        self.view_mode_combo.addItem("纯光学投影 (MIP/EDF)", "optical")
        self.view_mode_combo.addItem("纯高度热力图", "height")
        self.view_mode_combo.addItem("平面残差热力图", "residual")
        self.view_mode_combo.setMinimumWidth(145)
        self.view_mode_combo.currentIndexChanged.connect(self._refresh_topography_view)
        fov_row.addWidget(self.view_mode_combo)

        fov_row.addWidget(QLabel("透明"))
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(55)
        self.opacity_slider.setFixedWidth(92)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        self.opacity_label = QLabel("55%")
        self.opacity_label.setFixedWidth(32)
        fov_row.addWidget(self.opacity_slider)
        fov_row.addWidget(self.opacity_label)

        fov_row.addWidget(QLabel("色带"))
        self.colormap_combo = QComboBox()
        for key, label, _ in COLORMAP_OPTIONS:
            self.colormap_combo.addItem(label, key)
        self.colormap_combo.setMinimumWidth(115)
        self.colormap_combo.currentIndexChanged.connect(self._refresh_topography_view)
        fov_row.addWidget(self.colormap_combo)
        fov_row.addStretch(1)

        self.fit_view_btn = QPushButton("适应窗口")
        self.fit_view_btn.clicked.connect(lambda: self.canvas.fit_to_view())
        fov_row.addWidget(self.fit_view_btn)
        center_layout.addWidget(self.fov_toolbar)

        # 4 KPI Cards Row (dynamically updates per active tab)
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(6)
        self._kpi_cards: List[Tuple[QFrame, QLabel, QLabel]] = []
        for default_title in ("Rx 倾斜 (°)", "Ry 倾斜 (°)", "平面残差 PV (μm)", "平面残差 RMS (μm)"):
            card, val_lbl = _make_kpi_card(default_title)
            cap_lbl = card.findChild(QLabel, "statusCaption")
            self._kpi_cards.append((card, cap_lbl, val_lbl))
            kpi_row.addWidget(card, stretch=1)
        center_layout.addLayout(kpi_row)

        # Canvas + Curve splitter
        self.canvas = ZStackImageCanvas()
        self.canvas.pixelHovered.connect(self._on_canvas_hovered)
        self.canvas.roiChanged.connect(self._on_roi_changed)

        self.curve_widget = ZStackCurveWidget()
        self.curve_widget.setMinimumHeight(140)
        self.curve_widget.setVisible(False)

        self.view_splitter = QSplitter(Qt.Vertical)
        self.view_splitter.addWidget(self.canvas)
        self.view_splitter.addWidget(self.curve_widget)
        self.view_splitter.setStretchFactor(0, 3)
        self.view_splitter.setStretchFactor(1, 2)
        center_layout.addWidget(self.view_splitter, stretch=1)

        splitter.addWidget(center)

        # --- Right Compact Sidebar ---
        sidebar_frame = QFrame()
        sidebar_frame.setObjectName("zstackSidebar")
        sidebar_frame.setMinimumWidth(284)
        sidebar_frame.setMaximumWidth(324)
        sb_scroll = QScrollArea()
        sb_scroll.setWidgetResizable(True)
        sb_scroll.setFrameShape(QFrame.NoFrame)
        sb_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sb_inner = QWidget()
        sb_layout = QVBoxLayout(sb_inner)
        sb_layout.setContentsMargins(10, 8, 18, 8)
        sb_layout.setSpacing(6)

        sec1 = QLabel("标定与 Z 轴参数")
        sec1.setStyleSheet("font-weight: 600;")
        sb_layout.addWidget(sec1)

        cal_form = QFormLayout()
        cal_form.setSpacing(4)
        self.z_start_spin = QDoubleSpinBox()
        self.z_start_spin.setRange(-100000.0, 100000.0)
        self.z_start_spin.setDecimals(3)
        self.z_start_spin.setSuffix(" μm")
        self.z_step_spin = QDoubleSpinBox()
        self.z_step_spin.setRange(-1000.0, 1000.0)
        self.z_step_spin.setDecimals(4)
        self.z_step_spin.setValue(1.0)
        self.z_step_spin.setSuffix(" μm")
        self.px_x_spin = QDoubleSpinBox()
        self.px_x_spin.setRange(0.001, 1000.0)
        self.px_x_spin.setDecimals(4)
        self.px_x_spin.setValue(1.0)
        self.px_x_spin.setSuffix(" μm/px")
        self.px_y_spin = QDoubleSpinBox()
        self.px_y_spin.setRange(0.001, 1000.0)
        self.px_y_spin.setDecimals(4)
        self.px_y_spin.setValue(1.0)
        self.px_y_spin.setSuffix(" μm/px")
        cal_form.addRow("Z 起始", self.z_start_spin)
        cal_form.addRow("Z 步长", self.z_step_spin)
        cal_form.addRow("X 像素", self.px_x_spin)
        cal_form.addRow("Y 像素", self.px_y_spin)
        sb_layout.addLayout(cal_form)

        sec2 = QLabel("分析设置")
        sec2.setStyleSheet("font-weight: 600;")
        sb_layout.addWidget(sec2)

        ana_form = QFormLayout()
        ana_form.setSpacing(4)
        self.projection_combo = QComboBox()
        self.projection_combo.addItems(["ZEN MIP", "Gaussian EDF"])
        self.focus_source_combo = QComboBox()
        self.focus_source_combo.addItems(["共聚焦强度", "清晰度"])
        self.refinement_combo = QComboBox()
        self.refinement_combo.addItems(["高斯", "抛物线", "离散峰值", "高斯（谷）"])
        self.grid_px_spin = QSpinBox()
        self.grid_px_spin.setRange(1, 32)
        self.grid_px_spin.setValue(4)
        self.grid_px_spin.setSuffix(" px")
        ana_form.addRow("投影方式", self.projection_combo)
        ana_form.addRow("焦面判据", self.focus_source_combo)
        ana_form.addRow("亚层定位", self.refinement_combo)
        ana_form.addRow("FOV 网格", self.grid_px_spin)
        sb_layout.addLayout(ana_form)

        # SOMA Center & ROI controls
        sec3 = QLabel("ROI 与 SOMA 中心算法")
        sec3.setStyleSheet("font-weight: 600;")
        sb_layout.addWidget(sec3)

        soma_form = QFormLayout()
        soma_form.setSpacing(4)
        self.main_roi_combo = QComboBox()
        self.main_roi_combo.addItem("自定义 / 框选", None)
        self.main_roi_combo.setToolTip("直接复用 SOMA 主页面已经画好的精确 ROI（含内径比、角度、卡尺等配置）")
        self.main_roi_combo.currentIndexChanged.connect(self._on_main_roi_selected)
        self.soma_roi_type_combo = QComboBox()
        self.soma_roi_type_combo.addItem("稳健中心", "Robust Center")
        self.soma_roi_type_combo.addItem("区域中心", "Region Center")
        self.soma_roi_type_combo.addItem("圆拟合 (RANSAC)", "Circle")
        self.soma_roi_type_combo.addItem("径向卡尺圆", "Caliper Circle")
        self.soma_roi_type_combo.addItem("环形圆拟合", "Annulus")
        self.soma_roi_type_combo.addItem("椭圆拟合", "Ellipse")
        self.soma_roi_type_combo.addItem("矩形拟合", "Rectangle")
        self.soma_roi_type_combo.currentIndexChanged.connect(
            lambda *_: self.canvas.set_roi_shape(str(self.soma_roi_type_combo.currentData() or "Robust Center"))
        )
        self.soma_polarity_combo = QComboBox()
        self.soma_polarity_combo.addItem("自动", "Auto")
        self.soma_polarity_combo.addItem("亮目标", "Bright")
        self.soma_polarity_combo.addItem("暗目标", "Dark")
        soma_form.addRow("主页面 ROI", self.main_roi_combo)
        soma_form.addRow("检测算法", self.soma_roi_type_combo)
        soma_form.addRow("目标极性", self.soma_polarity_combo)
        sb_layout.addLayout(soma_form)

        roi_btns = QHBoxLayout()
        self.draw_roi_btn = QPushButton("框选 ROI")
        self.draw_roi_btn.setCheckable(True)
        self.draw_roi_btn.setToolTip("在画布上拖出 ROI；已有 ROI 可直接拖内部移动、拖四角手柄微调大小")
        self.draw_roi_btn.toggled.connect(self.canvas.set_roi_draw_mode)
        self.clear_roi_btn = QPushButton("清除")
        self.clear_roi_btn.clicked.connect(self.clear_roi)
        roi_btns.addWidget(self.draw_roi_btn)
        roi_btns.addWidget(self.clear_roi_btn)
        sb_layout.addLayout(roi_btns)

        self.sync_soma_params_btn = QPushButton("同步主页面参数与 ROI")
        self.sync_soma_params_btn.setToolTip("同步主页面当前的像素标定、边缘/拟合参数以及已绘制的 ROI 列表")
        self.sync_soma_params_btn.clicked.connect(lambda: self._sync_pixel_sizes_from_main(notify=True))
        sb_layout.addWidget(self.sync_soma_params_btn)

        self.soma_sync_summary_label = QLabel("未连接主页面（使用默认参数）")
        self.soma_sync_summary_label.setObjectName("statusCaption")
        self.soma_sync_summary_label.setWordWrap(True)
        sb_layout.addWidget(self.soma_sync_summary_label)

        self.roi_info_label = QLabel("当前 ROI：全图")
        self.roi_info_label.setObjectName("statusCaption")
        sb_layout.addWidget(self.roi_info_label)
        sb_layout.addStretch(1)

        sb_scroll.setWidget(sb_inner)

        # Fixed bottom action footer (always visible even on compact screens)
        footer = QWidget()
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(10, 6, 10, 10)
        footer_layout.setSpacing(6)

        self.run_analysis_btn = QPushButton("运行面型与高度叠加")
        self.run_analysis_btn.setObjectName("primaryButton")
        self.run_analysis_btn.setEnabled(False)
        self.run_analysis_btn.clicked.connect(self.run_active_analysis)
        footer_layout.addWidget(self.run_analysis_btn)

        sub_action_row = QHBoxLayout()
        sub_action_row.setSpacing(6)
        self.single_center_btn = QPushButton("单层中心")
        self.single_center_btn.setToolTip("使用当前 SOMA 算法计算当前显示层的目标中心")
        self.single_center_btn.setEnabled(False)
        self.single_center_btn.clicked.connect(self.run_single_layer_center)
        self.cancel_btn = QPushButton("取消任务")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_running_task)
        sub_action_row.addWidget(self.single_center_btn, stretch=1)
        sub_action_row.addWidget(self.cancel_btn, stretch=1)
        footer_layout.addLayout(sub_action_row)

        sf_layout = QVBoxLayout(sidebar_frame)
        sf_layout.setContentsMargins(0, 0, 0, 0)
        sf_layout.setSpacing(0)
        sf_layout.addWidget(sb_scroll, stretch=1)
        sf_layout.addWidget(footer, stretch=0)
        splitter.addWidget(sidebar_frame)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        root.addWidget(splitter, stretch=1)

        # --- Bottom Single-Line Status Bar ---
        bottom = QHBoxLayout()
        bottom.setContentsMargins(2, 0, 2, 0)
        bottom.setSpacing(10)
        self.hover_label = QLabel("移动鼠标查看 (X, Y) 坐标、光学灰度与高度 Z / 残差 ΔZ")
        self.hover_label.setObjectName("statusCaption")
        self.hover_label.setMinimumWidth(80)
        self.hover_label.setSizePolicy(self._size_policy_cls.Ignored, self._size_policy_cls.Preferred)
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(150)
        self.progress_bar.setFixedHeight(14)
        self.progress_bar.setVisible(False)
        self.status_label = QLabel("就绪")
        self.status_label.setObjectName("statusCaption")
        bottom.addWidget(self.hover_label, stretch=1)
        bottom.addWidget(self.progress_bar)
        bottom.addWidget(self.status_label)
        root.addLayout(bottom)

    # --- Public helpers ---
    def _sync_pixel_sizes_from_main(self, *, notify: bool = False) -> None:
        cfg = getattr(self.main_window, "config", None)
        if cfg is not None:
            px_x = float(getattr(cfg, "pixel_size_x_um", 0.0) or getattr(cfg, "pixel_size_um", 1.0) or 1.0)
            px_y = float(getattr(cfg, "pixel_size_y_um", 0.0) or getattr(cfg, "pixel_size_um", 1.0) or 1.0)
            if px_x > 0:
                self.px_x_spin.setValue(px_x)
            if px_y > 0:
                self.px_y_spin.setValue(px_y)
        main_params = getattr(self.main_window, "params", None)
        if main_params is not None:
            fit_mode = str(getattr(main_params, "upper_fitting_mode", None) or getattr(main_params, "fitting_mode", "EdgeCenter"))
            roi_semantic = {
                "EdgeCenter": "Robust Center",
                "RegionCenter": "Region Center",
                "Circle": "Circle",
                "CaliperCircle": "Caliper Circle",
                "Ellipse": "Ellipse",
                "Rectangle": "Rectangle",
            }.get(fit_mode, "Robust Center")
            idx = self.soma_roi_type_combo.findData(roi_semantic)
            if idx >= 0:
                self.soma_roi_type_combo.setCurrentIndex(idx)
            pol = str(getattr(main_params, "polarity", "Auto"))
            pidx = self.soma_polarity_combo.findData(pol)
            if pidx >= 0:
                self.soma_polarity_combo.setCurrentIndex(pidx)
            sigma = float(getattr(main_params, "gaussian_sigma_px", 1.0))
            c_lo = float(getattr(main_params, "canny_low", 40.0))
            c_hi = float(getattr(main_params, "canny_high", 120.0))
            gmin = float(getattr(main_params, "min_gradient", 5.0))
            ransac = "开" if bool(getattr(main_params, "use_ransac", True)) else "关"
            res_lim = float(getattr(main_params, "residual_limit_px", 2.0))
            self.soma_sync_summary_label.setText(
                f"已同步主页面：σ={sigma:.1f} · Canny={c_lo:.0f}/{c_hi:.0f} · 最小梯度={gmin:.1f} · RANSAC={ransac} · 残差≤{res_lim:.1f}px"
            )
            if notify:
                self.status_label.setText(
                    f"已同步主页面参数（像素 {self.px_x_spin.value():.3f}/{self.px_y_spin.value():.3f} μm/px，{roi_semantic}，极性 {pol}）"
                )
        else:
            self.soma_sync_summary_label.setText("当前使用 SOMA 默认边缘/拟合参数（未关联主页面）")
        self._refresh_main_rois()

    def _refresh_main_rois(self) -> None:
        if not hasattr(self, "main_roi_combo"):
            return
        self.main_roi_combo.blockSignals(True)
        self.main_roi_combo.clear()
        self.main_roi_combo.addItem("自定义 / 框选", None)
        mw = self.main_window
        if mw is not None and hasattr(mw, "marks"):
            mark_id = mw._current_mark_id() if hasattr(mw, "_current_mark_id") else "Mark1"
            mark = getattr(mw, "marks", {}).get(mark_id)
            if mark is not None:
                layer_names = {"upper": "上层", "lower": "下层"}
                for lyr in ("upper", "lower"):
                    for idx, entry in enumerate(mark.roi_entries(lyr), 1):
                        r = entry.roi.normalized()
                        label = f"{layer_names[lyr]} ROI {idx} ({r.roi_type})"
                        self.main_roi_combo.addItem(label, deepcopy(r))
        self.main_roi_combo.blockSignals(False)

    def _on_main_roi_selected(self, index: int) -> None:
        soma_roi = self.main_roi_combo.itemData(index)
        if soma_roi is None:
            return
        r = deepcopy(soma_roi).normalized()
        self._soma_roi = r
        zroi = ZStackRoi(int(round(r.x)), int(round(r.y)), max(8, int(round(r.w))), max(8, int(round(r.h))))
        if self._dataset is not None:
            zroi = zroi.clipped(self._dataset.image_shape)
        self._roi = zroi
        idx = self.soma_roi_type_combo.findData(r.roi_type)
        if idx >= 0:
            self.soma_roi_type_combo.setCurrentIndex(idx)
        self.canvas.set_roi_shape(r.roi_type, getattr(r, "inner_ratio", 0.60))
        self.canvas.set_roi(zroi)
        self.roi_info_label.setText(f"复用主页面：{r.roi_type} ({zroi.width}×{zroi.height} px)")
        self.status_label.setText(f"已复用主页面 ROI：{self.main_roi_combo.currentText()}")

    def current_soma_params(self) -> DetectionParams:
        base = getattr(self.main_window, "params", None)
        params = deepcopy(base) if base is not None else DetectionParams()
        params.polarity = str(self.soma_polarity_combo.currentData() or "Auto")
        return params

    def current_roi_type(self) -> str:
        return str(self.soma_roi_type_combo.currentData() or "Robust Center")

    def current_parameters(self) -> ZStackParameters:
        return ZStackParameters(
            z_start_um=float(self.z_start_spin.value()),
            z_step_um=float(self.z_step_spin.value()),
            pixel_size_x_um=float(self.px_x_spin.value()),
            pixel_size_y_um=float(self.px_y_spin.value()),
            grid_px=int(self.grid_px_spin.value()),
            projection_method=str(self.projection_combo.currentText()),
            focus_source=str(self.focus_source_combo.currentText()),
            z_refinement=str(self.refinement_combo.currentText()),
            roi=self._roi,
        )

    def is_worker_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def cancel_running_task(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self.status_label.setText("正在取消...")

    # --- Dataset loading ---
    def prompt_import_folder(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "选择 Z-stack 图像文件夹")
        if directory:
            self.load_folder(directory)

    def refresh_batch_import_button(self) -> None:
        from ..exposure_sweep import count_batch_images

        count = count_batch_images(self.main_window)
        busy = self.is_worker_running()
        self.use_batch_btn.setEnabled((not busy) and count >= 2)
        if count >= 2:
            self.use_batch_btn.setText(f"使用批量图 ({count} 张)")
            self.use_batch_btn.setToolTip("直接复用 SOMA 主页面「批量测量」已导入的图像序列作为 Z-stack")
        else:
            self.use_batch_btn.setText("使用主页面批量图")
            self.use_batch_btn.setToolTip("请先在 SOMA 主页面「批量测量」导入至少 2 张图像，即可在此一键复用")

    def load_from_main_batch(self) -> None:
        if self.is_worker_running():
            QMessageBox.information(self, "Z-stack", "已有任务正在运行，请等待完成或取消。")
            return
        from ..batch_image_store import image_path
        from ..exposure_sweep import _batch_items_for

        items = _batch_items_for(self.main_window)
        paths = [p for item in items if (p := image_path(item))]
        if len(paths) < 2:
            QMessageBox.information(self, "Z-stack", "主页面批量列表中至少需要 2 张可用图像。")
            return

        def _load_batch_job(file_paths: List[str]):
            identity = discover_zstack_from_paths(file_paths, label="主页面批量图")
            mip = compute_zen_mip(identity.ordered_files)
            first = read_gray(identity.ordered_files[0])
            return identity, mip, first

        self._start_worker("load", _load_batch_job, paths)

    def load_folder(self, directory: str | Path) -> None:
        if self.is_worker_running():
            QMessageBox.information(self, "Z-stack", "已有任务正在运行，请等待完成或取消。")
            return

        def _load_job(path_str: str):
            identity = discover_zstack(path_str)
            mip = compute_zen_mip(identity.ordered_files)
            first = read_gray(identity.ordered_files[0])
            return identity, mip, first

        self._start_worker("load", _load_job, str(directory))

    def _start_worker(self, task_name: str, fn, *args, **kwargs) -> None:
        self._set_busy(True, f"正在执行：{task_name}...")
        worker = ZStackWorker(task_name, fn, *args, **kwargs)
        worker.progress.connect(self._on_worker_progress)
        worker.finished_task.connect(self._on_worker_finished)
        worker.failed_task.connect(self._on_worker_failed)
        self._worker = worker
        worker.start()

    def _set_busy(self, busy: bool, message: str = "") -> None:
        self.import_dir_btn.setEnabled(not busy)
        if busy:
            self.use_batch_btn.setEnabled(False)
        else:
            self.refresh_batch_import_button()
        self.run_analysis_btn.setEnabled((not busy) and self._dataset is not None)
        self.single_center_btn.setEnabled((not busy) and self._dataset is not None)
        self.cancel_btn.setEnabled(busy)
        self.progress_bar.setVisible(busy)
        if busy:
            self.progress_bar.setValue(0)
        if message:
            self.status_label.setText(message)

    def _on_worker_progress(self, pct: int, message: str) -> None:
        self.progress_bar.setValue(max(0, min(100, pct)))
        self.status_label.setText(message)

    def _on_worker_finished(self, task_name: str, payload: Any) -> None:
        self._worker = None
        self._set_busy(False, "完成")

        if task_name == "load":
            identity, mip, first = payload
            self._dataset = identity
            self._mip_image = mip
            self._current_layer_image = first
            self._height_result = None
            self._rendered_topography = None
            self._focus_result = None
            self._drift_rows = []
            self._center_result = None
            self._roi = None
            self.canvas.set_roi(None)
            self.canvas.set_center_overlay(None)
            self.canvas.clear_colorbar()
            self.roi_info_label.setText("当前：全图")

            n = len(identity.ordered_files)
            h, w = identity.image_shape
            self.dataset_badge.setText(f"{identity.source_directory.name} · {n} 层 · {w}×{h} ({identity.dtype})")
            self.layer_spin.blockSignals(True)
            self.layer_spin.setRange(1, n)
            self.layer_spin.setValue(1)
            self.layer_spin.setEnabled(True)
            self.layer_spin.blockSignals(False)
            self.mip_toggle_btn.setEnabled(True)
            self.mip_toggle_btn.setChecked(True)
            self._showing_mip = True
            self.send_main_btn.setEnabled(True)
            self.export_btn.setEnabled(True)
            self.run_analysis_btn.setEnabled(True)
            self.single_center_btn.setEnabled(True)
            self.canvas.set_gray_image(mip, reset_view=True)
            self.status_label.setText(f"已加载 {n} 层 Z-stack，当前显示 ZEN MIP")
            self._refresh_kpis()
            return

        if task_name == "topography":
            self._height_result = payload
            self._showing_mip = True
            self.mip_toggle_btn.setChecked(True)
            self._refresh_topography_view()
            self.canvas.fit_to_view()
            self._refresh_kpis()
            self.status_label.setText("FOV 面型与 Sensofar 高度叠加完成")
            return

        if task_name == "focus":
            self._focus_result = payload
            self.curve_widget.set_focus_result(payload)
            best_idx = payload.best_layer_index
            self.layer_spin.setValue(best_idx + 1)
            self._refresh_kpis()
            self.status_label.setText(f"焦面定位完成：Z = {payload.focus_z_um:.3f} μm（第 {best_idx + 1} 层）")
            return

        if task_name == "drift":
            self._drift_rows = payload
            self.curve_widget.set_drift_rows(payload)
            self._refresh_kpis()
            self.status_label.setText(f"逐层中心漂移完成（{len(payload)} 层）")

    def _on_worker_failed(self, task_name: str, error: str) -> None:
        self._worker = None
        self._set_busy(False, f"已中止：{error}" if error == "已取消" else f"失败：{error}")
        if error != "已取消":
            QMessageBox.warning(self, "Z-stack 分析提示", error)

    # --- Analysis actions ---
    def run_active_analysis(self) -> None:
        if self._dataset is None or self.is_worker_running():
            return
        params = self.current_parameters()
        paths = [str(p) for p in self._dataset.ordered_files]
        tab = self.mode_tabs.currentIndex()
        if tab == 0:
            from dataclasses import replace

            fov_params = replace(params, roi=None)
            self._start_worker(
                "topography",
                build_height_map,
                paths,
                fov_params,
                _pass_cancel=True,
                _pass_progress=True,
            )
        elif tab == 1:
            self._start_worker(
                "focus",
                analyze_focus_layers,
                paths,
                params,
                _pass_cancel=True,
                _pass_progress=True,
            )
        else:
            if params.roi is None:
                QMessageBox.information(self, "ROI 中心漂移", "请先在右侧选择「主页面 ROI」，或点击「框选 ROI」在图像上框选目标。")
                return
            self._start_worker(
                "drift",
                analyze_center_drift,
                paths,
                params,
                soma_params=self.current_soma_params(),
                soma_config=getattr(self.main_window, "config", None),
                soma_roi=self._soma_roi,
                roi_type=self.current_roi_type(),
                _pass_cancel=True,
                _pass_progress=True,
            )

    def run_single_layer_center(self) -> None:
        if self._dataset is None:
            return
        img = self._mip_image if self._showing_mip else self._current_layer_image
        if img is None:
            return
        roi = self._roi or ZStackRoi(0, 0, img.shape[1], img.shape[0])
        res = detect_soma_center(
            img,
            roi,
            soma_params=self.current_soma_params(),
            soma_config=getattr(self.main_window, "config", None),
            soma_roi=self._soma_roi,
            pixel_size_x_um=float(self.px_x_spin.value()),
            pixel_size_y_um=float(self.px_y_spin.value()),
            roi_type=self.current_roi_type(),
        )
        self._center_result = res
        self.canvas.set_center_overlay(res)
        self._refresh_kpis()
        if res.validity is Validity.VALID:
            mode_tag = res.diagnostics.get("fitting_mode", "SOMA")
            self.status_label.setText(
                f"SOMA 中心 ({mode_tag})：({res.center_x_px:.2f}, {res.center_y_px:.2f}) px · 置信度 {res.stability_score:.2f}"
            )
        else:
            self.status_label.setText(f"SOMA 中心检测无效：{res.warning}")

    # --- UI interaction ---
    def _on_mode_tab_changed(self, index: int) -> None:
        self.fov_toolbar.setVisible(index == 0)
        self.curve_widget.setVisible(index in (1, 2))
        if index == 0:
            self.run_analysis_btn.setText("运行面型与高度叠加")
            self._refresh_topography_view()
        elif index == 1:
            self.run_analysis_btn.setText("运行焦面 Z 定位")
            self.canvas.clear_colorbar()
            self._display_optical_image()
            self.curve_widget.set_focus_result(self._focus_result)
        else:
            self.run_analysis_btn.setText("运行逐层中心漂移")
            self.canvas.clear_colorbar()
            self._display_optical_image()
            self.curve_widget.set_drift_rows(self._drift_rows)
        self.canvas._fit_pending = True
        self.canvas.update()
        self._refresh_kpis()

    def _on_opacity_changed(self, value: int) -> None:
        self.opacity_label.setText(f"{value}%")
        self._refresh_topography_view()

    def _refresh_topography_view(self) -> None:
        if self.mode_tabs.currentIndex() != 0:
            return
        if self._height_result is None:
            self._display_optical_image()
            self.canvas.clear_colorbar()
            return
        mode = str(self.view_mode_combo.currentData() or "sensofar_fusion")
        cmap = str(self.colormap_combo.currentData() or "turbo")
        opacity = float(self.opacity_slider.value()) / 100.0
        rendered = render_topography_view(
            self._height_result,
            view_mode=mode,
            opacity=opacity,
            colormap_key=cmap,
            luminance_preserving=True,
        )
        self._rendered_topography = rendered
        self.canvas.set_rgb_image(rendered.rgb, reset_view=False)
        if rendered.has_colorbar:
            self.canvas.set_colorbar(rendered.z_min_um, rendered.z_max_um, rendered.colormap_key, rendered.unit_label)
        else:
            self.canvas.clear_colorbar()

    def _display_optical_image(self) -> None:
        img = self._mip_image if self._showing_mip else self._current_layer_image
        if img is not None:
            self.canvas.set_gray_image(img, reset_view=False)

    def _step_layer(self, delta: int) -> None:
        if not self.layer_spin.isEnabled():
            return
        self.layer_spin.setValue(self.layer_spin.value() + delta)

    def _on_layer_changed(self, layer_1based: int) -> None:
        if self._dataset is None:
            return
        idx = max(0, min(layer_1based - 1, len(self._dataset.ordered_files) - 1))
        self._current_layer_image = read_gray(self._dataset.ordered_files[idx])
        self._showing_mip = False
        self.mip_toggle_btn.setChecked(False)
        if self.mode_tabs.currentIndex() != 0 or self._height_result is None:
            self.canvas.set_gray_image(self._current_layer_image, reset_view=False)
        z_um = float(self.z_start_spin.value()) + idx * float(self.z_step_spin.value())
        self.status_label.setText(f"第 {idx + 1}/{len(self._dataset.ordered_files)} 层 · Z = {z_um:.3f} μm")

    def _on_mip_toggled(self, checked: bool) -> None:
        self._showing_mip = bool(checked)
        if checked and self.mode_tabs.currentIndex() == 0 and self._height_result is not None:
            self._refresh_topography_view()
        else:
            self._display_optical_image()

    def _on_roi_changed(self, roi: ZStackRoi) -> None:
        self._roi = roi
        self.roi_info_label.setText(f"ROI：({roi.x}, {roi.y}) · {roi.width}×{roi.height} px")
        if self.draw_roi_btn.isChecked():
            self.draw_roi_btn.setChecked(False)

    def clear_roi(self) -> None:
        self._roi = None
        self._soma_roi = None
        if hasattr(self, "main_roi_combo"):
            self.main_roi_combo.blockSignals(True)
            self.main_roi_combo.setCurrentIndex(0)
            self.main_roi_combo.blockSignals(False)
        self.canvas.set_roi(None)
        self.canvas.set_center_overlay(None)
        self.roi_info_label.setText("当前 ROI：全图")

    def _on_canvas_hovered(self, x_px: float, y_px: float) -> None:
        px_x = float(self.px_x_spin.value())
        px_y = float(self.px_y_spin.value())
        x_um = x_px * px_x
        if self._height_result is not None and self.mode_tabs.currentIndex() == 0:
            img_h = int(self._height_result.optical_image.shape[0])
            y_um = (float(img_h) - float(y_px)) * px_y
            dn, z_um, dz_um = sample_topography_at_pixel(self._height_result, x_px, y_px)
            self.hover_label.setText(
                f"X: {x_um:.2f} μm · Y: {y_um:.2f} μm · 灰度: {dn:.1f} DN · 高度 Z: {z_um:.3f} μm · 残差 ΔZ: {dz_um:+.3f} μm"
            )
            return
        img = self._mip_image if self._showing_mip else self._current_layer_image
        if img is not None:
            img_h = int(img.shape[0])
            y_um = (float(img_h) - float(y_px)) * px_y
            ix = int(np.clip(round(x_px), 0, img.shape[1] - 1))
            iy = int(np.clip(round(y_px), 0, img.shape[0] - 1))
            dn = float(img[iy, ix])
            self.hover_label.setText(f"X: {x_um:.2f} μm · Y: {y_um:.2f} μm ({ix}, {iy} px) · 灰度: {dn:.1f} DN")

    def _refresh_kpis(self) -> None:
        tab = self.mode_tabs.currentIndex()
        if tab == 0:
            titles = ("Rx 倾斜 (°)", "Ry 倾斜 (°)", "残差 PV (μm)", "残差 RMS (μm)")
            if self._height_result is not None:
                s = self._height_result.statistics
                vals = (
                    f"{s['rx_deg']:+.4f}°",
                    f"{s['ry_deg']:+.4f}°",
                    f"{s['pv_residual_um']:.3f}",
                    f"{s['rms_residual_um']:.3f}",
                )
            else:
                vals = ("—", "—", "—", "—")
        elif tab == 1:
            titles = ("最佳焦面 Z (μm)", "最近切片层", "拟合方式", "拟合 R²")
            if self._focus_result is not None:
                r = self._focus_result
                vals = (
                    f"{r.focus_z_um:.3f}",
                    f"第 {r.best_layer_index + 1} 层",
                    r.fit_method,
                    f"{r.r2:.4f}" if math.isfinite(r.r2) else "—",
                )
            else:
                vals = ("—", "—", "—", "—")
        else:
            titles = ("当前层中心 (px)", "最大漂移 Δr (μm)", "有效层数", "稳定性评分")
            c_txt = (
                f"({self._center_result.center_x_px:.2f}, {self._center_result.center_y_px:.2f})"
                if self._center_result is not None and self._center_result.validity is Validity.VALID
                else "—"
            )
            stab_txt = (
                f"{self._center_result.stability_score:.2f}"
                if self._center_result is not None and self._center_result.validity is Validity.VALID
                else "—"
            )
            if self._drift_rows:
                valid = [r for r in self._drift_rows if r.get("valid")]
                max_dr = max((float(r["dr_um"]) for r in valid), default=0.0)
                vals = (c_txt, f"{max_dr:.3f}", f"{len(valid)}/{len(self._drift_rows)}", stab_txt)
            else:
                vals = (c_txt, "—", "—", stab_txt)

        for (_, cap_lbl, val_lbl), title, val in zip(self._kpi_cards, titles, vals):
            cap_lbl.setText(title)
            val_lbl.setText(val)

    # --- Handoff to SOMA MainWindow & Export ---
    def build_handoff_image(self) -> Optional[ImageData]:
        if self._dataset is None:
            return None
        if self._showing_mip:
            if self._height_result is not None and self._height_result.projection is not None:
                arr = self._height_result.projection.image
                tag = self._height_result.projection.kind.upper()
            else:
                arr = self._mip_image
                tag = "MIP"
            name = f"{self._dataset.source_directory.name}_{tag}"
            path = str(self._dataset.source_directory / f"{name}.tif")
        else:
            arr = self._current_layer_image
            idx = max(0, self.layer_spin.value() - 1)
            src = self._dataset.ordered_files[idx]
            name = src.name
            path = str(src)
        if arr is None:
            return None
        gray = np.asarray(arr, dtype=np.float32)
        finite = gray[np.isfinite(gray)]
        smin = float(np.min(finite)) if finite.size else 0.0
        smax = float(np.max(finite)) if finite.size else 0.0
        return ImageData(
            path=path,
            gray=gray,
            display_name=name,
            source_dtype=str(arr.dtype),
            source_min=smin,
            source_max=smax,
        )

    def send_current_image_to_main(self, layer: str) -> None:
        image_data = self.build_handoff_image()
        if image_data is None:
            return
        self.imageSentToMain.emit(layer, image_data)
        layer_cn = "上层 / 单图" if layer == "upper" else "下层图像"
        self.status_label.setText(f"已发送到 SOMA 主页面（{layer_cn}）：{image_data.display_name}")

    def export_results(self) -> None:
        if self._dataset is None:
            return
        out_dir = QFileDialog.getExistingDirectory(self, "选择 Z-stack 结果导出文件夹")
        if not out_dir:
            return
        written = export_zstack_bundle(
            out_dir,
            height_result=self._height_result,
            rendered=self._rendered_topography,
            focus_result=self._focus_result,
            drift_rows=self._drift_rows,
        )
        if not written:
            QMessageBox.information(self, "导出结果", "尚无可导出的分析结果，请先运行分析。")
            return
        self.status_label.setText(f"已导出 {len(written)} 个文件至 {out_dir}")
        QMessageBox.information(self, "导出完成", f"已导出 {len(written)} 个结果文件到：\n{out_dir}")

    def _handle_layer_nav_key(self, event) -> bool:
        key = event.key()
        if key not in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down) or self._dataset is None:
            return False
        from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QLineEdit, QPlainTextEdit, QTextEdit

        fw = QApplication.focusWidget()
        if isinstance(fw, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QSlider)):
            return False
        if isinstance(fw, QComboBox) and fw.view() is not None and fw.view().isVisible():
            return False
        self._step_layer(-1 if key in (Qt.Key_Left, Qt.Key_Up) else 1)
        return True

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.KeyPress and self.isVisible() and self.isActiveWindow():
            if self._handle_layer_nav_key(event):
                event.accept()
                return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event) -> None:
        if self._handle_layer_nav_key(event):
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        if self.is_worker_running():
            self.cancel_running_task()
            if self._worker is not None and not self._worker.wait(3000):
                event.ignore()
                QMessageBox.information(self, "Z-stack 分析", "后台任务仍在安全停止，请稍候再次关闭。")
                return
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        theme_manager().unregister(self)
        super().closeEvent(event)
