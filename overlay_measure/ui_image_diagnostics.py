"""Streamlined, ImageJ-inspired Image Diagnostics dialog for SOMA Vision Metrology.

Organized around three practical on-site metrology questions:
  1. 灰度直方图: Is current brightness/exposure healthy? (verdict + chart + 4 core stats;
     Log scale, B&C display stretch, pseudo-color LUT, percentiles & bin table tucked
     under an optional "高级选项" panel).
  2. 灰度剖面: Is the target edge sharp and high-contrast? (line-width averaged profile
     + 1st-derivative gradient + 3 core stats).
  3. 曝光扫描: Across a dark-to-bright image sequence (no exposure-time naming needed),
     which image sits in the most stable position plateau and what ROI brightness range
     should operators target on site?
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from .exposure_sweep import (
    ExposureFrame,
    ExposureSweepSummary,
    collect_batch_exposure_frames,
    count_batch_images,
    evaluate_exposure_sweep,
    load_exposure_frames_from_paths,
    sweep_summary_text,
    sweep_to_csv,
)
from .image_diagnostics import (
    DiagnosticSource,
    HISTOGRAM_BIN_OPTIONS,
    HistogramResult,
    HistogramRoiChoice,
    LUT_OPTIONS,
    LineProfileResult,
    bit_depth_limits,
    collect_diagnostic_sources,
    compute_line_profile,
    compute_roi_histogram,
    default_profile_segment,
    describe_roi_mask,
    histogram_summary_text,
    histogram_to_csv,
    inspect_pixel,
    profile_summary_text,
    profile_to_csv,
    render_preview_rgb,
    roi_pixel_mask,
)
from .models import DetectionParams, MeasurementConfig, Roi
from .theme import ui_color


def _fmt_num(val: float) -> str:
    if abs(val) >= 1000.0 or abs(val - round(val)) < 1e-4:
        return f"{val:.1f}" if abs(val - round(val)) >= 1e-4 else f"{int(round(val))}"
    return f"{val:.2f}"


class DiagnosticPreviewCanvas(QWidget):
    """Zoomable, pannable non-destructive preview canvas with ROI & line tools."""

    pixelHovered = Signal(object)  # Optional[Tuple[float, float]]
    roiClicked = Signal(str)  # roi choice key
    customRoiChanged = Signal(object)  # Roi
    profileLineChanged = Signal(object, object)  # start_px, end_px

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(340, 320)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self._pixmap: Optional[QPixmap] = None
        self._img_w = 0
        self._img_h = 0
        self._scale = 1.0
        self._fit_scale = 1.0
        self._user_zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._offset_x = 0.0
        self._offset_y = 0.0

        self._tool = "roi"  # "roi" | "rect" | "line"
        self._rois: Tuple[HistogramRoiChoice, ...] = ()
        self._active_roi_key = "full"
        self._custom_roi: Optional[Roi] = None
        self._show_roi_overlays = True
        self._show_profile_line = False
        self._line_start: Optional[Tuple[float, float]] = None
        self._line_end: Optional[Tuple[float, float]] = None
        self._line_width_px = 1
        self._profile_hover_frac: Optional[float] = None
        self._show_det_overlay = False
        self._det_center_px: Optional[Tuple[float, float]] = None
        self._det_edge_points: Tuple[Tuple[float, float], ...] = ()
        self._det_rejected_points: Tuple[Tuple[float, float], ...] = ()

        self._dragging = False
        self._drag_origin: Optional[Tuple[float, float]] = None
        self._panning = False
        self._space_held = False
        self._pan_start_pos = QPoint()
        self._pan_start_x = 0.0
        self._pan_start_y = 0.0

    def set_detection_overlay(
        self,
        center_px: Optional[Tuple[float, float]],
        edge_points: Tuple[Tuple[float, float], ...],
        rejected_points: Tuple[Tuple[float, float], ...],
        *,
        visible: bool = True,
    ):
        self._show_det_overlay = bool(visible)
        self._det_center_px = center_px
        self._det_edge_points = tuple(edge_points or ())
        self._det_rejected_points = tuple(rejected_points or ())
        self.update()

    def set_rgb_image(self, rgb: np.ndarray, *, reset_view: bool = False):
        if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
            self._pixmap = None
            self._img_w = 0
            self._img_h = 0
            self.update()
            return
        h, w, _ = rgb.shape
        buf = np.ascontiguousarray(rgb, dtype=np.uint8)
        qimg = QImage(buf.data, w, h, w * 3, QImage.Format_RGB888).copy()
        size_changed = (w != self._img_w) or (h != self._img_h)
        self._img_w = w
        self._img_h = h
        self._pixmap = QPixmap.fromImage(qimg)
        if reset_view or size_changed:
            self._user_zoom = 1.0
            self._pan_x = 0.0
            self._pan_y = 0.0
        self._recompute_transform()
        self.update()

    def set_tool(self, tool: str):
        self._tool = tool
        self.setCursor(Qt.CrossCursor if tool in {"rect", "circle", "line"} else Qt.ArrowCursor)
        self.update()

    def set_overlays(
        self,
        rois: Tuple[HistogramRoiChoice, ...],
        active_roi_key: str,
        custom_roi: Optional[Roi],
        show_roi_overlays: bool,
    ):
        self._rois = rois
        self._active_roi_key = active_roi_key
        self._custom_roi = custom_roi
        self._show_roi_overlays = show_roi_overlays
        self.update()

    def set_profile_overlay(
        self,
        start_px: Optional[Tuple[float, float]],
        end_px: Optional[Tuple[float, float]],
        line_width_px: int,
        visible: bool,
    ):
        self._line_start = start_px
        self._line_end = end_px
        self._line_width_px = max(1, int(line_width_px))
        self._show_profile_line = bool(visible)
        self.update()

    def set_profile_hover_fraction(self, frac: Optional[float]):
        self._profile_hover_frac = frac
        self.update()

    def fit_to_view(self):
        self._user_zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._recompute_transform()
        self.update()

    def _recompute_transform(self):
        if self._img_w <= 0 or self._img_h <= 0 or self.width() <= 2 or self.height() <= 2:
            self._fit_scale = 1.0
            self._scale = 1.0
            self._offset_x = 0.0
            self._offset_y = 0.0
            return
        pad = 8.0
        avail_w = max(1.0, float(self.width()) - 2.0 * pad)
        avail_h = max(1.0, float(self.height()) - 2.0 * pad)
        self._fit_scale = min(avail_w / self._img_w, avail_h / self._img_h)
        self._scale = max(1e-4, self._fit_scale * self._user_zoom)
        draw_w = self._img_w * self._scale
        draw_h = self._img_h * self._scale
        self._offset_x = 0.5 * (self.width() - draw_w) + self._pan_x
        self._offset_y = 0.5 * (self.height() - draw_h) + self._pan_y

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._recompute_transform()

    def image_to_widget(self, x: float, y: float) -> QPointF:
        return QPointF(self._offset_x + x * self._scale, self._offset_y + y * self._scale)

    def widget_to_image(self, pos: QPointF, *, clamp: bool = False) -> Optional[Tuple[float, float]]:
        if self._img_w <= 0 or self._img_h <= 0 or self._scale <= 1e-9:
            return None
        ix = (pos.x() - self._offset_x) / self._scale
        iy = (pos.y() - self._offset_y) / self._scale
        if not clamp and (ix < 0.0 or iy < 0.0 or ix >= self._img_w or iy >= self._img_h):
            return None
        ix = float(np.clip(ix, 0.0, max(0.0, self._img_w - 1.0)))
        iy = float(np.clip(iy, 0.0, max(0.0, self._img_h - 1.0)))
        return ix, iy

    def wheelEvent(self, event):
        if self._img_w <= 0:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.2 if delta > 0 else (1.0 / 1.2)
        pos = event.position()
        before = self.widget_to_image(pos, clamp=True)
        self._user_zoom = float(np.clip(self._user_zoom * factor, 0.25, 24.0))
        self._recompute_transform()
        if before is not None:
            after_w = self.image_to_widget(before[0], before[1])
            self._pan_x += pos.x() - after_w.x()
            self._pan_y += pos.y() - after_w.y()
            self._recompute_transform()
        self.update()
        event.accept()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_held = True
            self.setCursor(Qt.OpenHandCursor)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_held = False
            self.set_tool(self._tool)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.fit_to_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event):
        if self._img_w <= 0:
            return
        if event.button() == Qt.MiddleButton or (event.button() == Qt.LeftButton and self._space_held):
            self._panning = True
            self._pan_start_pos = event.position().toPoint()
            self._pan_start_x = self._pan_x
            self._pan_start_y = self._pan_y
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return

        if event.button() != Qt.LeftButton:
            return

        pt = self.widget_to_image(event.position(), clamp=True)
        if pt is None:
            return

        if self._tool == "roi":
            self.roiClicked.emit(self._hit_test_roi(pt[0], pt[1]))
            event.accept()
            return

        self._dragging = True
        self._drag_origin = pt
        event.accept()

    def mouseMoveEvent(self, event):
        if self._panning:
            delta = event.position().toPoint() - self._pan_start_pos
            self._pan_x = self._pan_start_x + delta.x()
            self._pan_y = self._pan_start_y + delta.y()
            self._recompute_transform()
            self.update()
            event.accept()
            return

        self.pixelHovered.emit(self.widget_to_image(event.position(), clamp=False))

        if not self._dragging or self._drag_origin is None:
            return

        pt = self.widget_to_image(event.position(), clamp=True)
        if pt is None:
            return
        ox, oy = self._drag_origin
        cx, cy = pt

        if self._tool == "rect":
            x0, y0 = min(ox, cx), min(oy, cy)
            self.customRoiChanged.emit(Roi(x0, y0, max(2.0, abs(cx - ox)), max(2.0, abs(cy - oy)), roi_type="Rectangle"))
        elif self._tool == "circle":
            radius = max(2.0, float(np.hypot(cx - ox, cy - oy)))
            self.customRoiChanged.emit(Roi(ox - radius, oy - radius, 2.0 * radius, 2.0 * radius, roi_type="Circle"))
        elif self._tool == "line":
            if np.hypot(cx - ox, cy - oy) >= 1.5:
                self.profileLineChanged.emit((ox, oy), (cx, cy))
        event.accept()

    def mouseReleaseEvent(self, event):
        if self._panning:
            self._panning = False
            self.set_tool(self._tool)
            event.accept()
            return
        if self._dragging:
            self._dragging = False
            self._drag_origin = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event):
        self.pixelHovered.emit(None)
        super().leaveEvent(event)

    def _hit_test_roi(self, x: float, y: float) -> str:
        sample = np.array([[x, y]], dtype=np.float64)
        hits: List[Tuple[float, str]] = []
        for choice in self._rois:
            if choice.roi is None:
                continue
            r = choice.roi.normalized()
            if bool(r.contains_points(sample)[0]):
                hits.append((max(1.0, r.w * r.h), choice.key))
        if self._custom_roi is not None:
            r = self._custom_roi.normalized()
            if bool(r.contains_points(sample)[0]):
                hits.append((max(1.0, r.w * r.h) * 0.99, "custom"))
        if hits:
            hits.sort(key=lambda item: item[0])
            return hits[0][1]
        return "full"

    def _draw_roi_shape(self, painter: QPainter, roi: Roi, active: bool):
        r = roi.normalized()
        painter.save()
        color = QColor("#22D3EE") if active else QColor(255, 255, 255, 115)
        pen = QPen(color, 2.0 if active else 1.0)
        pen.setCosmetic(True)
        if not active:
            pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)

        cx, cy = r.center()
        center_w = self.image_to_widget(cx, cy)
        scale = self._scale

        if r.roi_type in {"Annulus", "Caliper Circle"}:
            ro, ri = r.outer_radius() * scale, r.inner_radius() * scale
            painter.drawEllipse(center_w, ro, ro)
            if ri > 0.5:
                painter.drawEllipse(center_w, ri, ri)
        elif r.roi_type == "Circle":
            ro = r.outer_radius() * scale
            painter.drawEllipse(center_w, ro, ro)
        elif r.roi_type == "Ellipse":
            painter.save()
            painter.translate(center_w)
            painter.rotate(r.angle_deg)
            painter.drawEllipse(QPointF(0.0, 0.0), 0.5 * r.w * scale, 0.5 * r.h * scale)
            painter.restore()
        elif r.roi_type == "Rectangular Ring":
            iw, ih = r.inner_size()
            painter.save()
            painter.translate(center_w)
            painter.rotate(r.angle_deg)
            painter.drawRect(QRectF(-0.5 * r.w * scale, -0.5 * r.h * scale, r.w * scale, r.h * scale))
            if iw > 0.5 and ih > 0.5:
                painter.drawRect(QRectF(-0.5 * iw * scale, -0.5 * ih * scale, iw * scale, ih * scale))
            painter.restore()
        elif r.roi_type == "Approximate Line":
            painter.save()
            painter.translate(center_w)
            painter.rotate(r.angle_deg)
            painter.drawRect(QRectF(-0.5 * r.w * scale, -0.5 * r.h * scale, r.w * scale, r.h * scale))
            painter.drawLine(QPointF(-0.5 * r.w * scale, 0.0), QPointF(0.5 * r.w * scale, 0.0))
            painter.restore()
        else:
            tl = self.image_to_widget(r.x, r.y)
            painter.drawRect(QRectF(tl.x(), tl.y(), r.w * scale, r.h * scale))
        painter.restore()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(ui_color("#1E2229", "background")))

        if self._pixmap is None or self._img_w <= 0:
            painter.setPen(QColor(ui_color("#9CA3AF", "color")))
            painter.drawText(self.rect(), Qt.AlignCenter, "尚未导入图像")
            return

        target = QRectF(self._offset_x, self._offset_y, self._img_w * self._scale, self._img_h * self._scale)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, self._scale < 1.0)
        painter.drawPixmap(target, self._pixmap, QRectF(0, 0, self._img_w, self._img_h))

        for choice in self._rois:
            if choice.roi is not None:
                self._draw_roi_shape(painter, choice.roi, self._show_roi_overlays and choice.key == self._active_roi_key)

        if self._custom_roi is not None:
            self._draw_roi_shape(painter, self._custom_roi, self._show_roi_overlays and self._active_roi_key == "custom")

        if self._show_det_overlay:
            painter.save()
            if self._det_edge_points:
                step = max(1, len(self._det_edge_points) // 360)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor("#22C55E"))
                for px, py in self._det_edge_points[::step]:
                    wp = self.image_to_widget(px, py)
                    painter.drawEllipse(wp, 2.2, 2.2)
            if self._det_rejected_points:
                step = max(1, len(self._det_rejected_points) // 200)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor("#EF4444"))
                for px, py in self._det_rejected_points[::step]:
                    wp = self.image_to_widget(px, py)
                    painter.drawEllipse(wp, 2.2, 2.2)
            if self._det_center_px is not None:
                cx, cy = self._det_center_px
                if np.isfinite(cx) and np.isfinite(cy):
                    cp = self.image_to_widget(cx, cy)
                    painter.setPen(QPen(QColor("#00E5FF"), 2.0))
                    painter.setBrush(Qt.NoBrush)
                    painter.drawLine(QPointF(cp.x() - 10.0, cp.y()), QPointF(cp.x() + 10.0, cp.y()))
                    painter.drawLine(QPointF(cp.x(), cp.y() - 10.0), QPointF(cp.x(), cp.y() + 10.0))
                    painter.drawEllipse(cp, 5.0, 5.0)
            painter.restore()

        if self._show_profile_line and self._line_start is not None and self._line_end is not None:
            p1 = self.image_to_widget(*self._line_start)
            p2 = self.image_to_widget(*self._line_end)
            dx, dy = p2.x() - p1.x(), p2.y() - p1.y()
            dist = float(np.hypot(dx, dy))
            if dist >= 1.0:
                painter.save()
                if self._line_width_px > 1:
                    half_w = 0.5 * self._line_width_px * self._scale
                    nx, ny = -dy / dist * half_w, dx / dist * half_w
                    band = QPainterPath()
                    band.moveTo(p1.x() + nx, p1.y() + ny)
                    band.lineTo(p2.x() + nx, p2.y() + ny)
                    band.lineTo(p2.x() - nx, p2.y() - ny)
                    band.lineTo(p1.x() - nx, p1.y() - ny)
                    band.closeSubpath()
                    painter.fillPath(band, QColor(251, 146, 60, 52))
                line_pen = QPen(QColor("#FB923C"), 2.0)
                line_pen.setCosmetic(True)
                painter.setPen(line_pen)
                painter.drawLine(p1, p2)
                painter.setBrush(QColor("#FB923C"))
                painter.setPen(Qt.NoPen)
                painter.drawEllipse(p1, 3.6, 3.6)
                painter.drawEllipse(p2, 3.6, 3.6)
                if self._profile_hover_frac is not None:
                    t = float(np.clip(self._profile_hover_frac, 0.0, 1.0))
                    hp = QPointF(p1.x() + dx * t, p1.y() + dy * t)
                    painter.setBrush(QColor("#FFFFFF"))
                    painter.setPen(QPen(QColor("#FB923C"), 2.0))
                    painter.drawEllipse(hp, 4.8, 4.8)
                painter.restore()


class HistogramChartWidget(QWidget):
    """Clean raw grayscale histogram with optional Log scale and live hover readout."""

    binHovered = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(215)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self._result: Optional[HistogramResult] = None
        self._log_scale = False
        self._highlight_sat = True
        self._hover_bin = -1

    def set_histogram(self, result: Optional[HistogramResult]):
        self._result = result
        self._hover_bin = -1
        self.update()

    def set_display_options(self, *, log_scale: Optional[bool] = None, highlight_sat: Optional[bool] = None):
        if log_scale is not None:
            self._log_scale = bool(log_scale)
        if highlight_sat is not None:
            self._highlight_sat = bool(highlight_sat)
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(50.0, 16.0, max(40.0, self.width() - 68.0), max(40.0, self.height() - 48.0))

    def mouseMoveEvent(self, event):
        r = self._result
        if r is None or r.count == 0:
            return
        rect = self._plot_rect()
        rel = (event.position().x() - rect.left()) / max(1.0, rect.width())
        if 0.0 <= rel <= 1.0:
            idx = int(np.clip(np.floor(rel * r.bins), 0, r.bins - 1))
            if idx != self._hover_bin:
                self._hover_bin = idx
                self.update()
            lo = float(r.bin_edges[idx])
            hi = float(r.bin_edges[idx + 1])
            cnt = int(r.counts[idx])
            pct = 100.0 * cnt / max(1, r.count)
            self.binHovered.emit(f"灰度 {_fmt_num(lo)}–{_fmt_num(hi)} · {cnt:,} 像素 ({pct:.1f}%)")
        elif self._hover_bin != -1:
            self._hover_bin = -1
            self.binHovered.emit("悬停柱状图查看灰度与像素数")
            self.update()

    def leaveEvent(self, event):
        if self._hover_bin != -1:
            self._hover_bin = -1
            self.binHovered.emit("悬停柱状图查看灰度与像素数")
            self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        bg = QColor(ui_color("#FFFFFF", "background"))
        border = QColor(ui_color("#D7DCE3", "border"))
        muted = QColor(ui_color("#64748B", "color"))
        painter.fillRect(self.rect(), bg)

        rect = self._plot_rect()
        r = self._result
        if r is None or r.count == 0:
            painter.setPen(QPen(border, 1))
            painter.drawRect(rect)
            painter.setPen(muted)
            painter.drawText(rect, Qt.AlignCenter, "当前区域无有效像素")
            return

        max_count = int(np.max(r.counts)) if r.counts.size else 1
        max_y = float(np.log10(max(10, max_count + 1))) if self._log_scale else float(max(1, max_count))

        font = QFont("Microsoft YaHei UI", 8)
        painter.setFont(font)
        grid_pen = QPen(border, 1)
        for i in range(4):
            frac = i / 3.0
            y = rect.bottom() - frac * rect.height()
            painter.setPen(grid_pen)
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            label_val = int(round((10.0 ** (frac * max_y)) - 1.0)) if self._log_scale else int(round(frac * max_count))
            text = f"{label_val / 1000.0:.1f}k" if label_val >= 1000 else str(label_val)
            painter.setPen(muted)
            painter.drawText(QRectF(2.0, y - 8.0, rect.left() - 8.0, 16.0), Qt.AlignRight | Qt.AlignVCenter, text)

        bar_w = rect.width() / max(1, r.bins)
        bar_color = QColor(ui_color("#2563EB", "color"))
        hover_color = QColor("#F97316")
        sat_color = QColor("#EF4444")
        painter.setPen(Qt.NoPen)
        for i in range(r.bins):
            c = int(r.counts[i])
            if c <= 0:
                continue
            h_frac = (np.log10(c + 1.0) / max_y) if self._log_scale else (c / max_y)
            bar_h = max(1.5, float(h_frac) * rect.height())
            x = rect.left() + i * bar_w
            y = rect.bottom() - bar_h
            is_over_bin = (
                self._highlight_sat
                and r.has_saturation_limits
                and r.over_count > 0
                and float(r.bin_edges[i + 1]) >= r.high_limit
            )
            if i == self._hover_bin:
                col = QColor(hover_color)
            elif is_over_bin:
                col = QColor(sat_color)
            else:
                col = QColor(bar_color)
                col.setAlpha(212)
            painter.fillRect(QRectF(x, y, max(1.2, bar_w - (0.7 if bar_w > 3.0 else 0.0)), bar_h), col)

        painter.setPen(muted)
        for i in range(5):
            frac = i / 4.0
            x = rect.left() + frac * rect.width()
            v = r.range_min + frac * (r.range_max - r.range_min)
            align = Qt.AlignLeft if i == 0 else (Qt.AlignRight if i == 4 else Qt.AlignCenter)
            box = QRectF(x - 30.0 if i not in (0, 4) else (x if i == 0 else x - 60.0), rect.bottom() + 6.0, 60.0, 16.0)
            painter.drawText(box, align | Qt.AlignVCenter, _fmt_num(v))

        painter.setPen(QPen(border, 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect)


class ProfileGradientChartWidget(QWidget):
    """Line profile chart with optional 1st-derivative |dI/dx| gradient overlay."""

    sampleHovered = Signal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(235)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self._distances = np.empty((0,), dtype=np.float64)
        self._values = np.empty((0,), dtype=np.float64)
        self._grads = np.empty((0,), dtype=np.float64)
        self._show_gradient = True
        self._hover_idx = -1

    def set_profile_result(self, result: Optional[LineProfileResult]):
        if result is None:
            self._distances = np.empty((0,), dtype=np.float64)
            self._values = np.empty((0,), dtype=np.float64)
            self._grads = np.empty((0,), dtype=np.float64)
        else:
            self._distances = np.asarray(result.distances_um, dtype=np.float64)
            self._values = np.asarray(result.values, dtype=np.float64)
            self._grads = np.asarray(result.abs_gradient_dn_per_um, dtype=np.float64)
        self._hover_idx = -1
        self.update()

    def set_profile(self, distances, values):
        self._distances = np.asarray(distances, dtype=np.float64)
        self._values = np.asarray(values, dtype=np.float64)
        if self._values.size >= 2 and self._distances.size == self._values.size and float(self._distances[-1]) > 1e-12:
            self._grads = np.abs(np.gradient(self._values, self._distances))
        else:
            self._grads = np.zeros_like(self._values)
        self._hover_idx = -1
        self.update()

    def set_show_gradient(self, enabled: bool):
        self._show_gradient = bool(enabled)
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(50.0, 16.0, max(40.0, self.width() - 68.0), max(40.0, self.height() - 48.0))

    def mouseMoveEvent(self, event):
        if self._values.size < 2:
            return
        rect = self._plot_rect()
        rel = (event.position().x() - rect.left()) / max(1.0, rect.width())
        if 0.0 <= rel <= 1.0:
            idx = int(np.clip(round(rel * (self._values.size - 1)), 0, self._values.size - 1))
            self._hover_idx = idx
            dist = float(self._distances[idx]) if idx < self._distances.size else 0.0
            val = float(self._values[idx])
            grad = float(self._grads[idx]) if idx < self._grads.size else 0.0
            self.sampleHovered.emit(idx, f"位置 {dist:.2f} μm · 灰度 {val:.1f} DN · 梯度 {grad:.1f} DN/μm")
            self.update()
        elif self._hover_idx != -1:
            self._hover_idx = -1
            self.sampleHovered.emit(-1, "在左侧选“画剖面线”可在图像上重画")
            self.update()

    def leaveEvent(self, event):
        if self._hover_idx != -1:
            self._hover_idx = -1
            self.sampleHovered.emit(-1, "在左侧选“画剖面线”可在图像上重画")
            self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        bg = QColor(ui_color("#FFFFFF", "background"))
        border = QColor(ui_color("#D7DCE3", "border"))
        muted = QColor(ui_color("#64748B", "color"))
        painter.fillRect(self.rect(), bg)

        rect = self._plot_rect()
        if self._values.size < 2:
            painter.setPen(QPen(border, 1))
            painter.drawRect(rect)
            painter.setPen(muted)
            painter.drawText(rect, Qt.AlignCenter, "在左侧选择“画剖面线”并拖过边缘")
            return

        finite_values = self._values[np.isfinite(self._values)]
        if finite_values.size == 0:
            painter.setPen(QPen(border, 1))
            painter.drawRect(rect)
            painter.setPen(muted)
            painter.drawText(rect, Qt.AlignCenter, "剖面采样无有效数据")
            return

        vmin, vmax = float(np.min(finite_values)), float(np.max(finite_values))
        pad = max(1.0, (vmax - vmin) * 0.08)
        lo, hi = vmin - pad, vmax + pad
        span = max(1e-9, hi - lo)
        x_max = max(float(self._distances[-1]), 1e-9)

        font = QFont("Microsoft YaHei UI", 8)
        painter.setFont(font)
        grid_pen = QPen(border, 1)
        for i in range(4):
            frac = i / 3.0
            y = rect.bottom() - frac * rect.height()
            painter.setPen(grid_pen)
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            painter.setPen(muted)
            painter.drawText(QRectF(2.0, y - 8.0, rect.left() - 8.0, 16.0), Qt.AlignRight | Qt.AlignVCenter, _fmt_num(lo + frac * span))

        if self._show_gradient and self._grads.size == self._values.size:
            finite_grads = self._grads[np.isfinite(self._grads)]
            g_max = float(np.max(finite_grads)) if finite_grads.size else 0.0
            if g_max > 1e-12:
                g_top = g_max * 1.12
                g_path = QPainterPath()
                g_started = False
                for idx in range(self._grads.size):
                    gv = float(self._grads[idx])
                    if not np.isfinite(gv):
                        g_started = False
                        continue
                    x = rect.left() + rect.width() * float(self._distances[idx]) / x_max
                    y = rect.bottom() - rect.height() * gv / g_top
                    if not g_started:
                        g_path.moveTo(x, y)
                        g_started = True
                    else:
                        g_path.lineTo(x, y)
                g_pen = QPen(QColor("#F97316"), 1.5)
                g_pen.setCosmetic(True)
                painter.setPen(g_pen)
                painter.setBrush(Qt.NoBrush)
                painter.drawPath(g_path)

        path = QPainterPath()
        v_started = False
        for idx in range(self._values.size):
            vv = float(self._values[idx])
            if not np.isfinite(vv):
                v_started = False
                continue
            x = rect.left() + rect.width() * float(self._distances[idx]) / x_max
            y = rect.bottom() - rect.height() * (vv - lo) / span
            if not v_started:
                path.moveTo(x, y)
                v_started = True
            else:
                path.lineTo(x, y)
        v_pen = QPen(QColor(ui_color("#2563EB", "color")), 2.0)
        v_pen.setCosmetic(True)
        painter.setPen(v_pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(path)

        if 0 <= self._hover_idx < self._values.size and np.isfinite(self._values[self._hover_idx]):
            hx = rect.left() + rect.width() * float(self._distances[self._hover_idx]) / x_max
            hy = rect.bottom() - rect.height() * (float(self._values[self._hover_idx]) - lo) / span
            painter.setPen(QPen(muted, 1.0, Qt.DashLine))
            painter.drawLine(QPointF(hx, rect.top()), QPointF(hx, rect.bottom()))
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(ui_color("#2563EB", "color")))
            painter.drawEllipse(QPointF(hx, hy), 4.2, 4.2)

        painter.setPen(muted)
        painter.drawText(QRectF(rect.left(), rect.bottom() + 6.0, 72.0, 16.0), Qt.AlignLeft | Qt.AlignVCenter, "0 μm")
        painter.drawText(QRectF(rect.right() - 72.0, rect.bottom() + 6.0, 72.0, 16.0), Qt.AlignRight | Qt.AlignVCenter, f"{x_max:.2f} μm")

        painter.setPen(QPen(border, 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect)


class ExposureSweepChartWidget(QWidget):
    """Brightness-sorted exposure sweep chart (no exposure-time ms required)."""

    frameSelected = Signal(int)
    pointHovered = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(205)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._summary: Optional[ExposureSweepSummary] = None
        self._metric = "shift"  # "shift" | "residual" | "saturation"
        self._selected_index = -1
        self._hover_index = -1

    def set_summary(self, summary: Optional[ExposureSweepSummary], selected_index: int = -1):
        self._summary = summary
        self._selected_index = selected_index
        self._hover_index = -1
        self.update()

    def set_metric(self, metric: str):
        self._metric = metric
        self.update()

    def set_selected_index(self, index: int):
        self._selected_index = int(index)
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(56.0, 24.0, max(40.0, self.width() - 86.0), max(40.0, self.height() - 56.0))

    def _idx_to_x(self, idx: int, count: int, rect: QRectF) -> float:
        if count <= 1:
            return rect.center().x()
        return rect.left() + (float(idx) / float(count - 1)) * rect.width()

    def _nearest_index(self, px: float, rect: QRectF) -> int:
        if self._summary is None or not self._summary.points:
            return -1
        n = len(self._summary.points)
        if n == 1:
            return 0
        rel = float(np.clip((px - rect.left()) / max(1.0, rect.width()), 0.0, 1.0))
        return int(round(rel * (n - 1)))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._summary and self._summary.points:
            idx = self._nearest_index(event.position().x(), self._plot_rect())
            if 0 <= idx < len(self._summary.points):
                self._selected_index = idx
                self.frameSelected.emit(idx)
                self.update()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if not self._summary or not self._summary.points:
            return
        rect = self._plot_rect()
        px = event.position().x()
        if rect.left() - 12.0 <= px <= rect.right() + 12.0:
            idx = self._nearest_index(px, rect)
            if idx != self._hover_index:
                self._hover_index = idx
                self.update()
            pt = self._summary.points[idx]
            if pt.valid:
                msg = f"{pt.label} · 亮度 {pt.roi_p99:.0f} DN · 过曝 {pt.over_pct:.1f}% · 相对推荐帧偏移 {pt.pos_shift_um:.4f} μm · {pt.status}"
            else:
                msg = f"{pt.label} · 亮度 {pt.roi_p99:.0f} DN · 识别失败"
            self.pointHovered.emit(msg)
        elif self._hover_index != -1:
            self._hover_index = -1
            self.pointHovered.emit("点击任意点或下方表格行，可在左侧实时对比该张图片")
            self.update()

    def leaveEvent(self, event):
        if self._hover_index != -1:
            self._hover_index = -1
            self.pointHovered.emit("点击任意点或下方表格行，可在左侧实时对比该张图片")
            self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        bg = QColor(ui_color("#FFFFFF", "background"))
        border = QColor(ui_color("#D7DCE3", "border"))
        muted = QColor(ui_color("#64748B", "color"))
        painter.fillRect(self.rect(), bg)

        rect = self._plot_rect()
        if not self._summary or not self._summary.points:
            painter.setPen(QPen(border, 1))
            painter.drawRect(rect)
            painter.setPen(muted)
            painter.drawText(rect, Qt.AlignCenter, "不动样品，从暗到亮拍 5–10 张图导入即可（无需标注曝光时间）")
            return

        points = self._summary.points
        n = len(points)
        font = QFont("Microsoft YaHei UI", 8)
        painter.setFont(font)

        if self._metric == "residual":
            color = QColor("#8B5CF6")
            vals = [p.residual_um if p.valid else float("nan") for p in points]
            unit_fmt = lambda v: f"{v:.3f}"
        elif self._metric == "saturation":
            color = QColor("#EF4444")
            vals = [p.over_pct for p in points]
            unit_fmt = lambda v: f"{v:.0f}%"
        else:
            color = QColor(ui_color("#2563EB", "color"))
            vals = [p.pos_shift_um if p.valid else float("nan") for p in points]
            unit_fmt = lambda v: f"{v:.3f}"

        finite_vals = [v for v in vals if np.isfinite(v)]
        if not finite_vals:
            painter.setPen(QPen(border, 1))
            painter.drawRect(rect)
            painter.setPen(muted)
            painter.drawText(rect, Qt.AlignCenter, "当前序列无有效测量点")
            return

        hi = max(0.01 if self._metric != "saturation" else 5.0, float(max(finite_vals)) * 1.2)
        lo = 0.0
        span = max(1e-9, hi - lo)

        # Green stable plateau shading
        if self._summary.plateau_indices:
            p0, p1 = min(self._summary.plateau_indices), max(self._summary.plateau_indices)
            step = rect.width() / max(1, n - 1) if n > 1 else rect.width() * 0.25
            x_left = max(rect.left(), self._idx_to_x(p0, n, rect) - 0.38 * step)
            x_right = min(rect.right(), self._idx_to_x(p1, n, rect) + 0.38 * step)
            painter.fillRect(QRectF(x_left, rect.top(), max(4.0, x_right - x_left), rect.height()), QColor(16, 185, 129, 32))
            painter.setPen(QColor("#10B981"))
            painter.drawText(QRectF(x_left, 4.0, max(64.0, x_right - x_left), 16.0), Qt.AlignCenter, "推荐稳定区")

        # Horizontal grid & Y ticks
        grid_pen = QPen(border, 1)
        for i in range(4):
            frac = i / 3.0
            y = rect.bottom() - frac * rect.height()
            painter.setPen(grid_pen)
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            painter.setPen(muted)
            painter.drawText(QRectF(2.0, y - 8.0, rect.left() - 8.0, 16.0), Qt.AlignRight | Qt.AlignVCenter, unit_fmt(lo + frac * span))

        # Curve
        path = QPainterPath()
        started = False
        for idx, v in enumerate(vals):
            if not np.isfinite(v):
                started = False
                continue
            x = self._idx_to_x(idx, n, rect)
            y = rect.bottom() - ((v - lo) / span) * rect.height()
            if not started:
                path.moveTo(x, y)
                started = True
            else:
                path.lineTo(x, y)
        pen = QPen(color, 2.2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(path)

        # Markers
        for idx, v in enumerate(vals):
            if not np.isfinite(v):
                continue
            x = self._idx_to_x(idx, n, rect)
            y = rect.bottom() - ((v - lo) / span) * rect.height()
            pt = points[idx]
            is_rec = idx == self._summary.recommended_index
            is_sel = idx == self._selected_index
            dot_col = QColor("#EF4444") if pt.over_pct > 0.05 else (QColor("#10B981") if is_rec else color)
            if is_sel:
                painter.setPen(QPen(QColor("#F59E0B"), 2.0))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(QPointF(x, y), 7.5, 7.5)
            painter.setPen(Qt.NoPen)
            painter.setBrush(dot_col)
            painter.drawEllipse(QPointF(x, y), 5.2 if is_rec else 3.8, 5.2 if is_rec else 3.8)

        if 0 <= self._hover_index < n:
            hx = self._idx_to_x(self._hover_index, n, rect)
            painter.setPen(QPen(muted, 1.0, Qt.DashLine))
            painter.drawLine(QPointF(hx, rect.top()), QPointF(hx, rect.bottom()))

        # X-axis labels: #Index + brightness (DN) — zero ms dependency
        painter.setPen(muted)
        step_lbl = max(1, int(np.ceil(n / 6.0)))
        for idx in range(0, n, step_lbl):
            pt = points[idx]
            x = self._idx_to_x(idx, n, rect)
            painter.drawText(QRectF(x - 28.0, rect.bottom() + 4.0, 56.0, 14.0), Qt.AlignCenter, f"#{idx + 1}")
            painter.drawText(QRectF(x - 28.0, rect.bottom() + 17.0, 56.0, 14.0), Qt.AlignCenter, f"{int(round(pt.roi_p99))} DN")

        painter.setPen(QPen(border, 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect)


def _make_stat_card(title: str) -> Tuple[QFrame, QLabel]:
    card = QFrame()
    card.setObjectName("diagStatCard")
    card.setStyleSheet(
        "QFrame#diagStatCard { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 7px; }"
    )
    lay = QVBoxLayout(card)
    lay.setContentsMargins(10, 7, 10, 7)
    lay.setSpacing(2)
    head = QLabel(title)
    head.setStyleSheet("color: #64748B; font-size: 11px;")
    val = QLabel("—")
    val.setStyleSheet("color: #0F172A; font-size: 13px; font-weight: 600;")
    val.setTextInteractionFlags(Qt.TextSelectableByMouse)
    lay.addWidget(head)
    lay.addWidget(val)
    return card, val


class ImageDiagnosticsDialog(QDialog):
    """Streamlined V2 Image Diagnostics dialog: Histogram, Line Profile, and Brightness-Sorted Exposure Sweep."""

    def __init__(self, parent=None, source_provider: Optional[Callable[[], List[DiagnosticSource]]] = None):
        super().__init__(parent)
        self.setWindowTitle(f"图像质量与曝光诊断 · V{__version__}")
        self.setMinimumSize(900, 580)
        self.resize(1160, 720)

        self._source_provider = source_provider or (
            (lambda: collect_diagnostic_sources(parent)) if parent is not None else (lambda: [])
        )
        self._sources: List[DiagnosticSource] = []
        self._source: Optional[DiagnosticSource] = None

        self._tool = "roi"
        self._active_tab = 0  # 0 = histogram, 1 = profile, 2 = exposure sweep
        self._active_roi_key = "full"
        self._custom_roi: Optional[Roi] = None
        self._bc_min = 0.0
        self._bc_max = 255.0
        self._line_start: Optional[Tuple[float, float]] = None
        self._line_end: Optional[Tuple[float, float]] = None
        self._last_hist: Optional[HistogramResult] = None
        self._last_profile: Optional[LineProfileResult] = None
        self._sweep_frames: List[ExposureFrame] = []
        self._sweep_summary: Optional[ExposureSweepSummary] = None
        self._sweep_roi: Optional[Roi] = None
        self._sweep_params: Optional[DetectionParams] = None
        self._sweep_config: Optional[MeasurementConfig] = None
        self._sweep_selected_idx = -1

        self.setStyleSheet(
            "QDialog { background: #F5F7FA; }"
            "QFrame#diagPanel { background: #FFFFFF; border: 1px solid #DCE2EA; border-radius: 10px; }"
            "QFrame#diagChartBox { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; }"
            "QPushButton, QComboBox { background: #FFFFFF; color: #1E293B; border: 1px solid #CBD5E1; border-radius: 6px; padding: 5px 11px; }"
            "QPushButton:hover { background: #F1F5F9; }"
            "QPushButton:checked { background: #2563EB; color: #FFFFFF; border-color: #2563EB; }"
            "QLabel { color: #1E293B; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(10)

        # ---- Compact single-line header ----
        header_card = QFrame()
        header_card.setObjectName("diagPanel")
        header_layout = QHBoxLayout(header_card)
        header_layout.setContentsMargins(12, 8, 12, 8)
        header_layout.setSpacing(8)

        title_lbl = QLabel("<b>图像诊断</b>")
        header_layout.addWidget(title_lbl)

        self.image_meta_label = QLabel("未导入图像")
        self.image_meta_label.setStyleSheet(
            "background: #F8FAFC; color: #475569; border: 1px solid #E2E8F0; border-radius: 6px; padding: 4px 8px; font-size: 12px;"
        )
        header_layout.addWidget(self.image_meta_label)

        # Kept for backward compatibility (hidden subtitle label)
        self.instruction_label = QLabel("")
        self.instruction_label.hide()

        header_layout.addStretch(1)

        self.frame_nav_widget = QWidget()
        frame_nav_layout = QHBoxLayout(self.frame_nav_widget)
        frame_nav_layout.setContentsMargins(0, 0, 0, 0)
        frame_nav_layout.setSpacing(4)
        self.frame_prev_btn = QPushButton("‹")
        self.frame_prev_btn.setFixedWidth(28)
        self.frame_prev_btn.setFocusPolicy(Qt.NoFocus)
        self.frame_prev_btn.setToolTip("切换到上一张图（支持 ← / ↑ 键）")
        self.frame_prev_btn.clicked.connect(lambda: self._step_frame(-1))
        self.frame_index_label = QLabel("1/1")
        self.frame_index_label.setAlignment(Qt.AlignCenter)
        self.frame_index_label.setMinimumWidth(48)
        self.frame_index_label.setStyleSheet("color: #475569; font-size: 12px;")
        self.frame_next_btn = QPushButton("›")
        self.frame_next_btn.setFixedWidth(28)
        self.frame_next_btn.setFocusPolicy(Qt.NoFocus)
        self.frame_next_btn.setToolTip("切换到下一张图（支持 → / ↓ 键）")
        self.frame_next_btn.clicked.connect(lambda: self._step_frame(1))
        frame_nav_layout.addWidget(self.frame_prev_btn)
        frame_nav_layout.addWidget(self.frame_index_label)
        frame_nav_layout.addWidget(self.frame_next_btn)
        self.frame_nav_widget.hide()
        header_layout.addWidget(self.frame_nav_widget)

        self.layer_combo = QComboBox()
        self.layer_combo.currentIndexChanged.connect(self._on_layer_changed)
        self.layer_combo.hide()
        header_layout.addWidget(self.layer_combo)

        self.sync_btn = QPushButton("同步主图")
        self.sync_btn.clicked.connect(self.sync_from_main)
        header_layout.addWidget(self.sync_btn)

        self.export_csv_btn = QPushButton("导出 CSV")
        self.export_csv_btn.clicked.connect(self._export_current_csv)
        header_layout.addWidget(self.export_csv_btn)
        root.addWidget(header_card)

        # ---- Main 2-column splitter ----
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left pane: single toolbar row + image canvas + 1-line pixel readout
        left_panel = QFrame()
        left_panel.setObjectName("diagPanel")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(12, 10, 12, 10)
        left_layout.setSpacing(8)

        tool_row = QHBoxLayout()
        tool_row.setSpacing(6)
        self.tool_group = QButtonGroup(self)
        self.tool_buttons = {}
        for key, text in (("roi", "选 ROI"), ("rect", "临时框选"), ("line", "画剖面线")):
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.clicked.connect(lambda checked=False, t=key: self.set_tool(t))
            self.tool_group.addButton(btn)
            self.tool_buttons[key] = btn
            tool_row.addWidget(btn)
        self.tool_buttons["roi"].setChecked(True)

        tool_row.addStretch(1)
        self.highlight_sat_check = QCheckBox("过曝标红")
        self.highlight_sat_check.setChecked(True)
        self.highlight_sat_check.toggled.connect(self._refresh_preview_and_charts)
        tool_row.addWidget(self.highlight_sat_check)

        fit_btn = QPushButton("适应")
        fit_btn.clicked.connect(lambda: self.preview_canvas.fit_to_view())
        tool_row.addWidget(fit_btn)
        left_layout.addLayout(tool_row)

        self.preview_canvas = DiagnosticPreviewCanvas(self)
        self.preview_canvas.pixelHovered.connect(self._on_pixel_hovered)
        self.preview_canvas.roiClicked.connect(self._on_canvas_roi_clicked)
        self.preview_canvas.customRoiChanged.connect(self._on_custom_roi_changed)
        self.preview_canvas.profileLineChanged.connect(self._on_profile_line_changed)
        left_layout.addWidget(self.preview_canvas, 1)

        self.pixel_status_label = QLabel("移动鼠标到图像上查看坐标与原始灰度 · 只读分析，不改原图")
        self.pixel_status_label.setStyleSheet("color: #64748B; font-size: 11px;")
        left_layout.addWidget(self.pixel_status_label)

        splitter.addWidget(left_panel)

        # Right pane: 3 clean tabs
        right_panel = QFrame()
        right_panel.setObjectName("diagPanel")
        right_outer = QVBoxLayout(right_panel)
        right_outer.setContentsMargins(12, 10, 12, 10)
        right_outer.setSpacing(8)

        tab_row = QHBoxLayout()
        tab_row.setSpacing(6)
        self.tab_group = QButtonGroup(self)
        self.hist_tab_btn = QPushButton("灰度直方图")
        self.hist_tab_btn.setCheckable(True)
        self.hist_tab_btn.setChecked(True)
        self.profile_tab_btn = QPushButton("灰度剖面")
        self.profile_tab_btn.setCheckable(True)
        self.sweep_tab_btn = QPushButton("曝光扫描")
        self.sweep_tab_btn.setCheckable(True)
        self.tab_group.addButton(self.hist_tab_btn, 0)
        self.tab_group.addButton(self.profile_tab_btn, 1)
        self.tab_group.addButton(self.sweep_tab_btn, 2)
        self.tab_group.idClicked.connect(self.set_active_tab)
        tab_row.addWidget(self.hist_tab_btn)
        tab_row.addWidget(self.profile_tab_btn)
        tab_row.addWidget(self.sweep_tab_btn)
        tab_row.addStretch(1)

        self.tab_subtitle_label = QLabel("判断当前曝光是否合适")
        self.tab_subtitle_label.setStyleSheet("color: #64748B; font-size: 11px;")
        tab_row.addWidget(self.tab_subtitle_label)
        right_outer.addLayout(tab_row)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_histogram_page())
        self.stack.addWidget(self._build_profile_page())
        self.stack.addWidget(self._build_exposure_sweep_page())
        right_outer.addWidget(self.stack, 1)

        self.plot = self.profile_chart

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 7)
        splitter.setSizes([480, 650])
        root.addWidget(splitter, 1)

        # Compact footer
        footer = QHBoxLayout()
        self.status_label = QLabel("就绪。")
        self.status_label.setStyleSheet("color: #64748B; font-size: 11px;")
        footer.addWidget(self.status_label, 1)
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.close)
        footer.addWidget(close_btn)
        root.addLayout(footer)
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

    def _build_histogram_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 2, 0)
        layout.setSpacing(8)

        # Row 1: ROI selector + live hover readout
        roi_row = QHBoxLayout()
        roi_row.setSpacing(8)
        roi_row.addWidget(QLabel("统计区域"))
        self.roi_combo = QComboBox()
        self.roi_combo.setMinimumWidth(190)
        self.roi_combo.currentIndexChanged.connect(self._on_roi_combo_changed)
        roi_row.addWidget(self.roi_combo)
        roi_row.addStretch(1)
        self.hist_hover_label = QLabel("悬停柱状图查看灰度与像素数")
        self.hist_hover_label.setStyleSheet("color: #64748B; font-size: 11px;")
        roi_row.addWidget(self.hist_hover_label)
        layout.addLayout(roi_row)

        # Plain-language exposure verdict banner (also aliased as sat_alert_label for tests)
        self.verdict_label = QLabel("等待导入图像")
        self.verdict_label.setWordWrap(True)
        self.verdict_label.setStyleSheet(
            "background: #ECFDF5; color: #065F46; border: 1px solid #34D399; border-radius: 7px; padding: 8px 10px; font-size: 12px;"
        )
        self.sat_alert_label = self.verdict_label
        layout.addWidget(self.verdict_label)

        # Clean histogram chart
        chart_frame = QFrame()
        chart_frame.setObjectName("diagChartBox")
        chart_lay = QVBoxLayout(chart_frame)
        chart_lay.setContentsMargins(6, 6, 6, 6)
        self.hist_chart = HistogramChartWidget(self)
        self.hist_chart.binHovered.connect(self.hist_hover_label.setText)
        chart_lay.addWidget(self.hist_chart)
        layout.addWidget(chart_frame)

        # 4 core numbers only
        stats_grid = QGridLayout()
        stats_grid.setSpacing(6)
        self.hist_stat_labels = {}
        for col, (key, title) in enumerate((
            ("mean", "平均亮度"),
            ("min_max", "最小 – 最大"),
            ("over", "过曝占比"),
            ("count", "像素数"),
        )):
            card, val_lbl = _make_stat_card(title)
            self.hist_stat_labels[key] = val_lbl
            stats_grid.addWidget(card, 0, col)
        layout.addLayout(stats_grid)

        # Collapsible Advanced Options (collapsed by default to keep UI calm)
        self.advanced_toggle_btn = QPushButton("高级选项 ▸")
        self.advanced_toggle_btn.setCheckable(True)
        self.advanced_toggle_btn.toggled.connect(self._on_advanced_toggled)
        layout.addWidget(self.advanced_toggle_btn, alignment=Qt.AlignLeft)

        self.advanced_box = QFrame()
        self.advanced_box.setObjectName("diagChartBox")
        adv_lay = QVBoxLayout(self.advanced_box)
        adv_lay.setContentsMargins(10, 8, 10, 8)
        adv_lay.setSpacing(8)

        adv_row1 = QHBoxLayout()
        adv_row1.setSpacing(10)
        self.log_scale_btn = QCheckBox("Log 对数纵轴")
        self.log_scale_btn.toggled.connect(self._on_hist_display_toggled)
        adv_row1.addWidget(self.log_scale_btn)

        self.full_range_btn = QCheckBox("固定全位深横轴")
        self.full_range_btn.setChecked(True)
        self.full_range_btn.toggled.connect(lambda *_: self._recompute_histogram())
        adv_row1.addWidget(self.full_range_btn)

        adv_row1.addWidget(QLabel("Bins"))
        self.bins_combo = QComboBox()
        for count in HISTOGRAM_BIN_OPTIONS:
            self.bins_combo.addItem(str(count), count)
        self.bins_combo.setCurrentIndex(HISTOGRAM_BIN_OPTIONS.index(128))
        self.bins_combo.currentIndexChanged.connect(lambda *_: self._recompute_histogram())
        adv_row1.addWidget(self.bins_combo)
        adv_row1.addStretch(1)
        adv_lay.addLayout(adv_row1)

        adv_row2 = QHBoxLayout()
        adv_row2.setSpacing(8)
        adv_row2.addWidget(QLabel("伪彩预览"))
        self.lut_combo = QComboBox()
        for key, label in LUT_OPTIONS:
            self.lut_combo.addItem(label, key)
        self.lut_combo.currentIndexChanged.connect(self._refresh_preview_and_charts)
        adv_row2.addWidget(self.lut_combo)

        self.bc_auto_btn = QPushButton("自动增强显示")
        self.bc_auto_btn.clicked.connect(self._auto_stretch_bc)
        self.bc_reset_btn = QPushButton("还原显示")
        self.bc_reset_btn.clicked.connect(self._reset_bc)
        self.copy_stats_btn = QPushButton("复制详细统计")
        self.copy_stats_btn.clicked.connect(self._copy_current_stats)
        adv_row2.addWidget(self.bc_auto_btn)
        adv_row2.addWidget(self.bc_reset_btn)
        adv_row2.addWidget(self.copy_stats_btn)
        adv_row2.addStretch(1)
        adv_lay.addLayout(adv_row2)

        self.adv_stats_label = QLabel("中位数 — · 标准差 — · P1 / P99 —")
        self.adv_stats_label.setStyleSheet("color: #64748B; font-size: 11px;")
        adv_lay.addWidget(self.adv_stats_label)

        self.list_toggle_btn = QPushButton("展开分箱明细表")
        self.list_toggle_btn.setCheckable(True)
        self.list_toggle_btn.toggled.connect(self._on_list_toggled)
        adv_lay.addWidget(self.list_toggle_btn, alignment=Qt.AlignLeft)

        self.hist_table = QTableWidget(0, 5)
        self.hist_table.setHorizontalHeaderLabels(["分箱 #", "灰度区间", "像素数", "占比", "累计占比"])
        self.hist_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.hist_table.verticalHeader().setVisible(False)
        self.hist_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.hist_table.setMaximumHeight(160)
        self.hist_table.hide()
        adv_lay.addWidget(self.hist_table)

        self.advanced_box.hide()
        layout.addWidget(self.advanced_box)

        layout.addStretch(1)
        scroll.setWidget(page)
        return scroll

    def _build_profile_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)
        ctrl_row.addWidget(QLabel("线宽降噪"))
        self.line_width_slider = QSlider(Qt.Horizontal)
        self.line_width_slider.setRange(1, 15)
        self.line_width_slider.setSingleStep(2)
        self.line_width_slider.setPageStep(2)
        self.line_width_slider.setValue(5)
        self.line_width_slider.setFixedWidth(120)
        self.line_width_slider.valueChanged.connect(self._on_line_width_changed)
        ctrl_row.addWidget(self.line_width_slider)

        self.line_width_label = QLabel("5 px")
        self.line_width_label.setMinimumWidth(38)
        ctrl_row.addWidget(self.line_width_label)

        self.show_gradient_check = QCheckBox("显示边缘梯度")
        self.show_gradient_check.setChecked(True)
        self.show_gradient_check.toggled.connect(self._on_show_gradient_toggled)
        ctrl_row.addWidget(self.show_gradient_check)
        ctrl_row.addStretch(1)

        self.profile_hover_label = QLabel("在左侧选“画剖面线”可在图像上重画")
        self.profile_hover_label.setStyleSheet("color: #64748B; font-size: 11px;")
        ctrl_row.addWidget(self.profile_hover_label)
        layout.addLayout(ctrl_row)

        chart_frame = QFrame()
        chart_frame.setObjectName("diagChartBox")
        chart_lay = QVBoxLayout(chart_frame)
        chart_lay.setContentsMargins(6, 6, 6, 6)
        self.profile_chart = ProfileGradientChartWidget(self)
        self.profile_chart.sampleHovered.connect(self._on_profile_sample_hovered)
        chart_lay.addWidget(self.profile_chart, 1)
        layout.addWidget(chart_frame, 1)

        # 3 core numbers
        stats_grid = QGridLayout()
        stats_grid.setSpacing(6)
        self.profile_stat_labels = {}
        for col, (key, title) in enumerate((
            ("length", "剖面长度"),
            ("pv", "对比度 (亮暗差)"),
            ("max_grad", "边缘锐度 (最大梯度)"),
        )):
            card, val_lbl = _make_stat_card(title)
            self.profile_stat_labels[key] = val_lbl
            stats_grid.addWidget(card, 0, col)
        layout.addLayout(stats_grid)

        self.stats_label = QLabel("")
        self.stats_label.hide()
        return page

    def _build_exposure_sweep_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self.sweep_use_batch_btn = QPushButton("使用当前批量图")
        self.sweep_use_batch_btn.clicked.connect(self.load_batch_exposure_sweep)
        self.sweep_use_batch_btn.hide()
        action_row.addWidget(self.sweep_use_batch_btn)

        self.sweep_import_btn = QPushButton("选择多张图片")
        self.sweep_import_btn.clicked.connect(self._import_exposure_sweep_files)
        action_row.addWidget(self.sweep_import_btn)

        self.sweep_rerun_btn = QPushButton("重新评估")
        self.sweep_rerun_btn.setEnabled(False)
        self.sweep_rerun_btn.clicked.connect(self._run_exposure_sweep)
        action_row.addWidget(self.sweep_rerun_btn)

        action_row.addStretch(1)
        action_row.addWidget(QLabel("曲线"))
        self.sweep_metric_combo = QComboBox()
        self.sweep_metric_combo.addItem("相对推荐帧偏移 (μm)", "shift")
        self.sweep_metric_combo.addItem("拟合残差 RMS (μm)", "residual")
        self.sweep_metric_combo.addItem("过曝占比 (%)", "saturation")
        self.sweep_metric_combo.currentIndexChanged.connect(self._on_sweep_metric_changed)
        action_row.addWidget(self.sweep_metric_combo)
        layout.addLayout(action_row)

        self.sweep_rec_label = QLabel(
            "现场操作：样品不动，从暗到亮拍 5–10 张图导入即可（支持直接复用主界面批量图，无需标注曝光时间）。"
        )
        self.sweep_rec_label.setWordWrap(True)
        self.sweep_rec_label.setStyleSheet(
            "background: #ECFDF5; color: #065F46; border: 1px solid #34D399; border-radius: 7px; padding: 8px 10px; font-size: 12px;"
        )
        layout.addWidget(self.sweep_rec_label)

        chart_frame = QFrame()
        chart_frame.setObjectName("diagChartBox")
        chart_lay = QVBoxLayout(chart_frame)
        chart_lay.setContentsMargins(8, 6, 8, 6)
        chart_lay.setSpacing(4)

        self.sweep_hover_label = QLabel("点击任意点或下方表格行，可在左侧实时对比该张图片")
        self.sweep_hover_label.setStyleSheet("color: #64748B; font-size: 11px;")
        chart_lay.addWidget(self.sweep_hover_label)

        self.sweep_chart = ExposureSweepChartWidget(self)
        self.sweep_chart.frameSelected.connect(self._select_sweep_frame)
        self.sweep_chart.pointHovered.connect(self.sweep_hover_label.setText)
        chart_lay.addWidget(self.sweep_chart, 1)
        layout.addWidget(chart_frame, 1)

        # Clean 5-column decision table (no ms column!)
        self.sweep_table = QTableWidget(0, 5)
        self.sweep_table.setHorizontalHeaderLabels(["图片名", "最高亮度", "过曝", "相对推荐帧偏移", "结论"])
        self.sweep_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.sweep_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.sweep_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.sweep_table.verticalHeader().setVisible(False)
        self.sweep_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.sweep_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.sweep_table.setSelectionMode(QTableWidget.SingleSelection)
        self.sweep_table.setMaximumHeight(200)
        self.sweep_table.cellClicked.connect(lambda row, _col: self._select_sweep_frame(row))
        layout.addWidget(self.sweep_table)

        return page

    # ---- Public API & synchronization ----

    def _refresh_batch_sweep_button(self):
        count = count_batch_images(self.parent())
        self.sweep_use_batch_btn.setVisible(True)
        self.sweep_use_batch_btn.setEnabled(count > 0)
        if count > 0:
            self.sweep_use_batch_btn.setText(f"使用主页面批量图 ({count} 张)")
            self.sweep_use_batch_btn.setToolTip("直接复用 SOMA 主页面「批量测量」已导入的图像序列")
        else:
            self.sweep_use_batch_btn.setText("使用主页面批量图")
            self.sweep_use_batch_btn.setToolTip("请先在 SOMA 主页面「批量测量」导入多张图像，即可在此一键复用")

    def sync_from_main(self, preferred_layer: Optional[str] = None, *, preserve_view: bool = False):
        self._refresh_batch_sweep_button()
        sources = list(self._source_provider() or [])
        self._sources = sources
        self.layer_combo.blockSignals(True)
        self.layer_combo.clear()
        for src in sources:
            self.layer_combo.addItem(f"{src.layer_label} · {src.image.display_name}", src.layer)
        self.layer_combo.setVisible(len(sources) > 1)

        target_index = 0
        if preferred_layer:
            for idx, src in enumerate(sources):
                if src.layer == preferred_layer:
                    target_index = idx
                    break
        elif self._source is not None:
            for idx, src in enumerate(sources):
                if src.layer == self._source.layer:
                    target_index = idx
                    break
        if sources:
            self.layer_combo.setCurrentIndex(target_index)
        self.layer_combo.blockSignals(False)

        if sources:
            self.load_source(sources[target_index], preserve_view=preserve_view)
            self.status_label.setText(f"已同步：{sources[target_index].image.display_name}")
        else:
            self._source = None
            self.image_meta_label.setText("未导入图像")
            self.preview_canvas.set_rgb_image(np.zeros((1, 1, 3), dtype=np.uint8), reset_view=True)
            self.hist_chart.set_histogram(None)
            self.profile_chart.set_profile_result(None)
            self.status_label.setText("当前未导入图像，可在“曝光扫描”导入多张不同亮度图片，或先在主界面导入图像。")
        self._refresh_frame_nav()

    def load_source(self, source: DiagnosticSource, *, preserve_view: bool = False):
        keep_view = (
            preserve_view
            and self._source is not None
            and self._source.image.gray.shape == source.image.gray.shape
        )
        prev_roi_key = self._active_roi_key if keep_view else None
        prev_custom_roi = self._custom_roi if keep_view else None
        self._source = source
        self._custom_roi = prev_custom_roi
        h, w = source.image.gray.shape[:2]
        dtype_str = source.image.source_dtype or str(np.asarray(source.image.gray).dtype)
        self.image_meta_label.setText(f"{source.image.display_name} · {w}×{h} · {dtype_str}")

        self.roi_combo.blockSignals(True)
        self.roi_combo.clear()
        for choice in source.rois:
            self.roi_combo.addItem(choice.label, choice.key)
        desired_key = prev_roi_key if (prev_roi_key and self.roi_combo.findData(prev_roi_key) >= 0) else source.selected_roi_key
        idx = self.roi_combo.findData(desired_key)
        self.roi_combo.setCurrentIndex(max(0, idx))
        self._active_roi_key = str(self.roi_combo.currentData() or "full")
        self.roi_combo.blockSignals(False)

        lo, hi, has_sat = bit_depth_limits(source.image)
        if has_sat and hi > 255.0:
            gray = np.asarray(source.image.gray, dtype=np.float64)
            finite = gray[np.isfinite(gray)]
            if finite.size:
                self._bc_min = float(np.min(finite))
                self._bc_max = max(self._bc_min + 1.0, float(np.max(finite)))
            else:
                self._bc_min, self._bc_max = lo, hi
        else:
            self._bc_min, self._bc_max = lo, max(lo + 1.0, hi)

        if not keep_view or self._line_start is None or self._line_end is None:
            self._line_start, self._line_end = default_profile_segment((h, w), self._active_roi())
        self._recompute_histogram()
        self._recompute_profile()
        self._refresh_preview_and_charts(reset_view=not keep_view)
        self._refresh_frame_nav()

    def set_tool(self, tool: str):
        self._tool = tool
        for key, btn in self.tool_buttons.items():
            btn.setChecked(key == tool)
        self.preview_canvas.set_tool(tool)
        if tool == "line":
            self.set_active_tab(1)
        elif tool == "rect":
            self.set_active_tab(0)
        self._refresh_preview_and_charts()

    def set_active_tab(self, index: int):
        idx = int(index)
        self._active_tab = idx if idx in (0, 1, 2) else 0
        self.hist_tab_btn.setChecked(self._active_tab == 0)
        self.profile_tab_btn.setChecked(self._active_tab == 1)
        self.sweep_tab_btn.setChecked(self._active_tab == 2)
        self.stack.setCurrentIndex(self._active_tab)
        subtitles = {
            0: "判断当前曝光是否合适",
            1: "检查边缘是否清晰锐利",
            2: "从多张不同亮度图中选出最稳的一张",
        }
        self.tab_subtitle_label.setText(subtitles[self._active_tab])
        self._refresh_preview_and_charts()

    def set_profile(self, payload: dict):
        values = np.asarray(payload.get("values", []), dtype=float)
        distances = np.asarray(payload.get("distances_um", []), dtype=float)
        start_px = payload.get("start_px")
        end_px = payload.get("end_px")
        if start_px is not None and end_px is not None and self._source is not None:
            self._line_start = (float(start_px[0]), float(start_px[1]))
            self._line_end = (float(end_px[0]), float(end_px[1]))
            self._recompute_profile()
            self.set_active_tab(1)
            return
        self.profile_chart.set_profile(distances, values)
        if values.size:
            length_um = float(distances[-1]) if distances.size else 0.0
            pv = float(np.ptp(values))
            self.profile_stat_labels["length"].setText(f"{length_um:.2f} μm")
            self.profile_stat_labels["pv"].setText(f"{pv:.1f} DN")

    # ---- Internal computation & rendering ----

    def _active_roi_choice(self) -> Tuple[Optional[Roi], str, str]:
        if self._source is None:
            return None, "整图", ""
        shape = self._source.image.gray.shape[:2]
        if self._active_roi_key == "custom" and self._custom_roi is not None:
            return self._custom_roi, "临时框选区域", describe_roi_mask(self._custom_roi, shape)
        for choice in self._source.rois:
            if choice.key == self._active_roi_key:
                return choice.roi, choice.label, choice.mask_tag
        return None, "整图", describe_roi_mask(None, shape)

    def _active_roi(self) -> Optional[Roi]:
        roi, _, _ = self._active_roi_choice()
        return roi

    def _recompute_histogram(self):
        if self._source is None:
            return
        roi, label, tag = self._active_roi_choice()
        bins = int(self.bins_combo.currentData() or 128)
        full_range = self.full_range_btn.isChecked()
        result = compute_roi_histogram(
            self._source.image,
            roi,
            bins=bins,
            full_range=full_range,
            roi_label=label,
            mask_tag=tag,
        )
        self._last_hist = result
        self.hist_chart.set_histogram(result)
        self._update_histogram_stats_ui(result)
        self._refresh_preview_and_charts()

    def _update_histogram_stats_ui(self, r: HistogramResult):
        if r.count == 0:
            for lbl in self.hist_stat_labels.values():
                lbl.setText("—")
            self.verdict_label.setText("当前区域无有效像素")
            self.hist_table.setRowCount(0)
            return

        self.hist_stat_labels["mean"].setText(f"{r.mean:.1f} DN")
        self.hist_stat_labels["min_max"].setText(f"{_fmt_num(r.minimum)} – {_fmt_num(r.maximum)}")
        self.hist_stat_labels["over"].setText(f"{r.over_pct:.1f}%" if r.has_saturation_limits else "N/A")
        self.hist_stat_labels["count"].setText(f"{r.count:,}")
        self.adv_stats_label.setText(
            f"中位数 {r.median:.1f} · 标准差 {r.std:.1f} · P1 / P99 = {_fmt_num(r.p1)} / {_fmt_num(r.p99)} · {r.mask_tag}"
        )

        # Plain-language verdict banner
        if r.has_saturation_limits:
            span = max(1e-9, r.high_limit - r.low_limit)
            fs_pct = 100.0 * (r.p99 - r.low_limit) / span
            if r.over_pct > 0.5:
                self.verdict_label.setStyleSheet(
                    "background: #FEF2F2; color: #991B1B; border: 1px solid #F87171; border-radius: 7px; padding: 8px 10px; font-size: 12px;"
                )
                self.verdict_label.setText(
                    f"<b>⚠️ 存在过曝（{r.over_pct:.1f}%）· 建议降低曝光</b><br/>"
                    f"亮部已触顶 {_fmt_num(r.high_limit)}，可能导致边缘定位偏移。"
                )
            elif fs_pct < 45.0:
                self.verdict_label.setStyleSheet(
                    "background: #FEF3C7; color: #92400E; border: 1px solid #F59E0B; border-radius: 7px; padding: 8px 10px; font-size: 12px;"
                )
                self.verdict_label.setText(
                    f"<b>⚠️ 整体偏暗 · 建议适当提高曝光</b><br/>"
                    f"当前最高亮度仅 {_fmt_num(r.p99)} DN（约满量程 {fs_pct:.0f}%），对比度偏低。"
                )
            else:
                self.verdict_label.setStyleSheet(
                    "background: #ECFDF5; color: #065F46; border: 1px solid #34D399; border-radius: 7px; padding: 8px 10px; font-size: 12px;"
                )
                self.verdict_label.setText(
                    f"<b>✅ 曝光正常 · 可直接测量</b><br/>"
                    f"ROI 内无过曝，最高亮度 {_fmt_num(r.p99)} DN 位于安全区间。"
                )
        else:
            self.verdict_label.setStyleSheet(
                "background: #EFF6FF; color: #1E40AF; border: 1px solid #93C5FD; border-radius: 7px; padding: 8px 10px; font-size: 12px;"
            )
            self.verdict_label.setText(f"<b>浮点灰度矩阵</b>：范围 {_fmt_num(r.minimum)} – {_fmt_num(r.maximum)}，均值 {r.mean:.2f}。")

        non_empty = [i for i in range(r.bins) if int(r.counts[i]) > 0]
        self.hist_table.setRowCount(len(non_empty))
        for row_idx, bin_idx in enumerate(non_empty):
            lo, hi = float(r.bin_edges[bin_idx]), float(r.bin_edges[bin_idx + 1])
            cnt = int(r.counts[bin_idx])
            pct = 100.0 * cnt / max(1, r.count)
            cdf_pct = 100.0 * float(r.cdf[bin_idx])
            for col, text in enumerate((str(bin_idx), f"{_fmt_num(lo)}–{_fmt_num(hi)}", f"{cnt:,}", f"{pct:.1f}%", f"{cdf_pct:.1f}%")):
                self.hist_table.setItem(row_idx, col, QTableWidgetItem(text))

    def _recompute_profile(self):
        if self._source is None or self._line_start is None or self._line_end is None:
            return
        result = compute_line_profile(
            self._source.image,
            self._line_start,
            self._line_end,
            pixel_size_x_um=self._source.pixel_size_x_um,
            pixel_size_y_um=self._source.pixel_size_y_um,
            line_width_px=int(self.line_width_slider.value()),
        )
        self._last_profile = result
        self.profile_chart.set_profile_result(result)
        if result is None:
            return
        self.profile_stat_labels["length"].setText(f"{result.length_um:.2f} μm")
        if result.valid:
            self.profile_stat_labels["pv"].setText(f"{result.pv:.1f} DN")
            self.profile_stat_labels["max_grad"].setText(f"{result.max_gradient:.1f} DN/μm")
        else:
            self.profile_stat_labels["pv"].setText("—")
            self.profile_stat_labels["max_grad"].setText("—")

    def _refresh_preview_and_charts(self, *, reset_view: bool = False):
        if self._source is None:
            return
        lut = str(self.lut_combo.currentData() or "gray")
        highlight_sat = self.highlight_sat_check.isChecked()
        roi = self._active_roi()
        mask_bounds = None
        mask_2d = None
        if self._active_tab in (0, 2) and roi is not None:
            mask_bounds, mask_2d = roi_pixel_mask(self._source.image.gray.shape[:2], roi)

        rgb = render_preview_rgb(
            self._source.image,
            bc_min=self._bc_min,
            bc_max=self._bc_max,
            lut=lut,
            highlight_saturation=highlight_sat,
            mask_bounds=mask_bounds,
            mask_2d=mask_2d,
        )
        self.preview_canvas.set_rgb_image(rgb, reset_view=reset_view)
        self.preview_canvas.set_overlays(
            self._source.rois,
            self._active_roi_key,
            self._custom_roi,
            show_roi_overlays=(self._active_tab in (0, 2)),
        )
        self.preview_canvas.set_profile_overlay(
            self._line_start,
            self._line_end,
            int(self.line_width_slider.value()),
            visible=(self._active_tab == 1 or self._tool == "line"),
        )
        if (
            self._active_tab == 2
            and self._sweep_summary is not None
            and 0 <= self._sweep_selected_idx < len(self._sweep_summary.points)
        ):
            pt = self._sweep_summary.points[self._sweep_selected_idx]
            center_px = (pt.center_x_px, pt.center_y_px) if pt.valid else None
            self.preview_canvas.set_detection_overlay(
                center_px,
                pt.edge_points,
                pt.rejected_points,
                visible=bool(pt.valid),
            )
        else:
            self.preview_canvas.set_detection_overlay(None, (), (), visible=False)
        self.hist_chart.set_display_options(
            log_scale=self.log_scale_btn.isChecked(),
            highlight_sat=highlight_sat,
        )

    # ---- Signal slots ----

    def _on_layer_changed(self, index: int):
        if 0 <= index < len(self._sources):
            self.load_source(self._sources[index])

    def _on_roi_combo_changed(self, index: int):
        key = self.roi_combo.itemData(index)
        if key:
            self._active_roi_key = str(key)
            self._recompute_histogram()

    def _on_canvas_roi_clicked(self, key: str):
        idx = self.roi_combo.findData(key)
        if idx >= 0:
            self.roi_combo.setCurrentIndex(idx)

    def _on_custom_roi_changed(self, roi: Roi):
        self._custom_roi = replace(roi)
        self.roi_combo.blockSignals(True)
        idx = self.roi_combo.findData("custom")
        if idx < 0:
            self.roi_combo.addItem("临时框选区域", "custom")
            idx = self.roi_combo.count() - 1
        self.roi_combo.setCurrentIndex(idx)
        self._active_roi_key = "custom"
        self.roi_combo.blockSignals(False)
        self._recompute_histogram()

    def _on_profile_line_changed(self, start_px: Tuple[float, float], end_px: Tuple[float, float]):
        self._line_start = start_px
        self._line_end = end_px
        self._recompute_profile()
        self._refresh_preview_and_charts()

    def _on_pixel_hovered(self, pt):
        if pt is None or self._source is None:
            self.pixel_status_label.setText("移动鼠标到图像上查看坐标与原始灰度 · 只读分析，不改原图")
            return
        info = inspect_pixel(
            self._source.image,
            pt[0],
            pt[1],
            pixel_size_x_um=self._source.pixel_size_x_um,
            pixel_size_y_um=self._source.pixel_size_y_um,
        )
        if info is not None:
            self.pixel_status_label.setText(
                f"坐标 ({info.x_px}, {info.y_px}) px · 物理 ({info.x_um:.2f}, {info.y_um:.2f}) μm · 原始灰度 {_fmt_num(info.raw_dn)} DN"
            )

    def _on_advanced_toggled(self, checked: bool):
        self.advanced_box.setVisible(checked)
        self.advanced_toggle_btn.setText("高级选项 ▾" if checked else "高级选项 ▸")

    def _on_hist_display_toggled(self, *_):
        self.hist_chart.set_display_options(
            log_scale=self.log_scale_btn.isChecked(),
            highlight_sat=self.highlight_sat_check.isChecked(),
        )

    def _auto_stretch_bc(self):
        if self._last_hist is None or self._last_hist.count == 0:
            return
        p1, p99 = float(self._last_hist.p1), float(self._last_hist.p99)
        if p99 <= p1:
            p1, p99 = float(self._last_hist.minimum), max(float(self._last_hist.minimum) + 1.0, float(self._last_hist.maximum))
        self._bc_min, self._bc_max = p1, p99
        self._refresh_preview_and_charts()
        self.status_label.setText("已按 P1–P99 自动增强显示（不影响原始灰度统计）。")

    def _reset_bc(self):
        if self._source is None:
            return
        lo, hi, _ = bit_depth_limits(self._source.image)
        self._bc_min, self._bc_max = lo, max(lo + 1.0, hi)
        self._refresh_preview_and_charts()
        self.status_label.setText("已还原原始显示范围。")

    def _on_list_toggled(self, checked: bool):
        self.hist_table.setVisible(checked)
        self.list_toggle_btn.setText("收起分箱明细表" if checked else "展开分箱明细表")

    def _on_line_width_changed(self, value: int):
        odd = int(value) if int(value) % 2 == 1 else int(value) + 1
        if odd != value:
            self.line_width_slider.blockSignals(True)
            self.line_width_slider.setValue(odd)
            self.line_width_slider.blockSignals(False)
        self.line_width_label.setText(f"{odd} px")
        self._recompute_profile()
        self._refresh_preview_and_charts()

    def _on_show_gradient_toggled(self, checked: bool):
        self.profile_chart.set_show_gradient(checked)

    def _on_profile_sample_hovered(self, idx: int, text: str):
        self.profile_hover_label.setText(text)
        if idx >= 0 and self._last_profile is not None and self._last_profile.values.size > 1:
            self.preview_canvas.set_profile_hover_fraction(float(idx) / float(self._last_profile.values.size - 1))
        else:
            self.preview_canvas.set_profile_hover_fraction(None)

    # ---- Exposure sweep (brightness-sorted, zero ms dependency) ----

    def load_exposure_frames(
        self,
        frames: List[ExposureFrame],
        *,
        roi: Optional[Roi] = None,
        params: Optional[DetectionParams] = None,
        config: Optional[MeasurementConfig] = None,
    ):
        if not frames:
            return
        self._sweep_frames = list(frames)
        self._sweep_roi = roi if roi is not None else self._active_roi()
        parent = self.parent()
        if params is not None:
            self._sweep_params = replace(params)
        elif parent is not None and hasattr(parent, "params"):
            self._sweep_params = replace(parent.params)
        else:
            self._sweep_params = DetectionParams()

        if config is not None:
            self._sweep_config = replace(config)
        elif parent is not None and hasattr(parent, "config"):
            self._sweep_config = replace(parent.config)
        elif self._source is not None:
            self._sweep_config = MeasurementConfig(
                pixel_size_x_um=self._source.pixel_size_x_um,
                pixel_size_y_um=self._source.pixel_size_y_um,
            )
        else:
            self._sweep_config = MeasurementConfig(pixel_size_x_um=0.1, pixel_size_y_um=0.1)

        if self._sweep_roi is None:
            h, w = frames[0].image.gray.shape[:2]
            side = min(h, w) * 0.60
            self._sweep_roi = Roi(
                0.5 * (w - side), 0.5 * (h - side), side, side, roi_type="Caliper Circle", inner_ratio=0.50
            )
        self.sweep_rerun_btn.setEnabled(True)
        self.set_active_tab(2)
        self._run_exposure_sweep(use_sweep_defaults=True)

    def load_batch_exposure_sweep(self):
        """Load batch-imported images from MainWindow directly into Exposure Sweep."""
        try:
            frames = collect_batch_exposure_frames(self.parent())
        except Exception as exc:
            self.status_label.setText(f"读取当前批量图失败：{exc}")
            return
        if not frames:
            self.status_label.setText("当前批量列表中没有可用图像。")
            return
        self.load_exposure_frames(frames)

    def _import_exposure_sweep_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择多张不同亮度图像",
            "",
            "图像文件 (*.png *.tif *.tiff *.bmp *.jpg *.jpeg *.npy);;所有文件 (*.*)",
        )
        if not files:
            return
        try:
            frames = load_exposure_frames_from_paths(files)
        except Exception as exc:
            self.status_label.setText(f"导入失败：{exc}")
            return
        self.load_exposure_frames(frames)

    def _run_exposure_sweep(self, *, use_sweep_defaults: bool = False):
        if not self._sweep_frames:
            return
        roi = self._sweep_roi if (use_sweep_defaults and self._sweep_roi is not None) else (self._active_roi() or self._sweep_roi)
        if roi is None:
            h, w = self._sweep_frames[0].image.gray.shape[:2]
            side = min(h, w) * 0.60
            roi = Roi(0.5 * (w - side), 0.5 * (h - side), side, side, roi_type="Caliper Circle", inner_ratio=0.50)
        self._sweep_roi = roi
        params = self._sweep_params or DetectionParams()
        config = self._sweep_config or MeasurementConfig(pixel_size_x_um=0.1, pixel_size_y_um=0.1)

        summary = evaluate_exposure_sweep(self._sweep_frames, roi, params, config)
        self._sweep_summary = summary

        ordered = [
            self._sweep_frames[pt.source_index]
            for pt in summary.points
            if 0 <= pt.source_index < len(self._sweep_frames)
        ]
        if len(ordered) == len(summary.points):
            self._sweep_frames = ordered

        self.sweep_rec_label.setText(summary.recommendation_text)
        self._populate_sweep_table(summary)
        selected = summary.recommended_index if summary.recommended_index is not None else (0 if summary.points else -1)
        self.sweep_chart.set_summary(summary, selected_index=selected)
        if selected >= 0:
            self._select_sweep_frame(selected)
        self.status_label.setText(f"已按亮度从暗到亮完成 {len(summary.points)} 张图片评估。")

    def _populate_sweep_table(self, summary: ExposureSweepSummary):
        self.sweep_table.setRowCount(len(summary.points))
        for row, pt in enumerate(summary.points):
            shift_s = f"{pt.pos_shift_um:.4f} μm" if pt.valid else "—"
            values = (
                pt.label,
                f"{pt.roi_p99:.0f} DN",
                f"{pt.over_pct:.1f}%",
                shift_s,
                pt.status,
            )
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if col >= 1:
                    item.setTextAlignment(Qt.AlignCenter)
                if pt.index == summary.recommended_index:
                    item.setForeground(QColor("#059669"))
                elif pt.over_pct > 0.05 or not pt.valid:
                    item.setForeground(QColor("#DC2626"))
                self.sweep_table.setItem(row, col, item)

    def _select_sweep_frame(self, index: int):
        if not self._sweep_frames or not (0 <= index < len(self._sweep_frames)):
            return
        self._sweep_selected_idx = index
        self.sweep_chart.set_selected_index(index)
        self.sweep_table.blockSignals(True)
        self.sweep_table.selectRow(index)
        self.sweep_table.blockSignals(False)

        frame = self._sweep_frames[index]
        roi = self._sweep_roi
        cfg = self._sweep_config or MeasurementConfig(pixel_size_x_um=0.1, pixel_size_y_um=0.1)
        shape = frame.image.gray.shape[:2]
        choices: List[HistogramRoiChoice] = []
        selected_key = "full"
        if roi is not None:
            choices.append(
                HistogramRoiChoice(
                    key="sweep_roi",
                    label=f"评估 ROI · {roi.roi_type}",
                    mask_tag=describe_roi_mask(roi, shape),
                    roi=replace(roi),
                    mark_id="Sweep",
                    layer="upper",
                    roi_id="sweep_roi",
                )
            )
            selected_key = "sweep_roi"
        choices.append(
            HistogramRoiChoice(
                key="full",
                label="整图",
                mask_tag=describe_roi_mask(None, shape),
                roi=None,
                mark_id="Sweep",
                layer="upper",
            )
        )
        src = DiagnosticSource(
            mark_id="Sweep",
            layer="upper",
            layer_label=f"第 {index + 1}/{len(self._sweep_frames)} 张",
            image=frame.image,
            rois=tuple(choices),
            pixel_size_x_um=float(cfg.pixel_size_x_um),
            pixel_size_y_um=float(cfg.pixel_size_y_um),
            selected_roi_key=selected_key,
        )
        keep_view = self._source is not None and self._source.image.gray.shape == frame.image.gray.shape
        self._source = src
        self._custom_roi = None
        h, w = shape
        dtype_str = frame.image.source_dtype or str(np.asarray(frame.image.gray).dtype)
        self.image_meta_label.setText(f"{frame.label} · {w}×{h} · {dtype_str}")

        self.roi_combo.blockSignals(True)
        self.roi_combo.clear()
        for ch in src.rois:
            self.roi_combo.addItem(ch.label, ch.key)
        self.roi_combo.setCurrentIndex(max(0, self.roi_combo.findData(selected_key)))
        self._active_roi_key = str(self.roi_combo.currentData() or "full")
        self.roi_combo.blockSignals(False)

        lo, hi, _ = bit_depth_limits(frame.image)
        self._bc_min, self._bc_max = lo, max(lo + 1.0, hi)
        if not keep_view or self._line_start is None or self._line_end is None:
            self._line_start, self._line_end = default_profile_segment(shape, roi)
        self._recompute_histogram()
        self._recompute_profile()
        self._refresh_preview_and_charts(reset_view=not keep_view)
        self._refresh_frame_nav()

    def _on_sweep_metric_changed(self, _index: int):
        self.sweep_chart.set_metric(str(self.sweep_metric_combo.currentData() or "shift"))

    def _copy_current_stats(self):
        text = ""
        if self._active_tab == 0 and self._last_hist is not None:
            text = histogram_summary_text(self._last_hist)
        elif self._active_tab == 1 and self._last_profile is not None:
            text = profile_summary_text(self._last_profile)
        elif self._active_tab == 2 and self._sweep_summary is not None:
            text = sweep_summary_text(self._sweep_summary)
        if not text:
            self.status_label.setText("当前没有可复制的统计数据。")
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self.status_label.setText("已复制统计摘要到剪贴板。")

    def _export_current_csv(self):
        if self._active_tab == 0:
            if self._last_hist is None or self._last_hist.count == 0:
                self.status_label.setText("当前没有可导出的直方图数据。")
                return
            default_name = "soma_roi_histogram.csv"
            content = histogram_to_csv(self._last_hist)
        elif self._active_tab == 1:
            if self._last_profile is None:
                self.status_label.setText("当前没有可导出的剖面数据。")
                return
            default_name = "soma_line_profile.csv"
            content = profile_to_csv(self._last_profile)
        else:
            if self._sweep_summary is None or not self._sweep_summary.points:
                self.status_label.setText("当前没有可导出的曝光扫描数据。")
                return
            default_name = "soma_exposure_sweep.csv"
            content = sweep_to_csv(self._sweep_summary)

        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出图像诊断 CSV",
            default_name,
            "CSV 文件 (*.csv);;所有文件 (*.*)",
        )
        if not path:
            return
        out = Path(path)
        if out.suffix.lower() != ".csv":
            out = out.with_suffix(".csv")
        out.write_text(content, encoding="utf-8-sig")
        self.status_label.setText(f"已导出 CSV：{out.name}")

    def _main_batch_nav_state(self) -> Tuple[int, int]:
        """Return (current_1based, total) from MainWindow batch preview when available."""
        parent = self.parent()
        if parent is None or not hasattr(parent, "_batch_preview_image_counts"):
            return 0, 0
        if hasattr(parent, "_is_batch_mode") and not parent._is_batch_mode():
            return 0, 0
        _, _, total = parent._batch_preview_image_counts()
        if total <= 1:
            return 0, 0
        cur = max(1, min(total, int(getattr(parent, "_batch_detail_last_single_index", 1) or 1)))
        return cur, total

    def _frame_nav_state(self) -> Tuple[str, int, int]:
        """Return (mode, current_1based, total) for the unified frame switcher."""
        if len(self._sweep_frames) >= 2:
            n = len(self._sweep_frames)
            cur = self._sweep_selected_idx if 0 <= self._sweep_selected_idx < n else 0
            return "sweep", cur + 1, n
        batch_cur, batch_total = self._main_batch_nav_state()
        if batch_total >= 2:
            return "batch", batch_cur, batch_total
        if len(self._sources) >= 2:
            cur = max(0, self.layer_combo.currentIndex())
            return "layer", cur + 1, len(self._sources)
        return "none", 0, 0

    def _refresh_frame_nav(self) -> None:
        if not hasattr(self, "frame_nav_widget"):
            return
        mode, cur, total = self._frame_nav_state()
        visible = mode != "none" and total >= 2
        self.frame_nav_widget.setVisible(visible)
        if not visible:
            return
        self.frame_index_label.setText(f"{cur}/{total}")
        self.frame_prev_btn.setEnabled(cur > 1)
        self.frame_next_btn.setEnabled(cur < total)

    def _step_frame(self, delta: int) -> bool:
        mode, cur, total = self._frame_nav_state()
        if mode == "none" or total < 2:
            return False
        nxt = max(1, min(total, cur + delta))
        if nxt == cur:
            return True
        if mode == "sweep":
            self._select_sweep_frame(nxt - 1)
            return True
        if mode == "batch":
            parent = self.parent()
            if parent is not None and hasattr(parent, "_set_batch_preview_index"):
                parent._set_batch_preview_index(nxt)
                self.sync_from_main(preserve_view=True)
                return True
        if mode == "layer":
            self.layer_combo.setCurrentIndex(nxt - 1)
            return True
        return False

    def _handle_nav_key(self, event) -> bool:
        key = event.key()
        if key not in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
            return False
        from PySide6.QtWidgets import QAbstractSpinBox, QLineEdit, QPlainTextEdit, QSlider, QTextEdit

        fw = QApplication.focusWidget()
        if isinstance(fw, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QSlider)):
            return False
        if isinstance(fw, QComboBox) and fw.view() is not None and fw.view().isVisible():
            return False
        delta = -1 if key in (Qt.Key_Left, Qt.Key_Up) else 1
        return self._step_frame(delta)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.KeyPress and self.isVisible() and self.isActiveWindow():
            if self._handle_nav_key(event):
                event.accept()
                return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        if self._handle_nav_key(event):
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event):
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        super().closeEvent(event)
