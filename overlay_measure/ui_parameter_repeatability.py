"""Multi-image parameter repeatability sweep & safe auto-tune panel for ParameterComparisonDialog."""
from __future__ import annotations

from dataclasses import replace
from typing import List, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QThread, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .exposure_sweep import collect_batch_exposure_frames, count_batch_images
from .image_loader import load_image
from .models import DetectionParams, ImageData
from .parameter_repeatability import (
    AutoTuneResult,
    ParameterSweepResult,
    applicable_sweep_fields,
    default_sweep_range,
    run_batch_auto_tune,
    run_parameter_repeatability_sweep,
)
from .theme import ui_color


class RepeatabilityWorker(QThread):
    """Background worker for multi-image repeatability sweep or auto-tuning."""

    progress = Signal(int, int, str)
    sweepCompleted = Signal(object)  # ParameterSweepResult
    autoTuneCompleted = Signal(object)  # AutoTuneResult
    failed = Signal(str)

    def __init__(
        self,
        mode: str,  # "sweep" | "autotune"
        images: List[ImageData],
        source,
        base_params: DetectionParams,
        field_name: str = "",
        values: Optional[List[float]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._mode = mode
        self._images = list(images)
        self._source = source
        self._base_params = replace(base_params)
        self._field_name = field_name
        self._values = list(values or [])

    def run(self):
        def cancelled() -> bool:
            return self.isInterruptionRequested()

        def emit_progress(cur: int, total: int, msg: str):
            if not self.isInterruptionRequested():
                self.progress.emit(int(cur), int(total), str(msg))

        try:
            if self._mode == "sweep":
                result = run_parameter_repeatability_sweep(
                    self._images,
                    self._source.roi,
                    self._base_params,
                    self._source.config,
                    self._field_name,
                    self._values,
                    mark_id=self._source.mark_id,
                    layer=self._source.layer,
                    cancelled=cancelled,
                    progress=emit_progress,
                )
                if not self.isInterruptionRequested():
                    self.sweepCompleted.emit(result)
            else:
                result = run_batch_auto_tune(
                    self._images,
                    self._source.roi,
                    self._base_params,
                    self._source.config,
                    mark_id=self._source.mark_id,
                    layer=self._source.layer,
                    cancelled=cancelled,
                    progress=emit_progress,
                )
                if not self.isInterruptionRequested():
                    self.autoTuneCompleted.emit(result)
        except InterruptedError:
            pass
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(str(exc))


class RepeatabilitySweepChart(QWidget):
    """Interactive parameter-vs-repeatability (3σX / 3σY / 3σD / Residual) chart."""

    pointClicked = Signal(int)
    pointHovered = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(230)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._result: Optional[ParameterSweepResult] = None
        self._metric = "center_3sigma"  # "center_3sigma" | "diameter_3sigma" | "residual"
        self._selected_index = -1
        self._hover_index = -1

    def set_result(self, result: Optional[ParameterSweepResult], selected_index: int = -1):
        self._result = result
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
        return QRectF(58.0, 26.0, max(40.0, self.width() - 86.0), max(40.0, self.height() - 56.0))

    def _idx_to_x(self, idx: int, count: int, rect: QRectF) -> float:
        if count <= 1:
            return rect.center().x()
        return rect.left() + (float(idx) / float(count - 1)) * rect.width()

    def _nearest_index(self, px: float, rect: QRectF) -> int:
        if self._result is None or not self._result.points:
            return -1
        n = len(self._result.points)
        if n == 1:
            return 0
        rel = float(np.clip((px - rect.left()) / max(1.0, rect.width()), 0.0, 1.0))
        return int(round(rel * (n - 1)))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._result and self._result.points:
            idx = self._nearest_index(event.position().x(), self._plot_rect())
            if 0 <= idx < len(self._result.points):
                self._selected_index = idx
                self.pointClicked.emit(idx)
                self.update()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if not self._result or not self._result.points:
            return
        rect = self._plot_rect()
        px = event.position().x()
        if rect.left() - 12.0 <= px <= rect.right() + 12.0:
            idx = self._nearest_index(px, rect)
            if idx != self._hover_index:
                self._hover_index = idx
                self.update()
            pt = self._result.points[idx]
            if pt.valid_count >= 2:
                msg = (
                    f"{self._result.field_label} = {pt.param_value:.3g} · "
                    f"3σX={pt.sigma3_x_um:.4f} μm · 3σY={pt.sigma3_y_um:.4f} μm · "
                    f"残差={pt.mean_residual_um:.4f} μm · 成功 {pt.valid_count}/{pt.total_count} · {pt.status}"
                )
            else:
                msg = f"{self._result.field_label} = {pt.param_value:.3g} · 识别失败 ({pt.valid_count}/{pt.total_count})"
            self.pointHovered.emit(msg)
        elif self._hover_index != -1:
            self._hover_index = -1
            self.pointHovered.emit("点击曲线上任意参数点，可将该参数填入调参栏并预览单图边缘")
            self.update()

    def leaveEvent(self, event):
        if self._hover_index != -1:
            self._hover_index = -1
            self.pointHovered.emit("点击曲线上任意参数点，可将该参数填入调参栏并预览单图边缘")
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
        if not self._result or not self._result.points:
            painter.setPen(QPen(border, 1))
            painter.drawRect(rect)
            painter.setPen(muted)
            painter.drawText(rect, Qt.AlignCenter, "选择多张重复拍摄图像（或复用当前批量图），点击“开始参数扫描”查看重复性 3σ 曲线")
            return

        points = self._result.points
        n = len(points)
        font = QFont("Microsoft YaHei UI", 8)
        painter.setFont(font)

        if self._metric == "diameter_3sigma":
            series = [("直径 3σD (μm)", QColor("#0EA5E9"), [p.sigma3_d_um if p.valid_count >= 2 else float("nan") for p in points])]
        elif self._metric == "residual":
            series = [("平均残差 RMS (μm)", QColor("#8B5CF6"), [p.mean_residual_um if p.valid_count >= 1 else float("nan") for p in points])]
        else:
            series = [
                ("中心 3σX (μm)", QColor(ui_color("#2563EB", "color")), [p.sigma3_x_um if p.valid_count >= 2 else float("nan") for p in points]),
                ("中心 3σY (μm)", QColor("#F97316"), [p.sigma3_y_um if p.valid_count >= 2 else float("nan") for p in points]),
            ]

        finite_vals = [v for _, _, vals in series for v in vals if np.isfinite(v)]
        if not finite_vals:
            painter.setPen(QPen(border, 1))
            painter.drawRect(rect)
            painter.setPen(muted)
            painter.drawText(rect, Qt.AlignCenter, "当前扫描无有效重复性数据")
            return

        lo = 0.0
        hi = max(0.005, float(max(finite_vals)) * 1.22)
        span = max(1e-9, hi - lo)

        # Horizontal grid & Y ticks
        grid_pen = QPen(border, 1)
        for i in range(4):
            frac = i / 3.0
            y = rect.bottom() - frac * rect.height()
            painter.setPen(grid_pen)
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            painter.setPen(muted)
            painter.drawText(QRectF(2.0, y - 8.0, rect.left() - 8.0, 16.0), Qt.AlignRight | Qt.AlignVCenter, f"{lo + frac * span:.4f}")

        # Highlight best parameter vertical band
        if self._result.best_index is not None:
            bx = self._idx_to_x(self._result.best_index, n, rect)
            painter.setPen(QPen(QColor("#10B981"), 1.5, Qt.DashLine))
            painter.drawLine(QPointF(bx, rect.top()), QPointF(bx, rect.bottom()))
            painter.setPen(QColor("#10B981"))
            painter.drawText(QRectF(bx - 36.0, 4.0, 72.0, 16.0), Qt.AlignCenter, "★ 最佳参数")

        legend_x = rect.left() + 6.0
        for name, color, vals in series:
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
            pen = QPen(color, 2.0)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(path)

            for idx, v in enumerate(vals):
                if not np.isfinite(v):
                    continue
                x = self._idx_to_x(idx, n, rect)
                y = rect.bottom() - ((v - lo) / span) * rect.height()
                pt = points[idx]
                is_best = idx == self._result.best_index
                is_sel = idx == self._selected_index
                dot_col = QColor("#EF4444") if not pt.ok_all else (QColor("#10B981") if is_best else color)
                if is_sel:
                    painter.setPen(QPen(QColor("#F59E0B"), 2.0))
                    painter.setBrush(Qt.NoBrush)
                    painter.drawEllipse(QPointF(x, y), 7.5, 7.5)
                painter.setPen(Qt.NoPen)
                painter.setBrush(dot_col)
                painter.drawEllipse(QPointF(x, y), 5.0 if is_best else 3.8, 5.0 if is_best else 3.8)

            painter.setPen(Qt.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(legend_x, 8.0, 10.0, 10.0), 2, 2)
            painter.setPen(QColor(ui_color("#334155", "color")))
            painter.drawText(QRectF(legend_x + 14.0, 4.0, 108.0, 18.0), Qt.AlignLeft | Qt.AlignVCenter, name)
            legend_x += 112.0

        if 0 <= self._hover_index < n:
            hx = self._idx_to_x(self._hover_index, n, rect)
            painter.setPen(QPen(muted, 1.0, Qt.DashLine))
            painter.drawLine(QPointF(hx, rect.top()), QPointF(hx, rect.bottom()))

        painter.setPen(muted)
        step_lbl = max(1, int(np.ceil(n / 7.0)))
        for idx in range(0, n, step_lbl):
            pt = points[idx]
            x = self._idx_to_x(idx, n, rect)
            painter.drawText(QRectF(x - 28.0, rect.bottom() + 6.0, 56.0, 16.0), Qt.AlignCenter, f"{pt.param_value:.3g}")

        painter.setPen(QPen(border, 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect)


class ParameterRepeatabilityPanel(QWidget):
    """Compact panel for multi-image repeatability sweep & safe batch auto-tuning."""

    paramsPicked = Signal(object)  # DetectionParams to load into ParameterComparisonDialog controls

    def __init__(self, main, parent=None):
        super().__init__(parent)
        self.main = main
        self._source = None
        self._base_params: Optional[DetectionParams] = None
        self._images: List[ImageData] = []
        self._worker: Optional[RepeatabilityWorker] = None
        self._last_sweep: Optional[ParameterSweepResult] = None
        self._last_autotune: Optional[AutoTuneResult] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(8)

        # Row 1: Image source (reuse batch OR pick files) + Auto-tune CTA
        src_row = QHBoxLayout()
        src_row.setSpacing(8)
        self.use_batch_btn = QPushButton("使用当前批量图")
        self.use_batch_btn.clicked.connect(self.load_from_main_batch)
        self.use_batch_btn.hide()
        src_row.addWidget(self.use_batch_btn)

        self.pick_files_btn = QPushButton("导入多张重复图")
        self.pick_files_btn.clicked.connect(self._pick_images)
        src_row.addWidget(self.pick_files_btn)

        self.image_count_label = QLabel("未加载重复图像（至少需要 2 张）")
        self.image_count_label.setStyleSheet("color: #64748B;")
        src_row.addWidget(self.image_count_label, 1)

        self.autotune_btn = QPushButton("一键自动调参")
        self.autotune_btn.setEnabled(False)
        self.autotune_btn.setToolTip("按当前 ROI 适用参数分阶段寻优，带 100% 识别率与有效点数护栏，结果需人工确认后应用")
        self.autotune_btn.clicked.connect(self.start_auto_tune)
        src_row.addWidget(self.autotune_btn)

        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.hide()
        self.cancel_btn.clicked.connect(self.stop_worker)
        src_row.addWidget(self.cancel_btn)
        layout.addLayout(src_row)

        # Row 2: Single-parameter repeatability sweep controls
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)
        ctrl_row.addWidget(QLabel("扫描参数"))
        self.param_combo = QComboBox()
        self.param_combo.currentIndexChanged.connect(self._on_param_changed)
        ctrl_row.addWidget(self.param_combo)

        ctrl_row.addWidget(QLabel("从"))
        self.start_spin = QDoubleSpinBox()
        self.start_spin.setRange(0.0, 255.0)
        self.start_spin.setDecimals(2)
        ctrl_row.addWidget(self.start_spin)

        ctrl_row.addWidget(QLabel("到"))
        self.end_spin = QDoubleSpinBox()
        self.end_spin.setRange(0.0, 255.0)
        self.end_spin.setDecimals(2)
        ctrl_row.addWidget(self.end_spin)

        ctrl_row.addWidget(QLabel("点数"))
        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(3, 15)
        self.steps_spin.setValue(7)
        ctrl_row.addWidget(self.steps_spin)

        self.run_sweep_btn = QPushButton("开始参数扫描")
        self.run_sweep_btn.setEnabled(False)
        self.run_sweep_btn.clicked.connect(self.start_sweep)
        ctrl_row.addWidget(self.run_sweep_btn)

        ctrl_row.addStretch(1)
        ctrl_row.addWidget(QLabel("曲线"))
        self.metric_combo = QComboBox()
        self.metric_combo.addItem("中心重复性 3σX/3σY", "center_3sigma")
        self.metric_combo.addItem("直径重复性 3σD", "diameter_3sigma")
        self.metric_combo.addItem("平均拟合残差 RMS", "residual")
        self.metric_combo.currentIndexChanged.connect(self._on_metric_changed)
        ctrl_row.addWidget(self.metric_combo)
        layout.addLayout(ctrl_row)

        # Progress bar (visible only while running)
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setMaximumHeight(18)
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)

        # Conclusion / Auto-tune Before-vs-After banner
        self.summary_label = QLabel("导入多张重复拍摄图片后，可扫描单个参数查看重复性 3σ 曲线，或点击「一键自动调参」。")
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet(
            "background: #ECFDF5; color: #065F46; border: 1px solid #34D399; border-radius: 7px; padding: 8px 10px;"
        )
        layout.addWidget(self.summary_label)

        # Repeatability curve
        chart_box = QFrame()
        chart_box.setStyleSheet("QFrame { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; }")
        chart_lay = QVBoxLayout(chart_box)
        chart_lay.setContentsMargins(8, 6, 8, 6)
        chart_lay.setSpacing(4)
        self.hover_label = QLabel("点击曲线上任意参数点，可将该参数填入调参栏并预览单图边缘")
        self.hover_label.setStyleSheet("color: #64748B; font-size: 11px;")
        chart_lay.addWidget(self.hover_label)
        self.chart = RepeatabilitySweepChart(self)
        self.chart.pointClicked.connect(self._on_point_selected)
        self.chart.pointHovered.connect(self.hover_label.setText)
        chart_lay.addWidget(self.chart, 1)
        layout.addWidget(chart_box, 1)

        # Compact results table
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["参数值", "成功率", "3σX (μm)", "3σY (μm)", "3σD (μm)", "平均残差 RMS (μm)", "结论"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setMaximumHeight(185)
        self.table.cellClicked.connect(lambda row, _col: self._on_point_selected(row))
        layout.addWidget(self.table)

    def bind_source(self, source, current_params: DetectionParams):
        self._source = source
        self._base_params = replace(current_params)
        self._refresh_batch_button()

        self.param_combo.blockSignals(True)
        prev_field = self.param_combo.currentData()
        self.param_combo.clear()
        for field, label in applicable_sweep_fields(source.roi_type):
            self.param_combo.addItem(label, field)
        idx = self.param_combo.findData(prev_field)
        self.param_combo.setCurrentIndex(max(0, idx))
        self.param_combo.blockSignals(False)
        self._on_param_changed()
        self._update_run_buttons()

    def _refresh_batch_button(self):
        mark_id = self._source.mark_id if self._source else None
        layer = self._source.layer if self._source else None
        cnt = count_batch_images(self.main, mark_id, layer)
        self.use_batch_btn.setVisible(cnt > 0)
        if cnt > 0:
            self.use_batch_btn.setText(f"使用当前批量图 ({cnt} 张)")

    def _update_run_buttons(self):
        ready = self._source is not None and len(self._images) >= 2 and self._worker is None
        self.run_sweep_btn.setEnabled(ready and self.param_combo.count() > 0)
        self.autotune_btn.setEnabled(ready and self.param_combo.count() > 0)

    def _on_param_changed(self, *_):
        field = self.param_combo.currentData()
        if not field or self._base_params is None:
            return
        lo, hi, steps = default_sweep_range(str(field), self._base_params)
        self.start_spin.setValue(lo)
        self.end_spin.setValue(hi)
        self.steps_spin.setValue(steps)

    def _on_metric_changed(self, *_):
        self.chart.set_metric(str(self.metric_combo.currentData() or "center_3sigma"))

    def set_images(self, images: List[ImageData], source_desc: str = ""):
        self._images = list(images)
        n = len(self._images)
        if n >= 2:
            suffix = f"（{source_desc}）" if source_desc else ""
            self.image_count_label.setText(f"已加载 {n} 张重复图像{suffix}")
        elif n == 1:
            self.image_count_label.setText("仅 1 张图像，计算重复性至少需要 2 张")
        else:
            self.image_count_label.setText("未加载重复图像（至少需要 2 张）")
        self._update_run_buttons()

    def load_from_main_batch(self):
        mark_id = self._source.mark_id if self._source else None
        layer = self._source.layer if self._source else None
        frames = collect_batch_exposure_frames(self.main, mark_id, layer)
        self.set_images([f.image for f in frames], source_desc="来自当前批量列表")

    def _pick_images(self):
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择多张重复拍摄图像",
            "",
            "图像文件 (*.png *.tif *.tiff *.bmp *.jpg *.jpeg *.npy);;所有文件 (*.*)",
        )
        if not files:
            return
        loaded = []
        for path in files:
            try:
                loaded.append(load_image(path))
            except Exception:
                continue
        self.set_images(loaded, source_desc="手动导入")

    def start_sweep(self):
        if self._source is None or len(self._images) < 2 or self._worker is not None:
            return
        field = str(self.param_combo.currentData() or "")
        if not field:
            return
        lo = float(self.start_spin.value())
        hi = float(self.end_spin.value())
        if hi < lo:
            lo, hi = hi, lo
        steps = int(self.steps_spin.value())
        values = [float(v) for v in np.linspace(lo, hi, steps)]
        self._launch_worker("sweep", field_name=field, values=values)

    def start_auto_tune(self):
        if self._source is None or len(self._images) < 2 or self._worker is not None:
            return
        self._launch_worker("autotune")

    def _launch_worker(self, mode: str, field_name: str = "", values: Optional[List[float]] = None):
        params = self._base_params or self._source.params
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.show()
        self.cancel_btn.show()
        self._worker = RepeatabilityWorker(mode, self._images, self._source, params, field_name, values, self)
        self._worker.progress.connect(self._on_progress)
        self._worker.sweepCompleted.connect(self._on_sweep_done)
        self._worker.autoTuneCompleted.connect(self._on_autotune_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._on_worker_finished)
        self._update_run_buttons()
        self._worker.start()

    def _on_progress(self, cur: int, total: int, msg: str):
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(cur)
        self.progress_bar.setFormat(msg)

    def _on_sweep_done(self, result: ParameterSweepResult):
        self._last_sweep = result
        self.summary_label.setText(result.recommendation_text)
        best = result.best_index if result.best_index is not None else -1
        self.chart.set_result(result, selected_index=best)
        self.table.setRowCount(len(result.points))
        for row, pt in enumerate(result.points):
            vals = (
                f"{pt.param_value:.3g}",
                f"{pt.valid_count}/{pt.total_count}",
                f"{pt.sigma3_x_um:.4f}" if pt.valid_count >= 2 else "—",
                f"{pt.sigma3_y_um:.4f}" if pt.valid_count >= 2 else "—",
                f"{pt.sigma3_d_um:.4f}" if pt.valid_count >= 2 else "—",
                f"{pt.mean_residual_um:.4f}" if pt.valid_count >= 1 else "—",
                pt.status,
            )
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                if row == best:
                    item.setForeground(QColor("#059669"))
                elif not pt.ok_all:
                    item.setForeground(QColor("#DC2626"))
                self.table.setItem(row, col, item)
        if best >= 0:
            self.table.selectRow(best)

    def _on_autotune_done(self, result: AutoTuneResult):
        self._last_autotune = result
        self.summary_label.setText(result.summary_text)
        # Push tuned parameters into ParameterComparisonDialog preview controls (user still decides whether to Apply)
        if result.changed_fields:
            self._base_params = replace(result.tuned_params)
            self.paramsPicked.emit(replace(result.tuned_params))

    def _on_failed(self, msg: str):
        self.summary_label.setText(f"扫描出错：{msg}")

    def _on_worker_finished(self):
        self._worker = None
        self.progress_bar.hide()
        self.cancel_btn.hide()
        self._update_run_buttons()

    def _on_point_selected(self, row: int):
        if not self._last_sweep or not (0 <= row < len(self._last_sweep.points)) or self._base_params is None:
            return
        pt = self._last_sweep.points[row]
        self.chart.set_selected_index(row)
        self.table.blockSignals(True)
        self.table.selectRow(row)
        self.table.blockSignals(False)
        updated = replace(self._base_params, **{self._last_sweep.field_name: float(pt.param_value)})
        self.paramsPicked.emit(updated)

    def stop_worker(self) -> bool:
        if self._worker is not None:
            self._worker.requestInterruption()
            return self._worker.wait(5000)
        return True
